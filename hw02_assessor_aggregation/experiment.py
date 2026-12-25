"""Run all comparisons on the same RTE items and export auditable tables."""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aggregation import (
    Floats,
    Ints,
    Votes,
    control_weights,
    dawid_skene,
    is_tie,
    majority,
    peer_weights,
    predict,
    weighted,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42
REPEATS = 30
METHODS = ("MV", "WMV", "DS")


@dataclass(frozen=True)
class Dataset:
    task: Ints
    batch: Ints
    gold: Ints
    votes: Votes


def load_data(directory: Path = ROOT / "data") -> Dataset:
    task, batch, gold = np.loadtxt(
        directory / "items.csv",
        dtype=np.int64,
        delimiter=",",
        skiprows=1,
        usecols=(0, 1, 2),
        unpack=True,
    )
    items, workers, labels = np.loadtxt(
        directory / "votes.csv", dtype=np.int64, delimiter=",", skiprows=1, unpack=True
    )
    if len(np.unique(task)) != len(task) or not np.isin(gold, [0, 1]).all():
        raise ValueError("Invalid reference labels or duplicated task IDs")
    if not np.array_equal(items, np.repeat(task, 10)):
        raise ValueError("Expected ten votes per task in items.csv order")
    votes = Votes(workers.reshape(-1, 10), labels.reshape(-1, 10))
    _, sizes = np.unique(batch, return_counts=True)
    if not np.all(sizes == 20):
        raise ValueError("Bootstrap requires batches of 20 items")
    return Dataset(task, batch, gold, votes)


def export(name: str, header: str, rows: Iterable[Iterable[object]]) -> None:
    with (RESULTS / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def aggregate(votes: Votes) -> tuple[dict[str, Floats], int]:
    ds, steps = dawid_skene(votes)
    scores = (majority(votes), weighted(votes, peer_weights(votes)), ds)
    return dict(zip(METHODS, scores, strict=True)), steps


def expected_correct(score: Floats, gold: Ints) -> Floats:
    """Average over a fair coin at exact ties, without sampling that coin."""
    return np.where(is_tie(score), 0.5, (score > 0.5) == gold)


def metrics(gold: Ints, pred: Ints) -> tuple[float, float, int, int, int, int]:
    tn, fp, fn, tp = np.bincount(2 * gold + pred, minlength=4)
    errors = fp + fn
    macro_f1 = sum(c / max(1, 2 * c + errors) for c in (tn, tp))
    return float((tn + tp) / len(gold)), float(macro_f1), tn, fp, fn, tp


def describe(data: Dataset) -> None:
    votes = data.votes
    worker = votes.worker.ravel()
    right = (votes.label == data.gold[:, None]).ravel()
    total = np.bincount(worker)
    hits = np.bincount(worker[right], minlength=votes.size)
    positives = np.bincount(worker[votes.label.ravel() == 1], minlength=votes.size)
    export(
        "workers",
        "worker total correct positive",
        zip(range(votes.size), total, hits, positives, strict=True),
    )

    n = votes.label.shape[1]
    yes = votes.label.sum(axis=1)
    # Within each item, 2*k*(n-k) ordered pairs disagree.
    observed = 1 - np.mean(2 * yes * (n - yes)) / (n * (n - 1))
    p = votes.label.mean()
    chance = p**2 + (1 - p) ** 2
    kappa = (observed - chance) / (1 - chance)
    top = total.argsort()[-6:]
    print(
        f"Six most active workers: {hits[top].sum()} hits in {total[top].sum()} votes"
    )
    print(f"Agreement {observed:.5f}, Fleiss kappa {kappa:.5f}")
    print(f"Worker load: {np.quantile(total, [0, 0.5, 0.75, 0.9, 1])}")
    print(f"Individual accuracy {right.mean():.5f}, positive rate {p:.5f}")
    export(
        "statistics",
        "statistic value",
        [
            ("tasks", len(yes)),
            ("workers", votes.size),
            ("votes", worker.size),
            ("gold_positives", data.gold.sum()),
            ("positive_votes", yes.sum()),
            ("individual_accuracy", right.mean()),
            ("median_worker_accuracy", np.median(hits / total)),
            (
                "false_positive_votes",
                ((data.gold[:, None] == 0) & (votes.label == 1)).sum(),
            ),
            (
                "false_negative_votes",
                ((data.gold[:, None] == 1) & (votes.label == 0)).sum(),
            ),
            ("agreement", observed),
            ("chance_agreement", chance),
            ("fleiss_kappa", kappa),
        ],
    )


def differences(batch: Ints, correct: dict[str, Floats]) -> None:
    """Resample complete batches, pairing the same items for both methods."""
    groups = np.unique(batch)
    rng = np.random.default_rng(SEED)
    sample = rng.integers(len(groups), size=(10000, len(groups)))
    rows = []
    for a, b in (("WMV", "MV"), ("DS", "MV"), ("DS", "WMV")):
        delta = correct[a] - correct[b]
        by_batch = np.array([delta[batch == group].mean() for group in groups])
        low, high = np.quantile(by_batch[sample].mean(axis=1), [0.025, 0.975])
        rows.append((a, b, *np.round([delta.mean(), low, high], 6)))
    export("differences", "method baseline delta low high", rows)


def calibration(data: Dataset, scores: dict[str, Floats]) -> None:
    """Reserve four random control items per batch for a separate experiment."""
    rng = np.random.default_rng(SEED)
    controls = np.concatenate(
        [
            rng.choice(np.flatnonzero(data.batch == group), 4, replace=False)
            for group in np.unique(data.batch)
        ]
    )
    keep = np.ones(len(data.gold), dtype=bool)
    keep[controls] = False
    weights = control_weights(data.votes, controls, data.gold[controls])
    extra = weighted(data.votes, weights)
    variants = {**scores, "WMV_control": extra}
    rows = []
    for name, score in variants.items():
        correct = expected_correct(score[keep], data.gold[keep])
        rows.append((name, keep.sum(), correct.sum(), correct.mean()))
    export("calibration", "method test_items expected_hits expected_accuracy", rows)
    export(
        "controls",
        "task gold",
        zip(data.task[controls], data.gold[controls], strict=True),
    )


def overlap_experiment(data: Dataset) -> None:
    """Use nested samples within a repetition and refit with selected votes only."""
    rng = np.random.default_rng(SEED)
    rows = []
    for run in range(REPEATS):
        order = rng.random(data.votes.label.shape).argsort(axis=1)
        for k in (3, 5, 7, 9):
            scores, steps = aggregate(data.votes.subset(order[:, :k]))
            accuracy = [expected_correct(v, data.gold).mean() for v in scores.values()]
            rows.append((run, k, *accuracy, steps))
    export("overlap", "repeat votes MV WMV DS iterations", rows)


def run() -> None:
    RESULTS.mkdir(exist_ok=True)
    data = load_data()
    describe(data)
    scores, steps = aggregate(data.votes)
    print(f"Dawid-Skene converged in {steps} iterations")
    ties = np.random.default_rng(SEED).integers(2, size=len(data.gold))
    pred = {key: predict(score, ties) for key, score in scores.items()}
    correct = {key: expected_correct(s, data.gold) for key, s in scores.items()}
    rows = []
    for key in METHODS:
        acc, f1, *counts = metrics(data.gold, pred[key])
        rows.append((key, correct[key].mean(), acc, round(f1, 8), *counts))
        print(
            f"{key}: expected accuracy {correct[key].mean():.6f}, "
            f"accuracy {acc:.5f}, macro-F1 {f1:.5f}"
        )
    export("metrics", "method expected_accuracy accuracy macro_f1 TN FP FN TP", rows)

    yes = data.votes.label.sum(axis=1)
    export(
        "predictions",
        "task gold yes MV WMV DS WMV_share DS_p1",
        zip(
            data.task,
            data.gold,
            yes,
            *pred.values(),
            scores["WMV"].round(8),
            scores["DS"].round(8),
            strict=True,
        ),
    )
    split_rows = []
    for support in range(5, 11):
        mask = np.maximum(yes, 10 - yes) == support
        hits = [values[mask].sum() for values in correct.values()]
        split_rows.append((support, mask.sum(), *hits))
    export("agreement", "majority_size items MV_hits WMV_hits DS_hits", split_rows)
    differences(data.batch, correct)
    calibration(data, scores)
    overlap_experiment(data)


if __name__ == "__main__":
    run()
