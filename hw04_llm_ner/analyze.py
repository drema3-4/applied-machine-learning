"""Recompute the benchmark from the saved API responses without a network."""

import argparse
import csv
import json
import random
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from statistics import median

from cascade import combine, selected
from chart import render
from experiment import (
    BATCH,
    EXTRA,
    best_prompt,
    groups,
    new_models,
    token_cap,
    variants,
)
from ner import (
    LABELS,
    RESULTS,
    ROOT,
    Counts,
    Pair,
    Sample,
    load_samples,
    locate,
    score,
)
from polza import NANO, RATES, read_log, request_data
from prompts import decode, model_input

TAGS = [
    "legacy",
    "dictionary",
    "ru",
    "single",
    "en",
    "pony",
    "short",
    "compact",
    "few",
    "few_repaired",
    "gepa",
    "qwen",
    "mini",
    "cascade",
    "early",
    "late",
    *EXTRA,
    "vote",
]
VOTERS = tuple(tag for tag in EXTRA if tag != "mini_hints")


class IncompleteRun(ValueError):
    """Raised when an experiment has not received every response yet."""


@dataclass
class Prediction:
    entities: list[Pair]
    malformed: int = 0


def majority(row: Sample, ballots: list[Prediction]) -> Prediction:
    """Count each exact mention at most once per model."""
    votes: Counter[Pair] = Counter()
    for ballot in ballots:
        votes.update(set(ballot.entities))
    chosen = []
    for pair, count in votes.items():
        if count <= len(ballots) // 2:
            continue
        try:
            _, start, _ = locate(row.text, *pair)
        except ValueError:
            continue
        chosen.append((start, pair))
    return Prediction([pair for _, pair in sorted(chosen)])


def predictions(
    tag: str, rows: list[Sample], calls: list[dict], directory: Path = RESULTS
) -> dict[str, Prediction]:
    test = [r for r in rows if r.split == "test"]
    if tag == "legacy":
        source = json.loads(
            (RESULTS / "legacy.json").read_text(encoding="utf-8")
        )
        return {
            r.id: Prediction([tuple(v) for v in source[r.id]]) for r in test
        }
    if tag == "dictionary":
        return {r.id: Prediction(combine(r, [])) for r in test}
    repair = tag == "few_repaired"
    tag = tag.removesuffix("_repaired")
    size = 1 if tag == "single" else BATCH
    batches = (
        list(selected(rows))
        if tag == "cascade"
        else groups(rows, "test", size)
    )
    # Failed attempts affect latency, but only final responses are scored.
    by_name = {c["name"]: c for c in calls if "output" in c}
    if len(by_name) != sum("output" in c for c in calls):
        raise ValueError(f"Duplicated predictions for {tag}")
    configs = variants(rows) | new_models()
    configs.update(
        early=configs["en"], late=configs["en"], cascade=configs["qwen"]
    )
    if tag == "gepa":
        configs[tag] = (NANO, best_prompt(directory), BATCH)
    model, prompt, _ = configs[tag]
    found = {}
    for i, batch in enumerate(batches):
        name = f"{tag}/{i}"
        _, expected = request_data(
            name, model, prompt, model_input(tag, batch), token_cap(model)
        )
        if name not in by_name:
            raise IncompleteRun(f"No saved response for {name}")
        call = by_name[name]
        if call["hash"] != expected:
            raise ValueError(f"Stale response: {name}")
        values, bad = decode(
            call["output"], len(batch), tag == "compact", repair
        )
        for j, (row, entities) in enumerate(zip(batch, values, strict=True)):
            # Count unassigned records once per block.
            found[row.id] = Prediction(entities, bad if j == 0 else 0)
    if tag == "cascade":
        for row in test:
            pred = found.setdefault(row.id, Prediction([]))
            pred.entities = combine(row, pred.entities)
    return found


def usage(calls: list[dict]) -> dict:
    seconds = sorted(c["seconds"] for c in calls)
    total = sum(c["rub"] for c in calls)
    catalogue = 0.0
    for c in calls:
        pin, pout = RATES[c["requested"]]
        catalogue += (
            pin * c.get("input", 0) + pout * c.get("output_tokens", 0)
        ) / 1e6
    tokens_in = sum(c.get("input", 0) for c in calls)
    tokens_out = sum(c.get("output_tokens", 0) for c in calls)
    return dict(
        requests=len(calls),
        blocked=sum(c["status"] == 403 for c in calls),
        rate_limited=sum(c["status"] == 429 for c in calls),
        failed=sum(c["status"] >= 500 for c in calls),
        seconds=round(sum(seconds), 4),
        p50=round(median(seconds), 4) if calls else "",
        p95=seconds[ceil(0.95 * len(seconds)) - 1] if calls else "",
        input=tokens_in,
        output=tokens_out,
        reasoning=sum(c.get("reasoning") or 0 for c in calls),
        tokens=tokens_in + tokens_out,
        rub=round(total, 8),
        catalogue=round(catalogue, 8),
        scenario_20=round(total * 0.8, 8),
    )


def metrics(total: Counts) -> dict:
    return {
        **asdict(total),
        "precision": round(total.precision, 5),
        "recall": round(total.recall, 5),
        "f1": round(total.f1, 5),
    }


def diagnose(
    test: list[Sample],
    pred: dict[str, Prediction],
    dictionary: dict[str, Prediction],
) -> dict[str, int]:
    """Partition missed gold mentions without relaxing the scorer."""
    wrong_type = boundary = missing = uncovered_hits = empty_fp = 0
    for row in test:
        pairs = pred[row.id].entities
        if not row.entities:
            empty_fp += bool(pairs)
        spans = []
        for pair in pairs:
            try:
                spans.append(locate(row.text, *pair))
            except ValueError:
                continue
        for gold in row.entities:
            _, a, b = locate(row.text, *gold)
            if gold in pairs:
                uncovered_hits += gold not in dictionary[row.id].entities
            elif any((a, b) == (x, y) for _, x, y in spans):
                wrong_type += 1
            elif any(a < y and x < b for _, x, y in spans):
                boundary += 1
            else:
                missing += 1
    return dict(
        wrong_type=wrong_type,
        boundary=boundary,
        missing=missing,
        uncovered_hits=uncovered_hits,
        empty_fp=empty_fp,
    )


def bootstrap(values: list[Counts], base: list[Counts]) -> tuple[float, float]:
    # Keep sentences sharing a single model response together.
    rng = random.Random(42)
    deltas = []
    for _ in range(2000):
        indices = rng.choices(range(len(values)), k=len(values))
        a = sum((values[i] for i in indices), Counts())
        b = sum((base[i] for i in indices), Counts())
        deltas.append(a.f1 - b.f1)
    deltas.sort()
    return round(deltas[49], 4), round(deltas[1949], 4)


def save_csv(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(items[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(items)


def series(
    rows: list[Sample], calls: list[dict], directory: Path, partial: bool
) -> Iterator[tuple[str, list[dict], dict[str, Prediction]]]:
    """Reuse the same calls for alternative decoders and voting."""
    test = [r for r in rows if r.split == "test"]
    ballots: list[dict[str, Prediction]] = []
    for tag in TAGS:
        subset = [
            c
            for c in calls
            if c["name"].startswith(tag.removesuffix("_repaired") + "/")
        ]
        if not subset and tag not in {"legacy", "dictionary", "vote"}:
            continue
        if tag == "vote":
            if len(ballots) != len(VOTERS):
                continue
            pred = {
                row.id: majority(row, [b[row.id] for b in ballots])
                for row in test
            }
            subset = [c for c in calls if c["name"].split("/")[0] in VOTERS]
        else:
            try:
                pred = predictions(tag, rows, subset, directory)
            except IncompleteRun:
                if partial:
                    continue
                raise
            if tag in VOTERS:
                ballots.append(pred)
        yield tag, subset, pred


def add_intervals(
    summaries: list[dict], blocks: dict[str, list[Counts]]
) -> None:
    for summary in summaries:
        tag = summary["method"]
        for baseline, prefix in (
            ("en", "delta"),
            ("mini", "vs_mini"),
            ("dictionary", "vs_dictionary"),
        ):
            if baseline not in blocks:
                continue
            lo, hi = bootstrap(blocks[tag], blocks[baseline])
            summary[prefix + "_low"] = lo
            summary[prefix + "_high"] = hi
        print(
            tag,
            summary["f1"],
            summary["tokens"],
            summary["seconds"],
            summary["rub"],
        )


def stage_costs(calls: list[dict]) -> list[dict]:
    # Group raw requests once, even when several methods reuse a response.
    stages: dict[str, list[dict]] = {
        "gepa_search": [],
        "evaluation": [],
        "strong": [],
    }
    for call in calls:
        tag = call["name"].split("/")[0]
        if tag == "tune":
            stages["gepa_search"].append(call)
        elif tag in EXTRA:
            stages["strong"].append(call)
        else:
            stages["evaluation"].append(call)
    stages["total"] = calls
    return [dict(stage=s, **usage(group)) for s, group in stages.items()]


def class_scores(
    tag: str, test: list[Sample], pred: dict[str, Prediction]
) -> Iterator[dict]:
    for label in LABELS:
        by_class = sum(
            (score(row, pred[row.id].entities, label) for row in test),
            Counts(),
        )
        yield dict(method=tag, label=label, **metrics(by_class))


def evaluate(
    rows: list[Sample],
    out: Path,
    partial: bool = False,
    directory: Path = RESULTS,
) -> None:
    calls = read_log(directory / "calls.jsonl")
    if not calls:
        raise ValueError(f"No API log found in {directory}")
    test = [r for r in rows if r.split == "test"]
    summaries = []
    classes = []
    details = []
    errors = []
    dictionary = predictions("dictionary", rows, [])
    blocks: dict[str, list[Counts]] = {}
    for tag, subset, pred in series(rows, calls, directory, partial):
        counts = []
        for row in test:
            p = pred[row.id]
            c = score(row, p.entities) + Counts(fp=p.malformed)
            counts.append(c)
            details.append(
                dict(
                    method=tag,
                    id=row.id,
                    entities=p.entities,
                    bad=p.malformed,
                    **asdict(c),
                )
            )
        blocks[tag] = [
            sum(counts[i : i + BATCH], Counts())
            for i in range(0, len(counts), BATCH)
        ]
        classes.extend(class_scores(tag, test, pred))
        stats = usage(subset)
        errors.append(dict(method=tag, **diagnose(test, pred, dictionary)))
        summaries.append(
            dict(
                method=tag,
                malformed=sum(p.malformed for p in pred.values()),
                **metrics(sum(counts, Counts())),
                **stats,
            )
        )
    add_intervals(summaries, blocks)
    out.mkdir(exist_ok=True, parents=True)
    save_csv(out / "metrics.csv", summaries)
    save_csv(out / "classes.csv", classes)
    save_csv(out / "errors.csv", errors)
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details),
        encoding="utf8",
    )
    costs = stage_costs(calls)
    save_csv(out / "costs.csv", costs)
    render(out)
    print(costs[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--run", type=Path, default=RESULTS)
    args = parser.parse_args()
    path = ROOT / ("reviewed.jsonl" if args.reviewed else "benchmark.jsonl")
    rows = load_samples(path)
    if args.reviewed:
        for a, b in zip(load_samples(), rows, strict=True):
            if (a.id, a.text, a.split) != (b.id, b.text, b.split) or (
                a.split != "test" and a != b
            ):
                raise ValueError("Only test entities may change in a review.")
    out = ROOT / "local" / "partial" if args.partial else args.run
    evaluate(rows, out, args.partial, args.run)


if __name__ == "__main__":
    main()
