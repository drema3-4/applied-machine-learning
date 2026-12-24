"""Recompute the benchmark from the saved API responses without a network."""

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from statistics import median

from cascade import combine, selected
from chart import render
from experiment import BATCH, best_prompt, groups, variants
from ner import (
    LABELS,
    RESULTS,
    ROOT,
    Counts,
    Pair,
    Sample,
    load_samples,
    score,
)
from polza import MINI, NANO, QWEN, read_log, request_data
from prompts import decode, numbered

# Snapshot of top_provider.pricing in RUB per million tokens, 2026-12-24.
RATES = {
    NANO: (12.37294, 49.49176),
    MINI: (49.49176, 197.96704),
    QWEN: (11.135646, 37.11882),
}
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
]


@dataclass
class Prediction:
    entities: list[Pair]
    malformed: int = 0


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
    by_name = {c["name"]: c["output"] for c in calls if "output" in c}
    if len(by_name) != sum("output" in c for c in calls):
        raise ValueError(f"Duplicated predictions for {tag}")
    configs = variants(rows)
    configs.update(
        early=configs["en"], late=configs["en"], cascade=configs["qwen"]
    )
    if tag == "gepa":
        configs[tag] = (NANO, best_prompt(directory), BATCH)
    model, prompt, _ = configs[tag]
    hashes = {c["name"]: c["hash"] for c in calls if "output" in c}
    found = {}
    for i, batch in enumerate(batches):
        name = f"{tag}/{i}"
        if (
            hashes[name]
            != request_data(name, model, prompt, numbered(batch))[1]
        ):
            raise ValueError(f"Stale response: {name}")
        values, bad = decode(
            by_name[name], len(batch), tag == "compact", repair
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


def evaluate(
    rows: list[Sample],
    out: Path,
    partial: bool = False,
    directory: Path = RESULTS,
) -> None:
    calls = read_log(directory / "calls.jsonl")
    test = [r for r in rows if r.split == "test"]
    summaries = []
    classes = []
    details = []
    blocks = {}
    for tag in TAGS:
        subset = [
            c
            for c in calls
            if c["name"].startswith(tag.removesuffix("_repaired") + "/")
        ]
        if not subset and tag == "late":
            continue
        try:
            pred = predictions(tag, rows, subset, directory)
        except KeyError:
            if partial:
                continue
            raise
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
        for label in LABELS:
            by_class = sum(
                (score(row, pred[row.id].entities, label) for row in test),
                Counts(),
            )
            classes.append(dict(method=tag, label=label, **metrics(by_class)))
        stats = usage(subset)
        summaries.append(
            dict(
                method=tag,
                malformed=sum(p.malformed for p in pred.values()),
                **metrics(sum(counts, Counts())),
                **stats,
            )
        )
    for summary in summaries:
        tag = summary["method"]
        if "en" in blocks:
            lo, hi = bootstrap(blocks[tag], blocks["en"])
            summary.update(delta_low=lo, delta_high=hi)
        print(
            tag,
            summary["f1"],
            summary["tokens"],
            summary["seconds"],
            summary["rub"],
        )
    out.mkdir(exist_ok=True, parents=True)
    save_csv(out / "metrics.csv", summaries)
    save_csv(out / "classes.csv", classes)
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in details),
        encoding="utf8",
    )
    costs = [
        dict(stage=s, **usage(subset))
        for s, subset in [
            (
                "gepa_search",
                [c for c in calls if c["name"].startswith("tune/")],
            ),
            (
                "evaluation",
                [c for c in calls if not c["name"].startswith("tune/")],
            ),
            ("total", calls),
        ]
    ]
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
