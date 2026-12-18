"""Compare operating points on the same DUT frames, retaining selected examples."""

import argparse
import csv
import json
from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

from hw1.metrics import match_frame
from scripts.export_results import save_table

RUNS = ("03", "05", "06")
BINS = ("<16", "16–32", "32–64", "64+")


def load_rows(path: Path) -> dict[str, dict]:
    """Reject duplicate keys instead of silently overwriting detections."""
    rows = {}
    with path.open(encoding="utf8") as file:
        for line in file:
            item = json.loads(line)
            key = item.pop("key")
            if key in rows:
                raise ValueError(f"Duplicate frame: {key}")
            rows[key] = item
    return rows


def size_bin(frame: dict) -> str:
    """Group single targets by the square root of box area after scaling to 640."""
    ((x1, y1, x2, y2),) = frame["boxes"]
    side = sqrt((x2 - x1) * (y2 - y1)) * 640 / max(frame["width"], frame["height"])
    return BINS[sum(side >= edge for edge in (16, 32, 64))]


def detections(pred: dict, truth: list, threshold: float) -> list[dict]:
    """Return all accepted detections in confidence order, with greedy IoU 0.5 matches."""
    boxes = np.asarray(pred["boxes"]).reshape(-1, 4)
    scores = np.asarray(pred["scores"])
    matches = match_frame(boxes, scores, np.asarray(truth))
    order = np.argsort(-scores, kind="stable")
    return [
        dict(box=boxes[i].tolist(), score=score, hit=hit)
        for i, (score, hit) in zip(order, matches, strict=True)
        if score >= threshold
    ]


def compare(version: Path, predictions: Path, results: Path) -> dict[str, dict]:
    """Count all detections and calculate paired recall for single-object frames."""
    truth = load_rows(version / "manifests/test.jsonl")
    with (results / "summary.csv").open(encoding="utf8") as file:
        limits = {r["run_id"]: float(r["threshold"]) for r in csv.DictReader(file)}
    counts = []
    for run in RUNS:
        rows = load_rows(predictions / f"{run}.jsonl")
        if rows.keys() != truth.keys():
            raise ValueError(f"Test split mismatch for {run}")
        tp = fp = fn = 0
        for key, frame in truth.items():
            kept = detections(rows[key], frame["boxes"], limits[run])
            frame[run] = kept
            hits = sum(p["hit"] for p in kept)
            tp += hits
            fp += len(kept) - hits
            fn += len(frame["boxes"]) - hits
        counts.append(dict(run_id=run, threshold=limits[run], tp=tp, fp=fp, fn=fn))
    save_table(results / "local_counts.csv", counts)
    groups = {name: Counter() for name in BINS}
    for frame in truth.values():
        if len(frame["boxes"]) != 1:
            continue
        hits = tuple(any(d["hit"] for d in frame[run]) for run in RUNS)
        group = groups[size_bin(frame)]
        group["frames"] += 1
        for run, hit in zip(RUNS, hits, strict=True):
            group[f"tp_{run}"] += hit
        group["both_03_05"] += hits[0] and hits[1]
    save_table(
        results / "sizes.csv", [dict(size=name, **group) for name, group in groups.items() if group]
    )
    return truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=Path("runs/predictions"))
    args = parser.parse_args()
    output = Path("results")
    frames = compare(args.version, args.predictions, output)
    selected = json.loads((output / "examples.json").read_text("utf8"))
    sample = {key: frames[key] for key in selected}
    (output / "examples.json").write_text(json.dumps(sample, indent=2) + "\n", encoding="utf8")
