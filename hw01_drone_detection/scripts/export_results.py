"""Export the eight verified runs as small tables, without importing Torch."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def save_table(path: Path, rows: list[dict]) -> None:
    """Write column names once, preserving numeric precision."""
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_series(series: Path) -> None:
    """Check the archive manifest and the eight weights frozen before testing."""
    checksums = {}
    for line in (series / "SHA256SUMS").read_text("utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = (series / name).resolve()
        if not path.is_relative_to(series.resolve()):
            raise ValueError(name)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {name}")
        checksums[name] = digest
    frozen = json.loads((series / "frozen.json").read_text("utf8"))
    for i in range(1, 9):
        run = f"{i:02d}"
        if frozen[run] != checksums[f"{run}/best.pt"]:
            raise ValueError(f"Unexpected checkpoint: {run}")
    print(f"SHA-256: {len(checksums)} files verified")


def export(series: Path, output: Path) -> None:
    """Extract validation histories, test counts and teacher exposure from the logs."""
    verify_series(series)
    with (series / "summary.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if [row["run_id"] for row in rows] != [f"{i:02d}" for i in range(1, 9)]:
        raise ValueError("Expected runs 01 through 08 in order")
    curves, teachers = [], []
    for row in rows:
        run = row["run_id"]
        folder = series / run
        test = json.loads((folder / "test.json").read_text("utf8"))
        if row["status"] != "complete" or row["split"] != "test" or row["synthetic"] != "False":
            raise ValueError(f"Incomplete or synthetic run: {run}")
        for key in ("map50_95", "ap50", "threshold", "precision", "recall"):
            if float(row[key]) != test[key]:
                raise ValueError(f"Mismatch in {run}: {key}")
        row.update({name: test[name] for name in ("tp", "fp", "fn", "frames", "objects")})
        used = []
        history = []
        with (folder / "events.jsonl").open(encoding="utf8") as events:
            for line in events:
                event = json.loads(line)
                if event["type"] == "val":
                    history.append(dict(run_id=run, step=event["step"], map50_95=event["map50_95"]))
                elif event["type"] == "train":
                    used.extend(
                        k
                        for k, s in zip(event["keys"], event["sources"], strict=True)
                        if s == "pseudo"
                    )
        best = max(history, key=lambda point: point["map50_95"])
        if (best["step"], best["map50_95"]) != (test["best_step"], float(row["best_val"])):
            raise ValueError(f"Validation maximum differs for {run}")
        curves.extend(history)
        if run in ("04", "08"):
            audit = json.loads((folder / "audit.json").read_text("utf8"))
            teacher = json.loads((folder / "teacher_val.json").read_text("utf8"))
            teachers.append(
                dict(
                    run_id=run,
                    cutoff=teacher["best"]["threshold"],
                    samples=len(used),
                    distinct=len(set(used)),
                    **{key: audit[key] for key in ("frames", "accepted", "tp", "fp", "fn")},
                )
            )
        elif used:
            raise ValueError(f"Unexpected pseudo-label in {run}")
    output.mkdir(exist_ok=True, parents=True)
    save_table(output / "summary.csv", rows)
    save_table(output / "validation.csv", curves)
    save_table(output / "teachers.csv", teachers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path)
    args = parser.parse_args()
    export(args.series, Path("results"))
