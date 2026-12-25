"""Rebuild the anonymized RTE files from a pinned research snapshot."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

BASE = Path(__file__).resolve().parent
SOURCE = (
    "https://raw.githubusercontent.com/copenlu/aggregating-crowd-annotations-ood/"
    "eecaa50a32e11f205f40a0961b5f286e3e33f110/data/RTE/"
)
DIGESTS = {
    "rte.standardized.tsv": (
        "3187c5de59b9b9c596d490d25b5f5f108090a35cbdd10e81f21e6d1939d6ba79"
    ),
    "rte1.tsv": "f59dfe1ceac428c63b463b4b6df41341e22e07faac8602aa83c5e7298908a80f",
}


def source_rows(name: str) -> list[list[str]]:
    """Check cached and freshly downloaded files before parsing them."""
    path = BASE / ".cache" / name
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(SOURCE + name, timeout=45) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    return [line.split("\t") for line in content.decode().splitlines()[1:]]


def prepare() -> None:
    texts = source_rows("rte1.tsv")
    reference = {int(t): (int(g == "TRUE"), kind) for t, g, kind, _, _ in texts}
    rows = source_rows("rte.standardized.tsv")
    workers = {w: i for i, w in enumerate(sorted({row[1] for row in rows}))}
    assignments: dict[str, set[int]] = defaultdict(set)
    votes: dict[tuple[int, int], int] = {}
    for assignment, worker, raw_id, label, gold in rows:
        task = int(raw_id)
        key = (task, workers[worker])
        if key in votes or label not in {"0", "1"}:
            raise ValueError(f"Invalid or duplicate vote at {key}")
        if int(gold) != reference[task][0]:
            raise ValueError(f"Conflicting reference for {task}")
        votes[key] = int(label)
        assignments[assignment].add(task)

    # Each batch is the same set of 20 items assigned to ten people.
    batches = sorted({tuple(sorted(tasks)) for tasks in assignments.values()})
    batch_ids = {t: i for i, tasks in enumerate(batches) for t in tasks}
    if len(batches) != 40 or any(len(b) != 20 for b in batches):
        raise ValueError("Unexpected assignment structure")
    if len(reference) != 800 or batch_ids.keys() != reference.keys():
        raise ValueError("Batches must partition the 800 reference items")
    if len(workers) != 164 or len(votes) != 8000:
        raise ValueError("Unexpected number of workers or votes")

    output = BASE / "data"
    output.mkdir(exist_ok=True)
    with (output / "items.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("task", "batch", "gold", "category"))
        for task in sorted(reference):
            writer.writerow((task, batch_ids[task], *reference[task]))
    with (output / "votes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("task", "worker", "label"))
        for (task, worker), label in sorted(votes.items()):
            writer.writerow((task, worker, label))


if __name__ == "__main__":
    prepare()
