"""Data validation and exact span scoring shared by GEPA and evaluation."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LABELS = ("PER", "LOC", "RACE", "MAGIC", "TITLE")
Pair = tuple[str, str]
Span = tuple[str, int, int]


@dataclass(frozen=True)
class Sample:
    id: str
    split: str
    text: str
    entities: tuple[Pair, ...]


def locate(text: str, label: str, value: str) -> Span:
    """The benchmark excludes ambiguous repeated surfaces."""
    matches = list(
        re.finditer(r"(?<![\w’'-])" + re.escape(value) + r"(?![\w’'-])", text)
    )
    if label not in LABELS or not value.strip() or len(matches) != 1:
        raise ValueError(
            f"Invalid or ambiguous entity {(label, value)} in {text}"
        )
    return label, *matches[0].span()


def load_samples(path: Path = ROOT / "benchmark.jsonl") -> list[Sample]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        data = json.loads(line)
        data["entities"] = tuple(tuple(x) for x in data["entities"])
        row = Sample(**data)
        intervals = sorted(
            locate(row.text, *pair)[1:] for pair in row.entities
        )
        if any(
            a[1] > b[0] for a, b in zip(intervals, intervals[1:], strict=False)
        ):
            raise ValueError(f"Overlapping labels in {row.id}")
        rows.append(row)
    if len({r.id for r in rows}) != len(rows) or len(
        {r.text for r in rows}
    ) != len(rows):
        raise ValueError("Duplicate sample or text")
    if Counter(r.split for r in rows) != {"train": 16, "dev": 16, "test": 48}:
        raise ValueError("Unexpected split sizes")
    return rows


@dataclass(frozen=True)
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.tp + other.tp, self.fp + other.fp, self.fn + other.fn
        )

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp or 1)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn or 1)

    @property
    def f1(self) -> float:
        # A correctly empty batch gets full credit during optimization.
        denom = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denom if denom else 1.0


def score(
    row: Sample, predicted: list[Pair], label: str | None = None
) -> Counts:
    gold = {
        locate(row.text, *p) for p in row.entities if label in (None, p[0])
    }
    hits = errors = 0
    for pair in predicted:
        if label is not None and pair[0] != label:
            continue
        try:
            span = locate(row.text, *pair)
        except ValueError:
            errors += 1
            continue
        if span in gold:
            # A second prediction of the same mention is a false positive.
            hits += 1
            gold.remove(span)
        else:
            errors += 1
    return Counts(hits, errors, len(gold))
