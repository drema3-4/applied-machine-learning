"""Ask Qwen only about sentences with unexplained capitalized words."""

import re
from collections.abc import Iterator

from corpus import annotate
from ner import Pair, Sample, locate
from polza import QWEN, Client
from prompts import EN, FORMAT, numbered


def uncertain(row: Sample) -> bool:
    spans = annotate(row.text)
    words = list(re.finditer(r"[А-Яа-яЁё]+(?:[’'-][А-Яа-яЁё]+)*", row.text))
    # Capitalization at the beginning alone is weak evidence for a name.
    return any(
        m[0][0].isupper() and not any(a <= m.start() < b for _, a, b in spans)
        for m in words[1:]
    )


def selected(rows: list[Sample]) -> Iterator[list[Sample]]:
    pending = [r for r in rows if r.split == "test" and uncertain(r)]
    for i in range(0, len(pending), 4):
        yield pending[i : i + 4]


def combine(row: Sample, extra: list[Pair]) -> list[Pair]:
    # Preserve dictionary tags unless the model recovers a longer mention.
    spans = annotate(row.text)
    for pair in extra:
        try:
            label, a, b = locate(row.text, *pair)
        except ValueError:
            continue
        overlap = [s for s in spans if a < s[2] and s[1] < b]
        if not overlap or (
            len(overlap) == 1
            and a <= overlap[0][1]
            and b >= overlap[0][2]
            and b - a > overlap[0][2] - overlap[0][1]
        ):
            spans = [s for s in spans if s not in overlap] + [(label, a, b)]
    return [
        (label, row.text[a:b])
        for label, a, b in sorted(spans, key=lambda s: s[1])
    ]


def run_cascade(client: Client, rows: list[Sample]) -> None:
    for i, batch in enumerate(selected(rows)):
        client.complete(f"cascade/{i}", QWEN, EN + FORMAT, numbered(batch))
