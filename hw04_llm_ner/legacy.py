"""Reproduce the NLP 3 dictionary baseline with the original code."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import ModuleType

from cascade import combine, selected
from ner import RESULTS, Pair, load_samples

SOURCE_HASH = (
    "4b3f728feee439eb954b84165adfd417805323bee95d4d4f1c0c6c71463f0261"
)


def original(path: Path) -> ModuleType:
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASH:
        raise ValueError("Expected the original prepare_ner_dataset.py")
    spec = importlib.util.spec_from_file_location("previous", path)
    if not spec or not spec.loader:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entities(model: ModuleType, patterns: dict, text: str) -> list[Pair]:
    tokens = model.tokenize(text)
    tags = model.tag_tokens(tokens, patterns)
    pairs = []
    for token, tag in zip(tokens, tags, strict=True):
        # In the original BIO encoding, odd tags start a new mention.
        if tag % 2:
            pairs.append((model.VOCAB_NER_TAGS[tag][2:], token))
        elif tag:
            label, value = pairs[-1]
            pairs[-1] = (label, value + " " + token)
    return pairs


def benchmark(source: Path) -> None:
    old = original(source)
    raw = old.BOOK_PATH.read_text(encoding="utf-8")
    patterns = old.build_patterns(old.normalize_text(raw))
    rows = load_samples()
    test = [row for row in rows if row.split == "test"]
    times = {"legacy": [], "dictionary": [], "routing": []}
    for _ in range(101):
        start = perf_counter()
        predictions = {
            row.id: entities(old, patterns, row.text) for row in test
        }
        times["legacy"].append(perf_counter() - start)
        start = perf_counter()
        for row in test:
            combine(row, [])
        times["dictionary"].append(perf_counter() - start)
        start = perf_counter()
        list(selected(rows))
        times["routing"].append(perf_counter() - start)
    for name, values in times.items():
        print(name, round(median(values) * 1000, 4), "ms")
    (RESULTS / "legacy.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    benchmark(parser.parse_args().source)
