"""VOC validation, duplicate handling and dataset integrity."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from hw1.prepare import (
    Record,
    dataset_identity,
    iter_pairs,
    prepare_dataset,
    resolve_duplicates,
    split_train,
)


def test_audit_and_isolation(archives: Path, tmp_path: Path) -> None:
    output = prepare_dataset(archives, tmp_path / "data")
    with (output / "audit.csv").open(encoding="utf8") as file:
        audit = {r["split"] + "/" + r["stem"]: r for r in csv.DictReader(file)}
    assert len(audit) == 14
    assert audit["train/00001"]["kept"] == "test/00002"
    assert audit["val/00001"]["status"] == "accepted"
    assert "empty_xml" in audit["train/00002"]["reasons"]
    assert "invalid_geometry" in audit["train/00003"]["reasons"]
    assert "invalid_geometry" in audit["train/00004"]["reasons"]
    assert "ParseError" in audit["val/00002"]["reasons"]
    items = [
        json.loads(line)
        for p in (output / "manifests").glob("*.jsonl")
        for line in p.read_text().splitlines()
    ]
    assert len({r["sha256"] for r in items}) == len(items) == 9
    hidden = json.loads((output / "holdout/hidden.jsonl").read_text())
    public = json.loads((output / "manifests/unlabeled.jsonl").read_text())
    assert "boxes" not in public and "labels" not in public
    assert public["key"] == hidden["key"]
    assert hidden["boxes"] == [[0, 0, 20, 10]]


def test_version_and_integrity(archives: Path, tmp_path: Path) -> None:
    data = tmp_path / "data"
    version = prepare_dataset(archives, data)
    expected, identity, _ = dataset_identity(data)
    assert version == expected
    assert identity["seed"] == 42
    assert prepare_dataset(archives, data) == version
    other = prepare_dataset(archives, tmp_path / "copy")
    assert version.name == other.name
    assert (version / "summary.json").read_bytes() == (other / "summary.json").read_bytes()
    assert prepare_dataset(archives, data, seed=1) != version
    (version / "manifests/test.jsonl").write_text("")
    with pytest.raises(ValueError, match="Контрольная сумма"):
        prepare_dataset(archives, data)


def test_conflict_requires_valid_decision() -> None:
    def pair() -> list[Record]:
        return [
            Record(s, "00001", "abc", (10, 10), boxes=[(0, 0, x, 8)])
            for s, x in [("train", 8), ("test", 9)]
        ]

    rows = pair()
    resolve_duplicates(rows, {})
    assert all(r.status == "excluded" for r in rows)
    decision = {"action": "keep", "sha256": "abc", "reason": "тест"}
    rows = pair()
    resolve_duplicates(rows, {"test/00001": decision})
    assert rows[0].kept == "test/00001" and rows[0].status == "duplicate"
    with pytest.raises(ValueError, match="Устаревший"):
        resolve_duplicates(pair(), {"test/00001": dict(decision, sha256="wrong")})
    with pytest.raises(ValueError, match="Конфликт"):
        resolve_duplicates(pair(), {"train/00001": decision})


def test_split_order(archives: Path) -> None:
    records = list(iter_pairs(archives))
    resolve_duplicates(records, {})
    assert split_train(records, 42) == split_train(records[::-1], 42)


def test_unsafe_archive(archives: Path, tmp_path: Path) -> None:
    with ZipFile(archives / "train.zip", "a") as archive:
        archive.writestr("../bad.txt", "invalid")
    with pytest.raises(ValueError, match="недопустимый путь"):
        list(iter_pairs(archives))
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_dataset(archives, tmp_path / "data")
    assert not (tmp_path / "bad.txt").exists()
