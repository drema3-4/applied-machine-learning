"""Detection matching, AP interpolation and report output."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

from hw1.check_report import demo_series, sample
from hw1.metrics import Policy, audit_pseudo, evaluate
from hw1.report import build_report, collect

A = [0, 0, 10, 10]
B = [20, 20, 30, 30]


def score(
    pred: Sequence[Sequence[float]], truth: Sequence[Sequence[float]], scores: Sequence[float]
) -> dict:
    return evaluate({"a": sample(pred, scores)}, {"a": sample(truth)}, Policy(0.5))


def test_perfect_and_boundary() -> None:
    result = score([B, A], [A, B], [0.7, 0.8])
    assert all(result[k] == 1 for k in ("map50_95", "ap50", "precision", "recall"))
    half = score([[0, 0, 5, 10]], [A], [0.5])
    assert half["ap50"] == 1 and half["map50_95"] == pytest.approx(0.1)


def test_false_duplicate_missed() -> None:
    result = score([A, B], [A], [0.4, 0.9])
    assert result["ap50"] == pytest.approx(0.5)
    assert result["precision"] == result["recall"] == 0
    duplicate = score([A, A], [A, B], [0.8, 0.7])
    assert duplicate["precision"] == duplicate["recall"] == 0.5
    assert duplicate["tp"] == duplicate["fp"] == duplicate["fn"] == 1
    assert duplicate["ap50"] == pytest.approx(51 / 101)


def test_empty() -> None:
    empty = score([], [], [])
    assert empty["precision"] is empty["recall"] is empty["ap50"] is None
    assert empty["notes"]
    assert score([A], [], [0.9])["fp"] == 1
    assert score([], [A], [])["map50_95"] == 0


def test_invalid() -> None:
    with pytest.raises(ValueError):
        evaluate({}, {"a": sample([])}, Policy(0.5))
    with pytest.raises(ValueError):
        score([[1, 0, 0, 2]], [A], [0.8])
    with pytest.raises(ValueError):
        score([A], [A], [float("nan")])


def test_pool() -> None:
    audit = audit_pseudo({"a": sample([A], source="pseudo")}, {"a": sample([A]), "b": sample([B])})
    assert audit["coverage"] == audit["recall"] == 0.5 and audit["precision"] == 1


def test_report(tmp_path: Path) -> None:
    series = demo_series(tmp_path)
    folder = build_report(tmp_path, series)
    with (folder / "summary.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert [r["run_id"] for r in rows] == [f"{i:02}" for i in range(1, 9)]
    assert all(
        r["status"] == "complete" and r["map50_95"] and r["synthetic"] == "True" for r in rows
    )
    scenarios = [
        "Базовое дообучение",
        "Разморозка со снижением LR",
        "Разморозка со снижением LR + аугментация",
        "Разморозка со снижением LR + аугментация + псевдометки",
    ]
    assert [row["scenario"] for row in rows] == scenarios * 2
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert all(report.count(f"| {scenario} |") == 2 for scenario in scenarios)
    assert rows[3]["pseudo_frames"] == "6" and rows[7]["pseudo_frames"] == "7"
    for name in ("comparison", "learning"):
        with Image.open(folder / (name + ".png")) as image:
            assert image.width > 800 and image.convert("L").getextrema()[0] < 100
    (folder / "01" / "test.json").unlink()
    log = folder / "01" / "events.jsonl"
    event = json.loads(log.read_text().splitlines()[-1])
    with log.open("a") as f:
        for step in (500, 500):
            f.write(json.dumps(dict(event, step=step)) + "\n")
    build_report(tmp_path, series)
    rows, curves = collect(folder)
    assert len(curves["01"]) == 6 and rows[0]["best_step"] == 500
    assert rows[0]["status"] == "no_test" and rows[0]["map50_95"] is None
    with log.open("a") as f:
        f.write(json.dumps(dict(event, series="other")) + "\n")
    with pytest.raises(ValueError, match="Чужой"):
        collect(folder)
