"""Build a report from synthetic boxes without Torch or the DUT archives."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np

from hw1.metrics import Policy, audit_pseudo, evaluate
from hw1.report import MODELS
from hw1.storage import write_json


def sample(
    boxes: Sequence[Sequence[float]], scores: Sequence[float] = (), source: str = "manual"
) -> SimpleNamespace:
    """Construct a minimal prediction or target for the metric functions."""
    return SimpleNamespace(
        boxes=np.asarray(boxes).reshape(-1, 4),
        labels=np.zeros(len(boxes), dtype=int),
        scores=np.asarray(scores),
        source=source,
    )


def _simulate(hits: int, offset: int) -> dict:
    truth = {}
    pred = {}
    for i in range(40):
        key = str(i)
        truth[key] = sample([[0, 0, 40, 40]])
        shift = (i * 7 + offset) % 9 if i < hits else 50
        pred[key] = sample([[shift, 0, 40 + shift, 40]], [0.97 - i * 0.01])
    return evaluate(pred, truth, Policy(0.5))


def demo_series(root: Path) -> str:
    """Write eight synthetic runs to a new directory and return its name."""
    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    series = Path(mkdtemp(prefix="check-report-", dir=runs))
    meta = dict(synthetic=True, data_id="synthetic", settings={"seed": 42})
    write_json(series / "series.json", meta)
    for i in range(8):
        rid = f"{i + 1:02d}"
        folder = series / rid
        folder.mkdir()
        common = dict(run_id=rid, series=series.name)
        write_json(folder / "config.json", dict(meta, **common, model=MODELS[i // 4]))
        events = []
        for j in range(1, 7):
            hits = 3 + 3 * j + (i % 4) * 4 + 2 * (i // 4)
            score = _simulate(hits, i + j)
            events.append(dict(common, type="val", step=j * 100, map50_95=score["map50_95"]))
        result = dict(_simulate(hits - 2, i), **common, split="test", best_step=600)
        if rid in {"04", "08"}:
            hidden = {str(k): sample([[0, 0, 40, 40]]) for k in range(10)}
            pseudo = {str(k): sample([[0, 0, 40, 40]], source="pseudo") for k in range(6 + i // 4)}
            audit = audit_pseudo(pseudo, hidden)
            result.update(
                {"pseudo_" + key: audit[key] for key in ("coverage", "precision", "recall")}
            )
            events.append(
                dict(common, type="pseudo", step=300, accepted=len(pseudo), boxes=len(pseudo))
            )
        (folder / "events.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf8"
        )
        write_json(folder / "status.json", dict(phase="complete", step=600))
        write_json(folder / "test.json", result)
    return series.name
