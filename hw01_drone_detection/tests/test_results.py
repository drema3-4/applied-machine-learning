"""Checkpoint integrity, restart behavior and the eight-run evaluation protocol."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw1.batches import Batch, build_loader
from hw1.storage import series_lock

torch = pytest.importorskip("torch")
from hw1 import check_pseudo as pseudo_check  # noqa: E402
from hw1.config import build_stages  # noqa: E402
from hw1.models import Prediction  # noqa: E402
from hw1.results import (  # noqa: E402
    RunState,
    append_metrics,
    record_validation,
    restore_checkpoint,
    save_checkpoint,
)
from hw1.train import start_training, train_step  # noqa: E402


class Tiny:
    """A small CPU detector that makes the training loop testable without weights."""

    name = "yolo11n"

    def __init__(self) -> None:
        self.model = torch.nn.Sequential(*[torch.nn.Linear(1, 1) for _ in range(4)])

    def parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
        return {str(i): list(m.parameters()) for i, m in enumerate(self.model)} | {"fixed": []}

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict]:
        return self.model(torch.ones(1, 1)).square().mean(), {}

    def predict(self, batch: Batch) -> list[Prediction]:
        return [
            Prediction(np.array([[1.0, 1.0, 5.0, 5.0]]), np.array([0]), np.array([0.95]))
            for _ in batch.keys
        ]


@pytest.fixture
def version(tmp_path: Path) -> Path:
    root = tmp_path / "v1"
    (root / "manifests").mkdir(parents=True)
    (tmp_path / "initial").write_bytes(b"weights")
    for name, ids in (("labeled", range(6)), ("val", range(2)), ("unlabeled", range(6, 10))):
        rows = []
        for i in ids:
            split = "val" if name == "val" else "train"
            key = f"{split}/{i:05d}"
            path = f"images/{key}.jpg"
            (root / path).parent.mkdir(exist_ok=True, parents=True)
            Image.new("RGB", (8, 8)).save(root / path)
            row = dict(key=key, width=8, height=8, path=path)
            if name != "unlabeled":
                row.update(boxes=[[1, 1, 5, 5]], labels=[0])
            rows.append(json.dumps(row))
        (root / "manifests" / f"{name}.jsonl").write_text("\n".join(rows))
    return root


def _fresh(version: Path) -> RunState:
    stages = build_stages(("0", "1", "2", "3"), [1, 2, 3, 4], 0.01, 0.5)
    return RunState(
        version.parent / "series" / "04",
        version,
        start_training(Tiny(), stages),
        {"seed": 42},
        version.parent / "initial",
    )


def test_recovery(version: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _fresh(version)
    run.pass_index = 2
    run.position = 1
    event = train_step(None, run.training)
    append_metrics(run, "train", event)
    append_metrics(run, "train", event)
    record_validation(run, 0.6)
    best = (run.folder / "best.pt").read_bytes()
    path = run.folder / "last.pt"

    def draws() -> tuple[float, float, float]:
        return random.random(), np.random.random(), torch.rand(1).item()

    expected = draws()
    append_metrics(run, "late", {})
    fresh = restore_checkpoint(path, _fresh(version))
    assert draws() == expected
    assert (fresh.pass_index, fresh.position, fresh.best_step) == (2, 1, 1)
    assert len((run.folder / "events.jsonl").read_text().splitlines()) == 2
    train_step(None, fresh.training)
    record_validation(fresh, 0.6)
    assert (run.folder / "best.pt").read_bytes() == best
    data = path.read_bytes()

    def fail(*args: object) -> None:
        raise OSError("сбой")

    with monkeypatch.context() as m:
        m.setattr(Path, "replace", fail)
        with pytest.raises(OSError):
            save_checkpoint(fresh)
    assert path.read_bytes() == data
    fresh.training.pending = 1
    with pytest.raises(ValueError):
        save_checkpoint(fresh)
    other = _fresh(version)
    other.settings["seed"] = 11
    with pytest.raises(ValueError, match="settings"):
        restore_checkpoint(path, other)
    journal = run.folder / "events.jsonl"
    journal.write_bytes(b"X" + journal.read_bytes()[1:])
    with pytest.raises(ValueError, match="журнал"):
        restore_checkpoint(path, _fresh(version))
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="сумма"):
        restore_checkpoint(path, _fresh(version))


def test_cursor_and_lock(version: Path) -> None:
    loader = build_loader(
        version, "train", size=(8, 8), batch_size=2, pass_index=3, flip_probability=0.5
    )
    assert [(b.keys, b.geometries) for b in loader.iter_from(1)] == [
        (b.keys, b.geometries) for b in list(loader)[1:]
    ]
    with series_lock(version), pytest.raises(ValueError), series_lock(version):
        pytest.fail("Повторный захват блокировки")
    with series_lock(version):
        pass


@pytest.mark.parametrize("phase", ["generate", "mixed"])
def test_resume_pseudo(
    version: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    monkeypatch.setattr(pseudo_check, "build_detector", lambda *a: Tiny())
    monkeypatch.setattr(pseudo_check, "get_weights", lambda *a: tmp_path / "initial")
    opts = dict(
        seed=42,
        size=8,
        batch_size=2,
        end_steps={"yolo11n": [1, 2, 3, 4]},
        initial_lr=0.01,
        lr_factor=0.5,
        checkpoint_interval=2,
        bn_batches=0,
        val_batches=1,
        thresholds=[0.5],
    )
    folder = tmp_path / "check"

    def run() -> dict:
        return pseudo_check._run(tmp_path, version, "cpu", opts, folder, "04")

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("прерывание")

    with monkeypatch.context() as m:
        m.setattr(
            pseudo_check, "generate_pseudo" if phase == "generate" else "collate_samples", fail
        )
        with pytest.raises(RuntimeError, match="прерывание"):
            run()
    assert json.loads((folder / "04/status.json").read_text())["phase"] == phase
    restored = run()
    assert restored["mixed_step"]["step"] == 4
    assert run() == restored
    events = [json.loads(line) for line in (folder / "04/events.jsonl").read_text().splitlines()]
    assert [row["step"] for row in events if row["type"] == "train"] == [1, 2, 3, 4]
    assert sum(row["type"] == "pseudo" for row in events) == 1
    (folder / "04/pseudo.jsonl").write_bytes(b"broken")
    with pytest.raises(ValueError, match="псевдометки"):
        run()


def test_evaluate_best(version: Path) -> None:
    from hw1.metrics import Policy
    from hw1.results import evaluate_best, validate_run

    run = _fresh(version)
    train_step(None, run.training)
    val = build_loader(version, "val", size=(8, 8), batch_size=2)
    assert validate_run(run, val, Policy(0.5))["map50_95"] == 1
    train_step(None, run.training)
    run.phase = "complete"
    record_validation(run, 0.7)
    journal = run.folder / "events.jsonl"
    before = journal.read_bytes()
    with pytest.raises(ValueError):
        evaluate_best(_fresh(version), val, Policy(0.5))
    manifests = version / "manifests"
    (manifests / "test.jsonl").write_text(
        (manifests / "val.jsonl").read_text().replace("val/", "test/")
    )
    (version / "images/test").mkdir()
    for i in range(2):
        Image.new("RGB", (8, 8)).save(version / f"images/test/{i:05}.jpg")
    loader = build_loader(version, "test", size=(8, 8), batch_size=2)
    scores = evaluate_best(_fresh(version), loader, Policy(0.5))
    assert scores["best_step"] == 1 and scores["ap50"] == 1
    assert journal.read_bytes() == before
    assert json.loads((run.folder / "test.json").read_text()) == scores


@pytest.fixture
def smoke_data(version: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    from hw1 import experiment
    from hw1.pseudo import checkpoint_hash

    root = version.parent
    checksums = {}
    color = 0
    for path in sorted((version / "manifests").glob("*.jsonl")):
        rows = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            image = version / row["path"]
            color += 15
            Image.new("RGB", (8, 8), (color,) * 3).save(image)
            row["sha256"] = checkpoint_hash(image)
            rows.append(json.dumps(row))
        path.write_text("\n".join(rows))
        checksums[path.relative_to(version).as_posix()] = checkpoint_hash(path)
    (version / "summary.json").write_text(
        json.dumps(dict(data_id=version.name, checksums=checksums))
    )
    (root / "config.toml").write_text("""[smoke]
seed=42
size=8
batch_size=2
labeled=4
unlabeled=2
val=2
end_steps.yolo11n=[1,2,3,5]
end_steps.faster=[1,2,3,5]
teacher_step.yolo11n=4
teacher_step.faster=4
threshold.yolo11n=0.2
threshold.faster=0.4
initial_lr=0.001
lr_factor=0.5
checkpoint_interval=2
bn_batches=0
""")

    def build(name: str, weights: Path) -> Tiny:
        detector = Tiny()
        detector.name = name
        return detector

    monkeypatch.setattr(experiment, "build_detector", build)
    monkeypatch.setattr(experiment, "get_weights", lambda *args: root / "initial")
    threads = torch.get_num_threads()
    yield version
    torch.set_num_threads(threads)


def test_smoke_restart(smoke_data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hw1 import experiment, smoke
    from hw1.check_restart import resume_series
    from hw1.report import collect

    root = smoke_data.parent
    original = experiment._label_pool

    def interrupt(*args: object) -> None:
        original(*args)
        raise InterruptedError

    with monkeypatch.context() as m:
        m.setattr(experiment, "_label_pool", interrupt)
        with pytest.raises(InterruptedError):
            smoke.smoke(root, smoke_data, "cpu")
    (series,) = (root / "runs").iterdir()
    assert (series / "04/pseudo.jsonl").exists()
    resume_series(root, smoke_data, "auto", series.name)
    rows, curves = collect(series)
    assert len(rows) == 8 and all(
        r["status"] == "complete" and r["split"] == "val" and r["map50_95"] == 1 for r in rows
    )
    assert all(len(points) == 5 for points in curves.values())
    starts = json.loads((series / "series.json").read_text())["starts"]
    for i, row in enumerate(rows):
        folder = series / row["run_id"]
        assert not (folder / "test.json").exists()
        config = json.loads((folder / "config.json").read_text())
        assert config["settings"]["initial_hash"] == starts[row["model"]]
        assert config["settings"]["flip_probability"] == (0.5 if i % 4 >= 2 else 0)
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        steps = [e for e in events if e["type"] == "train"]
        assert [e["step"] for e in steps] == [1, 2, 3, 4, 5]
        assert len({e["stage"] for e in steps}) == (1 if i % 4 == 0 else 4)
        mixed_steps = [event for event in steps if "pseudo" in event["sources"]]
        assert [event["step"] for event in mixed_steps] == ([5] if i % 4 == 3 else [])
        for event in mixed_steps:
            assert event["sources"] == ["manual", "pseudo"]
    (series / "04/pseudo.jsonl").write_bytes(b"bad")
    with pytest.raises(ValueError, match="псевдометки"):
        resume_series(root, smoke_data, "auto", series.name)


def test_smoke_integrity(smoke_data: Path) -> None:
    import tomllib

    from hw1.smoke import prepare_subset

    settings = tomllib.loads((smoke_data.parent / "config.toml").read_text())["smoke"]
    subset = prepare_subset(smoke_data, settings)
    assert not (subset / "holdout").exists()
    assert not (subset / "manifests/test.jsonl").exists()
    next((subset / "images/train").glob("*.jpg")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="Повреждён"):
        prepare_subset(smoke_data, settings)


def test_smoke_empty_teacher(smoke_data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hw1 import smoke
    from hw1.report import collect

    root = smoke_data.parent

    def empty(self: Tiny, batch: Batch) -> list[Prediction]:
        return [
            Prediction(np.zeros((0, 4)), np.zeros(0, dtype=int), np.zeros(0)) for _ in batch.keys
        ]

    monkeypatch.setattr(Tiny, "predict", empty)
    with pytest.raises(ValueError, match="Требуется разбор smoke"):
        smoke.smoke(root, smoke_data, "cpu")
    (folder,) = (root / "runs").iterdir()
    rows, _ = collect(folder)
    for row in rows:
        if row["run_id"] in {"04", "08"}:
            assert row["status"] == "needs_review" and row["map50_95"] is None
            assert row["steps"] == 4
            assert (folder / row["run_id"] / "needs_review.json").exists()
            assert not (folder / row["run_id"] / "pseudo.jsonl").exists()
        else:
            assert row["status"] == "complete" and row["map50_95"] == 0


def test_full_cycle(smoke_data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tomllib

    from hw1 import full
    from hw1.report import collect

    version = smoke_data
    root = version.parent
    folder = root / "runs" / "example"
    folder.mkdir(parents=True)
    settings = tomllib.loads((root / "config.toml").read_text())["smoke"]
    settings.update(thresholds=[0.1, 0.5, 0.9], validation_interval=2)
    meta = dict(profile="full", device="cpu", settings=settings, data_id=version.name)
    manifests = version / "manifests"
    (manifests / "test.jsonl").write_text(
        (manifests / "val.jsonl").read_text().replace("val/", "test/")
    )
    (version / "images/test").mkdir()
    for i in range(2):
        Image.new("RGB", (8, 8)).save(version / f"images/test/{i:05}.jpg")
    (version / "holdout").mkdir()
    hidden = []
    for line in (manifests / "unlabeled.jsonl").read_text().splitlines():
        hidden.append(json.dumps(dict(json.loads(line), boxes=[[1, 1, 5, 5]], labels=[0])))
    (version / "holdout/hidden.jsonl").write_text("\n".join(hidden))
    original = full._finalize

    def interrupt(root: Path, version: Path, path: Path, meta: dict) -> None:
        assert len(json.loads((folder / "frozen.json").read_text())) == 8
        if path.name == "02":
            raise InterruptedError
        original(root, version, path, meta)

    with monkeypatch.context() as m:
        m.setattr(full, "_finalize", interrupt)
        with pytest.raises(InterruptedError):
            full._series(root, folder, version, meta, False)
    first = (folder / "01/test.json").stat().st_mtime_ns
    (folder / "02/status.json").unlink()
    assert not (folder / "02/test.json").exists()
    full._series(root, folder, version, meta, True)
    assert first == (folder / "01/test.json").stat().st_mtime_ns
    full.build_report(root, folder.name)
    rows, _ = collect(folder)
    assert len(rows) == 8 and all(
        r["status"] == "complete" and r["split"] == "test" and r["threshold"] == 0.9 for r in rows
    )
    assert [r["run_id"] for r in rows if r["pseudo_recall"] == 1] == ["04", "08"]
    full._checksums(folder)
    assert "04/audit.json" in (folder / "SHA256SUMS").read_text()
    (folder / "01/test.json").write_text("{}")
    with pytest.raises(ValueError, match="Изменён"):
        full._series(root, folder, version, meta, True)


def test_full_guards(tmp_path: Path) -> None:
    from hw1.full import run_full

    with pytest.raises(ValueError, match="ID"):
        run_full(tmp_path, tmp_path, "../outside")
    (tmp_path / "runs/busy").mkdir(parents=True)
    with pytest.raises(ValueError, match="resume"):
        run_full(tmp_path, tmp_path, "busy")
