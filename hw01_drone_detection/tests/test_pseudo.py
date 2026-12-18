"""Teacher selection, manifest validation and BatchNorm calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hw1.batches import Batch, build_loader

torch = pytest.importorskip("torch")
from hw1.models import Prediction  # noqa: E402
from hw1.pseudo import (  # noqa: E402
    EmptyPseudoError,
    Policy,
    checkpoint_hash,
    generate_pseudo,
    select_predictions,
    verify_manifest,
)


@pytest.fixture
def version(tmp_path: Path) -> Path:
    root = tmp_path / "v1"
    (root / "manifests").mkdir(parents=True)
    (root / "images/train").mkdir(parents=True)
    rows = []
    for i in range(2):
        key = f"train/{i:05d}"
        path = f"images/{key}.jpg"
        Image.new("RGB", (10, 5)).save(root / path)
        rows.append(json.dumps(dict(path=path, key=key, width=10, height=5)))
    (root / "manifests/unlabeled.jsonl").write_text("\n".join(rows), encoding="utf8")
    (root / "manifests/labeled.jsonl").write_text("", encoding="utf8")
    return root


class Teacher:
    name = "yolo11n"

    def __init__(self) -> None:
        self.model = torch.nn.Sequential(torch.nn.Linear(1, 1))
        self.model[0].eval()
        self.calls = 0
        self.fail = False
        self.empty = False

    def predict(self, batch: Batch) -> list[Prediction]:
        assert not self.model.training and not torch.is_grad_enabled()
        assert batch.targets == [None]
        self.calls += 1
        if self.fail and self.calls == 2:
            raise RuntimeError("Обрыв")
        if self.empty or self.calls == 2:
            return [Prediction(np.zeros((0, 4)), np.array([]), np.array([]))]
        return [Prediction(np.array([[0, 1, 7, 5]]), np.array([0]), np.array([0.8]))]


def test_selection() -> None:
    pred = Prediction(
        np.array([[0, 1, 7, 5]] * 5 + [[1, 1, 11, 4], [1, 1, 1, 3]]),
        np.array([0, 0, 1, 0, 0, 0, 0]),
        np.array([0.5, 0.8, 0.9, 0.3, float("nan"), 1.0, 1.0]),
    )
    items, counts = select_predictions(pred, Policy("04", 0.5), (10, 5))
    assert len(items) == 1 and items[0]["score"] == 0.8
    assert counts == dict(duplicate=1, geometry=2, invalid_score=1, low_score=1, **{"class": 1})
    for run in ("01", "02", "03", "05", "06", "07"):
        with pytest.raises(ValueError):
            Policy(run, 0.5)


def test_manifest(version: Path, tmp_path: Path) -> None:
    teacher = Teacher()
    loader = build_loader(version, "predict", size=(8, 8), batch_size=1)
    output = tmp_path / "04"
    with pytest.raises(ValueError):
        generate_pseudo(teacher, loader, Policy("08", 0.5), tmp_path / "08")
    info = generate_pseudo(teacher, loader, Policy("04", 0.5), output)
    assert info["accepted"] == info["skipped"] == 1
    assert teacher.model.training and not teacher.model[0].training
    path = output / "pseudo.jsonl"
    digest = checkpoint_hash(output / "teacher.pt")

    def verify(run: str = "04", sha: str = digest) -> dict:
        return verify_manifest(path, version.name, run, sha, version=version, threshold=0.5)

    targets = verify()
    assert list(targets) == ["train/00000"]
    train = build_loader(version, "train", size=(10, 5), batch_size=2, pseudo_targets=targets)
    assert len(train.dataset) == 1 and train.dataset[0].target.source == "pseudo"
    with pytest.raises(ValueError):
        verify("08")
    with pytest.raises(ValueError):
        verify(sha="0" * 64)
    with pytest.raises(FileExistsError):
        generate_pseudo(teacher, loader, Policy("04", 0.5), output)
    original = path.read_bytes()
    path.write_bytes(original.replace(b"7.0", b"8.0"))
    with pytest.raises(ValueError):
        verify()
    lines = original.splitlines()
    footer = json.loads(lines[-1])
    footer["skipped"] = 123
    path.write_bytes(b"\n".join([*lines[:-1], json.dumps(footer).encode()]))
    with pytest.raises(ValueError, match="счётчиков"):
        verify()
    path.write_bytes(original.splitlines()[0])
    with pytest.raises(ValueError):
        verify()


@pytest.mark.parametrize("fail", [True, False])
def test_failure(version: Path, tmp_path: Path, fail: bool) -> None:
    teacher = Teacher()
    teacher.fail = fail
    teacher.empty = not fail
    output = tmp_path / "04"
    loader = build_loader(version, "predict", size=(8, 8), batch_size=1)
    with pytest.raises(RuntimeError if fail else EmptyPseudoError):
        generate_pseudo(teacher, loader, Policy("04", 0.5), output)
    assert teacher.model.training and not teacher.model[0].training
    assert (output / "teacher.pt").is_file()
    assert not (output / "pseudo.jsonl").exists()
    assert (output / "needs_review.json").exists() == (not fail)


def test_calibration_matches() -> None:
    from hw1.metrics import match_frame

    boxes = np.array([[0, 0, 10, 5], [0, 0, 5, 5], [4, 4, 5, 5]])
    scores = np.array([0.6, 0.9, 0.3])
    truth = np.array([[0, 0, 10, 5]])
    assert match_frame(boxes, scores, truth) == [(0.9, True), (0.6, False), (0.3, False)]
    assert not any(hit for _, hit in match_frame(boxes, scores, truth[:0]))


def test_bn_refresh(version: Path) -> None:
    from hw1.calibration import refresh_batch_norm

    class Tiny:
        def __init__(self) -> None:
            self.model = torch.nn.Sequential(torch.nn.BatchNorm2d(3), torch.nn.BatchNorm2d(3))
            self.model[1].eval()

        def loss(self, batch: Batch) -> None:
            assert not torch.is_grad_enabled()
            self.model(torch.tensor(np.stack(batch.images)))

    trainer = Tiny()
    first, second = trainer.model
    before = first.weight.detach().clone()
    path = version / "manifests"
    rows = [
        dict(json.loads(line), boxes=[[0, 0, 10, 5]], labels=[0])
        for line in (path / "unlabeled.jsonl").read_text().splitlines()
    ]
    (path / "labeled.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    loader = build_loader(version, "train", size=(10, 5), batch_size=1)
    assert refresh_batch_norm(trainer, loader, 2) == 1
    assert first.num_batches_tracked.item() == 2 and second.num_batches_tracked.item() == 0
    assert first.momentum == 0.1 and first.training and not second.training
    assert torch.equal(before, first.weight) and first.weight.grad is None
