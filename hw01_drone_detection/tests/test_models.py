"""Detector input formats, weight validation and gradient checks."""

from pathlib import Path

import numpy as np
import pytest

from hw1.batches import Batch, Geometry, Target

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("ultralytics")
from hw1.models import WEIGHTS, build_detector, faster, prediction, yolo  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture
def batch() -> Batch:
    boxes = np.array([[0, 0, 64, 32], [32, 16, 96, 64]], dtype=np.float32)
    return Batch(
        [np.zeros((3, 64, 128), np.float32) for _ in range(2)],
        [
            Target(boxes, np.zeros(2, dtype=np.int64), "manual"),
            Target(boxes[:0], np.zeros(0, dtype=np.int64), "manual"),
        ],
        ["train/00001", "train/00002"],
        [Geometry((128, 64), (128, 64))] * 2,
    )


def test_target_formats(batch: Batch) -> None:
    y = yolo.pack_targets(batch, CPU)
    assert y["img"].shape == (2, 3, 64, 128)
    assert y["batch_idx"].tolist() == [0, 0]
    assert y["cls"].tolist() == [[0], [0]]
    np.testing.assert_allclose(
        y["bboxes"].numpy(), [[0.25, 0.25, 0.5, 0.5], [0.5, 0.625, 0.5, 0.75]]
    )
    f = faster.pack_targets(batch, CPU)
    assert f[0]["labels"].tolist() == [1, 1]
    assert f[1]["boxes"].shape == (0, 4)
    np.testing.assert_array_equal(f[0]["boxes"].numpy(), batch.targets[0].boxes)
    batch.targets[0] = batch.targets[1]
    assert yolo.pack_targets(batch, CPU)["bboxes"].shape == (0, 4)
    batch.targets[0] = None
    for module in (faster, yolo):
        with pytest.raises(ValueError, match="разметка"):
            module.pack_targets(batch, CPU)


def test_predictions() -> None:
    geo = Geometry((64, 32), (128, 128), (2.0, 2.0), (0, 32))
    result = prediction(
        torch.tensor([[0.0, 0.0, 6.0, 20.0], [0.0, 32.0, 128.0, 96.0]]),
        torch.tensor([0.1, 0.9]),
        geo,
    )
    assert result.labels.tolist() == [0]
    np.testing.assert_allclose(result.scores, [0.9])
    np.testing.assert_allclose(result.boxes, [[0, 0, 64, 32]])


def test_invalid_weights(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        build_detector("yolo11n", path)


@pytest.mark.weights
@pytest.mark.parametrize("name", ["yolo11n", "faster"])
def test_adapter(name: str, batch: Batch) -> None:
    torch.manual_seed(42)
    file = Path(__file__).resolve().parents[1] / "weights" / WEIGHTS[name][0].split("/")[-1]
    if not file.is_file():
        pytest.skip("Run check-models to download the COCO weights first.")
    adapter = build_detector(name, file)
    model = adapter.model.train()
    groups = adapter.parameter_groups()
    assert len(groups) == 5
    assert sum(p.numel() for group in groups.values() for p in group) == sum(
        p.numel() for p in model.parameters()
    )
    shapes = []
    if name == "faster":
        model.backbone.register_forward_pre_hook(
            lambda module, args: shapes.append(args[0].shape[-2:])
        )
    loss, parts = adapter.loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert loss.item() == pytest.approx(sum(parts.values()), rel=1e-5)
    loss.backward()
    for group, params in groups.items():
        if group != "fixed":
            assert any(p.grad is not None for p in params)
    model.eval()
    outputs = adapter.predict(batch)
    assert len(outputs) == 2
    if name == "faster":
        assert shapes == [(64, 128), (64, 128)]
    for row in outputs:
        assert row.boxes.shape == (len(row.scores), 4)
        assert np.all(row.labels == 0)
        assert np.all(row.boxes >= 0) and np.all(row.boxes <= [128, 64, 128, 64])


def test_check_models_report(tmp_path: Path, batch: Batch, monkeypatch: pytest.MonkeyPatch) -> None:
    from hw1 import check_models as check

    monkeypatch.setattr(check, "build_loader", lambda *args, **kwargs: [batch])
    monkeypatch.setattr(
        check, "_check", lambda *args: {"groups": {"head": 1}, "gradient_norms": {"head": 2.0}}
    )
    first = check.check_models(tmp_path, tmp_path / "version", "cpu")
    second = check.check_models(tmp_path, tmp_path / "version", "cpu")
    assert first != second
    for folder in (first, second):
        assert (folder / "summary.json").is_file()
        assert "yolo11n" in (folder / "check.log").read_text("utf8")
        (folder / "check.log").rename(folder / "closed.log")
