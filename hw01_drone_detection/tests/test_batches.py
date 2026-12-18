"""Batch geometry, split isolation and deterministic sampling."""

from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import IO

import numpy as np
import pytest
from PIL import Image

from hw1.augment import transform_sample
from hw1.batches import (
    Geometry,
    Sample,
    Target,
    build_loader,
    collate_samples,
    resize_and_pad,
    restore_boxes,
)


@pytest.fixture
def version(tmp_path: Path) -> Path:
    root = tmp_path / "версия DUT"
    (root / "manifests").mkdir(parents=True)
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)

    def record(split: str, i: int, boxes: list | None) -> dict:
        key = f"{split}/{i:05d}"
        path = f"images/{key}.jpg"
        image = np.zeros((3, 7, 3), dtype=np.uint8)
        image[:, i % 7 :, 0] = 220
        image[:, : i % 7, 2] = 150
        with Image.fromarray(image) as rgb:
            rgb.save(root / path, quality=100, subsampling=0)
        row = dict(key=key, path=path, width=7, height=3)
        if boxes is not None:
            row.update(boxes=boxes, labels=[0] * len(boxes))
        return row

    one = [[1, 0, 3, 2]]
    manifests = {
        "labeled": [
            record("train", 1, one + [[5, 1, 7, 3]]),
            record("train", 2, []),
            *(record("train", i, one) for i in [3, 4, 5]),
        ],
        "unlabeled": [record("train", i, None) for i in [7, 6]],
        "val": [record("val", i, one) for i in [3, 1, 2]],
        "test": [record("test", 1, one)],
    }
    for name, rows in manifests.items():
        (root / f"manifests/{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    (root / "holdout").mkdir()
    (root / "holdout/hidden.jsonl").write_text("Это закрытая разметка", encoding="utf-8")
    return root


def test_reflection_and_letterbox() -> None:
    image = np.arange(63, dtype=np.float32).reshape(3, 3, 7) / 63
    boxes = np.array([[1, 0, 3, 2], [5, 1, 7, 3]], dtype=np.float32)
    target = Target(boxes, np.zeros(2, dtype=np.int64), "manual")
    sample = Sample("train/00001", image, Geometry((7, 3), (7, 3)), target)
    reflected = transform_sample(sample, Random(42), flip_probability=1.0)
    assert reflected.geometry.flipped
    assert reflected.target is not None
    np.testing.assert_array_equal(reflected.image, image[:, :, ::-1])
    np.testing.assert_array_equal(reflected.target.boxes, [[4, 0, 6, 2], [0, 1, 2, 3]])
    np.testing.assert_array_equal(target.boxes, [[1, 0, 3, 2], [5, 1, 7, 3]])

    for original in (sample, reflected):
        resized = resize_and_pad(original, (10, 9))
        assert resized.geometry.scale == (10 / 7, 4 / 3)
        assert resized.geometry.padding == (0, 2)
        assert resized.image.shape == (3, 9, 10)
        assert resized.image.dtype == np.float32
        assert resized.image.flags.c_contiguous
        np.testing.assert_allclose(resized.image[:, :2], 114 / 255)
        np.testing.assert_allclose(resized.image[:, -3:], 114 / 255)
        assert resized.target is not None
        assert original.target is not None
        scaled = original.target.boxes * (10 / 7, 4 / 3, 10 / 7, 4 / 3) + (0, 2, 0, 2)
        np.testing.assert_allclose(resized.target.boxes, scaled)
        np.testing.assert_array_equal(resized.target.labels, target.labels)
        np.testing.assert_allclose(
            restore_boxes(resized.target.boxes, resized.geometry), boxes, atol=1e-6
        )


def test_empty_target_and_no_target(version: Path) -> None:
    train = build_loader(version, "train", size=(10, 9), batch_size=4, flip_probability=1)
    predict = build_loader(version, "predict", size=(10, 9), batch_size=4)
    objects, empty, unlabeled = train.dataset[0], train.dataset[1], predict.dataset[0]
    batch = collate_samples([objects, empty, unlabeled])
    assert batch.keys == ["train/00001", "train/00002", "train/00007"]
    assert batch.targets[0] is not None
    assert batch.targets[0].boxes.shape == (2, 4)
    assert batch.targets[1] is not None
    assert batch.targets[1].boxes.shape == (0, 4)
    assert batch.targets[1].labels.shape == (0,)
    assert batch.targets[1].labels.dtype == np.int64
    assert restore_boxes(batch.targets[1].boxes, batch.geometries[1]).shape == (0, 4)
    assert batch.targets[2] is None


def test_iteration_and_seed(version: Path) -> None:
    opts = dict(size=(9, 9), batch_size=2, seed=42, flip_probability=0.5)
    first = build_loader(version, "train", **opts)
    same = build_loader(version, "train", **opts)
    following = build_loader(version, "train", pass_index=1, **opts)
    forward = list(first)
    assert len(first) == len(forward) == 3
    assert [len(batch.keys) for batch in forward] == [2, 2, 1]
    assert [batch.keys for batch in forward] == [batch.keys for batch in first]
    assert [batch.keys for batch in forward] != [batch.keys for batch in following]
    for index in reversed(range(len(first.dataset))):
        left, right = first.dataset[index], same.dataset[index]
        assert left.geometry == right.geometry
        np.testing.assert_array_equal(left.image, right.image)

    for mode, keys in (
        ("val", ["val/00003", "val/00001", "val/00002"]),
        ("test", ["test/00001"]),
        ("predict", ["train/00007", "train/00006"]),
    ):
        for pass_index in (0, 1):
            batches = list(build_loader(version, mode, pass_index=pass_index, **opts))
            assert [key for batch in batches for key in batch.keys] == keys
            assert not any(geo.flipped for batch in batches for geo in batch.geometries)


def test_pseudo_targets_and_manifest_isolation(
    version: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = []
    original_open = Path.open

    def tracked_open(path: Path, *args: object, **kwargs: object) -> IO:
        opened.append(path.relative_to(version))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    target = Target(
        np.array([[0, 0, 7, 3]], dtype=np.float32),
        np.zeros(1, dtype=np.int64),
        "pseudo",
    )
    opts = dict(size=(14, 14), batch_size=2)
    train = build_loader(version, "train", **opts)
    assert opened == [Path("manifests/labeled.jsonl")]
    assert len(train.dataset) == 5

    opened.clear()
    loader = build_loader(version, "train", pseudo_targets={"train/00006": target}, **opts)
    assert opened == [
        Path("manifests/labeled.jsonl"),
        Path("manifests/unlabeled.jsonl"),
    ]
    assert len(loader.dataset) == 6
    row = loader.dataset[-1]
    assert row.key == "train/00006"
    assert row.target is not None and row.target.source == "pseudo"
    np.testing.assert_allclose(restore_boxes(row.target.boxes, row.geometry), target.boxes)

    with pytest.raises(ValueError, match="только в unlabeled"):
        build_loader(version, "train", pseudo_targets={"train/00001": target}, **opts)
    with pytest.raises(ValueError, match="непустая цель"):
        empty = Target(target.boxes[:0], target.labels[:0], "pseudo")
        build_loader(version, "train", pseudo_targets={"train/00006": empty}, **opts)
    with pytest.raises(ValueError, match="в режиме train"):
        build_loader(version, "predict", pseudo_targets={"train/00006": target}, **opts)


@pytest.mark.parametrize(
    ("name", "mode", "change", "error"),
    [
        ("labeled", "train", {"path": "holdout/hidden.jsonl"}, "ключ, путь"),
        ("labeled", "train", {"width": 8}, "Размер train/00001"),
        (
            "labeled",
            "train",
            {"boxes": [[1, 0, 9, 3]], "labels": [0]},
            "Недопустимые рамки",
        ),
        ("unlabeled", "predict", {"boxes": [], "labels": []}, "найдена разметка"),
    ],
)
def test_rejects_bad_manifest_rows(
    version: Path, name: str, mode: str, change: dict, error: str
) -> None:
    path = version / f"manifests/{name}.jsonl"
    first, *rest = path.read_text("utf-8").splitlines()
    path.write_text("\n".join([json.dumps(json.loads(first) | change), *rest]), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        loader = build_loader(version, mode, size=(10, 9), batch_size=1)
        loader.dataset[0]
