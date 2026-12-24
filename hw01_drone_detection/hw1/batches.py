"""Load DUT frames and preserve the geometry needed to undo preprocessing."""

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from hw1.augment import build_transform

Size = tuple[int, int]
FloatArray = NDArray[np.float32]
ClassArray = NDArray[np.int64]
Mode = Literal["train", "predict", "val", "test"]
_SPLITS = {
    "train": ("labeled", "train"),
    "predict": ("unlabeled", "train"),
    "val": ("val", "val"),
    "test": ("test", "test"),
}
_PAD_VALUE = np.float32(114 / 255)


@dataclass(frozen=True)
class Geometry:
    """Image sizes (width, height), scale factors, left/top padding and flip state."""

    original_size: Size
    size: Size
    scale: tuple[float, float] = (1.0, 1.0)
    padding: tuple[int, int] = (0, 0)
    flipped: bool = False


@dataclass(frozen=True)
class Target:
    """Absolute xyxy boxes of shape (N, 4), class IDs and label source."""

    boxes: FloatArray
    labels: ClassArray
    source: Literal["manual", "pseudo"]


@dataclass(frozen=True)
class Sample:
    """One RGB image in CHW order, scaled to [0, 1], and its optional annotations."""

    key: str
    image: FloatArray
    geometry: Geometry
    target: Target | None


@dataclass(frozen=True)
class Batch:
    """Keep each image aligned with its variable-length targets and geometry."""

    images: list[FloatArray]
    targets: list[Target | None]
    keys: list[str]
    geometries: list[Geometry]


@dataclass(frozen=True)
class _Record:
    key: str
    size: Size
    target: Target | None


def _check_size(size: Size) -> None:
    if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
        raise ValueError(f"Ожидается положительный размер (ширина, высота): {size}")


def _check_target(target: Target, size: Size) -> None:
    boxes, labels = target.boxes, target.labels
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.dtype != np.float32:
        raise ValueError("Ожидаются рамки float32 формы (N, 4)")
    if labels.shape != (len(boxes),) or labels.dtype != np.int64 or np.any(labels != 0):
        raise ValueError("Каждой рамке должен соответствовать класс UAV (int64, 0)")
    width, height = size
    if (
        not np.isfinite(boxes).all()
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > (width, height))
        or np.any(boxes[:, :2] >= boxes[:, 2:])
    ):
        raise ValueError(f"Недопустимые рамки в кадре {size}")


def _manual_target(row: dict, size: Size) -> Target:
    boxes = row["boxes"]
    labels = row["labels"]
    if not isinstance(boxes, list) or not all(
        isinstance(box, list)
        and len(box) == 4
        and all(type(value) in (int, float) for value in box)
        for box in boxes
    ):
        raise ValueError("Ожидается список рамок xyxy")
    if not isinstance(labels, list) or any(
        type(label) is not int or label != 0 for label in labels
    ):
        raise ValueError("Ожидается список целочисленных меток UAV (0)")
    target = Target(
        np.array(boxes, dtype=np.float32).reshape(-1, 4),
        np.array(labels, dtype=np.int64),
        "manual",
    )
    _check_target(target, size)
    return target


def _read_manifest(root: Path, mode: Mode) -> dict[str, _Record]:
    name, split = _SPLITS[mode]
    path = root / "manifests" / f"{name}.jsonl"
    if path.resolve() != path:
        raise ValueError(f"Путь манифеста перенаправлен: {path}")
    records = {}
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            try:
                row = json.loads(line)
                key = row["key"]
                if (
                    not isinstance(key, str)
                    or not re.fullmatch(rf"{split}/[0-9]{{5}}", key)
                    or row["path"] != f"images/{key}.jpg"
                    or key in records
                ):
                    raise ValueError(f"Неожиданный ключ, путь или повтор: {key}")
                size = (row["width"], row["height"])
                _check_size(size)
                if mode == "predict":
                    if "boxes" in row or "labels" in row:
                        raise ValueError("В списке unlabeled найдена разметка")
                    target = None
                else:
                    target = _manual_target(row, size)
                records[key] = _Record(key, size, target)
            except (KeyError, TypeError, OverflowError, ValueError) as error:
                raise ValueError(f"{path.name}:{number}: {error}") from error
    return records


def _copy_target(target: Target) -> Target:
    return replace(target, boxes=target.boxes.copy(), labels=target.labels.copy())


class DetectionDataset:
    """Read only the manifest allowed for the selected mode."""

    def __init__(
        self,
        version_dir: Path,
        mode: Mode,
        *,
        size: Size,
        seed: int = 42,
        pass_index: int = 0,
        flip_probability: float = 0.0,
        pseudo_targets: Mapping[str, Target] | None = None,
    ) -> None:
        """Attach pseudo-labels only to training frames in the unlabeled pool."""
        if mode not in _SPLITS:
            raise ValueError(f"Неизвестный режим: {mode}")
        _check_size(size)
        if pass_index < 0:
            raise ValueError("Номер прохода должен быть неотрицательным")
        if pseudo_targets is not None and mode != "train":
            raise ValueError("Псевдометки принимаются в режиме train")

        self.version_dir = Path(version_dir).resolve()
        self.mode = mode
        self.size = size
        self.seed = seed
        self.pass_index = pass_index
        self._transform = build_transform(flip_probability, mode)
        records = _read_manifest(self.version_dir, mode)
        if pseudo_targets:
            unlabeled = _read_manifest(self.version_dir, "predict")
            for key, target in pseudo_targets.items():
                if key not in unlabeled or key in records:
                    raise ValueError(f"Ключ псевдометки должен быть только в unlabeled: {key}")
                record = unlabeled[key]
                _check_target(target, record.size)
                if target.source != "pseudo" or len(target.boxes) == 0:
                    raise ValueError(f"Ожидается непустая цель с источником pseudo: {key}")
                records[key] = replace(record, target=_copy_target(target))
        self._records = tuple(records.values())

    def __len__(self) -> int:
        """Return the number of frames in this split."""
        return len(self._records)

    def __getitem__(self, index: int) -> Sample:
        """Load a frame and seed its transform from the pass number and frame key."""
        record = self._records[index]
        path = self.version_dir / "images" / f"{record.key}.jpg"
        if path.resolve() != path:
            raise ValueError(f"Путь JPEG перенаправлен: {path}")
        with Image.open(path, formats=["JPEG"]) as jpeg:
            if jpeg.size != record.size:
                raise ValueError(f"Размер {record.key}: JPEG {jpeg.size}, манифест {record.size}")
            with jpeg.convert("RGB") as rgb:
                image = np.ascontiguousarray(np.asarray(rgb).transpose(2, 0, 1), dtype=np.float32)
        image /= 255
        target = _copy_target(record.target) if record.target is not None else None
        sample = Sample(record.key, image, Geometry(record.size, record.size), target)
        rng = Random(f"{self.seed}:{self.pass_index}:{record.key}")
        sample = resize_and_pad(self._transform(sample, rng), self.size)
        if sample.target is not None:
            _check_target(sample.target, self.size)
        return sample


def resize_and_pad(sample: Sample, size: Size) -> Sample:
    """Fit the image to the canvas without stretching it and record the actual scale."""
    _check_size(size)
    geometry = sample.geometry
    if geometry.size != geometry.original_size or geometry.padding != (0, 0):
        raise ValueError("Ожидается образец в исходном размере")
    if geometry.size == size:
        return sample
    width, height = geometry.original_size
    out_width, out_height = size
    scale = min(out_width / width, out_height / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    left = (out_width - new_width) // 2
    top = (out_height - new_height) // 2
    scale_x, scale_y = new_width / width, new_height / height

    image = np.full((3, out_height, out_width), _PAD_VALUE, dtype=np.float32)
    for channel, plane in enumerate(sample.image):
        with Image.fromarray(plane) as source:
            with source.resize((new_width, new_height), Image.Resampling.BILINEAR) as resized:
                image[channel, top : top + new_height, left : left + new_width] = resized

    target = sample.target
    if target is not None:
        scaled = target.boxes * (scale_x, scale_y, scale_x, scale_y) + (
            left,
            top,
            left,
            top,
        )
        target = replace(target, boxes=scaled.astype(np.float32))
    return replace(
        sample,
        image=image,
        geometry=Geometry(
            geometry.original_size,
            size,
            (scale_x, scale_y),
            (left, top),
            geometry.flipped,
        ),
        target=target,
    )


def restore_boxes(boxes: FloatArray, geometry: Geometry) -> FloatArray:
    """Map xyxy predictions from the padded canvas back to the original JPEG."""
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError("Ожидаются конечные рамки формы (N, 4)")
    left, top = geometry.padding
    scale_x, scale_y = geometry.scale
    width, height = geometry.original_size
    original = (boxes - (left, top, left, top)) / (scale_x, scale_y, scale_x, scale_y)
    if geometry.flipped:
        original[:, [0, 2]] = width - original[:, [2, 0]]
    np.clip(original, 0, (width, height, width, height), out=original)
    return original.astype(np.float32)


def collate_samples(samples: Sequence[Sample]) -> Batch:
    """Keep per-image targets separate, including empty frames."""
    return Batch(
        images=[sample.image for sample in samples],
        targets=[sample.target for sample in samples],
        keys=[sample.key for sample in samples],
        geometries=[sample.geometry for sample in samples],
    )


@dataclass(frozen=True)
class BatchLoader:
    """Iterate over a reproducible permutation for one pass through the split."""

    dataset: DetectionDataset
    batch_size: int

    def __len__(self) -> int:
        """Return the number of batches, including any partial final batch."""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Batch]:
        """Start at the first batch of this pass."""
        return self.iter_from(0)

    def iter_from(self, position: int) -> Iterator[Batch]:
        """Resume at a batch boundary without decoding earlier frames."""
        if not 0 <= position <= len(self):
            raise ValueError("Позиция вне прохода загрузчика")
        indices = list(range(len(self.dataset)))
        if self.dataset.mode == "train":
            Random(f"{self.dataset.seed}:{self.dataset.pass_index}").shuffle(indices)
        for start in range(position * self.batch_size, len(indices), self.batch_size):
            yield collate_samples(
                [self.dataset[index] for index in indices[start : start + self.batch_size]]
            )


def build_loader(
    version_dir: Path,
    mode: Mode,
    *,
    size: Size,
    batch_size: int,
    seed: int = 42,
    pass_index: int = 0,
    flip_probability: float = 0.0,
    pseudo_targets: Mapping[str, Target] | None = None,
) -> BatchLoader:
    """Build a loader for a single pass. Sizes are given as (width, height)."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Размер батча должен быть положительным целым числом")
    dataset = DetectionDataset(
        version_dir,
        mode,
        size=size,
        seed=seed,
        pass_index=pass_index,
        flip_probability=flip_probability,
        pseudo_targets=pseudo_targets,
    )
    return BatchLoader(dataset, batch_size)
