"""Training transforms in the original image coordinates."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from random import Random
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from hw1.batches import Sample


def transform_sample(sample: "Sample", rng: Random, *, flip_probability: float) -> "Sample":
    """Mirror the image and its xyxy boxes before resizing or padding."""
    if flip_probability == 0 or rng.random() >= flip_probability:
        return sample
    geometry = sample.geometry
    if geometry.size != geometry.original_size or geometry.padding != (0, 0):
        raise ValueError("Отражение выполняется до изменения размера и отступов")

    target = sample.target
    if target is not None:
        boxes = target.boxes.copy()
        width = geometry.original_size[0]
        boxes[:, 0] = width - target.boxes[:, 2]
        boxes[:, 2] = width - target.boxes[:, 0]
        target = replace(target, boxes=boxes)
    return replace(
        sample,
        image=np.ascontiguousarray(sample.image[:, :, ::-1]),
        geometry=replace(geometry, flipped=not geometry.flipped),
        target=target,
    )


def build_transform(flip_probability: float, mode: str) -> Callable[["Sample", Random], "Sample"]:
    """Disable random flips outside the training split."""
    if not 0 <= flip_probability <= 1:
        raise ValueError("Вероятность отражения должна быть в диапазоне [0, 1]")
    return partial(transform_sample, flip_probability=flip_probability if mode == "train" else 0)
