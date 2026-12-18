"""Common detection interface and verified COCO weight sources."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn

from hw1.batches import Batch, Geometry, restore_boxes

WEIGHTS = {
    "yolo11n": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "faster": (
        "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_fpn-fb6a3cc7.pth",
        "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533",
    ),
}


@dataclass
class Prediction:
    """Predictions in original image coordinates with class zero for UAV."""

    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray


class Detector(Protocol):
    """Operations shared by the one-stage and two-stage detectors."""

    name: str
    model: nn.Module
    transfer: dict

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        """Return a differentiable scalar loss and its named components."""
        ...

    def predict(self, batch: Batch) -> list[Prediction]:
        """Return one set of detections per image in evaluation mode."""
        ...

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """List parameter groups in the order they are unfrozen."""
        ...


def prediction(boxes: torch.Tensor, scores: torch.Tensor, geometry: Geometry) -> Prediction:
    """Undo preprocessing and return valid detections in the original frame."""
    boxes = restore_boxes(boxes.detach().cpu().numpy(), geometry)
    scores = scores.detach().cpu().numpy()
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Недопустимая уверенность детектора")
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    return Prediction(boxes[valid], np.zeros(valid.sum(), dtype=np.int64), scores[valid])


def groups_for(
    model: nn.Module, modules: dict[str, list[nn.Module]]
) -> dict[str, list[nn.Parameter]]:
    """Partition parameters by identity, keeping permanently frozen tensors separate."""
    groups = {
        name: [p for m in layers for p in m.parameters() if p.requires_grad]
        for name, layers in modules.items()
    }
    if not all(groups.values()):
        raise ValueError("Пустая обучаемая группа")
    groups["fixed"] = [p for p in model.parameters() if not p.requires_grad]
    params = [p for group in groups.values() for p in group]
    if len(set(params)) != len(params) or set(params) != set(model.parameters()):
        raise ValueError("Группы пересекаются или содержат пропуски")
    return groups


def build_detector(name: str, weights: Path) -> Detector:
    """Load the verified COCO state and create a fresh single-class detector."""
    if name not in WEIGHTS:
        raise ValueError(f"Неизвестная модель: {name}")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS[name][1]:
            raise ValueError(f"Не совпадает SHA-256: {weights}")
    if name == "yolo11n":
        from .yolo import YoloDetector

        return YoloDetector(weights)
    from .faster import FasterDetector

    return FasterDetector(weights)
