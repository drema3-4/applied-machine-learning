"""Ultralytics YOLO11n adapter for a single UAV class."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils.nms import non_max_suppression

from hw1.batches import Batch

from . import Prediction, groups_for, prediction


def _images(batch: Batch, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.stack(batch.images), device=device)


def pack_targets(batch: Batch, device: torch.device) -> dict[str, torch.Tensor]:
    """Convert absolute xyxy boxes to normalized center coordinates and sizes."""
    images = _images(batch, device)
    h, w = images.shape[-2:]
    boxes, classes, indices = [], [], []
    for i, target in enumerate(batch.targets):
        if target is None:
            raise ValueError("Для loss требуется разметка")
        xy = target.boxes[:, :2]
        wh = target.boxes[:, 2:] - xy
        boxes.append(
            np.concatenate([xy + wh / 2, wh], axis=1) / np.array([w, h, w, h], dtype=np.float32)
        )
        classes.append(target.labels[:, None])
        indices.append(np.full(len(wh), i))
    return {
        "img": images,
        "batch_idx": torch.as_tensor(np.concatenate(indices), device=device),
        "cls": torch.as_tensor(np.concatenate(classes), dtype=torch.float32, device=device),
        "bboxes": torch.as_tensor(np.concatenate(boxes), device=device),
    }


class YoloDetector:
    """Wrap YOLO11n in the shared training and prediction interface."""

    name = "yolo11n"

    def __init__(self, weights: Path) -> None:
        pretrained, _ = load_checkpoint(str(weights), device="cpu")
        self.model = DetectionModel("yolo11n.yaml", nc=1, verbose=False)
        self.model.args = get_cfg()
        self.model.names = {0: "UAV"}
        if len(self.model.model) != 24 or self.model.model[-1].nc != 1:
            raise ValueError("Неожиданная структура YOLO11n")
        state = self.model.state_dict()
        compatible = {
            k: v
            for k, v in pretrained.state_dict().items()
            if k in state and state[k].shape == v.shape
        }
        missing, unexpected = self.model.load_state_dict(compatible, strict=False)
        if unexpected or any(not k.startswith("model.23.cv3.") for k in missing):
            raise ValueError(f"Несовместимые веса YOLO: {missing}, {unexpected}")
        self.transfer = {"loaded": len(compatible), "replaced": missing}

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute box, classification and distribution focal losses."""
        inputs = pack_targets(batch, next(self.model.parameters()).device)
        losses, parts = self.model(inputs)
        if losses.shape != (3,) or parts.shape != (3,):
            raise ValueError("Изменился формат потерь Ultralytics")
        names = ("box_loss", "cls_loss", "dfl_loss")
        return losses.sum() / len(batch.images), dict(zip(names, parts.tolist(), strict=True))

    @torch.no_grad()
    def predict(self, batch: Batch) -> list[Prediction]:
        """Apply non-maximum suppression and undo letterboxing."""
        decoded, _ = self.model(_images(batch, next(self.model.parameters()).device))
        outputs = non_max_suppression(decoded, conf_thres=0.05, iou_thres=0.5, nc=1, max_det=100)
        return [
            prediction(row[:, :4], row[:, 4], geo)
            for row, geo in zip(outputs, batch.geometries, strict=True)
        ]

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Separate the head, neck and backbone blocks from fixed parameters."""
        layers = list(self.model.model)
        return groups_for(
            self.model,
            {
                "detect": layers[23:],
                "neck": layers[11:23],
                "late": layers[7:11],
                "early": layers[:7],
            },
        )
