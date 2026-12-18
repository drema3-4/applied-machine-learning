"""Torchvision Faster R-CNN with a MobileNetV3 backbone and FPN."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from hw1.batches import Batch

from . import Prediction, groups_for, prediction


def pack_targets(batch: Batch, device: torch.device) -> list[dict[str, torch.Tensor]]:
    """Convert targets to Torchvision format. Label zero is reserved for background."""
    targets = []
    for target in batch.targets:
        if target is None:
            raise ValueError("Для loss требуется разметка")
        targets.append(
            {
                "boxes": torch.as_tensor(target.boxes, device=device),
                "labels": torch.as_tensor(target.labels, device=device) + 1,
            }
        )
    return targets


class FasterDetector:
    """Use the common padded canvas and a two-class ROI predictor."""

    name = "faster"

    def __init__(self, weights: Path) -> None:
        # Use the COCO FrozenBatchNorm layout without downloading another checkpoint.
        from torchvision.ops.misc import FrozenBatchNorm2d

        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None)
        body = self.model.backbone.body
        for parent in list(body.modules()):
            for name, child in parent.named_children():
                if isinstance(child, nn.BatchNorm2d):
                    setattr(parent, name, FrozenBatchNorm2d(child.num_features))
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        roi = self.model.roi_heads
        roi.box_predictor = FastRCNNPredictor(roi.box_predictor.cls_score.in_features, 2)
        self.transfer = {"loaded": len(state), "replaced": "roi_heads.box_predictor"}
        stages = [i for i, m in enumerate(body.children()) if getattr(m, "_is_cn", False)]
        self.last_stage = stages[-1]

    def _images(self, batch: Batch) -> list[torch.Tensor]:
        device = next(self.model.parameters()).device
        images = [torch.as_tensor(image, device=device) for image in batch.images]
        h, w = images[0].shape[-2:]
        # Keep the internal resize factor at one, even for rectangular batches.
        self.model.transform.min_size = (min(h, w),)
        self.model.transform.max_size = max(h, w)
        return images

    def loss(self, batch: Batch) -> tuple[torch.Tensor, dict[str, float]]:
        """Sum the RPN and ROI losses for a labeled batch."""
        images = self._images(batch)
        losses = self.model(images, pack_targets(batch, images[0].device))
        return sum(losses.values()), {k: v.detach().item() for k, v in losses.items()}

    @torch.no_grad()
    def predict(self, batch: Batch) -> list[Prediction]:
        """Map ROI detections back to the original frame and class index zero."""
        outputs = self.model(self._images(batch))
        results = []
        for row, geo in zip(outputs, batch.geometries, strict=True):
            if (row["labels"] != 1).any():
                raise ValueError("Неожиданный класс Faster R-CNN")
            results.append(prediction(row["boxes"], row["scores"], geo))
        return results

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Open the prediction heads, FPN, late backbone and early backbone in order."""
        backbone = self.model.backbone
        layers = list(backbone.body.children())
        return groups_for(
            self.model,
            {
                "roi_rpn": [self.model.roi_heads, self.model.rpn],
                "fpn": [backbone.fpn],
                "late": layers[self.last_stage :],
                "early": layers[: self.last_stage],
            },
        )
