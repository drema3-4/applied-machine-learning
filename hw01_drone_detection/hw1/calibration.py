"""Teacher calibration and optional BatchNorm updates on labeled training data."""

from itertools import islice

import torch
from tqdm import tqdm

from hw1.batches import BatchLoader, restore_boxes
from hw1.metrics import match_frame
from hw1.models import Detector


@torch.no_grad()
def calibrate_threshold(
    detector: Detector, loader: BatchLoader, limit: int, thresholds: list[float]
) -> dict:
    """Maximize F0.5 on validation data, breaking ties in favor of higher cutoffs."""
    modes = {m: m.training for m in detector.model.modules()}
    detector.model.eval()
    matches = []
    total = frames = 0
    try:
        for batch in tqdm(
            islice(loader, limit),
            total=min(limit, len(loader)),
            desc="Валидация",
            unit="батч",
            mininterval=5,
        ):
            for pred, target, geom in zip(
                detector.predict(batch), batch.targets, batch.geometries, strict=True
            ):
                truth = restore_boxes(target.boxes, geom)
                total += len(truth)
                frames += 1
                matches.extend(match_frame(pred.boxes, pred.scores, truth))
    finally:
        for m, mode in modes.items():
            m.training = mode
    grid = []
    for threshold in thresholds:
        accepted = [hit for score, hit in matches if score >= threshold]
        hits = sum(accepted)
        grid.append(
            {
                "threshold": threshold,
                "tp": hits,
                "predictions": len(accepted),
                "f05": 1.25 * hits / max(1, len(accepted) + 0.25 * total),
            }
        )
    best = max(grid, key=lambda x: (x["f05"], x["threshold"]))
    return {"frames": frames, "objects": total, "grid": grid, "best": best}


@torch.no_grad()
def refresh_batch_norm(detector: Detector, loader: BatchLoader, limit: int) -> int:
    """Recompute running statistics only for trainable BatchNorm layers."""
    layers = [
        module
        for module in detector.model.modules()
        if isinstance(module, torch.nn.BatchNorm2d) and module.training
    ]
    if not layers or limit == 0:
        return 0
    if limit < 0 or limit > len(loader) or loader.dataset.mode != "train":
        raise ValueError("Для пересчёта BatchNorm нужны батчи train")
    moments = [layer.momentum for layer in layers]
    try:
        # Short stages can leave stale statistics in the teacher.
        for layer in layers:
            layer.reset_running_stats()
            layer.momentum = None
        for batch in tqdm(
            islice(loader, limit),
            total=limit,
            desc="Статистики BatchNorm",
            unit="батч",
            mininterval=5,
        ):
            detector.loss(batch)
    finally:
        for layer, momentum in zip(layers, moments, strict=True):
            layer.momentum = momentum
    return len(layers)
