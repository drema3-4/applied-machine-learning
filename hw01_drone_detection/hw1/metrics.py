"""Single-class detection metrics in original image coordinates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from hw1.batches import BatchLoader, Target, restore_boxes

if TYPE_CHECKING:
    from hw1.models import Detector, Prediction


@dataclass(frozen=True)
class Policy:
    """Validation-selected confidence cutoff for precision and recall."""

    threshold: float

    def __post_init__(self) -> None:
        if not 0 <= self.threshold <= 1:
            raise ValueError("Порог должен лежать в диапазоне [0, 1]")


def _boxes(values: ArrayLike) -> np.ndarray:
    boxes = np.asarray(values, dtype=np.float64)
    if boxes.shape == (0,):
        return boxes.reshape(0, 4)
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not np.isfinite(boxes).all()
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] <= boxes[:, :2])
    ):
        raise ValueError("Ожидаются конечные рамки xyxy положительной площади")
    return boxes


def match_frame(
    boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray, iou: float = 0.5
) -> list[tuple[float, bool]]:
    """Match predictions by descending score. Each target can be used only once."""
    boxes = _boxes(boxes)
    truth = _boxes(truth)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        scores.shape != (len(boxes),)
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("Проверьте число и значения confidence")
    free = np.ones(len(truth), dtype=bool)
    area = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
    matches = []
    for i in np.argsort(-scores, kind="stable"):
        box = boxes[i]
        overlap = np.maximum(
            0, np.minimum(box[2:], truth[:, 2:]) - np.maximum(box[:2], truth[:, :2])
        ).prod(axis=1)
        union = np.prod(box[2:] - box[:2]) + area - overlap
        ratios = np.where(free, overlap / union, 0)
        hit = bool(len(ratios) and ratios.max() >= iou)
        if hit:
            free[ratios.argmax()] = False
        matches.append((float(scores[i]), hit))
    return matches


def _ranked(
    predictions: Mapping[str, Prediction], targets: Mapping[str, Target], iou: float
) -> list[tuple[float, bool]]:
    if predictions.keys() != targets.keys():
        raise ValueError("Для каждого кадра нужна запись, включая пустые предсказания")
    rows = []
    for key, truth in targets.items():
        pred = predictions[key]
        for obj in (pred, truth):
            if np.shape(obj.labels) != (len(obj.boxes),) or np.any(np.asarray(obj.labels) != 0):
                raise ValueError(f"{key}: ожидается класс UAV 0")
        rows.extend(match_frame(pred.boxes, pred.scores, truth.boxes, iou)[:100])
    return sorted(rows, key=lambda pair: -pair[0])


def _counts(rows: list[tuple[float, bool]], total: int, threshold: float) -> dict:
    kept = [hit for score, hit in rows if score >= threshold]
    tp = sum(kept)
    return dict(
        tp=tp,
        fp=len(kept) - tp,
        fn=total - tp,
        threshold=threshold,
        precision=tp / len(kept) if kept else None,
        recall=tp / total if total else None,
        notes=[
            note
            for missing, note in [
                (not kept, "Нет предсказаний выше порога или на нём, precision не определена"),
                (not total, "Нет эталонных объектов, recall и AP не определены"),
            ]
            if missing
        ],
    )


def count_matches(
    predictions: Mapping[str, Prediction], targets: Mapping[str, Target], policy: Policy
) -> dict:
    """Count detections at IoU 0.5 and a fixed confidence cutoff."""
    rows = _ranked(predictions, targets, 0.5)
    return _counts(rows, sum(len(t.boxes) for t in targets.values()), policy.threshold)


def _ap(rows: list[tuple[float, bool]], total: int) -> float:
    # Interpolate the precision envelope at 101 recall levels, including both endpoints.
    tp = np.cumsum([hit for _, hit in rows], dtype=float)
    precision = tp / np.arange(1, len(rows) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(tp / total, np.linspace(0, 1, 101), side="left")
    return float(np.append(envelope, 0.0)[indices].mean())


def evaluate(
    predictions: Mapping[str, Prediction], targets: Mapping[str, Target], policy: Policy
) -> dict:
    """Compute AP at ten IoU cutoffs from 0.50 to 0.95 and point precision and recall."""
    total = sum(len(t.boxes) for t in targets.values())
    rows = _ranked(predictions, targets, 0.5)
    result = _counts(rows, total, policy.threshold)
    ap = []
    if total:
        ap = [_ap(rows, total)]
        for percent in range(55, 96, 5):
            ap.append(_ap(_ranked(predictions, targets, percent / 100), total))
    return dict(
        result,
        frames=len(targets),
        objects=total,
        ap50=ap[0] if ap else None,
        map50_95=float(np.mean(ap)) if ap else None,
    )


def audit_pseudo(pseudo: Mapping[str, Target], hidden: Mapping[str, Target]) -> dict:
    """Score accepted labels against the entire hidden pool after model selection."""
    if not pseudo.keys() <= hidden.keys():
        raise ValueError("Посторонние ключи псевдометок")
    rows = []
    total = accepted = 0
    for key, truth in hidden.items():
        total += len(truth.boxes)
        if key in pseudo:
            target = pseudo[key]
            if target.source != "pseudo" or not len(target.boxes) or np.any(target.labels != 0):
                raise ValueError(f"Недопустимая псевдометка: {key}")
            accepted += 1
            rows.extend(match_frame(target.boxes, np.ones(len(target.boxes)), truth.boxes))
    result = _counts(rows, total, 0.0)
    result.pop("threshold")
    return dict(
        result,
        frames=len(hidden),
        accepted=accepted,
        coverage=accepted / len(hidden) if hidden else None,
    )


def evaluate_loader(detector: Detector, loader: BatchLoader, policy: Policy) -> dict:
    """Evaluate validation or test batches and restore each layer's training mode."""
    import torch
    from tqdm import tqdm

    if loader.dataset.mode not in {"val", "test"}:
        raise ValueError("Допустимы режимы val и test")
    modes = {m: m.training for m in detector.model.modules()}
    predictions, targets = {}, {}
    try:
        detector.model.eval()
        with torch.no_grad():
            for batch in tqdm(loader, desc=loader.dataset.mode, unit="батч", mininterval=5):
                for key, pred, target, geo in zip(
                    batch.keys,
                    detector.predict(batch),
                    batch.targets,
                    batch.geometries,
                    strict=True,
                ):
                    if key in targets or target is None or target.source != "manual":
                        raise ValueError(f"Неверная цель: {key}")
                    predictions[key] = pred
                    targets[key] = Target(restore_boxes(target.boxes, geo), target.labels, "manual")
    finally:
        for module, mode in modes.items():
            module.training = mode
    return evaluate(predictions, targets, policy)
