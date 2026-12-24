"""Select and verify pseudo-labels from a fixed teacher checkpoint."""

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from hw1.batches import BatchLoader, Target
from hw1.models import Detector, Prediction

RUN_MODELS = {"04": "yolo11n", "08": "faster"}


@dataclass(frozen=True)
class Policy:
    """Teacher run and validation-selected score threshold."""

    run_id: str
    threshold: float

    def __post_init__(self) -> None:
        if self.run_id not in RUN_MODELS or not 0.05 <= self.threshold <= 1:
            raise ValueError("Допустимы только 04 и 08 с порогом от 0.05 до 1")


class EmptyPseudoError(ValueError):
    """No usable detections remained after filtering."""


def checkpoint_hash(path: Path) -> str:
    """Hash a checkpoint or manifest without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_predictions(
    predictions: Prediction, policy: Policy, size: tuple[int, int]
) -> tuple[list[dict], Counter]:
    """Filter invalid and low-confidence detections and count rejection reasons."""
    width, height = size
    accepted = {}
    reasons = Counter()
    for box, label, score in zip(
        predictions.boxes, predictions.labels, predictions.scores, strict=True
    ):
        x_min, y_min, x_max, y_max = map(float, box)
        if label != 0:
            reasons["class"] += 1
        elif not math.isfinite(score) or not 0 <= score <= 1:
            reasons["invalid_score"] += 1
        elif not (0 <= x_min < x_max <= width and 0 <= y_min < y_max <= height):
            reasons["geometry"] += 1
        elif float(score) < policy.threshold:
            reasons["low_score"] += 1
        else:
            key = (x_min, y_min, x_max, y_max)
            if key in accepted:
                reasons["duplicate"] += 1
            accepted[key] = max(float(score), accepted.get(key, 0))
    return [
        {"box": list(box), "label": 0, "score": score} for box, score in accepted.items()
    ], reasons


def _line(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def _pool(version: Path) -> dict:
    path = version / "manifests/unlabeled.jsonl"
    if path.resolve() != path:
        raise ValueError("Перенаправленный список unlabeled")
    rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    result = {row["key"]: (row["width"], row["height"]) for row in rows}
    if not result or len(result) != len(rows):
        raise ValueError("Пустой или повторяющийся список unlabeled")
    return result


def _identity(data_id: str, run_id: str, digest: str) -> dict:
    if run_id not in RUN_MODELS:
        raise ValueError("Псевдометки разрешены только для запусков 04 и 08")
    return {
        "data_id": data_id,
        "run_id": run_id,
        "model": RUN_MODELS[run_id],
        "checkpoint_sha256": digest,
    }


def verify_manifest(
    path: Path, data_id: str, run_id: str, checkpoint_hash: str, *, version: Path, threshold: float
) -> dict[str, Target]:
    """Verify provenance, frame sizes and labels before exposing them to training."""
    version = version.resolve()
    policy = Policy(run_id, threshold)
    pool = _pool(version)
    expected = dict(
        _identity(data_id, run_id, checkpoint_hash), threshold=threshold, count=len(pool)
    )
    lines = path.read_bytes().splitlines(keepends=True)
    if version.name != data_id or len(lines) != len(pool) + 2 or json.loads(lines[0]) != expected:
        raise ValueError("Несовместимый или неполный манифест")
    footer = json.loads(lines[-1])
    if (
        not isinstance(footer, dict)
        or footer.get("sha256") != hashlib.sha256(b"".join(lines[:-1])).hexdigest()
    ):
        raise ValueError("Повреждён манифест")
    targets = {}
    rejected_counts = Counter()
    empty = 0
    for line, (key, size) in zip(lines[1:-1], pool.items(), strict=True):
        row = json.loads(line)
        if row.get("key") != key or not isinstance(row.get("objects"), list):
            raise ValueError(f"Ошибка записи {key}")
        rejects = row.get("rejected")
        if not isinstance(rejects, dict) or any(
            type(n) is not int or n < 1 for n in rejects.values()
        ):
            raise ValueError(f"Ошибка причин пропуска {key}")
        rejected_counts.update(rejects)
        objects = row["objects"]
        empty += not objects and not rejects
        if not objects:
            continue
        boxes = np.array([item["box"] for item in objects], dtype=np.float32)
        labels = np.array([item["label"] for item in objects])
        scores = np.array([item["score"] for item in objects])
        selected, rejected = select_predictions(Prediction(boxes, labels, scores), policy, size)
        if rejected or len(selected) != len(objects):
            raise ValueError(f"Ошибка разметки {key}")
        targets[key] = Target(boxes, labels.astype(np.int64), "pseudo")
    if (
        len(targets) != footer.get("accepted")
        or len(pool) - len(targets) != footer.get("skipped")
        or empty != footer.get("empty_predictions")
        or dict(rejected_counts) != footer.get("rejected")
        or sum(len(t.boxes) for t in targets.values()) != footer.get("boxes")
    ):
        raise ValueError("Ошибка счётчиков манифеста")
    if not targets:
        raise EmptyPseudoError("Принято 0 рамок, проверьте учителя и порог на val")
    return targets


def generate_pseudo(detector: Detector, loader: BatchLoader, policy: Policy, output: Path) -> dict:
    """Freeze a teacher and predict on the unlabeled training pool only."""
    ds = loader.dataset
    if (
        ds.mode != "predict"
        or output.name != policy.run_id
        or detector.name != RUN_MODELS[policy.run_id]
    ):
        raise ValueError("Несовместимые режим, модель или каталог запуска")
    pool = _pool(ds.version_dir)
    output.mkdir(parents=True, exist_ok=False)
    teacher = output / "teacher.pt"
    model = detector.model
    with TemporaryDirectory(dir=output) as temp:
        tmp = Path(temp)
        torch.save(
            {
                "model": model.state_dict(),
                "run_id": policy.run_id,
                "data_id": ds.version_dir.name,
                "architecture": detector.name,
            },
            tmp / "teacher.pt",
        )
        (tmp / "teacher.pt").replace(teacher)
        identity = _identity(ds.version_dir.name, policy.run_id, checkpoint_hash(teacher))
        header = dict(identity, threshold=policy.threshold, count=len(pool))
        lines = [_line(header)]
        reasons = Counter()
        accepted = boxes = empty = 0
        modes = {m: m.training for m in model.modules()}
        try:
            model.eval()
            with (
                torch.no_grad(),
                tqdm(
                    total=len(pool), unit="кадр", desc=f"Псевдометки {policy.run_id}", mininterval=5
                ) as progress,
            ):
                for batch in loader:
                    if any(t is not None for t in batch.targets):
                        raise ValueError("Посторонняя разметка в predict")
                    for key, pred in zip(batch.keys, detector.predict(batch), strict=True):
                        objects, skips = select_predictions(pred, policy, pool[key])
                        reasons.update(skips)
                        accepted += bool(objects)
                        boxes += len(objects)
                        empty += len(pred.boxes) == 0
                        lines.append(
                            _line({"key": key, "objects": objects, "rejected": dict(skips)})
                        )
                        progress.update()
        finally:
            for module, mode in modes.items():
                module.training = mode
        summary = {
            "accepted": accepted,
            "skipped": len(pool) - accepted,
            "boxes": boxes,
            "empty_predictions": empty,
            "rejected": dict(reasons),
        }
        content = b"".join(lines)
        staged = tmp / "pseudo.jsonl"
        staged.write_bytes(
            content + _line(dict(summary, sha256=hashlib.sha256(content).hexdigest()))
        )
        try:
            verify_manifest(
                staged,
                ds.version_dir.name,
                policy.run_id,
                identity["checkpoint_sha256"],
                version=ds.version_dir,
                threshold=policy.threshold,
            )
        except EmptyPseudoError:
            (output / "needs_review.json").write_bytes(_line(header | summary))
            raise
        staged.replace(output / "pseudo.jsonl")
        return header | summary
