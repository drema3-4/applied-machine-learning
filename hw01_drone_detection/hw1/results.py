"""Checkpoint state, event logs and deterministic restart checks."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from hw1.batches import BatchLoader
from hw1.metrics import Policy, evaluate_loader
from hw1.pseudo import checkpoint_hash, verify_manifest
from hw1.storage import write_bytes, write_json
from hw1.train import TrainState, apply_stage


def _rng(cuda: bool) -> dict:
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if cuda else [],
    }


def _restore_rng(rng: dict) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])


@dataclass
class RunState:
    """Training state and the position of the next batch in the current pass."""

    folder: Path
    version: Path
    training: TrainState
    settings: dict
    weights: Path
    pass_index: int = 0
    position: int = 0
    phase: str = "train"
    best: float | None = None
    best_step: int | None = None
    pseudo: dict | None = None
    extra: dict = field(default_factory=dict)
    scaler: torch.amp.GradScaler | None = None
    event_bytes: int = 0
    last_events: dict = field(default_factory=dict)

    def identity(self) -> dict:
        """Bind a checkpoint to the code, data, weights and optimizer settings."""
        code = hashlib.sha256()
        package = Path(__file__).parent
        for path in sorted(package.rglob("*.py")):
            code.update(path.relative_to(package).as_posix().encode())
            code.update(path.read_text("utf8").encode())
        train = self.training
        return {
            "format": 1,
            "series": self.folder.parent.name,
            "run": self.folder.name,
            "model": train.detector.name,
            "code": code.hexdigest(),
            "weights": checkpoint_hash(self.weights),
            "data_id": self.version.name,
            "data": {
                name: checkpoint_hash(self.version / "manifests" / f"{name}.jsonl")
                for name in ("labeled", "unlabeled", "val")
            },
            "settings": self.settings,
            "stages": [asdict(s) for s in train.stages],
            "accumulation": train.accumulation,
            "optimizer": type(train.optimizer).__name__,
            "cuda": next(train.detector.model.parameters()).is_cuda,
            "torch": str(torch.__version__),
            "scaler": self.scaler is not None,
        }

    def pseudo_targets(self) -> dict | None:
        """Validate the teacher and manifest before rebuilding mixed batches."""
        if self.pseudo is None:
            return None
        folder = self.folder
        digest = checkpoint_hash(folder / "teacher.pt")
        if (
            digest != self.pseudo["teacher"]
            or checkpoint_hash(folder / "pseudo.jsonl") != self.pseudo["manifest"]
        ):
            raise ValueError("Изменились псевдометки или учитель")
        return verify_manifest(
            folder / "pseudo.jsonl",
            self.version.name,
            folder.name,
            digest,
            version=self.version,
            threshold=self.pseudo["threshold"],
        )


def append_metrics(state: RunState, kind: str, values: dict) -> None:
    """Append an event and remember the committed log boundary."""
    step = state.training.global_step
    if state.last_events.get(kind, -1) >= step:
        return
    row = {
        **values,
        "series": state.folder.parent.name,
        "run_id": state.folder.name,
        "step": step,
        "type": kind,
        "time": time.time(),
    }
    if next(state.training.detector.model.parameters()).is_cuda:
        row["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
    state.folder.mkdir(parents=True, exist_ok=True)
    with (state.folder / "events.jsonl").open("ab") as stream:
        if stream.tell() != state.event_bytes:
            raise ValueError("Журнал изменён, требуется восстановление")
        stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
        state.event_bytes = stream.tell()
    state.last_events[kind] = step


def save_checkpoint(state: RunState, kind: str = "last") -> Path:
    """Save model, optimizer and random state together with a SHA-256 digest."""
    train = state.training
    if train.pending or kind not in {"last", "best"}:
        raise ValueError("Снимок допустим только между обновлениями")
    identity = state.identity()
    meta = {
        k: getattr(state, k)
        for k in (
            "pass_index",
            "position",
            "phase",
            "best",
            "best_step",
            "pseudo",
            "extra",
            "event_bytes",
            "last_events",
        )
    }
    journal = state.folder / "events.jsonl"
    log = journal.read_bytes() if journal.exists() else b""
    if len(log) != state.event_bytes:
        raise ValueError("Размер журнала изменился до сохранения")
    payload = {
        "journal_sha256": hashlib.sha256(log).hexdigest(),
        "identity": identity,
        "meta": meta,
        "step": train.global_step,
        "stage": train.current.name,
        "model": train.detector.model.state_dict(),
        "optimizer": train.optimizer.state_dict(),
        "rng": _rng(identity["cuda"]),
        "scaler": state.scaler.state_dict() if state.scaler is not None else None,
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    body = buffer.getvalue()
    path = state.folder / f"{kind}.pt"
    # Store the digest in the same file so a single rename commits both.
    write_bytes(path, body + hashlib.sha256(body).digest())
    if kind == "last":
        write_json(
            state.folder / "status.json",
            {
                "phase": state.phase,
                "step": train.global_step,
                "stage": train.current.name,
                "time": time.time(),
            },
        )
    return path


def record_validation(state: RunState, map50_95: float) -> None:
    """Keep the earliest checkpoint at the highest validation mAP."""
    if not math.isfinite(map50_95) or not 0 <= map50_95 <= 1 or state.training.pending:
        raise ValueError("Недопустимая метрика или незавершённое обновление")
    if state.last_events.get("val") == state.training.global_step:
        return
    append_metrics(state, "val", {"map50_95": map50_95})
    if state.best is None or map50_95 > state.best:
        state.best = map50_95
        state.best_step = state.training.global_step
        save_checkpoint(state, "best")
    save_checkpoint(state)


def read_checkpoint(path: Path, state: RunState) -> dict:
    """Check the digest and run identity before restoring any state."""
    data = path.read_bytes()
    if len(data) <= 32 or hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise ValueError("Нарушена контрольная сумма снимка")
    payload = torch.load(io.BytesIO(data[:-32]), map_location="cpu", weights_only=True)
    expected = state.identity()
    if payload["identity"] != expected:
        keys = [key for key, v in expected.items() if payload["identity"].get(key) != v]
        raise ValueError(f"Несовместимый снимок: {keys}")
    meta = payload["meta"]
    journal = state.folder / "events.jsonl"
    if meta["event_bytes"] and (
        not journal.exists() or journal.stat().st_size < meta["event_bytes"]
    ):
        raise ValueError("Утрачена подтверждённая часть журнала")
    log = journal.read_bytes() if journal.exists() else b""
    if hashlib.sha256(log[: meta["event_bytes"]]).hexdigest() != payload["journal_sha256"]:
        raise ValueError("Повреждён подтверждённый журнал")
    return payload


def validate_run(state: RunState, loader: BatchLoader, policy: Policy) -> dict:
    """Record validation scores and update the best checkpoint."""

    if loader.dataset.mode != "val" or loader.dataset.version_dir != state.version.resolve():
        raise ValueError("Ожидается val текущей версии данных")
    scores = evaluate_loader(state.training.detector, loader, policy)
    if scores["map50_95"] is None:
        raise ValueError("Нет объектов в val")
    record_validation(state, scores["map50_95"])
    return scores


def evaluate_best(
    state: RunState, loader: BatchLoader, policy: Policy, *, audit: dict | None = None
) -> dict:
    """Evaluate a verified best checkpoint on the test split."""

    if loader.dataset.mode != "test" or loader.dataset.version_dir != state.version.resolve():
        raise ValueError("Ожидается test текущей версии данных")
    status = json.loads((state.folder / "status.json").read_text("utf8"))
    if status["phase"] != "complete" or state.training.global_step != 0:
        raise ValueError("Нужны завершённый запуск и свежий экземпляр модели")
    payload = read_checkpoint(state.folder / "best.pt", state)
    detector = state.training.detector
    detector.model.load_state_dict(payload["model"], strict=True)
    scores = evaluate_loader(detector, loader, policy)
    scores.update(
        split="test",
        best_step=payload["step"],
        run_id=state.folder.name,
        series=state.folder.parent.name,
        model=detector.name,
        data_id=state.version.name,
    )
    if audit is not None:
        scores.update({"pseudo_" + key: audit[key] for key in ("coverage", "precision", "recall")})
    write_json(state.folder / "test.json", scores)
    return scores


def restore_checkpoint(path: Path, state: RunState) -> RunState:
    """Restore the next step and discard events written after the saved boundary."""
    payload = read_checkpoint(path, state)
    meta = payload["meta"]
    journal = state.folder / "events.jsonl"
    log = journal.read_bytes() if journal.exists() else b""
    if path.name == "best.pt" and len(log) > meta["event_bytes"]:
        raise ValueError("Для продолжения используйте last.pt, у лучшей модели более ранний журнал")
    for key, value in meta.items():
        setattr(state, key, value)
    state.pseudo_targets()
    train = state.training
    train.detector.model.load_state_dict(payload["model"], strict=True)
    train.optimizer.load_state_dict(payload["optimizer"])
    train.global_step = payload["step"]
    train.pending = 0
    train.current = next(s for s in train.stages if s.name == payload["stage"])
    apply_stage(train.detector, train.optimizer, train.current)
    if state.scaler is not None:
        state.scaler.load_state_dict(payload["scaler"])
    if journal.exists() and journal.stat().st_size > state.event_bytes:
        write_bytes(journal, log[: state.event_bytes])
    _restore_rng(payload["rng"])
    return state
