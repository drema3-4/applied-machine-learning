"""Compare an uninterrupted run with a restart in a separate process."""

from __future__ import annotations

import gc
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from hw1.batches import build_loader
from hw1.config import build_stages
from hw1.models import build_detector
from hw1.results import (
    RunState,
    append_metrics,
    restore_checkpoint,
    save_checkpoint,
)
from hw1.storage import series_lock, write_json
from hw1.train import TrainState, start_training, train_step
from hw1.weights import get_weights

MODELS = {"03": "yolo11n", "07": "faster"}


def _init(root: Path, folder: Path, version: Path, device: str, settings: dict) -> RunState:
    torch.backends.cudnn.deterministic = True
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    name = MODELS[folder.name]
    weights = get_weights(root / "weights", name)
    detector = build_detector(name, weights)
    detector.model.to(device)
    names = tuple(k for k in detector.parameter_groups() if k != "fixed")
    stages = build_stages(
        names, settings["end_steps"], settings["initial_lr"], settings["lr_factor"]
    )
    return RunState(folder, version, start_training(detector, stages), settings, weights)


def _hash(tensors: Iterable[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for value in tensors:
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _advance(state: RunState, stop: int, *, reference: bool = False) -> list:
    train = state.training
    opts = state.settings
    rows = []
    while train.global_step < stop:
        loader = build_loader(
            state.version,
            "train",
            size=(opts["size"],) * 2,
            batch_size=opts["batch_size"],
            seed=opts["seed"],
            pass_index=state.pass_index,
            flip_probability=0.5,
        )
        if not len(loader):
            raise ValueError("Пустой train")
        for batch in loader.iter_from(state.position):
            event = train_step(batch, train)
            state.position += 1
            event.update(
                keys=batch.keys,
                flipped=[geo.flipped for geo in batch.geometries],
                images=hashlib.sha256(np.stack(batch.images).tobytes()).hexdigest(),
                weights=_hash(train.detector.model.state_dict().values()),
                momentum=_hash(v["momentum_buffer"] for v in train.optimizer.state.values()),
            )
            rows.append(event)
            if not reference:
                append_metrics(state, "train", event)
                if train.global_step == train.stages[-1].end_step:
                    state.phase = "complete"
                if (
                    train.global_step in (stop, train.current.end_step)
                    or train.global_step % opts["checkpoint_interval"] == 0
                ):
                    save_checkpoint(state)
            if train.global_step == stop:
                return rows
        state.pass_index += 1
        state.position = 0
    return rows


def _read_events(folder: Path) -> list:
    return [json.loads(line) for line in (folder / "events.jsonl").read_text("utf8").splitlines()]


def _tensors(train: TrainState) -> dict[str, list[torch.Tensor]]:
    return {
        "weights": list(train.detector.model.state_dict().values()),
        "momentum": [v["momentum_buffer"] for v in train.optimizer.state.values()],
    }


def _compare(state: RunState) -> None:
    expected = torch.load(state.folder / "reference.pt", map_location="cpu", weights_only=True)
    stats = {}
    for name, current in _tensors(state.training).items():
        diff = norm = maximum = 0.0
        for a, b in zip(expected[name], current, strict=True):
            if not a.is_floating_point():
                if not torch.equal(a, b.cpu()):
                    raise ValueError(f"Изменились целочисленные буферы {name}")
                continue
            delta = (a - b.cpu()).double()
            maximum = max(maximum, delta.abs().max().item())
            diff += delta.square().sum().item()
            norm += a.double().square().sum().item()
        stats[name] = {"max_abs": maximum, "relative_l2": (diff / max(norm, 1e-30)) ** 0.5}
    write_json(state.folder / "differences.json", stats)


def _verify(folder: Path) -> dict:
    expected = json.loads((folder / "reference.json").read_text("utf8"))
    actual = _read_events(folder)
    if len(expected) != len(actual):
        raise ValueError("Повторные или пропущенные события")
    exact = True
    max_error = 0.0
    for a, b in zip(expected, actual, strict=True):
        for key in ("step", "keys", "flipped", "images", "lr", "stage", "updated", "trainable"):
            if a[key] != b[key]:
                raise ValueError(f"{folder.name}: расхождение {key} на шаге {a['step']}")
        exact &= a["weights"] == b["weights"] and a["momentum"] == b["momentum"]
        max_error = max(max_error, abs(a["loss"] - b["loss"]))
    stats = json.loads((folder / "differences.json").read_text("utf8"))
    cuda = json.loads((folder / "config.json").read_text("utf8"))["cuda"]
    if not cuda and not exact:
        raise ValueError(f"{folder.name}: расхождение CPU")
    if (
        max_error > 1e-3
        or stats["weights"]["max_abs"] > 1e-4
        or stats["momentum"]["relative_l2"] > 1e-3
    ):
        raise ValueError(f"{folder.name}: превышен допуск FP32 {stats}, loss={max_error}")
    return {
        "model": MODELS[folder.name],
        "events": len(actual),
        "max_loss_error": max_error,
        "differences": stats,
        "exact_weights_and_momentum": exact,
        "next_batches": [row["keys"] for row in actual[1:3]],
    }


def _first(root: Path, folder: Path, version: Path, device: str, settings: dict) -> None:
    state = _init(root, folder, version, device, settings)
    write_json(folder / "config.json", state.identity())
    first = _advance(state, 1)
    expected = first + _advance(state, state.training.stages[-1].end_step, reference=True)
    torch.save(_tensors(state.training), folder / "reference.pt")
    write_json(folder / "reference.json", expected)
    # Simulate an event written after the last durable checkpoint.
    append_metrics(state, "train", expected[-1])


def _resume_one(
    root: Path, folder: Path, version: Path, device: str, settings: dict, stop: int | None = None
) -> None:
    state = _init(root, folder, version, device, settings)
    restore_checkpoint(folder / "last.pt", state)
    committed = _read_events(folder)[-1]
    for name, tensors in _tensors(state.training).items():
        if _hash(tensors) != committed[name]:
            raise ValueError(f"Снимок не совпадает с журналом: {name}")
    _advance(state, stop or state.training.stages[-1].end_step)
    if stop is None:
        _compare(state)


def _device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _continue(
    root: Path, folder: Path, version: Path, device: str, settings: dict, stop: int | None = None
) -> None:
    for run in tqdm(MODELS, desc="Восстановление", unit="модель"):
        path = folder / run
        if not (path / "reference.json").exists():
            if path.exists():
                path.rename(Path(tempfile.mkdtemp(dir=folder, prefix="incomplete-")) / run)
            _first(root, path, version, device, settings)
        _resume_one(root, path, version, device, settings, stop)
        gc.collect()
    if stop is None:
        results = {run: _verify(folder / run) for run in MODELS}
        write_json(folder / "summary.json", dict(device=device, runs=results))


def resume_series(root: Path, version: Path, device_name: str, series: str) -> Path:
    """Resume with the device, profile and data version recorded for this series."""
    folder = (root / "runs" / series).resolve()
    if (
        not series
        or Path(series).name != series
        or folder.parent != (root / "runs").resolve()
        or folder.name != series
    ):
        raise ValueError("Нужно имя каталога серии внутри runs")
    info = json.loads((folder / "series.json").read_text("utf8"))
    device = info["device"] if device_name == "auto" else device_name
    if info["profile"] == "full":
        from hw1.full import run_full

        if device != "cuda":
            raise ValueError("Полный профиль требует CUDA")
        return run_full(root, version, series, resume=True)
    if info["profile"] == "smoke":
        from hw1.smoke import smoke

        return smoke(root, version, device, folder=folder)
    if device != info["device"] or version.name != info["data_id"]:
        raise ValueError("Устройство или версия данных изменились")
    if info["profile"] == "check_pseudo":
        from hw1.check_pseudo import check_pseudo

        return check_pseudo(root, version, device, folder=folder)
    if info["profile"] != "check_restart":
        raise ValueError("Неизвестный профиль")
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["check_restart"]
    if info["settings"] != settings:
        raise ValueError("Изменены настройки серии")
    if device == "cpu":
        torch.set_num_threads(1)
    with series_lock(folder):
        _continue(root, folder, version, device, settings)
    return folder


def check_restart(root: Path, version: Path, device_name: str) -> Path:
    """Compare batches, optimizer state and weights across a process restart."""
    device = _device(device_name)
    if device == "cpu":
        torch.set_num_threads(1)
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["check_restart"]
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix="check-restart-"))
    print(folder, flush=True)
    write_json(
        folder / "series.json",
        dict(profile="check_restart", settings=settings, device=device, data_id=version.name),
    )
    with series_lock(folder):
        _continue(root, folder, version, device, settings, stop=settings["end_steps"][0])
    if device == "cuda":
        torch.cuda.empty_cache()
    status = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(root / "main.py"),
            "resume",
            "--series",
            folder.name,
            "--version",
            str(version.resolve()),
        ],
        check=False,
        cwd=root,
    )
    if status.returncode:
        raise ValueError(f"Проверка продолжения прервана: {folder}")
    return folder
