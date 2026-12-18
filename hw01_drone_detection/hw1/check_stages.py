"""Check trainable groups, learning rates and frozen buffers at each transition."""

import gc
import json
import tempfile
import tomllib
from pathlib import Path

import torch
from torch import nn
from torchvision.ops.misc import FrozenBatchNorm2d
from tqdm import tqdm

from hw1.batches import Batch, build_loader
from hw1.config import build_stages
from hw1.models import WEIGHTS, build_detector
from hw1.train import TrainState, start_training, train_step
from hw1.weights import get_weights, model_fingerprint


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def _verify_step(batch: Batch, state: TrainState, groups: dict) -> dict:
    model = state.detector.model
    optimizer = state.optimizer
    previous = {p: values["momentum_buffer"] for p, values in optimizer.state.items()}
    model.eval()
    stage = state.prepare_step()
    _require(
        all(optimizer.state[p].get("momentum_buffer") is old for p, old in previous.items()),
        "Потерян момент SGD",
    )
    _require(all(p.grad is None for p in model.parameters()), "Остаточные градиенты")
    before = {p: p.detach().clone() for p in model.parameters()}
    bn = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm2d, FrozenBatchNorm2d)):
            active = any(p.requires_grad for p in module.parameters())
            if isinstance(module, nn.BatchNorm2d):
                _require(module.training == active, f"Режим BatchNorm: {name}")
            bn[name] = (module, active, [b.clone() for b in module.buffers()])
    event = train_step(batch, state)
    changed = {}
    for name, params in groups.items():
        enabled = name in stage.groups
        _require(all(p.requires_grad == enabled for p in params), f"Градиенты: {name}")
        if name != "fixed":
            _require(event["lr"][name] == (stage.lr if enabled else 0), f"Неверный LR: {name}")
        changed[name] = sum(not torch.equal(p, before[p]) for p in params)
        _require(bool(changed[name]) == enabled, f"Изменение весов: {name}, {changed[name]}")
    _require(
        torch.stack([p.isfinite().all() for p in model.parameters()]).all().item(), "Ошибка весов"
    )
    active_bn = 0
    for name, (module, active, old) in bn.items():
        modified = any(not torch.equal(a, b) for a, b in zip(old, module.buffers(), strict=True))
        _require(modified == active, f"Статистика BatchNorm: {name}")
        active_bn += int(active)
    return dict(
        event,
        changed=changed,
        bn_active=active_bn,
        bn_frozen=len(bn) - active_bn,
        momentum_preserved=len(previous),
    )


def _run(
    name: str, weights: Path, device: torch.device, batch: Batch, settings: dict, baseline: bool
) -> dict:
    torch.manual_seed(settings["seed"])
    detector = build_detector(name, weights)
    initial = model_fingerprint(detector.model)
    detector.model.to(device)
    groups = detector.parameter_groups()
    names = tuple(k for k in groups if k != "fixed")
    stages = build_stages(
        names,
        settings["end_steps"],
        settings["initial_lr"],
        settings["lr_factor"],
        baseline=baseline,
    )
    state = start_training(detector, stages, momentum=settings["momentum"])
    _require(not state.optimizer.state, "Оптимизатор уже использован")
    events = []
    title = f"{name} {'baseline' if baseline else 'progressive'}"
    for _ in tqdm(range(stages[-1].end_step), desc=title, unit="шаг"):
        row = _verify_step(batch, state, groups)
        events.append(row)
        print(
            f"{title} {row['step']} {row['stage']} LR={row['lr']} loss={row['loss']:.5f}",
            flush=True,
        )
    return {"start_sha256": initial, "steps": events}


def check_stages(root: Path, version: Path, device_name: str) -> Path:
    """Run one update per stage for each model and compare the weight changes."""
    settings = tomllib.loads((root / "config.toml").read_text("utf8"))["check_stages"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_name == "auto" else device_name
    )
    batch = next(
        iter(build_loader(version, "train", size=(640, 640), batch_size=2, seed=settings["seed"]))
    )
    report = {
        "data_id": version.name,
        "keys": batch.keys,
        "device": str(device),
        "settings": settings,
        "models": {},
    }
    for name in WEIGHTS:
        weights = get_weights(root / "weights", name)
        runs = {}
        for scenario in ("progressive", "baseline"):
            runs[scenario] = _run(name, weights, device, batch, settings, scenario == "baseline")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        _require(
            runs["progressive"]["start_sha256"] == runs["baseline"]["start_sha256"],
            f"{name}: разные начальные веса",
        )
        report["models"][name] = runs
    parent = root / "runs"
    parent.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=parent, prefix="check-stages-"))
    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )
    return folder
