"""Staged fine-tuning with a single SGD optimizer per run."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import SGD, Optimizer

from hw1.batches import Batch
from hw1.config import Stage
from hw1.models import Detector


def _train_mode(model: nn.Module) -> None:
    model.train()
    # Calling train() also switches frozen BatchNorm layers back to training mode.
    for layer in model.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm) and not any(
            p.requires_grad for p in layer.parameters()
        ):
            layer.eval()


def apply_stage(detector: Detector, optimizer: Optimizer, stage: Stage) -> None:
    """Switch gradients and learning rates without discarding momentum."""
    names = tuple(group["name"] for group in optimizer.param_groups)
    if not stage.groups or stage.groups != names[: len(stage.groups)] or "fixed" in names:
        raise ValueError(f"Недопустимый набор активных групп: {stage.groups}")
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        active = group["name"] in stage.groups
        group["lr"] = stage.lr if active else 0.0
        for param in group["params"]:
            param.requires_grad_(active)
    _train_mode(detector.model)


@dataclass
class TrainState:
    """Count optimizer updates independently of gradient accumulation."""

    detector: Detector
    optimizer: Optimizer
    stages: tuple[Stage, ...]
    accumulation: int = 1
    global_step: int = 0
    pending: int = 0
    current: Stage | None = None

    def prepare_step(self) -> Stage:
        """Select the next stage before the forward pass and restore BatchNorm modes."""
        for stage in self.stages:
            if self.global_step < stage.end_step:
                if self.current != stage:
                    if self.pending:
                        raise ValueError("Смена этапа внутри накопления градиентов")
                    apply_stage(self.detector, self.optimizer, stage)
                    self.current = stage
                else:
                    _train_mode(self.detector.model)
                return stage
        raise StopIteration("Бюджет шагов исчерпан")


def start_training(
    detector: Detector, stages: tuple[Stage, ...], *, momentum: float = 0.9, accumulation: int = 1
) -> TrainState:
    """Register every trainable group before freezing the first layers."""
    if type(accumulation) is not int or accumulation < 1:
        raise ValueError("Накопление требует целого числа батчей от 1")
    groups = detector.parameter_groups()
    groups.pop("fixed")
    if not stages or stages[-1].groups != tuple(groups):
        raise ValueError("Последний этап должен включать все обучаемые группы")
    optimizer = SGD(
        [{"name": name, "params": params} for name, params in groups.items()],
        lr=stages[0].lr,
        momentum=momentum,
    )
    state = TrainState(detector, optimizer, stages, accumulation)
    state.prepare_step()
    return state


def train_step(batch: Batch, state: TrainState) -> dict:
    """Process one microbatch and report whether SGD updated the weights."""
    stage = state.prepare_step()
    optimizer = state.optimizer
    loss, parts = state.detector.loss(batch)
    if loss.ndim != 0 or not loss.requires_grad or not torch.isfinite(loss):
        optimizer.zero_grad(set_to_none=True)
        state.pending = 0
        raise FloatingPointError("Некорректная потеря")
    (loss / state.accumulation).backward()
    state.pending += 1
    updated = state.pending == state.accumulation
    if updated:
        try:
            grads = [
                p.grad
                for group in optimizer.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            if not grads or not torch.stack([g.isfinite().all() for g in grads]).all():
                raise FloatingPointError("Отсутствуют градиенты или есть NaN/Inf")
            optimizer.step()
            state.global_step += 1
        finally:
            optimizer.zero_grad(set_to_none=True)
            state.pending = 0
    return {
        "stage": stage.name,
        "step": state.global_step,
        "updated": updated,
        "loss": loss.item(),
        "parts": parts,
        "lr": {group["name"]: group["lr"] for group in optimizer.param_groups},
        "trainable": sum(p.numel() for p in state.detector.model.parameters() if p.requires_grad),
    }
