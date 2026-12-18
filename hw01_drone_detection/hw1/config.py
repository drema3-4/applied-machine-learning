"""Learning rate and layer schedule shared by both detectors."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """Groups active up to and including the last optimizer step of this stage."""

    name: str
    end_step: int
    groups: tuple[str, ...]
    lr: float


def build_stages(
    groups: tuple[str, ...],
    end_steps: list[int],
    initial_lr: float,
    lr_factor: float,
    *,
    baseline: bool = False,
) -> tuple[Stage, ...]:
    """Open groups in order and reduce the learning rate at each transition."""
    if not groups or len(set(groups)) != len(groups) or "fixed" in groups:
        raise ValueError("Проверьте имена групп")
    if (
        len(end_steps) != len(groups)
        or any(type(n) is not int or n <= 0 for n in end_steps)
        or any(a >= b for a, b in zip(end_steps, end_steps[1:], strict=False))
    ):
        raise ValueError("Нужна возрастающая положительная граница для каждой группы")
    if not math.isfinite(initial_lr) or initial_lr <= 0 or not 0 < lr_factor < 1:
        raise ValueError("Требуются положительный LR и множитель от 0 до 1")
    if baseline:
        return (Stage("baseline", end_steps[-1], groups, initial_lr),)
    return tuple(
        Stage(name, end_steps[i], groups[: i + 1], initial_lr * lr_factor**i)
        for i, name in enumerate(groups)
    )
