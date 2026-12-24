"""Stage boundaries, frozen layers and gradient accumulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from hw1.config import build_stages

if TYPE_CHECKING:
    import torch


@pytest.mark.parametrize("ends", [[1], [0, 2], [2, 2], [2, 1]])
def test_bad_schedule(ends: list[int]) -> None:
    with pytest.raises(ValueError):
        build_stages(("head", "body"), ends, 0.01, 0.5)


def test_schedule() -> None:
    names = ("head", "neck", "late", "early")
    stages = build_stages(names, [2, 4, 6, 8], 0.1, 0.5)
    assert [s.groups for s in stages] == [names[:i] for i in range(1, 5)]
    assert [s.lr for s in stages] == pytest.approx([0.1, 0.05, 0.025, 0.0125])
    base = build_stages(names, [2, 4, 6, 8], 0.1, 0.5, baseline=True)
    assert len(base) == 1 and base[0].groups == names and base[0].end_step == 8
    for factor in (0, -1, 1, float("nan")):
        with pytest.raises(ValueError):
            build_stages(names, [2, 4, 6, 8], 0.1, factor)


def test_accumulation_and_bn() -> None:
    torch = pytest.importorskip("torch")
    from hw1.train import start_training, train_step

    nn = torch.nn

    class Tiny:
        def __init__(self) -> None:
            self.factor = 1.0
            self.model = nn.Sequential(nn.BatchNorm2d(1), nn.Conv2d(1, 1, 1))
            self.model.register_parameter("fixed", nn.Parameter(torch.ones(1), requires_grad=False))

        def parameter_groups(self) -> dict[str, list[torch.nn.Parameter]]:
            return {
                "head": list(self.model[1].parameters()),
                "body": list(self.model[0].parameters()),
                "fixed": [self.model.fixed],
            }

        def loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, dict]:
            return self.model(batch).square().mean() * self.factor, {}

    torch.manual_seed(42)
    model = Tiny()
    steps = build_stages(("head", "body"), [1, 2], 0.01, 0.5)
    state = start_training(model, steps, accumulation=2)
    batch = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
    bn, head = model.model
    initial = head.weight.detach().clone()
    model.model.eval()
    assert not train_step(batch, state)["updated"]
    assert torch.equal(initial, head.weight)
    assert state.global_step == 0 and not bn.training and bn.weight.grad is None
    assert train_step(batch, state)["lr"] == {"head": 0.01, "body": 0}
    assert not torch.equal(initial, head.weight)
    assert bn.num_batches_tracked.item() == 0
    momentum = state.optimizer.state[head.weight]["momentum_buffer"]
    head.weight.grad = torch.ones_like(head.weight)
    state.prepare_step()
    assert head.weight.grad is None
    assert state.optimizer.state[head.weight]["momentum_buffer"] is momentum
    assert bn.weight.requires_grad and not model.model.fixed.requires_grad
    assert not train_step(batch, state)["updated"]
    model.factor = float("nan")
    with pytest.raises(FloatingPointError):
        train_step(batch, state)
    model.factor = 1.0
    assert state.pending == 0 and state.global_step == 1
    assert all(p.grad is None for p in model.model.parameters())
    assert not train_step(batch, state)["updated"]
    assert train_step(batch, state)["lr"] == {"head": 0.005, "body": 0.005}
    assert bn.num_batches_tracked.item() == 4
    with pytest.raises(StopIteration):
        train_step(batch, state)
