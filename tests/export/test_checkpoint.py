"""A training author can trade saved activations for recomputation explicitly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from examples.source_export import TrainingStack
from proofline import SourcePlan, plan_source


def _step(
    model: nn.Module, sample: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], int, torch.Tensor]:
    torch.manual_seed(7)
    model.zero_grad(set_to_none=True)
    x: torch.Tensor = sample.detach().clone().requires_grad_()
    params: set[torch.UntypedStorage] = {
        p.untyped_storage() for p in model.parameters()
    }
    kept: set[torch.UntypedStorage] = set()

    def save(t: torch.Tensor) -> torch.Tensor:
        kept.add(t.untyped_storage())
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(save, lambda t: t):
        out: torch.Tensor = model(x)
    out.sum().backward()
    assert x.grad is not None
    gradients: list[torch.Tensor] = [
        p.grad.clone() for p in model.parameters() if p.grad is not None
    ]
    return (
        out,
        x.grad,
        gradients,
        sum(s.nbytes() for s in kept - params),
        torch.get_rng_state(),
    )


def test_training_budget_replays_with_exact_saved_bytes_and_gradients(
    tmp_path: Path,
) -> None:
    model: TrainingStack = TrainingStack()
    sample: torch.Tensor = torch.randn(64, 32)
    plan: SourcePlan = plan_source(
        model,
        sample,
        gpu="h100",
        dtype="fp32",
        mode="training",
        objective="training-throughput",
        memory_budget_mb=0.15,
    )
    decision: dict[str, Any] = plan.explain()["decisions"][0]
    assert decision["kind"] == "activation_checkpoint"
    assert decision["status"] == "applied"
    assert 0 < len(decision["block_indices"]) < len(model.blocks)
    plan.export(tmp_path / "pkg", patch=tmp_path / "training.patch")
    assert "use_reentrant=False" in (tmp_path / "pkg/model.py").read_text()
    edited: nn.Module = plan.compile()
    baseline = _step(model, sample)
    candidate = _step(edited, sample)
    assert baseline[3] > 150000 >= candidate[3]
    assert decision["saved_bytes_before"] >= baseline[3]
    assert decision["saved_bytes_after"] >= candidate[3]
    torch.testing.assert_close(baseline[:3], candidate[:3], atol=0, rtol=0)
    assert torch.equal(baseline[-1], candidate[-1])
    # Changed shapes and training state select the original implementation.
    alternate: torch.Tensor = sample[:3]
    torch.testing.assert_close(_step(model, alternate), _step(edited, alternate))
    model.eval()
    edited.eval()
    torch.testing.assert_close(_step(model, sample), _step(edited, sample))


def test_unachievable_budget_and_stateful_block_report_reference() -> None:
    model: TrainingStack = TrainingStack()
    plan: SourcePlan = plan_source(
        model,
        (64, 32),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.0,
    )
    decision: dict[str, Any] = plan.explain()["decisions"][0]
    assert decision["reason"] == "budget_infeasible" and decision["status"] == "skipped"
    assert decision["minimum_candidate_bytes"] > 0
    assert decision["saved_bytes_before"] == decision["saved_bytes_after"]
    model.blocks.append(nn.BatchNorm1d(32))
    guarded: SourcePlan = plan_source(
        model, (64, 32), mode="training", objective="memory"
    )
    assert "buffers" in guarded.explain()["decisions"][0]["reason"]
    with pytest.raises(ValueError, match="training"):
        plan_source(model, (64, 32), mode="inference", memory_budget_mb=1.0)


class _RecurrentCore(nn.Module):
    def __init__(self, width: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.norm: nn.Module = (
            nn.RMSNorm(width) if hasattr(nn, "RMSNorm") else nn.LayerNorm(width)
        )
        self.w_gate: nn.Linear = nn.Linear(width, hidden, bias=False)
        self.w_up: nn.Linear = nn.Linear(width, hidden, bias=False)
        self.w_down: nn.Linear = nn.Linear(hidden, width, bias=False)

    def forward(self, h: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        u = self.norm(h)
        y = self.w_down(torch.nn.functional.silu(self.w_gate(u)) * self.w_up(u))
        return x0 + y


class _AnchoredRecurrentModel(nn.Module):
    def __init__(self, steps: int = 6, width: int = 32) -> None:
        super().__init__()
        self.steps: int = steps
        self.core: _RecurrentCore = _RecurrentCore(width=width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for _ in range(self.steps):
            h = self.core(h, x)
        return h


def test_shared_weight_recurrent_loop_partial_checkpointing() -> None:
    torch.manual_seed(19)
    model = _AnchoredRecurrentModel(steps=6, width=32)
    sample = torch.randn(32, 32)
    baseline = _step(model, sample)
    # Budget half the baseline saved activation storage so DP picks a strict subset of steps.
    budget_mb = (baseline[3] * 0.65) / 1_000_000.0
    plan: SourcePlan = plan_source(
        model,
        sample,
        gpu="h100",
        dtype="fp32",
        mode="training",
        objective="training-throughput",
        memory_budget_mb=budget_mb,
    )
    decision: dict[str, Any] = plan.explain()["decisions"][0]
    assert decision["kind"] == "activation_checkpoint"
    assert decision["status"] == "applied"
    assert 0 < len(decision["block_indices"]) < model.steps
    edited: nn.Module = plan.compile()
    candidate = _step(edited, sample)
    assert candidate[3] < baseline[3]
    assert candidate[3] <= int(budget_mb * 1_000_000) + 8192
    torch.testing.assert_close(candidate[:3], baseline[:3], atol=1e-6, rtol=1e-6)
    # Runtime step-count expansion (test-time scaling) safely falls back without crashing.
    model.steps = 8
    edited.steps = 8
    torch.testing.assert_close(_step(edited, sample)[:3], _step(model, sample)[:3], atol=1e-6, rtol=1e-6)
