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


class _StatefulMeter:
    def __init__(self) -> None:
        self.count: int = 0

    def log(self, h: torch.Tensor) -> torch.Tensor:
        self.count += 1
        return h * float(self.count)


class _StatefulMeterCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)
        self.meter = _StatefulMeter()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.down(torch.relu(self.up(self.meter.log(h)))) + anchor


class _StatefulRecurrentLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _StatefulMeterCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


class _PureAddAnchorCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(32, 32)
        self.down = nn.Linear(32, 32)

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        return self.down(torch.relu(self.up(h))) + anchor


class _DistinctAnchorLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _PureAddAnchorCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


class _StatefulAliasCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)
        self.meter = _StatefulMeter()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        meter = self.meter
        return self.down(torch.relu(self.up(meter.log(h)))) + anchor


class _StatefulAliasLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _StatefulAliasCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


class _PropertySpy:
    def __init__(self) -> None:
        self.reads: int = 0

    @property
    def ops(self) -> Any:
        self.reads += 1
        return torch


_GLOBAL_SPY = _PropertySpy()


class _GlobalPropertyCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down(_GLOBAL_SPY.ops.relu(self.up(h)))


class _GlobalPropertyLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _GlobalPropertyCore()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h)
        return h


_DEFAULT_METER = _StatefulMeter()


class _DefaultArgMeterCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)

    def forward(
        self, h: torch.Tensor, anchor: torch.Tensor, logger: Any = _DEFAULT_METER
    ) -> torch.Tensor:
        return self.down(torch.relu(self.up(logger.log(h)))) + anchor


class _DefaultArgMeterLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _DefaultArgMeterCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


class _EvilInt(int):
    calls: int = 0

    def __mul__(self, other: Any) -> Any:
        _EvilInt.calls += 1
        return super().__mul__(other)

    def __rmul__(self, other: Any) -> Any:
        _EvilInt.calls += 1
        return other * int(self)


_EVIL_SCALE = _EvilInt(2)


class _DefaultSubclassCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)

    def forward(
        self, h: torch.Tensor, anchor: torch.Tensor, scale: Any = _EVIL_SCALE
    ) -> torch.Tensor:
        return self.down(torch.relu(self.up(h * scale))) + anchor


class _DefaultSubclassLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _DefaultSubclassCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


class _MetaEqSpy(type):
    eq_calls: int = 0

    def __eq__(cls, other: object) -> bool:
        _MetaEqSpy.eq_calls += 1
        return other is int


class _SpoofedPrimitive(metaclass=_MetaEqSpy):
    mul_calls: int = 0

    def __rmul__(self, other: Any) -> Any:
        _SpoofedPrimitive.mul_calls += 1
        return other * 2


_SPOOFED_DEFAULT = _SpoofedPrimitive()


class _DefaultMetaSpyCore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.up = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16)

    def forward(
        self, h: torch.Tensor, anchor: torch.Tensor, scale: Any = _SPOOFED_DEFAULT
    ) -> torch.Tensor:
        return self.down(torch.relu(self.up(h * scale))) + anchor


class _DefaultMetaSpyLoop(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core = _DefaultMetaSpyCore()

    def forward(self, h: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        for _ in range(4):
            h = self.core(h, anchor)
        return h


def test_checkpoint_rejects_stateful_member_method_and_accounts_distinct_anchor() -> None:
    # P0-3a: self.meter.log(h), local alias `meter = self.meter`, stateful default arg,
    # primitive subclass, and metaclass-spoofed default arg must ALL be rejected with 0 side-effect calls!
    _DEFAULT_METER.count = 0
    _EvilInt.calls = 0
    _MetaEqSpy.eq_calls = 0
    _SpoofedPrimitive.mul_calls = 0
    for bad_model in (
        _StatefulRecurrentLoop(),
        _StatefulAliasLoop(),
        _DefaultArgMeterLoop(),
        _DefaultSubclassLoop(),
        _DefaultMetaSpyLoop(),
    ):
        plan_bad = plan_source(
            bad_model,
            (torch.randn(8, 16), torch.randn(8, 16)),
            mode="training",
            dtype="fp32",
            objective="memory",
        )
        dec_bad = plan_bad.explain()["decisions"][0]
        assert dec_bad["status"] == "skipped"
        assert "pure" in dec_bad["reason"]
    assert _DEFAULT_METER.count == 0
    assert _EvilInt.calls == 0
    assert _MetaEqSpy.eq_calls == 0
    assert _SpoofedPrimitive.mul_calls == 0

    # P1: Static purity inspection must NEVER evaluate @property on arbitrary globals!
    _GLOBAL_SPY.reads = 0
    plan_prop = plan_source(
        _GlobalPropertyLoop(),
        torch.randn(8, 16),
        mode="training",
        dtype="fp32",
        objective="memory",
    )
    assert _GLOBAL_SPY.reads == 0
    assert plan_prop.explain()["decisions"][0]["status"] == "skipped"

    # P1-4: Distinct anchor storage, sliced view backing storage, and shared storage!
    distinct = _DistinctAnchorLoop()
    h = torch.randn(32, 32)
    anchor = torch.randn(32, 32)
    # Independent contiguous anchor: 4x4 KiB (h) + 4 KiB (anchor) = 20 KiB
    plan_tight = plan_source(
        distinct,
        (h, anchor),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.016,
    )
    dec_tight = plan_tight.explain()["decisions"][0]
    assert dec_tight["status"] == "skipped" and dec_tight["reason"] == "budget_infeasible"
    assert dec_tight["minimum_candidate_bytes"] >= 20 * 1024

    plan_ok = plan_source(
        distinct,
        (h, anchor),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.021,
    )
    dec_ok = plan_ok.explain()["decisions"][0]
    assert dec_ok["status"] == "applied"

    # Sliced view anchor backed by 128 KiB storage: total retained = 4x4 KiB + 128 KiB = 144 KiB!
    sliced_anchor = torch.randn(1024, 32)[:32]
    plan_slice = plan_source(
        distinct,
        (h, sliced_anchor),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.021,
    )
    dec_slice = plan_slice.explain()["decisions"][0]
    assert dec_slice["status"] == "skipped" and dec_slice["reason"] == "budget_infeasible"
    assert dec_slice["minimum_candidate_bytes"] >= 144 * 1024

    # Shared storage (anchor shares storage with h): total retained = 4x4 KiB = 16 KiB!
    plan_shared = plan_source(
        distinct,
        (h, h),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.0165,
    )
    dec_shared = plan_shared.explain()["decisions"][0]
    assert dec_shared["status"] == "applied"

    # Expanded view anchor (128 B backing storage): total retained = 4x4 KiB + 128 B = 16,512 B!
    expanded_anchor = torch.randn(1, 32).expand(32, 32)
    plan_expand = plan_source(
        distinct,
        (h, expanded_anchor),
        mode="training",
        dtype="fp32",
        memory_budget_mb=0.0166,
    )
    dec_expand = plan_expand.explain()["decisions"][0]
    assert dec_expand["status"] == "applied"
    assert dec_expand["saved_bytes_after"] <= 16512
    assert dec_ok["saved_bytes_after"] <= 21 * 1024
