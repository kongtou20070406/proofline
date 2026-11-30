"""Verify v0.7 implementation-invariant canonical ComputeDAG `G*`, Lean 4 equality, and FX optimizer."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    CustomOpCost,
    CustomOpSpec,
    analyze,
    canonical_report,
    emit_canonical_lean4_certificate,
    optimize_fx_module,
    prove_canonical_bound_z3,
    trace_canonical_dag,
)


def _math_step_ref(state: torch.Tensor, first: torch.Tensor, carry: torch.Tensor, weight: torch.Tensor, steps: int) -> torch.Tensor:
    cur = state
    for _ in range(steps):
        moved = F.conv2d(cur, weight, padding=1, groups=cur.shape[1])
        cur = moved * carry + first
    return cur


def _fused_rollout_kernel(state: torch.Tensor, first: torch.Tensor, carry: torch.Tensor, weight: torch.Tensor, steps: int) -> torch.Tensor:
    raise RuntimeError("Simulated fused persistent Triton rollout kernel")


class _UnoptimizedRecurrentBlock(nn.Module):
    """Naive Python implementation: zero-init step-0 conv, repeated in-loop gate/drive, unfused steps."""

    def __init__(self, c: int = 32) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(c, c, 1, bias=False)
        self.gate_conv = nn.Conv2d(c, c, 1, bias=True)
        self.dw_weight = nn.Parameter(torch.randn(c, 1, 3, 3) * 0.1)
        self.out_conv = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.in_conv(x)
        logits = self.gate_conv(feat)
        state = torch.zeros_like(feat)
        for _ in range(4):
            # Redundant in-loop gate & drive recomputation + step 0 multiplies zero `state`!
            delta = torch.sigmoid(logits)
            carry = 1.0 - delta
            first = feat * delta
            moved = F.conv2d(state, self.dw_weight, padding=1, groups=feat.shape[1])
            acc = torch.zeros_like(feat)
            state = acc + moved * carry + first
        return self.out_conv(state * torch.ones_like(state))


class _ExtremeOptimizedRecurrentBlock(nn.Module):
    """Hand-optimized fused implementation: hoisted invariants, skipped zero step 0, fused persistent kernel."""

    def __init__(self, src: _UnoptimizedRecurrentBlock) -> None:
        super().__init__()
        self.in_conv = src.in_conv
        self.gate_conv = src.gate_conv
        self.dw_weight = src.dw_weight
        self.out_conv = src.out_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.in_conv(x)
        logits = self.gate_conv(feat)
        delta = torch.sigmoid(logits)
        carry = 1.0 - delta
        first = feat * delta
        # Step 0 on zero state is identically `first`; remaining 3 steps run in fused kernel
        state = _fused_rollout_kernel(first, first, carry, self.dw_weight, 3)
        return self.out_conv(state)


def test_unoptimized_vs_extreme_fused_identical_canonical_z3_and_lean4(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    unopt = _UnoptimizedRecurrentBlock(32)
    opt = _ExtremeOptimizedRecurrentBlock(unopt)
    c_ops = {
        _fused_rollout_kernel: CustomOpSpec(
            name="fused_rollout_kernel",
            meta_fn=lambda s, f, c, w, steps: torch.empty_like(s),
            cost_fn=lambda s, f, c, w, steps, out=None: CustomOpCost(
                name="fused_rollout_kernel",
                kind="conv",
                flops_fwd=float(steps * (2 * 9 + 2) * s.numel()),
                kernels=1,
                serial_steps=1.0,
            ),
            ref_fn=_math_step_ref,
        )
    }

    rep_unopt = canonical_report(unopt, (1, 32, 64, 64), gpu=gpu, dtype="fp32")
    rep_opt = canonical_report(opt, (1, 32, 64, 64), gpu=gpu, dtype="fp32", custom_ops=c_ops)

    # Raw execution has strictly more FLOPs and stages on unoptimized model
    assert rep_unopt["W_raw_GFLOP"] > rep_opt["W_raw_GFLOP"]
    assert rep_unopt["W_eliminated_GFLOP"] > 0.0
    assert rep_unopt["raw_stages"] > rep_opt["raw_stages"]

    # Canonical optimal graph `G*` invariants MUST match exactly!
    assert abs(rep_unopt["W_canonical_GFLOP"] - rep_opt["W_canonical_GFLOP"]) < 1e-9
    assert abs(rep_unopt["Q_canonical_min_MB"] - rep_opt["Q_canonical_min_MB"]) < 1e-9
    assert abs(rep_unopt["T_canonical_abs_us"] - rep_opt["T_canonical_abs_us"]) < 1e-9

    z3_u = prove_canonical_bound_z3(rep_unopt["canonical_dag"], gpu, phase="forward")
    z3_o = prove_canonical_bound_z3(rep_opt["canonical_dag"], gpu, phase="forward")
    assert z3_u["proven"] is True and z3_o["proven"] is True
    assert abs(z3_u["T_canonical_abs_us"] - z3_o["T_canonical_abs_us"]) < 1e-9

    has_lean = shutil.which("lean") is not None
    lean_u = emit_canonical_lean4_certificate(
        rep_unopt["canonical_dag"], gpu, str(tmp_path / "UnoptCert.lean"), phase="forward", verify=has_lean
    )
    lean_o = emit_canonical_lean4_certificate(
        rep_opt["canonical_dag"], gpu, str(tmp_path / "OptCert.lean"), phase="forward", verify=has_lean
    )
    assert lean_u["work_flops"] == lean_o["work_flops"]
    assert lean_u["compulsory_bytes"] == lean_o["compulsory_bytes"]
    assert lean_u["certified_ns"] == lean_o["certified_ns"]
    if has_lean:
        assert lean_u["verified"] is True and lean_o["verified"] is True


def test_split_qkv_and_matmul_reassociation_invariance() -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. Split Q/K/V vs Fused QKV
    class _SplitQKV(nn.Module):
        def __init__(self, d: int = 256) -> None:
            super().__init__()
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
            return self.wo(F.scaled_dot_product_attention(q, k, v))

    class _FusedQKV(nn.Module):
        def __init__(self, d: int = 256) -> None:
            super().__init__()
            self.wqkv = nn.Linear(d, 3 * d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.wqkv(x).chunk(3, dim=-1)
            return self.wo(F.scaled_dot_product_attention(q, k, v))

    g_split, _ = trace_canonical_dag(_SplitQKV(256), (2, 128, 256), dtype="bf16", gpu=gpu)
    g_fused, _ = trace_canonical_dag(_FusedQKV(256), (2, 128, 256), dtype="bf16", gpu=gpu)
    assert len(g_split.nodes) == len(g_fused.nodes)
    z_split = prove_canonical_bound_z3(g_split, gpu, phase="forward")
    z_fused = prove_canonical_bound_z3(g_fused, gpu, phase="forward")
    assert z_split["proven"] and z_fused["proven"]
    assert abs(z_split["T_canonical_abs_us"] - z_fused["T_canonical_abs_us"]) < 1e-9
    assert abs(z_split["T_canonical_stage_us"] - z_fused["T_canonical_stage_us"]) < 1e-6

    # 2. Suboptimal `(X @ W1) @ W2` vs Optimal `X @ (W1 @ W2)`
    class _LeftAssoc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Parameter(torch.randn(256, 1024))
            self.w2 = nn.Parameter(torch.randn(1024, 32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x @ self.w1) @ self.w2

    class _RightAssoc(nn.Module):
        def __init__(self, src: _LeftAssoc) -> None:
            super().__init__()
            self.w1 = src.w1
            self.w2 = src.w2

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ (self.w1 @ self.w2)

    m_left = _LeftAssoc()
    m_right = _RightAssoc(m_left)
    rep_l = canonical_report(m_left, (2048, 256), gpu=gpu, dtype="fp32")
    rep_r = canonical_report(m_right, (2048, 256), gpu=gpu, dtype="fp32")
    assert rep_l["W_raw_GFLOP"] > 5.0 * rep_r["W_raw_GFLOP"]
    assert abs(rep_l["W_canonical_GFLOP"] - rep_r["W_canonical_GFLOP"]) < 1e-9
    assert abs(rep_l["T_canonical_abs_us"] - rep_r["T_canonical_abs_us"]) < 1e-9


def test_optimize_fx_module_executable_equivalence_and_cli(tmp_path: Path) -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    class _InefficientBlock(nn.Module):
        def __init__(self, d: int = 128) -> None:
            super().__init__()
            self.l1 = nn.Linear(d, d)
            self.l2 = nn.Linear(d, d)
            self.l3 = nn.Linear(d, d)
            self.w_big = nn.Parameter(torch.randn(d, 4 * d) * 0.05)
            self.w_small = nn.Parameter(torch.randn(4 * d, 16) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z0 = torch.zeros_like(x)
            o1 = torch.ones_like(x)
            x_clean = (z0 + x) * o1
            # Duplicate CSE call + 3 sibling shared-input linears + suboptimal `(A @ B) @ C`
            a = F.gelu(self.l1(x_clean))
            a_dup = F.gelu(self.l1(x_clean))
            b = self.l2(x_clean)
            c = self.l3(x_clean)
            h = a + a_dup + b + c
            return (h @ self.w_big) @ self.w_small

    torch.manual_seed(0)
    mod = _InefficientBlock(128).eval()
    x_test = torch.randn(512, 128)

    opt_gm, stats = optimize_fx_module(mod, x_test)
    assert stats["zero_identity_eliminated"] >= 2
    assert stats["cse_eliminated"] >= 1
    assert stats["reassociated_matmul_chains"] >= 1
    assert stats["fused_shared_input_linear_groups"] >= 1

    with torch.no_grad():
        y_ref = mod(x_test)
        y_opt = opt_gm(x_test)
    assert torch.allclose(y_ref, y_opt, atol=1e-4, rtol=1e-4)

    r_before = analyze(mod, (512, 128), gpu, dtype="fp32")
    r_after = analyze(opt_gm, (512, 128), gpu, dtype="fp32")
    assert r_after["W_GFLOP"] < r_before["W_GFLOP"]
    assert r_after["n_kernels"] < r_before["n_kernels"]
    assert r_after["T_stage_fwd_us"] < r_before["T_stage_fwd_us"]

    c_before = canonical_report(mod, (512, 128), gpu=gpu, dtype="fp32")
    c_after = canonical_report(opt_gm, (512, 128), gpu=gpu, dtype="fp32")
    assert abs(c_before["T_canonical_abs_us"] - c_after["T_canonical_abs_us"]) < 1e-9

    # CLI `--canonical --formal-z3` smoke check
    proc = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-X",
            "utf8",
            "-B",
            "-m",
            "proofline.cli",
            "--model",
            "examples/quickstart_models.py:transformer_block",
            "--input",
            "1,256,512",
            "--dtype",
            "bf16",
            "--canonical",
            "--formal-z3",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Canonical G*]" in proc.stdout
    assert "[Canonical Z3]" in proc.stdout
