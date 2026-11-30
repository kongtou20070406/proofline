"""Verify v0.8 real-world coverage: SDPA FlashAttention parity, ConvTranspose, Embedding, Multi-input, and Conv+BN folding."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    analyze,
    canonical_report,
    dag_from_torch_module,
    emit_canonical_lean4_certificate,
    optimize_fx_module,
    phase_report,
    prove_canonical_bound_z3,
)


def flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    raise RuntimeError("Simulated CUDA flash_attn extension")


def test_sdpa_meta_no_math_fallback_and_manual_flash_lean_invariance(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. Long-sequence F.scaled_dot_product_attention must NOT materialize N^2 attention matrix in HBM
    class _FusedSDPA(nn.Module):
        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            q, k, v = qkv.unbind(2)
            return F.scaled_dot_product_attention(q, k, v)

    class _ManualAttn(nn.Module):
        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            q, k, v = qkv.unbind(2)
            scale = q.shape[-1] ** -0.5
            probs = F.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
            return probs @ v

    class _ExternalFlashAttn(nn.Module):
        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            # flash_attn_func expects (B, N, H, D)
            q, k, v = qkv.permute(0, 3, 2, 1, 4).unbind(2)
            return flash_attn_func(q, k, v, causal=False).transpose(1, 2)

    r_sdpa = analyze(_FusedSDPA(), (2, 8, 3, 1024, 64), gpu, dtype="bf16")
    assert r_sdpa["ok"] is True
    assert r_sdpa["n_stages"] == 1
    assert r_sdpa["custom_ops_used"] == {}
    # Compulsory QKV (6.29 MB) + Out (2.10 MB) = 8.39 MB, NOT 302 MB math-SDPA N^2 materialization!
    assert r_sdpa["Q_fused_MB"] < 12.0

    # 2. Manual Attention, F.scaled_dot_product_attention, and flash_attn_func unify to identical G* & Lean4 bound!
    c_manual = canonical_report(_ManualAttn(), (2, 8, 3, 256, 64), gpu=gpu, dtype="bf16")
    c_sdpa = canonical_report(_FusedSDPA(), (2, 8, 3, 256, 64), gpu=gpu, dtype="bf16")
    c_flash = canonical_report(_ExternalFlashAttn(), (2, 8, 3, 256, 64), gpu=gpu, dtype="bf16")

    assert c_manual["n_canonical_stages"] == c_sdpa["n_canonical_stages"] == c_flash["n_canonical_stages"] == 1
    assert abs(c_manual["W_canonical_GFLOP"] - c_sdpa["W_canonical_GFLOP"]) < 1e-9
    assert abs(c_sdpa["W_canonical_GFLOP"] - c_flash["W_canonical_GFLOP"]) < 1e-9
    assert abs(c_manual["T_canonical_abs_us"] - c_sdpa["T_canonical_abs_us"]) < 1e-9
    assert abs(c_sdpa["T_canonical_abs_us"] - c_flash["T_canonical_abs_us"]) < 1e-9

    has_lean = shutil.which("lean") is not None
    lu = emit_canonical_lean4_certificate(
        c_manual["canonical_dag"], gpu, str(tmp_path / "ManualAttn.lean"), phase="forward", verify=has_lean
    )
    lf = emit_canonical_lean4_certificate(
        c_sdpa["canonical_dag"], gpu, str(tmp_path / "FusedSDPA.lean"), phase="forward", verify=has_lean
    )
    assert lu["work_flops"] == lf["work_flops"]
    assert lu["certified_ns"] == lf["certified_ns"]
    if has_lean:
        assert lu["verified"] and lf["verified"]


def test_conv_transpose_exact_flops() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]
    # B=1, Cin=128, Cout=64, H_in=16, W_in=16, k=4, stride=2, pad=1 -> exact FLOPs = 2 * 1 * 128 * 16 * 16 * 64 * 16 = 67,108,864
    ct = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False)
    r = analyze(ct, (1, 128, 16, 16), gpu, dtype="fp32")
    assert r["ok"] is True
    assert round(r["W_GFLOP"] * 1e9) == 67_108_864
    rep = phase_report(ct, (1, 128, 16, 16), gpu=gpu, dtype="fp32")
    assert round(rep["计算量_GFLOP"] * 1e9) == 67_108_864


def test_sparse_embedding_gather_and_multi_input_dit_wm() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. Sparse embedding gather: 64 tokens from 65536x512 vocab (67.1 MB table in bf16) reads only ~65.5 KB!
    emb = nn.Embedding(65536, 512)
    ids = torch.zeros((1, 64), dtype=torch.long)
    r_emb = analyze(emb, ids, gpu, dtype="bf16")
    assert r_emb["ok"] is True
    assert r_emb["W_GFLOP"] == 0.0
    assert r_emb["Q_fused_MB"] < 0.25  # ~0.13 MB (read + write + int64 indices), NOT 67.1 MB full table!

    c_emb = canonical_report(emb, ids, gpu=gpu, dtype="bf16")
    assert c_emb["Q_canonical_min_MB"] < 0.25

    # 2. Multi-input Diffusion / Action-Conditioned World Model (positional tuple + kwargs dict + mixed int64/bf16)
    class _ActionCondDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.obs_proj = nn.Linear(64, 128)
            self.t_emb = nn.Embedding(1000, 128)
            self.act_proj = nn.Linear(8, 128)
            self.out_proj = nn.Linear(128, 64)

        def forward(self, obs: torch.Tensor, timestep: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
            h = self.obs_proj(obs) + self.t_emb(timestep).unsqueeze(1)
            if action is not None:
                h = h + self.act_proj(action).unsqueeze(1)
            return self.out_proj(F.silu(h))

    wm = _ActionCondDiT()
    pos_spec = (torch.zeros(2, 32, 64), torch.zeros(2, dtype=torch.long))
    kw_spec = {"action": (2, 8)}

    r_wm = analyze(wm, (pos_spec, kw_spec), gpu, dtype="bf16")
    assert r_wm["ok"] is True
    assert r_wm["W_GFLOP"] > 0.0

    dag_wm = dag_from_torch_module(wm, (pos_spec, kw_spec), dtype="bf16", gpu=gpu)
    assert dag_wm.notes["trace_error"] is None

    c_wm = canonical_report(wm, (pos_spec, kw_spec), gpu=gpu, dtype="bf16")
    assert c_wm["T_canonical_abs_us"] > 0.0


def test_eval_conv_bn_folding_invariance_and_fx_optimizer() -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    torch.manual_seed(7)
    unfolded = nn.Sequential(
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(),
    ).eval()
    # Randomize BN running stats so folding is non-trivial
    with torch.no_grad():
        unfolded[1].running_mean.normal_()
        unfolded[1].running_var.uniform_(0.5, 2.0)
        unfolded[1].weight.normal_(1.0, 0.1)
        unfolded[1].bias.normal_(0.0, 0.1)

    folded_ref = nn.Sequential(
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=True),
        nn.ReLU(),
    ).eval()

    c_unfolded = canonical_report(unfolded, (1, 32, 64, 64), gpu=gpu, dtype="fp32")
    c_folded = canonical_report(folded_ref, (1, 32, 64, 64), gpu=gpu, dtype="fp32")

    assert abs(c_unfolded["W_canonical_GFLOP"] - c_folded["W_canonical_GFLOP"]) < 1e-9
    assert abs(c_unfolded["Q_canonical_min_MB"] - c_folded["Q_canonical_min_MB"]) < 1e-9
    assert abs(c_unfolded["T_canonical_abs_us"] - c_folded["T_canonical_abs_us"]) < 1e-9
    assert prove_canonical_bound_z3(c_unfolded["canonical_dag"], gpu, phase="forward")["proven"] is True

    # Verify `optimize_fx_module` physically fuses Conv+BN and matches exact numerical outputs
    x_cpu = torch.randn(2, 32, 32, 32)
    opt_gm, stats = optimize_fx_module(unfolded, x_cpu)
    assert stats["eval_bn_folded"] == 1
    with torch.no_grad():
        assert torch.allclose(unfolded(x_cpu), opt_gm(x_cpu), atol=1e-5, rtol=1e-5)
    assert analyze(opt_gm, (2, 32, 32, 32), gpu, dtype="fp32")["n_kernels"] < analyze(unfolded, (2, 32, 32, 32), gpu, dtype="fp32")["n_kernels"]
