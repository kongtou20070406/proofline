"""Tests for Proofline v0.9:
1. Zero-registration `@triton.jit`, unseen `autograd.Function`, unseen `torch.library.custom_op`, and `DCNv4`;
2. Two-phase Autoregressive LLM `Prefill + Multi-Step KV-Cache Decode`, GQA, and `W4A16`/`W8A16` ridge shift;
3. Data-dependent `.item()`/`nonzero`/bool-mask control flow & Top-K MoE `[collapsed, uniform, skewed]` bounds.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    LLMConfig,
    LLMQuantSpec,
    MoELayerConfig,
    PrecisionSpec,
    analyze,
    analyze_llm_generation,
    analyze_moe_routing_bounds,
    canonical_report,
    dag_from_torch_module,
    emit_llm_trajectory_lean4_certificate,
    llm_quantization_sweep,
    precision_sweep,
    prove_llm_trajectory_z3,
    prove_moe_routing_bounds_z3,
    trace_dynamic_module_bounds,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _unregistered_triton_swiglu_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask)
        u = tl.load(up_ptr + offs, mask=mask)
        act = g * tl.sigmoid(g) * u
        tl.store(out_ptr + offs, act, mask=mask)

    @triton.jit
    def _unregistered_triton_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(axis=0)
        pid_n = tl.program_id(axis=1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, K, BLOCK_K):
            a = tl.load(a_ptr + offs_m[:, None] * K + offs_k[None, :])
            b = tl.load(b_ptr + offs_k[:, None] * N + offs_n[None, :])
            acc += tl.dot(a, b)
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)


# ---------------------------------------------------------------------------
# Completely UNREGISTERED custom CUDA / C++ operators (zero `register_custom_op`!)
# ---------------------------------------------------------------------------


class UnseenDeformV5Function(torch.autograd.Function):
    """Brand-new custom deformable operator NOT in Proofline's built-in registry."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        offset_mask: torch.Tensor,
        kernel_h: int = 3,
        kernel_w: int = 3,
        stride_h: int = 1,
        stride_w: int = 1,
        pad_h: int = 1,
        pad_w: int = 1,
        dilation_h: int = 1,
        dilation_w: int = 1,
        group: int = 4,
    ) -> torch.Tensor:
        raise RuntimeError("Missing compiled _C.deform_v5_cuda_forward binary")


def unseen_gated_delta_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch sibling reference that Proofline should auto-discover without registration!"""
    # Unfused reference (materializes intermediate tensors if run naively, but gives exact FLOPs & shape)
    scores = torch.matmul(q, k.transpose(-2, -1)) * decay.unsqueeze(-1)
    return torch.matmul(scores, v)


class UnseenGatedDeltaCudaFunction(torch.autograd.Function):
    """Unregistered CUDA autograd.Function paired with `unseen_gated_delta_ref` in module globals."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("CUDA extension gated_delta_cuda not compiled on CPU")


class DCNv4Function(torch.autograd.Function):
    """Matches OpenGVLab/DCNv4 CUDA autograd.Function signature."""

    @staticmethod
    def forward(
        ctx,
        input_t: torch.Tensor,
        offset_mask: torch.Tensor,
        kernel_h: int,
        kernel_w: int,
        stride_h: int,
        stride_w: int,
        pad_h: int,
        pad_w: int,
        dilation_h: int,
        dilation_w: int,
        group: int,
        group_channels: int,
        offset_scale: float,
        im2col_step: int,
        remove_center: int,
    ) -> torch.Tensor:
        raise RuntimeError("DCNv4.ext.dcnv4_forward requires CUDA")


class _MockDCNv4Block(nn.Module):
    """Exact architectural structure of OpenGVLab/DCNv4 module."""

    def __init__(self, channels: int = 64, group: int = 4, kernel_size: int = 3) -> None:
        super().__init__()
        self.channels = channels
        self.group = group
        self.group_channels = channels // group
        self.kernel_size = kernel_size
        padded_om = int(math.ceil((group * kernel_size * kernel_size * 3) / 8) * 8)
        self.value_proj = nn.Linear(channels, channels)
        self.dw_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.offset_mask = nn.Linear(channels, padded_om)
        self.output_proj = nn.Linear(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, H, W, C)
        n, h, w, c = x.shape
        v = self.value_proj(x)
        feat = self.dw_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        om = self.offset_mask(feat)
        y = DCNv4Function.apply(
            v, om, self.kernel_size, self.kernel_size, 1, 1, 1, 1, 1, 1, self.group, self.group_channels, 1.0, 256, 0
        )
        return self.output_proj(y.view(n, h, w, c))


@pytest.mark.skipif(not HAS_TRITON, reason="triton not installed")
def test_zero_registration_triton_jit_ast_and_grid_inference() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    class _UnregisteredTritonMLP(nn.Module):
        def __init__(self, m_dim: int = 128, k_dim: int = 256, n_dim: int = 128) -> None:
            super().__init__()
            self.w_gate = nn.Parameter(torch.randn(k_dim, n_dim))
            self.w_up = nn.Parameter(torch.randn(k_dim, n_dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            m_dim, k_dim = x.shape
            n_dim = self.w_gate.shape[1]
            gate = torch.empty((m_dim, n_dim), device=x.device, dtype=x.dtype)
            up = torch.empty((m_dim, n_dim), device=x.device, dtype=x.dtype)
            out = torch.empty((m_dim, n_dim), device=x.device, dtype=x.dtype)

            grid_mm = lambda META: (m_dim // META["BLOCK_M"], n_dim // META["BLOCK_N"])
            _unregistered_triton_matmul_kernel[grid_mm](
                x, self.w_gate, gate, m_dim, n_dim, k_dim, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64
            )
            _unregistered_triton_matmul_kernel[grid_mm](
                x, self.w_up, up, m_dim, n_dim, k_dim, BLOCK_M=64, BLOCK_N=64, BLOCK_K=64
            )
            n_el = out.numel()
            _unregistered_triton_swiglu_kernel[(n_el // 128,)](gate, up, out, n_el, BLOCK_SIZE=128)
            return out

    mod = _UnregisteredTritonMLP(128, 256, 128)
    r = analyze(mod, (128, 256), gpu, dtype="bf16")
    assert r["ok"] is True
    assert "_unregistered_triton_matmul_kernel" in r["auto_inferred_ops"]
    assert "_unregistered_triton_swiglu_kernel" in r["auto_inferred_ops"]
    # Two 128x256x128 matmuls = 2 * (2 * 128 * 256 * 128) = 16,777,216 FLOPs + SwiGLU elementwise FLOPs
    expected_mm_flops = 2 * (2 * 128 * 256 * 128)
    assert r["W_GFLOP"] * 1e9 >= expected_mm_flops

    dag = dag_from_torch_module(mod, (128, 256), dtype="bf16", gpu=gpu)
    assert dag.notes["trace_error"] is None
    assert "_unregistered_triton_matmul_kernel" in dag.notes["auto_inferred_ops"]


def test_dcnv4_and_zero_registration_autograd_and_torch_library_ops() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. DCNv4 full block
    dcn4 = _MockDCNv4Block(channels=64, group=4, kernel_size=3)
    r_dcn4 = analyze(dcn4, (2, 32, 32, 64), gpu, dtype="bf16")
    assert r_dcn4["ok"] is True
    assert r_dcn4["custom_ops_used"].get("dcnv4_func") == 1
    assert r_dcn4["W_GFLOP"] > 0.0

    # 2. Completely UNREGISTERED `UnseenDeformV5Function` (stride=2 spatial downsampling inferred automatically!)
    class _UnseenV5Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.om = nn.Linear(64, 112)
            self.post = nn.Linear(64, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = UnseenDeformV5Function.apply(x, self.om(x[:, ::2, ::2, :]), 3, 3, 2, 2, 1, 1, 1, 1, 4)
            return self.post(y)

    r_v5 = analyze(_UnseenV5Model(), (1, 32, 32, 64), gpu, dtype="bf16")
    assert r_v5["ok"] is True
    assert r_v5["auto_inferred_ops"].get("UnseenDeformV5Function") == "autograd_signature_synthesis"

    # 3. Completely UNREGISTERED `UnseenGatedDeltaCudaFunction` auto-discovering `unseen_gated_delta_ref`!
    class _UnseenDeltaBlock(nn.Module):
        def forward(self, qkv: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
            q, k, v = qkv.unbind(2)
            return UnseenGatedDeltaCudaFunction.apply(q, k, v, decay)

    r_delta = analyze(_UnseenDeltaBlock(), ((2, 4, 3, 128, 32), (2, 4, 128)), gpu, dtype="bf16")
    assert r_delta["ok"] is True
    assert r_delta["auto_inferred_ops"].get("UnseenGatedDeltaCudaFunction") == "sibling_ref:unseen_gated_delta_ref"
    # Fused 1-kernel HBM traffic, NOT unfused intermediate score matrix!
    assert r_delta["n_kernels"] == 1
    assert r_delta["Q_fused_MB"] < 0.5

    # 4. Completely UNREGISTERED `torch.library.custom_op` lacking `register_fake` / `Meta` kernel!
    if hasattr(torch.library, "custom_op"):

        @torch.library.custom_op("proofline_test_unseen::fused_linear_gate", mutates_args=())
        def _fused_linear_gate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("CUDA-only C++ kernel")

        class _CustomLibBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.randn(96, 64))
                self.out = nn.Linear(96, 32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = torch.ops.proofline_test_unseen.fused_linear_gate(x, self.w)
                return self.out(F.silu(h))

        r_lib = analyze(_CustomLibBlock(), (2, 16, 64), gpu, dtype="bf16")
        assert r_lib["ok"] is True
        assert "proofline_test_unseen::fused_linear_gate" in r_lib["auto_inferred_ops"]


def test_llm_prefill_kv_decode_gqa_quant_ridge_and_lean4(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    cfg_gqa = LLMConfig(
        name="GQA-8B",
        n_layers=32,
        d_model=4096,
        n_q_heads=32,
        n_kv_heads=8,
        d_ff=14336,
        mlp_type="swiglu",
        vocab_size=128256,
    )
    cfg_mha = LLMConfig(
        name="MHA-8B",
        n_layers=32,
        d_model=4096,
        n_q_heads=32,
        n_kv_heads=32,
        d_ff=14336,
        mlp_type="swiglu",
        vocab_size=128256,
    )

    r_gqa_bf16 = analyze_llm_generation(cfg_gqa, gpu, prompt_len=2048, gen_len=256, batch_size=1, quant="bf16")
    r_mha_bf16 = analyze_llm_generation(cfg_mha, gpu, prompt_len=2048, gen_len=256, batch_size=1, quant="bf16")

    # Prefill is compute-bound; B=1 Decode is memory-bandwidth-bound
    assert r_gqa_bf16["prefill_bound_by"] == "compute"
    assert r_gqa_bf16["decode_bound_by"] == "memory"
    # GQA (8 KV heads vs 32 Q heads) cuts KV-cache HBM traffic & VRAM by exact 4.0x!
    assert abs(r_mha_bf16["Q_kv_read_total_MB"] / r_gqa_bf16["Q_kv_read_total_MB"] - 4.0) < 1e-9
    assert abs(r_mha_bf16["vram_kv_cache_GB"] / r_gqa_bf16["vram_kv_cache_GB"] - 4.0) < 1e-9

    # Weight-only quantization W8A16 (1 B/w) and W4A16 (0.5 B/w) on BF16 Tensor Cores shift AI ridge by 2x and 4x!
    sweep = llm_quantization_sweep(
        cfg_gqa,
        gpu,
        prompt_len=1024,
        gen_len=128,
        batch_size=1,
        formats=[
            LLMQuantSpec("bf16", kv_dtype="bf16"),
            LLMQuantSpec("w8a16", kv_dtype="bf16", group_size=0),
            LLMQuantSpec("w4a16", kv_dtype="bf16", group_size=0),
        ],
    )
    by_fmt = {row["weight_fmt"]: row for row in sweep}
    assert abs(by_fmt["w8a16"]["weight_ai_shift_vs_bf16"] - 2.0) < 1e-9
    assert abs(by_fmt["w4a16"]["weight_ai_shift_vs_bf16"] - 4.0) < 1e-9
    assert abs(by_fmt["bf16"]["critical_batch_size_decode"] / by_fmt["w4a16"]["critical_batch_size_decode"] - 4.0) < 1e-9
    assert by_fmt["w4a16"]["T_decode_total_ms"] < by_fmt["w8a16"]["T_decode_total_ms"] < by_fmt["bf16"]["T_decode_total_ms"]

    # Also verify general PrecisionSpec("w8a16") / PrecisionSpec("w4a16") on nn.Module
    tiny_lin = nn.Sequential(nn.Linear(512, 1024, bias=False), nn.Linear(1024, 512, bias=False))
    ps = precision_sweep(tiny_lin, (1, 512), gpu, formats=[PrecisionSpec("bf16"), PrecisionSpec("w8a16", group_size=0), PrecisionSpec("w4a16", group_size=0)])
    assert ps[2]["Q_MB"] < ps[1]["Q_MB"] < ps[0]["Q_MB"]

    # Z3 + Lean 4 trajectory verification
    z3_cert = prove_llm_trajectory_z3(cfg_gqa, gpu, prompt_len=512, gen_len=32, batch_size=1, quant="w4a16")
    assert z3_cert["proven"] is True

    has_lean = shutil.which("lean") is not None
    lean_cert = emit_llm_trajectory_lean4_certificate(
        cfg_gqa,
        gpu,
        str(tmp_path / "LLMTrajectoryCert.lean"),
        prompt_len=512,
        gen_len=32,
        batch_size=1,
        quant="w4a16",
        verify=has_lean,
    )
    assert lean_cert["certified_e2e_ns"] == lean_cert["prefill_ns"] + lean_cert["decode_ns"]
    if has_lean:
        assert lean_cert["verified"] is True


def test_dynamic_control_flow_and_moe_load_skew_bounds() -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. Real PyTorch SparseMoEBlock with `.item()`, `torch.where(mask)` (`nonzero`), and boolean indexing `x[mask]`!
    class _DynamicSparseMoE(nn.Module):
        def __init__(self, d_model: int = 64, d_exp: int = 128, n_experts: int = 4, top_k: int = 2) -> None:
            super().__init__()
            self.n_experts = n_experts
            self.top_k = top_k
            self.gate = nn.Linear(d_model, n_experts, bias=False)
            self.experts = nn.ModuleList(
                [nn.Sequential(nn.Linear(d_model, d_exp, bias=False), nn.SiLU(), nn.Linear(d_exp, d_model, bias=False)) for _ in range(n_experts)]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            flat = x.reshape(b * s, d)
            probs = F.softmax(self.gate(flat), dim=-1)
            weights, top_idx = torch.topk(probs, self.top_k, dim=-1)
            out = torch.zeros_like(flat)
            if (probs.sum() > 0).item():
                for e_idx, exp in enumerate(self.experts):
                    tok_pos, slot_pos = torch.where(top_idx == e_idx)
                    sub = flat[tok_pos]
                    y = exp(sub) * weights[tok_pos, slot_pos].unsqueeze(-1)
                    out = out.index_add(0, tok_pos, y)
            return out.reshape(b, s, d)

    dyn_moe = _DynamicSparseMoE(64, 128, n_experts=4, top_k=2)
    dyn_rep = trace_dynamic_module_bounds(dyn_moe, (2, 16, 64), gpu, dtype="bf16", selectivity_ratios=(0.25, 0.5, 1.0))
    assert dyn_rep["ok"] is True
    assert dyn_rep["T_min_us"] <= dyn_rep["T_max_us"]
    assert "item_scalar" in dyn_rep["dynamic_ops_detected"]
    assert any(k in dyn_rep["dynamic_ops_detected"] for k in ("nonzero", "nonzero_numpy"))

    # 2. Parametric Top-K MoE analytical + Z3 envelope (`collapsed_min_io` vs `balanced_uniform` vs `worst_skewed`)
    moe_cfg = MoELayerConfig(
        name="Mixtral-8x7B-FFN",
        d_model=4096,
        d_expert=14336,
        n_routed_experts=8,
        top_k=2,
        ep_degree=1,
        tile_m=16,
    )
    # Decode with N=4 tokens: collapsed activates K=2 experts, skewed/uniform activates min(8, 2*4)=8 experts (4x weight bytes!)
    b_dec = analyze_moe_routing_bounds(moe_cfg, n_tokens=4, gpu=gpu, quant="w4a16", skew=0.5)
    assert b_dec["active_experts_min"] == 2
    assert b_dec["active_experts_max"] == 8
    assert b_dec["Q_weights_max_MB"] > 3.9 * b_dec["Q_weights_min_MB"]
    assert b_dec["T_optimistic_lb_us"] <= b_dec["T_parametric_us"] <= b_dec["T_worst_skewed_us"]

    # Multi-GPU Expert Parallelism (`ep_degree=4`) with N=1024 tokens: worst-skewed straggler concentrates hot experts onto Rank 0!
    moe_ep4 = MoELayerConfig(
        name="Mixtral-8x7B-EP4",
        d_model=4096,
        d_expert=14336,
        n_routed_experts=8,
        top_k=2,
        ep_degree=4,
        tile_m=16,
    )
    b_ep4 = analyze_moe_routing_bounds(moe_ep4, n_tokens=1024, gpu=gpu, quant="bf16")
    assert b_ep4["worst_skewed"]["T_lower_bound_us"] > 3.5 * b_ep4["balanced_uniform"]["T_lower_bound_us"]

    # Z3 universal conservation proof over all integer load vectors
    z3_moe = prove_moe_routing_bounds_z3(moe_cfg, n_tokens=16, gpu=gpu, quant="w4a16")
    assert z3_moe["proven"] is True


def test_zero_ram_gguf_hybrid_ssm_gqa_and_speculative_bounds(tmp_path: Path) -> None:
    import struct
    from proofline import analyze_gguf_generation, inspect_gguf_header

    # Synthesize a compact valid GGUF v3 header for a hybrid 4-layer SSM+GQA model (zero actual weight payload needed!)
    gguf_file = tmp_path / "hybrid_test.gguf"
    kv_items = [
        ("general.architecture", 8, "qwen35"),
        ("general.name", 8, "SyntheticHybrid"),
        ("qwen35.block_count", 4, 4),
        ("qwen35.full_attention_interval", 4, 4),
        ("qwen35.embedding_length", 4, 512),
        ("qwen35.feed_forward_length", 4, 1536),
        ("qwen35.attention.head_count", 4, 8),
        ("qwen35.attention.head_count_kv", 4, 2),
        ("qwen35.attention.key_length", 4, 64),
        ("qwen35.ssm.state_size", 4, 64),
        ("qwen35.ssm.time_step_rank", 4, 8),
        ("qwen35.ssm.inner_size", 4, 512),
    ]
    tensors = [
        ("token_embd.weight", (512, 4096), 23, 0),
        ("blk.0.ffn_up.weight", (512, 1536), 23, 1024),
        ("blk.3.attn_q.weight", (512, 1024), 23, 2048),
        ("output.weight", (512, 4096), 14, 3072),
    ]
    with gguf_file.open("wb") as fh:
        fh.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_items)))
        for k, vt, val in kv_items:
            kb = k.encode("utf-8")
            fh.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
            if vt == 8:
                vb = val.encode("utf-8")
                fh.write(struct.pack("<Q", len(vb)) + vb)
            else:
                fh.write(struct.pack("<I", val))
        for nm, dims, tt, off in tensors:
            nb = nm.encode("utf-8")
            fh.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims:
                fh.write(struct.pack("<Q", d))
            fh.write(struct.pack("<IQ", tt, off))
        fh.write(b"\x00" * 8192)

    hdr = inspect_gguf_header(gguf_file)
    assert hdr["n_full_attn_layers"] == 1
    assert hdr["n_ssm_layers"] == 3
    rep = analyze_gguf_generation(gguf_file, GPU_PRESETS["rtx5090_measured"], prompt_len=256, gen_len=64, kv_dtype="q4_0", spec_tokens=4)
    assert rep["no_draft_ceiling_tok_per_s"] > 0.0
    assert rep["speculative"] is not None
    assert rep["speculative"]["full_accept_ceiling_tok_per_s"] > rep["no_draft_ceiling_tok_per_s"]
