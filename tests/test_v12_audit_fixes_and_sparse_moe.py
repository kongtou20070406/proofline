"""Zero-GPU formal verification & regression tests for Proofline v1.2:
1. Soundness counterexamples from independent audit (L2 disjoint/tiny slices, identity canonical I/O,
   incomplete trace rejection, 1x1 Cholesky launch bound, Lean 4 fractional-BW directional rounding,
   EP MoE rank Pigeonhole `[1,0,1,0]` bound, GGUF MoE Top-K / unpadded payload / tied LM head / Q5_0 KV,
   FX broadcast/alpha/RNG safety, top-level Chrome trace list, multi-step ProfilerStep windows, 0-D index_put_).
2. `Qwen3.8-Flash-Next` (125B-A6B, 512E Top-10 + 1 shared, 3:1 GDN + QSA 2048 KV budget, 51.2B N-gram)
   and `Qwen3.5-122B-A10B` (256E Top-8) formal trajectory & tiered VRAM + Host-DDR5 offload proofs.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from proofline import (
    GPU,
    GPU_PRESETS,
    MoELayerConfig,
    analyze,
    analyze_gguf_generation,
    analyze_llm_generation,
    analyze_moe_offload_placement,
    analyze_moe_routing_bounds,
    attribute_from_profiler_trace,
    canonical_report,
    dag_from_torch_module,
    inspect_gguf_header,
    optimize_fx_module,
    prove_hybrid_moe_offload_bound_z3,
    prove_llm_trajectory_z3,
    prove_moe_routing_bounds_z3,
    qwen3_5_122b_a10b_config,
    qwen3_8_flash_next_config,
)
from proofline.formal_prover import (
    emit_canonical_lean4_certificate,
    emit_lean4_certificate,
    prove_canonical_bound_z3,
    prove_lower_bound_z3,
)


def test_l2_slice_ordering_invariants_and_scalar_index_put() -> None:
    dev = GPU(
        "Test64MB_L2",
        F=200e12,
        BW=1000e9,
        t=10e-6,
        F_fp32=100e12,
        tau_graph=0.1e-6,
        sram_bytes=64 * 1024 * 1024,
        l2_bw_gbs=8000.0,
    )

    class _DisjointParameterHalves(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 8M fp32 = 32 MiB parameter split into two disjoint 16 MiB halves across 2 stages
            self.big_p = nn.Parameter(torch.zeros(8 * 1024 * 1024, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            half = self.big_p.numel() // 2
            a = torch.sum(self.big_p[:half]) + x
            b = torch.sum(self.big_p[half:]) + a
            return b

    rep_disj = analyze(_DisjointParameterHalves(), (1,), dev, dtype="fp32")
    # Disjoint halves have 0 overlapping bytes -> L2 recurrent MUST NEVER drop below T_abs_floor!
    assert rep_disj["repeated_param_MB"] == 0.0
    assert rep_disj["T_abs_floor_fwd_us"] <= rep_disj["T_stage_l2_recurrent_us"] + 1e-9
    assert rep_disj["T_stage_l2_recurrent_us"] <= rep_disj["T_stage_fwd_us"] + 1e-9

    class _TinyParameterSlices(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.big_p = nn.Parameter(torch.zeros(8 * 1024 * 1024, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s1 = torch.sin(self.big_p[:1]) + x
            s2 = torch.cos(self.big_p[:1]) + s1
            return s2

    rep_tiny = analyze(_TinyParameterSlices(), (1,), dev, dtype="fp32")
    # Re-reading a 4-byte slice must NEVER charge 32 MiB of L2 traffic (> cold T_stage_fwd)!
    assert rep_tiny["T_stage_l2_recurrent_us"] <= rep_tiny["T_stage_fwd_us"] + 1e-9
    assert rep_tiny["T_abs_floor_fwd_us"] <= rep_tiny["T_stage_l2_recurrent_us"] + 1e-9

    class _ScalarIndexPutMod(nn.Module):
        def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
            y = x.clone()
            y.index_put_((idx,), torch.tensor(0.0, device=x.device, dtype=x.dtype))
            return y

    dag_ip = dag_from_torch_module(_ScalarIndexPutMod(), ((16, 8), torch.zeros((4,), dtype=torch.long)), dtype="fp32", gpu=dev)
    assert dag_ip.notes["trace_error"] is None


def test_canonical_identity_incomplete_trace_rejection_and_lean_rounding(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    gpu_frac = GPU("FracBW_1p4GBs", F=10e12, BW=1.4e9, t=10e-6, F_fp32=10e12, tau_graph=0.1e-6)

    class _IdentityWithUnusedParamAndInput(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dead_lin = nn.Linear(64, 64)

        def forward(self, x: torch.Tensor, unused_y: torch.Tensor) -> torch.Tensor:
            _ = self.dead_lin(unused_y)  # Dead branch pruned by DCE!
            return x

    c_id = canonical_report(_IdentityWithUnusedParamAndInput(), ((256, 1024), (8, 64)), gpu=gpu_frac, dtype="fp32")
    assert c_id["W_canonical_GFLOP"] == 0.0
    assert c_id["Q_canonical_min_MB"] == 0.0
    assert c_id["T_canonical_abs_us"] == 0.0

    # Lean 4 fractional bandwidth test: 140,000 bytes at 1.4 GB/s permits 100,000 ns (must NOT certify 140,000 ns!)
    class _MemReadWrite(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + 1.0

    # x has 17,500 fp32 elems = 70,000 B read + 70,000 B write = 140,000 B compulsory I/O!
    dag_mem = dag_from_torch_module(_MemReadWrite(), (17500,), dtype="fp32", gpu=gpu_frac)
    has_lean = shutil.which("lean") is not None
    cert = emit_lean4_certificate(dag_mem, gpu_frac, str(tmp_path / "FracBW.lean"), phase="forward", verify=has_lean)
    assert cert["certified_ns"] == 100_000
    if has_lean:
        assert cert["verified"] is True

    canon_cert = emit_canonical_lean4_certificate(
        dag_mem, gpu_frac, str(tmp_path / "FracBWCanon.lean"), phase="forward", verify=has_lean
    )
    assert canon_cert["certified_ns"] == 100_000
    if has_lean:
        assert canon_cert["verified"] is True

    # Incomplete trace MUST be rejected by formal certificate entry points!
    class _BrokenMidway(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.lin(x)
            raise RuntimeError("unsupported dynamic branch after partial work")

    bad_dag = dag_from_torch_module(_BrokenMidway(), (2, 16), dtype="fp32", gpu=gpu_frac)
    with pytest.raises(ValueError, match="trace_error"):
        prove_lower_bound_z3(bad_dag, gpu_frac, phase="forward")
    with pytest.raises(ValueError, match="trace_error"):
        prove_canonical_bound_z3(bad_dag, gpu_frac, phase="forward")


def test_fx_optimizer_broadcast_alpha_and_random_cse_safety() -> None:
    class _BroadcastAndAlphaAndRand(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # `[1, 3] + [3, 1] -> [3, 3]` broadcast must NOT collapse to `[3, 1]`!
            bcast = torch.zeros_like(x) + x.transpose(0, 1)
            # `alpha=2.0` must NOT collapse `0 + 2*x` to `1*x`!
            scaled = torch.add(torch.zeros_like(x), x, alpha=2.0)
            # Two independent `rand_like` draws must NOT CSE-collapse to identically zero!
            noise_diff = torch.rand_like(x) - torch.rand_like(x)
            return bcast, scaled, noise_diff

    mod = _BroadcastAndAlphaAndRand().eval()
    x = torch.tensor([[1.0, 2.0, 3.0]])
    gm, _ = optimize_fx_module(mod, x)
    bcast_o, scaled_o, noise_o = gm(x)
    assert tuple(bcast_o.shape) == (3, 3)
    assert torch.allclose(bcast_o, torch.zeros_like(x) + x.T)
    assert torch.allclose(scaled_o, 2.0 * x)
    torch.manual_seed(0)
    _, _, noise_check = gm(x)
    assert not torch.all(noise_check == 0.0)


def test_ep_moe_pigeonhole_and_gguf_moe_and_trace_list(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    slow_bw_gpu = GPU("Test1GBs", F=100e12, BW=1e9, t=10e-6, F_fp32=50e12, tau_graph=0.1e-6)
    cfg = MoELayerConfig("EP2_4E", d_model=1024, d_expert=4096, n_routed_experts=4, top_k=1, ep_degree=2, tile_m=1)
    rep = analyze_moe_routing_bounds(cfg, n_tokens=2, gpu=slow_bw_gpu, quant="bf16")
    # Feasible routing `[1, 0, 1, 0]` puts 1 active expert & 1 token on each rank (~25,178.112 us)
    assert rep["T_optimistic_lb_us"] <= 25178.12
    z3_ep = prove_moe_routing_bounds_z3(cfg, n_tokens=2, gpu=slow_bw_gpu, quant="bf16")
    assert z3_ep["proven"] is True
    assert z3_ep["rank_pigeonhole_unsat"] is True

    # GGUF big-endian v3 + 64-expert Top-2 + tied `token_embd.weight` + asymmetric K/V head dims + Q5_0 KV
    gguf_be = tmp_path / "moe_be.gguf"
    kv_items = [
        ("general.architecture", "qwen35moe"),
        ("general.name", "Mock-64E-Top2"),
        ("qwen35moe.block_count", 1),
        ("qwen35moe.embedding_length", 256),
        ("qwen35moe.expert_count", 64),
        ("qwen35moe.expert_used_count", 2),
        ("qwen35moe.attention.head_count", 4),
        ("qwen35moe.attention.head_count_kv", 2),
        ("qwen35moe.attention.key_length", 64),
        ("qwen35moe.attention.value_length", 128),
    ]
    with gguf_be.open("wb") as fh:
        fh.write(b"GGUF" + struct.pack(">IQQ", 3, 2, len(kv_items)))
        for k, v in kv_items:
            kb = k.encode("utf-8")
            fh.write(struct.pack(">Q", len(kb)) + kb)
            if isinstance(v, str):
                vb = v.encode("utf-8")
                fh.write(struct.pack(">IQ", 8, len(vb)) + vb)
            else:
                fh.write(struct.pack(">II", 4, v))
        # Tensor 0: tied `token_embd.weight` (256, 1024) F16 (type=1), offset 0
        for tname, dims, tt, off in [
            ("token_embd.weight", (256, 1024), 1, 0),
            ("blk.0.ffn_gate_exps.weight", (256, 512, 64), 2, 1_000_000),  # 1MB spacing padding ignored!
        ]:
            nb = tname.encode("utf-8")
            fh.write(struct.pack(">Q", len(nb)) + nb + struct.pack(">I", len(dims)))
            for d in dims:
                fh.write(struct.pack(">Q", d))
            fh.write(struct.pack(">IQ", tt, off))

    hdr = inspect_gguf_header(gguf_be)
    assert hdr["endian"] == "big"
    assert hdr["tied_lm_head"] is True
    assert hdr["d_head_k"] == 64 and hdr["d_head_v"] == 128
    # Active params per token = tied emb (256*1024) + (2/64) of routed pool (2 * 256 * 512) = 524,288 (NOT 64 experts!)
    assert hdr["active_dense_params"] == 256 * 1024 + 2 * 256 * 512
    gg_rep = analyze_gguf_generation(gguf_be, GPU_PRESETS["rtx5090_measured"], kv_dtype="q5_0", prompt_len=64, gen_len=8)
    assert abs(gg_rep["kv_bytes_per_elem"] - (22.0 / 32.0)) < 1e-9

    # Top-level Chrome trace array + 2 separated ProfilerStep windows `[0,10]` and `[100,110]`
    trace_arr = [
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#0", "ts": 0.0, "dur": 10.0, "tid": "cpu"},
        {"ph": "X", "cat": "kernel", "name": "k_a", "ts": 0.0, "dur": 10.0, "tid": "stream 1"},
        {"ph": "X", "cat": "kernel", "name": "k_a", "ts": 0.0, "dur": 5.0, "tid": "stream 2"},
        {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#1", "ts": 100.0, "dur": 10.0, "tid": "cpu"},
        {"ph": "X", "cat": "kernel", "name": "k_a", "ts": 100.0, "dur": 10.0, "tid": "stream 1"},
    ]
    tf = tmp_path / "top_list_trace.json"
    tf.write_text(json.dumps(trace_arr), encoding="utf-8")
    tr = attribute_from_profiler_trace(tf)
    assert abs(tr["T_wall_measured_us"] - 10.0) < 1e-6
    assert abs(tr["T_gpu_busy_us"] - 10.0) < 1e-6
    assert tr["buckets_us"]["1_host_launch_and_sync_bubble_us"] == 0.0
    assert tr["top_gpu_kernels"][0]["share_of_gpu_busy_pct"] <= 100.0


def test_qwen3_8_flash_next_and_122b_a10b_formal_trajectory_and_tiered_offload() -> None:
    pytest.importorskip("z3")
    rtx5090 = GPU_PRESETS["rtx5090_measured"]  # 32 GB VRAM, 1508 GB/s GDDR7

    q38 = qwen3_8_flash_next_config()
    gen_rep = analyze_llm_generation(q38, rtx5090, prompt_len=32768, gen_len=64, quant="w4a16")
    # ~125B backbone, ~6B active per token, 51.2B host-offloaded N-gram, QSA 2048 KV budget!
    assert 120.0 <= gen_rep["backbone_params_B"] <= 130.0
    assert 5.0 <= gen_rep["active_params_B"] <= 7.0
    assert abs(gen_rep["ngram_params_B"] - 51.2) < 1e-6
    assert gen_rep["n_full_attn_layers"] == 12 and gen_rep["n_ssm_layers"] == 36
    assert gen_rep["sparse_attn_kv_budget"] == 2048

    # Formal Z3 trajectory proof on Qwen3.8-Flash-Next
    z3_traj = prove_llm_trajectory_z3(q38, rtx5090, prompt_len=8192, gen_len=8, quant="w4a16")
    assert z3_traj["proven"] is True

    # Tiered 32 GB RTX 5090 + 304 GB Host DDR5 RAM (`host_bw_gbs=90.0`) placement & Z3 spill proof
    off_q38 = analyze_moe_offload_placement(
        q38, rtx5090, quant="w4a16", prompt_len=16384, gen_len=512, host_ram_gb=304.0, host_bw_gbs=90.0
    )
    assert off_q38["fits_tiered_vram_plus_host"] is True
    assert off_q38["gpu_expert_layers"] > 10  # ~17-19 of 48 layers fit inside 32 GB VRAM alongside backbone+KV!
    assert off_q38["ceiling_cpu_expert_hybrid_tok_per_s"] > 20.0 * off_q38["ceiling_naive_layer_swap_tok_per_s"]

    z3_off = prove_hybrid_moe_offload_bound_z3(q38, rtx5090, quant="w4a16", prompt_len=16384, gen_len=512, host_bw_gbs=90.0)
    assert z3_off["proven"] is True

    q122 = qwen3_5_122b_a10b_config()
    off_122 = analyze_moe_offload_placement(
        q122, rtx5090, quant="w4a16", prompt_len=8192, gen_len=512, host_ram_gb=304.0, host_bw_gbs=90.0
    )
    assert off_122["fits_tiered_vram_plus_host"] is True
    assert off_122["ceiling_cpu_expert_hybrid_tok_per_s"] > 10.0
