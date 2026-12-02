"""Zero-GPU formal verification & regression tests for Proofline v1.4:
1. Two-tier multi-GPU collective lower bounds (`analyze_collective`, aligned with arXiv:2607.16100 & NCCL 2.27/2.28):
   - Barrier-free symmetric-memory + hardware multicast floor (`symmetric_sol`) vs standard Ring/Tree (`standard_ring_tree`),
   - Small-message TP latency gap (`~1.4 us` fabric floor vs multi-hop barrier overhead),
   - Large-message NVLS hardware multicast (`~1.0x M`) vs unicast Ring (`2*(R-1)/R * M`) link byte reduction,
   - Skewed MoE `AllToAll` worst-rank ingress amplification;
2. Multi-dimensional distributed parallelism (`ParallelStrategy`, `analyze_distributed_module`, `analyze_distributed_llm`):
   - `DP` (DDP) vs `ZeRO-1 / ZeRO-2 / ZeRO-3 (FSDP)` VRAM sharding & overlapped/exposed collectives,
   - `TP` vs `TP + SP` (Sequence Parallel) activation VRAM sharding & critical-path collectives,
   - `CP` (Context / Ring-Attention Parallel), `EP` (Expert Parallel), and `PP` (`1F1B` pipeline bubble),
   - SM stealing & HBM bandwidth contention from concurrent communication kernels;
3. Optimal parallelism search & advisor (`recommend_optimal_parallelism`), plus Z3 + Lean 4 formal certificates.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    INTERCONNECT_PRESETS,
    ParallelStrategy,
    analyze_collective,
    analyze_distributed_llm,
    analyze_distributed_module,
    emit_distributed_lean4_certificate,
    prove_distributed_step_z3,
    qwen3_8_flash_next_config,
    recommend_optimal_parallelism,
)
from proofline.formal_prover import _find_lean_bin

ROOT = Path(__file__).resolve().parents[1]


class _ToyTransformerStack(nn.Module):
    def __init__(self, d: int = 512, layers: int = 4) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d),
                    nn.Linear(d, 4 * d),
                    nn.GELU(),
                    nn.Linear(4 * d, d),
                )
                for _ in range(layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = x + blk(x)
        return x


def test_collective_primitives_symmetric_vs_standard_and_multicast() -> None:
    assert "nvswitch_nvlink5" in INTERCONNECT_PRESETS
    assert "pcie5_p2p" in INTERCONNECT_PRESETS

    # 1. Small 8 KB AllReduce on 8x B200/GB200 NVSwitch (arXiv:2607.16100 regime)
    sym_small = analyze_collective("all_reduce", 8192, 8, "nvswitch_nvlink5", protocol="symmetric_sol")
    std_small = analyze_collective("all_reduce", 8192, 8, "nvswitch_nvlink5", protocol="standard_ring_tree")
    assert 1.0 <= sym_small["T_collective_us"] <= 2.5
    assert std_small["T_collective_us"] >= 3.0 * sym_small["T_collective_us"]

    # 2. Large 256 MB AllReduce on 8x NVSwitch: NVLS multicast (~1.0x M) vs Ring unicast (2*(8-1)/8 = 1.75x M)
    msg_b = 256_000_000
    sym_large = analyze_collective("all_reduce", msg_b, 8, "nvswitch_nvlink5", protocol="symmetric_sol")
    std_large = analyze_collective("all_reduce", msg_b, 8, "nvswitch_nvlink5", protocol="standard_ring_tree")
    assert sym_large["link_bytes_per_rank"] <= 1.05 * msg_b
    assert std_large["link_bytes_per_rank"] >= 1.70 * msg_b
    assert sym_large["T_collective_us"] < 0.70 * std_large["T_collective_us"]

    # 3. MoE AllToAll routing skew strictly increases bottleneck transfer time
    a2a_bal = analyze_collective("all_to_all", 32_000_000, 8, "nvswitch_nvlink4", skew_factor=1.0)
    a2a_skew = analyze_collective("all_to_all", 32_000_000, 8, "nvswitch_nvlink4", skew_factor=2.5)
    assert a2a_skew["T_collective_us"] > 1.8 * a2a_bal["T_collective_us"]


def test_multi_dimensional_parallelism_module_and_llm() -> None:
    mod = _ToyTransformerStack(d=512, layers=4)
    gpu_5090 = GPU_PRESETS["rtx5090_measured"]

    # 1. DDP vs ZeRO-1 vs ZeRO-2 vs ZeRO-3 (FSDP) static VRAM monotonic sharding
    ddp = analyze_distributed_module(
        mod, (4, 128, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=0), dtype="bf16", phase="train"
    )
    z1 = analyze_distributed_module(
        mod, (4, 128, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=1), dtype="bf16", phase="train"
    )
    z2 = analyze_distributed_module(
        mod, (4, 128, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=2), dtype="bf16", phase="train"
    )
    z3 = analyze_distributed_module(
        mod, (4, 128, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=3), dtype="bf16", phase="train"
    )
    assert z3["vram_static_per_gpu_GiB"] < z2["vram_static_per_gpu_GiB"] < z1["vram_static_per_gpu_GiB"] < ddp["vram_static_per_gpu_GiB"]
    assert z3["comm_total_MB"] > z2["comm_total_MB"] * 1.3  # FSDP 1.5x parameter AllGather overhead

    # 2. TP vs TP + Sequence Parallel (SP) activation memory reduction
    tp_nosp = analyze_distributed_module(
        mod, (4, 256, 512), gpu_5090, ParallelStrategy(tp=2, sequence_parallel=False), dtype="bf16", phase="train"
    )
    tp_sp = analyze_distributed_module(
        mod, (4, 256, 512), gpu_5090, ParallelStrategy(tp=2, sequence_parallel=True), dtype="bf16", phase="train"
    )
    assert tp_sp["vram_act_per_gpu_GiB"] < tp_nosp["vram_act_per_gpu_GiB"]

    # 3. Pipeline Parallel 1F1B bubble shrinks as microbatches grow
    pp_m4 = analyze_distributed_module(
        mod, (2, 128, 512), gpu_5090, ParallelStrategy(pp=4, num_microbatches=4), dtype="bf16", phase="train"
    )
    pp_m32 = analyze_distributed_module(
        mod, (2, 128, 512), gpu_5090, ParallelStrategy(pp=4, num_microbatches=32), dtype="bf16", phase="train"
    )
    assert pp_m4["pipeline_bubble_fraction"] > pp_m32["pipeline_bubble_fraction"] > 0.0

    # 4. LLM TP=8 decode latency: symmetric_sol beats standard_ring_tree (arXiv:2607.16100)
    cfg = qwen3_8_flash_next_config()
    gpu_b200 = GPU_PRESETS["b200"]
    llm_sym = analyze_distributed_llm(
        cfg,
        gpu_b200,
        ParallelStrategy(tp=8, comm_protocol="symmetric_sol"),
        prompt_len=4096,
        gen_len=64,
        batch_size=1,
        quant="bf16",
    )
    llm_std = analyze_distributed_llm(
        cfg,
        gpu_b200,
        ParallelStrategy(tp=8, comm_protocol="standard_ring_tree"),
        prompt_len=4096,
        gen_len=64,
        batch_size=1,
        quant="bf16",
    )
    assert llm_sym["fits_vram_per_gpu"] is True
    assert llm_sym["TPOT_mean_ms"] < llm_std["TPOT_mean_ms"]


def test_optimal_parallelism_recommender_and_formal_proofs(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    mod = _ToyTransformerStack(d=512, layers=4)
    gpu_5090 = GPU_PRESETS["rtx5090_measured"]

    # 1. On 4x PCIe RTX 5090 where model fits in 32 GB VRAM, optimal training throughput picks DP=4 (TP=1), NOT TP=4!
    rec_pcie = recommend_optimal_parallelism(
        world_size=4,
        gpu=gpu_5090,
        model=mod,
        example_input=(16, 128, 512),
        dtype="bf16",
        phase="train",
        global_batch_size=64,
        objective="max_throughput",
    )
    best_s = rec_pcie["best"]["strategy"]
    assert best_s["tp"] == 1 and best_s["dp"] == 4
    assert rec_pcie["best"]["fits_vram_per_gpu"] is True
    assert len(rec_pcie["advice"]) >= 1
    assert len(rec_pcie["pareto_frontier"]) >= 1

    # 2. On 8x H100 (80 GB) with 125B BF16 MoE (~250 GB weights > 80 GB), recommender shards via EP/TP to fit VRAM,
    #    including single-stream B=1 where Attention-TP=8 + MoE-EP=8 shares the same 8 GPUs without overcounting AllToAll!
    cfg = qwen3_8_flash_next_config()
    rec_moe = recommend_optimal_parallelism(
        world_size=8,
        gpu=GPU_PRESETS["h100"],
        llm_config=cfg,
        dtype="bf16",
        phase="decode",
        global_batch_size=8,
        prompt_len=4096,
        gen_len=64,
        objective="min_latency",
    )
    assert rec_moe["best"]["fits_vram_per_gpu"] is True
    assert (rec_moe["best"]["strategy"]["ep"] > 1) or (rec_moe["best"]["strategy"]["tp"] > 1)

    rec_moe_b1 = recommend_optimal_parallelism(
        world_size=8,
        gpu=GPU_PRESETS["h100"],
        llm_config=cfg,
        dtype="bf16",
        phase="decode",
        global_batch_size=1,
        prompt_len=4096,
        gen_len=32,
        objective="pareto",
    )
    assert rec_moe_b1["best"]["fits_vram_per_gpu"] is True
    tp8_ep8 = analyze_distributed_llm(cfg, GPU_PRESETS["h100"], ParallelStrategy(dp=1, tp=8, ep=8), batch_size=8, gen_len=8)
    dp8_ep8 = analyze_distributed_llm(cfg, GPU_PRESETS["h100"], ParallelStrategy(dp=8, tp=1, ep=8), batch_size=8, gen_len=8)
    assert abs(tp8_ep8["ep_comm_per_tok_ms"] - dp8_ep8["ep_comm_per_tok_ms"]) < 1e-6

    # Dedicated TPU ICI router steals 0 MXUs during overlapped DP collectives
    tpu_dp = analyze_distributed_module(mod, (4, 128, 512), GPU_PRESETS["tpu_v6e"], ParallelStrategy(dp=4, zero_stage=1))
    assert tpu_dp["sm_avail_ratio"] == 1.0

    # 3. Z3 SMT formal proof + standalone Lean 4 certificate verification
    strat_tp2_dp2 = ParallelStrategy(tp=2, dp=2, zero_stage=1, sequence_parallel=True)
    z3_cert = prove_distributed_step_z3(
        mod, (8, 128, 512), gpu_5090, strat_tp2_dp2, dtype="bf16", phase="train"
    )
    assert z3_cert["proven"] is True
    assert len(z3_cert["unsat_core"]) >= 1

    lean_bin = _find_lean_bin()
    lean_cert = emit_distributed_lean4_certificate(
        mod,
        (8, 128, 512),
        gpu_5090,
        strat_tp2_dp2,
        str(tmp_path / "DistStepCert.lean"),
        dtype="bf16",
        phase="train",
        verify=bool(lean_bin),
    )
    assert lean_cert["certified_ns"] > 0
    if lean_bin:
        assert lean_cert["verified"] is True

    assert (ROOT / "proofs" / "DistributedCollectivesBounds.lean").is_file()
