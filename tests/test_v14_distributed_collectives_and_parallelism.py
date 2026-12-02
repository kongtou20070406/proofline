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


def test_adversarial_edge_cases_and_core_only_imports(tmp_path: Path) -> None:
    import numbers
    import subprocess
    import sys

    class _NonBuiltinInt64:
        def __init__(self, v: int) -> None:
            self._v = int(v)

        def __int__(self) -> int:
            return self._v

        def __index__(self) -> int:
            return self._v

    numbers.Integral.register(_NonBuiltinInt64)
    assert isinstance(_NonBuiltinInt64(4), numbers.Integral) and not isinstance(_NonBuiltinInt64(4), int)

    gpu_5090 = GPU_PRESETS["rtx5090_measured"]

    # 1. Single nn.Linear (blocks == 1, no ModuleList): ZeRO-3 static VRAM MUST still be strictly < ZeRO-2 < ZeRO-1 < DDP!
    one_lin = nn.Linear(512, 512)
    v_ddp = analyze_distributed_module(one_lin, (8, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=0))["vram_static_per_gpu_GiB"]
    v_z1 = analyze_distributed_module(one_lin, (8, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=1))["vram_static_per_gpu_GiB"]
    v_z2 = analyze_distributed_module(one_lin, (8, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=2))["vram_static_per_gpu_GiB"]
    v_z3 = analyze_distributed_module(one_lin, (8, 512), gpu_5090, ParallelStrategy(dp=4, zero_stage=3))["vram_static_per_gpu_GiB"]
    assert v_z3 < v_z2 < v_z1 < v_ddp

    # 2. nn.Sequential ConvNet (no GEMM, no ModuleList): supports PP=4 & non-divisible global_batch_size=6 & non-builtin Integral!
    cnn = nn.Sequential(
        nn.Conv2d(32, 32, 3, padding=1),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.Conv2d(32, 32, 3, padding=1),
        nn.Conv2d(32, 32, 3, padding=1),
    )
    rec_cnn = recommend_optimal_parallelism(
        world_size=_NonBuiltinInt64(4),
        gpu=gpu_5090,
        model=cnn,
        example_input=(_NonBuiltinInt64(6), 32, 32, 32),
        global_batch_size=_NonBuiltinInt64(6),
        phase="train",
    )
    assert rec_cnn["best"] is not None
    assert any(c["strategy"]["pp"] > 1 for c in rec_cnn["pareto_frontier"]) or rec_cnn["num_candidates"] >= 4

    # 3. Multi-node 16-GPU (2 nodes x 8 H100, 50 GB/s IB NDR per GPU) rail-striped bandwidth consistency
    c16_ar = analyze_collective("all_reduce", 160_000_000, 16, "nvswitch_nvlink4")
    # Intra-node 280 MB / 450 GB/s (622.22 us) + inter-node rail-striped 20 MB / 50 GB/s (400.00 us) = 1022.22 us (not 3822 us!)
    assert abs(c16_ar["T_bandwidth_us"] - (280_000_000 / 450_000 + 20_000_000 / 50_000)) < 1e-6
    c16_a2a = analyze_collective("all_to_all", 80_000_000, 16, "nvswitch_nvlink4")
    # Remote AllToAll per GPU is 40 MB over 50 GB/s = 800 us + intra-node 35 MB over 450 GB/s = 78 us (~878 us, NOT 6400 us!)
    assert c16_a2a["T_bandwidth_us"] < 1200.0

    # 4. Zero-FLOP / zero-parameter nn.Identity() in Z3 + Lean 4
    pytest.importorskip("z3")
    id_mod = nn.Identity()
    z3_id = prove_distributed_step_z3(id_mod, (4, 64), gpu_5090, ParallelStrategy(dp=2), phase="forward")
    assert z3_id["proven"] is True
    lean_bin = _find_lean_bin()
    cert_id = emit_distributed_lean4_certificate(
        id_mod, (4, 64), gpu_5090, ParallelStrategy(dp=2), tmp_path / "IdCert.lean", phase="forward", verify=bool(lean_bin)
    )
    if lean_bin:
        assert cert_id["verified"] is True

    # 5. Core-only `import proofline` (with numpy, z3 & sympy blocked) MUST succeed cleanly
    code = (
        "import sys; sys.modules['numpy'] = None; sys.modules['z3'] = None; sys.modules['sympy'] = None; "
        "import proofline; assert hasattr(proofline, 'recommend_optimal_parallelism')"
    )
    proc = subprocess.run([sys.executable, "-E", "-s", "-X", "utf8", "-B", "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
