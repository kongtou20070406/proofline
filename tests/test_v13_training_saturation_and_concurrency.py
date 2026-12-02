"""Zero-GPU formal verification & regression tests for Proofline v1.3:
1. Full 6-stage training saturation planner (`analyze_training_saturation`: `B_max_vram`, `B_saturation`,
   `AdamW(fused=True)`, activation checkpointing net throughput test, and locked-`batch_size` multi-seed packing `P*`);
2. Multi-program concurrent Roofline lower bounds (`analyze_concurrent_workloads`):
   - Orthogonal compute-bound + memory-bound overlap (`T_concurrent_floor_us < T_serial_queue_us`),
   - Same-unit contention (`T_concurrent_floor_us == T_serial_queue_us`),
   - L2 co-residency vs cross-job L2 thrashing cliff,
   - VRAM sum-capacity overflow into PCIe paging cliff (`slower_than_serial=True`),
   - Shared-weight single-process packing vs multi-process duplication,
   - Residual GPU envelope (`residual_gpu_envelope`);
3. Z3 (`prove_concurrent_makespan_z3`) + Lean 4 (`emit_concurrent_lean4_certificate`) formal proofs.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    ConcurrentWorkloadSpec,
    analyze,
    analyze_concurrent_workloads,
    analyze_training_saturation,
    emit_concurrent_lean4_certificate,
    prove_concurrent_makespan_z3,
    qwen3_8_flash_next_config,
    residual_gpu_envelope,
    sweep_optimal_job_packing,
    workload_from_llm,
    workload_from_module,
)


def test_six_stage_training_saturation_and_locked_batch_packing() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    # Small 2.6M-class recurrent world model at scientifically locked small batch B=32 in pure FP32
    class _SmallRecurrentWorldModel(nn.Module):
        def __init__(self, d: int = 256, steps: int = 8) -> None:
            super().__init__()
            self.steps = steps
            self.fc_in = nn.Linear(d, d)
            self.fc1 = nn.Linear(d, 4 * d)
            self.fc2 = nn.Linear(4 * d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = self.fc_in(x)
            for _ in range(self.steps):
                z = z + self.fc2(F.silu(self.fc1(z)))
            return z

    wm = _SmallRecurrentWorldModel(256, steps=8)
    sat = analyze_training_saturation(
        wm,
        (32, 256),
        gpu=gpu,
        dtype="fp32",
        optimizer="adamw",
        fused_optimizer=False,
        sync_free_grad_clip=False,
        per_step_item_sync=True,
        lock_batch_size=True,
    )
    assert sat["fits_vram_without_wddm_spill"] is True
    assert sat["B_max_vram_remat"] > sat["B_max_vram_store"] >= 32
    assert sat["T_step_compiled_fused_us"] < sat["T_step_current_eager_us"]
    assert sat["samples_per_sec_compiled_fused_ceiling"] > sat["samples_per_sec_current_ceiling"]

    actions = {p["action"] for p in sat["prescriptions"]}
    assert "torch_compile_and_cudagraph" in actions
    assert "fused_optimizer_step" in actions
    assert "eliminate_per_step_host_sync" in actions
    assert "pack_concurrent_seeds_or_ablations" in actions
    # Because B=32 is small on a 5090, co-packing multiple FP32 seeds multiplies total throughput!
    assert sat["multi_job_packing"]["optimal_multiprocess_P"] >= 2
    assert sat["multi_job_packing"]["multiprocess_gain_vs_solo_x"] > 1.5


def test_concurrent_heterogeneous_overlap_l2_and_vram_cliffs_z3_and_lean4(tmp_path: Path) -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]  # 32 GB VRAM, 96 MB L2, 195.7 TF TC, 1508 GB/s HBM, 56 GB/s PCIe

    # 1. Complementary overlap: Job A = Tensor-Core compute-bound (20 GFLOP TC, 2 MB HBM -> ~102.2 us),
    #                           Job B = HBM bandwidth-bound (0.1 GFLOP TC, 150 MB HBM -> ~99.5 us)
    job_comp = ConcurrentWorkloadSpec(
        name="ComputeHeavyTrain",
        dtype="bf16",
        phase="train",
        batch_size=64,
        W_tc_flops=20.0e9,
        Q_hbm_cold_bytes=2.0e6,
        peak_vram_bytes=4.0e9,
        T_crit_solo_s=20.0e9 / gpu.F,
        n_kernels=8,
    )
    job_mem = ConcurrentWorkloadSpec(
        name="BandwidthHeavyDecode",
        dtype="bf16",
        phase="forward",
        batch_size=1,
        W_tc_flops=0.1e9,
        Q_hbm_cold_bytes=150.0e6,
        peak_vram_bytes=8.0e9,
        T_crit_solo_s=150.0e6 / gpu.BW,
        n_kernels=8,
    )
    het = analyze_concurrent_workloads([job_comp, job_mem], gpu, mode="multiprocess")
    # Concurrent lower bound (~102.7 us) strictly beats sequential execution (~201.7 us) by ~1.96x!
    assert het["T_concurrent_floor_us"] < 0.60 * het["T_serial_queue_us"]
    assert het["speedup_vs_serial_x"] > 1.8
    assert het["slower_than_serial"] is False

    z3_het = prove_concurrent_makespan_z3([job_comp, job_mem], gpu, mode="multiprocess")
    assert z3_het["proven"] is True

    # 2. Same-unit contention: 2 identical bandwidth-bound jobs serialize on HBM (`speedup_vs_serial_x == 1.0`)
    hom = analyze_concurrent_workloads([job_mem, job_mem], gpu, mode="multiprocess")
    assert abs(hom["T_concurrent_floor_us"] - hom["T_serial_queue_us"]) < 1e-2

    # 3. Shared-weight single-process forward batching vs multi-process weight duplication
    gib = float(1024**3)
    job_llm = ConcurrentWorkloadSpec(
        name="SharedLLMDecode",
        dtype="bf16",
        phase="forward",
        batch_size=1,
        W_tc_flops=1.0e9,
        Q_hbm_cold_bytes=15.5e9,
        Q_shared_weight_bytes=15.0e9,
        peak_vram_bytes=16.0 * gib,
        shared_static_vram_bytes=15.0 * gib,
        T_crit_solo_s=15.5e9 / gpu.BW,
        n_kernels=64,
    )
    mp_llm = analyze_concurrent_workloads([job_llm, job_llm], gpu, mode="multiprocess")
    pk_llm = analyze_concurrent_workloads([job_llm, job_llm], gpu, mode="shared_process_packed")
    # Multi-process overflows 32 GiB VRAM (16+16+0.29 > 30.5 GiB usable -> triggers PCIe spill!)
    # whereas shared-process keeps weights once (15 + 1 + 1 = 17 GiB) and shares HBM weight read!
    assert mp_llm["vram_spill_cliff_triggered"] is True
    assert mp_llm["slower_than_serial"] is True
    assert pk_llm["vram_spill_cliff_triggered"] is False
    assert pk_llm["T_concurrent_floor_us"] < 0.35 * mp_llm["T_concurrent_floor_us"]

    # 4. L2 thrashing cliff: recurrent job fits in 96 MB L2 alone (40 MB), evicted when paired with 60 MB job!
    job_rec_l2 = ConcurrentWorkloadSpec(
        name="RecurrentL2Job",
        dtype="bf16",
        phase="forward",
        batch_size=1,
        W_tc_flops=0.5e9,
        Q_hbm_cold_bytes=40.0e6,
        Q_l2_reused_bytes=400.0e6,
        l2_working_set_bytes=45.0e6,
        peak_vram_bytes=1.0e9,
        T_crit_solo_s=40.0e6 / gpu.BW + 400.0e6 / (gpu.l2_bw_gbs * 1e9),
    )
    solo_l2 = analyze_concurrent_workloads([job_rec_l2], gpu)
    thrash_l2 = analyze_concurrent_workloads([job_rec_l2, job_rec_l2], gpu)
    assert solo_l2["l2_thrashing_cliff_triggered"] is False
    assert thrash_l2["l2_thrashing_cliff_triggered"] is True
    assert thrash_l2["T_concurrent_floor_us"] > 2.5 * solo_l2["T_concurrent_floor_us"]

    # 5. Residual GPU envelope + LLM workload spec + Lean 4 certificate verification
    gpu_res = residual_gpu_envelope(gpu, used_vram_gb=20.0, tc_util_pct=40.0, bw_util_pct=50.0, l2_clobbered=True)
    assert abs(gpu_res.vram_gb - 12.0) < 1e-6
    assert abs(gpu_res.BW - 0.5 * gpu.BW) < 1e-3

    w_llm = workload_from_llm(qwen3_8_flash_next_config(), gpu, quant="w4a16", phase="decode", prompt_len=4096)
    assert w_llm.Q_hbm_cold_bytes > 0.0 and w_llm.T_crit_solo_s > 0.0

    has_lean = shutil.which("lean") is not None
    cert = emit_concurrent_lean4_certificate(
        [job_comp, job_mem], gpu, str(tmp_path / "ConcCert.lean"), mode="multiprocess", verify=has_lean
    )
    assert cert["certified_ns"] > 0
    if has_lean:
        assert cert["verified"] is True
