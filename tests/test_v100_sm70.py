"""Tests for NVIDIA V100 (Volta / sm70) hardware presets and microarchitecture capabilities."""

from __future__ import annotations

import pytest

from proofline import GPU_PRESETS
from proofline.arch_specs import (
    compute_sm_occupancy,
    get_arch_capability,
    recommend_async_pipeline_note,
)
from proofline.distributed import infer_interconnect
from proofline.fusion_blueprint import _max_warps_per_sm
from proofline.microarch import _effective_tc_dtype
from proofline.ptx_perf import _resolve_device_for_arch


def test_v100_presets_and_peaks() -> None:
    for key in ("v100", "v100_32gb", "v100_pcie"):
        gpu = GPU_PRESETS[key]
        assert gpu.arch == "sm70"
        assert gpu.sm_count == 80
        assert gpu.smem_per_sm_kb == 96.0
        assert gpu.max_smem_per_cta_kb == 96.0
        assert gpu.supports_bf16 is False
        assert gpu.supports_fp8 is False
        assert gpu.supports_fp4 is False
        assert gpu.peak_flops("fp16") == gpu.F
        assert gpu.peak_flops("fp16_accum") == gpu.F
        assert gpu.peak_flops("nvfp4") == gpu.F
        assert gpu.sfu_flops() > 0

    assert GPU_PRESETS["v100"].vram_gb == 16.0
    assert GPU_PRESETS["v100_32gb"].vram_gb == 32.0
    assert GPU_PRESETS["v100"].peak_flops("fp16") == pytest.approx(125.0e12)
    assert GPU_PRESETS["v100"].peak_flops("int8") == pytest.approx(62.8e12)
    assert GPU_PRESETS["v100_pcie"].peak_flops("fp16") == pytest.approx(112.0e12)


def test_sm70_arch_capabilities_and_occupancy() -> None:
    v100 = GPU_PRESETS["v100"]
    cap = get_arch_capability(v100)
    assert cap.arch == "sm70"
    assert cap.vendor == "nvidia"
    assert cap.max_warps_per_sm == 64
    assert cap.max_ctas_per_sm == 32
    assert cap.max_smem_per_cta_kb == 96.0
    assert cap.smem_alloc_granularity_bytes == 256
    assert cap.has_cp_async is False
    assert cap.has_async_copy is False
    assert cap.has_tma is False
    assert cap.has_wgmma is False
    assert cap.has_tcgen05 is False
    assert cap.has_tmem is False
    assert cap.fp16_accum_peak_mult == 1.0
    assert cap.occupancy_model_supported is True

    # Native MMA atoms: FP16 Tensor Core + scalar FP32/FP64 only (no BF16/TF32/FP8/FP4/INT8 TC)
    assert cap.mma_atom_info("fp16")["status"] == "native"
    assert cap.mma_atom("fp16")[1:] == (8, 8, 4)
    for unsupported in ("bf16", "tf32", "fp8", "fp4", "nvfp4", "int8", "int4"):
        assert cap.mma_atom_info(unsupported)["status"] == "unsupported"

    # Pipeline note must not recommend cp.async/wgmma/tma on sm70
    note = recommend_async_pipeline_note(v100, 2, op_family="gemm")
    assert "sm70" in note
    assert "no `cp.async`" in note
    assert "wgmma" not in note

    # 1024 threads/CTA cap + 96 KiB SMEM limit + 256B SMEM granularity
    assert compute_sm_occupancy(32, 1024, 0, v100)["infeasible"] is False
    assert compute_sm_occupancy(32, 1025, 0, v100)["infeasible"] is True
    assert compute_sm_occupancy(16, 32, 96 * 1024, v100)["resident_ctas_per_sm"] == 1
    assert compute_sm_occupancy(16, 32, 96 * 1024 + 1, v100)["infeasible"] is True
    assert compute_sm_occupancy(16, 32, 0, v100)["resident_ctas_per_sm"] == 32
    assert _max_warps_per_sm(v100) == 64


def test_sm70_microarch_fp16_not_downgraded_and_helpers() -> None:
    v100 = GPU_PRESETS["v100"]
    t4 = GPU_PRESETS["t4"]
    # Regression guard: supports_bf16=False must NOT downgrade fp16 to fp32!
    assert _effective_tc_dtype(v100, "fp16") == "fp16"
    assert _effective_tc_dtype(v100, "bf16") == "fp32"
    assert _effective_tc_dtype(t4, "fp16") == "fp16"
    assert _effective_tc_dtype(t4, "bf16") == "fp32"

    # Arch resolution in ptx_perf
    dev, known, has_a = _resolve_device_for_arch("sm_70")
    assert dev is not None and dev.arch == "sm70" and known is True and has_a is False

    # Interconnect inference: NVLink 2.0 for SXM2, PCIe 3.0 x16 for PCIe variant
    assert infer_interconnect(v100).name == "nvlink2_p2p"
    assert infer_interconnect(v100).bw_uni_gbs == 150
    assert infer_interconnect(GPU_PRESETS["v100_pcie"]).name == "pcie3_p2p"
    assert infer_interconnect(GPU_PRESETS["v100_pcie"]).bw_uni_gbs == 12.5
