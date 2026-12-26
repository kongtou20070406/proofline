"""Non-CUDA / NPU / TPU / XPU / ROCm / Apple / CPU hardware modeling and source planning."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline import (
    GPU_PRESETS,
    compare_scalar_approx_on_accelerator,
    get_arch_capability,
    microarch_report,
    recommend_async_pipeline_note,
)
from proofline.source import compile_files

Report = dict[str, Any]


@pytest.mark.parametrize(
    ("preset", "vendor", "expected_first_tier", "expected_bf16_status"),
    [
        ("ascend_910b", "huawei", "aicore_ub_l1", "native"),
        ("ascend_910c", "huawei", "aicore_ub_l1", "native"),
        ("gaudi3", "habana", "tpc_local", "native"),
        ("intel_max_1550", "intel", "sm_onchip", "native"),
        ("tpu_v5p", "google", "vmem", "native"),
        ("tpu_v6e", "google", "vmem", "native"),
        ("mi300x", "amd", "sm_onchip", "native"),
        ("mi355x", "amd", "sm_onchip", "native"),
        ("apple_m4_pro_measured", "apple", "core_onchip", "native"),
        ("cpu_epyc_9654", "cpu", "regfile", "unknown"),
    ],
)
def test_non_cuda_catalog_capabilities_and_memory_hierarchy(
    preset: str,
    vendor: str,
    expected_first_tier: str,
    expected_bf16_status: str,
) -> None:
    dev = GPU_PRESETS[preset]
    assert dev.vendor == vendor
    cap = get_arch_capability(dev)
    assert cap.vendor == vendor
    assert cap.mma_atom_info("bf16")["status"] == expected_bf16_status
    assert dev.sfu_flops() > 0.0

    # Pipeline guidance must never leak NVIDIA-only PTX mnemonics onto non-NVIDIA hardware.
    note = recommend_async_pipeline_note(dev, 2, op_family="gemm")
    for forbidden in ("cp.async", "mma.sync", "wgmma", "tcgen05"):
        assert forbidden not in note

    # Python memory_hierarchy and C++ builtin_target ResourceProfile agree cleanly.
    from proofline._native.profile import builtin_target

    py_tiers = dev.memory_hierarchy(include_host_spill=False)
    assert py_tiers[0].level_name == expected_first_tier
    native_prof = builtin_target(preset)
    assert native_prof.vendor == vendor
    assert native_prof.sfu_flops(cap.sfu_fp32_ratio) == pytest.approx(dev.sfu_flops())


def test_gaudi3_and_intel_max_1550_isa_and_microarch() -> None:
    torch = pytest.importorskip("torch")
    mod = torch.nn.Sequential(torch.nn.Linear(512, 1024, bias=False), torch.nn.SiLU())
    for preset, expected_atom in (
        ("gaudi3", (256, 256, 256)),
        ("intel_max_1550", (8, 16, 16)),
        ("ascend_910b", (16, 16, 16)),
        ("ascend_910c", (16, 16, 16)),
    ):
        dev = GPU_PRESETS[preset]
        cap = get_arch_capability(dev)
        assert cap.mma_atom("bf16")[1:] == expected_atom
        rep = microarch_report(mod, (4, 128, 512), gpu=dev, dtype="bf16")
        assert rep["T_microarch_floor_us"] > 0.0
        assert rep["T_tc_us"] > 0.0 and rep["T_sfu_us"] > 0.0


@pytest.mark.parametrize(
    ("device", "profile", "expected_policy"),
    [
        ("npu:0", None, "non_cuda_placement"),
        ("mlu:0", None, "non_cuda_placement"),
        ("musa:0", None, "non_cuda_placement"),
        ("tpu:0", None, "non_cuda_placement"),
        ("hpu:0", None, "non_cuda_placement"),
        ("xpu:0", None, "non_cuda_placement"),
        ("", {"device_type": "npu"}, "non_cuda_placement"),
        ("", {"device": "npu:1"}, "non_cuda_placement"),
        ("", {"vendor": "huawei"}, "unsupported_vendor"),
        ("", {"vendor": "habana"}, "unsupported_vendor"),
        ("", {"vendor": "google"}, "unsupported_vendor"),
        ("", {"vendor": "intel"}, "unsupported_vendor"),
    ],
)
def test_non_cuda_placement_blocks_cuda_codegen_but_keeps_library_rewrites(
    tmp_path: Path,
    device: str,
    profile: dict[str, Any] | None,
    expected_policy: str,
) -> None:
    src = tmp_path / "npu_layer.py"
    src.write_text(
        "import torch\n"
        "class NpuLayer(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        return x * x.sigmoid() + y\n",
        encoding="utf-8",
    )
    report: Report = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="NpuLayer",
        inputs={
            "x": {"shape": [32, 64], "dtype": "fp32", "device": device},
            "y": {"shape": [32, 64], "dtype": "fp32", "device": device},
        },
        semantics="numerical",
        profile=profile,
    )
    dep = report["deployment"]
    assert dep["target"]["device_policy"] == expected_policy
    assert not dep["device_regions"]
    assert not dep["replay_entries"]
    assert any(row["selected"] == "torch.silu" for row in dep["decisions"])


def test_explicit_npu_transfer_from_cpu_keeps_portable_library_only(tmp_path: Path) -> None:
    src = tmp_path / "ascend_transfer.py"
    src.write_text(
        "import torch\n"
        "class AscendTransfer(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        a = x.npu()\n"
        "        b = y.npu()\n"
        "        return a * a.sigmoid() + b\n",
        encoding="utf-8",
    )
    report: Report = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="AscendTransfer",
        inputs={
            "x": {"shape": [32, 64], "dtype": "fp32", "device": "cpu"},
            "y": {"shape": [32, 64], "dtype": "fp32", "device": "cpu"},
        },
        semantics="numerical",
    )
    dep = report["deployment"]
    assert dep["target"]["placement"] == "cpu"
    assert dep["target"]["device_policy"] == "non_cuda_placement"
    assert not dep["device_regions"]
    assert any(row["selected"] == "torch.silu" for row in dep["decisions"])


@pytest.mark.parametrize("gpu_name", ["ascend_910b", "gaudi3", "tpu_v6e", "intel_max_1550"])
def test_non_cuda_preset_prices_algebraic_reassociation(
    tmp_path: Path, gpu_name: str
) -> None:
    src = tmp_path / "proj.py"
    src.write_text(
        "import torch\n"
        "class Proj(torch.nn.Module):\n"
        "    def forward(self, x, w1, w2):\n"
        "        return (x @ w1) @ w2\n",
        encoding="utf-8",
    )
    report: Report = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="Proj",
        inputs={
            "x": {"shape": [2048, 256], "dtype": "bf16"},
            "w1": {"shape": [256, 4096], "dtype": "bf16"},
            "w2": {"shape": [4096, 256], "dtype": "bf16"},
        },
        gpu=gpu_name,
        semantics="algebraic",
    )
    dep = report["deployment"]
    assert dep["target"]["device_policy"] == "unsupported_vendor"
    assert not dep["device_regions"]
    assert dep["decisions"], "expected algebraic product-order decision on non-CUDA target"
    assert any(
        d["selected"] != "original" and d["latency_saving_us"] is not None
        for d in dep["decisions"]
    )


def test_compare_scalar_approx_on_accelerator_multi_vendor() -> None:
    # Huawei Ascend NPU: no NVIDIA ex2.approx baseline -> compares against baseline_libm.
    npu_mem = compare_scalar_approx_on_accelerator("tanh", "ascend_910b", ops_per_elem=1)
    assert npu_mem["accelerator_class"] == "npu"
    assert npu_mem["has_fast_exp2"] is False
    assert npu_mem["reference_baseline"] == "baseline_libm"
    assert all(r["method"] != "fast_exp2_sfu" for r in npu_mem["rows"])

    # On an NPU with single-slot division (div_rn_sfu_weight=1.0), 4-FMA pade_1div
    # beats 10-FMA estrin_poly on tanh, while low-degree estrin_poly wins on gelu.
    npu_tanh = compare_scalar_approx_on_accelerator("tanh", "ascend_910b", ops_per_elem=32)
    assert npu_tanh["recommended_method"] == "pade_1div"
    assert npu_tanh["recommended_speedup_vs_reference"] > 1.0
    npu_gelu = compare_scalar_approx_on_accelerator("gelu", "ascend_910b", ops_per_elem=32)
    assert npu_gelu["recommended_method"] == "estrin_poly"
    assert npu_gelu["recommended_speedup_vs_reference"] > 1.0

    # Parallel-divider systolic NPU: 3 concurrent dividers cut VarPro effective SFU slots from 3 to 1.
    npu_pdiv = compare_scalar_approx_on_accelerator(
        "tanh", "ascend_910b", ops_per_elem=32, parallel_dividers=3, latency_sensitive=True
    )
    vp_row = next(r for r in npu_pdiv["rows"] if r["method"] == "partial_fraction_varpro")
    assert vp_row["sfu_ops"] == 3
    assert vp_row["effective_sfu_slots"] == 1.0

    # AMD ROCm CDNA3: approximate_exp=True exposes fast_exp2_sfu; estrin_poly beats libm >2x.
    rocm = compare_scalar_approx_on_accelerator("gelu", "mi300x", ops_per_elem=32)
    assert rocm["accelerator_class"] == "rocm_gpu"
    assert rocm["has_fast_exp2"] is True
    assert rocm["reference_baseline"] == "fast_exp2_sfu"
    rocm_estrin = next(r for r in rocm["rows"] if r["method"] == "estrin_poly")
    assert rocm_estrin["sfu_ops"] == 0 and rocm_estrin["speedup_vs_libm"] > 2.0

    # Apple M4 Pro measured: uses real measured F_sfu ratio (~24x ALU/SFU).
    apple = compare_scalar_approx_on_accelerator(
        "gelu", "apple_m4_pro_measured", ops_per_elem=16
    )
    assert apple["accelerator_class"] == "apple_gpu"
    assert apple["alu_to_sfu_ratio"] > 20.0
    assert apple["recommended_method"] == "estrin_poly"

    # CUDA GPU default applies calibrated IEEE div.rn.f32 penalty (2.3x SFU slot weight).
    cuda_t4 = compare_scalar_approx_on_accelerator("tanh", "t4", ops_per_elem=32)
    assert cuda_t4["accelerator_class"] == "cuda_gpu"
    cuda_vp = next(r for r in cuda_t4["rows"] if r["method"] == "partial_fraction_varpro")
    assert cuda_vp["effective_sfu_slots"] == pytest.approx(cuda_vp["sfu_ops"] * 2.3)
