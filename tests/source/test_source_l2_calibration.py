"""End-to-end tests for K-tier L2 calibration & uncertainty gating in `proofline source`."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from proofline.compiler.tuning.calibration import KTierCalibrator, ProgramDemand, step_from_hierarchy
from proofline.hardware.memory_tier import MemoryTier, cpu_cache_tiers
from proofline.source import compile_files

_CHAIN_3: str = """import torch
class Chain3(torch.nn.Module):
    def forward(self, x, a, b):
        return (x @ a) @ b
"""

_CHAIN_6: str = """import torch
class Chain6(torch.nn.Module):
    def forward(self, a, b, c, d, e, f):
        return a @ b @ c @ d @ e @ f
"""

_FANOUT: str = """import torch
class Fanout(torch.nn.Module):
    def forward(self, x, y):
        h = torch.relu(x + y)
        return torch.softmax(h, dim=-1), torch.sigmoid(h - 1.0)
"""


def _write_model(tmp_path: Path, code: str) -> Path:
    src = tmp_path / "model.py"
    src.write_text(code, encoding="utf-8")
    return src


def test_ktier_cost_model_reverses_l2_resident_chain_and_reports_sigma(tmp_path: Path) -> None:
    """On RTX 5090 (96 MiB L2, 170 SMs), K-tier pricing captures L2 residency and active-SM
    bandwidth scaling on Klee's 6-matrix BF16 chain, populating log_sigma and cost_model metadata.
    """
    src = _write_model(tmp_path, _CHAIN_6)
    dims = [1024, 32, 1024, 16, 2048, 16, 64]
    inputs = {name: {"shape": dims[i : i + 2], "dtype": "bf16"} for i, name in enumerate("abcdef")}

    legacy = compile_files(
        src,
        stage="optimize",
        entry="Chain6",
        inputs=inputs,
        dtype="bf16",
        semantics="algebraic",
        backend="torch",
        gpu="rtx5090",
        cost_model="legacy",
    )
    ktier = compile_files(
        src,
        stage="optimize",
        entry="Chain6",
        inputs=inputs,
        dtype="bf16",
        semantics="algebraic",
        backend="torch",
        gpu="rtx5090",
        cost_model="ktier",
    )

    assert "cost_model" not in legacy["deployment"]["target"]
    assert ktier["deployment"]["target"]["cost_model"] == "ktier"
    assert ktier["deployment"]["target"]["cache_regime"] == "warm"

    ktier_dec = ktier["optimization"]["functions"][0]["decisions"][0]
    legacy_dec = legacy["optimization"]["functions"][0]["decisions"][0]
    k_alts = {row["name"]: row for row in ktier_dec["alternatives"]}
    l_alts = {row["name"]: row for row in legacy_dec["alternatives"]}
    assert k_alts["original"]["cost"]["log_sigma"] > 0.0
    assert "log_sigma" not in l_alts["original"]["cost"]
    # L2-resident original chain (4.1 MiB << 96 MiB L2) is priced faster under warm K-tier
    # than under cold HBM-only legacy pricing.
    assert k_alts["original"]["score_us"] < l_alts["original"]["score_us"]


def test_calibrated_profile_and_tristate_uncertainty_gate(tmp_path: Path) -> None:
    """Passing a KTierCalibrator directly activates K-tier pricing, Laplace uncertainty gating
    (accept vs probe_recommended), and supports overriding uncertainty_z=0.
    """
    src = _write_model(tmp_path, _FANOUT)
    cal = KTierCalibrator(
        theta=[math.log(1.25), math.log(1.10), math.log(1.30), math.log(1.05), 0.0],
        sigma_res=0.14,
    )
    cal.n_samples = 24
    cal.n_groups = 8
    cal.group_loo_mape_pct = 11.96

    # Small fanout (256x1024 fp32 -> 4 MiB fits L2 on RTX 5090): test calibrated report fields.
    doc_gated = compile_files(
        src,
        stage="optimize",
        entry="Fanout",
        inputs={"x": [256, 1024], "y": [256, 1024]},
        inference=True,
        semantics="numerical",
        backend="triton",
        gpu="rtx5090",
        profile={"l2_calibration": cal},
    )
    target = doc_gated["deployment"]["target"]
    assert target["cost_model"] == "ktier"
    assert target["calibrated"] is True
    assert abs(target["sigma_res"] - 0.14) < 1e-9
    assert abs(target["group_loo_mape_pct"] - 11.96) < 1e-9
    assert target["uncertainty_z"] == 1.0

    fanout_dec = next(
        d for d in doc_gated["deployment"]["decisions"] if d["rule"] == "gpu_fanout"
    )
    assert fanout_dec["action"] in ("accept", "probe_recommended", "reject")
    assert fanout_dec["paired_log_sigma"] > 0.0
    assert fanout_dec["effective_min_gain"] > 0.0

    # Extremely high uncertainty_z forces ProbeRecommended and retains original.
    doc_strict = compile_files(
        src,
        stage="optimize",
        entry="Fanout",
        inputs={"x": [256, 1024], "y": [256, 1024]},
        inference=True,
        semantics="numerical",
        backend="triton",
        gpu="rtx5090",
        profile={"l2_calibration": cal, "uncertainty_z": 12.0},
    )
    strict_dec = next(
        d for d in doc_strict["deployment"]["decisions"] if d["rule"] == "gpu_fanout"
    )
    assert strict_dec["selected"] == "original"
    assert strict_dec["action"] == "probe_recommended"

    # Disabling the gate (uncertainty_z=0) allows the fastest modeled alternative through.
    doc_ungated = compile_files(
        src,
        stage="optimize",
        entry="Fanout",
        inputs={"x": [256, 1024], "y": [256, 1024]},
        inference=True,
        semantics="numerical",
        backend="triton",
        gpu="rtx5090",
        profile={"l2_calibration": cal, "uncertainty_z": 0.0},
    )
    ungated_dec = next(
        d for d in doc_ungated["deployment"]["decisions"] if d["rule"] == "gpu_fanout"
    )
    assert ungated_dec["selected"] != "original"
    assert ungated_dec["action"] == "accept"


def test_eager_triton_wrapper_overhead_blocks_tiny_fusion(tmp_path: Path) -> None:
    """In eager mode with measured Triton Python wrapper overhead (tau_triton_py), tiny fusions
    whose kernel savings are smaller than the wrapper overhead are rejected, whereas CUDA Graph
    replay (triton_wrapper_us=0) accepts them.
    """
    src = _write_model(tmp_path, _FANOUT)
    graph_doc = compile_files(
        src,
        stage="optimize",
        entry="Fanout",
        inputs={"x": [32, 128], "y": [32, 128]},
        inference=True,
        semantics="numerical",
        backend="triton",
        gpu="rtx5090",
        cost_model="ktier",
        profile={"eager": False, "triton_wrapper_us": 35.0},
    )
    eager_doc = compile_files(
        src,
        stage="optimize",
        entry="Fanout",
        inputs={"x": [32, 128], "y": [32, 128]},
        inference=True,
        semantics="numerical",
        backend="triton",
        gpu="rtx5090",
        cost_model="ktier",
        profile={"eager": True, "triton_wrapper_us": 35.0},
    )
    g_dec = next(d for d in graph_doc["deployment"]["decisions"] if d["rule"] == "gpu_fanout")
    e_dec = next(d for d in eager_doc["deployment"]["decisions"] if d["rule"] == "gpu_fanout")
    assert g_dec["selected"] != "original"
    assert e_dec["selected"] == "original"


def test_cpu_three_level_cache_memory_tiers_and_hardware_profile_json_cli(tmp_path: Path) -> None:
    """CPU 3-level cache hierarchies (`L1d -> L2 -> L3/CCX -> DRAM`) and saved hardware
    calibration JSON files (`F`, `BW`, `sram_bytes`, `l2_bw_gbs`, `q_half_bytes`, `l2_calibration`)
    work through both `compile_files()` and the `proofline source optimize --profile` CLI.
    """
    src = _write_model(tmp_path, _CHAIN_3)
    cpu_tiers: tuple[MemoryTier, ...] = cpu_cache_tiers(
        cores=16,
        l1d_per_core_bytes=48.0 * 1024.0,
        l1d_agg_bw_bps=3000e9,
        l2_per_core_bytes=1024.0 * 1024.0,
        l2_agg_bw_bps=1500e9,
        l3_per_ccx_bytes=32.0 * 1024.0 * 1024.0,
        l3_agg_bw_bps=800e9,
        num_ccx=2,
        dram_bytes=64.0 * 1024.0**3,
        dram_bw_bps=100e9,
    )
    cpu_doc = compile_files(
        src,
        stage="optimize",
        entry="Chain3",
        inputs={"x": [64, 512], "a": [512, 256], "b": [256, 16]},
        semantics="algebraic",
        backend="torch",
        profile={
            "peak_flops": 4e12,
            "scalar_flops": 4e12,
            "launch_us": 0.5,
            "memory_tiers": cpu_tiers,
        },
    )
    assert cpu_doc["deployment"]["target"]["cost_model"] == "ktier"
    assert cpu_doc["optimization"]["functions"][0]["decisions"][0]["selected"] == "work"

    # Fit a real 5-DOF Log-MAP calibrator on synthetic K-tier demands and save as a hardware JSON.
    programs = []
    observed = []
    for m, n in ((128, 128), (256, 256), (512, 512), (1024, 1024)):
        b = float(m * n * 4)
        st = step_from_hierarchy(
            cpu_tiers,
            t_compute_us=2.0 * m * n * 64 / 4e12 * 1e6,
            requested_bytes=3.0 * b,
            step_working_set_bytes=3.0 * b,
            program_working_set_bytes=3.0 * b,
            active_units=16.0,
            launch_base_us=0.5,
        )
        programs.append(ProgramDemand(steps=(st,), group_id=f"s{m}"))
        observed.append(max(1.0, (st.t_compute_us + st.tier_t_us[1] + st.tier_t_us[2] + 0.5) * 1.15))
    cal = KTierCalibrator()
    cal.fit(programs, observed)

    hw_json = {
        "name": "RTX-5090-Calibrated",
        "vendor": "nvidia",
        "F": 229.6e12,
        "F_bf16": 229.6e12,
        "F_fp32": 66.8e12,
        "BW": 1555e9,
        "sram_bytes": 96 * 1024 * 1024,
        "l2_bw_gbs": 6000.0,
        "sm_count": 170,
        "smem_per_sm_kb": 128.0,
        "tau_graph": 0.91e-6,
        "tau_eager": 15.16e-6,
        "tau_triton_py": 25.0e-6,
        "q_half_bytes": 5.6e6,
        "l2_calibration": cal.to_dict(),
    }
    profile_path = tmp_path / "rtx5090_cal.json"
    profile_path.write_text(json.dumps(hw_json), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-B",
            "-m",
            "proofline.cli",
            "source",
            "optimize",
            str(src),
            "--entry",
            "Chain3",
            "--input",
            "x=2048,1024:bf16",
            "--input",
            "a=1024,4096:bf16",
            "--input",
            "b=4096,32:bf16",
            "--semantics",
            "algebraic",
            "--backend",
            "torch",
            "--profile",
            str(profile_path),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload: dict[str, Any] = json.loads(proc.stdout)
    target = payload["deployment"]["target"]
    assert target["cost_model"] == "ktier"
    assert target["calibrated"] is True
    assert abs(target["peak_flops"] - 229.6e12) < 1e6
    assert abs(target["bandwidth"] - 1555e9) < 1e3
    assert abs(target["q_half_bytes"] - 5.6e6) < 1.0
    dec = payload["optimization"]["functions"][0]["decisions"][0]
    assert dec["selected"] == "work"
    assert dec["action"] == "accept"
    assert dec["paired_log_sigma"] > 0.0


def test_adaptive_chain_dispatch_emits_ktier_gemm(tmp_path: Path) -> None:
    """Adaptive chain dispatch emits K-tier calibrated `def gemm(...)` when cost_model='ktier'."""
    src = _write_model(tmp_path, _CHAIN_3)
    out_dir = tmp_path / "published"
    compile_files(
        src,
        stage="optimize",
        entry="Chain3",
        semantics="algebraic",
        backend="torch",
        dispatch="adaptive",
        gpu="rtx5090",
        cost_model="ktier",
        emit_source=out_dir,
    )
    text = (out_dir / "model.py").read_text(encoding="utf-8")
    assert text.count("def gemm(rows:") == 1
    assert "a_comp, a_dram, a_l2, a_launch, a_span" in text
    assert "def eval_step(" in text
