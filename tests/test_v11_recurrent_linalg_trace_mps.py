"""Tests for Proofline v1.1:
1. `measure_machine` macOS Apple Silicon `sysctl` chip/RAM detection & register-resident SFU benchmark;
2. Weight-shared recurrent L2 residency, `CUDAGraph` speedup, and free planning batch size `B_free`;
3. `torch.linalg.{qr,svd,cholesky,solve_triangular}`, `cdist`, `index_add`/`scatter_reduce`, and 2D phase surface;
4. Offline `torch.profiler` Chrome trace JSON 4-bucket attribution & CPU `profile_live_gap`.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import (
    GPU_PRESETS,
    advise_torch_graph,
    analyze,
    analyze_recurrent_rollout,
    attribute_from_profiler_trace,
    profile_live_gap,
    sweep_2d_phase_surface,
)
from proofline import measure_machine


def test_measure_machine_mps_sysctl_and_register_sfu() -> None:
    def _fake_check_output(cmd, *args, **kwargs):
        if cmd[0] == "ioreg":
            return '  "gpu-core-count" = 40\n'
        if cmd[:2] == ["sysctl", "-n"] and cmd[2] == "machdep.cpu.brand_string":
            return "Apple M4 Max\n"
        if cmd[:2] == ["sysctl", "-n"] and cmd[2] == "hw.memsize":
            return str(128 * (1024**3)) + "\n"
        raise RuntimeError("unexpected cmd")

    with patch.object(measure_machine.sys, "platform", "darwin"), patch.object(
        measure_machine.subprocess, "check_output", side_effect=_fake_check_output
    ):
        assert measure_machine._detect_apple_silicon_chip() == "Apple M4 Max (40-core GPU)"
        assert abs(measure_machine._detect_host_ram_gb() - 128.0) < 1e-6

    # Verify register-chained SFU fixed-point recurrence is numerically bounded and non-NaN
    v0 = torch.linspace(0.1, 0.9, 1024)
    v_end = measure_machine._sfu_chain_32(v0)
    assert torch.isfinite(v_end).all()
    assert float(v_end.min()) > 0.7 and float(v_end.max()) < 1.0

    f_sfu, sfu_method = measure_machine._measure_sfu_peak("cpu", it_bw=2)
    assert f_sfu > 0.0
    assert "chain" in sfu_method


def test_weight_shared_recurrent_l2_reuse_and_free_planning_batch() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]  # 96 MB L2, 6000 GB/s L2 BW

    class _WeightSharedWorldModel(nn.Module):
        def __init__(self, d: int = 256, steps: int = 24) -> None:
            super().__init__()
            self.steps = steps
            self.fc1 = nn.Linear(d, 4 * d, bias=False)
            self.fc2 = nn.Linear(4 * d, d, bias=False)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            for _ in range(self.steps):
                z = z + self.fc2(F.silu(self.fc1(z)))
            return z

    wm = _WeightSharedWorldModel(d=256, steps=24).eval()
    r = analyze_recurrent_rollout(wm, (1, 256), gpu=gpu, dtype="bf16", batch_candidates=(1, 4, 16, 64, 256))
    assert r["max_param_reuse_steps"] == 24
    assert r["l2_recurrent_resident_b1"] is True
    assert r["cudagraph_compatible"] is True
    assert r["cudagraph_speedup_vs_eager_x"] > 3.0
    # At B=1, serial launch / L2 dominates so multiple candidate trajectories run for nearly identical time!
    assert r["free_planning_batch_size"] >= 16


def test_linalg_qr_cholesky_pointcloud_scatter_and_2d_surface() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    class _OrthoAndPointGraphBlock(nn.Module):
        def __init__(self, d: int = 64, rank: int = 16) -> None:
            super().__init__()
            self.basis_raw = nn.Parameter(torch.randn(d, rank))
            self.edge_mlp = nn.Linear(d, d, bias=False)

        def forward(self, pts_feat: torch.Tensor, coords: torch.Tensor, dst_idx: torch.Tensor, src_idx: torch.Tensor) -> torch.Tensor:
            # 1. Orthogonal subspace basis via Householder QR + Cholesky sync test
            q_mat, _ = torch.linalg.qr(self.basis_raw)
            gram = q_mat.T @ q_mat + torch.eye(q_mat.shape[1], device=q_mat.device, dtype=q_mat.dtype)
            _ = torch.linalg.cholesky(gram)
            proj = (pts_feat @ q_mat) @ q_mat.T
            # 2. Pairwise Euclidean distance + high-fan-in point-cloud edge scatter
            dists = torch.cdist(coords[:32], coords[:32])
            edge_msg = self.edge_mlp(proj[src_idx])
            agg = torch.zeros_like(proj).index_add(0, dst_idx, edge_msg)
            return agg + dists.mean() * 0.0

    mod = _OrthoAndPointGraphBlock(64, 16).eval()
    n_pts, n_edges = 256, 4096  # fan-in = 16 edges/point
    inp = (
        torch.zeros((n_pts, 64)),
        torch.zeros((n_pts, 3)),
        torch.zeros((n_edges,), dtype=torch.long),
        torch.zeros((n_edges,), dtype=torch.long),
    )
    rep = analyze(mod, inp, gpu, dtype="fp32")
    assert rep["ok"] is True
    # Cholesky emits `_linalg_check_errors` host sync barrier!
    assert "_linalg_check_errors" in rep["host_sync_ops"]

    adv = advise_torch_graph(mod, inp, gpu, dtype="fp32")
    cats = [p["category"] for p in adv["prescriptions"]]
    assert "linalg_panel_serialization_and_sync" in cats
    assert "scatter_atomic_contention_csr" in cats

    # 2D phase surface over `(n_points, n_edges)`
    surf = sweep_2d_phase_surface(
        mod,
        lambda p_cnt, e_cnt: (
            torch.zeros((p_cnt, 64)),
            torch.zeros((p_cnt, 3)),
            torch.zeros((e_cnt,), dtype=torch.long),
            torch.zeros((e_cnt,), dtype=torch.long),
        ),
        x_name="n_points",
        x_vals=[128, 512],
        y_name="n_edges",
        y_vals=[512, 8192],
        gpu=gpu,
        dtype="fp32",
    )
    assert len(surf["grid"]) == 4


def test_offline_chrome_trace_4bucket_attribution_and_cpu_live_gap(tmp_path: Path) -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]
    mod = nn.Sequential(nn.Linear(128, 256, bias=False), nn.SiLU(), nn.Linear(256, 128, bias=False)).eval()

    trace_data = {
        "traceEvents": [
            {"ph": "X", "cat": "user_annotation", "name": "ProfilerStep#0", "ts": 1000.0, "dur": 450.0, "tid": "cpu"},
            {"ph": "X", "cat": "kernel", "name": "ampere_bf16_s16816gemm_1", "ts": 1050.0, "dur": 120.0, "tid": "stream 7"},
            {"ph": "X", "cat": "kernel", "name": "elementwise_silu_kernel", "ts": 1200.0, "dur": 45.0, "tid": "stream 7"},
            {"ph": "X", "cat": "kernel", "name": "ampere_bf16_s16816gemm_2", "ts": 1260.0, "dur": 115.0, "tid": "stream 7"},
        ]
    }
    trace_file = tmp_path / "colab_trace.json"
    trace_file.write_text(json.dumps(trace_data), encoding="utf-8")

    attr = attribute_from_profiler_trace(trace_file, model=mod, example_input=(8, 128), gpu=gpu, dtype="bf16")
    assert abs(attr["T_wall_measured_us"] - 450.0) < 1e-6
    assert abs(attr["T_gpu_busy_us"] - 280.0) < 1e-6
    assert abs(attr["buckets_us"]["1_host_launch_and_sync_bubble_us"] - 170.0) < 1e-6
    assert attr["buckets_us"]["4_canonical_model_floor_us"] > 0.0
    assert len(attr["top_gpu_kernels"]) == 3

    live = profile_live_gap(mod, (4, 128), gpu=GPU_PRESETS["cpu_avx512"], dtype="fp32", backend="cpu", iters=5)
    assert live["ok"] is True
    assert live["T_eager_measured_us"] > 0.0
