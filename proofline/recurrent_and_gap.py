"""
recurrent_and_gap -- Weight-shared recurrent L2 residency + free planning batch budget,
                     2D parametric bottleneck phase surfaces, and offline/live Measured-vs-Roofline
                     4-bucket latency attribution bridge.

Designed for three practical workflows:
  1. Weight-shared recurrent world models & post-hoc trajectory planning (`analyze_recurrent_rollout`):
     Detects multi-step parameter reuse (`for k in range(T): z = step(z, c)`), separates cold step-0
     HBM weight load from steps `1..T-1` L2-cache resident streaming, quantifies `CUDAGraph` speedup
     over Python eager dispatch, and computes the **free planning candidate batch size `B_free`**
     (how many counterfactual trajectories can be evaluated in parallel within `latency_tolerance`
     of `B=1` before transitioning from launch/L2-bound to Tensor-Core compute-bound).
  2. 2D Parametric Bottleneck Phase Surface (`sweep_2d_phase_surface`):
     Evaluates `(T_stage_fwd_us, T_stage_l2_recurrent_us, binding, arithmetic_intensity)` across
     2D problem scales such as `(n_points, n_edges)` for 3D point-cloud graphs or `(steps_T, batch_B)`.
  3. 4-Bucket Measured-vs-Roofline Attribution Bridge (`attribute_from_profiler_trace`, `profile_live_gap`):
     Reads an offline `torch.profiler` Chrome trace JSON (e.g., exported from Colab `L4/T4` with zero
     local GPU) or runs a 5-second idle-gated local GPU check, decomposing real wall-clock latency into:
       (1) Python / Host Launch & Stream Sync Bubble (`T_wall - T_gpu_busy` or `T_eager - T_cudagraph`),
       (2) Unfused HBM Spill & Algebraic Redundancy (`T_stage_raw - T_canonical_stage`),
       (3) Kernel Micro-Efficiency Gap (`T_gpu_busy - T_stage_raw`, plus Top-5 slowest kernels),
       (4) Idealized Canonical Model Floor (`T_canonical_stage`).
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .canonical import canonical_report
from .devices import GPU, GPU_PRESETS
from .meter import analyze


def _scale_batch_spec(input_spec: Any, batch_size: int) -> Any:
    """Replace leading batch dimension `shape[0]` across tensor/shape specs."""
    if torch.is_tensor(input_spec):
        if input_spec.dim() == 0:
            return input_spec
        return torch.empty((batch_size, *input_spec.shape[1:]), device="meta", dtype=input_spec.dtype)
    if isinstance(input_spec, (tuple, list)) and input_spec and all(isinstance(x, int) and not isinstance(x, bool) for x in input_spec):
        return (batch_size, *input_spec[1:])
    if isinstance(input_spec, tuple):
        if len(input_spec) == 2 and isinstance(input_spec[0], (tuple, list)) and isinstance(input_spec[1], dict):
            return (
                tuple(_scale_batch_spec(v, batch_size) for v in input_spec[0]),
                {k: _scale_batch_spec(v, batch_size) for k, v in input_spec[1].items()},
            )
        return tuple(_scale_batch_spec(v, batch_size) for v in input_spec)
    if isinstance(input_spec, list):
        return [_scale_batch_spec(v, batch_size) for v in input_spec]
    if isinstance(input_spec, dict):
        return {k: _scale_batch_spec(v, batch_size) for k, v in input_spec.items()}
    return input_spec


def analyze_recurrent_rollout(
    model: nn.Module,
    input_spec_or_fn: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    batch_candidates: Sequence[int] = (1, 2, 4, 8, 16, 32, 64, 128, 256),
    latency_tolerance: float = 1.25,
) -> dict[str, Any]:
    """Analyze weight-shared recurrent L2 reuse, `CUDAGraph` gain, and free planning batch size `B_free`.

    `input_spec_or_fn` can be either a batch-1 input spec (automatically scaled along dim 0)
    or a callable `fn(batch_size) -> input_spec`.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    curve: list[dict[str, Any]] = []

    for b_sz in batch_candidates:
        b = max(1, int(b_sz))
        spec_b = input_spec_or_fn(b) if callable(input_spec_or_fn) else _scale_batch_spec(input_spec_or_fn, b)
        rep = analyze(model, spec_b, device, quiet=True, dtype=dtype)
        curve.append(
            {
                "batch_size": b,
                "T_eager_us": round(float(rep["T_eager_us"]), 3),
                "T_stage_hbm_us": round(float(rep["T_stage_fwd_us"]), 3),
                "T_cudagraph_l2_us": round(float(rep["T_stage_l2_recurrent_us"]), 3),
                "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                "l2_recurrent_resident": bool(rep["l2_recurrent_resident"]),
                "binding": rep["binding"],
                "max_param_reuse_steps": int(rep["max_param_reuse_steps"]),
                "repeated_param_MB": round(float(rep["repeated_param_MB"]), 3),
                "host_sync_ops": rep["host_sync_ops"],
            }
        )

    b1 = curve[0]
    base_l2_us = max(float(b1["T_cudagraph_l2_us"]), 1e-9)
    free_batch = b1["batch_size"]
    for row in curve:
        if float(row["T_cudagraph_l2_us"]) <= latency_tolerance * base_l2_us:
            free_batch = int(row["batch_size"])

    cudagraph_compatible = len(b1["host_sync_ops"]) == 0
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": str(dtype),
        "max_param_reuse_steps": b1["max_param_reuse_steps"],
        "l2_recurrent_resident_b1": b1["l2_recurrent_resident"],
        "repeated_param_saved_MB_b1": b1["repeated_param_MB"],
        "cudagraph_compatible": cudagraph_compatible,
        "cudagraph_blockers": b1["host_sync_ops"],
        "T_eager_b1_us": b1["T_eager_us"],
        "T_cudagraph_l2_b1_us": b1["T_cudagraph_l2_us"],
        "cudagraph_speedup_vs_eager_x": round(float(b1["T_eager_us"]) / base_l2_us, 2),
        "free_planning_batch_size": free_batch,
        "latency_tolerance_ratio": latency_tolerance,
        "batch_curve": curve,
    }


def sweep_2d_phase_surface(
    model: nn.Module,
    input_builder: Callable[[Any, Any], Any],
    *,
    x_name: str,
    x_vals: Sequence[Any],
    y_name: str,
    y_vals: Sequence[Any],
    gpu: GPU | None = None,
    dtype: Any = "bf16",
) -> dict[str, Any]:
    """Sweep a 2D parameter grid (e.g. `n_points` x `n_edges` or `steps_T` x `batch_B`) on zero GPUs."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    grid_rows: list[dict[str, Any]] = []
    transitions: list[str] = []

    prev_binding_by_x: dict[Any, str] = {}
    for xv in x_vals:
        row_prev_b: str | None = None
        for yv in y_vals:
            spec = input_builder(xv, yv)
            rep = analyze(model, spec, device, quiet=True, dtype=dtype)
            bnd = str(rep["binding"])
            if row_prev_b is not None and bnd != row_prev_b:
                transitions.append(f"{x_name}={xv}: {row_prev_b} -> {bnd} at {y_name}={yv}")
            row_prev_b = bnd
            if xv in prev_binding_by_x and prev_binding_by_x[xv] != bnd:
                pass
            prev_binding_by_x[xv] = bnd
            grid_rows.append(
                {
                    x_name: xv,
                    y_name: yv,
                    "T_stage_fwd_us": round(float(rep["T_stage_fwd_us"]), 3),
                    "T_stage_l2_recurrent_us": round(float(rep["T_stage_l2_recurrent_us"]), 3),
                    "W_GFLOP": round(float(rep["W_GFLOP"]), 4),
                    "Q_fused_MB": round(float(rep["Q_fused_MB"]), 3),
                    "arithmetic_intensity": round(float(rep["arithmetic_intensity"]), 2),
                    "binding": bnd,
                }
            )

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "x_name": x_name,
        "y_name": y_name,
        "grid": grid_rows,
        "regime_transitions": transitions,
    }


def _merge_intervals_us(intervals: list[tuple[float, float]]) -> tuple[float, float]:
    """Return `(total_union_busy_us, span_wall_us)` from `(start_us, end_us)` intervals."""
    if not intervals:
        return 0.0, 0.0
    srt = sorted(intervals, key=lambda x: x[0])
    min_s = srt[0][0]
    max_e = max(e for _, e in srt)
    busy = 0.0
    cur_s, cur_e = srt[0]
    for s, e in srt[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            busy += max(0.0, cur_e - cur_s)
            cur_s, cur_e = s, e
    busy += max(0.0, cur_e - cur_s)
    return busy, max(0.0, max_e - min_s)


def attribute_from_profiler_trace(
    trace_json_path: str | os.PathLike[str],
    model: nn.Module | None = None,
    example_input: Any = None,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    n_steps_in_trace: int = 1,
) -> dict[str, Any]:
    """Offline zero-GPU 4-bucket latency attribution from a `torch.profiler` Chrome trace JSON."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    raw = json.loads(pathlib.Path(trace_json_path).read_text(encoding="utf-8"))
    events = raw.get("traceEvents", raw if isinstance(raw, list) else [])

    gpu_intervals: list[tuple[float, float]] = []
    cpu_step_intervals: list[tuple[float, float]] = []
    kernel_totals: dict[str, dict[str, float]] = {}

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        ts = float(ev.get("ts", 0.0))
        dur = float(ev.get("dur", 0.0))
        if dur <= 0.0:
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", "unknown"))
        is_gpu_kernel = cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_kernel") or (
            "stream" in str(ev.get("tid", "")).lower() and cat not in ("cpu_op", "user_annotation", "python_function")
        )
        if is_gpu_kernel:
            gpu_intervals.append((ts, ts + dur))
            rec = kernel_totals.setdefault(name, {"count": 0.0, "total_us": 0.0})
            rec["count"] += 1.0
            rec["total_us"] += dur
        elif cat in ("user_annotation", "cpu_op") and name.startswith("ProfilerStep"):
            cpu_step_intervals.append((ts, ts + dur))

    steps = max(1, int(n_steps_in_trace))
    gpu_busy_tot, gpu_span_tot = _merge_intervals_us(gpu_intervals)
    if cpu_step_intervals:
        _, wall_tot = _merge_intervals_us(cpu_step_intervals)
        wall_tot = max(wall_tot, gpu_span_tot)
    else:
        wall_tot = gpu_span_tot

    t_wall_us = wall_tot / steps
    t_gpu_busy_us = gpu_busy_tot / steps
    launch_and_sync_bubble_us = max(0.0, t_wall_us - t_gpu_busy_us)

    if model is not None and example_input is not None:
        m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
        c_rep = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="forward")
        t_stage_raw_us = float(m_rep["T_stage_l2_recurrent_us"])
        t_canon_us = float(c_rep["T_canonical_stage_us"])
    else:
        t_stage_raw_us = 0.0
        t_canon_us = 0.0

    unfused_and_redundancy_us = max(0.0, min(t_gpu_busy_us, t_stage_raw_us) - t_canon_us) if t_canon_us > 0 else 0.0
    kernel_suboptimality_us = max(0.0, t_gpu_busy_us - max(t_stage_raw_us, t_canon_us)) if t_canon_us > 0 else t_gpu_busy_us

    top_kernels = sorted(
        (
            {
                "kernel": k,
                "calls_per_step": round(v["count"] / steps, 2),
                "gpu_time_us_per_step": round(v["total_us"] / steps, 3),
                "share_of_gpu_busy_pct": round(100.0 * v["total_us"] / max(gpu_busy_tot, 1e-9), 1),
            }
            for k, v in kernel_totals.items()
        ),
        key=lambda x: x["gpu_time_us_per_step"],
        reverse=True,
    )[:5]

    return {
        "trace_path": str(trace_json_path),
        "device_model": device.name,
        "steps_averaged": steps,
        "T_wall_measured_us": round(t_wall_us, 3),
        "T_gpu_busy_us": round(t_gpu_busy_us, 3),
        "buckets_us": {
            "1_host_launch_and_sync_bubble_us": round(launch_and_sync_bubble_us, 3),
            "2_unfused_spill_and_graph_redundancy_us": round(unfused_and_redundancy_us, 3),
            "3_kernel_microefficiency_gap_us": round(kernel_suboptimality_us, 3),
            "4_canonical_model_floor_us": round(t_canon_us, 3),
        },
        "top_gpu_kernels": top_kernels,
    }


def _check_cuda_idle_gate() -> tuple[bool, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        util_s, mem_s = [x.strip() for x in first_line.split(",")[:2]]
        util = int(util_s)
        used_mib = int(mem_s)
        if util > 10 or used_mib > 6500:
            return False, f"CUDA idle gate blocked measurement: util={util}%, used_memory={used_mib} MiB"
        return True, f"CUDA idle OK (util={util}%, used={used_mib} MiB)"
    except Exception as exc:
        return True, f"nvidia-smi check skipped ({exc})"


def profile_live_gap(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    backend: str | None = None,
    allow_shared_gpu: bool = False,
    iters: int = 25,
) -> dict[str, Any]:
    """Run an idle-gated live Eager vs CUDAGraph measurement and decompose into 4 Roofline buckets."""
    dev_str = backend or ("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))
    device = gpu or GPU_PRESETS["rtx5090_measured"]

    if dev_str == "cuda" and not allow_shared_gpu:
        ok, msg = _check_cuda_idle_gate()
        if not ok:
            return {"ok": False, "reason": msg}

    # Theoretical bounds first (zero VRAM)
    m_rep = analyze(model, example_input, device, quiet=True, dtype=dtype)
    c_rep = canonical_report(model, example_input, gpu=device, dtype=dtype, phase="forward")
    t_stage_l2_us = float(m_rep["T_stage_l2_recurrent_us"])
    t_canon_us = float(c_rep["T_canonical_stage_us"])

    dt_map = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    tdt = dt_map.get(str(dtype).lower(), torch.float32)

    import copy

    m_run = copy.deepcopy(model).eval().to(device=dev_str, dtype=tdt)
    if torch.is_tensor(example_input):
        x_run = example_input.to(device=dev_str, dtype=tdt if example_input.is_floating_point() else example_input.dtype)
        call_fn = lambda: m_run(x_run)
    else:
        x_run = torch.randn(*example_input, device=dev_str, dtype=tdt)
        call_fn = lambda: m_run(x_run)

    def _sync() -> None:
        if dev_str == "cuda":
            torch.cuda.synchronize()
        elif dev_str == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    with torch.no_grad():
        for _ in range(3):
            _ = call_fn()
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = call_fn()
        _sync()
        t_eager_us = ((time.perf_counter() - t0) / max(1, iters)) * 1e6

        t_graph_us = t_eager_us
        cudagraph_ok = False
        cudagraph_err: str | None = None
        if dev_str == "cuda":
            try:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _ = call_fn()
                _sync()
                t1 = time.perf_counter()
                for _ in range(iters * 2):
                    g.replay()
                _sync()
                t_graph_us = ((time.perf_counter() - t1) / max(1, iters * 2)) * 1e6
                cudagraph_ok = True
            except Exception as exc:
                cudagraph_err = repr(exc)[:200]

    b1_dispatch = max(0.0, t_eager_us - t_graph_us)
    b2_fusion = max(0.0, min(t_graph_us, t_stage_l2_us) - t_canon_us)
    b3_kernel = max(0.0, t_graph_us - max(t_stage_l2_us, t_canon_us))

    return {
        "ok": True,
        "backend": dev_str,
        "device_model": device.name,
        "cudagraph_captured": cudagraph_ok,
        "cudagraph_error": cudagraph_err,
        "T_eager_measured_us": round(t_eager_us, 3),
        "T_cudagraph_measured_us": round(t_graph_us, 3),
        "buckets_us": {
            "1_eager_dispatch_overhead_us": round(b1_dispatch, 3),
            "2_fusion_and_redundancy_gap_us": round(b2_fusion, 3),
            "3_kernel_microefficiency_gap_us": round(b3_kernel, 3),
            "4_canonical_model_floor_us": round(t_canon_us, 3),
        },
    }
