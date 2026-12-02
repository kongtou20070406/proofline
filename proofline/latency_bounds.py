"""
理论时延下界，前向与训练都算。

基于统一的 FakeTensor/Meta `ComputeDAG` 单趟追踪器（零显存开销、不修改调用方模型、支持动态控制流与自定义算子）：
    T_stage    每阶段理想融合 + 硬件峰谷 + 最小核延迟 = Σ_s max(W_s/F, Q_s/B, τ_graph)
    T_abs      跨层持久核下界 = max(W_tot/F, Q_min_io/B, τ_graph)
    T_eager    按实际 GPU kernel 发射的未融合参考 = T_stage + n_kernels * τ_eager
"""

from __future__ import annotations

from typing import Any

import torch

from . import meter as torch_meter
from .custom_ops import materialize_meta_inputs
from .devices import GPU_PRESETS

MIN_KERNEL = 0.93e-6
DISPATCH_EAGER = 10.32e-6


def _resolve_machine(
    example_input: Any,
    peak_flops: float | None,
    peak_bandwidth: float | None,
    gpu: Any = None,
    dtype: Any = None,
    min_kernel: float = MIN_KERNEL,
) -> tuple[float, float, float, torch.dtype, Any]:
    if dtype is not None:
        dt = torch_meter._parse_dtype(dtype)
    elif torch.is_tensor(example_input) and example_input.is_floating_point():
        dt = example_input.dtype
    else:
        dt = torch.float32

    if peak_flops is not None and peak_bandwidth is not None:
        return float(peak_flops), float(peak_bandwidth), float(min_kernel), dt, example_input

    g = gpu or GPU_PRESETS["rtx5090_measured"]
    f_eff = float(peak_flops) if peak_flops is not None else float(g.peak_flops(dt))
    bw = float(peak_bandwidth) if peak_bandwidth is not None else float(g.BW)
    tau_g = float(getattr(g, "tau_graph", min_kernel))
    return f_eff, bw, tau_g, dt, example_input


def trace_stages(
    model: torch.nn.Module,
    example_input: Any,
    *,
    dtype: Any = None,
    custom_ops: Any = None,
    custom_modules: Any = None,
) -> list[tuple[float, float]]:
    """返回 [(W, Q), ...]，每个融合阶段的 (FLOPs, HBM 字节)。"""
    dt = (
        torch_meter._parse_dtype(dtype)
        if dtype is not None
        else (example_input.dtype if torch.is_tensor(example_input) else torch.float32)
    )
    res = torch_meter.analyze(
        model,
        example_input,
        GPU_PRESETS["rtx5090_measured"],
        dtype=dt,
        quiet=True,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    return [(float(w), float(q)) for w, q in res["stages"]]


def theoretical_min(
    model: torch.nn.Module,
    example_input: Any,
    peak_flops: float | None = None,
    peak_bandwidth: float | None = None,
    phase: str = "forward",
    min_kernel: float = MIN_KERNEL,
    gpu: Any = None,
    dtype: Any = None,
) -> tuple[float, int]:
    """理论最短时延（秒）。phase: 'forward' | 'train'."""
    f_eff, bw, tau_g, dt, ex_in = _resolve_machine(
        example_input, peak_flops, peak_bandwidth, gpu=gpu, dtype=dtype, min_kernel=min_kernel
    )
    stages = trace_stages(model, ex_in, dtype=dt)
    fwd = sum(max(w / f_eff, q / bw, tau_g) for w, q in stages) if stages else 0.0
    if phase == "forward":
        return fwd, len(stages)
    bwd = sum(max(2.0 * w / f_eff, 2.0 * q / bw, tau_g) for w, q in stages) if stages else 0.0
    return fwd + bwd, len(stages)


def no_fusion_min(
    n_ops: int,
    peak_flops: float = 195.7e12,
    peak_bandwidth: float = 1508e9,
    W: float = 0.0,
    Q: float = 0.0,
    per_kernel: float = MIN_KERNEL,
) -> float:
    """不融合时的最短时延：每个算子各占一次 kernel。"""
    return max(max(W / peak_flops, Q / peak_bandwidth), n_ops * per_kernel)


def count_ops(model: torch.nn.Module, example_input: Any) -> int:
    """数出真实运行的 aten 算子数量（含动态分支）。"""
    dt = example_input.dtype if torch.is_tensor(example_input) else torch.float32
    res = torch_meter.analyze(model, example_input, GPU_PRESETS["rtx5090_measured"], dtype=dt, quiet=True)
    return int(res["n_kernels"])


def phase_report(
    model: torch.nn.Module,
    example_input: Any,
    peak_flops: float | None = None,
    peak_bandwidth: float | None = None,
    gpu: Any = None,
    dtype: Any = None,
    custom_ops: Any = None,
    custom_modules: Any = None,
) -> dict[str, Any]:
    """报告前向与训练一步的理论最短时延、瓶颈与算术强度。

    同时兼容两种调用：
      1) phase_report(model, x, peak_flops, peak_bandwidth)
      2) phase_report(model, x, gpu=GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    """
    f_eff, bw, tau_g, dt, ex_shape = _resolve_machine(
        example_input, peak_flops, peak_bandwidth, gpu=gpu, dtype=dtype
    )

    g_obj = gpu if gpu is not None else (
        GPU_PRESETS["rtx5090_measured"] if (peak_flops is None and peak_bandwidth is None) else None
    )
    res = torch_meter.analyze(
        model,
        ex_shape,
        g_obj or GPU_PRESETS["rtx5090_measured"],
        dtype=dt,
        quiet=True,
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    stages = [(float(w), float(q)) for w, q in res["stages"]]
    q_min_io = float(res["Q_min_io_MB"]) * 1e6

    fwd = sum(max(w / f_eff, q / bw, tau_g) for w, q in stages) if stages else 0.0
    bwd = sum(max(2.0 * w / f_eff, 2.0 * q / bw, tau_g) for w, q in stages) if stages else 0.0
    train = fwd + bwd

    W_tot = sum(w for w, _ in stages)
    Q_tot = sum(q for _, q in stages)
    pos_ex, kw_ex = materialize_meta_inputs(ex_shape, dt)
    ex_tensors = list(torch_meter._iter_tensors((pos_ex, kw_ex)))
    in_out = 2.0 * sum(float(t.numel() * t.element_size()) for t in ex_tensors)
    elem_sz = float(torch.empty(1, device="meta", dtype=dt).element_size())
    param_bytes_dt = sum(int(p.numel()) for p in model.parameters()) * elem_sz
    if q_min_io <= 0.0:
        q_min_io = in_out + param_bytes_dt
    t_abs = max(W_tot / f_eff, q_min_io / bw, tau_g if stages else 0.0)

    peak_act_bytes = max(in_out, max((q for _, q in stages), default=0.0))
    working_set_bytes = param_bytes_dt + peak_act_bytes
    l2_cap = float(getattr(g_obj, "l2_bytes", getattr(g_obj, "sram_bytes", 0.0))) if g_obj is not None else 0.0
    l2_bw_gbs = getattr(g_obj, "l2_bw_gbs", None) if g_obj is not None else None
    l2_bw = float(l2_bw_gbs) * 1e9 if l2_bw_gbs is not None else bw
    l2_resident = (l2_cap > 0.0) and (working_set_bytes <= l2_cap)
    if l2_resident and l2_bw > bw:
        t_l2_fwd = sum(max(w / f_eff, q / l2_bw, tau_g) for w, q in stages) if stages else 0.0
        t_l2_abs = max(W_tot / f_eff, q_min_io / l2_bw, tau_g if stages else 0.0)
    else:
        t_l2_fwd = fwd
        t_l2_abs = t_abs

    t_comp_sum = W_tot / f_eff
    t_mem_sum = Q_tot / bw
    t_ser_sum = len(stages) * tau_g
    binding = max(
        {"compute": t_comp_sum, "memory": t_mem_sum, "serial": t_ser_sum}.items(),
        key=lambda kv: kv[1],
    )[0]
    ai = W_tot / max(Q_tot, 1.0)

    return {
        "理论最短_前向_秒": fwd,
        "理论最短_训练一步_秒": train,
        "绝对极限_前向_秒": t_abs,
        "融合阶段数": len(stages),
        "反向增加的倍数": (train - fwd) / fwd if fwd else float("inf"),
        "前向占比": fwd / train if train else 0.0,
        "约束瓶颈": binding,
        "算术强度_FLOP_per_B": ai,
        "计算量_GFLOP": W_tot / 1e9,
        "融合访存_MB": Q_tot / 1e6,
        "跟踪路径": "unified_dag",
        "dtype": str(dt).replace("torch.", ""),
        "l2_resident": l2_resident,
        "working_set_mb": working_set_bytes / 1e6,
        "l2_capacity_mb": l2_cap / 1e6,
        "T_l2_resident_us": t_l2_fwd * 1e6,
        "T_l2_resident_abs_us": t_l2_abs * 1e6,
        "unique_param_bytes": param_bytes_dt,
        "total_param_bytes": param_bytes_dt,
        "param_reuse_factor": 1.0,
    }


def print_phase_report(report: dict[str, Any]) -> None:
    print("显式模型下的理论最短时延（%s，追踪=%s）" % (report.get("dtype", "fp32"), report.get("跟踪路径", "unified_dag")))
    print("  前向推理      : %10.1f 微秒" % (report["理论最短_前向_秒"] * 1e6))
    print("  训练一步      : %10.1f 微秒" % (report["理论最短_训练一步_秒"] * 1e6))
    if "绝对极限_前向_秒" in report:
        print("  跨层持久核下界: %10.1f 微秒" % (report["绝对极限_前向_秒"] * 1e6))
    if report.get("l2_resident"):
        print(
            "  L2常驻稳态下界: %10.1f 微秒 (working_set=%.2f MB <= L2=%.1f MB, abs=%.1f us)"
            % (
                report["T_l2_resident_us"],
                report["working_set_mb"],
                report["l2_capacity_mb"],
                report.get("T_l2_resident_abs_us", report["T_l2_resident_us"]),
            )
        )
    print(
        "  （反向约为前向 %.1f 倍 | 融合阶段 %d | 瓶颈 %s | %.2f GFLOP / %.1f MB | AI=%.1f FLOP/B）"
        % (
            report["反向增加的倍数"],
            report["融合阶段数"],
            report.get("约束瓶颈", "-"),
            report.get("计算量_GFLOP", 0.0),
            report.get("融合访存_MB", 0.0),
            report.get("算术强度_FLOP_per_B", 0.0),
        )
    )


def exact_phase_report(
    model: torch.nn.Module,
    example_input: Any,
    gpu: Any = None,
    dtype: Any = None,
    phase: str = "train_store",
    input_requires_grad: bool = False,
    prove_z3: bool = True,
) -> dict[str, Any]:
    """基于精确反向传播 DAG（dX 关键路径 vs dW 旁路、Hong-Kung SRAM I/O）与 Z3 形式化证明的严格下界报告。"""
    from . import autodiff_bounds
    from . import formal_prover

    g = gpu or GPU_PRESETS["rtx5090_measured"]
    dt = torch_meter._parse_dtype(dtype if dtype is not None else (example_input.dtype if torch.is_tensor(example_input) else torch.float32))
    dag = autodiff_bounds.dag_from_torch_module(
        model, example_input, dtype=dt, gpu=g, input_requires_grad=input_requires_grad
    )
    ev = autodiff_bounds.evaluate_dag_bounds(dag, g, phase=phase)
    z3_cert = formal_prover.prove_lower_bound_z3(dag, g, phase=phase) if prove_z3 else None
    return {"eval": ev, "z3": z3_cert, "dag": dag}
