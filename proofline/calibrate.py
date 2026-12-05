"""
Back-calibration and profile management: turn the floor into a latency budget.

Two models, both fitted from (traced analysis, measured latency) pairs.

  simple      T = a0 + tau * n_ops             2 parameters  <- default
  category    T = a0 + sum_k c_k * n_k         9 parameters  <- needs more data

Why not always the category model: fitting 9 costs from 4-5 architectures
overfits.  Measured leave-one-architecture-out error (train on 4, predict the
unseen 5th, same backbone):

    simple    median 1.16x   mean 1.18x   max 1.32x
    category  median 1.12x   mean 1.21x   max 1.72x
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace

from .devices import GPU

_GIB = float(1024**3)

CATEGORIES = ("matmul", "conv", "norm", "reduce", "layout", "pool", "act", "elem")
_RULES = {
    "matmul": ("mm.", "bmm.", "matmul", "addmm", "baddbmm", "sdpa", "scaled_dot"),
    "conv": ("convolution", "conv2d", "_convolution"),
    "norm": ("layer_norm", "group_norm", "batch_norm", "rms_norm"),
    "reduce": ("sum.", "mean.", "amax", "argmax", "cumsum"),
    "layout": (
        "clone", "permute", "view", "reshape", "contiguous", "expand", "unfold",
        "copy", "_to_copy", "transpose", "narrow", "slice", "as_strided",
    ),
    "pool": ("avg_pool", "max_pool", "pool2d", "adaptive"),
    "act": ("relu", "gelu", "silu", "sigmoid", "tanh", "exp.", "softmax", "clamp", "where", "neg"),
}


def categorize(rec):
    """rec: analysis["rec"]  ->  counts per category"""
    out = {c: 0 for c in CATEGORIES}
    for name, v in rec.items():
        short = name.split(".")[1] if "." in name else name
        hit = "elem"
        for c, keys in _RULES.items():
            if any(k in short for k in keys):
                hit = c
                break
        out[hit] += v["count"]
    return out


def _base(a, gpu):
    return max(a["W_GFLOP"] * 1e9 / gpu.F, a["Q_MB"] * 1e6 / gpu.BW)


def fit_simple(pairs, gpu):
    """pairs: [(analysis, T_measured_s)] -> (gpu with t, a0)"""
    xs = [float(a["n_ops"]) for a, _ in pairs]
    ys = [float(tm - _base(a, gpu)) for a, tm in pairs]
    n = len(xs)
    if n == 0:
        return gpu, 0.0
    if n == 1:
        tau = max(gpu.t, ys[0] / xs[0]) if xs[0] else gpu.t
        return replace(gpu, t=tau), 0.0
    sx, sy = sum(xs), sum(ys)
    sxx = sum(x * x for x in xs)
    sxy = sum(x * y for x, y in zip(xs, ys))
    den = n * sxx - sx * sx
    tau = (n * sxy - sx * sy) / den if den else max(gpu.t, sy / max(sx, 1))
    a0 = (sy - tau * sx) / n
    if tau <= 0:
        tau, a0 = max(gpu.t, sy / max(sx, 1)), 0.0
    return replace(gpu, t=tau), a0


def fit_category(pairs, gpu):
    """Non-negative least squares on per-category op counts.
    Uses exact `scipy.optimize.nnls` when SciPy is installed, falling back to pure-PyTorch
    FISTA-accelerated projected gradient (zero NumPy/SciPy required).
    Returns (costs dict, a0).  Requires >= 6 measured models to be meaningful."""
    rows = []
    targets = []
    for a, tm in pairs:
        cnt = categorize(a["rec"])
        rows.append([1.0] + [float(cnt[c]) for c in CATEGORIES])
        targets.append(float(tm - _base(a, gpu)))
    try:
        from scipy.optimize import nnls

        w_np, _ = nnls(rows, targets)
        vals = [float(x) for x in w_np.tolist()]
        return dict(zip(CATEGORIES, vals[1:])), vals[0]
    except Exception:
        pass

    import torch

    a_mat = torch.tensor(rows, dtype=torch.float64)
    b_vec = torch.tensor(targets, dtype=torch.float64)
    sol = torch.linalg.lstsq(a_mat, b_vec).solution
    w = torch.clamp(sol, min=0.0)
    # FISTA-accelerated projected gradient on 0.5 * ||A w - b||^2 with w >= 0
    ata = a_mat.T @ a_mat
    atb = a_mat.T @ b_vec
    lip = float(torch.linalg.norm(ata, ord=2).item())
    if lip > 0.0:
        step = 1.0 / lip
        y = w.clone()
        t_k = 1.0
        for _ in range(300):
            w_next = torch.clamp(y - step * (ata @ y - atb), min=0.0)
            t_next = 0.5 * (1.0 + (1.0 + 4.0 * t_k * t_k) ** 0.5)
            y = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            w, t_k = w_next, t_next
    vals = [float(x) for x in w.tolist()]
    return dict(zip(CATEGORIES, vals[1:])), vals[0]


def predict_s(analysis, gpu, a0=0.0):
    return _base(analysis, gpu) + a0 + analysis["n_ops"] * gpu.t


def predict_us(analysis, gpu, a0=0.0):
    return predict_s(analysis, gpu, a0) * 1e6


def predict_category(analysis, costs, a0, gpu):
    cnt = categorize(analysis["rec"])
    return _base(analysis, gpu) + a0 + sum(costs[c] * cnt[c] for c in CATEGORIES)


def _infer_apple_topology_defaults(low_name: str) -> tuple[int, float, float]:
    """Infer `(sm_count, sram_bytes, smem_per_sm_kb)` when loading minimal Apple Silicon profiles."""
    import re

    m_cores = re.search(r"(\d+)-core\s+gpu", low_name)
    explicit_cores = int(m_cores.group(1)) if m_cores else 0
    if "ultra" in low_name:
        return (explicit_cores or 80), 96e6, 32.0
    if "max" in low_name:
        return (explicit_cores or 40), 48e6, 32.0
    if "pro" in low_name:
        return (explicit_cores or 16), 24e6, 32.0
    return (explicit_cores or 10), 8e6, 32.0


def save_profile(gpu, a0, path, costs=None):
    def _require_finite(val: Any, label: str) -> float:
        if val is None or isinstance(val, bool):
            raise ValueError(f"required hardware parameter {label!r} must be a finite number, got {val!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"required hardware parameter {label!r} must be finite, got {val!r}")
        return fval

    _require_finite(gpu.F, "F")
    _require_finite(gpu.BW, "BW")
    _require_finite(gpu.t, "t")
    _require_finite(gpu.eager_tau, "tau_eager")
    _require_finite(gpu.tau_graph, "tau_graph")
    _require_finite(a0, "a0")

    d = {
        "name": gpu.name,
        "F": gpu.F,
        "F_fp32": gpu.F_fp32,
        "F_sfu": gpu.F_sfu,
        "BW": gpu.BW,
        "t": gpu.t,
        "tau_eager": gpu.eager_tau,
        "tau_graph": gpu.tau_graph,
        "vram_unit": "GiB",
        "vram_gb": gpu.vram_gb,
        "usable_vram_gb": gpu.usable_vram_gb,
        "host_bw_gbs": gpu.host_bw_gbs,
        "interconnect_bw_gbs": gpu.interconnect_bw_gbs,
        "unified_memory": gpu.unified_memory,
        "sram_bytes": gpu.sram_bytes,
        "smem_per_sm_kb": gpu.smem_per_sm_kb,
        "l2_bw_gbs": gpu.l2_bw_gbs,
        "vendor": gpu.vendor,
        "arch": gpu.arch,
        "sm_count": gpu.sm_count,
        "supports_bf16": gpu.supports_bf16,
        "supports_fp8": gpu.supports_fp8,
        "supports_fp4": gpu.supports_fp4,
        "a0": a0,
    }
    if costs:
        d["costs"] = costs
    text = json.dumps(d, indent=2, allow_nan=False)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")
    return path


def load_profile(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    name = str(d.get("name") or d.get("device_name") or d.get("device") or "Custom-Device")
    backend = str(d.get("backend") or "").lower()
    low_name = name.lower()

    if d.get("vendor"):
        vendor = str(d["vendor"])
    elif backend.startswith("mps") or "apple" in low_name:
        vendor = "apple"
    elif any(k in low_name for k in ("mi3", "mi2", "radeon", "amd", "instinct")):
        vendor = "amd"
    elif backend == "cpu" or "cpu" in low_name:
        vendor = "cpu"
    else:
        vendor = "nvidia"

    if d.get("arch"):
        arch = str(d["arch"])
    elif vendor == "apple":
        for tag in ("m4", "m3", "m2", "m1"):
            if tag in low_name:
                arch = f"apple_{tag}"
                break
        else:
            arch = "apple_mps"
    else:
        arch = "generic"

    def _finite_req(raw_val: Any, label: str) -> float:
        if raw_val is None or isinstance(raw_val, bool):
            raise ValueError(f"profile {path!r} has invalid required field {label!r}: {raw_val!r}")
        fv = float(raw_val)
        if not math.isfinite(fv):
            raise ValueError(f"profile {path!r} has non-finite required field {label!r}: {raw_val!r}")
        return fv

    if "t" not in d and "tau_eager" not in d:
        raise ValueError(f"profile {path!r} missing required timing field 't' or 'tau_eager'")
    t_explicit = _finite_req(d["t"], "t") if "t" in d else None
    tau_e_explicit = _finite_req(d["tau_eager"], "tau_eager") if "tau_eager" in d else None
    t_val = t_explicit if t_explicit is not None else float(tau_e_explicit)
    tau_e = tau_e_explicit if tau_e_explicit is not None else t_val
    tau_g = _finite_req(d["tau_graph"], "tau_graph") if "tau_graph" in d else max(0.2e-6, tau_e * 0.25)
    bw_val = _finite_req(d.get("BW"), "BW")
    f_val = _finite_req(d.get("F"), "F")
    unified = bool(d["unified_memory"]) if d.get("unified_memory") is not None else (vendor == "apple")
    host_bw = float(d["host_bw_gbs"]) if d.get("host_bw_gbs") is not None else ((bw_val / 1e9) if unified else 56.0)
    ic_bw = float(d["interconnect_bw_gbs"]) if d.get("interconnect_bw_gbs") is not None else (host_bw if unified else 0.0)

    if d.get("vram_gb") is not None and float(d["vram_gb"]) > 0.0:
        raw_vram = float(d["vram_gb"])
        vram_unit = str(d.get("vram_unit") or "").lower()
        # Legacy `measure_machine` JSONs before v1.4.1 had `vram_detected=true` without `vram_unit` and divided bytes by 1e9
        if not vram_unit and d.get("vram_detected") is True:
            vram = round(raw_vram * 1e9 / _GIB, 2)
        elif vram_unit in ("decimal_gb", "gb_1e9"):
            vram = round(raw_vram * 1e9 / _GIB, 2)
        else:
            vram = raw_vram
    else:
        vram = 80.0

    usable_raw = d.get("usable_vram_gb") if d.get("usable_vram_gb") is not None else d.get("mps_recommended_max_gb")
    usable_vram = float(usable_raw) if (usable_raw is not None and float(usable_raw) > 0.0) else None

    if vendor == "apple":
        def_cores, def_sram, def_smem_kb = _infer_apple_topology_defaults(low_name)
    else:
        def_cores, def_sram, def_smem_kb = 1, 0.0, 128.0

    sm_cnt = int(d["sm_count"]) if (d.get("sm_count") is not None and int(d["sm_count"]) > 0) else def_cores
    sram_b = float(d["sram_bytes"]) if (d.get("sram_bytes") is not None and float(d["sram_bytes"]) > 0.0) else def_sram
    smem_kb = float(d["smem_per_sm_kb"]) if (d.get("smem_per_sm_kb") is not None and float(d["smem_per_sm_kb"]) > 0.0) else def_smem_kb

    f_sfu = float(d["F_sfu"]) if d.get("F_sfu") is not None else None
    f_fp32 = float(d["F_fp32"]) if d.get("F_fp32") is not None else None
    gemm_dt = str(d.get("tensor_gemm_dtype") or "bf16").lower()

    gpu = GPU(
        name=name,
        F=f_val,
        BW=bw_val,
        t=t_val,
        F_fp32=f_fp32,
        F_sfu=f_sfu,
        tau_graph=tau_g,
        tau_eager=tau_e,
        sram_bytes=sram_b,
        sm_sram_bytes=smem_kb * 1024.0,
        smem_per_sm_kb=smem_kb,
        l2_bw_gbs=float(d["l2_bw_gbs"]) if d.get("l2_bw_gbs") is not None else None,
        arch=arch,
        sm_count=sm_cnt,
        supports_bf16=bool(d["supports_bf16"]) if d.get("supports_bf16") is not None else (gemm_dt == "bf16"),
        supports_fp8=bool(d["supports_fp8"]) if d.get("supports_fp8") is not None else (vendor == "nvidia"),
        supports_fp4=bool(d["supports_fp4"]) if d.get("supports_fp4") is not None else False,
        vendor=vendor,
        vram_gb=vram,
        usable_vram_gb=usable_vram,
        host_bw_gbs=host_bw,
        interconnect_bw_gbs=ic_bw,
        unified_memory=unified,
    )
    return gpu, float(d.get("a0", 0.0)), d.get("costs")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Inspect/validate calibrated Proofline hardware JSON profiles or run live hardware calibration."
    )
    p.add_argument("--inspect", metavar="PROFILE_JSON", default=None, help="load and validate a profile JSON and print reconstructed GPU spec")
    p.add_argument("--measure", action="store_true", help="run live hardware calibration (`measure_machine`) and optionally save via --out")
    p.add_argument("--device", default=None, help="device override for --measure (cuda | mps | cpu)")
    p.add_argument("--n", type=int, default=None, help="GEMM matrix dimension override for --measure")
    p.add_argument("--out", "-o", default=None, help="output JSON path when running --measure or re-saving --inspect")
    args = p.parse_args(argv)

    if args.inspect:
        gpu, a0, costs = load_profile(args.inspect)
        usable_str = f" (usable {gpu.usable_vram_gb:.2f} GiB)" if gpu.usable_vram_gb else ""
        print(
            f"{gpu} | vendor={gpu.vendor} arch={gpu.arch} cores/SMs={gpu.sm_count} "
            f"VRAM={gpu.vram_gb:.2f} GiB{usable_str} unified={gpu.unified_memory} a0={a0*1e3:.3f} ms"
        )
        if args.out:
            save_profile(gpu, a0, args.out, costs=costs)
        return

    if args.measure:
        from .measure_machine import main as mm_main

        fwd: list[str] = []
        if args.device is not None:
            fwd += ["--device", args.device]
        if args.n is not None:
            fwd += ["--n", str(args.n)]
        if args.out is not None:
            fwd += ["--out", args.out]
        mm_main(fwd)
        return

    p.print_help(sys.stdout)


if __name__ == "__main__":
    main()
