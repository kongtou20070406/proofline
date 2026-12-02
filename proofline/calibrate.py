"""
Back-calibration: turn the floor into a latency budget.

Two models, both fitted from (traced analysis, measured latency) pairs.

  simple      T = a0 + tau * n_ops             2 parameters  <- default
  category    T = a0 + sum_k c_k * n_k         9 parameters  <- needs more data

Why not always the category model: fitting 9 costs from 4-5 architectures
overfits.  Measured leave-one-architecture-out error (train on 4, predict the
unseen 5th, same backbone):

    simple    median 1.16x   mean 1.18x   max 1.32x
    category  median 1.12x   mean 1.21x   max 1.72x

The category model has a better median but worse tail; with 4 training points
its extra parameters buy variance, not accuracy.  Use it when you can measure
>=10 architectures.
"""
import json
from dataclasses import replace
from .devices import GPU

CATEGORIES = ("matmul","conv","norm","reduce","layout","pool","act","elem")
_RULES = {
 "matmul": ("mm.","bmm.","matmul","addmm","baddbmm","sdpa","scaled_dot"),
 "conv":   ("convolution","conv2d","_convolution"),
 "norm":   ("layer_norm","group_norm","batch_norm","rms_norm"),
 "reduce": ("sum.","mean.","amax","argmax","cumsum"),
 "layout": ("clone","permute","view","reshape","contiguous","expand","unfold",
            "copy","_to_copy","transpose","narrow","slice","as_strided"),
 "pool":   ("avg_pool","max_pool","pool2d","adaptive"),
 "act":    ("relu","gelu","silu","sigmoid","tanh","exp.","softmax","clamp","where","neg"),
}

def categorize(rec):
    """rec: analysis["rec"]  ->  counts per category"""
    out = {c: 0 for c in CATEGORIES}
    for name, v in rec.items():
        short = name.split(".")[1] if "." in name else name
        hit = "elem"
        for c, keys in _RULES.items():
            if any(k in short for k in keys):
                hit = c; break
        out[hit] += v["count"]
    return out

def _base(a, gpu):
    return max(a["W_GFLOP"]*1e9/gpu.F, a["Q_MB"]*1e6/gpu.BW)

def fit_simple(pairs, gpu):
    """pairs: [(analysis, T_measured_s)] -> (gpu with t, a0)"""
    xs = [float(a["n_ops"]) for a,_ in pairs]
    ys = [float(tm - _base(a,gpu)) for a,tm in pairs]
    n = len(xs)
    if n == 0: return gpu, 0.0
    if n == 1:
        tau = max(gpu.t, ys[0]/xs[0]) if xs[0] else gpu.t
        return replace(gpu, t=tau), 0.0
    sx,sy = sum(xs),sum(ys)
    sxx = sum(x*x for x in xs); sxy = sum(x*y for x,y in zip(xs,ys))
    den = n*sxx - sx*sx
    tau = (n*sxy - sx*sy)/den if den else max(gpu.t, sy/max(sx,1))
    a0  = (sy - tau*sx)/n
    if tau <= 0: tau, a0 = max(gpu.t, sy/max(sx,1)), 0.0
    return replace(gpu, t=tau), a0

def fit_category(pairs, gpu):
    """Non-negative least squares on per-category op counts (zero NumPy/SciPy required).
    Returns (costs dict, a0).  Requires >= 6 measured models to be meaningful."""
    import torch

    rows = []
    targets = []
    for a, tm in pairs:
        cnt = categorize(a["rec"])
        rows.append([1.0] + [float(cnt[c]) for c in CATEGORIES])
        targets.append(float(tm - _base(a, gpu)))
    a_mat = torch.tensor(rows, dtype=torch.float64)
    b_vec = torch.tensor(targets, dtype=torch.float64)
    sol = torch.linalg.lstsq(a_mat, b_vec).solution
    w = torch.clamp(sol, min=0.0)
    # Projected gradient refinement on 0.5 * ||A w - b||^2 with w >= 0
    ata = a_mat.T @ a_mat
    atb = a_mat.T @ b_vec
    lip = float(torch.linalg.norm(ata, ord=2).item())
    if lip > 0.0:
        step = 1.0 / lip
        for _ in range(250):
            w = torch.clamp(w - step * (ata @ w - atb), min=0.0)
    vals = [float(x) for x in w.tolist()]
    return dict(zip(CATEGORIES, vals[1:])), vals[0]

def predict_s(analysis, gpu, a0=0.0):
    return _base(analysis, gpu) + a0 + analysis["n_ops"]*gpu.t

def predict_us(analysis, gpu, a0=0.0):
    return predict_s(analysis, gpu, a0)*1e6

def predict_category(analysis, costs, a0, gpu):
    cnt = categorize(analysis["rec"])
    return _base(analysis,gpu) + a0 + sum(costs[c]*cnt[c] for c in CATEGORIES)

def save_profile(gpu, a0, path, costs=None):
    d = {
        "name": gpu.name,
        "F": gpu.F,
        "F_fp32": gpu.F_fp32,
        "F_sfu": gpu.F_sfu,
        "BW": gpu.BW,
        "t": gpu.t,
        "tau_eager": gpu.eager_tau,
        "tau_graph": gpu.tau_graph,
        "vram_gb": gpu.vram_gb,
        "host_bw_gbs": gpu.host_bw_gbs,
        "interconnect_bw_gbs": gpu.interconnect_bw_gbs,
        "unified_memory": gpu.unified_memory,
        "sram_bytes": gpu.sram_bytes,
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
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, indent=2)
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

    t_val = float(d.get("t") if d.get("t") is not None else d["tau_eager"])
    tau_e = float(d["tau_eager"]) if d.get("tau_eager") is not None else t_val
    tau_g = float(d["tau_graph"]) if d.get("tau_graph") is not None else max(0.2e-6, tau_e * 0.25)
    bw_val = float(d["BW"])
    unified = bool(d["unified_memory"]) if d.get("unified_memory") is not None else (vendor == "apple")
    host_bw = float(d["host_bw_gbs"]) if d.get("host_bw_gbs") is not None else ((bw_val / 1e9) if unified else 56.0)
    ic_bw = float(d["interconnect_bw_gbs"]) if d.get("interconnect_bw_gbs") is not None else (host_bw if unified else 0.0)
    vram = float(d["vram_gb"]) if (d.get("vram_gb") is not None and float(d["vram_gb"]) > 0.0) else 80.0
    f_sfu = float(d["F_sfu"]) if d.get("F_sfu") is not None else None
    f_fp32 = float(d["F_fp32"]) if d.get("F_fp32") is not None else None
    gemm_dt = str(d.get("tensor_gemm_dtype") or "bf16").lower()

    gpu = GPU(
        name=name,
        F=float(d["F"]),
        BW=bw_val,
        t=t_val,
        F_fp32=f_fp32,
        F_sfu=f_sfu,
        tau_graph=tau_g,
        tau_eager=tau_e,
        sram_bytes=float(d["sram_bytes"]) if d.get("sram_bytes") is not None else 0.0,
        l2_bw_gbs=float(d["l2_bw_gbs"]) if d.get("l2_bw_gbs") is not None else None,
        arch=arch,
        sm_count=int(d.get("sm_count") or 1),
        supports_bf16=bool(d["supports_bf16"]) if d.get("supports_bf16") is not None else (gemm_dt == "bf16"),
        supports_fp8=bool(d["supports_fp8"]) if d.get("supports_fp8") is not None else (vendor == "nvidia"),
        supports_fp4=bool(d["supports_fp4"]) if d.get("supports_fp4") is not None else False,
        vendor=vendor,
        vram_gb=vram,
        host_bw_gbs=host_bw,
        interconnect_bw_gbs=ic_bw,
        unified_memory=unified,
    )
    return gpu, float(d.get("a0", 0.0)), d.get("costs")
