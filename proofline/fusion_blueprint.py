"""
fusion_blueprint -- Zero-GPU Roofline-guided Kernel Fusion Partitioner & Blueprint Generator.

Synthesizes heuristic multi-kernel GPU execution blueprints from traceable PyTorch `nn.Module`
graphs on zero-VRAM `meta` tensors, combining:
  1. Convex Quotients & Tile-Graph Min-Cut Partitioning (Welder, OSDI 2023): guarantees an
     acyclic contracted kernel DAG and prefers cuts at small intermediate tensors (e.g. coarse
     downsampled tensors that fit within single-tensor L2 capacity estimates).
  2. 2D SRAM Halo-Tiled Stencil & Recurrent Loop Fusion (PolyMage ASPLOS 2015, ConvFusion,
     DeFiNES arXiv:2212.05344): computes DAG longest-path receptive-field halo expansion
     (accounting for stride and dilation) vs. per-SM SMEM opt-in limits and register pressure.
  3. Online-Softmax FlashAttention & FlashDecoding Synthesis (Dao et al., FlashAttention-2/3):
     detects unfused `Q @ K^T -> (scale/mask/bias/softcap) -> Softmax(dim=-1) -> @ V` subgraphs
     and native SDPA ops, solves `(B_r, B_c)` SRAM tiles, Split-KV wave balancing with explicit
     LSE reduction kernels for inference decode (`N_q <= 16`), and GQA head-group K/V reuse.
  4. Inference-Time Local Recomputation (Checkmate, MLSys 2020) & Pure Eval-Invariant Subgraph
     Hoisting (`Cached 2D FFT` / static filter transforms under `eval, no_grad`).
  5. PipeLink-style SM Resource Contracts (arXiv:2610.37200) + Sanitized Mermaid Flowchart +
     D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (arXiv:2610.03226).

Note: Kernel fusion schedules and register/occupancy estimates are analytical heuristics
distinct from Proofline's Z3/Lean 4 idealized-model lower-bound certificates.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import torch.nn as nn

from .autodiff_bounds import ComputeDAG, OpNode, dag_from_torch_module
from .devices import GPU, GPU_PRESETS, dtype_bytes, parse_device_spec


_RESAMPLE_UP_NAMES = (
    "upsample_bilinear2d",
    "upsample_nearest2d",
    "upsample_bicubic2d",
    "upsample_linear1d",
    "upsample_trilinear3d",
    "interpolate",
)
_POOL_NAMES = (
    "avg_pool2d",
    "max_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "avg_pool1d",
    "max_pool1d",
)
_FFT_TOKENS = ("fft", "rfft", "irfft", "ifft")
_GLOBAL_BARRIER_TOKENS = ("fft", "rfft", "irfft", "ifft", "adaptive_avg_pool", "adaptive_max_pool")
_NORM_TOKENS = ("layer_norm", "group_norm", "rms_norm", "batch_norm", "instance_norm")
_REDUCE_NAMES = {
    "sum", "mean", "amax", "amin", "prod", "var", "std", "var_mean", "std_mean",
    "norm", "linalg_vector_norm", "argmax", "argmin", "cumsum", "cumprod",
}

# Strict allowlist of pure, deterministic, side-effect-free ops safe for eval-time hoisting
# and on-the-fly recomputation. Never includes RNG / dropout / host-sync / in-place ops.
_PURE_EVAL_HOIST_OPS = {
    # Deterministic constant/grid constructors
    "ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye",
    "ones_like", "zeros_like", "full_like",
    # Pure casts, copies, padding, layout
    "to", "_to_copy", "type_as", "clone", "contiguous",
    "cat", "stack", "flip", "roll", "repeat", "repeat_interleave", "index_select",
    "constant_pad_nd", "reflection_pad1d", "reflection_pad2d", "reflection_pad3d",
    "replication_pad1d", "replication_pad2d", "replication_pad3d",
    # Pure unary / binary / ternary math
    "abs", "neg", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sqrt", "rsqrt", "reciprocal", "sin", "cos", "tan", "tanh", "sigmoid",
    "gelu", "silu", "relu", "leaky_relu", "erf", "square", "pow", "softplus",
    "clamp", "clamp_min", "clamp_max", "hardtanh",
    "add", "sub", "mul", "div", "true_divide", "floor_divide", "rsub",
    "lerp", "addcmul", "addcdiv", "maximum", "minimum", "where", "masked_fill",
    "eq", "ne", "lt", "le", "gt", "ge",
    "logical_and", "logical_or", "logical_not",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
    "conj_physical", "sgn", "polar", "angle", "atan2", "complex",
    # Pure deterministic linear / conv / FFT / reduce / norm
    "mm", "mv", "bmm", "addmm", "baddbmm", "matmul", "linear",
    "convolution", "conv1d", "conv2d", "conv3d",
    "sum", "mean", "amax", "amin", "prod", "softmax", "_softmax", "_safe_softmax", "_log_softmax",
    "native_layer_norm", "rms_norm", "linalg_vector_norm", "norm",
    "_fft_r2c", "_fft_c2r", "_fft_c2c",
    "fft_fft", "fft_ifft", "fft_rfft", "fft_irfft",
    "fft_fft2", "fft_ifft2", "fft_rfft2", "fft_irfft2",
    "fft_fftn", "fft_ifftn", "fft_rfftn", "fft_irfftn",
}
_IMPURE_OPS = {
    "rand", "randn", "rand_like", "randn_like", "randint", "randint_like", "randperm",
    "bernoulli", "normal", "uniform", "exponential", "geometric", "cauchy", "log_normal",
    "multinomial", "poisson", "dropout", "native_dropout", "_fused_dropout",
    "feature_dropout", "alpha_dropout", "_local_scalar_dense", "item",
    "nonzero", "nonzero_numpy", "empty", "empty_like", "empty_strided",
}


def _fmt_shape(shape: Sequence[int] | None) -> str:
    if not shape:
        return "[]"
    return "[" + ",".join(str(int(s)) for s in shape) + "]"


def _fmt_shape_mermaid(shape: Sequence[int] | None) -> str:
    if not shape:
        return "scalar"
    return "x".join(str(int(s)) for s in shape)


def _fmt_mb(nbytes: float) -> str:
    if not math.isfinite(nbytes) or nbytes < 0.0:
        nbytes = 0.0
    if nbytes >= 1e6:
        return f"{nbytes / 1e6:.2f} MB"
    if nbytes >= 1e3:
        return f"{nbytes / 1e3:.1f} KB"
    return f"{nbytes:.0f} B"


def _sanitize_mermaid_label(text: str) -> str:
    """Encode any label safely for Mermaid `["..."]` nodes and `|"..."|` edges while preserving Unicode."""
    s = str(text)
    s = s.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for arrow in ("-.->", "-->", "==>", "->"):
        s = s.replace(arrow, " to ")
    s = s.replace('"', "'").replace("`", "'")
    s = s.replace("|", "/").replace(";", ",").replace("#", "_")
    for ch in ("[", "]", "(", ")", "{", "}", "<", ">"):
        s = s.replace(ch, " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s or "op"


def _max_warps_per_sm(device: GPU) -> int:
    """Architecture-specific maximum resident warps/wavefronts per SM/CU."""
    arch = str(device.arch).lower()
    if arch in ("sm80", "sm90", "sm100"):
        return 64
    if arch in ("sm75", "cdna3"):
        return 32
    if arch in ("sm86", "sm89", "sm120"):
        return 48
    return 48


def _causal_valid_pairs(n_q: int, n_kv: int, alignment: str = "top_left") -> int:
    """Exact number of unmasked (i, j) pairs under causal masking (`top_left` for PyTorch SDPA, `bottom_right` for FA 2.1+)."""
    if n_q <= 0 or n_kv <= 0:
        return 0
    m = min(int(n_q), int(n_kv))
    if alignment == "bottom_right":
        return m * (m + 1) // 2 + max(0, int(n_kv) - int(n_q)) * int(n_q)
    return m * (m + 1) // 2 + max(0, int(n_q) - int(n_kv)) * int(n_kv)


def _ensure_all_finite(obj: Any) -> Any:
    """Recursively verify/normalize all floats in the blueprint dict are strictly finite."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite numeric value in blueprint output: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_all_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_all_finite(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_ensure_all_finite(v) for v in obj)
    return obj


def _validate_device_and_params(
    device: GPU,
    dtype: str,
    max_regs_per_thread: Any,
    max_halo_overhead_pct: Any,
    max_halo_radius: Any,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Validate blueprint configuration & hardware metrics; raise ValueError on invalid inputs."""
    if isinstance(max_regs_per_thread, bool) or not isinstance(max_regs_per_thread, int) or max_regs_per_thread <= 0:
        raise ValueError(f"max_regs_per_thread must be a positive integer, got {max_regs_per_thread!r}")
    if (
        isinstance(max_halo_overhead_pct, bool)
        or not isinstance(max_halo_overhead_pct, (int, float))
        or not math.isfinite(float(max_halo_overhead_pct))
        or float(max_halo_overhead_pct) < 0.0
    ):
        raise ValueError(f"max_halo_overhead_pct must be a finite number >= 0, got {max_halo_overhead_pct!r}")
    if max_halo_radius is not None:
        if isinstance(max_halo_radius, bool) or not isinstance(max_halo_radius, int) or max_halo_radius < 0:
            raise ValueError(f"max_halo_radius must be an integer >= 0, got {max_halo_radius!r}")

    b_elem = float(dtype_bytes(dtype))
    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    l2_b = float(device.l2_bytes)
    smem_kb = float(device.smem_per_sm_kb)
    regfile_kb = float(device.regfile_per_sm_kb)
    sm_count = int(device.sm_count)

    for label, val in (
        ("dtype_bytes", b_elem),
        ("peak_flops(dtype)", f_tc),
        ("peak_flops(fp32)", f_alu),
        ("sfu_flops", f_sfu),
        ("BW", bw),
        ("smem_per_sm_kb", smem_kb),
        ("regfile_per_sm_kb", regfile_kb),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and > 0)")
    for label, val in (("tau_graph", tau_g), ("eager_tau", tau_e), ("l2_bytes", l2_b)):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid device metric {label}={val!r} on device {device.name!r} (must be finite and >= 0)")
    if sm_count <= 0:
        raise ValueError(f"Invalid device sm_count={sm_count!r} on device {device.name!r} (must be > 0)")

    return b_elem, f_tc, f_alu, f_sfu, bw, tau_g, tau_e, l2_b, smem_kb


@dataclass
class KernelContract:
    """PipeLink-inspired per-kernel SM resource, tile, and dataflow contract."""

    kernel_id: str
    title: str
    backend: str  # "cublas" | "triton_sram_2d_tile" | "flash_attention" | "triton_global_fft" | "triton_global_barrier" | "triton_fused"
    op_ids: list[int]
    op_names: list[str]
    inputs: list[str]
    outputs: list[str]
    on_the_fly_recompute: list[str] = field(default_factory=list)
    tile_config: dict[str, Any] = field(default_factory=dict)
    est_smem_kb: float = 0.0
    smem_limit_kb: float = 128.0
    est_regs_per_thread: int = 32
    est_occupancy_pct: float = 50.0
    register_spill_risk: str = "low"  # "low" | "medium" | "high"
    infeasible: bool = False
    hbm_bytes_unfused: float = 0.0
    hbm_bytes_fused: float = 0.0
    W_GFLOP: float = 0.0
    T_unfused_us: float = 0.0
    T_fused_us: float = 0.0
    notes: list[str] = field(default_factory=list)
    fp_error_bound: dict[str, Any] = field(default_factory=dict)


def _extract_contract_reduction_len(knodes: list[OpNode]) -> int | None:
    """Extract actual reduction length `K` from traced OpNode attributes/shapes (exact axis extents, no placeholder!)."""
    for nd in knodes:
        nm = nd.name.lower()
        attrs = nd.attrs or {}
        in_shapes = attrs.get("in_shapes") or []
        if "conv" in nm:
            if attrs.get("c_in") and attrs.get("kh") and attrs.get("kw"):
                groups = max(1, int(attrs.get("groups", 1) or 1))
                c_in_g = max(1, int(attrs["c_in"]) // groups)
                k_conv = c_in_g * int(attrs["kh"]) * int(attrs["kw"])
                if k_conv > 0:
                    return k_conv
            # Fallback to weight tensor shape `(C_out, C_in/groups, kH, kW)`
            if len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and len(in_shapes[1]) >= 3:
                k_w = 1
                for dim in in_shapes[1][1:]:
                    if isinstance(dim, int) and dim > 0:
                        k_w *= dim
                    else:
                        k_w = 0
                        break
                if k_w > 0:
                    return k_w
        if any(tok in nm for tok in ("addmm", "mm", "bmm", "matmul", "linear")):
            k_attr = attrs.get("k")
            if isinstance(k_attr, int) and k_attr > 0:
                return int(k_attr)
            if "addmm" in nm and len(in_shapes) >= 2 and isinstance(in_shapes[1], (list, tuple)) and in_shapes[1]:
                if isinstance(in_shapes[1][-1], int) and in_shapes[1][-1] > 0:
                    return int(in_shapes[1][-1])
            elif in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                if isinstance(in_shapes[0][-1], int) and in_shapes[0][-1] > 0:
                    return int(in_shapes[0][-1])
        if "softmax" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                sm_ax = int(attrs.get("softmax_axis", -1))
                norm_ax = sm_ax if sm_ax >= 0 else len(sh0) + sm_ax
                if 0 <= norm_ax < len(sh0) and isinstance(sh0[norm_ax], int) and sh0[norm_ax] > 0:
                    return int(sh0[norm_ax])
        if "layer_norm" in nm or "rms_norm" in nm:
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                nsh_len = max(1, int(attrs.get("normalized_shape_len", 1)))
                if nsh_len <= len(sh0):
                    prod_k = 1
                    for d in sh0[-nsh_len:]:
                        if isinstance(d, int) and d > 0:
                            prod_k *= int(d)
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
        if nm in _REDUCE_NAMES or nd.kind == "reduce":
            if in_shapes and isinstance(in_shapes[0], (list, tuple)) and in_shapes[0]:
                sh0 = in_shapes[0]
                r_dims = attrs.get("reduce_dims")
                if r_dims is None or len(r_dims) == 0:
                    axes = list(range(len(sh0)))
                else:
                    axes = sorted({
                        (int(d) if int(d) >= 0 else len(sh0) + int(d))
                        for d in r_dims
                        if isinstance(d, int)
                    })
                    axes = [ax for ax in axes if 0 <= ax < len(sh0)]
                if axes:
                    prod_k = 1
                    for ax in axes:
                        if isinstance(sh0[ax], int) and sh0[ax] > 0:
                            prod_k *= int(sh0[ax])
                        else:
                            prod_k = 0
                            break
                    if prod_k > 0:
                        return prod_k
    return None


def _attach_contract_fp_bound(
    kc: KernelContract,
    dtype: str,
    arch: str,
    *,
    knodes: list[OpNode] | None = None,
) -> None:
    """Attach TensorLean Section 4.4 inductive FP round-off bound summary using real contract dimensions & op semantics."""
    from .ptx_verify import _CANON_DTYPE, _FP_FORMAT_PARAMS, infer_fp_error_bound

    ops_low = [str(o).lower() for o in kc.op_names]
    tc = kc.tile_config or {}
    backend = str(kc.backend).lower()
    title_low = str(kc.title).lower()

    def _unavailable(reason: str) -> None:
        kc.fp_error_bound = {
            "status": "unavailable",
            "reason": reason,
            "dtype": str(dtype),
        }

    dt_key = str(dtype).lower().strip()
    if dt_key not in _CANON_DTYPE:
        _unavailable(f"unrecognized or non-FP dtype {dtype!r}")
        return
    safe_dt = _CANON_DTYPE[dt_key]

    head_dim: int | None = None
    approx_exp = False
    score_scale: float | None = None
    op_dag_override: list[dict[str, Any]] | None = None
    kind_override_label: str | None = None

    if backend == "flash_attention":
        raw_dqk = tc.get("d_qk")
        raw_nkv = tc.get("n_kv")
        if not isinstance(raw_dqk, int) or raw_dqk <= 0 or not isinstance(raw_nkv, int) or raw_nkv <= 0:
            _unavailable("flash_attention contract lacks positive d_qk and n_kv dimensions")
            return
        if tc.get("softcap") is not None or float(tc.get("dropout_p", 0.0) or 0.0) > 0.0 or tc.get("score_ops"):
            _unavailable("flash_attention contract uses softcap/dropout/custom score modifiers not covered by standard SDPA template")
            return
        head_dim = int(raw_dqk)
        full_nkv = int(raw_nkv)
        split_kv = max(1, int(tc.get("split_kv", 1) or 1))
        raw_scale = tc.get("scale")
        if raw_scale is not None:
            score_scale = float(raw_scale)
        approx_exp = str(arch).lower() in ("sm80", "sm86", "sm89", "sm90", "sm100", "sm120")

        if split_kv > 1:
            # FlashDecoding Split-KV kernel writes BOTH `O_part` (fp32) and `LSE` (fp32) over per-split length!
            per_split_nkv = max(1, math.ceil(full_nkv / split_kv))
            has_mask = bool(tc.get("has_attn_mask", False))
            has_causal_empty = False
            if bool(tc.get("is_causal", False)):
                align_c = str(tc.get("causal_alignment", "top_left")).lower()
                nq_c = int(tc.get("n_q", 1) or 1)
                last_split_start = (split_kv - 1) * per_split_nkv
                if align_c == "top_left":
                    has_causal_empty = last_split_start > 0
                else:
                    has_causal_empty = last_split_start > max(0, full_nkv - nq_c)
            has_empty_split = has_mask or has_causal_empty
            o_part_bnd = infer_fp_error_bound(
                "flash_attention",
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=per_split_nkv,
                head_dim=head_dim,
                input_bound=6.0,
                approx_exp=approx_exp,
                atomic_writers=1,
                score_scale=score_scale,
            )
            eff_sc = abs(score_scale) if score_scale is not None else (1.0 / math.sqrt(float(head_dim)))
            s_mag = float(head_dim) * 36.0 * eff_sc
            u_f32 = float(_FP_FORMAT_PARAMS["fp32"]["u"])
            score_trace = next((s for s in o_part_bnd.get("trace", []) if s.get("step") == "score_scale"), None)
            if score_trace and score_trace.get("atol") is not None and score_trace.get("rtol") is not None:
                ds_lse = float(score_trace["atol"]) + float(score_trace["rtol"]) * s_mag
            else:
                ds_lse = (float(head_dim) * u_f32) * s_mag
            # Arbitrary `attn_mask` OR causal masking with empty splits can mask ALL keys in a split (LSE = -inf)! (#73 #5, #83 #9)
            lse_domain_issue: str | None = None
            if has_empty_split:
                lse_lo = None
                lse_hi = None
                lse_atol = None
                lse_rtol = None
                lse_max_err = None
                lse_valid = False
                lse_domain_issue = (
                    "arbitrary attn_mask may mask all keys in a split (empty-split LSE = -inf)"
                    if has_mask
                    else "causal mask leaves one or more KV splits empty for query rows (empty-split LSE = -inf)"
                )
            else:
                # LogSumExp is 1-Lipschitz in L_inf wrt scores, plus FP32 exp/sum/log rounding
                lse_lo = -s_mag
                lse_hi = s_mag + math.log(float(per_split_nkv))
                lse_atol = ds_lse + float(per_split_nkv + (4 if approx_exp else 2)) * u_f32
                lse_rtol = 2.0 * u_f32
                lse_max_err = lse_atol + lse_rtol * max(abs(lse_lo), abs(lse_hi))
                lse_valid = bool(o_part_bnd["domain_valid"] and math.isfinite(lse_hi) and math.isfinite(lse_max_err) and lse_hi <= float(_FP_FORMAT_PARAMS["fp32"]["max_val"]))
            o_lo = o_part_bnd["lo"] if not has_empty_split else None
            o_hi = o_part_bnd["hi"] if not has_empty_split else None
            o_valid = bool(o_part_bnd["domain_valid"] and not has_empty_split)
            agg_lo = min(o_lo, lse_lo) if (o_valid and o_lo is not None and lse_valid and lse_lo is not None) else None
            agg_hi = max(o_hi, lse_hi) if (o_valid and o_hi is not None and lse_valid and lse_hi is not None) else None
            agg_atol = max(float(o_part_bnd["atol"]), lse_atol) if (o_valid and o_part_bnd["atol"] is not None and lse_valid and lse_atol is not None) else None
            agg_rtol = max(float(o_part_bnd["rtol"]), lse_rtol) if (o_valid and o_part_bnd["rtol"] is not None and lse_valid and lse_rtol is not None) else None
            agg_max_err = max(float(o_part_bnd["max_total_error"]), lse_max_err) if (o_valid and o_part_bnd["max_total_error"] is not None and lse_valid and lse_max_err is not None) else None
            kc.fp_error_bound = {
                "status": "available" if (o_valid and lse_valid) else "unavailable",
                "kind": "flash_decoding_split_kv",
                "dtype": safe_dt,
                "output_dtype": "fp32",
                "accum_dtype": "fp32",
                "reduction_len": per_split_nkv,
                "full_n_kv": full_nkv,
                "split_kv": split_kv,
                "head_dim": head_dim,
                "score_scale": eff_sc,
                "has_attn_mask": has_mask,
                "is_causal": bool(tc.get("is_causal", False)),
                "input_bound": 6.0,
                "approx_exp": approx_exp,
                "domain_valid": bool(o_valid and lse_valid),
                "may_overflow": bool(o_part_bnd["may_overflow"] or (not has_empty_split and not lse_valid)),
                "domain_issue": lse_domain_issue or o_part_bnd.get("domain_issue"),
                "lo": agg_lo,
                "hi": agg_hi,
                "atol": agg_atol,
                "rtol": agg_rtol,
                "max_total_error": agg_max_err,
                "permutation_invariant": False,
                "outputs": {
                    "O_part": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": o_lo,
                        "hi": o_hi,
                        "atol": o_part_bnd["atol"] if o_valid else None,
                        "rtol": o_part_bnd["rtol"] if o_valid else None,
                        "max_total_error": o_part_bnd["max_total_error"] if o_valid else None,
                        "domain_valid": o_valid,
                        "domain_issue": lse_domain_issue if has_empty_split else o_part_bnd.get("domain_issue"),
                    },
                    "LSE": {
                        "dtype": "fp32",
                        "reduction_len": per_split_nkv,
                        "lo": lse_lo if lse_valid else None,
                        "hi": lse_hi if lse_valid else None,
                        "atol": lse_atol if lse_valid else None,
                        "rtol": lse_rtol if lse_valid else None,
                        "max_total_error": lse_max_err if lse_valid else None,
                        "domain_valid": lse_valid,
                        "domain_issue": lse_domain_issue,
                    },
                },
            }
            return

        kind = "flash_attention"
        red_len = full_nkv
    elif "lse reduce" in title_low or "flash_decoding_lse_reduce" in ops_low:
        # FlashDecoding split-KV LSE merge outputs weighted O in [-input_bound, input_bound], NOT a [0, 1] probability!
        raw_skv = tc.get("split_kv")
        if not isinstance(raw_skv, int) or raw_skv <= 0:
            _unavailable("lse_reduce contract lacks positive split_kv count")
            return
        if bool(tc.get("has_attn_mask", False)):
            _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that may be -inf under arbitrary attn_mask")
            return
        if bool(tc.get("is_causal", False)) and raw_skv > 1:
            nkv_r = int(tc.get("n_kv", raw_skv) or raw_skv)
            per_sp_r = max(1, math.ceil(nkv_r / raw_skv))
            align_r = str(tc.get("causal_alignment", "top_left")).lower()
            nq_r = int(tc.get("n_q", 1) or 1)
            last_sp_r = (raw_skv - 1) * per_sp_r
            causal_empty_r = (last_sp_r > 0) if align_r == "top_left" else (last_sp_r > max(0, nkv_r - nq_r))
            if causal_empty_r:
                _unavailable("FlashDecoding LSE merge receives split-KV LSE inputs that are -inf on causally empty splits")
                return
        kind = "lse_reduce"
        red_len = int(raw_skv)
    elif backend == "triton_global_fft":
        _unavailable("FFT round-off is not modeled by scalar reduction templates")
        return
    elif backend == "cublas":
        # Check `addmm`/`baddbmm`: reject non-unit `alpha`/`beta` scaling, and include the `[-6, 6]` bias addend when unit! (#84 #11)
        has_addmm = False
        if knodes:
            for nd_c in knodes:
                if nd_c.name.lower() in ("addmm", "baddbmm"):
                    has_addmm = True
                    at_c = nd_c.attrs or {}
                    ka_c = at_c.get("kw_alpha")
                    kb_c = at_c.get("kw_beta")
                    if (ka_c is not None and float(ka_c) != 1.0) or (kb_c is not None and float(kb_c) != 1.0):
                        _unavailable(f"{nd_c.name} uses non-unit scaling (alpha={ka_c}, beta={kb_c}) not covered by unscaled GEMM template")
                        return
        kind = "conv2d" if any("conv" in o for o in ops_low) else "gemm"
        raw_k = tc.get("K")
        if not isinstance(raw_k, int) or raw_k <= 0:
            _unavailable(f"{kind} contract lacks exact reduction length K")
            return
        red_len = int(raw_k)
        if has_addmm and kind == "gemm":
            gemm_acc = infer_fp_error_bound(
                "gemm",
                dtype="fp32",
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=6.0,
                approx_exp=False,
                atomic_writers=1,
            )
            if not gemm_acc.get("domain_valid") or gemm_acc.get("may_overflow") or gemm_acc.get("lo") is None:
                _unavailable(f"addmm GEMM core invalid/overflow: {gemm_acc.get('domain_issue')}")
                return
            add_ops: list[dict[str, Any]] = [
                {
                    "op": "input",
                    "name": "gemm_acc",
                    "lo": float(gemm_acc["lo"]),
                    "hi": float(gemm_acc["hi"]),
                    "atol": float(gemm_acc["atol"]),
                    "rtol": float(gemm_acc["rtol"]),
                    "dtype": "fp32",
                },
                {"op": "input", "name": "bias", "lo": -6.0, "hi": 6.0, "dtype": safe_dt},
                {"op": "add", "name": "sum_out", "args": ["gemm_acc", "bias"], "dtype": "fp32"},
            ]
            if safe_dt != "fp32":
                add_ops.append({"op": "cvt", "name": "out", "args": ["sum_out"], "dtype": safe_dt})
            bnd_am = infer_fp_error_bound(
                add_ops,
                dtype=safe_dt,
                accum_dtype="fp32",
                reduction_len=red_len,
                input_bound=6.0,
                approx_exp=False,
                atomic_writers=1,
            )
            ok_am = bool(bnd_am["domain_valid"]) and not bool(bnd_am["may_overflow"])
            kc.fp_error_bound = {
                "status": "available" if ok_am else "unavailable",
                "kind": "addmm",
                "dtype": bnd_am["dtype"],
                "accum_dtype": bnd_am["accum_dtype"],
                "reduction_len": red_len,
                "head_dim": None,
                "score_scale": None,
                "input_bound": 6.0,
                "approx_exp": False,
                "domain_valid": bnd_am["domain_valid"],
                "may_overflow": bnd_am["may_overflow"],
                "domain_issue": bnd_am.get("domain_issue"),
                "lo": bnd_am["lo"],
                "hi": bnd_am["hi"],
                "atol": bnd_am["atol"],
                "rtol": bnd_am["rtol"],
                "max_total_error": bnd_am["max_total_error"],
                "permutation_invariant": bnd_am["permutation_invariant"],
            }
            return
    elif backend == "triton_sram_2d_tile":
        has_red_or_norm = any(
            ("norm" in o or "softmax" in o or o in _REDUCE_NAMES) for o in ops_low
        )
        has_conv = any("conv" in o for o in ops_low)
        has_upsample = any(any(tok in o for tok in _RESAMPLE_UP_NAMES) for o in ops_low)
        if has_red_or_norm and (has_upsample or has_conv or len(ops_low) > 1):
            _unavailable(f"mixed spatial-tile + reduction/norm contract {kc.op_names} requires composite per-op FP model")
            return
        if has_conv and len(ops_low) == 1:
            kind = "conv2d"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("conv2d tile contract lacks exact channel*kernel reduction_len")
                return
            red_len = int(raw_r)
        else:
            _unavailable(f"spatial 2D-tile contract {kc.op_names} is not covered by a single-op scalar template")
            return
    else:
        # Never fabricate a 1-FMA [-42, 42] bound for arbitrary nonlinearities, scaled ops (`x*1000`), or multi-op chains!
        if len(ops_low) != 1:
            _unavailable(f"fused multi-op contract {kc.op_names} requires per-op DAG lowering")
            return
        op0 = ops_low[0]
        nd0 = knodes[0] if (knodes and len(knodes) >= 1) else None
        s_args = list(nd0.attrs.get("scalar_args") or ()) if nd0 is not None else []
        num_scalars = [float(a) for a in s_args if isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(float(a))]

        if "layer_norm" in op0 or "rms_norm" in op0:
            kind = "layernorm"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("layernorm contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif "softmax" in op0:
            kind = "online_softmax"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("softmax contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 in ("sum", "mean", "amax", "amin"):
            kind = "reduction"
            raw_r = tc.get("reduction_len")
            if not isinstance(raw_r, int) or raw_r <= 0:
                _unavailable("reduction contract lacks exact reduction_len")
                return
            red_len = int(raw_r)
        elif op0 == "exp":
            op_dag_override = [
                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                {"op": "exp", "name": "y", "args": ["x"], "dtype": "fp32"},
                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
            ]
            kind_override_label = "exp"
            kind = "op_dag"
            red_len = 1
        elif op0 in ("mul", "add", "sub", "rsub", "div", "true_divide", "maximum", "minimum"):
            attrs0 = (nd0.attrs or {}) if nd0 is not None else {}
            rm0 = attrs0.get("rounding_mode")
            kw_alpha = attrs0.get("kw_alpha")
            n_t_in = attrs0.get("n_tensor_inputs")
            pos_sval = attrs0.get("pos_scalar_val")
            pos_sidx = attrs0.get("pos_scalar_idx")
            ct_pos = attrs0.get("const_tensor_pos")
            ct_val = attrs0.get("const_tensor_val")

            # Reject integer/floor/trunc div rounding modes and unexpected keyword modifiers! (#72 #5)
            if rm0 is not None:
                _unavailable(f"operator '{op0}' with rounding_mode={rm0!r} is not modeled by IEEE float division")
                return
            if kw_alpha is not None and op0 not in ("add", "sub", "rsub"):
                _unavailable(f"operator '{op0}' with alpha={kw_alpha!r} is not modeled")
                return
            if kw_alpha is not None and (not isinstance(kw_alpha, (int, float)) or not math.isfinite(float(kw_alpha))):
                _unavailable(f"operator '{op0}' has non-finite alpha={kw_alpha!r}")
                return
            if pos_sval is not None and not math.isfinite(float(pos_sval)):
                _unavailable(f"operator '{op0}' has non-finite scalar operand {pos_sval!r}")
                return

            dag_op = "div" if op0 == "true_divide" else ("sub" if op0 == "rsub" else (op0[:3] if op0 in ("maximum", "minimum") else op0))
            if n_t_in == 2:
                # Two-tensor op: model `alpha` explicitly (`x +/- alpha * w`) and constant 0-dim tensors accurately! (#72 #5)
                if ct_pos in (0, 1) and ct_val is not None and math.isfinite(float(ct_val)):
                    c_v = float(ct_val)
                    if ct_pos == 0:
                        if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                                {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                                {"op": dag_op, "name": "y", "args": [c_v, "ax"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                        else:
                            op_dag_override = [
                                {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                                {"op": dag_op, "name": "y", "args": [c_v, "x"], "dtype": "fp32"},
                                {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                            ]
                    else:
                        c_eff = (c_v * float(kw_alpha)) if (op0 in ("add", "sub") and kw_alpha is not None) else c_v
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": ["x", c_eff], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "mul", "name": "w_scaled", "args": ["w", float(kw_alpha)], "dtype": "fp32"},
                        {"op": dag_op, "name": "y", "args": ["x", "w_scaled"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
                else:
                    op_dag_override = [
                        {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                        {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                        {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                    ]
            elif n_t_in == 1 and pos_sval is not None:
                c_raw = float(pos_sval)
                if op0 == "rsub":
                    # `aten.rsub.Scalar(x, other, alpha=1)` computes `other - alpha * x`
                    if kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": "sub", "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "sub", "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                elif pos_sidx == 0:
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "mul", "name": "ax", "args": ["x", float(kw_alpha)], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": [c_raw, "ax"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": dag_op, "name": "y", "args": [c_raw, "x"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                else:
                    # NEVER pre-multiply `c_raw * kw_alpha` in Python FP64: model ATen cast of `c_raw` to `safe_dt` FIRST! (#84 #10)
                    if op0 in ("add", "sub") and kw_alpha is not None and float(kw_alpha) != 1.0:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": "cvt", "name": "a_cast", "args": [float(kw_alpha)], "dtype": "fp32"},
                            {"op": "mul", "name": "s_scaled", "args": ["s_cast", "a_cast"], "dtype": "fp32"},
                            {"op": dag_op, "name": "y", "args": ["x", "s_scaled"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
                    else:
                        op_dag_override = [
                            {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                            {"op": "cvt", "name": "s_cast", "args": [c_raw], "dtype": safe_dt},
                            {"op": dag_op, "name": "y", "args": ["x", "s_cast"], "dtype": "fp32"},
                            {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                        ]
            elif n_t_in is None and not num_scalars and kw_alpha is None:
                # Fallback only when OpNode lacks tensor-count metadata AND carries no scalar/alpha modifiers
                op_dag_override = [
                    {"op": "input", "name": "x", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                    {"op": "input", "name": "w", "lo": -6.0, "hi": 6.0, "dtype": safe_dt, "symbolic_input": True},
                    {"op": dag_op, "name": "y", "args": ["x", "w"], "dtype": "fp32"},
                    {"op": "cvt", "name": "out", "args": ["y"], "dtype": safe_dt},
                ]
            else:
                _unavailable(f"unresolved operand schema for '{op0}' (n_tensor_inputs={n_t_in!r})")
                return
            kind_override_label = op0
            kind = "op_dag"
            red_len = 1
        else:
            _unavailable(f"operator '{op0}' is not modeled by scalar reduction/arithmetic templates")
            return

    bnd = infer_fp_error_bound(
        op_dag_override if op_dag_override is not None else kind,
        dtype=safe_dt,
        accum_dtype="fp32",
        reduction_len=red_len,
        head_dim=head_dim,
        input_bound=6.0,
        approx_exp=approx_exp,
        atomic_writers=1,
        score_scale=score_scale,
    )
    kc.fp_error_bound = {
        "status": "available" if (bnd["domain_valid"] and not bnd["may_overflow"]) else "unavailable",
        "kind": kind_override_label or bnd["kind"],
        "dtype": bnd["dtype"],
        "accum_dtype": bnd["accum_dtype"],
        "reduction_len": bnd["reduction_len"],
        "head_dim": bnd.get("head_dim"),
        "score_scale": bnd.get("score_scale"),
        "input_bound": bnd["input_bound"],
        "approx_exp": bnd["approx_exp"],
        "domain_valid": bnd["domain_valid"],
        "may_overflow": bnd["may_overflow"],
        "domain_issue": bnd.get("domain_issue"),
        "lo": bnd["lo"],
        "hi": bnd["hi"],
        "atol": bnd["atol"],
        "rtol": bnd["rtol"],
        "max_total_error": bnd["max_total_error"],
        "permutation_invariant": bnd["permutation_invariant"],
    }
    if op_dag_override is not None:
        kc.fp_error_bound["op_dag"] = op_dag_override


# ---------------------------------------------------------------------------
# 1. Purity, Convexity & Quotient-DAG Acyclicity Helpers
# ---------------------------------------------------------------------------


def _is_pure_deterministic_op(n: OpNode) -> bool:
    nm = n.name.lower()
    if nm.endswith("_") or nm in _IMPURE_OPS:
        return False
    if n.attrs.get("is_inplace", False) or n.attrs.get("is_host_sync", False):
        return False
    return nm in _PURE_EVAL_HOIST_OPS


def _detect_eval_invariant_nodes(nodes: list[OpNode]) -> set[int]:
    """Identify pure, deterministic parameter/constant-only subgraphs hoistable once under `eval, no_grad`."""
    inv: set[int] = set()
    by_id = {n.id: n for n in nodes}
    const_gen_names = {"ones", "zeros", "full", "arange", "triu", "tril", "linspace", "eye"}
    for n in nodes:
        if not _is_pure_deterministic_op(n):
            continue
        if n.attrs.get("eval_param_only", False) and not n.attrs.get("has_external_input", False):
            inv.add(n.id)
            continue
        if not n.parents and not n.attrs.get("has_external_input", True) and n.name.lower() in const_gen_names:
            inv.add(n.id)
            continue
        if n.parents and not n.attrs.get("has_external_input", False) and all(p in inv for p in n.parents):
            inv.add(n.id)
    changed = True
    while changed:
        changed = False
        for nid in list(inv):
            nd = by_id[nid]
            if (
                not _is_pure_deterministic_op(nd)
                or nd.attrs.get("has_external_input", False)
                or any(p not in inv for p in nd.parents)
            ):
                inv.discard(nid)
                changed = True
    return inv


def _build_reachability_bitmasks(active_nodes: list[OpNode]) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Precompute exact ancestor and descendant bitmasks on `active_nodes` for O(|S|) convexity checks."""
    idx_of = {n.id: i for i, n in enumerate(active_nodes)}
    n_act = len(active_nodes)
    radj: list[list[int]] = [[] for _ in range(n_act)]
    adj: list[list[int]] = [[] for _ in range(n_act)]
    for i, nd in enumerate(active_nodes):
        for p in nd.parents:
            pi = idx_of.get(p)
            if pi is not None and pi != i:
                radj[i].append(pi)
                adj[pi].append(i)

    anc = [0] * n_act
    for i in range(n_act):
        m = 0
        for pi in radj[i]:
            m |= anc[pi] | (1 << pi)
        anc[i] = m

    desc = [0] * n_act
    for i in range(n_act - 1, -1, -1):
        m = 0
        for ci in adj[i]:
            m |= desc[ci] | (1 << ci)
        desc[i] = m

    anc_map = {active_nodes[i].id: anc[i] for i in range(n_act)}
    desc_map = {active_nodes[i].id: desc[i] for i in range(n_act)}
    return idx_of, anc_map, desc_map


def _make_convexity_checker(active_nodes: list[OpNode]) -> Callable[[Sequence[int]], bool]:
    idx_of, anc_map, desc_map = _build_reachability_bitmasks(active_nodes)

    def _is_convex(member_ids: Sequence[int]) -> bool:
        s_mask = 0
        d_mask = 0
        a_mask = 0
        for mid in member_ids:
            idx = idx_of.get(mid)
            if idx is None:
                continue
            s_mask |= 1 << idx
            d_mask |= desc_map[mid]
            a_mask |= anc_map[mid]
        return ((d_mask & a_mask) & (~s_mask)) == 0

    return _is_convex


def _quotient_toposort(
    groups: list[tuple[str, list[OpNode], dict[str, Any] | None]],
    active_nodes: list[OpNode],
) -> list[int] | None:
    """Return topological order of group indices (min-node-id tie-broken), or None if the quotient graph has a cycle."""
    n_g = len(groups)
    node_to_g: dict[int, int] = {}
    min_nid: list[int] = []
    for gi, (_gk, gnodes, _gm) in enumerate(groups):
        min_nid.append(min((nd.id for nd in gnodes), default=gi))
        for nd in gnodes:
            node_to_g[nd.id] = gi

    # Include any unplaced active nodes as temporary singletons when checking intermediate partitions
    next_g = n_g
    for nd in active_nodes:
        if nd.id not in node_to_g:
            node_to_g[nd.id] = next_g
            min_nid.append(nd.id)
            next_g += 1

    adj: list[set[int]] = [set() for _ in range(next_g)]
    indeg = [0] * next_g
    for nd in active_nodes:
        dst = node_to_g[nd.id]
        for p in nd.parents:
            src = node_to_g.get(p)
            if src is not None and src != dst and dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1

    heap: list[tuple[int, int]] = [(min_nid[g], g) for g in range(next_g) if indeg[g] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, (min_nid[v], v))

    if len(order) != next_g:
        return None
    return [g for g in order if g < n_g]


# ---------------------------------------------------------------------------
# 2. Manual Attention Detection & FlashAttention / FlashDecoding Solver
# ---------------------------------------------------------------------------


def _detect_manual_attention_groups(
    nodes: list[OpNode],
    b_elem: float,
    output_node_ids: set[int],
    is_convex: Callable[[Sequence[int]], bool],
    by_id_all: dict[int, OpNode],
) -> list[dict[str, Any]]:
    """Detect unfused `(Q @ K^T) -> [scale/mask/bias/softcap] -> Softmax(dim=-1) -> (@ V)` subgraphs safely."""
    by_id = {n.id: n for n in nodes}
    use_cnt: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_cnt:
                use_cnt[p] += 1

    claimed: set[int] = set()
    groups: list[dict[str, Any]] = []
    mid_allowed = {
        "mul", "div", "true_divide", "add", "sub", "masked_fill", "where",
        "tanh", "clamp", "hardtanh", "minimum", "maximum",
    }

    for av in reversed(nodes):
        if av.id in claimed or av.kind != "gemm" or av.name not in ("bmm", "matmul"):
            continue
        if av.requires_grad_param:
            continue
        av_in = av.attrs.get("in_shapes", ())
        if len(av_in) < 2 or len(av_in[0]) < 2 or len(av_in[1]) < 2:
            continue

        # Locate softmax parent strictly as operand 0 (P in P @ V), normalizing along the last dim,
        # without any axis-mutating view (rejects P.T @ V!), and not exported or used outside `av`.
        av_in_parents = av.attrs.get("input_parents")
        av_view_mut = av.attrs.get("operand_view_mutated") or ()
        sm = None
        if isinstance(av_in_parents, (tuple, list)) and len(av_in_parents) >= 2:
            p0 = av_in_parents[0]
            p1 = av_in_parents[1]
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if p0 is not None and p0 != p1 and (not p0_mut):
                cand = by_id.get(p0)
                if (
                    cand is not None
                    and cand.id not in claimed
                    and "softmax" in cand.name
                    and cand.attrs.get("is_last_dim", False) is True
                    and use_cnt.get(cand.id, 0) == 1
                    and cand.id not in output_node_ids
                ):
                    sm = cand
        else:
            p0_mut = bool(av_view_mut[0]) if len(av_view_mut) > 0 else False
            if not p0_mut:
                for pid in av.parents:
                    cand = by_id.get(pid)
                    if (
                        cand is not None
                        and cand.id not in claimed
                        and "softmax" in cand.name
                        and cand.attrs.get("is_last_dim", False) is True
                        and use_cnt.get(cand.id, 0) == 1
                        and cand.id not in output_node_ids
                    ):
                        sm = cand
                        break

        if sm is None or not sm.parents:
            continue
        sm_view_mut = sm.attrs.get("operand_view_mutated") or ()
        if len(sm_view_mut) > 0 and sm_view_mut[0]:
            continue

        # Walk back through optional scalar scale / causal mask / additive bias / tanh softcap
        mid_nodes: list[OpNode] = []
        has_causal_mask = False
        has_bias = False
        has_attn_mask = False
        attn_mask_bytes = 0.0
        has_softcap = False
        cur = by_id.get(sm.parents[0])
        steps = 0
        while cur is not None and cur.id not in claimed and steps < 6:
            steps += 1
            if cur.kind == "gemm" and cur.name in ("bmm", "matmul") and not cur.requires_grad_param:
                break
            if (
                cur.name in mid_allowed
                and use_cnt.get(cur.id, 0) == 1
                and cur.id not in output_node_ids
                and (not cur.requires_grad_param or cur.name in ("add", "sub"))
            ):
                # Reject runtime tensor scaling (`scores * t`) or 2-tensor min/max so dynamic operands are NEVER dropped
                if cur.name in ("mul", "div", "true_divide") and cur.attrs.get("scalar_val") is None:
                    cur = None
                    break
                if cur.name in ("minimum", "maximum") and len(cur.attrs.get("in_shapes", ())) > 1:
                    cur = None
                    break
                if cur.name in ("masked_fill", "where"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    else:
                        has_attn_mask = True
                        # Account for non-causal explicit mask tensor read bytes
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        # Also count any non-score parent tensor (e.g. computed padding or tril mask)
                        cur_in_p_m = cur.attrs.get("input_parents")
                        if cur.name == "masked_fill" and isinstance(cur_in_p_m, (tuple, list)) and cur_in_p_m:
                            score_pid = cur_in_p_m[0]
                        elif cur.name == "where" and isinstance(cur_in_p_m, (tuple, list)) and len(cur_in_p_m) >= 2:
                            w_sc = [by_id[p] for p in cur_in_p_m[1:] if p is not None and p in by_id]
                            score_pid = max(w_sc, key=lambda x: float(x.attrs.get("out_bytes", 0.0))).id if w_sc else None
                        else:
                            sp_cand = max(
                                (by_id[p] for p in cur.parents if p in by_id),
                                key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                                default=None,
                            )
                            score_pid = sp_cand.id if sp_cand is not None else None
                        for pid in cur.parents:
                            if score_pid is not None and pid == score_pid:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                if cur.name in ("add", "sub"):
                    if cur.attrs.get("is_verified_causal_mask_op", False):
                        has_causal_mask = True
                    elif len(cur.attrs.get("in_shapes", ())) >= 2:
                        has_bias = True
                        attn_mask_bytes += float(cur.attrs.get("param_bytes", 0.0))
                        for ext in cur.attrs.get("external_inputs", ()):
                            attn_mask_bytes += float(ext.get("bytes", 0.0))
                        score_parent = max(
                            (by_id[p] for p in cur.parents if p in by_id),
                            key=lambda x: float(x.attrs.get("out_bytes", 0.0)),
                            default=None,
                        )
                        for pid in cur.parents:
                            if score_parent is not None and pid == score_parent.id:
                                continue
                            if pid in by_id_all:
                                attn_mask_bytes += float(by_id_all[pid].attrs.get("out_bytes", 0.0))
                if cur.name == "tanh":
                    has_softcap = True
                mid_nodes.append(cur)
                cur_in_p = cur.attrs.get("input_parents")
                cur_vm = cur.attrs.get("operand_view_mutated") or ()
                next_cur: OpNode | None = None
                if cur.name == "masked_fill" and isinstance(cur_in_p, (tuple, list)) and cur_in_p and cur_in_p[0] in by_id:
                    next_cur = by_id[cur_in_p[0]]
                elif cur.name == "where" and isinstance(cur_in_p, (tuple, list)) and len(cur_in_p) >= 2:
                    w_cands = [by_id[p] for p in cur_in_p[1:] if p is not None and p in by_id]
                    next_cur = max(w_cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if w_cands else None
                else:
                    cands = [by_id[p] for p in cur.parents if p in by_id]
                    next_cur = max(cands, key=lambda x: float(x.attrs.get("out_bytes", 0.0))) if cands else None
                if next_cur is None:
                    cur = None
                    break
                # Reject if the score tensor underwent a non-identity axis view before `cur`
                if isinstance(cur_in_p, (tuple, list)) and cur_vm:
                    if any(
                        p_id == next_cur.id and idx_p < len(cur_vm) and cur_vm[idx_p]
                        for idx_p, p_id in enumerate(cur_in_p)
                    ):
                        cur = None
                        break
                cur = next_cur
            else:
                cur = None
                break

        if (
            cur is None
            or cur.id in claimed
            or cur.kind != "gemm"
            or cur.name not in ("bmm", "matmul")
            or use_cnt.get(cur.id, 0) != 1
            or cur.id in output_node_ids
        ):
            continue

        qk = cur
        qk_in = qk.attrs.get("in_shapes", ())
        if len(qk_in) < 2 or len(qk_in[0]) < 2 or len(qk_in[1]) < 2:
            continue
        q_sh, kt_sh = qk_in[0], qk_in[1]
        v_sh = av_in[1]
        n_q = int(q_sh[-2])
        d_qk = int(q_sh[-1])
        n_kv = int(kt_sh[-1])
        d_v = int(v_sh[-1])
        if (
            int(kt_sh[-2]) != d_qk
            or int(v_sh[-2]) != n_kv
            or int(av_in[0][-2]) != n_q
            or int(av_in[0][-1]) != n_kv
        ):
            continue

        b_heads = 1
        for dim in q_sh[:-2]:
            b_heads *= int(dim)
        batch_prod = 1
        if len(q_sh) >= 4:
            for dim in q_sh[:-3]:
                batch_prod *= int(dim)
        h_q = int(q_sh[-3]) if len(q_sh) >= 4 else b_heads
        kt_total = 1
        for dim in kt_sh[:-2]:
            kt_total *= int(dim)
        vt_total = 1
        for dim in v_sh[:-2]:
            vt_total *= int(dim)
        h_k = int(kt_sh[-3]) if len(kt_sh) >= 4 else (kt_total if len(kt_sh) >= 3 else 1)
        h_v = int(v_sh[-3]) if len(v_sh) >= 4 else (vt_total if len(v_sh) >= 3 else 1)
        h_kv = h_k if h_k == h_v else h_q
        k_heads_total = kt_total
        v_heads_total = vt_total
        kv_heads_total = kt_total if (h_k == h_v and kt_total == vt_total) else b_heads

        # GQA provenance via verified contiguous block-repeat (require K and V to agree!)
        gqa_parent_ids: list[int] = []
        qk_h_kv = qk.attrs.get("inferred_h_kv")
        av_h_kv = av.attrs.get("inferred_h_kv")
        inferred_h_kv = qk_h_kv if (qk_h_kv is not None and av_h_kv is not None and int(qk_h_kv) == int(av_h_kv)) else None
        raw_gqa_expand_ids = [
            *(qk.attrs.get("gqa_expand_node_ids") or ()),
            *(av.attrs.get("gqa_expand_node_ids") or ()),
        ]
        if inferred_h_kv is not None and 0 < int(inferred_h_kv) < h_q and (h_q % int(inferred_h_kv) == 0):
            for cand_gqa in raw_gqa_expand_ids:
                if (
                    cand_gqa in by_id
                    and cand_gqa not in claimed
                    and cand_gqa not in output_node_ids
                    and use_cnt.get(cand_gqa, 0) == 1
                    and cand_gqa not in gqa_parent_ids
                ):
                    gqa_parent_ids.append(cand_gqa)

        # Optional scalar pre-scale on Q/K (`Q * scale`)
        pre_nodes: list[OpNode] = []
        for pid in qk.parents:
            pc = by_id.get(pid)
            if (
                pc is not None
                and pc.id not in claimed
                and pc.id not in gqa_parent_ids
                and pc.id not in output_node_ids
                and pc.name in ("mul", "div", "true_divide")
                and pc.attrs.get("scalar_val") is not None
                and len(pc.attrs.get("in_shapes", ())) == 1
                and use_cnt.get(pc.id, 0) == 1
                and not pc.requires_grad_param
            ):
                pre_nodes.append(pc)

        base_member_ids = sorted({qk.id, sm.id, av.id, *(m.id for m in mid_nodes), *(p.id for p in pre_nodes)})
        member_ids = sorted({*base_member_ids, *gqa_parent_ids})
        if not is_convex(member_ids):
            # Retry without gqa_parent_ids if absorbing expand broke convexity
            if gqa_parent_ids and is_convex(base_member_ids):
                member_ids = base_member_ids
                gqa_parent_ids = []
            else:
                continue

        k_out_sh = tuple(int(s) for s in (*kt_sh[:-2], n_kv, d_qk))
        v_out_sh = tuple(int(s) for s in v_sh)
        if inferred_h_kv is not None and (gqa_parent_ids or not raw_gqa_expand_ids):
            h_kv = int(inferred_h_kv)
            h_k = h_kv
            h_v = h_kv
            k_heads_total = batch_prod * h_kv if len(q_sh) >= 4 else h_kv
            v_heads_total = k_heads_total
            kv_heads_total = k_heads_total
            if len(k_out_sh) >= 3:
                kl = list(k_out_sh)
                kl[-3] = h_kv
                k_out_sh = tuple(kl)
            if len(v_out_sh) >= 3:
                vl = list(v_out_sh)
                vl[-3] = h_kv
                v_out_sh = tuple(vl)

        # Preserve ordered score pipeline & extract exact scalar scale / softcap
        score_ops: list[str] = []
        saw_scale = False
        saw_tanh = False
        all_pre_tanh_factors: list[float] = []
        mid_pre_tanh_factors: list[float] = []
        softcap_val: float | None = None
        for pnd in sorted(pre_nodes, key=lambda x: x.id):
            sv = pnd.attrs.get("scalar_val")
            if sv is not None:
                if pnd.name == "mul":
                    all_pre_tanh_factors.append(float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_mul({float(sv):g})")
                elif pnd.name in ("div", "true_divide") and float(sv) != 0.0:
                    all_pre_tanh_factors.append(1.0 / float(sv))
                    saw_scale = True
                    score_ops.append(f"pre_div({float(sv):g})")
        for mnd in reversed(mid_nodes):
            sv = mnd.attrs.get("scalar_val")
            if mnd.name == "mul" and sv is not None:
                score_ops.append(f"mul({float(sv):g})")
                if saw_tanh:
                    softcap_val = float(sv)
                else:
                    all_pre_tanh_factors.append(float(sv))
                    mid_pre_tanh_factors.append(float(sv))
                    saw_scale = True
            elif mnd.name in ("div", "true_divide") and sv is not None and float(sv) != 0.0:
                score_ops.append(f"div({float(sv):g})")
                if not saw_tanh:
                    inv_f = 1.0 / float(sv)
                    all_pre_tanh_factors.append(inv_f)
                    mid_pre_tanh_factors.append(inv_f)
                    saw_scale = True
            elif mnd.name == "tanh":
                saw_tanh = True
                score_ops.append("tanh")
            elif mnd.name in ("masked_fill", "where"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_mask")
                else:
                    fv = mnd.attrs.get("mask_fill_val")
                    if fv is None and mnd.attrs.get("scalar_args"):
                        fv = mnd.attrs["scalar_args"][0]
                    if fv is not None:
                        br = mnd.attrs.get("mask_fill_branch")
                        if mnd.name == "where" and br:
                            score_ops.append(f"where({br}_fill={repr(fv)})")
                        else:
                            score_ops.append(f"{mnd.name}(fill={repr(fv)})")
                    else:
                        score_ops.append(mnd.name)
            elif mnd.name in ("add", "sub"):
                if mnd.attrs.get("is_verified_causal_mask_op"):
                    score_ops.append("causal_add_mask")
                elif sv is not None:
                    score_ops.append(f"{mnd.name}({float(sv):g})")
                else:
                    score_ops.append(f"{mnd.name}(bias)")
            else:
                score_ops.append(mnd.name)

        eff_scale: float = 1.0
        if saw_scale:
            rem_factors = list(all_pre_tanh_factors)
            if (
                softcap_val is not None
                and softcap_val != 0.0
                and mid_pre_tanh_factors
                and rem_factors
                and abs(mid_pre_tanh_factors[-1] * softcap_val - 1.0) < 1e-4
            ):
                # Cancel ONLY the softcap `1/C` reciprocal factor while preserving pre-scale factors!
                rem_factors.pop()
            eff_scale = float(math.prod(rem_factors)) if rem_factors else 1.0

        # Check if Q, K, V share input roots (aliased self-attention like bmm(x, x))
        q_root = qk.attrs.get("input_parents", (None, None))
        aliased_qk = bool(
            isinstance(q_root, (tuple, list))
            and len(q_root) >= 2
            and q_root[0] is not None
            and q_root[0] == q_root[1]
        )

        claimed.update(member_ids)
        score_bytes = float(b_heads * n_q * n_kv) * b_elem
        eliminated_score_hbm = float(sum(by_id[i].Q_fwd for i in member_ids)) - float(
            (b_heads * n_q * d_qk + k_heads_total * n_kv * d_qk + v_heads_total * n_kv * d_v + b_heads * n_q * d_v) * b_elem
        )
        groups.append(
            {
                "op_ids": member_ids,
                "anchor_id": av.id,
                "batch": batch_prod,
                "b_heads": b_heads,
                "kv_heads_total": kv_heads_total,
                "k_heads_total": k_heads_total,
                "v_heads_total": v_heads_total,
                "h_q": h_q,
                "h_k": h_k,
                "h_v": h_v,
                "h_kv": h_kv,
                "n_q": n_q,
                "n_kv": n_kv,
                "d_qk": d_qk,
                "d_v": d_v,
                "is_causal": has_causal_mask,
                "causal_alignment": "top_left",
                "has_bias": has_bias,
                "has_attn_mask": has_attn_mask,
                "attn_mask_bytes": attn_mask_bytes,
                "has_softcap": has_softcap,
                "softcap": softcap_val,
                "score_ops": score_ops,
                "dropout_p": 0.0,
                "scale": eff_scale,
                "layout": "bhsd",
                "q_shape": tuple(int(s) for s in q_sh),
                "k_shape": k_out_sh,
                "v_shape": v_out_sh,
                "out_shape": tuple(int(s) for s in (*q_sh[:-2], n_q, d_v)),
                "aliased_qk": aliased_qk,
                "score_matrix_bytes": score_bytes,
                "eliminated_hbm_bytes": max(0.0, eliminated_score_hbm),
                "source": "manual_unfused_attention",
            }
        )
    return list(reversed(groups))


def _solve_flash_attention_contracts(
    attn: dict[str, Any],
    device: GPU,
    b_elem: float,
    dtype: str,
    op_nodes: list[OpNode],
    *,
    eval_mode: bool = True,
    max_regs_per_thread: int = 128,
) -> tuple[list[KernelContract], dict[str, Any] | None]:
    """Solve FlashAttention-2/3 SRAM `(B_r, B_c)`, FlashDecoding `split_kv` (+ explicit LSE Reduce kernel),
    GQA head-group CTA packing, SMEM feasibility, and register occupancy."""
    batch_prod = max(0, int(attn["batch"]))
    b_h = max(0, int(attn["b_heads"]))
    h_q = max(0, int(attn["h_q"]))
    h_kv = max(0, int(attn["h_kv"]))
    h_k = max(0, int(attn.get("h_k", h_kv)))
    h_v = max(0, int(attn.get("h_v", h_kv)))
    kv_heads_total = max(0, int(attn.get("kv_heads_total", batch_prod * h_kv if h_kv > 0 else b_h)))
    k_heads_total = max(0, int(attn.get("k_heads_total", batch_prod * h_k if h_k > 0 else kv_heads_total)))
    v_heads_total = max(0, int(attn.get("v_heads_total", batch_prod * h_v if h_v > 0 else kv_heads_total)))
    n_q = max(0, int(attn["n_q"]))
    n_kv = max(0, int(attn["n_kv"]))
    d_qk = max(0, int(attn["d_qk"]))
    d_v = max(0, int(attn["d_v"]))
    is_causal = bool(attn.get("is_causal", False))
    causal_alignment = str(attn.get("causal_alignment", "top_left"))
    has_bias = bool(attn.get("has_bias", False))
    has_attn_mask = bool(attn.get("has_attn_mask", False))
    attn_mask_bytes = float(attn.get("attn_mask_bytes", 0.0))
    dropout_p = float(attn.get("dropout_p", 0.0))
    scale_val = attn.get("scale", None)
    softcap_val = attn.get("softcap", None)
    score_ops = list(attn.get("score_ops") or ())
    layout = str(attn.get("layout", "bhsd"))
    q_sh = attn.get("q_shape")
    k_sh = attn.get("k_shape")
    v_sh = attn.get("v_shape")
    o_sh = attn.get("out_shape")
    source = str(attn.get("source", "manual_unfused_attention"))
    # Pack symmetric GQA head groups ONLY when K and V share the exact same head count dividing h_q!
    gqa_group = max(1, h_q // h_k) if (h_q > 0 and h_k > 0 and h_k == h_v and h_q % h_k == 0) else 1
    max_warps_sm = float(_max_warps_per_sm(device))

    f_tc = float(device.peak_flops(dtype))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    l2_b = float(device.l2_bytes)
    n_sm = max(1, int(device.sm_count))

    q_shape_str = _fmt_shape(q_sh) if q_sh else _fmt_shape((batch_prod, h_q, n_q, d_qk))
    k_shape_str = _fmt_shape(k_sh) if k_sh else _fmt_shape((batch_prod, h_k, n_kv, d_qk))
    v_shape_str = _fmt_shape(v_sh) if v_sh else _fmt_shape((batch_prod, h_v, n_kv, d_v))
    o_shape_str = _fmt_shape(o_sh) if o_sh else _fmt_shape((batch_prod, h_q, n_q, d_v))
    if layout == "qkvpacked":
        attn_inputs = [f"QKV {q_shape_str}"]
    else:
        attn_inputs = [f"Q {q_shape_str}"]
        if d_qk == d_v and k_shape_str == v_shape_str:
            attn_inputs.append(f"K,V {k_shape_str}")
        else:
            attn_inputs.append(f"K {k_shape_str}")
            attn_inputs.append(f"V {v_shape_str}")
    if (has_attn_mask or has_bias) and attn_mask_bytes > 0.0:
        attn_inputs.append(f"attn_mask ({_fmt_mb(attn_mask_bytes)})")

    # Explicit zero-dimension / empty attention guard (d_qk == 0 with n_kv > 0 still runs softmax + P@V!)
    if b_h == 0 or n_q == 0 or n_kv == 0 or d_v == 0:
        o_empty_b = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
        if o_empty_b > 0.0:
            hbm_empty_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else o_empty_b
            hbm_empty_fused = (
                float(op_nodes[0].Q_fwd)
                if (source == "native_sdpa" and len(op_nodes) == 1)
                else o_empty_b
            )
            empty_t_u = round(max(hbm_empty_unfused / bw, float(max(1, len(op_nodes))) * tau_g) * 1e6, 3)
            empty_t_f = round(max(hbm_empty_fused / bw, tau_g) * 1e6, 3)
            empty_note = (
                "Empty K/V attention tensor (zero-length inner dimension): zero FLOPs; "
                f"non-empty output O ({_fmt_mb(o_empty_b)}) is still written to HBM."
            )
        else:
            hbm_empty_unfused = 0.0
            hbm_empty_fused = 0.0
            empty_t_u = round(tau_g * 1e6, 3)
            empty_t_f = empty_t_u
            empty_note = "Empty attention tensor (zero-length output dimension): zero compute and zero HBM traffic."
        empty_tile_cfg: dict[str, Any] = {
            "B_r": 0,
            "B_c": 0,
            "d_qk": d_qk,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "split_kv": 1,
            "gqa_group": gqa_group,
            "num_warps": 0,
            "num_stages": 2,
            "ctas": 0,
            "wave_efficiency": 0.0,
        }
        if layout != "bhsd":
            empty_tile_cfg["layout"] = layout
        kc_empty = KernelContract(
            kernel_id="K_attn",
            title="FlashAttention (Empty Tensor No-Op)" if o_empty_b <= 0.0 else "FlashAttention (Empty K/V Output Init)",
            backend="flash_attention",
            op_ids=list(attn["op_ids"]),
            op_names=[nd.name for nd in op_nodes] or ["sdpa"],
            inputs=attn_inputs,
            outputs=[f"O {o_shape_str}"],
            on_the_fly_recompute=[],
            tile_config=empty_tile_cfg,
            est_smem_kb=0.0,
            smem_limit_kb=float(device.smem_per_sm_kb),
            est_regs_per_thread=0,
            est_occupancy_pct=0.0,
            register_spill_risk="low",
            infeasible=False,
            hbm_bytes_unfused=hbm_empty_unfused,
            hbm_bytes_fused=hbm_empty_fused,
            W_GFLOP=0.0,
            T_unfused_us=empty_t_u,
            T_fused_us=empty_t_f,
            notes=[empty_note],
        )
        return [kc_empty], None

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_target_b = smem_limit_b * 0.85
    # Consistent 2-stage double-buffered async K/V pipeline in both SMEM accounting and tile_config/notes
    num_stages = 2

    def _fa_smem_need(br_v: int, bc_v: int) -> float:
        # SMEM: Q(Br*d_qk) + num_stages*K(Bc*d_qk) + num_stages*V(Bc*d_v) + S_tile(Br*Bc*2B) + row stats m_i,l_i(2*Br*4B)
        return (
            (br_v * d_qk + num_stages * bc_v * d_qk + num_stages * bc_v * d_v) * b_elem
            + (br_v * bc_v) * 2.0
            + (2 * br_v) * 4.0
        )

    best_br, best_bc, best_smem_b = 16, 16, 0.0
    for cap_b in (smem_target_b, smem_limit_b):
        for br in (128, 64, 32, 16):
            if br > max(16, n_q * gqa_group * 2) and (n_q * gqa_group) <= 32:
                continue
            for bc in (128, 64, 32, 16):
                need = _fa_smem_need(br, bc)
                if need <= cap_b:
                    best_br, best_bc, best_smem_b = br, bc, need
                    break
            if best_smem_b > 0.0:
                break
        if best_smem_b > 0.0:
            break

    infeasible = False
    if best_smem_b == 0.0:
        best_br, best_bc = 16, 16
        best_smem_b = _fa_smem_need(best_br, best_bc)
        if best_smem_b > smem_limit_b:
            infeasible = True

    # GQA head-group CTA packing: pack `gqa_group` Q-heads sharing 1 KV-head per CTA
    q_rows_per_kv_group = n_q * gqa_group
    q_blocks = max(1, math.ceil(q_rows_per_kv_group / float(best_br)))
    cta_kv_groups = max(1, b_h // max(1, gqa_group))
    base_ctas = cta_kv_groups * q_blocks

    # FlashDecoding Split-KV (inference decode only, when SM grid is under-subscribed)
    split_kv = 1
    is_flash_decoding = False
    if eval_mode and (not infeasible) and n_q <= 16 and base_ctas < int(0.75 * n_sm) and n_kv >= best_bc * 2:
        max_splits = max(1, n_kv // max(32, best_bc))
        want_splits = max(1, math.ceil((1.5 * n_sm) / float(max(1, base_ctas))))
        split_kv = min(max_splits, want_splits, 64)
        is_flash_decoding = split_kv > 1

    base_waves = max(1, math.ceil(base_ctas / float(n_sm)))
    base_wave_eff = float(base_ctas) / float(base_waves * n_sm)
    total_ctas = base_ctas * split_kv
    waves = max(1, math.ceil(total_ctas / float(n_sm)))
    wave_eff = float(total_ctas) / float(waves * n_sm)

    # Register pressure & architecture-aware residency occupancy (NEVER clamp 0 resident CTAs to 1!)
    threads_per_cta = 256 if best_br >= 64 else 128
    # Live FP32 O accumulator + m_i/l_i row stats + MMA fragments in registers
    est_regs = min(255, max(48, int(math.ceil((best_br * d_v * 4.0) / float(threads_per_cta * 4.0))) * 4 + 40))
    reg_file_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    max_ctas_by_reg = reg_file_words // max(1, est_regs * threads_per_cta)
    max_ctas_by_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_by_reg, max_ctas_by_smem)
    if resident_ctas <= 0:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads_per_cta // 32)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = "high" if (est_regs >= 192 or est_regs > int(max_regs_per_thread)) else ("medium" if est_regs >= 128 else "low")

    # HBM traffic before vs. after online-softmax tiling (exact independent K/V shapes & d_v)
    q_bytes = float(math.prod(int(s) for s in q_sh)) * b_elem if q_sh else float(b_h * n_q * d_qk) * b_elem
    k_bytes = float(math.prod(int(s) for s in k_sh)) * b_elem if k_sh else float(k_heads_total * n_kv * d_qk) * b_elem
    v_bytes = float(math.prod(int(s) for s in v_sh)) * b_elem if v_sh else float(v_heads_total * n_kv * d_v) * b_elem
    o_bytes = float(math.prod(int(s) for s in o_sh)) * b_elem if o_sh else float(b_h * n_q * d_v) * b_elem
    hbm_unfused = float(sum(nd.Q_fwd for nd in op_nodes)) if op_nodes else (q_bytes + k_bytes + v_bytes + o_bytes + attn_mask_bytes)

    if source == "native_sdpa" and not attn.get("absorbed_gqa"):
        # Native SDPA anchor already tracks exact deduplicated/broadcast Q, K, V, mask, and O bytes
        base_io_bytes = float(op_nodes[0].Q_fwd)
        if len(op_nodes) > 1:
            last_ob = float(op_nodes[-1].attrs.get("out_bytes", o_bytes))
            first_ob = float(op_nodes[0].attrs.get("out_bytes", o_bytes))
            base_io_bytes = max(0.0, base_io_bytes - first_ob + last_ob)
            o_bytes = last_ob
    else:
        if layout == "qkvpacked":
            in_qkv_bytes = q_bytes
        elif attn.get("aliased_qk", False):
            in_qkv_bytes = q_bytes + v_bytes
        else:
            in_qkv_bytes = q_bytes + k_bytes + v_bytes
        base_io_bytes = in_qkv_bytes + o_bytes + attn_mask_bytes

    partial_o_bytes = float(split_kv * b_h * n_q * d_v) * 4.0 if is_flash_decoding else 0.0
    lse_bytes = float(split_kv * b_h * n_q) * 4.0 if is_flash_decoding else 0.0
    scratch_bytes = partial_o_bytes + lse_bytes

    if is_flash_decoding:
        # K1 reads Q, K, V, mask and writes O_part + LSE; K2 reads O_part + LSE and writes O
        hbm_k1 = max(0.0, base_io_bytes - o_bytes) + scratch_bytes
        hbm_k2 = scratch_bytes + o_bytes
    else:
        hbm_k1 = base_io_bytes
        hbm_k2 = 0.0

    # Exact causal valid (i, j) pairs using operator alignment (`top_left` for SDPA, `bottom_right` for FA 2.1+)
    valid_pairs = _causal_valid_pairs(n_q, n_kv, alignment=causal_alignment) if is_causal else (n_q * n_kv)
    w_tc = 2.0 * float(b_h * valid_pairs * (d_qk + d_v))
    w_sm = 6.0 * float(b_h * valid_pairs) + (float(b_h * valid_pairs) if (has_attn_mask or has_bias) else 0.0)
    w_tot = w_tc + w_sm

    # Apples-to-apples Roofline + SFU + wave_eff + launch overhead model for unfused vs fused
    if source == "native_sdpa":
        t_unfused_us = max(
            (w_tc / f_tc) / max(base_wave_eff, 0.1),
            (w_sm / f_sfu) / max(base_wave_eff, 0.1),
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6
    else:
        t_unfused_us = max(
            w_tc / f_tc,
            w_sm / f_sfu,
            hbm_unfused / bw,
            float(max(1, len(op_nodes))) * tau_g,
        ) * 1e6

    t_k1_us = max(
        (w_tc / f_tc) / max(wave_eff, 0.1),
        (w_sm / f_sfu) / max(wave_eff, 0.1),
        hbm_k1 / bw,
        tau_g,
    ) * 1e6

    fused_modifiers: list[str] = []
    if is_causal:
        fused_modifiers.append("causal_mask")
    if has_bias:
        fused_modifiers.append("attn_bias")
    if has_attn_mask:
        fused_modifiers.append("attn_mask")
    if attn.get("has_softcap"):
        fused_modifiers.append("tanh_softcap")
        if softcap_val is not None:
            fused_modifiers.append(f"softcap={float(softcap_val):g}")
    if dropout_p > 0.0:
        fused_modifiers.append(f"dropout(p={dropout_p:g})")
    if scale_val is not None:
        fused_modifiers.append(f"scale={float(scale_val):g}")
    on_the_fly = ["online_softmax(m_i,l_i)", *fused_modifiers]

    notes: list[str] = []
    if infeasible:
        notes.append(
            f"INFEASIBLE: minimum tile (Br={best_br}, Bc={best_bc}) requires {best_smem_b / 1024.0:.1f} KB SMEM "
            f"(limit {device.smem_per_sm_kb:.1f} KB/SM, resident_ctas={resident_ctas}, 0.0% occupancy)."
        )
    elif hbm_unfused > hbm_k1 + hbm_k2:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs) "
            f"reduces HBM traffic by {_fmt_mb(hbm_unfused - (hbm_k1 + hbm_k2))}."
        )
    else:
        notes.append(
            f"Online-softmax SRAM tiling (Br={best_br}, Bc={best_bc}, {num_stages}-stage double-buffered K/V; FP32 O & m_i/l_i in regs)."
        )
    if is_flash_decoding:
        notes.append(
            f"FlashDecoding Split-KV={split_kv} expands grid from {base_ctas} to {total_ctas} CTAs across {n_sm} SMs "
            f"(wave fill={wave_eff * 100:.1f}%), writing {_fmt_mb(scratch_bytes)} partial O+LSE for the explicit LSE Reduce kernel."
        )
    if gqa_group >= 2:
        notes.append(
            f"GQA head-group packing (G={gqa_group}: {h_q}Q/{h_kv}KV): pack {gqa_group} Q-heads per CTA "
            f"({base_ctas} base CTAs) to load each K/V tile once from HBM."
        )
    if est_regs > int(max_regs_per_thread):
        notes.append(
            f"Register budget exceeded: est {est_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    if device.arch in ("sm90", "sm100", "sm120"):
        notes.append(
            f"{device.arch} warp specialization: {num_stages}-stage double-buffered TMA async K/V pipeline + WGMMA/TCGen05 overlap with SFU exp2."
        )

    title_mode = "FlashDecoding (Split-KV Online-Softmax)" if is_flash_decoding else "FlashAttention (Online-Softmax SRAM Tile)"
    if fused_modifiers:
        title_mode += " + " + "+".join(fused_modifiers)

    tile_cfg: dict[str, Any] = {
        "B_r": best_br,
        "B_c": best_bc,
        "d_qk": d_qk,
        "d_v": d_v,
        "n_q": n_q,
        "n_kv": n_kv,
        "split_kv": split_kv,
        "gqa_group": gqa_group,
        "num_warps": threads_per_cta // 32,
        "num_stages": num_stages,
        "base_ctas": base_ctas,
        "ctas": total_ctas,
        "wave_efficiency": round(wave_eff, 4),
        "has_attn_mask": bool(has_attn_mask),
        "is_causal": bool(is_causal),
    }
    if layout != "bhsd":
        tile_cfg["layout"] = layout
    if is_causal:
        tile_cfg["causal_alignment"] = causal_alignment
    if h_k != h_v:
        tile_cfg["h_k"] = h_k
        tile_cfg["h_v"] = h_v
        if h_k > 0 and h_q % h_k == 0:
            tile_cfg["gqa_group_k"] = h_q // h_k
        if h_v > 0 and h_q % h_v == 0:
            tile_cfg["gqa_group_v"] = h_q // h_v
    if dropout_p > 0.0:
        tile_cfg["dropout_p"] = dropout_p
    if scale_val is not None:
        tile_cfg["scale"] = float(scale_val)
    if softcap_val is not None:
        tile_cfg["softcap"] = float(softcap_val)
    if score_ops:
        tile_cfg["score_ops"] = score_ops
    if d_qk == 0:
        notes.append("Zero-width Q/K (d_qk=0): Q@K^T produces zero scores; softmax + P@V aggregation over V still executes.")

    k1_outputs = (
        [
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32 ({_fmt_mb(partial_o_bytes)})",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32 ({_fmt_mb(lse_bytes)})",
        ]
        if is_flash_decoding
        else [f"O {o_shape_str}"]
    )
    kc1 = KernelContract(
        kernel_id="K_attn",
        title=title_mode,
        backend="flash_attention",
        op_ids=list(attn["op_ids"]),
        op_names=[nd.name for nd in op_nodes] or ["sdpa"],
        inputs=attn_inputs,
        outputs=k1_outputs,
        on_the_fly_recompute=on_the_fly,
        tile_config=tile_cfg,
        est_smem_kb=round(best_smem_b / 1024.0, 2),
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=est_regs,
        est_occupancy_pct=round(est_occ, 1),
        register_spill_risk=spill_risk,
        infeasible=infeasible,
        hbm_bytes_unfused=hbm_unfused,
        hbm_bytes_fused=hbm_k1,
        W_GFLOP=round(w_tot / 1e9, 4),
        T_unfused_us=round(t_unfused_us, 3),
        T_fused_us=round(t_k1_us, 3),
        notes=notes,
    )

    if not is_flash_decoding:
        return [kc1], None

    # Explicit 2nd kernel: FlashDecoding LSE Reduce (reads partial O + LSE, writes final O)
    w_red = float(split_kv * b_h * n_q * (3 * d_v + 4))
    t_k2_us = max(w_red / f_alu, hbm_k2 / bw, tau_g) * 1e6
    red_regs = 36
    red_threads = 128
    red_ctas_reg = reg_file_words // max(1, red_regs * red_threads)
    red_occ = min(100.0, 100.0 * float(red_ctas_reg * (red_threads // 32)) / max_warps_sm) if red_ctas_reg > 0 else 0.0
    red_notes = [
        f"Log-sum-exp reduction over split_kv={split_kv} partitions: reads {_fmt_mb(scratch_bytes)} (partial O + LSE) and writes {_fmt_mb(o_bytes)} final O.",
    ]
    if red_regs > int(max_regs_per_thread):
        red_notes.append(
            f"Register budget exceeded: est {red_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
        )
    kc2 = KernelContract(
        kernel_id="K_attn_reduce",
        title="FlashDecoding LSE Reduce",
        backend="triton_fused",
        op_ids=[],
        op_names=["flash_decoding_lse_reduce"],
        inputs=[
            f"O_part {_fmt_shape((batch_prod, h_q, split_kv, n_q, d_v))} fp32",
            f"LSE {_fmt_shape((batch_prod, h_q, split_kv, n_q))} fp32",
        ],
        outputs=[f"O {o_shape_str}"],
        on_the_fly_recompute=["lse_rescale"],
        tile_config={
            "split_kv": split_kv,
            "d_v": d_v,
            "n_q": n_q,
            "n_kv": n_kv,
            "num_warps": red_threads // 32,
            "ctas": max(1, b_h * n_q),
            "has_attn_mask": bool(has_attn_mask),
            "is_causal": bool(is_causal),
            "causal_alignment": causal_alignment,
        },
        est_smem_kb=0.0,
        smem_limit_kb=float(device.smem_per_sm_kb),
        est_regs_per_thread=red_regs,
        est_occupancy_pct=round(red_occ, 1),
        register_spill_risk="high" if red_regs > int(max_regs_per_thread) else "low",
        infeasible=False,
        hbm_bytes_unfused=0.0,
        hbm_bytes_fused=hbm_k2,
        W_GFLOP=round(w_red / 1e9, 4),
        T_unfused_us=0.0,
        T_fused_us=round(t_k2_us, 3),
        notes=red_notes,
    )
    split_edge_meta = {
        "tensor_id": f"t{attn['anchor_id']}_split_kv",
        "shape": [batch_prod, h_q, split_kv, n_q, d_v],
        "bytes_MB": round(scratch_bytes / 1e6, 4),
        "l2_resident": bool(l2_b > 0.0 and scratch_bytes <= l2_b * 0.5),
        "is_skip_bypass": False,
    }
    return [kc1, kc2], split_edge_meta


# ---------------------------------------------------------------------------
# 3. General Multi-Kernel Partitioner (Min-Cut + 2D Halo SRAM + Register Guard)
# ---------------------------------------------------------------------------


def _conv_effective_radius(n: OpNode) -> tuple[int, int]:
    kh = int(n.attrs.get("kh", 1))
    kw = int(n.attrs.get("kw", 1))
    dh = int(n.attrs.get("dilation_h", 1))
    dw = int(n.attrs.get("dilation_w", 1))
    eff_kh = (kh - 1) * max(1, dh) + 1
    eff_kw = (kw - 1) * max(1, dw) + 1
    return eff_kh // 2, eff_kw // 2


def _node_role(n: OpNode) -> tuple[str, int]:
    """Return `(role, spatial_radius)` for general DAG partitioning."""
    nm = n.name.lower()
    if n.attrs.get("is_host_sync", False) or nm == "_local_scalar_dense":
        return "global_barrier", 0
    if any(tok in nm for tok in _GLOBAL_BARRIER_TOKENS) or n.kind == "linalg_decomp":
        return "global_barrier", 0
    if "batch_norm" in nm or "group_norm" in nm or "instance_norm" in nm:
        return "global_barrier", 0
    if any(tok in nm for tok in _RESAMPLE_UP_NAMES):
        in_sh = n.attrs.get("in_shapes", ())
        out_sh = n.attrs.get("out_shape", ())
        if in_sh and out_sh and len(in_sh[0]) >= 3 and len(out_sh) >= 3:
            in_area = 1
            out_area = 1
            for d in in_sh[0][2:]:
                in_area *= max(1, int(d))
            for d in out_sh[2:]:
                out_area *= max(1, int(d))
            if out_area > in_area:
                return "resample_up", 1
            if out_area < in_area:
                return "downsample_pool", 1
        return "pointwise", 0
    if any(tok in nm for tok in _POOL_NAMES):
        return "downsample_pool", 1
    if n.kind == "sdpa":
        return "sdpa_native", 0
    if n.kind == "conv":
        transposed = bool(n.attrs.get("transposed", False))
        sp_ndim = int(n.attrs.get("spatial_ndim", 2))
        if transposed:
            return "gemm_cublas", 0
        if n.attrs.get("is_pointwise_1x1", False):
            return "gemm_cublas", 0
        if sp_ndim == 2 and (
            n.attrs.get("is_depthwise", False)
            or (int(n.attrs.get("groups", 1)) > 1 and int(n.attrs.get("groups", 1)) == int(n.attrs.get("c_in", 0)))
        ):
            rh, rw = _conv_effective_radius(n)
            return "spatial_stencil", max(rh, rw)
        if sp_ndim != 2 and n.attrs.get("is_depthwise", False):
            # Depthwise Conv1d/Conv3d: do NOT misclassify as dense cuBLAS or 2D NCHW tile
            return "pointwise", 0
        kh = int(n.attrs.get("kh", 3))
        kw = int(n.attrs.get("kw", 3))
        if sp_ndim == 2 and kh == 1 and kw == 1 and int(n.attrs.get("groups", 1)) == 1:
            return "gemm_cublas", 0
        return "gemm_cublas", 0
    if n.kind == "gemm":
        return "gemm_cublas", 0
    if "softmax" in nm:
        sm_ndim = int(n.attrs.get("softmax_ndim", 0))
        sm_axis = int(n.attrs.get("softmax_axis", -1))
        # Spatial softmax over 4D H/W (or non-last axis) requires global spatial reduction
        if sm_ndim == 4 and sm_axis in (2, 3):
            return "global_barrier", 0
        return "global_barrier", 0
    if "layer_norm" in nm or "rms_norm" in nm:
        in_sh = n.attrs.get("in_shapes", ())
        nsh_len = int(n.attrs.get("normalized_shape_len", 1))
        if in_sh and len(in_sh[0]) >= 4 and nsh_len >= 2:
            return "global_barrier", 0
        return "norm", 0
    if nm in _REDUCE_NAMES or n.kind == "reduce":
        in_sh = n.attrs.get("in_shapes", ())
        r_dims = n.attrs.get("reduce_dims")
        r_ndim = int(n.attrs.get("reduce_ndim", len(in_sh[0]) if in_sh else 0))
        if r_dims is None or len(r_dims) == 0 or (r_ndim > 0 and len(r_dims) >= r_ndim):
            return "global_barrier", 0
        if 0 in r_dims:
            return "global_barrier", 0
        if r_ndim >= 3 and any(d >= 2 for d in r_dims):
            return "global_barrier", 0
        # Per-pixel channel reduction (e.g. mean(dim=1) on NCHW or mean(dim=-1) on 2D)
        return "norm", 0
    if n.kind in ("pointwise", "embedding"):
        return "pointwise", 0
    return "pointwise", 0


def _is_fft_op(n: OpNode) -> bool:
    nm = n.name.lower()
    return n.kind == "fft" or any(tok in nm for tok in _FFT_TOKENS)


def _dag_spatial_tile_extent(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    out_h: int,
    out_w: int,
) -> tuple[int, int, int, float, dict[int, int], dict[int, int], dict[int, int], dict[int, int]]:
    """Compute exact required input tile `(req_h, req_w)`, `max_halo_r`, stride-normalized `max_halo_ratio`,
    and per-node `(need_h, need_w, cum_sh, cum_sw)` along the DAG longest path inside `group_nodes`."""
    in_set = {n.id for n in group_nodes}
    ordered = sorted(group_nodes, key=lambda x: x.id)
    oh = max(1, int(out_h))
    ow = max(1, int(out_w))
    need_h: dict[int, int] = {n.id: oh for n in ordered}
    need_w: dict[int, int] = {n.id: ow for n in ordered}
    cum_sh: dict[int, int] = {n.id: 1 for n in ordered}
    cum_sw: dict[int, int] = {n.id: 1 for n in ordered}
    path_r: dict[int, int] = {n.id: 0 for n in ordered}
    max_in_h = oh
    max_in_w = ow
    max_r = 0
    max_halo_ratio = 1.0

    for nd in reversed(ordered):
        nh = need_h[nd.id]
        nw = need_w[nd.id]
        csh = cum_sh[nd.id]
        csw = cum_sw[nd.id]
        pr = path_r[nd.id]
        if roles[nd.id][0] == "spatial_stencil":
            kh = int(nd.attrs.get("kh", 3))
            kw = int(nd.attrs.get("kw", 3))
            sh = max(1, int(nd.attrs.get("stride_h", 1)))
            sw = max(1, int(nd.attrs.get("stride_w", 1)))
            dh = max(1, int(nd.attrs.get("dilation_h", 1)))
            dw = max(1, int(nd.attrs.get("dilation_w", 1)))
            eff_kh = (kh - 1) * dh + 1
            eff_kw = (kw - 1) * dw + 1
            in_h = (nh - 1) * sh + eff_kh
            in_w = (nw - 1) * sw + eff_kw
            in_sh = csh * sh
            in_sw = csw * sw
            cur_r = pr + max(eff_kh // 2, eff_kw // 2)
        else:
            in_h, in_w = nh, nw
            in_sh, in_sw = csh, csw
            cur_r = pr

        max_in_h = max(max_in_h, in_h)
        max_in_w = max(max_in_w, in_w)
        max_r = max(max_r, cur_r)
        base_area = float(max(1, oh * in_sh * ow * in_sw))
        max_halo_ratio = max(max_halo_ratio, float(in_h * in_w) / base_area)
        for pid in nd.parents:
            if pid in in_set:
                if in_h > need_h[pid]:
                    need_h[pid] = in_h
                if in_w > need_w[pid]:
                    need_w[pid] = in_w
                if in_sh > cum_sh[pid]:
                    cum_sh[pid] = in_sh
                if in_sw > cum_sw[pid]:
                    cum_sw[pid] = in_sw
                if cur_r > path_r[pid]:
                    path_r[pid] = cur_r

    return max_in_h, max_in_w, max_r, max_halo_ratio, need_h, need_w, cum_sh, cum_sw


def _solve_2d_sram_tile(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
    b_elem: float,
    max_regs_per_thread: int = 128,
) -> dict[str, Any]:
    """Solve `(tile_h, tile_w, tile_c, req_in_h, req_in_w, halo_r, w_fused_eff, est_smem_kb, est_regs, est_occ, spill_risk, infeasible, halo_overhead_pct)`."""
    has_spatial_2d = any(roles[n.id][0] in ("spatial_stencil", "resample_up") for n in group_nodes)
    # Infer output spatial dims (H, W) from sink nodes' 4D NCHW outputs (so strided convs size output tiles accurately!)
    in_set = {n.id for n in group_nodes}
    internal_parents = {pid for n in group_nodes for pid in n.parents if pid in in_set}
    sink_nodes = [n for n in group_nodes if n.id not in internal_parents] or group_nodes

    h_max, w_max, c_max = 0, 0, 0
    has_4d_nchw = False
    for n in sink_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            h_max = max(h_max, int(osh[2]))
            w_max = max(w_max, int(osh[3]))
            c_max = max(c_max, int(osh[1]))
    for n in group_nodes:
        osh = n.attrs.get("out_shape", ())
        if len(osh) == 4:
            has_4d_nchw = True
            c_max = max(c_max, int(osh[1]))
            if h_max == 0:
                h_max = max(h_max, int(osh[2]))
                w_max = max(w_max, int(osh[3]))
        for ish in n.attrs.get("in_shapes", ()):
            if len(ish) == 4:
                has_4d_nchw = True
                c_max = max(c_max, int(ish[1]))
                if h_max == 0:
                    h_max = max(h_max, int(ish[2]))
                    w_max = max(w_max, int(ish[3]))
    h_max = max(1, h_max)
    w_max = max(1, w_max)
    c_max = max(1, c_max)

    # DAG longest-path halo radius
    _, _, halo_r, _, _, _, _, _ = _dag_spatial_tile_extent(group_nodes, roles, 16, 16)

    smem_limit_b = float(device.smem_per_sm_kb) * 1024.0
    smem_target_b = smem_limit_b * 0.85
    # Active ping-pong buffers in SMEM (state + readout + stencil halo scratch)
    n_bufs = 3 if halo_r >= 2 else 2
    best_th, best_tw, best_ct, best_smem_b = 16, 16, 16, 0.0
    best_in_h, best_in_w = 16, 16
    best_halo_ratio = 1.0
    best_need_h: dict[int, int] = {}
    best_need_w: dict[int, int] = {}
    best_cum_sh: dict[int, int] = {}
    best_cum_sw: dict[int, int] = {}
    infeasible = False

    if has_spatial_2d and has_4d_nchw:
        for cap_b in (smem_target_b, smem_limit_b):
            for th, tw in ((32, 32), (32, 16), (16, 16), (16, 8), (8, 8)):
                th_e = min(h_max, th)
                tw_e = min(w_max, tw)
                req_h, req_w, _, h_ratio, nh_m, nw_m, csh_m, csw_m = _dag_spatial_tile_extent(
                    group_nodes, roles, th_e, tw_e
                )
                for ct in (64, 32, 16, 8):
                    ct_e = min(c_max, ct)
                    need = float(n_bufs * req_h * req_w * ct_e) * b_elem
                    if need <= cap_b:
                        best_th, best_tw, best_ct, best_smem_b = th_e, tw_e, ct_e, need
                        best_in_h, best_in_w = req_h, req_w
                        best_halo_ratio = h_ratio
                        best_need_h, best_need_w, best_cum_sh, best_cum_sw = nh_m, nw_m, csh_m, csw_m
                        break
                if best_smem_b > 0.0:
                    break
            if best_smem_b > 0.0:
                break
        if best_smem_b == 0.0:
            best_th, best_tw, best_ct = min(h_max, 8), min(w_max, 8), min(c_max, 8)
            best_in_h, best_in_w, _, best_halo_ratio, best_need_h, best_need_w, best_cum_sh, best_cum_sw = (
                _dag_spatial_tile_extent(group_nodes, roles, best_th, best_tw)
            )
            best_smem_b = float(n_bufs * best_in_h * best_in_w * best_ct) * b_elem
            if best_smem_b > smem_limit_b:
                infeasible = True
        halo_factor = best_halo_ratio
        # Charge repeated halo arithmetic ONLY to upstream ops whose outputs are actually recomputed in the halo!
        w_fused_eff = 0.0
        for nd in group_nodes:
            nh_v = best_need_h.get(nd.id, best_th)
            nw_v = best_need_w.get(nd.id, best_tw)
            csh_v = best_cum_sh.get(nd.id, 1)
            csw_v = best_cum_sw.get(nd.id, 1)
            nd_ratio = max(1.0, float(nh_v * nw_v) / float(max(1, best_th * csh_v * best_tw * csw_v)))
            w_fused_eff += float(nd.W_fwd) * nd_ratio
    else:
        best_th, best_tw, best_ct = 1, 1, min(256, max(1, c_max)) if has_4d_nchw else 256
        best_in_h, best_in_w = 1, 1
        best_smem_b = float(best_ct * n_bufs * 4) * b_elem
        if best_smem_b > smem_limit_b:
            infeasible = True
        halo_factor = 1.0
        w_fused_eff = float(sum(nd.W_fwd for nd in group_nodes))

    # Register pressure estimation:
    # Only claim rolled-loop O(1) register reuse when all stencils share the EXACT same weight tensor
    # (`param_root_ids`) AND form a sequential chain (not parallel branches!).
    stencil_nodes = [n for n in group_nodes if roles[n.id][0] == "spatial_stencil"]
    stencil_sigs = [
        (
            n.name,
            n.attrs.get("param_root_ids", ()),
            n.attrs.get("c_in"),
            n.attrs.get("c_out"),
            n.attrs.get("kh"),
            n.attrs.get("kw"),
            n.attrs.get("stride"),
            n.attrs.get("dilation"),
        )
        for n in stencil_nodes
    ]
    n_stencils_tot = len(stencil_nodes)
    n_unique_stencils = len(set(stencil_sigs))
    all_weight_shared = bool(
        n_stencils_tot >= 2
        and n_unique_stencils == 1
        and bool(stencil_nodes[0].attrs.get("param_root_ids"))
    )
    single_r = max(1, roles[stencil_nodes[0].id][1]) if stencil_nodes else 1
    is_sequential_chain = bool(all_weight_shared and halo_r >= n_stencils_tot * single_r)
    rolled_steps = n_stencils_tot if is_sequential_chain else 1

    eff_body_ops = (len(group_nodes) // rolled_steps + 2) if rolled_steps >= 2 else len(group_nodes)
    eff_stencils = 1 if rolled_steps >= 2 else n_stencils_tot
    n_norms = sum(1 for n in group_nodes if roles[n.id][0] == "norm")
    eff_norms = min(n_norms, 2) if rolled_steps >= 2 else n_norms
    est_regs = min(255, 24 + eff_body_ops * 5 + eff_stencils * 14 + eff_norms * 8 + halo_r * 5)

    threads = 256
    max_warps_sm = float(_max_warps_per_sm(device))
    reg_words = int(float(device.regfile_per_sm_kb) * 1024.0 / 4.0)
    max_ctas_reg = reg_words // max(1, est_regs * threads)
    max_ctas_smem = int(smem_limit_b // max(1.0, best_smem_b))
    resident_ctas = min(max_ctas_reg, max_ctas_smem)
    if resident_ctas <= 0:
        infeasible = True
        est_occ = 0.0
    else:
        active_warps = resident_ctas * (threads // 32)
        est_occ = min(100.0, 100.0 * float(active_warps) / max_warps_sm)

    spill_risk = "high" if (est_regs >= 160 or est_regs > int(max_regs_per_thread)) else ("medium" if est_regs >= 112 else "low")

    return {
        "has_spatial_2d": bool(has_spatial_2d and has_4d_nchw),
        "tile_h": best_th,
        "tile_w": best_tw,
        "tile_c": best_ct,
        "req_in_h": best_in_h,
        "req_in_w": best_in_w,
        "halo_radius": halo_r,
        "rolled_loop_steps": rolled_steps,
        "halo_compute_overhead_pct": round(max(0.0, (halo_factor - 1.0) * 100.0), 1),
        "w_fused_eff": w_fused_eff,
        "est_smem_kb": round(best_smem_b / 1024.0, 2),
        "est_regs_per_thread": est_regs,
        "est_occupancy_pct": round(est_occ, 1),
        "register_spill_risk": spill_risk,
        "infeasible": infeasible,
    }


def _find_on_the_fly_recompute(
    group_nodes: list[OpNode],
    roles: dict[int, tuple[str, int]],
    device: GPU,
) -> list[str]:
    """Identify pure, deterministic lightweight pointwise/norm ops inside a fused kernel worth recomputing vs HBM spill."""
    bw = max(1e9, float(device.BW))
    f_alu = max(1e9, float(device.peak_flops("fp32")))
    out: list[str] = []
    for n in group_nodes:
        if not _is_pure_deterministic_op(n):
            continue
        role, _r = roles[n.id]
        if role not in ("pointwise", "norm"):
            continue
        ob = float(n.attrs.get("out_bytes", 0.0))
        if ob < 64e3:
            continue
        t_remat = float(n.W_fwd) / f_alu
        t_hbm_rw = (2.0 * ob) / bw
        if t_remat < t_hbm_rw * 0.65:
            out.append(f"{n.name}#{n.id}")
    return out[:6]


def _compatible_cublas_siblings(a: OpNode, b: OpNode) -> bool:
    """Return True iff `a` and `b` are compatible horizontal cuBLAS sibling projections on the exact same input view."""
    sig_a = a.attrs.get("input_root_sig")
    sig_b = b.attrs.get("input_root_sig")
    if sig_a is None or sig_b is None or sig_a != sig_b:
        return False
    # Both must be linear or 1x1 conv projections with matching reduction/batch dimensions
    is_lin_a = bool(a.attrs.get("is_linear"))
    is_lin_b = bool(b.attrs.get("is_linear"))
    is_1x1_a = bool(a.attrs.get("is_pointwise_1x1"))
    is_1x1_b = bool(b.attrs.get("is_pointwise_1x1"))
    if is_lin_a and is_lin_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("m") == b.attrs.get("m")
            and a.attrs.get("k") == b.attrs.get("k")
        )
    if is_1x1_a and is_1x1_b:
        return (
            a.attrs.get("batch") == b.attrs.get("batch")
            and a.attrs.get("c_in") == b.attrs.get("c_in")
            and a.attrs.get("h_out") == b.attrs.get("h_out")
            and a.attrs.get("w_out") == b.attrs.get("w_out")
        )
    return False


def plan_fusion_blueprint(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    dtype: str = "bf16",
    eval_mode: bool = True,
    max_regs_per_thread: int = 128,
    max_halo_overhead_pct: float = 120.0,
    max_halo_radius: int | None = None,
    emit_tensorlean: bool = False,
) -> dict[str, Any]:
    """Generate a zero-GPU Roofline-guided Multi-Kernel Fusion Blueprint (Mermaid + SM Contracts + D2K Prompt).

    Handles:
      - Unfused & native Attention -> Online-Softmax FlashAttention / FlashDecoding (Split-KV + LSE Reduce + GQA)
      - 2D Spatial Stencil & Weight-Shared Recurrent Chains -> SRAM 2D-Tile + Longest-Path Halo + Register Guard
      - Global Barriers (2D FFT / Pool / Spatial Reduction / Norm) + Acyclic Min-Cut Edges +
        Consumer-Fused Upsampling (`Bilinear Up` pulled into downstream kernel)
      - Pure deterministic eval-mode static weight subgraphs -> `eval_cached_subgraphs` (with per-step read accounting)
      - Inference-time local `on-the-fly` recomputation
    """
    if isinstance(gpu, str):
        try:
            device, _ = parse_device_spec(gpu)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
    elif gpu is None:
        device = GPU_PRESETS["rtx5090_measured"]
    elif isinstance(gpu, GPU):
        device = gpu
    else:
        raise ValueError(f"gpu must be a GPU preset name, GPU instance, or None; got {type(gpu).__name__}")

    if not isinstance(emit_tensorlean, bool):
        raise ValueError(f"emit_tensorlean must be a bool, got {emit_tensorlean!r}")

    b_elem, f_tc, f_alu, _f_sfu, bw, tau_g, _tau_e, l2_b, _smem_kb = _validate_device_and_params(
        device, dtype, max_regs_per_thread, max_halo_overhead_pct, max_halo_radius
    )

    dag: ComputeDAG = dag_from_torch_module(
        model,
        example_input,
        dtype=dtype,
        gpu=device,
        input_requires_grad=(not eval_mode),
        eval_mode=bool(eval_mode),
    )

    # Abort cleanly on any trace error — never return partial kernels or fake speedups!
    trace_err = dag.notes.get("trace_error")
    if trace_err:
        err_str = str(trace_err)
        safe_err = _sanitize_mermaid_label(err_str[:160])
        mermaid_err = f'flowchart LR\n    ERR["Trace Error: {safe_err}"]'
        d2k_err = (
            "### L1: Trace Failed (Blueprint Aborted)\n"
            f"- Model: `{dag.name}` on `{device.name}` (`{dtype}`, eval_mode={bool(eval_mode)})\n"
            "- Status: `trace_error` — partitioning aborted; no kernel contracts or speedup estimates emitted.\n"
            f"- Error: `{err_str}`\n\n"
            "### L2: Kernel Partition & SM Resource Contracts\n"
            "- None (resolve the tracing error above before synthesizing kernels).\n\n"
            "### L3: Low-Level Guardrails & Verification Gate\n"
            "- Fix input shapes, dtypes, or unsupported ops so meta/FakeTensor tracing succeeds.\n"
        )
        return _ensure_all_finite(
            {
                "status": "trace_error",
                "phase": "forward_eval" if eval_mode else "forward_train",
                "model": dag.name,
                "device": device.name,
                "dtype": dtype,
                "eval_mode": bool(eval_mode),
                "n_ops_unfused": 0,
                "n_kernels_fused": 0,
                "n_flash_attention_kernels": 0,
                "n_sram_2d_tile_kernels": 0,
                "n_l2_resident_cut_edges": 0,
                "HBM_unfused_MB": 0.0,
                "HBM_fused_MB": 0.0,
                "HBM_reduction_x": 0.0,
                "T_unfused_est_us": 0.0,
                "T_fused_est_us": 0.0,
                "est_speedup_x": 0.0,
                "eval_cached_subgraphs": [],
                "warnings": [f"Trace error: {err_str}"],
                "trace_error": err_str,
                "kernels": [],
                "cut_edges": [],
                "mermaid": mermaid_err,
                "d2k_agent_prompt": d2k_err,
                "tensorlean_spec": None,
            }
        )

    nodes = list(dag.nodes)
    by_id = {n.id: n for n in nodes}
    roles: dict[int, tuple[str, int]] = {n.id: _node_role(n) for n in nodes}
    output_node_ids: set[int] = set(dag.notes.get("output_node_ids") or ())
    mutated_external_node_ids: set[int] = set(dag.notes.get("mutated_external_node_ids") or ())
    warnings_list: list[str] = list(dag.notes.get("warnings") or ())

    # 1. Pure deterministic eval-invariant static weight subgraph hoisting
    eval_inv_ids = _detect_eval_invariant_nodes(nodes) if eval_mode else set()
    active_nodes = [n for n in nodes if n.id not in eval_inv_ids]
    active_by_id = {n.id: n for n in active_nodes}

    # Build convexity checker on active DAG
    is_convex = _make_convexity_checker(active_nodes)

    # Precompute use counts on active nodes
    active_use_cnt: dict[int, int] = {n.id: 0 for n in active_nodes}
    for n in active_nodes:
        for p in n.parents:
            if p in active_use_cnt:
                active_use_cnt[p] += 1

    # 2. Detect unfused manual Attention subgraphs -> FlashAttention / FlashDecoding
    manual_attns = _detect_manual_attention_groups(
        active_nodes, b_elem, output_node_ids, is_convex, by_id
    )
    attn_node_to_group: dict[int, dict[str, Any]] = {}
    for ag in manual_attns:
        for oid in ag["op_ids"]:
            attn_node_to_group[oid] = ag

    # 3. Partition remaining nodes with convexity & quotient-acyclicity guards
    raw_groups: list[tuple[str, list[OpNode], dict[str, Any] | None]] = []
    emitted_attn_anchors: set[int] = set()

    cur_kind = ""
    cur_nodes: list[OpNode] = []

    def _flush() -> None:
        nonlocal cur_kind, cur_nodes
        if cur_nodes:
            raw_groups.append((cur_kind, cur_nodes, None))
            cur_kind = ""
            cur_nodes = []

    def _can_merge_into_group(target_idx: int, extra_nodes: list[OpNode]) -> bool:
        existing_nodes = raw_groups[target_idx][1]
        cand_ids = [x.id for x in existing_nodes] + [x.id for x in extra_nodes]
        if not is_convex(cand_ids):
            return False
        trial_groups = list(raw_groups)
        gk, gns, gm = trial_groups[target_idx]
        trial_groups[target_idx] = (gk, [*gns, *extra_nodes], gm)
        if cur_nodes:
            trial_groups.append((cur_kind, cur_nodes, None))
        return _quotient_toposort(trial_groups, active_nodes) is not None

    def _can_append_cur(extra_node: OpNode) -> bool:
        if not cur_nodes:
            return True
        cand_ids = [x.id for x in cur_nodes] + [extra_node.id]
        if not is_convex(cand_ids):
            return False
        trial_groups = [*raw_groups, (cur_kind, [*cur_nodes, extra_node], None)]
        return _quotient_toposort(trial_groups, active_nodes) is not None

    for n in active_nodes:
        # Handle manual unfused attention cluster (verified convex & quotient-acyclic!)
        if n.id in attn_node_to_group:
            ag = attn_node_to_group[n.id]
            if ag["anchor_id"] not in emitted_attn_anchors:
                _flush()
                cand_nodes_attn = [by_id[i] for i in ag["op_ids"]]
                trial = [*raw_groups, ("flash_attention", cand_nodes_attn, ag)]
                if _quotient_toposort(trial, active_nodes) is not None:
                    emitted_attn_anchors.add(ag["anchor_id"])
                    raw_groups.append(("flash_attention", cand_nodes_attn, ag))
                else:
                    # Reject this manual attention cluster if interacting with existing groups would form a cycle
                    for oid in ag["op_ids"]:
                        attn_node_to_group.pop(oid, None)
                    # Fall through to partition `n` ordinarily
                    role, r_rad = roles[n.id]
                    raw_groups.append(("cublas" if role == "gemm_cublas" else "triton_fused", [n], None))
            continue

        role, r_rad = roles[n.id]

        # Native SDPA -> FlashAttention / FlashDecoding contract (including GQA repeat_interleave / HF expand+reshape!)
        if role == "sdpa_native":
            _flush()
            h_q_v = int(n.attrs.get("h_q", 1))
            h_kv_v = int(n.attrs.get("h_kv", h_q_v))
            h_k_v = int(n.attrs.get("h_k", h_kv_v))
            h_v_v = int(n.attrs.get("h_v", h_kv_v))
            batch_v = int(n.attrs.get("batch", 1))
            b_heads_v = int(n.attrs.get("b_heads", 1))
            kv_tot_v = int(n.attrs.get("kv_heads_total", batch_v * h_kv_v if h_kv_v > 0 else b_heads_v))
            k_tot_v = int(n.attrs.get("k_heads_total", kv_tot_v))
            v_tot_v = int(n.attrs.get("v_heads_total", kv_tot_v))
            gqa_parent_ids: list[int] = []
            cand_inf_h_kv: int | None = None

            # Provenance from autodiff_bounds (expand+clone / repeat_interleave / verified MQA repeat)
            inf_h_kv = n.attrs.get("inferred_h_kv")
            raw_exp_ids = list(n.attrs.get("gqa_expand_node_ids") or ())
            if inf_h_kv is not None and 0 < int(inf_h_kv) < h_q_v and (h_q_v % int(inf_h_kv) == 0):
                cand_inf_h_kv = int(inf_h_kv)
                for pid in raw_exp_ids:
                    if (
                        pid in active_by_id
                        and pid not in output_node_ids
                        and active_use_cnt.get(pid, 0) == 1
                        and pid not in gqa_parent_ids
                    ):
                        gqa_parent_ids.append(pid)

            # Direct repeat_interleave fallback (strictly requires BOTH K and V to agree; NEVER fold arbitrary index_select or repeat!)
            if cand_inf_h_kv is None:
                in_ps = n.attrs.get("input_parents") or ()
                k_pid = in_ps[1] if len(in_ps) > 1 else None
                v_pid = in_ps[2] if len(in_ps) > 2 else None
                kpnd = active_by_id.get(k_pid) if k_pid is not None else None
                vpnd = active_by_id.get(v_pid) if v_pid is not None else None
                if (
                    kpnd is not None
                    and vpnd is not None
                    and "repeat_interleave" in kpnd.name
                    and "repeat_interleave" in vpnd.name
                ):
                    kp_in = kpnd.attrs.get("in_shapes", ())
                    vp_in = vpnd.attrs.get("in_shapes", ())
                    if (
                        kp_in
                        and vp_in
                        and len(kp_in[0]) >= 4
                        and len(vp_in[0]) >= 4
                        and int(kp_in[0][-3]) == int(vp_in[0][-3])
                        and 0 < int(kp_in[0][-3]) < h_q_v
                        and (h_q_v % int(kp_in[0][-3]) == 0)
                    ):
                        cand_inf_h_kv = int(kp_in[0][-3])
                        for pid_g in (k_pid, v_pid):
                            if (
                                pid_g is not None
                                and pid_g not in output_node_ids
                                and active_use_cnt.get(pid_g, 0) == 1
                                and pid_g not in gqa_parent_ids
                            ):
                                gqa_parent_ids.append(pid_g)

            # Absorb standalone GQA expand groups only when convexity + acyclicity hold
            absorbed_gqa: list[int] = []
            if gqa_parent_ids:
                cand_ids = [n.id, *gqa_parent_ids]
                if is_convex(cand_ids):
                    trial_groups = [
                        (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                        for gk, gns, gm in raw_groups
                        if any(x.id not in gqa_parent_ids for x in gns)
                    ]
                    trial_groups.append(("flash_attention", [n, *(by_id[p] for p in gqa_parent_ids)], None))
                    if _quotient_toposort(trial_groups, active_nodes) is not None:
                        raw_groups = [
                            (gk, [x for x in gns if x.id not in gqa_parent_ids], gm)
                            for gk, gns, gm in raw_groups
                            if any(x.id not in gqa_parent_ids for x in gns)
                        ]
                        absorbed_gqa = list(gqa_parent_ids)

            layout_nat = str(n.attrs.get("layout", "bhsd"))
            k_sh_nat = n.attrs.get("k_shape")
            v_sh_nat = n.attrs.get("v_shape")
            # Reconstruct pre-expand K/V shapes & head counts whenever GQA expansion is absorbed (or zero-copy)
            if cand_inf_h_kv is not None and (absorbed_gqa or not raw_exp_ids):
                h_kv_v = min(h_kv_v, cand_inf_h_kv)
                h_k_v = h_kv_v
                h_v_v = h_kv_v
                kv_tot_v = batch_v * h_kv_v if batch_v > 0 else h_kv_v
                k_tot_v = kv_tot_v
                v_tot_v = kv_tot_v
                head_ax = -2 if layout_nat == "bshd" else -3
                if k_sh_nat and len(k_sh_nat) >= abs(head_ax):
                    kl = list(k_sh_nat)
                    kl[head_ax] = h_kv_v
                    k_sh_nat = tuple(kl)
                if v_sh_nat and len(v_sh_nat) >= abs(head_ax):
                    vl = list(v_sh_nat)
                    vl[head_ax] = h_kv_v
                    v_sh_nat = tuple(vl)

            d_qk_v = int(n.attrs.get("d_qk", n.attrs.get("d_head", 64)))
            d_v_v = int(n.attrs.get("d_v", d_qk_v))
            ag_nat = {
                "op_ids": [n.id, *absorbed_gqa],
                "anchor_id": n.id,
                "batch": batch_v,
                "b_heads": b_heads_v,
                "kv_heads_total": kv_tot_v,
                "k_heads_total": k_tot_v,
                "v_heads_total": v_tot_v,
                "h_q": h_q_v,
                "h_k": h_k_v,
                "h_v": h_v_v,
                "h_kv": h_kv_v,
                "n_q": int(n.attrs.get("n_q", 0)),
                "n_kv": int(n.attrs.get("n_kv", 0)),
                "d_qk": d_qk_v,
                "d_v": d_v_v,
                "is_causal": bool(n.attrs.get("is_causal", False)),
                "causal_alignment": str(n.attrs.get("causal_alignment", "top_left")),
                "has_bias": False,
                "has_attn_mask": bool(n.attrs.get("has_attn_mask", False)),
                "attn_mask_bytes": float(n.attrs.get("attn_mask_bytes", 0.0)),
                "has_softcap": False,
                "dropout_p": float(n.attrs.get("dropout_p", 0.0)),
                "scale": n.attrs.get("scale", None),
                "layout": layout_nat,
                "q_shape": n.attrs.get("q_shape"),
                "k_shape": k_sh_nat,
                "v_shape": v_sh_nat,
                "out_shape": n.attrs.get("out_shape"),
                "absorbed_gqa": bool(absorbed_gqa or (cand_inf_h_kv is not None and not raw_exp_ids)),
                "eliminated_hbm_bytes": sum(float(by_id[p].Q_fwd) for p in absorbed_gqa),
                "source": "native_sdpa",
            }
            raw_groups.append(("flash_attention", [n, *(by_id[p] for p in absorbed_gqa)], ag_nat))
            continue

        # Heavy cuBLAS 1x1 / Linear / Dense Conv / ConvTranspose anchor
        if role == "gemm_cublas":
            # Keep coarse-grid 1x1 projection (`W_post_acc`) inside a global FFT kernel if output is small (<= 4 MB)
            if (
                cur_kind == "triton_global_fft"
                and n.attrs.get("is_pointwise_1x1", False)
                and float(n.attrs.get("out_bytes", 1e9)) <= max(4e6, l2_b * 0.1)
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
                _flush()  # Cut right after coarse projection -> Min-Cut edge
                continue
            _flush()
            # Merge consecutive compatible sibling GEMMs sharing the EXACT same input view signature
            if (
                raw_groups
                and raw_groups[-1][0] == "cublas"
                and _compatible_cublas_siblings(raw_groups[-1][1][0], n)
                and all(p not in {x.id for x in raw_groups[-1][1]} for p in n.parents)
                and _can_merge_into_group(len(raw_groups) - 1, [n])
            ):
                raw_groups[-1][1].append(n)
                continue
            raw_groups.append(("cublas", [n], None))
            continue

        # Absorb trailing layout-copy (`clone`/`contiguous`/`to`) after FlashAttention ONLY when parent does NOT escape
        # (not a model output, single active use, not an in-place external write) and keep metadata `op_ids` synchronized!
        if (
            n.name in ("clone", "contiguous", "to", "_to_copy")
            and raw_groups
            and raw_groups[-1][0] == "flash_attention"
            and n.parents
            and n.id not in mutated_external_node_ids
            and all(
                p in {x.id for x in raw_groups[-1][1]}
                and p not in output_node_ids
                and active_use_cnt.get(p, 0) == 1
                for p in n.parents
            )
            and _can_merge_into_group(len(raw_groups) - 1, [n])
        ):
            raw_groups[-1][1].append(n)
            if raw_groups[-1][2] is not None:
                raw_groups[-1][2]["op_ids"] = [x.id for x in raw_groups[-1][1]]
            continue

        # Downsample pool starts the coarse-grid / FFT block so the high-res input enters once
        if role == "downsample_pool":
            _flush()
            cur_kind = "triton_global_fft"
            cur_nodes = [n]
            continue

        # Global barrier (FFT vs global reduction / BatchNorm / GroupNorm / spatial softmax / host sync)
        if role == "global_barrier":
            is_fft = _is_fft_op(n)
            small_fft = is_fft and float(n.attrs.get("out_bytes", 0.0)) <= max(4e6, l2_b * 0.1)
            if (
                small_fft
                and cur_kind == "triton_global_fft"
                and _can_append_cur(n)
            ):
                cur_nodes.append(n)
            else:
                _flush()
                if is_fft:
                    cur_kind = "triton_global_fft"
                    cur_nodes = [n]
                    if not small_fft:
                        _flush()
                else:
                    # Non-FFT global reduction / BatchNorm / GroupNorm / host sync: isolated barrier kernel!
                    raw_groups.append(("triton_global_barrier", [n], None))
            continue

        # Resample-up (Bilinear Up): hard cut BEFORE it, then pull `resample_up` INTO downstream consumer kernel
        if role == "resample_up":
            _flush()
            cur_kind = "triton_sram_2d_tile"
            cur_nodes = [n]
            continue

        # Coarse-scale pointwise right after FFT stays inside FFT kernel until upsample or large tensor
        if cur_kind == "triton_global_fft":
            out_b = float(n.attrs.get("out_bytes", 0.0))
            if out_b <= max(4e6, l2_b * 0.1) and role in ("pointwise", "norm") and _can_append_cur(n):
                cur_nodes.append(n)
                continue
            _flush()

        cand_nodes = [*cur_nodes, n]
        tile_check = _solve_2d_sram_tile(cand_nodes, roles, device, b_elem, max_regs_per_thread=max_regs_per_thread)
        exceeds_budget = (
            len(cur_nodes) > 0
            and (
                tile_check["infeasible"]
                or tile_check["est_smem_kb"] > float(device.smem_per_sm_kb) * 0.90
                or tile_check["est_regs_per_thread"] > int(max_regs_per_thread)
                or tile_check["halo_compute_overhead_pct"] > float(max_halo_overhead_pct)
                or (max_halo_radius is not None and tile_check["halo_radius"] > int(max_halo_radius))
                or (not _can_append_cur(n))
            )
        )
        # Separate initial large-kernel DWConv (e.g. 7x7 r=3) from subsequent multi-step 3x3 recurrent tile
        cur_has_big_stencil = any(roles[x.id][1] >= 3 for x in cur_nodes)
        if cur_has_big_stencil and role == "spatial_stencil" and r_rad >= 1 and len(cur_nodes) >= 2:
            exceeds_budget = True

        if exceeds_budget:
            _flush()
            cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            cur_nodes = [n]
        else:
            if not cur_nodes:
                cur_kind = "triton_sram_2d_tile" if role in ("spatial_stencil", "resample_up") else "triton_fused"
            elif role in ("spatial_stencil", "resample_up"):
                cur_kind = "triton_sram_2d_tile"
            cur_nodes.append(n)

    _flush()

    # 4. Topologically sort emitted groups & guarantee strict quotient-DAG acyclicity!
    topo_order = _quotient_toposort(raw_groups, active_nodes)
    if topo_order is None:
        # Defensive fallback: split all non-singleton groups into singletons and re-sort
        warnings_list.append("Contracted graph cycle detected during fallback; split into acyclic single-op kernels.")
        raw_groups = [
            (
                "cublas" if roles[nd.id][0] == "gemm_cublas" else (
                    "triton_global_barrier" if roles[nd.id][0] == "global_barrier" else (
                        "triton_sram_2d_tile" if roles[nd.id][0] in ("spatial_stencil", "resample_up") else "triton_fused"
                    )
                ),
                [nd],
                None,
            )
            for nd in active_nodes
        ]
        topo_order = _quotient_toposort(raw_groups, active_nodes)
        assert topo_order is not None, "Original traced DAG must be acyclic"
    raw_groups = [raw_groups[i] for i in topo_order]

    # Map each active node to its final contract index (accounting for 2-kernel FlashDecoding expansion!)
    # First solve each raw_group to know exact contracts & contract-index mapping.
    # Notice: for a 2-kernel FlashDecoding group, incoming edges go to K_attn (first kernel),
    # and outgoing edges to downstream consumers leave from K_reduce (second kernel)!
    node_to_in_kidx: dict[int, int] = {}
    node_to_out_kidx: dict[int, int] = {}

    # Preliminary consumer lookup by raw_group index (for knowing which outputs escape each group)
    node_to_gidx: dict[int, int] = {}
    for gi, (_gk, gns, _gm) in enumerate(raw_groups):
        for nd in gns:
            node_to_gidx[nd.id] = gi

    group_consumers: dict[int, set[int]] = {n.id: set() for n in active_nodes}
    for nd in active_nodes:
        dst_g = node_to_gidx.get(nd.id)
        for pid in nd.parents:
            if pid in group_consumers and dst_g is not None and node_to_gidx.get(pid) != dst_g:
                group_consumers[pid].add(dst_g)

    # Track which eval_inv tensors are actually consumed by which kernels (and whether they contain FFT!)
    eval_inv_has_fft: dict[int, bool] = {}
    for nid in sorted(eval_inv_ids):
        nd = by_id[nid]
        eval_inv_has_fft[nid] = _is_fft_op(nd) or any(eval_inv_has_fft.get(p, False) for p in nd.parents)

    cache_consumer_edges: list[tuple[int, int]] = []  # (eval_inv_pid, contract_idx)
    seen_cache_edges: set[tuple[int, int]] = set()
    cache_read_bytes_total = 0.0

    contracts: list[KernelContract] = []
    extra_internal_cut_edges: list[dict[str, Any]] = []

    for gi, (g_kind, knodes, meta) in enumerate(raw_groups):
        base_k_idx = len(contracts)
        if g_kind == "flash_attention" and meta is not None:
            fa_kcs, split_edge = _solve_flash_attention_contracts(
                meta,
                device,
                b_elem,
                dtype,
                knodes,
                eval_mode=bool(eval_mode),
                max_regs_per_thread=int(max_regs_per_thread),
            )
            for offset, fkc in enumerate(fa_kcs):
                fkc.kernel_id = f"K{base_k_idx + offset + 1}"
                contracts.append(fkc)
            first_idx = base_k_idx
            last_idx = base_k_idx + len(fa_kcs) - 1
            for nd in knodes:
                node_to_in_kidx[nd.id] = first_idx
                node_to_out_kidx[nd.id] = last_idx
                for pid in nd.parents:
                    if pid in eval_inv_ids and (pid, first_idx) not in seen_cache_edges:
                        # On-the-fly causal FlashAttention does not read a cached triangular mask buffer
                        if meta.get("is_causal") and by_id[pid].attrs.get("is_triangular_mask", False):
                            continue
                        seen_cache_edges.add((pid, first_idx))
                        cache_consumer_edges.append((pid, first_idx))
                        cache_read_bytes_total += float(by_id[pid].attrs.get("out_bytes", 0.0))
            if split_edge is not None:
                extra_internal_cut_edges.append(
                    {
                        "src_kernel": f"K{first_idx + 1}",
                        "dst_kernel": f"K{last_idx + 1}",
                        **split_edge,
                    }
                )
            continue

        kid = f"K{base_k_idx + 1}"
        op_ids = [nd.id for nd in knodes]
        op_names = [nd.name for nd in knodes]
        in_set = set(op_ids)
        w_tot = float(sum(nd.W_fwd for nd in knodes))
        hbm_unfused = float(sum(nd.Q_fwd for nd in knodes))

        # Exact external input accounting: ALL external non-DAG inputs, ALL cross-kernel & cached parents,
        # and ALL deduplicated parameters read by this kernel.
        ext_in_bytes = 0.0
        ext_in_labels: list[str] = []
        seen_ext_keys: set[tuple[Any, ...]] = set()
        seen_parent_ids: set[int] = set()
        seen_param_roots: dict[int, float] = {}
        fallback_param_bytes = 0.0
        consumes_cached_fft = False

        for nd in knodes:
            ext_list = nd.attrs.get("external_inputs")
            if ext_list is not None:
                for ext in ext_list:
                    ek = (ext.get("root_id"), ext.get("byte_range"), ext.get("view_sig"))
                    if ek not in seen_ext_keys:
                        seen_ext_keys.add(ek)
                        ext_in_bytes += float(ext.get("bytes", 0.0))
                        idx_tag = "" if len(seen_ext_keys) == 1 else str(len(seen_ext_keys) - 1)
                        ext_in_labels.append(f"x{idx_tag} {_fmt_shape(ext.get('shape'))}")
            elif not nd.parents:
                # Fallback for synthetic OpNodes lacking `external_inputs`
                ext_in_bytes += float(nd.attrs.get("act_in_bytes", 0.0))
                act_sh = nd.attrs.get("input_act_shapes") or nd.attrs.get("in_shapes", ())
                sh0 = act_sh[0] if act_sh else ()
                ext_in_labels.append(f"x {_fmt_shape(sh0)}")

            for pid in nd.parents:
                if pid in in_set or pid in seen_parent_ids:
                    continue
                if pid in by_id:
                    seen_parent_ids.add(pid)
                    pnd = by_id[pid]
                    p_ob = float(pnd.attrs.get("out_bytes", 0.0))
                    ext_in_bytes += p_ob
                    if pid in eval_inv_ids:
                        ext_in_labels.append(f"cache:t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")
                        if (pid, base_k_idx) not in seen_cache_edges:
                            seen_cache_edges.add((pid, base_k_idx))
                            cache_consumer_edges.append((pid, base_k_idx))
                            cache_read_bytes_total += p_ob
                        if eval_inv_has_fft.get(pid, False):
                            consumes_cached_fft = True
                    else:
                        ext_in_labels.append(f"t{pid} {_fmt_shape(pnd.attrs.get('out_shape'))}")

            p_root_map = nd.attrs.get("param_root_bytes")
            if isinstance(p_root_map, dict) and p_root_map:
                for prid, pnb in p_root_map.items():
                    seen_param_roots[prid] = max(seen_param_roots.get(prid, 0.0), float(pnb))
            else:
                fallback_param_bytes += float(nd.attrs.get("param_bytes", 0.0))

        ext_in_bytes += sum(seen_param_roots.values()) + fallback_param_bytes

        # Exact external output accounting: ALL tensors consumed by another kernel, returned by the model,
        # OR written back in-place to an externally visible input/parameter/buffer storage!
        ext_out_bytes = 0.0
        ext_out_labels: list[str] = []
        last_id = op_ids[-1]
        for nd in knodes:
            is_ext_out = (
                bool(group_consumers.get(nd.id))
                or (nd.id in output_node_ids)
                or (nd.id in mutated_external_node_ids)
                or (
                    not output_node_ids
                    and not mutated_external_node_ids
                    and nd.id == last_id
                    and gi == len(raw_groups) - 1
                )
            )
            if is_ext_out:
                ob = float(nd.attrs.get("out_bytes", 0.0))
                ext_out_bytes += ob
                mut_tag = " [in-place]" if (nd.id in mutated_external_node_ids and nd.id not in output_node_ids) else ""
                ext_out_labels.append(f"t{nd.id} {_fmt_shape(nd.attrs.get('out_shape'))} ({_fmt_mb(ob)}){mut_tag}")

        if len(knodes) == 1 and knodes[0].kind in ("embedding", "scatter_atomic", "custom", "ssm_scan", "deform_conv", "spatial_mem"):
            hbm_fused = float(knodes[0].Q_fwd)
        else:
            hbm_fused = ext_in_bytes + ext_out_bytes

        for nd in knodes:
            node_to_in_kidx[nd.id] = base_k_idx
            node_to_out_kidx[nd.id] = base_k_idx

        if g_kind == "cublas":
            nd0 = knodes[0]
            if len(knodes) >= 2:
                tag_sib = "QKV" if len(knodes) == 3 else f"{len(knodes)}x Sibling"
                lbl_short = f"Fused {tag_sib} GEMM (cuBLAS)"
            else:
                if nd0.attrs.get("is_pointwise_1x1"):
                    lbl_short = "1x1 (cuBLAS)"
                elif nd0.attrs.get("transposed"):
                    lbl_short = "ConvTranspose (cuDNN/cuBLAS)"
                else:
                    lbl_short = f"{nd0.name} (cuBLAS)"
            t_u = max(w_tot / f_tc, hbm_unfused / bw, float(len(knodes)) * tau_g) * 1e6
            t_f = max(w_tot / f_tc, hbm_fused / bw, tau_g) * 1e6
            cublas_regs = 64
            cublas_notes = [
                f"Concatenate {len(knodes)} sibling projections sharing exact input view into one combined cuBLAS GEMM."
                if len(knodes) >= 2
                else "Keep dense 1x1 / GEMM / Conv on cuBLAS/cuDNN Tensor Cores; fuse only adjacent bias/epilogue."
            ]
            if cublas_regs > int(max_regs_per_thread):
                cublas_notes.append(
                    f"Register budget exceeded: est {cublas_regs} regs/thread > max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
                )
            cublas_tile_cfg: dict[str, Any] = {
                "backend": "cuBLAS/CUTLASS Tensor Core",
                "horizontal_fused_projections": len(knodes),
            }
            cublas_k = _extract_contract_reduction_len(knodes)
            if cublas_k is not None:
                cublas_tile_cfg["K"] = cublas_k
            contracts.append(
                KernelContract(
                    kernel_id=kid,
                    title=lbl_short,
                    backend="cublas",
                    op_ids=op_ids,
                    op_names=op_names,
                    inputs=list(dict.fromkeys(ext_in_labels))[:8],
                    outputs=list(dict.fromkeys(ext_out_labels))[:8],
                    tile_config=cublas_tile_cfg,
                    est_smem_kb=0.0,
                    smem_limit_kb=float(device.smem_per_sm_kb),
                    est_regs_per_thread=cublas_regs,
                    est_occupancy_pct=50.0,
                    register_spill_risk="high" if cublas_regs > int(max_regs_per_thread) else "low",
                    infeasible=False,
                    hbm_bytes_unfused=hbm_unfused,
                    hbm_bytes_fused=hbm_fused,
                    W_GFLOP=round(w_tot / 1e9, 4),
                    T_unfused_us=round(t_u, 3),
                    T_fused_us=round(t_f, 3),
                    notes=cublas_notes,
                )
            )
            continue

        tile_info = _solve_2d_sram_tile(knodes, roles, device, b_elem, max_regs_per_thread=max_regs_per_thread)
        remat_ops = _find_on_the_fly_recompute(knodes, roles, device)
        w_fused_eff = float(tile_info.get("w_fused_eff", w_tot))

        # Apples-to-apples launch baseline (`tau_g` on both unfused and fused sides);
        # repeated halo arithmetic applies ONLY to upstream ops actually recomputed (`w_fused_eff`)!
        t_unfused_us = max(w_tot / f_alu, hbm_unfused / bw, float(len(knodes)) * tau_g) * 1e6
        t_fused_us = max(w_fused_eff / f_alu, hbm_fused / bw, tau_g) * 1e6

        # Readable title summarizing key stages inside the fused kernel
        uniq_ops: list[str] = []
        for nd in knodes:
            short_nm = nd.name
            if "upsample_bilinear2d" in short_nm or (short_nm == "interpolate"):
                if roles[nd.id][0] == "resample_up":
                    short_nm = "BilinearUp"
                elif roles[nd.id][0] == "downsample_pool":
                    short_nm = "BilinearDown"
                else:
                    short_nm = "BilinearResample"
            elif short_nm == "convolution":
                short_nm = "DWConv" if nd.attrs.get("is_depthwise") else "Conv"
            if short_nm not in uniq_ops:
                uniq_ops.append(short_nm)

        if g_kind == "triton_global_fft":
            title = "Global/FFT: " + " -> ".join(uniq_ops[:4])
            if consumes_cached_fft:
                title += " (Cached Static FFT)"
        elif g_kind == "triton_global_barrier":
            title = "Global Barrier: " + " + ".join(uniq_ops[:4])
        elif tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            loop_tag = f" k=0..{tile_info['rolled_loop_steps'] - 1}" if tile_info.get("rolled_loop_steps", 1) >= 2 else ""
            title = f"SRAM 2D-Tile{loop_tag} (r={tile_info['halo_radius']}): " + " + ".join(uniq_ops[:5])
        else:
            title = "Fused Triton: " + " + ".join(uniq_ops[:5])

        knotes: list[str] = []
        if tile_info["infeasible"]:
            knotes.append(
                f"INFEASIBLE: minimum 2D tile requires {tile_info['est_smem_kb']:.1f} KB SMEM "
                f"(limit {device.smem_per_sm_kb:.1f} KB/SM, 0.0% occupancy)."
            )
        if tile_info["halo_radius"] > 0 and g_kind == "triton_sram_2d_tile":
            knotes.append(
                f"Overlapped 2D SRAM tile ({tile_info['tile_h']}x{tile_info['tile_w']}xC{tile_info['tile_c']}, "
                f"input {tile_info['req_in_h']}x{tile_info['req_in_w']}, halo={tile_info['halo_radius']}, "
                f"+{tile_info['halo_compute_overhead_pct']:.1f}% halo tile overlap) reduces HBM traffic by {_fmt_mb(max(0.0, hbm_unfused - hbm_fused))}."
            )
        if remat_ops:
            knotes.append(f"On-the-fly recompute candidates inside registers/SMEM: {', '.join(remat_ops)}.")
        # Only claim upsampling buffer avoidance when resample_up output is ACTUALLY consumed internally (not a cut edge!)
        resample_nodes = [nd for nd in knodes if roles[nd.id][0] == "resample_up"]
        if resample_nodes:
            any_resample_internal = any(
                not group_consumers.get(rnd.id) and rnd.id not in output_node_ids for rnd in resample_nodes
            )
            if any_resample_internal:
                knotes.append(
                    "Coarse-to-fine upsampling fused into consumer kernel to avoid materializing the full-resolution intermediate buffer in HBM."
                )
            else:
                knotes.append(
                    "Upsampled tensor crosses a kernel boundary (cut edge) and is materialized in HBM for the downstream consumer."
                )
        if any(nd.attrs.get("is_host_sync", False) for nd in knodes):
            knotes.append("Contains host-sync op (_local_scalar_dense / .item()); cannot be fused into a device-only Triton kernel.")
        if tile_info["est_regs_per_thread"] > int(max_regs_per_thread):
            knotes.append(
                f"Register budget exceeded: est {tile_info['est_regs_per_thread']} regs/thread > "
                f"max_regs_per_thread={max_regs_per_thread} (spill risk=high)."
            )
        elif tile_info["register_spill_risk"] != "low":
            knotes.append(
                f"Register pressure caution (~{tile_info['est_regs_per_thread']} regs/thread, risk={tile_info['register_spill_risk']}): "
                "verify with ptxas/Triton num_warps to avoid local-memory spill."
            )
        if max_halo_radius is not None and tile_info["halo_radius"] > int(max_halo_radius):
            knotes.append(
                f"Halo radius {tile_info['halo_radius']} exceeds requested max_halo_radius={max_halo_radius}."
            )

        triton_tile_cfg: dict[str, Any] = {
            "BLOCK_H": tile_info["tile_h"],
            "BLOCK_W": tile_info["tile_w"],
            "BLOCK_C": tile_info["tile_c"],
            "IN_TILE_H": tile_info["req_in_h"],
            "IN_TILE_W": tile_info["req_in_w"],
            "halo_radius": tile_info["halo_radius"],
            "halo_overhead_pct": tile_info["halo_compute_overhead_pct"],
        }
        triton_red_k = _extract_contract_reduction_len(knodes)
        if triton_red_k is not None:
            triton_tile_cfg["reduction_len"] = triton_red_k
        contracts.append(
            KernelContract(
                kernel_id=kid,
                title=title,
                backend=g_kind,
                op_ids=op_ids,
                op_names=op_names,
                inputs=list(dict.fromkeys(ext_in_labels))[:8],
                outputs=list(dict.fromkeys(ext_out_labels))[:8],
                on_the_fly_recompute=remat_ops,
                tile_config=triton_tile_cfg,
                est_smem_kb=tile_info["est_smem_kb"],
                smem_limit_kb=float(device.smem_per_sm_kb),
                est_regs_per_thread=tile_info["est_regs_per_thread"],
                est_occupancy_pct=tile_info["est_occupancy_pct"],
                register_spill_risk=tile_info["register_spill_risk"],
                infeasible=tile_info["infeasible"],
                hbm_bytes_unfused=hbm_unfused,
                hbm_bytes_fused=hbm_fused,
                W_GFLOP=round(w_tot / 1e9, 4),
                T_unfused_us=round(t_unfused_us, 3),
                T_fused_us=round(t_fused_us, 3),
                notes=knotes,
            )
        )

    # Attach TensorLean Section 4.4 inductive FP round-off bounds to every emitted KernelContract
    for kc in contracts:
        kc_nodes = [by_id[oid] for oid in kc.op_ids if oid in by_id]
        _attach_contract_fp_bound(kc, dtype=dtype, arch=str(device.arch), knodes=kc_nodes)

    # 5. Build eval_cached_subgraphs with exact cache footprint, per-step read bytes, tensor versions & captured scalars
    eval_cached: list[dict[str, Any]] = []
    if eval_inv_ids:
        inv_nodes = [by_id[i] for i in sorted(eval_inv_ids)]
        consumed_inv_ids = {pid for pid, _ in cache_consumer_edges}
        escaped_inv_ids = sorted(consumed_inv_ids | (eval_inv_ids & output_node_ids))
        if not escaped_inv_ids:
            escaped_inv_ids = [inv_nodes[-1].id]
        cache_footprint_b = float(sum(float(by_id[i].attrs.get("out_bytes", 0.0)) for i in escaped_inv_ids))
        raw_hoisted_hbm_b = float(sum(n.Q_fwd for n in inv_nodes))

        m_src_ver = getattr(model, "_orig_mod", model)
        ver_parts = [f"p{idx}:v{int(getattr(p, '_version', 0))}" for idx, p in enumerate(m_src_ver.parameters())]
        ver_parts.extend(f"b{idx}:v{int(getattr(b, '_version', 0))}" for idx, b in enumerate(m_src_ver.buffers()))
        ver_sig = hashlib.blake2b(",".join(ver_parts).encode("utf-8"), digest_size=4).hexdigest() if ver_parts else "0"

        def _encode_scalar_exact(v: Any) -> str:
            if isinstance(v, bool):
                return f"bool:{v}"
            if isinstance(v, int):
                return f"int:{v}"
            if isinstance(v, float):
                if math.isnan(v):
                    return "float:nan"
                return f"float:{v.hex()}"
            return f"{type(v).__name__}:{repr(v)}"

        captured_scalars: list[str] = []
        for nd_inv in inv_nodes:
            s_args = nd_inv.attrs.get("scalar_args")
            if s_args:
                vals = ",".join(_encode_scalar_exact(v) for v in s_args)
                captured_scalars.append(f"{nd_inv.name}#{nd_inv.id}=({vals})")
        scalar_sig = (
            hashlib.blake2b("|".join(captured_scalars).encode("utf-8"), digest_size=8).hexdigest()
            if captured_scalars
            else "none"
        )
        cached_shapes_str = ",".join(_fmt_shape(by_id[i].attrs.get("out_shape")) for i in escaped_inv_ids)
        inv_key = f"weight/tensor_ver={ver_sig}/shape={cached_shapes_str}/dtype={dtype}/scalars_hash={scalar_sig}"

        eval_cached.append(
            {
                "op_ids": [n.id for n in inv_nodes],
                "op_names": [n.name for n in inv_nodes],
                "cached_tensor_ids": [f"t{i}" for i in escaped_inv_ids],
                "cache_footprint_bytes": int(cache_footprint_b),
                "cache_footprint_MB": round(cache_footprint_b / 1e6, 4),
                "per_step_read_bytes": int(cache_read_bytes_total),
                "per_step_read_MB": round(cache_read_bytes_total / 1e6, 4),
                "captured_scalars": captured_scalars,
                "scalar_digest": scalar_sig,
                "tensor_version_sig": ver_sig,
                "invalidation_key": inv_key,
                "saved_GFLOP": round(sum(n.W_fwd for n in inv_nodes) / 1e9, 4),
                "saved_HBM_MB": round(max(0.0, raw_hoisted_hbm_b - cache_read_bytes_total) / 1e6, 4),
                "raw_hoisted_HBM_MB": round(raw_hoisted_hbm_b / 1e6, 4),
                "action": "Precompute once at model.eval() / weight-load (invalidate on weight/tensor_version/shape/dtype/scalar change); consumers read cached buffer each step.",
            }
        )

    # 6. Record ALL inter-kernel cut edges keyed by (src_k, dst_k, pid) so parallel crossing tensors are never dropped!
    cut_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[int, int, int]] = set()
    for nd in active_nodes:
        dst_k = node_to_in_kidx.get(nd.id)
        dst_g = node_to_gidx.get(nd.id)
        if dst_k is None:
            continue
        for pid in nd.parents:
            if pid in eval_inv_ids:
                continue
            if node_to_gidx.get(pid) == dst_g:
                continue
            src_k = node_to_out_kidx.get(pid)
            if src_k is not None and src_k != dst_k and (src_k, dst_k, pid) not in seen_edges:
                assert src_k < dst_k, f"Non-topological kernel edge K{src_k + 1} -> K{dst_k + 1}"
                seen_edges.add((src_k, dst_k, pid))
                pnd = by_id[pid]
                ob = float(pnd.attrs.get("out_bytes", 0.0))
                l2_fit = bool(l2_b > 0.0 and ob <= l2_b * 0.5)
                cut_edges.append(
                    {
                        "src_kernel": f"K{src_k + 1}",
                        "dst_kernel": f"K{dst_k + 1}",
                        "tensor_id": f"t{pid}",
                        "shape": list(pnd.attrs.get("out_shape", ())),
                        "bytes_MB": round(ob / 1e6, 4),
                        "l2_resident": l2_fit,
                        "l2_note": "single-tensor capacity estimate (<=50% L2)" if l2_fit else "exceeds 50% L2 estimate",
                        "is_skip_bypass": bool(dst_k - src_k > 1),
                    }
                )
    cut_edges.extend(extra_internal_cut_edges)

    # 7. Build sanitized Mermaid `flowchart LR` diagram (every node & edge encoded via _sanitize_mermaid_label!)
    m_lines = ["flowchart LR"]
    if eval_cached:
        ec0 = eval_cached[0]
        cache_lbl = _sanitize_mermaid_label(
            f"Eval Static Cache footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, "
            f"read {_fmt_mb(ec0['per_step_read_bytes'])}/step: "
            + ", ".join(ec0["op_names"][:3])
        )
        m_lines.append(f'    CACHE["{cache_lbl}"]')
    for kc in contracts:
        extra = ""
        if kc.backend == "flash_attention":
            tc = kc.tile_config
            extra = f" / Br={tc['B_r']},Bc={tc['B_c']}" + (f",splitKV={tc['split_kv']}" if tc.get("split_kv", 1) > 1 else "")
        elif kc.backend == "triton_sram_2d_tile" and kc.tile_config.get("halo_radius", 0) > 0:
            tc = kc.tile_config
            extra = f" / tile {tc['BLOCK_H']}x{tc['BLOCK_W']} r={tc['halo_radius']} {kc.est_smem_kb:.0f}KB SMEM"
        if kc.infeasible:
            extra += " INFEASIBLE"
        safe_node_lbl = _sanitize_mermaid_label(f"{kc.kernel_id}: {kc.title}{extra}")
        m_lines.append(f'    {kc.kernel_id}["{safe_node_lbl}"]')
    if eval_cached:
        for pid, dst_k in cache_consumer_edges:
            pnd = by_id[pid]
            ob = float(pnd.attrs.get("out_bytes", 0.0))
            sh_m = _fmt_shape_mermaid(pnd.attrs.get("out_shape"))
            edge_lbl = _sanitize_mermaid_label(f"t{pid} {sh_m}, {_fmt_mb(ob)}, cached")
            m_lines.append(f'    CACHE -.->|"{edge_lbl}"| K{dst_k + 1}')
    for ce in cut_edges:
        sh_m = _fmt_shape_mermaid(ce["shape"])
        l2_tag = ", L2 est" if ce["l2_resident"] else ""
        edge_lbl = _sanitize_mermaid_label(f"{ce['tensor_id']} {sh_m}, {_fmt_mb(ce['bytes_MB'] * 1e6)}{l2_tag}")
        arrow = "-.->" if ce["is_skip_bypass"] else "-->"
        m_lines.append(f'    {ce["src_kernel"]} {arrow}|"{edge_lbl}"| {ce["dst_kernel"]}')
    mermaid_str = "\n".join(m_lines)

    # 8. Aggregate metrics safely (no division artifacts on 0-kernel or weight-only models!)
    raw_hoisted_hbm_b = float(sum(float(by_id[i].Q_fwd) for i in eval_inv_ids))
    tot_hbm_before = float(sum(c.hbm_bytes_unfused for c in contracts)) + raw_hoisted_hbm_b
    tot_hbm_after = float(sum(c.hbm_bytes_fused for c in contracts))
    tot_t_before = float(sum(c.T_unfused_us for c in contracts))
    tot_t_after = float(sum(c.T_fused_us for c in contracts))

    any_infeasible = any(c.infeasible for c in contracts)
    if len(contracts) == 0 or tot_hbm_after <= 0.0:
        hbm_red_x = 0.0
    else:
        hbm_red_x = round(tot_hbm_before / tot_hbm_after, 2)

    if any_infeasible or len(contracts) == 0 or tot_t_after <= 0.0:
        est_speedup_x = 0.0
    else:
        est_speedup_x = round(tot_t_before / tot_t_after, 2)

    for kc in contracts:
        if kc.infeasible:
            warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) is infeasible: est SMEM {kc.est_smem_kb:.1f} KB > limit {kc.smem_limit_kb:.1f} KB (0.0% occupancy)."
            )
        elif kc.est_regs_per_thread > int(max_regs_per_thread):
            warnings_list.append(
                f"{kc.kernel_id} ({kc.title}) exceeds max_regs_per_thread={max_regs_per_thread} (est {kc.est_regs_per_thread} regs/thread)."
            )

    status = "infeasible" if any_infeasible else "ok"
    phase = "forward_eval" if eval_mode else "forward_train"

    # 9. Build D2K-Bench L1/L2/L3 Coding-Agent Prompt Spec (accurate traffic wording, zero overclaims!)
    if len(contracts) == 0:
        traffic_desc = "0 runtime kernels (view-only or all static ops hoisted into eval cache)."
    elif tot_hbm_after <= 0.0:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)}."
    elif tot_hbm_after < tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} ({tot_hbm_before / tot_hbm_after:.2f}x traffic reduction)."
    elif tot_hbm_after > tot_hbm_before:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} ({tot_hbm_after / max(tot_hbm_before, 1.0):.2f}x traffic overhead from scratch/split buffers)."
    else:
        traffic_desc = f"HBM {_fmt_mb(tot_hbm_before)} -> {_fmt_mb(tot_hbm_after)} (1.00x, unchanged)."

    l1_lines = [
        f"- Model: `{dag.name}` on `{device.name}` (`{dtype}`, eval_mode={bool(eval_mode)}, phase={phase}, status={status})",
        f"- Heuristic partition: {len(nodes)} traced ops -> {len(contracts)} fused kernels; {traffic_desc}",
    ]
    if not eval_mode:
        l1_lines.append(
            "- Phase scope: forward training graph only (`.train()`, grad enabled); "
            "backward-pass GEMMs and saved-activation traffic are evaluated separately via `autodiff_bounds`."
        )
    if any_infeasible:
        l1_lines.append(
            "- Feasibility gate: one or more kernels cannot fit SMEM/register residency limits; `est_speedup_x` is suppressed to `0.0`."
        )
    if eval_cached:
        ec0 = eval_cached[0]
        l1_lines.append(
            f"- Eval-invariant precompute: hoist `{', '.join(ec0['op_names'])}` into cached static buffer "
            f"(footprint {_fmt_mb(ec0['cache_footprint_bytes'])}, per-step read {_fmt_mb(ec0['per_step_read_bytes'])}, "
            f"invalidate on `{ec0['invalidation_key']}`)."
        )
    if warnings_list:
        for w_msg in warnings_list[:4]:
            l1_lines.append(f"- Warning: {w_msg}")

    l2_lines = []
    for kc in contracts:
        feas_tag = " | INFEASIBLE" if kc.infeasible else ""
        l2_lines.append(
            f"- {kc.kernel_id} [{kc.backend}] {kc.title} | tile={kc.tile_config} | "
            f"SMEM={kc.est_smem_kb:.1f}/{kc.smem_limit_kb:.0f} KB | est_regs={kc.est_regs_per_thread} | "
            f"est={kc.T_fused_us:.2f} us{feas_tag}"
        )
    if not l2_lines:
        l2_lines.append("- None (no runtime compute kernels required).")

    l3_lines = [
        f"- Guard register pressure <= {max_regs_per_thread} regs/thread (inspect ptxas / Triton compiler metadata; split or tune num_warps if spilling).",
        "- Widen block/stride index arithmetic to `int64` (`pid.to(tl.int64) * stride`) to prevent signed int32 offset wraparound and 32-bit loop non-termination.",
        "- Guard online-softmax rescaling (`m - m_new`) against `-inf - (-inf) = NaN` when an entire masked tile block is `-inf`.",
        "- On Hopper/Blackwell PTX, insert `fence.proxy.async.shared::cta` between generic `st.shared` and async engines (`wgmma`/`tcgen05`/TMA), and guard `mbarrier.init` with a CTA-unique leader (`tid==0` or warp-0 `elect.sync`) plus `__syncwarp()` after `mbarrier.try_wait` before predicated TMA.",
        "- Run `proofline lint-triton` and `proofline verify-ptx` pre-flight, and enforce reference-vs-engine numerical parity (within dtype tolerance) before benchmarking.",
        "- Measure wall-clock speedup on an idle GPU and decompose remaining gap with `proofline gap`.",
    ]
    d2k_prompt = (
        "### L1: Algorithmic & Memory Invariants\n"
        + "\n".join(l1_lines)
        + "\n\n### L2: Kernel Partition & SM Resource Contracts\n"
        + "\n".join(l2_lines)
        + "\n\n### L3: Low-Level Guardrails & Verification Gate\n"
        + "\n".join(l3_lines)
        + "\n\n### Topology Blueprint (Mermaid)\n```mermaid\n"
        + mermaid_str
        + "\n```\n"
    )

    result_payload: dict[str, Any] = {
        "status": status,
        "phase": phase,
        "model": dag.name,
        "device": device.name,
        "dtype": dtype,
        "eval_mode": bool(eval_mode),
        "n_ops_unfused": len(nodes),
        "n_kernels_fused": len(contracts),
        "n_flash_attention_kernels": sum(1 for c in contracts if c.backend == "flash_attention"),
        "n_sram_2d_tile_kernels": sum(1 for c in contracts if c.backend == "triton_sram_2d_tile"),
        "n_l2_resident_cut_edges": sum(1 for e in cut_edges if e["l2_resident"]),
        "HBM_unfused_MB": round(tot_hbm_before / 1e6, 3),
        "HBM_fused_MB": round(tot_hbm_after / 1e6, 3),
        "HBM_reduction_x": hbm_red_x,
        "T_unfused_est_us": round(tot_t_before, 2),
        "T_fused_est_us": round(tot_t_after, 2),
        "est_speedup_x": est_speedup_x,
        "eval_cached_subgraphs": eval_cached,
        "warnings": warnings_list,
        "trace_error": None,
        "kernels": [asdict(c) for c in contracts],
        "cut_edges": cut_edges,
        "mermaid": mermaid_str,
        "d2k_agent_prompt": d2k_prompt,
        "tensorlean_spec": None,
    }
    if emit_tensorlean:
        from .ptx_verify import emit_tensorlean_spec

        result_payload["tensorlean_spec"] = emit_tensorlean_spec(result_payload)

    return _ensure_all_finite(result_payload)
