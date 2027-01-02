"""Regime-Aware Backend Escalation & Surgical Descent Controller (0-GPU, Pure Python).

Decides deterministically WHEN and HOW a coding agent should stay on Triton (Rung 0)
versus descend to `@gluon.jit` (Rung 1, zero C++ build) or inline CUDA C++ / CuTe
(Rung 2, `nvcc --ptx -Xptxas=-v` + subprocess-isolated verification), based on:
  1. Deployment / amortization regime (`dev` | `local-serve` | `pretrain`):
       - `dev`         : rapid research iteration (<100 GPU-h); zero C++ build debt.
       - `local-serve` : single-node / edge inference; CUDA Graph + micro-kernel descent (<50 us).
       - `pretrain`    : fixed-architecture large-scale training (10^4-10^6 GPU-h);
                         escalate hotspots (>=5% step share, >1.10x L0 floor), while keeping
                         memory-bound ops already pinned at >=92% HBM floor in Triton.
  2. Triton health gate (never escalate unhealthy Triton with register spills or 1 CTA/SM
     avoidable bottleneck).
  3. PTX compiler-abstraction fingerprint (`cp_async`, `mma`, `atom_global`, `bar_sync`,
     multi-kernel launch gap).
  4. Surgical single-kernel replacement + strict Keep-Best paired 95% CI rollback bar.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

Regime = Literal["dev", "local-serve", "pretrain"]


@dataclass(frozen=True)
class RegimePolicy:
    name: Regime
    residual_threshold: float
    min_keep_speedup: float
    allow_gluon: bool
    allow_cuda_cpp: bool
    min_step_share_pct: float
    micro_kernel_us_trigger: float | None
    stalled_rounds_required: int


REGIME_POLICIES: dict[str, RegimePolicy] = {
    "dev": RegimePolicy(
        name="dev",
        residual_threshold=1.50,
        min_keep_speedup=1.15,
        allow_gluon=True,
        allow_cuda_cpp=False,
        min_step_share_pct=0.0,
        micro_kernel_us_trigger=None,
        stalled_rounds_required=2,
    ),
    "local-serve": RegimePolicy(
        name="local-serve",
        residual_threshold=1.25,
        min_keep_speedup=1.10,
        allow_gluon=True,
        allow_cuda_cpp=True,
        min_step_share_pct=0.0,
        micro_kernel_us_trigger=50.0,
        stalled_rounds_required=1,
    ),
    "pretrain": RegimePolicy(
        name="pretrain",
        residual_threshold=1.10,
        min_keep_speedup=1.05,
        allow_gluon=True,
        allow_cuda_cpp=True,
        min_step_share_pct=5.0,
        micro_kernel_us_trigger=25.0,
        stalled_rounds_required=1,
    ),
}


def get_regime_policy(regime: str) -> RegimePolicy:
    key = regime.strip().lower()
    if key not in REGIME_POLICIES:
        raise ValueError(f"Unknown regime {regime!r}; expected one of {sorted(REGIME_POLICIES)}")
    return REGIME_POLICIES[key]


def select_surgical_target(
    ptx_audits: list[dict[str, Any]],
    kernel_shares: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """Pick the single hottest sub-kernel for surgical replacement (never rewrite an entire multi-stage pipeline at once)."""
    if kernel_shares:
        hot_name, hot_share = max(kernel_shares.items(), key=lambda kv: float(kv[1]))
        matched = next((oc for oc in ptx_audits if oc.get("name") == hot_name), None)
        return {
            "kernel": hot_name,
            "time_share_pct": round(float(hot_share), 1),
            "n_regs": matched.get("n_regs") if matched else None,
            "shared_bytes": matched.get("shared_bytes") if matched else None,
            "strategy": "Replace ONLY this single hottest sub-kernel; keep sibling Triton stages intact and use original Triton sub-kernel as per-stage oracle.",
        }
    valid = [oc for oc in (ptx_audits or []) if oc.get("ok", True)]
    if not valid:
        return None
    primary = max(valid, key=lambda oc: int(oc.get("n_regs") or 0) + int(oc.get("shared_bytes") or 0) // 64)
    return {
        "kernel": primary.get("name"),
        "time_share_pct": None,
        "n_regs": primary.get("n_regs"),
        "shared_bytes": primary.get("shared_bytes"),
        "strategy": "Replace ONLY this primary kernel first; keep sibling stages in Triton as per-stage differential oracle.",
    }


def decide_backend_escalation(
    *,
    regime: str = "dev",
    ptx_audits: list[dict[str, Any]] | None = None,
    measured_ms: float | None = None,
    floor_ms: float | None = None,
    step_share_pct: float | None = None,
    host_gap_pct: float | None = None,
    stalled_triton_rounds: int = 2,
    kernel_shares: dict[str, float] | None = None,
    uses_gluon_already: bool = False,
) -> dict[str, Any]:
    """Deterministic physics + regime gate deciding whether to stay in Triton or descend to Gluon / CuTe / CUDA C++."""
    pol = get_regime_policy(regime)
    audits = [oc for oc in (ptx_audits or []) if oc.get("ok", True)]
    current_rung = 1 if uses_gluon_already else 0
    surgical = select_surgical_target(audits, kernel_shares)

    # 1. Health check: NEVER descend from unhealthy Triton (spills or avoidable 1-CTA/SM collapse).
    #    Check per-kernel and exempt compute/TC-bound MMA kernels where 1 CTA/SM is intentional.
    max_spills = max((int(oc.get("n_spills") or 0) for oc in audits), default=0)
    if max_spills > 0:
        return {
            "recommended": False,
            "decision": "STAY_TRITON_FIX_SPILLS",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Triton kernel still has {max_spills} register spills; fix register pressure in Triton before considering backend descent.",
            "surgical_target": surgical,
        }
    bad_occ_kernels = [
        oc for oc in audits
        if int(oc.get("active_ctas_per_sm") or 2) < 2
        and oc.get("limiter") in ("regs", "smem", "smem+regs")
        and int((oc.get("ptx_ops") or {}).get("mma", 0)) == 0
    ]
    if bad_occ_kernels:
        return {
            "recommended": False,
            "decision": "STAY_TRITON_FIX_OCCUPANCY",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Non-TC kernel `{bad_occ_kernels[0].get('name')}` residency is 1 CTA/SM ({bad_occ_kernels[0].get('limiter')} limited); fix occupancy before escalating backend.",
            "surgical_target": surgical,
        }

    # 2. Pretraining step-share filter: don't pay C++/CuTe debt for negligible ops
    if pol.min_step_share_pct > 0 and step_share_pct is not None and step_share_pct < pol.min_step_share_pct:
        return {
            "recommended": False,
            "decision": "STAY_TRITON_LOW_STEP_SHARE",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Op accounts for only {step_share_pct:.1f}% of step time (< {pol.min_step_share_pct:.0f}% pretrain threshold); keep maintainable Triton.",
            "surgical_target": surgical,
        }

    # 3. Residual-to-floor check (skip ops already pinned at HBM/TC ceiling, e.g. CE at 98.7% GDDR7!)
    measured_us = (measured_ms * 1000.0) if measured_ms is not None else None
    residual_ratio = (measured_ms / floor_ms) if (measured_ms is not None and floor_ms is not None and floor_ms > 0) else None

    micro_trigger = (
        pol.micro_kernel_us_trigger is not None
        and measured_us is not None
        and measured_us < pol.micro_kernel_us_trigger
        and (residual_ratio is None or residual_ratio >= pol.min_keep_speedup)
    )
    launch_tax_trigger = (
        len(audits) >= 3
        and ((host_gap_pct is not None and host_gap_pct >= 25.0) or (measured_us is not None and measured_us < 50.0))
        and (residual_ratio is None or residual_ratio >= pol.min_keep_speedup)
    )

    if residual_ratio is not None and residual_ratio <= pol.residual_threshold and not micro_trigger and not launch_tax_trigger:
        pct_floor = round(100.0 / max(residual_ratio, 1e-6), 1)
        return {
            "recommended": False,
            "decision": "STAY_TRITON_NEAR_FLOOR",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "residual_ratio": round(residual_ratio, 3),
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Triton already reaches ~{pct_floor}% of L0 hardware floor (residual {residual_ratio:.2f}x <= {pol.residual_threshold:.2f}x); CUDA C++ descent yields near-zero ROI.",
            "surgical_target": surgical,
        }

    if stalled_triton_rounds < pol.stalled_rounds_required and not micro_trigger:
        return {
            "recommended": False,
            "decision": "STAY_TRITON_CONTINUE_ITERATING",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "residual_ratio": round(residual_ratio, 3) if residual_ratio is not None else None,
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Only {stalled_triton_rounds} stalled Triton round(s) (< {pol.stalled_rounds_required}); exhaust algorithmic Triton improvements before descending.",
            "surgical_target": surgical,
        }

    if residual_ratio is None and not micro_trigger and not launch_tax_trigger:
        return {
            "recommended": False,
            "decision": "NEED_GPU_PROFILE_TO_ESCALATE",
            "regime": pol.name,
            "current_rung": current_rung,
            "target_backend": "triton",
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": "Pass --measured-ms and --floor-ms from P0-locked GPU profiling to evaluate backend descent.",
            "surgical_target": surgical,
        }

    # 4. PTX compiler-abstraction fingerprint -> pick exact Rung 1 vs Rung 2 target!
    tot_mma = sum(int((oc.get("ptx_ops") or {}).get("mma", 0)) for oc in audits)
    tot_cp_async = sum(int((oc.get("ptx_ops") or {}).get("cp_async", 0)) for oc in audits)
    tot_atom = sum(int((oc.get("ptx_ops") or {}).get("atom_global", 0)) for oc in audits)
    tot_bar = sum(int((oc.get("ptx_ops") or {}).get("bar_sync", 0)) for oc in audits)

    if launch_tax_trigger and pol.allow_cuda_cpp:
        target = "cuda_graph_or_persistent_cuda"
        rung = 2
        m_str = f"{measured_us:.1f} us" if measured_us is not None else "unknown us"
        reason = f"{len(audits)} sequential kernels with {m_str} total / host_gap={host_gap_pct}% -> fuse into CUDA Graph or persistent CUDA C++ kernel."
    elif micro_trigger and pol.allow_cuda_cpp:
        target = "cuda_cpp_microkernel"
        rung = 2
        reason = f"Sub-{pol.micro_kernel_us_trigger:.0f} us ({measured_us:.1f} us) decode/micro-kernel in {pol.name} regime -> CUDA Graph + warp-shuffle/dequant CUDA C++."
    elif tot_atom > 0 and pol.allow_cuda_cpp:
        target = "cuda_cpp_warp_agg"
        rung = 2
        reason = f"PTX shows {tot_atom} global atomics with {residual_ratio or 0:.2f}x residual -> descend to CUDA C++ warp-aggregated atomics / __ballot_sync."
    elif tot_cp_async == 0 and (tot_mma > 0 or tot_bar >= 2):
        if not pol.allow_cuda_cpp or current_rung == 0:
            target = "gluon" if not pol.allow_cuda_cpp else "gluon_or_cute_cuda"
            rung = 1 if not pol.allow_cuda_cpp else 2
            reason = (
                f"PTX shows 0 cp.async/TMA (mma={tot_mma}, bar_sync={tot_bar}) with {residual_ratio or 0:.2f}x residual -> "
                + ("descend to zero-build @gluon.jit (async_copy + explicit layout)." if not pol.allow_cuda_cpp else "descend to Rung 1 @gluon.jit or Rung 2 CuTe/TMA/WGMMA CUDA C++.")
            )
        else:
            target = "cute_cuda"
            rung = 2
            reason = f"Already on @gluon.jit with {residual_ratio or 0:.2f}x residual in {pol.name} -> descend to Rung 2 CuTe/TMA/WGMMA CUDA C++."
    else:
        if pol.allow_cuda_cpp:
            target = "gluon_or_cuda_cpp" if current_rung == 0 else "cuda_cpp"
            rung = 2
        else:
            target = "gluon"
            rung = 1
        reason = f"Healthy Triton stalled at {residual_ratio or 0:.2f}x above L0 floor (threshold {pol.residual_threshold:.2f}x in {pol.name}); descend surgically to {target}."

    return {
        "recommended": True,
        "decision": f"ESCALATE_RUNG_{rung}",
        "regime": pol.name,
        "current_rung": current_rung,
        "target_rung": rung,
        "target_backend": target,
        "residual_ratio": round(residual_ratio, 3) if residual_ratio is not None else None,
        "min_keep_speedup": pol.min_keep_speedup,
        "ptx_fingerprint": {"mma": tot_mma, "cp_async": tot_cp_async, "atom_global": tot_atom, "bar_sync": tot_bar},
        "reason": reason,
        "surgical_target": surgical,
        "next_action": (
            f"Replace ONLY `{surgical['kernel']}` using `{target}`, audit via `python -m proofline.hardware.cuda_judge`, "
            f"and keep ONLY if isolated audit passes AND P0-locked paired 95% CI low >= {pol.min_keep_speedup:.2f}x."
            if surgical else f"Descend to `{target}` and verify with `cuda_judge` + isolated comparator (keep bar >= {pol.min_keep_speedup:.2f}x)."
        ),
    }


def evaluate_descent_keep_gate(
    *,
    regime: str,
    passed_isolated_audit: bool,
    ci_low_speedup: float,
    ci_high_speedup: float,
) -> dict[str, Any]:
    """Enforce hard Keep-Best rollback gate so agents never keep noisy, non-finite, or broken CUDA/Gluon rewrites."""
    pol = get_regime_policy(regime)
    if not passed_isolated_audit:
        return {
            "keep": False,
            "verdict": "ROLLBACK_AUDIT_FAILED",
            "regime": pol.name,
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": "Isolated hidden boundary audit failed; roll back to verified Triton baseline.",
        }
    if not (math.isfinite(ci_low_speedup) and math.isfinite(ci_high_speedup)) or ci_low_speedup > ci_high_speedup:
        return {
            "keep": False,
            "verdict": "ROLLBACK_INVALID_CI",
            "regime": pol.name,
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Non-finite or inverted paired CI [{ci_low_speedup}, {ci_high_speedup}]; roll back to verified Triton baseline.",
        }
    if ci_low_speedup < pol.min_keep_speedup:
        return {
            "keep": False,
            "verdict": "ROLLBACK_INSUFFICIENT_GAIN",
            "regime": pol.name,
            "ci_speedup": [round(ci_low_speedup, 4), round(ci_high_speedup, 4)],
            "min_keep_speedup": pol.min_keep_speedup,
            "reason": f"Paired 95% CI lower bound {ci_low_speedup:.3f}x < {pol.min_keep_speedup:.2f}x required for {pol.name}; roll back to cleaner Triton baseline.",
        }
    return {
        "keep": True,
        "verdict": "KEEP_DESCENDED_BACKEND",
        "regime": pol.name,
        "ci_speedup": [round(ci_low_speedup, 4), round(ci_high_speedup, 4)],
        "min_keep_speedup": pol.min_keep_speedup,
        "reason": f"Passed isolated audit with statistically significant [{ci_low_speedup:.3f}x, {ci_high_speedup:.3f}x] >= {pol.min_keep_speedup:.2f}x net speedup.",
    }
