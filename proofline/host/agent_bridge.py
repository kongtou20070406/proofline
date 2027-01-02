"""Host adapter connecting 0-LLM synthesis, 0-GPU judges & regime escalation to `OptimizationCandidate` / `ScopedEvidence`.

Lives in `proofline.host` (keeping `proofline.optimization` strictly pure value contracts per
`tests/test_context_boundaries.py`). Binds our Agent-First 0-GPU tools (`synthesis.cli`,
`triton_judge`, `cuda_judge`, `backend_escalation`) into content-addressed `OptimizationCandidate`
and `ScopedEvidence` records:
  - Changing implementation source (`Triton -> Gluon / CUDA C++`) via `descend_candidate_variant`
    automatically invalidates stale `compiled` / `measured_gpu` evidence while preserving
    unchanged `algorithm` proofs (`OptimizationCandidate.variant`).
  - `evaluate_candidate_descent` reads compiled PTX resource evidence (including `limiter`)
    directly off the candidate.
  - `adjudicate_descent_keep` enforces the hard isolated-audit + paired 95% CI Keep-Best gate
    and preserves rejected counterexample evidence in the adjudication payload.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from proofline.hardware.backend_escalation import (
    decide_backend_escalation,
    evaluate_descent_keep_gate,
)
from proofline.optimization.candidate import FrozenFacts, OptimizationCandidate
from proofline.optimization.problem import OptimizationProblem


def candidate_from_synthesis(
    problem: OptimizationProblem,
    workload_revision: str,
    synth_report: Mapping[str, Any],
    *,
    precision: str = "bf16",
    context_revision: str | None = None,
) -> OptimizationCandidate:
    """Wrap a `proofline.synthesis.cli` 0-LLM synthesis report as a content-addressed `OptimizationCandidate`."""
    out_path = synth_report.get("out")
    source_text = Path(out_path).read_text(encoding="utf-8") if out_path and Path(out_path).is_file() else None
    entry = str(synth_report.get("fn") or "synthesized_op")
    family = str(synth_report.get("family") or "unknown")
    sched_id = str(synth_report.get("sched") or "default")
    ctx = context_revision or f"0gpu:{synth_report.get('gpu', 'unknown')}"

    # Keep compiler PTX outputs out of `schedule` so `schedule_revision` tracks only schedule choices.
    cand = OptimizationCandidate(
        problem=problem,
        workload_revision=workload_revision,
        boundary=FrozenFacts({"entry": entry, "family": family}),
        precision=precision,
        origin="proofline.synthesis.0llm",
        derivation=FrozenFacts({"family": family, "zero_llm": True, "pruned": synth_report.get("pruned")}),
        backend="triton",
        schedule=FrozenFacts({"schedule_id": sched_id}),
        entry_point=entry if source_text else None,
        source=source_text,
    )
    if source_text is not None and synth_report.get("ptx"):
        ptx = dict(synth_report["ptx"])
        cand = cand.record(
            stage="implementation",
            claim="0gpu_ptx_compile_clean",
            kind="compiled",
            method="proofline.synthesis.ptxas",
            details={
                "kernels": [
                    {
                        "name": entry,
                        "ok": True,
                        "n_regs": ptx.get("regs"),
                        "n_spills": ptx.get("spills"),
                        "shared_bytes": ptx.get("smem_b"),
                        "active_ctas_per_sm": ptx.get("ctas"),
                        "warp_occupancy_pct": ptx.get("occ_pct"),
                        "limiter": ptx.get("limiter"),
                    }
                ]
            },
            context_revision=ctx,
        )
    if source_text is not None and synth_report.get("cpu_verified") is not None:
        passed = bool(synth_report["cpu_verified"])
        cand = cand.record(
            stage="implementation",
            claim="cpu_triton_interpret_parity",
            kind="sample" if passed else "counterexample",
            method="proofline.triton_judge",
            details={"passed": passed, "props_verified": int(synth_report.get("props_verified") or 0)},
            context_revision=ctx,
        )
    return cand


def attach_triton_judge_evidence(
    candidate: OptimizationCandidate,
    judge_report: Mapping[str, Any],
    *,
    context_revision: str,
) -> OptimizationCandidate:
    """Attach typed `ScopedEvidence` records from `judge_triton_file(...)` onto an `OptimizationCandidate`."""
    cand = candidate
    static_findings = list(judge_report.get("static_z3_findings") or [])
    high_static = [f for f in static_findings if f.get("severity") == "high"]

    cand = cand.record(
        stage="implementation",
        claim="triton_ast_z3_static_audit",
        kind="counterexample" if high_static else "static",
        method="proofline.triton_z3_audit",
        details={
            "ok": len(high_static) == 0,
            "high_count": len(high_static),
            "codes": [str(f.get("code", "")) for f in static_findings],
        },
        context_revision=context_revision,
    )

    dyn = judge_report.get("dynamic_and_ptx") or {}
    if dyn and dyn.get("verdict") not in ("SKIPPED_STATIC_BLOCK", "SKIPPED_NO_INPUTS"):
        passed_dyn = bool(dyn.get("passed"))
        has_triton = bool(judge_report.get("triton_kernels"))
        simulated = bool(dyn.get("triton_kernel_simulated", not has_triton))
        # Never stamp `sample` parity if a Triton kernel never actually executed on CPU!
        if not passed_dyn:
            pbt_kind = "counterexample"
        elif simulated:
            pbt_kind = "sample"
        else:
            pbt_kind = "unknown"
        cand = cand.record(
            stage="implementation",
            claim="triton_cpu_blackbox_pbt_parity",
            kind=pbt_kind,
            method="proofline.triton_judge.pbt",
            details={
                "passed": passed_dyn and simulated,
                "triton_kernel_simulated": simulated,
                "verdict": str(dyn.get("verdict", "")),
                "inferred_inputs": dyn.get("inferred_inputs"),
                "props_count": len(dyn.get("mined_properties") or []),
            },
            context_revision=context_revision,
        )
        ptx_audits = [oc for oc in (dyn.get("offline_ptx_audit") or []) if not oc.get("skipped")]
        if ptx_audits:
            cand = cand.record(
                stage="implementation",
                claim="triton_0gpu_ptxas_audit",
                kind="compiled",
                method="proofline.triton_offline_audit",
                details={"gpu": str(judge_report.get("gpu_target", "")), "kernels": ptx_audits},
                context_revision=context_revision,
            )

    esc = judge_report.get("backend_escalation")
    if isinstance(esc, Mapping):
        cand = cand.record(
            stage="schedule",
            claim="regime_backend_escalation_decision",
            kind="bound",
            method="proofline.backend_escalation",
            details=dict(esc),
            context_revision=context_revision,
        )
    return cand


def attach_cuda_judge_evidence(
    candidate: OptimizationCandidate,
    cuda_report: Mapping[str, Any],
    *,
    context_revision: str,
) -> OptimizationCandidate:
    """Attach typed `ScopedEvidence` records from `judge_cuda_file(...)` onto a descended CUDA `OptimizationCandidate`."""
    cand = candidate
    static_findings = list(cuda_report.get("static_findings") or [])
    high_static = [f for f in static_findings if f.get("severity") == "high"]

    cand = cand.record(
        stage="implementation",
        claim="cuda_static_safety_audit",
        kind="counterexample" if high_static else "static",
        method="proofline.cuda_judge.static",
        details={
            "ok": len(high_static) == 0,
            "high_count": len(high_static),
            "codes": [str(f.get("code", "")) for f in static_findings],
        },
        context_revision=context_revision,
    )

    nv = cuda_report.get("offline_nvcc") or {}
    if nv.get("nvcc_available"):
        ok_nv = bool(nv.get("ok"))
        cand = cand.record(
            stage="implementation",
            claim="cuda_0gpu_nvcc_ptxas_audit",
            kind="compiled" if ok_nv else "counterexample",
            method="proofline.cuda_judge.nvcc",
            details={
                "ok": ok_nv,
                "arch": nv.get("arch"),
                "kernels": list(nv.get("kernels") or []),
                "ptx_ops": dict(nv.get("ptx_ops") or {}),
                "error": nv.get("error"),
            },
            context_revision=context_revision,
        )
    return cand


def _extract_ptx_audits_from_candidate(candidate: OptimizationCandidate) -> list[dict[str, Any]]:
    for ev in reversed(candidate.evidence):
        if ev.kind == "compiled" and ev.stage == "implementation":
            d = ev.details.to_dict()
            if isinstance(d.get("kernels"), list):
                return d["kernels"]
    return []


def evaluate_candidate_descent(
    candidate: OptimizationCandidate,
    *,
    regime: str = "dev",
    measured_ms: float | None = None,
    floor_ms: float | None = None,
    step_share_pct: float | None = None,
    host_gap_pct: float | None = None,
    stalled_rounds: int = 2,
    kernel_shares: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate regime-aware Triton -> Gluon / CUDA C++ escalation directly from a candidate's compiled evidence."""
    ptx_audits = _extract_ptx_audits_from_candidate(candidate)
    uses_gluon = candidate.backend.lower() == "gluon" or (
        candidate.source is not None and ("@gluon.jit" in candidate.source or "gluon.jit" in candidate.source)
    )
    return decide_backend_escalation(
        regime=regime,
        ptx_audits=ptx_audits,
        measured_ms=measured_ms,
        floor_ms=floor_ms,
        step_share_pct=step_share_pct,
        host_gap_pct=host_gap_pct,
        stalled_triton_rounds=stalled_rounds,
        kernel_shares=kernel_shares,
        uses_gluon_already=uses_gluon,
    )


def descend_candidate_variant(
    candidate: OptimizationCandidate,
    *,
    target_backend: str,
    new_source: str,
    new_schedule: Mapping[str, Any] | None = None,
    entry_point: str | None = None,
) -> OptimizationCandidate:
    """Fork a candidate into a descended backend (`gluon`/`cuda`), auto-evicting stale implementation evidence."""
    changes: dict[str, Any] = {
        "backend": target_backend,
        "source": new_source,
        "entry_point": entry_point or candidate.entry_point,
    }
    if new_schedule is not None:
        changes["schedule"] = FrozenFacts(new_schedule)
    return candidate.variant(**changes)


def adjudicate_descent_keep(
    triton_candidate: OptimizationCandidate,
    descended_candidate: OptimizationCandidate,
    *,
    regime: str,
    passed_isolated_audit: bool,
    ci_low_speedup: float,
    ci_high_speedup: float,
    context_revision: str,
) -> tuple[OptimizationCandidate, dict[str, Any]]:
    """Record GPU paired-CI evidence and return either `descended_candidate` or rolled-back `triton_candidate`."""
    gate = evaluate_descent_keep_gate(
        regime=regime,
        passed_isolated_audit=passed_isolated_audit,
        ci_low_speedup=ci_low_speedup,
        ci_high_speedup=ci_high_speedup,
    )
    recorded = descended_candidate.record(
        stage="implementation",
        claim="p0_locked_descent_paired_ci",
        kind="measured_gpu" if gate["keep"] else "counterexample",
        method="proofline.descent_keep_gate",
        details=gate,
        context_revision=context_revision,
    )
    if gate["keep"]:
        return recorded, gate
    # Preserve the rejected candidate's counterexample revision in the returned decision payload.
    return triton_candidate, {
        **gate,
        "rejected_candidate_revision": recorded.revision,
        "rejected_evidence_revision": recorded.evidence[-1].revision,
    }
