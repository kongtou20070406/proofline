"""End-to-end tests for `proofline.host.agent_bridge` uniting 0-LLM synthesis, 0-GPU judges & OptimizationCandidate."""

from __future__ import annotations

import shutil
from pathlib import Path

from proofline.hardware.cuda_judge import judge_cuda_file
from proofline.host.agent_bridge import (
    adjudicate_descent_keep,
    attach_cuda_judge_evidence,
    attach_triton_judge_evidence,
    candidate_from_synthesis,
    descend_candidate_variant,
    evaluate_candidate_descent,
)
from proofline.optimization.problem import ObservationContract, OptimizationProblem


def _demo_problem() -> OptimizationProblem:
    return OptimizationProblem(
        program_revision="prog:demo_deltanet_v1",
        domain=("wl:2k_bf16", "wl:4k_bf16"),
        constraint_revision="hw:rtx5090_l0_2835mhz",
        semantics=ObservationContract(atol=3e-2, rtol=2e-2),
        objective="latency_us",
    )


def test_agent_bridge_lifecycle_synthesis_to_descent_and_keep_gate(tmp_path: Path) -> None:
    prob = _demo_problem()
    src_p = tmp_path / "dn_opt.py"
    src_p.write_text("def gated_deltanet_fwd(q, k, v, beta, g):\n    return q\n", encoding="utf-8")

    synth_report = {
        "ok": True,
        "verdict": "SYNTHESIZED_READY",
        "family": "gated_deltanet",
        "fn": "gated_deltanet_fwd",
        "gpu": "rtx5090",
        "out": str(src_p),
        "sched": "dn_wy_c64_bv16_w4_s1",
        "pruned": "1/2",
        "ptx": {"regs": 120, "spills": 0, "smem_b": 16384, "ctas": 2, "occ_pct": 50.0, "limiter": "warps"},
        "cpu_verified": True,
        "props_verified": 4,
    }
    cand0 = candidate_from_synthesis(prob, "wl:2k_bf16", synth_report, context_revision="0gpu:rtx5090")
    assert "ptx" not in cand0.schedule.to_dict()
    cand0 = cand0.record(
        stage="algorithm",
        claim="wy_nilpotent_exact_inverse",
        kind="algebraic_proof",
        method="lean4.wy_block_inv",
        details={"nilpotent_order": 16},
    )

    # Unexecuted Triton kernel must NOT receive `sample` parity evidence!
    unexec_judge = {
        "gpu_target": "rtx5090",
        "triton_kernels": ["_dn_stage1_wy_kernel"],
        "static_z3_findings": [],
        "dynamic_and_ptx": {"passed": True, "triton_kernel_simulated": False, "verdict": "PASS", "offline_ptx_audit": []},
    }
    cand_unexec = attach_triton_judge_evidence(cand0, unexec_judge, context_revision="0gpu:unexec")
    assert any(ev.claim == "triton_cpu_blackbox_pbt_parity" and ev.kind == "unknown" for ev in cand_unexec.evidence)

    fake_judge = {
        "gpu_target": "rtx5090",
        "triton_kernels": ["_dn_stage1_wy_kernel", "_dn_stage2_scan_kernel"],
        "ready_for_gpu": True,
        "static_z3_findings": [],
        "dynamic_and_ptx": {
            "passed": True,
            "triton_kernel_simulated": True,
            "verdict": "PASS",
            "inferred_inputs": "auto_inferred",
            "mined_properties": ["noncontig", "immutable", "hard_reset"],
            "offline_ptx_audit": [
                {"name": "_dn_stage1_wy_kernel", "ok": True, "n_regs": 120, "n_spills": 0, "shared_bytes": 16384, "active_ctas_per_sm": 2, "limiter": "warps", "ptx_ops": {"mma": 18, "cp_async": 0, "atom_global": 0, "bar_sync": 3}},
                {"name": "_dn_stage2_scan_kernel", "ok": True, "n_regs": 56, "n_spills": 0, "shared_bytes": 8192, "active_ctas_per_sm": 4, "limiter": "warps", "ptx_ops": {"mma": 4, "cp_async": 0, "atom_global": 0, "bar_sync": 1}},
            ],
        },
    }
    cand1 = attach_triton_judge_evidence(cand0, fake_judge, context_revision="0gpu:rtx5090")
    assert any(ev.kind == "compiled" and ev.method == "proofline.triton_offline_audit" for ev in cand1.evidence)

    esc_dev = evaluate_candidate_descent(cand1, regime="dev", measured_ms=0.1257, floor_ms=0.095)
    assert esc_dev["recommended"] is False

    esc_pre = evaluate_candidate_descent(
        cand1,
        regime="pretrain",
        measured_ms=0.1257,
        floor_ms=0.095,
        step_share_pct=14.0,
        kernel_shares={"_dn_stage1_wy_kernel": 58.0, "_dn_stage2_scan_kernel": 26.0},
    )
    assert esc_pre["recommended"] is True
    assert esc_pre["surgical_target"]["kernel"] == "_dn_stage1_wy_kernel"

    cuda_src = '''
__global__ __launch_bounds__(256, 2) void stage1_wy_cuda(float* out, const float* x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = x[i];
}
'''
    cand_cuda = descend_candidate_variant(
        cand1,
        target_backend="cuda",
        new_source=cuda_src,
        new_schedule={"schedule_id": "surgical_stage1_cuda", "threads": 256},
    )
    assert cand_cuda.algorithm_revision == cand1.algorithm_revision
    assert cand_cuda.implementation_revision != cand1.implementation_revision
    assert any(ev.claim == "wy_nilpotent_exact_inverse" for ev in cand_cuda.evidence)
    assert not any(ev.stage == "implementation" for ev in cand_cuda.evidence)

    cu_p = tmp_path / "stage1.cu"
    cu_p.write_text(cuda_src, encoding="utf-8")
    cuda_rep = judge_cuda_file(cu_p, gpu_preset="rtx5090")
    cand_cuda = attach_cuda_judge_evidence(cand_cuda, cuda_rep, context_revision="0gpu:rtx5090")
    assert any(ev.claim == "cuda_static_safety_audit" for ev in cand_cuda.evidence)
    if shutil.which("nvcc"):
        assert any(ev.claim == "cuda_0gpu_nvcc_ptxas_audit" and ev.kind == "compiled" for ev in cand_cuda.evidence)

    # Keep-Best gate: NaN / insufficient gain roll back and preserve counterexample revision
    w_nan, g_nan = adjudicate_descent_keep(
        cand1, cand_cuda, regime="pretrain", passed_isolated_audit=True,
        ci_low_speedup=float("nan"), ci_high_speedup=float("nan"), context_revision="gpu:rtx5090_p0",
    )
    assert g_nan["keep"] is False and g_nan["verdict"] == "ROLLBACK_INVALID_CI" and w_nan.revision == cand1.revision
    assert "rejected_evidence_revision" in g_nan

    w_rb, g_rb = adjudicate_descent_keep(
        cand1, cand_cuda, regime="pretrain", passed_isolated_audit=True,
        ci_low_speedup=1.02, ci_high_speedup=1.04, context_revision="gpu:rtx5090_p0",
    )
    assert g_rb["keep"] is False and w_rb.revision == cand1.revision

    w_ok, g_ok = adjudicate_descent_keep(
        cand1, cand_cuda, regime="pretrain", passed_isolated_audit=True,
        ci_low_speedup=1.14, ci_high_speedup=1.18, context_revision="gpu:rtx5090_p0",
    )
    assert g_ok["keep"] is True and w_ok.backend == "cuda"
    assert any(ev.kind == "measured_gpu" for ev in w_ok.evidence)
