"""Pure-CPU tests for Regime-Aware Backend Escalation (`backend_escalation.py`) and 0-GPU `cuda_judge.py`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from proofline.hardware.backend_escalation import (
    decide_backend_escalation,
    evaluate_descent_keep_gate,
    select_surgical_target,
)
from proofline.hardware.cuda_judge import (
    audit_cuda_source_static,
    extract_cuda_sources,
    format_cuda_agent_compact,
    judge_cuda_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )


def test_escalation_never_descends_from_unhealthy_triton() -> None:
    spilling = [{"name": "_k", "ok": True, "n_regs": 255, "n_spills": 52, "shared_bytes": 16384, "active_ctas_per_sm": 1, "limiter": "spills"}]
    res = decide_backend_escalation(regime="pretrain", ptx_audits=spilling, measured_ms=0.20, floor_ms=0.05, step_share_pct=30.0)
    assert res["recommended"] is False
    assert res["decision"] == "STAY_TRITON_FIX_SPILLS"

    low_occ = [{"name": "_k", "ok": True, "n_regs": 128, "n_spills": 0, "shared_bytes": 65536, "active_ctas_per_sm": 1, "limiter": "smem"}]
    res2 = decide_backend_escalation(regime="pretrain", ptx_audits=low_occ, measured_ms=0.20, floor_ms=0.05, step_share_pct=30.0)
    assert res2["recommended"] is False
    assert res2["decision"] == "STAY_TRITON_FIX_OCCUPANCY"


def test_escalation_regime_matrix_and_memory_floor_exception() -> None:
    healthy_tc = [
        {"name": "_stage1_wy", "ok": True, "n_regs": 96, "n_spills": 0, "shared_bytes": 32768, "active_ctas_per_sm": 2, "limiter": "warps", "ptx_ops": {"mma": 24, "cp_async": 0, "atom_global": 0, "bar_sync": 4}},
        {"name": "_stage2_scan", "ok": True, "n_regs": 48, "n_spills": 0, "shared_bytes": 8192, "active_ctas_per_sm": 4, "limiter": "warps", "ptx_ops": {"mma": 4, "cp_async": 0, "atom_global": 0, "bar_sync": 1}},
    ]

    # 1. Pretrain memory-bound op already at 98.7% HBM floor -> STAY IN TRITON!
    ce_near_floor = decide_backend_escalation(
        regime="pretrain", ptx_audits=healthy_tc, measured_ms=0.0958, floor_ms=0.0945, step_share_pct=12.0
    )
    assert ce_near_floor["recommended"] is False
    assert ce_near_floor["decision"] == "STAY_TRITON_NEAR_FLOOR"

    # 1b. Pretrain L2-resident op (<25us) already faster than HBM floor -> MUST STILL STAY IN TRITON!
    l2_fast = decide_backend_escalation(
        regime="pretrain", ptx_audits=healthy_tc, measured_ms=0.0139, floor_ms=0.0299, step_share_pct=12.0
    )
    assert l2_fast["recommended"] is False
    assert l2_fast["decision"] == "STAY_TRITON_NEAR_FLOOR"

    # 2. Pretrain low step-share (<5%) -> STAY IN TRITON!
    low_share = decide_backend_escalation(
        regime="pretrain", ptx_audits=healthy_tc, measured_ms=0.20, floor_ms=0.10, step_share_pct=2.1
    )
    assert low_share["recommended"] is False
    assert low_share["decision"] == "STAY_TRITON_LOW_STEP_SHARE"

    # 3. Pretrain major hotspot (>=5%, 1.45x residual, 0 cp.async) -> ESCALATE + surgical target!
    hot = decide_backend_escalation(
        regime="pretrain",
        ptx_audits=healthy_tc,
        measured_ms=0.145,
        floor_ms=0.100,
        step_share_pct=18.0,
        kernel_shares={"_stage1_wy": 62.0, "_stage2_scan": 38.0},
    )
    assert hot["recommended"] is True
    assert hot["target_backend"] == "gluon_or_cute_cuda"
    assert hot["surgical_target"]["kernel"] == "_stage1_wy"
    assert hot["min_keep_speedup"] == 1.05

    # 4. Dev regime: NEVER recommends CUDA C++ (only zero-build @gluon.jit when >1.5x residual)
    dev_mid = decide_backend_escalation(regime="dev", ptx_audits=healthy_tc, measured_ms=0.135, floor_ms=0.100)
    assert dev_mid["recommended"] is False
    dev_big = decide_backend_escalation(regime="dev", ptx_audits=healthy_tc, measured_ms=0.180, floor_ms=0.100, stalled_triton_rounds=2)
    assert dev_big["recommended"] is True
    assert dev_big["target_backend"] == "gluon"
    assert dev_big["target_rung"] == 1

    # 5. Local-serve sub-50us decode micro-kernel -> CUDA C++ microkernel / CUDA Graph!
    serve_micro = decide_backend_escalation(regime="local-serve", ptx_audits=healthy_tc[:1], measured_ms=0.032, floor_ms=0.029)
    assert serve_micro["recommended"] is True
    assert serve_micro["target_backend"] == "cuda_cpp_microkernel"


def test_keep_gate_enforces_audit_and_ci_threshold() -> None:
    r_fail = evaluate_descent_keep_gate(regime="pretrain", passed_isolated_audit=False, ci_low_speedup=1.30, ci_high_speedup=1.35)
    assert r_fail["keep"] is False and r_fail["verdict"] == "ROLLBACK_AUDIT_FAILED"

    r_noise = evaluate_descent_keep_gate(regime="local-serve", passed_isolated_audit=True, ci_low_speedup=1.04, ci_high_speedup=1.09)
    assert r_noise["keep"] is False and r_noise["verdict"] == "ROLLBACK_INSUFFICIENT_GAIN"

    r_win = evaluate_descent_keep_gate(regime="pretrain", passed_isolated_audit=True, ci_low_speedup=1.12, ci_high_speedup=1.18)
    assert r_win["keep"] is True and r_win["verdict"] == "KEEP_DESCENDED_BACKEND"


def test_cuda_judge_static_catches_deadlock_oob_bank_stride_and_inline_extract(tmp_path: Path) -> None:
    bad_cu = '''
__global__ void bad_k(float* out, const float* x, int N) {
    __shared__ float tile[32][32];
    int tid = threadIdx.x;
    if (tid < N) {
        tile[tid][0] = x[tid];
        __syncthreads();
    }
    out[tid] = tile[0][tid];
}
void launch(float* o, const float* x, int N) {
    bad_k<<<1, 32>>>(o, x, N);
}
'''
    st = audit_cuda_source_static(bad_cu)
    assert st["ok"] is False
    codes = {f["code"] for f in st["findings"]}
    assert "CUDA-SYNCTHREADS-IN-BRANCH" in codes
    assert "CUDA-SMEM-BANK-STRIDE" in codes
    assert "CUDA-NO-LAUNCH-BOUNDS" in codes
    assert "CUDA-MISSING-LAUNCH-CHECK" in codes

    # Inline Python extraction test
    py_file = tmp_path / "inline_demo.py"
    py_file.write_text(
        '''
PROOFLINE_CUDA_SRC = r"""
#include <cuda_fp16.h>
__global__ __launch_bounds__(256, 2) void vec_add(const float* a, const float* b, float* c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) c[idx] = a[idx] + b[idx];
}
"""
''',
        encoding="utf-8",
    )
    src, kind = extract_cuda_sources(py_file)
    assert kind == "py_const:PROOFLINE_CUDA_SRC"
    assert "vec_add" in src
    assert audit_cuda_source_static(src)["ok"] is True


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="nvcc not installed on this CI runner")
def test_cuda_judge_zero_gpu_nvcc_compile_ptxas_and_agent_json(tmp_path: Path) -> None:
    good_cu = tmp_path / "warp_rmsnorm.cu"
    good_cu.write_text(
        '''
#include <cuda_bf16.h>
#include <math.h>

__global__ __launch_bounds__(256, 2)
void warp_rmsnorm_res_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M, int N, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        float h = __bfloat162float(x[row * N + col]) + __bfloat162float(res[row * N + col]);
        ss += h * h;
    }
    unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss += __shfl_xor_sync(mask, ss, offset);
    }
    __shared__ float warp_ss[8];
    if ((tid & 31) == 0) warp_ss[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    if (tid < 8) tot = warp_ss[tid];
    for (int offset = 4; offset > 0; offset >>= 1) {
        tot += __shfl_xor_sync(mask, tot, offset);
    }
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf(tot / float(N) + eps);
    __syncthreads();
    float scale = inv_rms;
    for (int col = tid; col < N; col += blockDim.x) {
        float h = __bfloat162float(x[row * N + col]) + __bfloat162float(res[row * N + col]);
        float y = h * scale * __bfloat162float(w[col]);
        out[row * N + col] = __float2bfloat16(y);
    }
}
''',
        encoding="utf-8",
    )

    pr = _run_cli(["-m", "proofline.hardware.cuda_judge", str(good_cu), "--gpu", "rtx5090"])
    assert pr.returncode == 0, pr.stderr + pr.stdout
    data = json.loads(pr.stdout)
    assert data["ok"] is True and data["verdict"] == "READY_FOR_GPU"
    assert data["nvcc"] is True
    assert len(data["ptx"]) == 1
    assert data["ptx"][0]["spills"] == 0
    assert data["ptx"][0]["ctas"] >= 2
    assert data["ptx_ops"].get("shfl_sync", 0) > 0
    assert len(pr.stdout.strip()) / 4.0 <= 250

    # Syntax-broken .cu kernel must be blocked at 0-GPU nvcc stage
    broken_cu = tmp_path / "broken.cu"
    broken_cu.write_text(
        '''
__global__ __launch_bounds__(128, 2) void bad_syntax(float* x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = undeclared_symbol_xyz;
}
''',
        encoding="utf-8",
    )
    pr_bad = _run_cli(["-m", "proofline.hardware.cuda_judge", str(broken_cu), "--gpu", "rtx5090"])
    assert pr_bad.returncode == 1
    bad_data = json.loads(pr_bad.stdout)
    assert bad_data["ok"] is False
    assert any(b["code"] == "NVCC_COMPILE_ERROR" for b in bad_data["blockers"])


def test_triton_judge_cli_emits_regime_escalation_signal(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    ref_p = tmp_path / "ref.py"
    cand_p = tmp_path / "cand.py"
    ref_p.write_text("import torch\ndef f(x):\n    M, N = x.shape\n    return x * 2.0\n", encoding="utf-8")
    cand_p.write_text(
        '''
import torch, triton, triton.language as tl
@triton.jit
def _k(x_ptr, y_ptr, sx0, sx1, sy0, sy1, N, B: tl.constexpr):
    r = tl.program_id(0)
    o = tl.arange(0, B)
    m = o < N
    x = tl.load(x_ptr + r * sx0 + o * sx1, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + r * sy0 + o * sy1, x * 2.0, mask=m)
def f(x):
    M, N = x.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    _k[(M,)](x, y, x.stride(0), x.stride(1), y.stride(0), y.stride(1), N, B=triton.next_power_of_2(N), num_warps=4, num_stages=2)
    return y
''',
        encoding="utf-8",
    )
    pr = _run_cli([
        "-m", "proofline.hardware.triton_judge", str(cand_p), "--ref", str(ref_p),
        "--gpu", "rtx5090", "--regime", "local-serve", "--measured-ms", "0.025", "--floor-ms", "0.020",
    ])
    assert pr.returncode == 0, pr.stderr + pr.stdout
    data = json.loads(pr.stdout)
    assert data["ok"] is True
    assert data["escalate"]["rec"] is True
    assert data["escalate"]["target"] == "cuda_cpp_microkernel"
