"""
training_and_concurrency -- Full 6-Stage Training Step Saturation Planner, Multi-Program /
                            Multi-Seed Concurrent Roofline Lower Bounds, Residual GPU Envelopes,
                            and Formal Z3 + Lean 4 Multi-Stream Conservation Proofs.

Addresses two coupled real-world questions under an explicit idealized roofline/scheduling model:
  1. Single-Job Training Saturation (`analyze_training_saturation`):
     - Full 6-stage training step model: Forward + Backward (dX/dW) + Saved-Activation/Remat +
       Gradient Clipping + Optimizer State Update (`AdamW` fused vs unfused, 8-bit, SGD) +
       Host-to-Device (`H2D`) Data Pipeline overlap.
     - Exact linear VRAM budget `V_static(params, grads, master_fp32, opt_states) + B * A_sample`:
       computes maximum safe micro-batch `B_max_vram_store` / `B_max_vram_remat` (avoiding WDDM
       shared-memory PCIe paging), compute-saturating micro-batch `B_saturation`, net throughput
       gain/loss of activation checkpointing, optimal `grad_accum_steps`, and minimum DataLoader
       throughput required to prevent GPU starvation.
  2. Multi-Program / Multi-Seed Concurrent Execution (`analyze_concurrent_workloads`,
     `sweep_optimal_job_packing`, `residual_gpu_envelope`, `prove_concurrent_makespan_z3`,
     `emit_concurrent_lean4_certificate`):
     - Models `P` homogeneous or heterogeneous workloads sharing one GPU's Tensor Cores, FP32 ALUs,
       SFUs, HBM bandwidth, L2 cache capacity, VRAM capacity, and PCIe link.
     - Captures orthogonal compute+memory overlap (`T_conc < sum T_solo`), same-unit contention,
       L2 cache co-residency vs cross-job eviction cliff, VRAM sum-overflow PCIe paging cliff
       (`concurrent_slower_than_serial`), and multi-process vs single-process `vmap` / shared-weight
       packing (`P*` optimal concurrency when scientific fairness locks single-job `batch_size`).
"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

from .autodiff_bounds import dag_from_torch_module, evaluate_dag_bounds
from .devices import GPU, GPU_PRESETS, dtype_bytes
from .formal_prover import _find_lean_bin
from .llm_moe import LLMConfig, LLMQuantSpec, analyze_llm_generation
from .meter import _parse_dtype, analyze
from .lean_utils import safe_lean_ident as _safe_id
from .lean_utils import write_and_verify_lean
from .microarch import _raw_unit_flops
from .recurrent_and_gap import _scale_batch_spec


def _host_bw_gbs(device: GPU) -> float:
    val = getattr(device, "host_bw_gbs", None)
    return float(val) if (val is not None and float(val) > 0.0) else 56.0


def _spill_bw_gbs(device: GPU) -> float:
    hbw = _host_bw_gbs(device)
    if getattr(device, "unified_memory", False):
        return min(hbw, 7.0)
    return hbw


def _dag_saved_act_bytes(dag: Any, phase: str = "train") -> float:
    if phase == "forward":
        return max(
            (float(n.act_save_bytes) + float(n.attrs.get("out_bytes", 0.0)) for n in dag.nodes),
            default=float(dag.input_bytes + dag.output_bytes),
        )
    return sum(float(n.act_save_bytes) for n in dag.nodes if (n.requires_grad_in or n.requires_grad_param))


def _dag_train_eager_s(dag: Any, ev_store: dict[str, Any], device: GPU) -> float:
    n_bwd_launches = sum(
        (1 if n.requires_grad_in else 0) + (1 if n.requires_grad_param else 0)
        for n in dag.nodes
    )
    return float(ev_store["T_stage_floor_us"]) * 1e-6 + float(len(dag.nodes) + n_bwd_launches) * float(device.eager_tau)


def _opt_bytes_and_traffic_per_param(
    optimizer: str,
    elem_bytes: float,
    mixed_precision_master_fp32: bool,
) -> tuple[float, float, float]:
    """Return `(opt_state_vram_B_per_param, compulsory_step_hbm_B_per_param, alu_flops_per_param)`."""
    opt = optimizer.lower().strip()
    b_grad = max(2.0, float(elem_bytes))
    has_master = bool(mixed_precision_master_fp32 and elem_bytes < 4.0)
    b_master = 4.0 if has_master else 0.0

    if opt == "adamw":
        # State: FP32 m (4B) + FP32 v (4B) [+ FP32 master (4B) if BF16/FP16 AMP]
        # Step HBM R/W: read+write m (8B) + read+write v (8B) + read grad (b_grad) +
        #               (read+write master 8B + write compute param elem_bytes if AMP else read+write param 8B)
        vram_b = 8.0 + b_master
        step_rw = 16.0 + b_grad + (8.0 + elem_bytes if has_master else 2.0 * elem_bytes)
        return vram_b, step_rw, 12.0
    if opt in ("adamw_8bit", "adam8bit"):
        vram_b = 2.0 + b_master
        step_rw = 4.0 + b_grad + (8.0 + elem_bytes if has_master else 2.0 * elem_bytes)
        return vram_b, step_rw, 14.0
    if opt in ("sgd_momentum", "sgdm", "lion"):
        vram_b = 4.0 + b_master
        step_rw = 8.0 + b_grad + (8.0 + elem_bytes if has_master else 2.0 * elem_bytes)
        return vram_b, step_rw, 6.0
    if opt in ("sgd", "none"):
        vram_b = b_master if opt == "sgd" else 0.0
        step_rw = (b_grad + (8.0 + elem_bytes if has_master else 2.0 * elem_bytes)) if opt == "sgd" else 0.0
        return vram_b, step_rw, (2.0 if opt == "sgd" else 0.0)
    # Default (`muon` / second-order / custom): momentum buffer + orthogonalization ~12B state
    vram_b = 8.0 + b_master
    step_rw = 16.0 + b_grad + (8.0 + elem_bytes if has_master else 2.0 * elem_bytes)
    return vram_b, step_rw, 16.0


@dataclass(frozen=True)
class ConcurrentWorkloadSpec:
    """Hardware resource profile of a single job/stream invocation on shared accelerator hardware."""

    name: str
    dtype: str = "bf16"
    phase: str = "train"
    batch_size: int = 1
    W_tc_flops: float = 0.0
    W_alu_flops: float = 0.0
    W_sfu_flops: float = 0.0
    Q_hbm_cold_bytes: float = 0.0
    Q_l2_reused_bytes: float = 0.0
    Q_shared_weight_bytes: float = 0.0
    Q_pcie_bytes: float = 0.0
    l2_working_set_bytes: float = 0.0
    peak_vram_bytes: float = 0.0
    shared_static_vram_bytes: float = 0.0
    T_crit_solo_s: float = 0.0
    T_eager_solo_s: float = 0.0
    n_kernels: int = 1
    mean_sm_occupancy: float = 1.0


def workload_from_module(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    name: str | None = None,
    dtype: Any = "bf16",
    phase: str = "train",
    optimizer: str = "adamw",
    fused_optimizer: bool = True,
    grad_accum_steps: int = 1,
    mixed_precision_master_fp32: bool = True,
) -> ConcurrentWorkloadSpec:
    """Build a zero-GPU `ConcurrentWorkloadSpec` directly from a PyTorch `nn.Module`."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    tdt = _parse_dtype(dtype)
    dt_str = str(tdt).replace("torch.", "")
    b_elem = float(dtype_bytes(dt_str))
    is_fp32_compute = dt_str in ("float32", "fp32", "float64", "fp64")

    m_rep = analyze(model, example_input, device, quiet=True, dtype=tdt)
    dag = dag_from_torch_module(
        model, example_input, dtype=tdt, gpu=device, input_requires_grad=(phase != "forward")
    )
    ev = evaluate_dag_bounds(dag, device, phase="forward" if phase == "forward" else "train_store")

    # Infer leading batch size from example_input
    b_sz = 1
    if torch.is_tensor(example_input) and example_input.dim() >= 1:
        b_sz = max(1, int(example_input.shape[0]))
    elif isinstance(example_input, (tuple, list)) and example_input:
        if all(isinstance(x, int) and not isinstance(x, bool) for x in example_input):
            b_sz = max(1, int(example_input[0]))
        elif torch.is_tensor(example_input[0]) and example_input[0].dim() >= 1:
            b_sz = max(1, int(example_input[0].shape[0]))

    # 3-unit FLOP split across forward (+ backward if training)
    w_tc = 0.0
    w_alu = 0.0
    w_sfu = 0.0
    occ_sum = 0.0
    occ_cnt = 0
    n_sm = max(1, int(device.sm_count))

    for node in dag.nodes:
        ntc, nalu, nsfu = _raw_unit_flops(node)
        mult = 1.0
        if phase != "forward" and node.W_fwd > 0:
            bwd_w = (node.W_bwd_dx if node.requires_grad_in else 0.0) + node.W_bwd_dw
            mult = 1.0 + (bwd_w / max(node.W_fwd, 1e-12))
        if is_fp32_compute:
            # Pure IEEE FP32 GEMM/Conv executes on FP32 SIMT/ALU pipelines (`F_fp32`), not BF16 Tensor Cores
            w_alu += (ntc + nalu) * mult
            w_sfu += nsfu * mult
        else:
            w_tc += ntc * mult
            w_alu += nalu * mult
            w_sfu += nsfu * mult

        if node.kind == "gemm" and all(k in node.attrs for k in ("m", "n")):
            ctas = math.ceil(int(node.attrs["m"]) / 64) * math.ceil(int(node.attrs["n"]) / 64) * int(node.attrs.get("batch", 1))
            occ_sum += min(1.0, float(ctas) / float(n_sm))
            occ_cnt += 1

    mean_occ = (occ_sum / occ_cnt) if occ_cnt > 0 else 1.0

    p_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    p_total = sum(int(p.numel()) for p in model.parameters())
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
    n_param_tensors = sum(1 for p in model.parameters() if p.requires_grad)

    q_fwd_total = float(m_rep["Q_fused_MB"]) * 1e6
    q_l2_hit = float(m_rep["repeated_param_MB"]) * 1e6 if bool(m_rep["l2_recurrent_resident"]) else 0.0
    q_fwd_cold = max(0.0, q_fwd_total - q_l2_hit)
    l2_ws = float(p_total) * b_elem + max(0.0, q_fwd_cold * 0.25)

    if phase == "forward":
        q_hbm_cold = q_fwd_cold
        q_l2_reused = q_l2_hit
        q_shared_w = float(p_total) * b_elem
        peak_vram = float(p_total) * b_elem + float(buf_bytes) + _dag_saved_act_bytes(dag, "forward")
        shared_static_vram = float(p_total) * b_elem + float(buf_bytes)
        q_pcie = 0.0 if getattr(device, "unified_memory", False) else float(dag.input_bytes)
        t_solo_s = float(m_rep["T_stage_l2_recurrent_us"]) * 1e-6
        t_eager_s = float(m_rep["T_eager_us"]) * 1e-6
        n_kern = int(m_rep["n_kernels"])
    else:
        g_acc = max(1, int(grad_accum_steps))
        b_grad = max(2.0, b_elem)
        opt_vram_per_p, opt_rw_per_p, opt_flops_per_p = _opt_bytes_and_traffic_per_param(
            optimizer, b_elem, mixed_precision_master_fp32
        )
        # Grad clip + Optimizer amortized by 1 / g_acc
        opt_hbm = float(p_trainable) * (opt_rw_per_p + 2.0 * b_grad) / float(g_acc)
        if not fused_optimizer:
            opt_hbm *= 1.6
        w_alu += float(p_trainable) * (opt_flops_per_p + 5.0) / float(g_acc)

        q_bwd_store = sum(float(n.Q_bwd_store) for n in dag.nodes)
        q_hbm_cold = q_fwd_cold + max(0.0, q_bwd_store - q_l2_hit) + opt_hbm
        q_l2_reused = 2.0 * q_l2_hit
        q_shared_w = 0.0  # Independent training seeds update separate weights/gradients
        static_vram = float(p_total) * b_elem + float(buf_bytes) + float(p_trainable) * (b_grad + opt_vram_per_p)
        act_vram = _dag_saved_act_bytes(dag, "train")
        peak_vram = static_vram + act_vram
        shared_static_vram = 0.0
        q_pcie = 0.0 if getattr(device, "unified_memory", False) else float(dag.input_bytes)
        tau_g = float(device.tau_graph)
        tau_e = float(device.eager_tau)
        opt_t_s = (opt_hbm / float(device.BW)) + (tau_g * 3.0 if fused_optimizer else tau_e * 4.0 * max(1, n_param_tensors)) / float(g_acc)
        t_solo_s = float(ev["T_stage_floor_us"]) * 1e-6 + opt_t_s
        n_kern = int(m_rep["n_kernels"]) * 3 + (3 if fused_optimizer else 4 * max(1, n_param_tensors))
        t_eager_s = _dag_train_eager_s(dag, ev, device) + opt_t_s

    return ConcurrentWorkloadSpec(
        name=name or model.__class__.__name__,
        dtype=dt_str,
        phase=phase,
        batch_size=b_sz,
        W_tc_flops=w_tc,
        W_alu_flops=w_alu,
        W_sfu_flops=w_sfu,
        Q_hbm_cold_bytes=q_hbm_cold,
        Q_l2_reused_bytes=q_l2_reused,
        Q_shared_weight_bytes=q_shared_w,
        Q_pcie_bytes=q_pcie,
        l2_working_set_bytes=l2_ws,
        peak_vram_bytes=peak_vram,
        shared_static_vram_bytes=shared_static_vram,
        T_crit_solo_s=t_solo_s,
        T_eager_solo_s=t_eager_s,
        n_kernels=max(1, n_kern),
        mean_sm_occupancy=mean_occ,
    )


def workload_from_llm(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str = "w4a16",
    phase: str = "decode",
    prompt_len: int = 4096,
    gen_len: int = 1,
    batch_size: int = 1,
) -> ConcurrentWorkloadSpec:
    """Build a `ConcurrentWorkloadSpec` for an LLM Prefill or single-step Decode stream."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    rep = analyze_llm_generation(
        cfg, device, prompt_len=prompt_len, gen_len=max(1, gen_len), batch_size=batch_size, quant=quant
    )
    vram_b = float(rep["vram_total_min_GB"]) * 1e9
    w_bytes = float(rep["vram_weights_GB"]) * 1e9
    if phase == "prefill":
        w_tc = float(rep["W_prefill_GFLOP"]) * 1e9
        q_hbm = float(rep["Q_prefill_MB"]) * 1e6
        t_s = float(rep["TTFT_ms"]) * 1e-3
    else:
        steps = max(1, int(gen_len))
        w_tc = (float(rep["W_decode_total_GFLOP"]) * 1e9) / steps
        q_hbm = (float(rep["Q_decode_total_MB"]) * 1e6) / steps
        t_s = float(rep["TPOT_mean_ms"]) * 1e-3
    return ConcurrentWorkloadSpec(
        name=f"{cfg.name}:{phase}",
        dtype="bf16",
        phase="forward",
        batch_size=batch_size,
        W_tc_flops=w_tc * 0.97,
        W_alu_flops=w_tc * 0.02,
        W_sfu_flops=w_tc * 0.01,
        Q_hbm_cold_bytes=q_hbm,
        Q_l2_reused_bytes=0.0,
        Q_shared_weight_bytes=float(rep["Q_weights_per_step_MB"]) * 1e6,
        Q_pcie_bytes=0.0,
        l2_working_set_bytes=q_hbm,
        peak_vram_bytes=vram_b,
        shared_static_vram_bytes=w_bytes,
        T_crit_solo_s=t_s,
        T_eager_solo_s=t_s * 1.08,
        n_kernels=2 * int(cfg.n_layers) + 1,
        mean_sm_occupancy=0.35 if (phase != "prefill" and batch_size <= 4) else 0.9,
    )


def residual_gpu_envelope(
    gpu: GPU | None = None,
    *,
    used_vram_gb: float = 0.0,
    tc_util_pct: float = 0.0,
    alu_util_pct: float | None = None,
    sfu_util_pct: float = 0.0,
    bw_util_pct: float = 0.0,
    pcie_util_pct: float = 0.0,
    l2_clobbered: bool = False,
) -> GPU:
    """Compute the remaining effective `GPU` envelope when background processes occupy
    a fraction of compute/bandwidth and `used_vram_gb` of device memory.
    """
    base = gpu or GPU_PRESETS["rtx5090_measured"]
    alu_u = tc_util_pct if alu_util_pct is None else alu_util_pct

    def _rem(pct: float) -> float:
        return max(0.02, 1.0 - max(0.0, min(98.0, float(pct))) / 100.0)

    rem_vram = max(0.1, float(base.vram_gb) - max(0.0, float(used_vram_gb)))
    rem_usable = (
        max(0.1, float(base.usable_vram_gb) - max(0.0, float(used_vram_gb)))
        if base.usable_vram_gb is not None
        else None
    )
    base_l2_gbs = float(base.l2_bw_gbs) if base.l2_bw_gbs is not None else (float(base.BW) / 1e9)
    return dataclasses.replace(
        base,
        name=f"{base.name}-residual({rem_vram:.1f}GB)",
        F=float(base.F) * _rem(tc_util_pct),
        F_fp32=float(base.peak_flops("fp32")) * _rem(alu_u),
        F_sfu=float(base.sfu_flops()) * _rem(sfu_util_pct),
        BW=float(base.BW) * _rem(bw_util_pct),
        l2_bw_gbs=(float(base.BW) / 1e9 * _rem(bw_util_pct)) if l2_clobbered else base_l2_gbs * _rem(bw_util_pct * 0.5),
        sram_bytes=0.0 if l2_clobbered else float(base.sram_bytes),
        vram_gb=rem_vram,
        usable_vram_gb=rem_usable,
        host_bw_gbs=_host_bw_gbs(base) * _rem(pcie_util_pct),
    )


def analyze_concurrent_workloads(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    *,
    mode: str = "multiprocess",
    vram_reserve_gib: float = 1.5,
    cuda_context_mib_per_extra_proc: float = 300.0,
) -> dict[str, Any]:
    """Compute exact 5-unit conservation + L2/VRAM capacity-cliff lower bounds for `P` concurrent jobs.

    `mode`:
      - `"multiprocess"`: `P` OS processes (separate weights/VRAM, `+(P-1)*context` MiB, no cross-process weight sharing).
      - `"shared_process_packed"`: Single process (`vmap` / grouped multi-seed / continuous batching:
        1 CUDA context, coalesced kernel launches, shared static weights for same-model inference).
    """
    if not workloads:
        raise ValueError("workloads must be non-empty")
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    p_cnt = len(workloads)
    gib = float(1024**3)
    mib = float(1024**2)

    f_tc = float(device.peak_flops("bf16"))
    f_alu = float(device.peak_flops("fp32"))
    f_sfu = float(device.sfu_flops())
    bw_hbm = float(device.BW)
    bw_l2 = float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9
    l2_cap = float(getattr(device, "sram_bytes", 0.0) or 0.0)
    bw_pcie = max(1e9, _spill_bw_gbs(device) * 1e9)
    usable_vram_b = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)

    # 1. Check L2 co-residency cliff across all concurrent active working sets
    total_l2_ws = sum(float(w.l2_working_set_bytes) for w in workloads)
    any_l2_reused = any(w.Q_l2_reused_bytes > 0 for w in workloads)
    l2_thrashing = bool(any_l2_reused and (l2_cap <= 0.0 or total_l2_ws > 0.85 * l2_cap))

    # 2. Check VRAM sum-capacity vs PCIe shared-memory paging cliff
    is_shared_proc = mode == "shared_process_packed"
    same_name_fwd = is_shared_proc and len({(w.name, w.phase) for w in workloads}) == 1 and workloads[0].phase == "forward"

    if is_shared_proc:
        ctx_overhead_b = 0.0
        if same_name_fwd and p_cnt > 1:
            # Share static model weights once across all P requests
            base_static = float(workloads[0].shared_static_vram_bytes)
            dyn_sum = sum(max(0.0, float(w.peak_vram_bytes) - float(w.shared_static_vram_bytes)) for w in workloads)
            total_vram_b = base_static + dyn_sum
        else:
            total_vram_b = sum(float(w.peak_vram_bytes) for w in workloads)
    else:
        eff_ctx_mib = 32.0 if (getattr(device, "unified_memory", False) and cuda_context_mib_per_extra_proc == 300.0) else float(cuda_context_mib_per_extra_proc)
        ctx_overhead_b = float(max(0, p_cnt - 1)) * eff_ctx_mib * mib
        total_vram_b = sum(float(w.peak_vram_bytes) for w in workloads) + ctx_overhead_b

    vram_spill_bytes = max(0.0, total_vram_b - usable_vram_b)
    vram_cliff_triggered = vram_spill_bytes > 0.0

    # 3. Aggregate per-unit work & memory bytes
    w_tc_tot = sum(float(w.W_tc_flops) for w in workloads)
    w_alu_tot = sum(float(w.W_alu_flops) for w in workloads)
    w_sfu_tot = sum(float(w.W_sfu_flops) for w in workloads)

    q_hbm_tot = 0.0
    q_l2_tot = 0.0
    for idx, w in enumerate(workloads):
        q_cold = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and idx > 0:
            q_cold = max(0.0, q_cold - float(w.Q_shared_weight_bytes))
        if l2_thrashing:
            q_hbm_tot += q_cold + float(w.Q_l2_reused_bytes)
        else:
            q_hbm_tot += q_cold
            q_l2_tot += float(w.Q_l2_reused_bytes)

    q_pcie_tot = sum(float(w.Q_pcie_bytes) for w in workloads) + vram_spill_bytes

    t_crit_max_s = max(float(w.T_crit_solo_s) for w in workloads)
    # Note: if shared_process_packed merges identical forward weight reads, single-batch critical path can drop below solo unbatched!
    if same_name_fwd and p_cnt > 1:
        t_crit_max_s = min(t_crit_max_s, max(w_tc_tot / f_tc, q_hbm_tot / bw_hbm, float(workloads[0].n_kernels) * float(device.tau_graph)))

    t_tc_s = w_tc_tot / max(f_tc, 1e-12)
    t_alu_s = w_alu_tot / max(f_alu, 1e-12)
    t_sfu_s = w_sfu_tot / max(f_sfu, 1e-12)
    t_hbm_s = q_hbm_tot / max(bw_hbm, 1e-12) + (q_l2_tot / max(bw_l2, bw_hbm) if q_l2_tot > 0 else 0.0)
    t_pcie_s = q_pcie_tot / max(bw_pcie, 1e-12)

    roofs_us = {
        "critical_path": t_crit_max_s * 1e6,
        "tensor_core": t_tc_s * 1e6,
        "fp32_alu": t_alu_s * 1e6,
        "sfu": t_sfu_s * 1e6,
        "hbm_bandwidth": t_hbm_s * 1e6,
        "pcie_and_vram_spill": t_pcie_s * 1e6,
    }
    dominant_bottleneck, t_conc_us = max(roofs_us.items(), key=lambda kv: kv[1])

    t_serial_sum_us = sum(float(w.T_crit_solo_s) for w in workloads) * 1e6
    speedup_vs_serial = t_serial_sum_us / max(t_conc_us, 1e-12)
    slower_than_serial = t_conc_us > t_serial_sum_us * 1.001
    total_samples = sum(int(w.batch_size) for w in workloads)

    # Eager / launch-adjusted estimate: `shared_process_packed` (`vmap` / batched) issues 1 combined launch stream
    # whereas `multiprocess` issues `sum(n_kernels)` launches across P OS contexts!
    tau_e_us = float(device.eager_tau) * 1e6
    launch_est_us = (
        float(workloads[0].n_kernels) * tau_e_us
        if is_shared_proc
        else sum(float(w.n_kernels) for w in workloads) * tau_e_us
    )
    t_eager_conc_est_us = t_conc_us + launch_est_us

    return {
        "device": device.name,
        "mode": mode,
        "n_workloads": p_cnt,
        "total_samples_per_round": total_samples,
        "T_serial_queue_us": round(t_serial_sum_us, 3),
        "T_concurrent_floor_us": round(t_conc_us, 3),
        "T_eager_concurrent_est_us": round(t_eager_conc_est_us, 3),
        "speedup_vs_serial_x": round(speedup_vs_serial, 3),
        "slower_than_serial": slower_than_serial,
        "dominant_shared_bottleneck": dominant_bottleneck,
        "l2_thrashing_cliff_triggered": l2_thrashing,
        "vram_spill_cliff_triggered": vram_cliff_triggered,
        "total_peak_vram_GiB": round(total_vram_b / gib, 3),
        "usable_vram_GiB": round(usable_vram_b / gib, 3),
        "vram_spill_GiB": round(vram_spill_bytes / gib, 3),
        "aggregate_samples_per_sec_ceiling": round(1e6 * float(total_samples) / max(t_conc_us, 1e-9), 2),
        "aggregate_samples_per_sec_eager_est": round(1e6 * float(total_samples) / max(t_eager_conc_est_us, 1e-9), 2),
        "unit_roofs_us": {k: round(v, 3) for k, v in roofs_us.items()},
    }


def sweep_optimal_job_packing(
    single_job: ConcurrentWorkloadSpec,
    gpu: GPU | None = None,
    *,
    max_jobs: int = 12,
    vram_reserve_gib: float = 1.5,
) -> dict[str, Any]:
    """Sweep `P = 1 .. max_jobs` identical locked-hyperparameter jobs (e.g. multi-seed FP32 runs)
    comparing sequential queueing, multi-process co-scheduling, and single-process `vmap` packing.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    rows: list[dict[str, Any]] = []
    best_mp_p = 1
    best_mp_tps = 0.0
    best_pack_p = 1
    best_pack_tps = 0.0

    for p in range(1, max(1, int(max_jobs)) + 1):
        jobs = [single_job] * p
        mp = analyze_concurrent_workloads(jobs, device, mode="multiprocess", vram_reserve_gib=vram_reserve_gib)
        pk = analyze_concurrent_workloads(jobs, device, mode="shared_process_packed", vram_reserve_gib=vram_reserve_gib)
        mp_tps = float(mp["aggregate_samples_per_sec_ceiling"])
        pk_tps = float(pk["aggregate_samples_per_sec_ceiling"])
        if not mp["vram_spill_cliff_triggered"] and mp_tps > best_mp_tps * 1.02:
            best_mp_tps = mp_tps
            best_mp_p = p
        if not pk["vram_spill_cliff_triggered"] and pk_tps > best_pack_tps * 1.02:
            best_pack_tps = pk_tps
            best_pack_p = p
        rows.append(
            {
                "concurrency_P": p,
                "multiprocess_floor_us": mp["T_concurrent_floor_us"],
                "multiprocess_samples_per_s": mp_tps,
                "multiprocess_vram_GiB": mp["total_peak_vram_GiB"],
                "multiprocess_vram_spill": mp["vram_spill_cliff_triggered"],
                "multiprocess_bottleneck": mp["dominant_shared_bottleneck"],
                "packed_vmap_floor_us": pk["T_concurrent_floor_us"],
                "packed_vmap_samples_per_s": pk_tps,
                "packed_vram_GiB": pk["total_peak_vram_GiB"],
                "l2_thrashing": mp["l2_thrashing_cliff_triggered"],
            }
        )

    solo_tps = rows[0]["multiprocess_samples_per_s"]
    return {
        "job": single_job.name,
        "device": device.name,
        "dtype": single_job.dtype,
        "locked_batch_size": single_job.batch_size,
        "solo_samples_per_sec_ceiling": solo_tps,
        "optimal_multiprocess_P": best_mp_p,
        "optimal_multiprocess_samples_per_sec": round(best_mp_tps, 2),
        "multiprocess_gain_vs_solo_x": round(best_mp_tps / max(solo_tps, 1e-9), 2),
        "optimal_packed_vmap_P": best_pack_p,
        "optimal_packed_vmap_samples_per_sec": round(best_pack_tps, 2),
        "packed_gain_vs_solo_x": round(best_pack_tps / max(solo_tps, 1e-9), 2),
        "curve": rows,
    }


def analyze_training_saturation(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    optimizer: str = "adamw",
    fused_optimizer: bool = False,
    grad_clip: bool = True,
    sync_free_grad_clip: bool = False,
    grad_accum_steps: int = 1,
    mixed_precision_master_fp32: bool = True,
    host_pinned_h2d: bool = True,
    per_step_item_sync: bool = False,
    cpu_data_ms_per_sample: float = 0.0,
    lock_batch_size: bool = False,
    vram_reserve_gib: float = 2.0,
) -> dict[str, Any]:
    """Diagnose why a PyTorch training loop under-utilizes the GPU and compute exact prescriptions
    (`B_max_vram`, `B_saturation`, activation checkpointing net throughput test, `AdamW(fused=True)`,
    `grad_accum_steps`, DataLoader floor, and multi-seed concurrency `P*` when `batch_size` is locked).
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    tdt = _parse_dtype(dtype)
    dt_str = str(tdt).replace("torch.", "")
    b_elem = float(dtype_bytes(dt_str))
    gib = float(1024**3)

    # Infer current micro-batch size `b_cur`
    b_cur = 1
    if torch.is_tensor(example_input) and example_input.dim() >= 1:
        b_cur = max(1, int(example_input.shape[0]))
    elif isinstance(example_input, (tuple, list)) and example_input:
        if all(isinstance(x, int) and not isinstance(x, bool) for x in example_input):
            b_cur = max(1, int(example_input[0]))
        elif torch.is_tensor(example_input[0]) and example_input[0].dim() >= 1:
            b_cur = max(1, int(example_input[0].shape[0]))

    spec_b1 = _scale_batch_spec(example_input, 1)
    spec_b2 = _scale_batch_spec(example_input, 2)

    dag_b1 = dag_from_torch_module(model, spec_b1, dtype=tdt, gpu=device, input_requires_grad=False)
    dag_b2 = dag_from_torch_module(model, spec_b2, dtype=tdt, gpu=device, input_requires_grad=False)
    ev_b1_s = evaluate_dag_bounds(dag_b1, device, phase="train_store")
    ev_b2_s = evaluate_dag_bounds(dag_b2, device, phase="train_store")

    dag_cur = dag_from_torch_module(model, example_input, dtype=tdt, gpu=device, input_requires_grad=False)
    ev_cur_store = evaluate_dag_bounds(dag_cur, device, phase="train_store")
    ev_cur_remat = evaluate_dag_bounds(dag_cur, device, phase="train_remat")
    m_cur = analyze(model, example_input, device, quiet=True, dtype=tdt)

    p_trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    p_total = sum(int(p.numel()) for p in model.parameters())
    n_param_tensors = max(1, sum(1 for p in model.parameters() if p.requires_grad))
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())

    b_grad = max(2.0, b_elem)
    opt_vram_per_p, opt_rw_per_p, opt_flops_per_p = _opt_bytes_and_traffic_per_param(
        optimizer, b_elem, mixed_precision_master_fp32
    )
    v_static_bytes = float(p_total) * b_elem + float(buf_bytes) + float(p_trainable) * (b_grad + opt_vram_per_p)

    act_b1 = _dag_saved_act_bytes(dag_b1, "train")
    act_b2 = _dag_saved_act_bytes(dag_b2, "train")
    act_per_sample_store = max(1.0, act_b2 - act_b1)
    act_const_store = max(0.0, act_b1 - act_per_sample_store)
    # Segment-level activation checkpointing reduces saved activation slope by ~sqrt(N_stages) (bounded by >=12.5%)
    n_stages = max(1, int(m_cur["n_stages"]))
    remat_keep_frac = max(0.125, min(0.5, 1.0 / math.sqrt(max(2.0, float(n_stages)))))
    act_per_sample_remat = max(1.0, act_per_sample_store * remat_keep_frac)

    usable_vram_bytes = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    avail_for_act = max(0.0, usable_vram_bytes - v_static_bytes - act_const_store)
    b_max_store = max(1, int(math.floor(avail_for_act / act_per_sample_store))) if avail_for_act > 0 else 0
    b_max_remat = max(1, int(math.floor(avail_for_act / act_per_sample_remat))) if avail_for_act > 0 else 0

    f_eff = float(device.peak_flops(tdt))
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    bw_pcie = max(1e9, _host_bw_gbs(device) * 1e9)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    tau_sync_s = 15.0e-6  # Typical PCIe/driver stream-synchronize scalar readback bubble
    g_acc = max(1, int(grad_accum_steps))

    # Current 6-stage breakdown (per micro-batch step, with optimizer/clip amortized by 1 / g_acc)
    t_fwd_fused_s = float(m_cur["T_stage_l2_recurrent_us"]) * 1e-6
    t_bwd_fused_s = max(0.0, float(ev_cur_store["T_stage_floor_us"]) * 1e-6 - float(ev_cur_store["T_fwd_stage_us"]) * 1e-6)

    clip_hbm_bytes = (3.0 * float(p_trainable) * b_grad) if grad_clip else 0.0
    t_clip_fused_s = ((clip_hbm_bytes / bw) + (2.0 * tau_g if grad_clip else 0.0)) / float(g_acc)
    t_clip_unopt_s = (
        ((clip_hbm_bytes * 1.25 / bw) + float(n_param_tensors) * tau_e + (0.0 if sync_free_grad_clip else tau_sync_s))
        / float(g_acc)
        if grad_clip
        else 0.0
    )

    opt_compulsory_bytes = float(p_trainable) * opt_rw_per_p
    t_opt_fused_s = (
        max(opt_compulsory_bytes / bw, float(p_trainable) * opt_flops_per_p / f_alu, 2.0 * tau_g) / float(g_acc)
    )
    t_opt_unopt_s = (
        (max(1.75 * opt_compulsory_bytes / bw, float(p_trainable) * opt_flops_per_p / f_alu) + 4.0 * float(n_param_tensors) * tau_e)
        / float(g_acc)
    )

    is_unified = bool(getattr(device, "unified_memory", False))
    q_h2d_cur = 0.0 if is_unified else float(dag_cur.input_bytes)
    t_h2d_pinned_s = 0.0 if is_unified else (q_h2d_cur / bw_pcie)
    t_h2d_unpinned_s = 0.0 if is_unified else (q_h2d_cur / (0.45 * bw_pcie) + 5.0e-6)
    t_cpu_data_s = float(b_cur) * max(0.0, float(cpu_data_ms_per_sample)) * 1e-3

    # Eager / unoptimized user config step time vs fully fused/compiled step time at `b_cur`
    t_fwd_bwd_eager_s = _dag_train_eager_s(dag_cur, ev_cur_store, device)
    t_clip_cur_s = t_clip_fused_s if sync_free_grad_clip else t_clip_unopt_s
    t_opt_cur_s = t_opt_fused_s if fused_optimizer else t_opt_unopt_s
    t_sync_log_s = tau_sync_s if per_step_item_sync else 0.0
    if (host_pinned_h2d or is_unified) and not per_step_item_sync:
        t_step_current_s = max(t_fwd_bwd_eager_s + t_clip_cur_s + t_opt_cur_s, t_h2d_pinned_s, t_cpu_data_s)
    else:
        t_step_current_s = t_fwd_bwd_eager_s + t_clip_cur_s + t_opt_cur_s + t_sync_log_s + max(t_h2d_unpinned_s, t_cpu_data_s)

    t_gpu_ideal_bcur_s = t_fwd_fused_s + t_bwd_fused_s + t_clip_fused_s + t_opt_fused_s
    t_step_compiled_bcur_s = max(t_gpu_ideal_bcur_s, t_h2d_pinned_s, t_cpu_data_s)

    w_train_bcur = float(ev_cur_store["W_tot_GFLOP"]) * 1e9
    achieved_mfu_cur_pct = 100.0 * (w_train_bcur / max(t_step_current_s, 1e-12)) / max(f_eff, 1e-12)
    ceiling_mfu_bcur_pct = 100.0 * (w_train_bcur / max(t_gpu_ideal_bcur_s, 1e-12)) / max(f_eff, 1e-12)

    # Parametric micro-batch scaling model calibrated from exact `b=1` and `b=2` DAG traces
    w_b1 = float(ev_b1_s["W_tot_GFLOP"]) * 1e9
    w_b2 = float(ev_b2_s["W_tot_GFLOP"]) * 1e9
    w_slope = max(1.0, w_b2 - w_b1)
    w_const = max(0.0, w_b1 - w_slope)

    q_b1 = sum(float(n.Q_fwd + n.Q_bwd_store) for n in dag_b1.nodes)
    q_b2 = sum(float(n.Q_fwd + n.Q_bwd_store) for n in dag_b2.nodes)
    q_act_slope = max(1.0, q_b2 - q_b1)
    q_param_const = max(0.0, q_b1 - q_act_slope)
    s_ser_train_s = float(ev_b1_s["S_crit_tot"]) * tau_g

    def _model_throughput_at_b(b_val: int, use_remat: bool) -> tuple[float, float]:
        if b_val <= 0:
            return 0.0, 0.0
        w_b = (w_const + w_slope * b_val) * (1.33 if use_remat else 1.0)
        q_b = q_param_const + q_act_slope * b_val * (remat_keep_frac + 0.15 if use_remat else 1.0)
        t_fb = max(w_b / f_eff, q_b / bw, s_ser_train_s)
        t_tot = t_fb + t_clip_fused_s + t_opt_fused_s
        return float(b_val) / max(t_tot, 1e-12), 100.0 * (w_b / max(t_tot, 1e-12)) / f_eff

    peak_asymp_tps, _ = _model_throughput_at_b(max(4096, b_cur * 16), False)
    b_sat = 1
    for cand_b in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        tps_c, _ = _model_throughput_at_b(cand_b, False)
        b_sat = cand_b
        if tps_c >= 0.80 * peak_asymp_tps:
            break

    tps_best_store, _ = _model_throughput_at_b(min(max(1, b_max_store), max(b_cur, b_sat * 2)), False) if b_max_store > 0 else (0.0, 0.0)
    tps_best_remat, _ = _model_throughput_at_b(min(max(1, b_max_remat), max(b_cur, b_sat * 2)), True) if b_max_remat > 0 else (0.0, 0.0)
    recommend_remat = bool((b_cur > b_max_store) or (b_max_store < b_sat and tps_best_remat > tps_best_store * 1.08))

    # Minimum grad_accum_steps so fused optimizer + grad clip takes <= 5% of step time
    raw_opt_1step_s = (t_clip_fused_s + t_opt_fused_s) * float(g_acc)
    min_g_acc = max(1, int(math.ceil(raw_opt_1step_s / max(0.05 * (t_fwd_fused_s + t_bwd_fused_s), 1e-12))))
    min_dataloader_sps = float(b_cur) / max(t_gpu_ideal_bcur_s, 1e-12)

    # Multi-seed / multi-job packing check for scientifically locked `batch_size`
    wl_cur = workload_from_module(
        model,
        example_input,
        device,
        dtype=tdt,
        phase="train",
        optimizer=optimizer,
        fused_optimizer=True,
        grad_accum_steps=g_acc,
        mixed_precision_master_fp32=mixed_precision_master_fp32,
    )
    pack_plan = sweep_optimal_job_packing(wl_cur, device, max_jobs=8, vram_reserve_gib=vram_reserve_gib)

    # Build ranked saturation prescriptions
    prescriptions: list[dict[str, Any]] = []
    compile_save_us = max(0.0, (t_fwd_bwd_eager_s - (t_fwd_fused_s + t_bwd_fused_s)) * 1e6)
    if compile_save_us > 5.0:
        graph_note = (
            ""
            if is_unified
            else " (and `CUDAGraph` with `capture_error_mode='thread_local'` if static shapes; keep `DataLoader(pin_memory=False)` during capture to avoid multi-thread capture errors)"
        )
        prescriptions.append(
            {
                "action": "torch_compile_and_cudagraph",
                "saved_us_per_step": round(compile_save_us, 2),
                "detail": f"Wrap forward+backward in `torch.compile`{graph_note} to cut eager launch & unfused activation spills by {compile_save_us:.1f} us/step.",
            }
        )
    if not fused_optimizer and (t_opt_unopt_s - t_opt_fused_s) * 1e6 > 2.0:
        opt_save_us = (t_opt_unopt_s - t_opt_fused_s) * 1e6
        prescriptions.append(
            {
                "action": "fused_optimizer_step",
                "saved_us_per_step": round(opt_save_us, 2),
                "detail": f"Pass `fused=True` to `torch.optim.AdamW` to collapse {4 * n_param_tensors} per-parameter kernels into a single-pass multi-tensor update (-{opt_save_us:.1f} us/step).",
            }
        )
    if (grad_clip and not sync_free_grad_clip) or per_step_item_sync:
        sync_save_us = ((t_clip_unopt_s - t_clip_fused_s) + t_sync_log_s) * 1e6
        prescriptions.append(
            {
                "action": "eliminate_per_step_host_sync",
                "saved_us_per_step": round(sync_save_us, 2),
                "detail": "Avoid `.item()` loss printing every step (log every 50-100 steps on detached GPU tensor) and use tensor-clamped `foreach=True` grad clipping.",
            }
        )
    if not lock_batch_size and b_cur < b_sat and b_max_store > b_cur:
        target_b = min(b_max_store, b_sat)
        prescriptions.append(
            {
                "action": "increase_micro_batch_to_saturate",
                "saved_us_per_step": 0.0,
                "detail": f"Current batch B={b_cur} is below saturation B_sat={b_sat} (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); scale micro-batch to B={target_b} (safe <= B_max={b_max_store}).",
            }
        )
    if recommend_remat and not lock_batch_size:
        prescriptions.append(
            {
                "action": "enable_activation_checkpointing_for_larger_batch",
                "saved_us_per_step": 0.0,
                "detail": f"Store-all caps batch at B_max={b_max_store} < B_sat={b_sat}; activation checkpointing raises B_max to {b_max_remat} for higher net samples/s ({tps_best_remat:.1f} vs {tps_best_store:.1f}).",
            }
        )
    if pack_plan["optimal_packed_vmap_P"] > 1 and (lock_batch_size or ceiling_mfu_bcur_pct < 65.0):
        prescriptions.append(
            {
                "action": "pack_concurrent_seeds_or_ablations",
                "saved_us_per_step": 0.0,
                "detail": (
                    f"Single job at locked B={b_cur} leaves GPU under-utilized (ceiling MFU={ceiling_mfu_bcur_pct:.1f}%); "
                    f"co-running P={pack_plan['optimal_multiprocess_P']} processes ({pack_plan['multiprocess_gain_vs_solo_x']:.2f}x total throughput) "
                    f"or `vmap`-packing P={pack_plan['optimal_packed_vmap_P']} seeds ({pack_plan['packed_gain_vs_solo_x']:.2f}x) saturates the card safely."
                ),
            }
        )

    v_cur_total_gib = (v_static_bytes + act_const_store + b_cur * act_per_sample_store) / gib
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": dt_str,
        "trainable_params": p_trainable,
        "batch_size_current": b_cur,
        "B_saturation": b_sat,
        "B_max_vram_store": b_max_store,
        "B_max_vram_remat": b_max_remat,
        "recommend_activation_checkpointing": recommend_remat,
        "min_grad_accum_for_5pct_opt_overhead": min_g_acc,
        "min_dataloader_samples_per_sec": round(min_dataloader_sps, 1),
        "vram_static_weights_grads_opt_GiB": round(v_static_bytes / gib, 3),
        "vram_saved_act_per_sample_MB": round(act_per_sample_store / 1e6, 3),
        "vram_current_total_GiB": round(v_cur_total_gib, 3),
        "fits_vram_without_wddm_spill": (v_cur_total_gib * gib) <= usable_vram_bytes,
        "T_step_current_eager_us": round(t_step_current_s * 1e6, 2),
        "T_step_compiled_fused_us": round(t_step_compiled_bcur_s * 1e6, 2),
        "samples_per_sec_current_ceiling": round(float(b_cur) / max(t_step_current_s, 1e-12), 2),
        "samples_per_sec_compiled_fused_ceiling": round(float(b_cur) / max(t_step_compiled_bcur_s, 1e-12), 2),
        "mfu_current_ceiling_pct": round(achieved_mfu_cur_pct, 2),
        "mfu_compiled_fused_ceiling_pct": round(ceiling_mfu_bcur_pct, 2),
        "step_breakdown_fused_us": {
            "1_fwd_us": round(t_fwd_fused_s * 1e6, 3),
            "2_bwd_us": round(t_bwd_fused_s * 1e6, 3),
            "3_grad_clip_amortized_us": round(t_clip_fused_s * 1e6, 3),
            "4_optimizer_amortized_us": round(t_opt_fused_s * 1e6, 3),
            "5_pinned_h2d_us": round(t_h2d_pinned_s * 1e6, 3),
        },
        "multi_job_packing": pack_plan,
        "prescriptions": prescriptions,
    }


def prove_concurrent_makespan_z3(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    *,
    mode: str = "multiprocess",
    vram_reserve_gib: float = 1.5,
    eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Formally certify via Z3 SMT that under 5-unit hardware conservation + Pigeonhole VRAM spill,
    no concurrent schedule of `workloads` can finish faster than `T_concurrent_floor_us`.
    """
    import z3

    device = gpu or GPU_PRESETS["rtx5090_measured"]
    rep = analyze_concurrent_workloads(workloads, device, mode=mode, vram_reserve_gib=vram_reserve_gib)
    t_floor_us = float(rep["T_concurrent_floor_us"])
    l2_thrash = bool(rep["l2_thrashing_cliff_triggered"])
    same_name_fwd = (mode == "shared_process_packed") and len({(w.name, w.phase) for w in workloads}) == 1 and workloads[0].phase == "forward"

    f_tc_us = float(device.peak_flops("bf16")) / 1e6
    f_alu_us = float(device.peak_flops("fp32")) / 1e6
    f_sfu_us = float(device.sfu_flops()) / 1e6
    bw_hbm_us = float(device.BW) / 1e6
    bw_l2_us = max(bw_hbm_us, (float(getattr(device, "l2_bw_gbs", 0.0) or 0.0) * 1e9) / 1e6)
    bw_pcie_us = max(1e3, _spill_bw_gbs(device) * 1e3)
    spill_b = float(rep["vram_spill_GiB"]) * float(1024**3)

    solver = z3.Solver()
    solver.set(unsat_core=True)
    T_conc = z3.Real("T_conc_us")
    solver.assert_and_track(T_conc >= 0, "non_negative_makespan")

    tc_vars, alu_vars, sfu_vars, hbm_vars, l2_vars, pcie_vars = [], [], [], [], [], []
    for p, w in enumerate(workloads):
        s_p = z3.Real(f"start_job_{p}")
        e_p = z3.Real(f"end_job_{p}")
        solver.assert_and_track(s_p >= 0, f"job_{p}_start_ge0")
        solver.assert_and_track(e_p <= T_conc, f"job_{p}_end_le_T")
        crit_us = float(rep["unit_roofs_us"]["critical_path"]) if same_name_fwd else float(w.T_crit_solo_s) * 1e6
        solver.assert_and_track(e_p - s_p >= z3.RealVal(f"{crit_us:.10g}"), f"job_{p}_critical_path")

        wtc = z3.Real(f"wtc_{p}")
        walu = z3.Real(f"walu_{p}")
        wsfu = z3.Real(f"wsfu_{p}")
        qhbm = z3.Real(f"qhbm_{p}")
        ql2 = z3.Real(f"ql2_{p}")
        qpcie = z3.Real(f"qpcie_{p}")

        q_cold = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and p > 0:
            q_cold = max(0.0, q_cold - float(w.Q_shared_weight_bytes))
        req_hbm = q_cold + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0)
        req_l2 = 0.0 if l2_thrash else float(w.Q_l2_reused_bytes)

        solver.assert_and_track(wtc >= z3.RealVal(f"{float(w.W_tc_flops):.10g}"), f"job_{p}_tc_work")
        solver.assert_and_track(walu >= z3.RealVal(f"{float(w.W_alu_flops):.10g}"), f"job_{p}_alu_work")
        solver.assert_and_track(wsfu >= z3.RealVal(f"{float(w.W_sfu_flops):.10g}"), f"job_{p}_sfu_work")
        solver.assert_and_track(qhbm >= z3.RealVal(f"{req_hbm:.10g}"), f"job_{p}_hbm_bytes")
        solver.assert_and_track(ql2 >= z3.RealVal(f"{req_l2:.10g}"), f"job_{p}_l2_bytes")
        solver.assert_and_track(qpcie >= z3.RealVal(f"{float(w.Q_pcie_bytes):.10g}"), f"job_{p}_pcie_bytes")

        tc_vars.append(wtc)
        alu_vars.append(walu)
        sfu_vars.append(wsfu)
        hbm_vars.append(qhbm)
        l2_vars.append(ql2)
        pcie_vars.append(qpcie)

    solver.assert_and_track(z3.Sum(tc_vars) <= z3.RealVal(f"{f_tc_us:.10g}") * T_conc, "shared_tensor_core_ceiling")
    solver.assert_and_track(z3.Sum(alu_vars) <= z3.RealVal(f"{f_alu_us:.10g}") * T_conc, "shared_fp32_alu_ceiling")
    solver.assert_and_track(z3.Sum(sfu_vars) <= z3.RealVal(f"{f_sfu_us:.10g}") * T_conc, "shared_sfu_ceiling")
    solver.assert_and_track(
        z3.Sum(hbm_vars) / z3.RealVal(f"{bw_hbm_us:.10g}") + z3.Sum(l2_vars) / z3.RealVal(f"{bw_l2_us:.10g}") <= T_conc,
        "shared_hbm_and_l2_bandwidth_ceiling",
    )
    solver.assert_and_track(
        z3.RealVal(f"{spill_b:.10g}") + z3.Sum(pcie_vars) <= z3.RealVal(f"{bw_pcie_us:.10g}") * T_conc,
        "shared_pcie_and_vram_pigeonhole_spill_ceiling",
    )

    solver.push()
    if t_floor_us > 0.0:
        solver.assert_and_track(T_conc < z3.RealVal(f"{t_floor_us * (1.0 - eps_rel):.10g}"), "claim_beating_concurrent_floor")
        ref_res = solver.check()
        core = [str(x) for x in solver.unsat_core()] if ref_res == z3.unsat else []
    else:
        ref_res = z3.unsat
        core = ["zero_workload"]
    solver.pop()

    solver.push()
    solver.assert_and_track(T_conc <= z3.RealVal(f"{t_floor_us * (1.0 + 1e-5) + 1e-6:.10g}"), "tight_concurrent_witness")
    sat_res = solver.check()
    solver.pop()

    return {
        **rep,
        "z3_refutation_unsat": ref_res == z3.unsat,
        "z3_tight_witness_sat": sat_res == z3.sat,
        "proven": bool(ref_res == z3.unsat and sat_res == z3.sat),
        "unsat_core": core,
    }


def emit_concurrent_lean4_certificate(
    workloads: Sequence[ConcurrentWorkloadSpec],
    gpu: GPU | None = None,
    out_path: str = "ConcurrentCert.lean",
    *,
    mode: str = "multiprocess",
    vram_reserve_gib: float = 1.5,
    verify: bool = False,
) -> dict[str, Any]:
    """Emit a standalone Lean 4 (`import Std`) certificate for `P` concurrent workloads."""
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    rep = analyze_concurrent_workloads(workloads, device, mode=mode, vram_reserve_gib=vram_reserve_gib)
    l2_thrash = bool(rep["l2_thrashing_cliff_triggered"])
    same_name_fwd = (mode == "shared_process_packed") and len({(w.name, w.phase) for w in workloads}) == 1 and workloads[0].phase == "forward"

    # Conservative directional rounding (ceil rates in units/us, floor compulsory work/bytes & critical ns)
    f_tc_us = max(1, int(math.ceil(float(device.peak_flops("bf16")) / 1e6)))
    f_alu_us = max(1, int(math.ceil(float(device.peak_flops("fp32")) / 1e6)))
    bw_hbm_us = max(1, int(math.ceil(float(device.BW) / 1e6)))
    bw_pcie_us = max(1, int(math.ceil(max(1e9, _spill_bw_gbs(device) * 1e9) / 1e6)))

    w_tc = max(0, int(math.floor(sum(float(w.W_tc_flops) for w in workloads))))
    w_alu = max(0, int(math.floor(sum(float(w.W_alu_flops) for w in workloads))))
    q_hbm = 0
    for idx, w in enumerate(workloads):
        qc = float(w.Q_hbm_cold_bytes)
        if same_name_fwd and idx > 0:
            qc = max(0.0, qc - float(w.Q_shared_weight_bytes))
        q_hbm += int(math.floor(qc + (float(w.Q_l2_reused_bytes) if l2_thrash else 0.0)))
    q_pcie = max(
        0,
        int(math.floor(sum(float(w.Q_pcie_bytes) for w in workloads) + float(rep["vram_spill_GiB"]) * float(1024**3))),
    )
    crit_ns = max(0, int(math.floor(float(rep["unit_roofs_us"]["critical_path"]) * 1000.0)))

    t_tc_ns = (1000 * w_tc) // f_tc_us
    t_alu_ns = (1000 * w_alu) // f_alu_us
    t_hbm_ns = (1000 * q_hbm) // bw_hbm_us
    t_pcie_ns = (1000 * q_pcie) // bw_pcie_us
    t_cert_ns = max(crit_ns, t_tc_ns, t_alu_ns, t_hbm_ns, t_pcie_ns)

    ns = _safe_id(f"Concurrent_{device.name}_{len(workloads)}jobs_{mode}")
    lean_src = f"""import Std

/-!
Auto-generated Multi-Workload Concurrent Lower-Bound Certificate (`Proofline`, explicit idealized roofline model).
Device    : {device.name}
Workloads : {len(workloads)} ({mode})
-/

namespace {ns}

def peakTcPerUs   : Nat := {f_tc_us}
def peakAluPerUs  : Nat := {f_alu_us}
def bwHbmPerUs    : Nat := {bw_hbm_us}
def bwPciePerUs   : Nat := {bw_pcie_us}

def totalTcFlops  : Nat := {w_tc}
def totalAluFlops : Nat := {w_alu}
def totalHbmBytes : Nat := {q_hbm}
def totalPcieBytes: Nat := {q_pcie}
def maxCritNs     : Nat := {crit_ns}
def certifiedNs   : Nat := {t_cert_ns}

structure ValidConcurrentSchedule where
  makespanNs : Nat
  crit_ok    : maxCritNs ≤ makespanNs
  tc_ok      : 1000 * totalTcFlops ≤ peakTcPerUs * makespanNs
  alu_ok     : 1000 * totalAluFlops ≤ peakAluPerUs * makespanNs
  hbm_ok     : 1000 * totalHbmBytes ≤ bwHbmPerUs * makespanNs
  pcie_ok    : 1000 * totalPcieBytes ≤ bwPciePerUs * makespanNs

theorem concurrent_makespan_lower_bound (s : ValidConcurrentSchedule) :
    certifiedNs ≤ s.makespanNs := by
  have htc : {t_tc_ns} ≤ s.makespanNs := by
    have h1 : peakTcPerUs * {t_tc_ns} ≤ 1000 * totalTcFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.tc_ok) (by decide : 0 < peakTcPerUs)
  have halu : {t_alu_ns} ≤ s.makespanNs := by
    have h1 : peakAluPerUs * {t_alu_ns} ≤ 1000 * totalAluFlops := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.alu_ok) (by decide : 0 < peakAluPerUs)
  have hhbm : {t_hbm_ns} ≤ s.makespanNs := by
    have h1 : bwHbmPerUs * {t_hbm_ns} ≤ 1000 * totalHbmBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.hbm_ok) (by decide : 0 < bwHbmPerUs)
  have hpcie : {t_pcie_ns} ≤ s.makespanNs := by
    have h1 : bwPciePerUs * {t_pcie_ns} ≤ 1000 * totalPcieBytes := by decide
    exact Nat.le_of_mul_le_mul_left (Nat.le_trans h1 s.pcie_ok) (by decide : 0 < bwPciePerUs)
  have hmax :
      certifiedNs ≤ maxCritNs ∨ certifiedNs ≤ {t_tc_ns} ∨ certifiedNs ≤ {t_alu_ns} ∨
      certifiedNs ≤ {t_hbm_ns} ∨ certifiedNs ≤ {t_pcie_ns} := by decide
  rcases hmax with h | h | h | h | h
  · exact Nat.le_trans h s.crit_ok
  · exact Nat.le_trans h htc
  · exact Nat.le_trans h halu
  · exact Nat.le_trans h hhbm
  · exact Nat.le_trans h hpcie

#print axioms concurrent_makespan_lower_bound

end {ns}
"""
    lv = write_and_verify_lean(lean_src, out_path, verify=verify)
    return {
        "lean_file": out_path,
        "namespace": ns,
        "certified_ns": t_cert_ns,
        "T_concurrent_floor_us": rep["T_concurrent_floor_us"],
        "dominant_shared_bottleneck": rep["dominant_shared_bottleneck"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }


# ---------------------------------------------------------------------------
# 6. LoRA / QLoRA, GRPO Post-Training, & Multi-Step Diffusion/Video Analyzers
# ---------------------------------------------------------------------------


_BASE_QUANT_BYTES = {
    "nf4": 0.55,
    "int4": 0.55,
    "w4a16": 0.55,
    "fp4": 0.55,
    "int8": 1.05,
    "fp8": 1.0,
    "w8a16": 1.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
}


def analyze_lora_training(
    cfg_or_model: Any,
    gpu: GPU | str | None = None,
    *,
    example_input: Any = None,
    dtype: str = "bf16",
    base_quant: str = "nf4",
    rank: int = 16,
    target_modules: int = 7,
    batch_size: int = 4,
    seq_len: int = 2048,
    grad_accum_steps: int = 1,
    activation_checkpointing: bool = True,
    vram_reserve_gib: float = 1.5,
) -> dict[str, Any]:
    """Model LoRA / QLoRA fine-tuning VRAM, step latency floor, and savings vs. full fine-tuning.

    Accepts either an `LLMConfig` (zero-RAM analytical model for 7B-671B LLMs) or a `torch.nn.Module`
    (with `example_input`). Frozen base weights are stored at `base_quant` (`nf4`~0.55 B/param, `fp8`=1 B,
    `bf16`=2 B) and never require gradient or AdamW optimizer states; only the low-rank `(A, B)` adapters
    carry FP32 master weights + AdamW `(m, v)` states (16 B/trainable param).
    """
    from .devices import parse_device_spec
    from .llm_moe import LLMConfig, _layer_param_breakdown

    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    gib = float(1024**3)
    bq_key = str(base_quant).lower().strip()
    b_base = float(_BASE_QUANT_BYTES.get(bq_key, 2.0))
    b_act = float(dtype_bytes(dtype))
    r_lora = max(1, int(rank))
    b_sz = max(1, int(batch_size))
    s_len = max(1, int(seq_len))
    g_acc = max(1, int(grad_accum_steps))
    usable_vram_b = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)

    if isinstance(cfg_or_model, LLMConfig):
        cfg = cfg_or_model
        name = cfg.name
        layers = max(1, int(cfg.n_layers))
        d = int(cfg.d_model)
        d_ff = int(cfg.d_ff)
        n_tok = b_sz * s_len
        p_comp_l, p_read_l, p_stored_l, _ = _layer_param_breakdown(cfg, n_tok, "balanced_uniform")
        p_head = int(cfg.vocab_size) * d
        p_total = int(layers * p_stored_l + p_head + (0 if cfg.tie_word_embeddings else p_head) + int(cfg.vision_params))
        p_active = int(layers * p_comp_l + p_head)

        # Typical LoRA target modules per layer: q,k,v,o (4) + gate,up,down (3) = 7
        t_mods = max(1, int(target_modules))
        n_attn_mods = min(4, t_mods)
        n_mlp_mods = max(0, t_mods - n_attn_mods)
        lora_per_layer = n_attn_mods * (2 * d * r_lora) + n_mlp_mods * ((d + d_ff) * r_lora)
        p_trainable = int(layers * lora_per_layer)

        # Forward + input-grad backward on frozen base = 2x forward (no weight-grad dW on frozen base!)
        # With activation checkpointing, recompute adds +1x forward = 3x forward total; without = 2x forward.
        w_fwd = float(2 * n_tok * p_active) + float(
            cfg.n_layers * b_sz * int(cfg.n_q_heads) * s_len * s_len * (cfg.head_dim + cfg.value_head_dim)
        )
        w_lora_step = float(6 * n_tok * p_trainable)
        w_total = w_fwd * (3.0 if activation_checkpointing else 2.0) + w_lora_step

        # HBM traffic: read frozen base weights twice (fwd + bwd, or 3x with remat) + LoRA adapters + activations
        q_base_pass = float(layers * p_read_l + p_head) * b_base
        q_act_layer = float(b_sz * s_len * d) * b_act
        q_total = q_base_pass * (3.0 if activation_checkpointing else 2.0) + float(layers) * q_act_layer * (
            4.0 if activation_checkpointing else 8.0
        ) + float(p_trainable) * 24.0 / float(g_acc)
        # Saved activations: checkpointing keeps 1 residual stream per layer + 1 recomputed layer scratch
        v_act_bytes = float(b_sz * s_len * d) * b_act * (
            (float(layers) * 1.5 + 8.0) if activation_checkpointing else (float(layers) * 12.0)
        )
        s_stages = float(layers * (6 if activation_checkpointing else 4))
    else:
        # PyTorch nn.Module path (meta trace)
        if example_input is None:
            raise ValueError("analyze_lora_training requires example_input when passing a torch.nn.Module")
        from .autodiff_bounds import dag_from_torch_module, evaluate_dag_bounds

        model = cfg_or_model
        name = model.__class__.__name__
        dag = dag_from_torch_module(model, example_input, dtype=dtype, gpu=device)
        bnds_fwd = evaluate_dag_bounds(dag, device, phase="forward")
        p_total = sum(int(p.numel()) for p in model.parameters())
        p_trainable = 0
        for mod in model.modules():
            if isinstance(mod, nn.Linear):
                p_trainable += (int(mod.in_features) + int(mod.out_features)) * r_lora
        if p_trainable == 0:
            p_trainable = max(1, int(p_total * 0.01))
        w_fwd = float(bnds_fwd["W_tot_GFLOP"]) * 1e9
        w_total = w_fwd * (3.0 if activation_checkpointing else 2.0)
        q_base = float(p_total) * b_base
        q_act = float(bnds_fwd["Q_min_io_MB"]) * 1e6
        q_total = q_base * (3.0 if activation_checkpointing else 2.0) + q_act * 2.0 + float(p_trainable) * 24.0 / float(g_acc)
        raw_act_save = sum(float(nd.act_save_bytes) for nd in dag.nodes)
        v_act_bytes = raw_act_save * (0.18 if activation_checkpointing else 1.0)
        s_stages = float(max(1, int(bnds_fwd["S_crit_tot"])) * (3 if activation_checkpointing else 2))
        n_tok = b_sz * s_len

    v_base_bytes = float(p_total) * b_base
    # LoRA adapters: weights (b_act) + grad (b_act) + FP32 master+m+v (12 B) = 12 + 2*b_act bytes
    v_lora_opt_bytes = float(p_trainable) * (12.0 + 2.0 * b_act)
    v_total_lora_bytes = v_base_bytes + v_lora_opt_bytes + v_act_bytes

    # Full fine-tuning reference (BF16 weights+grads + FP32 master+m+v = 16 B/param + activations)
    v_full_ft_bytes = float(p_total) * 16.0 + v_act_bytes

    f_eff = float(device.peak_flops(dtype))
    t_comp_s = w_total / max(f_eff, 1e-9)
    t_mem_s = q_total / max(float(device.BW), 1e-9)
    t_ser_s = s_stages * float(device.tau_graph)
    t_step_s = max(t_comp_s, t_mem_s, t_ser_s)
    binding = max({"compute": t_comp_s, "memory": t_mem_s, "serial": t_ser_s}.items(), key=lambda kv: kv[1])[0]

    return {
        "model": name,
        "device": device.name,
        "mode": "QLoRA" if b_base <= 1.05 else "LoRA",
        "base_quant": bq_key,
        "lora_rank": r_lora,
        "total_params_B": round(p_total / 1e9, 4),
        "trainable_params_M": round(p_trainable / 1e6, 3),
        "trainable_ratio_pct": round(100.0 * float(p_trainable) / max(float(p_total), 1.0), 4),
        "batch_size": b_sz,
        "seq_len": s_len,
        "activation_checkpointing": bool(activation_checkpointing),
        "vram_frozen_base_GiB": round(v_base_bytes / gib, 3),
        "vram_lora_and_opt_GiB": round(v_lora_opt_bytes / gib, 3),
        "vram_activations_GiB": round(v_act_bytes / gib, 3),
        "vram_total_GiB": round(v_total_lora_bytes / gib, 3),
        "vram_full_ft_GiB": round(v_full_ft_bytes / gib, 3),
        "vram_savings_vs_full_ft_x": round(v_full_ft_bytes / max(v_total_lora_bytes, 1.0), 2),
        "usable_vram_GiB": round(usable_vram_b / gib, 3),
        "fits_vram": v_total_lora_bytes <= usable_vram_b,
        "T_step_ms": round(t_step_s * 1e3, 3),
        "binding": binding,
        "tokens_per_sec_ceiling": round(float(n_tok) / max(t_step_s, 1e-12), 1),
    }


def analyze_grpo_step(
    cfg: Any,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int = 1,
    prompt_len: int = 512,
    gen_len: int = 512,
    group_size: int = 8,
    prompts_per_batch: int = 4,
    quant_rollout: str = "bf16",
    train_dtype: str = "bf16",
    ref_model_on_gpu: bool = True,
    lora_rank: int = 0,
    vram_reserve_gib: float = 1.5,
) -> dict[str, Any]:
    """Model a complete GRPO / RLVR post-training step (Group Rollout + Ref Logprobs + Policy Update).

    Quantifies the three-phase time split (`1_rollout_gen`, `2_ref_logprob_fwd`, `3_policy_update_train`),
    total cluster VRAM footprint, and actionable bottleneck advice (e.g., FP8 rollout or LoRA policy).
    """
    from .devices import parse_device_spec
    from .llm_moe import _scale_device_for_tp, analyze_llm_generation

    if isinstance(gpu, str):
        base_gpu, parsed_n = parse_device_spec(gpu)
        n_gpu = max(1, int(num_gpus) if int(num_gpus) > 1 else parsed_n)
    else:
        base_gpu = gpu or GPU_PRESETS["h100"]
        n_gpu = max(1, int(num_gpus))

    eff_gpu = _scale_device_for_tp(base_gpu, n_gpu)
    g_sz = max(1, int(group_size))
    p_batch = max(1, int(prompts_per_batch))
    total_seqs = p_batch * g_sz
    total_seq_len = int(prompt_len) + int(gen_len)

    # Phase 1: Group Rollout Generation (`B = prompts_per_batch * group_size`, prefix-shared across group!)
    prefix_hit = (float(g_sz - 1) / float(g_sz)) if g_sz > 1 else 0.0
    rollout = analyze_llm_generation(
        cfg,
        eff_gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=total_seqs,
        quant=quant_rollout,
        prefix_cache_hit_rate=prefix_hit,
    )
    t_rollout_ms = float(rollout["T_e2e_total_ms"])

    # Phase 2: Reference Model Forward Pass (no grad, full sequence `prompt + gen`)
    ref_fwd = analyze_llm_generation(
        cfg,
        eff_gpu,
        prompt_len=total_seq_len,
        gen_len=0,
        batch_size=total_seqs,
        quant=train_dtype,
    )
    t_ref_ms = float(ref_fwd["TTFT_ms"])

    # Phase 3: Policy Update (LoRA or Full FT)
    if int(lora_rank) > 0:
        pol = analyze_lora_training(
            cfg,
            eff_gpu,
            dtype=train_dtype,
            base_quant=train_dtype,
            rank=int(lora_rank),
            batch_size=total_seqs,
            seq_len=total_seq_len,
            activation_checkpointing=True,
            vram_reserve_gib=vram_reserve_gib * n_gpu,
        )
        t_policy_ms = float(pol["T_step_ms"])
        v_policy_gib = float(pol["vram_total_GiB"])
    else:
        # Full-param policy update (remat = 4x forward compute/mem)
        t_policy_ms = t_ref_ms * 4.0
        gib = float(1024**3)
        p_tot_b = float(rollout["backbone_params_B"]) * 1e9
        v_act_gib = (float(total_seqs * total_seq_len * int(cfg.d_model)) * float(dtype_bytes(train_dtype)) * (float(cfg.n_layers) * 1.5 + 8.0)) / gib
        v_policy_gib = (p_tot_b * 16.0) / gib + v_act_gib

    v_ref_gib = (float(rollout["backbone_params_B"]) * 1e9 * float(dtype_bytes(train_dtype))) / float(1024**3) if ref_model_on_gpu else 0.0
    v_rollout_kv_gib = float(rollout["vram_kv_cache_GB"]) * 1e9 / float(1024**3)
    # Peak VRAM: policy state + optional frozen ref copy + max(rollout KV, training activations)
    v_peak_gib = v_policy_gib + v_ref_gib + v_rollout_kv_gib
    usable_cluster_gib = eff_gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib * n_gpu) / float(1024**3)

    t_total_ms = t_rollout_ms + t_ref_ms + t_policy_ms
    phases = {
        "rollout_gen_ms": round(t_rollout_ms, 2),
        "ref_logprob_fwd_ms": round(t_ref_ms, 2),
        "policy_train_ms": round(t_policy_ms, 2),
    }
    dom_phase = max(phases.items(), key=lambda kv: kv[1])[0]
    rollout_share_pct = 100.0 * t_rollout_ms / max(t_total_ms, 1e-9)

    advice: list[str] = []
    if rollout_share_pct >= 55.0:
        advice.append(
            f"Rollout decode consumes {rollout_share_pct:.1f}% of step time; quantize rollout weights (FP8/W4A16) or raise group_size/batch to move off the decode HBM wall."
        )
    if v_peak_gib > usable_cluster_gib:
        advice.append(
            f"Peak cluster VRAM ({v_peak_gib:.1f} GiB) exceeds usable ({usable_cluster_gib:.1f} GiB); enable LoRA (--lora-rank 16), offload ref model to CPU, or add GPUs."
        )
    if not advice:
        advice.append("Step fits within VRAM and has balanced rollout/training phases.")

    return {
        "model": cfg.name,
        "device": base_gpu.name,
        "num_gpus": n_gpu,
        "prompts_per_batch": p_batch,
        "group_size": g_sz,
        "total_rollout_sequences": total_seqs,
        "prompt_len": int(prompt_len),
        "gen_len": int(gen_len),
        "quant_rollout": quant_rollout,
        "lora_rank": int(lora_rank),
        "T_step_total_ms": round(t_total_ms, 2),
        "phase_breakdown_ms": phases,
        "rollout_share_pct": round(rollout_share_pct, 1),
        "dominant_phase": dom_phase,
        "generated_tokens_per_sec_e2e": round(float(total_seqs * int(gen_len)) * 1e3 / max(t_total_ms, 1e-6), 1),
        "vram_peak_cluster_GiB": round(v_peak_gib, 3),
        "usable_vram_cluster_GiB": round(usable_cluster_gib, 3),
        "fits_vram": v_peak_gib <= usable_cluster_gib,
        "advice": advice,
    }


def analyze_diffusion_generation(
    model: nn.Module,
    example_input: Any,
    gpu: GPU | str | None = None,
    *,
    num_steps: int = 28,
    cfg_scale: float = 2.0,
    dtype: str = "bf16",
    vae_model: nn.Module | None = None,
    vae_input: Any = None,
) -> dict[str, Any]:
    """Model multi-step Diffusion / Video (DiT / Flux / Wan) generation latency floor on zero-VRAM meta tensors."""
    from .devices import parse_device_spec
    from .meter import analyze as meter_analyze

    if isinstance(gpu, str):
        device, _ = parse_device_spec(gpu)
    else:
        device = gpu or GPU_PRESETS["rtx5090_measured"]

    steps = max(1, int(num_steps))
    cfg_mult = 2 if float(cfg_scale) > 1.0 else 1
    rep_step = meter_analyze(model, example_input, device, dtype=dtype)
    t_step_stage_ms = float(rep_step["T_stage_fwd_us"]) * cfg_mult / 1e3
    t_step_abs_ms = float(rep_step["T_abs_floor_fwd_us"]) * cfg_mult / 1e3
    t_denoise_stage_ms = t_step_stage_ms * steps
    t_denoise_abs_ms = t_step_abs_ms * steps

    t_vae_ms = 0.0
    if vae_model is not None and vae_input is not None:
        rep_vae = meter_analyze(vae_model, vae_input, device, dtype=dtype)
        t_vae_ms = float(rep_vae["T_stage_fwd_us"]) / 1e3

    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "dtype": dtype,
        "num_steps": steps,
        "cfg_multiplier": cfg_mult,
        "step_binding": rep_step["binding"],
        "T_per_step_stage_ms": round(t_step_stage_ms, 3),
        "T_denoise_stage_ms": round(t_denoise_stage_ms, 3),
        "T_denoise_abs_ms": round(t_denoise_abs_ms, 3),
        "T_vae_stage_ms": round(t_vae_ms, 3),
        "T_e2e_stage_ms": round(t_denoise_stage_ms + t_vae_ms, 3),
        "T_e2e_abs_ms": round(t_denoise_abs_ms + t_vae_ms, 3),
        "W_total_TFLOP": round(float(rep_step["W_GFLOP"]) * cfg_mult * steps / 1e3, 4),
        "Q_total_GB": round(float(rep_step["Q_fused_MB"]) * cfg_mult * steps / 1e3, 4),
    }
