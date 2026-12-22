"""Zero-GPU collective, parallelism, and distributed step bounds."""

from __future__ import annotations

import math
import numbers
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .devices import GPU, GPU_PRESETS, dtype_bytes
from .llm_moe import LLMConfig, LLMQuantSpec, _coerce_quant_spec, _layer_param_breakdown
from .training_and_concurrency import _opt_bytes_and_traffic_per_param

if TYPE_CHECKING:
    from torch import nn


_STANDARD = "standard_ring_tree"
_SYMMETRIC = "symmetric_sol"
_PROTOCOLS = (_STANDARD, _SYMMETRIC)
_COLLECTIVES = ("all_reduce", "reduce_scatter", "all_gather", "all_to_all", "p2p")
_GIB = 1024**3


@dataclass(frozen=True)
class InterconnectSpec:
    """Per-rank full-duplex fabric rates and a shared inter-node uplink."""

    name: str
    topology: str
    bw_uni_gbs: float
    alpha_fabric_us: float
    alpha_barrier_us: float
    supports_multicast: bool = False
    supports_symmetric_mem: bool = False
    comm_sms_standard: int = 8
    comm_sms_symmetric: int = 2
    inter_node_bw_uni_gbs: float = 50.0
    inter_node_alpha_us: float = 3.5
    ranks_per_node: int = 8

    def __post_init__(self) -> None:
        rates = (self.bw_uni_gbs, self.inter_node_bw_uni_gbs)
        delays = (self.alpha_fabric_us, self.alpha_barrier_us, self.inter_node_alpha_us)
        if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
            raise ValueError("interconnect bandwidths must be finite and positive")
        if any(not math.isfinite(delay) or delay < 0 for delay in delays):
            raise ValueError("interconnect latencies must be finite and nonnegative")
        if self.ranks_per_node < 1 or min(self.comm_sms_standard, self.comm_sms_symmetric) < 0:
            raise ValueError("ranks_per_node must be positive and communication SM counts nonnegative")


INTERCONNECT_PRESETS: dict[str, InterconnectSpec] = {
    "nvswitch_nvlink5": InterconnectSpec("nvswitch_nvlink5", "nvswitch", 900, 1.40, 1.20, True, True),
    "nvswitch_nvlink4": InterconnectSpec("nvswitch_nvlink4", "nvswitch", 450, 1.80, 1.20, True, True),
    "nvswitch_nvlink3": InterconnectSpec("nvswitch_nvlink3", "nvswitch", 300, 2.20, 1.30, False, True),
    "nvlink4_p2p": InterconnectSpec("nvlink4_p2p", "nvlink_p2p", 450, 2.00, 1.20, False, True),
    "amd_xgmi": InterconnectSpec("amd_xgmi", "nvlink_p2p", 448, 2.10, 1.40, False, True),
    "pcie5_p2p": InterconnectSpec("pcie5_p2p", "pcie_p2p", 56, 4.50, 2.50, ranks_per_node=4),
    "pcie4_p2p": InterconnectSpec("pcie4_p2p", "pcie_p2p", 26, 5.50, 3.00, ranks_per_node=4),
    "pcie3_p2p": InterconnectSpec("pcie3_p2p", "pcie_p2p", 12.5, 6.50, 3.50, ranks_per_node=4),
    "nvlink2_p2p": InterconnectSpec("nvlink2_p2p", "nvlink_p2p", 150, 2.50, 1.50, False, False, ranks_per_node=8),
    "ib_ndr_400g": InterconnectSpec("ib_ndr_400g", "ib_rdma", 50, 3.00, 2.00),
    "tpu_ici": InterconnectSpec("tpu_ici", "ici_torus", 500, 0.60, 0.30, True, True),
}


def _preset(name: str) -> InterconnectSpec:
    if name not in INTERCONNECT_PRESETS:
        raise ValueError(f"unknown interconnect preset {name!r}")
    return INTERCONNECT_PRESETS[name]


def infer_interconnect(gpu: GPU, interconnect: InterconnectSpec | str | None = None) -> InterconnectSpec:
    """Resolve an explicit fabric or infer a preset from the GPU architecture."""
    if isinstance(interconnect, InterconnectSpec):
        return interconnect
    if interconnect is not None:
        return _preset(interconnect)
    architecture = {
        "sm100": "nvswitch_nvlink5",
        "sm90": "nvswitch_nvlink4",
        "sm80": "nvswitch_nvlink3",
        "cdna3": "amd_xgmi",
    }
    if gpu.arch == "sm70":
        measured_bw = gpu.interconnect_bw_gbs or gpu.host_bw_gbs
        if measured_bw > 0 and measured_bw <= 20:
            return replace(_preset("pcie3_p2p"), bw_uni_gbs=measured_bw)
        return _preset("nvlink2_p2p")
    if gpu.arch in architecture:
        return _preset(architecture[gpu.arch])
    if gpu.arch.startswith("tpu_"):
        return _preset("tpu_ici")
    if gpu.arch == "sm120" or gpu.host_bw_gbs >= 50:
        return _preset("pcie5_p2p")
    pcie = _preset("pcie4_p2p")
    measured_bw = gpu.interconnect_bw_gbs or gpu.host_bw_gbs
    return replace(pcie, bw_uni_gbs=measured_bw) if measured_bw > 0 else pcie


def _collective_tier(
    op: str, msg: float, ranks: int, ic: InterconnectSpec, protocol: str, skew: float
) -> tuple[float, float, float]:
    """Return latency, bandwidth time, and one-way link bytes for one tier."""
    if ranks <= 1 or msg <= 0:
        return 0.0, 0.0, 0.0
    hops = (ranks - 1).bit_length()
    part = (ranks - 1) / ranks * msg
    volume = {
        "all_reduce": 2 * part,
        "reduce_scatter": part,
        "all_gather": part,
        "all_to_all": skew * part,
        "p2p": msg,
    }[op]
    bw = ic.bw_uni_gbs * 1000  # bytes per microsecond
    if protocol == _SYMMETRIC:
        switched = ic.supports_symmetric_mem and ic.topology in ("nvswitch", "ici_torus")
        latency = ic.alpha_fabric_us * (1 if switched else hops)
        if ic.supports_symmetric_mem and ic.supports_multicast and op == "all_reduce":
            volume = msg
        if ic.supports_symmetric_mem and op == "all_to_all":
            volume = min((ranks - 1) * msg, volume)
        return latency, volume / bw, volume

    step = 0.5 * ic.alpha_fabric_us + ic.alpha_barrier_us
    if op == "all_reduce":
        ring = (2 * (ranks - 1) * step, volume / bw, volume)
        tree = (2 * hops * step, 2 * msg / bw, 2 * msg)
        return min((ring, tree), key=lambda option: option[0] + option[1])
    return (1 if op == "p2p" else hops) * step, volume / bw, volume


def analyze_collective(
    op: str,
    msg_bytes: float,
    n_ranks: int,
    interconnect: InterconnectSpec | str | GPU,
    *,
    protocol: str = _STANDARD,
    skew_factor: float = 1.0,
) -> dict[str, Any]:
    """Model a collective on the busiest rank using directional link bytes."""
    if op not in _COLLECTIVES or protocol not in _PROTOCOLS:
        raise ValueError(f"unknown collective or protocol: {op!r}, {protocol!r}")
    if not math.isfinite(msg_bytes) or not math.isfinite(skew_factor):
        raise ValueError("message size and routing skew must be finite")
    if isinstance(interconnect, GPU):
        ic = infer_interconnect(interconnect)
    else:
        ic = _preset(interconnect) if isinstance(interconnect, str) else interconnect

    latency = bandwidth = volume = 0.0
    sms = 0
    if n_ranks > 1 and msg_bytes > 0:
        skew = max(1.0, float(skew_factor))
        local = min(n_ranks, ic.ranks_per_node)
        nodes = math.ceil(n_ranks / local)
        local_msg = msg_bytes * local / n_ranks if op == "all_to_all" else msg_bytes
        latency, bandwidth, volume = _collective_tier(op, local_msg, local, ic, protocol, skew)
        sms = ic.comm_sms_symmetric if protocol == _SYMMETRIC and ic.supports_symmetric_mem else ic.comm_sms_standard
        if nodes > 1:
            uplink = replace(
                ic, topology="ib_rdma", bw_uni_gbs=ic.inter_node_bw_uni_gbs,
                alpha_fabric_us=ic.inter_node_alpha_us, supports_multicast=False,
                supports_symmetric_mem=False,
            )
            sms = ic.comm_sms_standard
            if op == "p2p":
                latency, bandwidth, volume = _collective_tier(op, msg_bytes, 2, uplink, protocol, skew)
            elif op == "all_to_all":
                remote_volume = skew * (n_ranks - local) / n_ranks * msg_bytes
                if protocol == _SYMMETRIC and ic.supports_symmetric_mem:
                    capacity = (n_ranks - 1) * msg_bytes
                    remote_volume = min(remote_volume, max(0.0, capacity - volume))
                remote_latency, _, _ = _collective_tier(op, msg_bytes, nodes, uplink, protocol, skew)
                latency += remote_latency
                bandwidth += remote_volume / (uplink.bw_uni_gbs * 1000)
                volume += remote_volume
            else:
                # Each node stripes the remote phase across its local ranks (one rail per GPU).
                remote_latency, remote_time, remote_bytes = _collective_tier(
                    op, msg_bytes, nodes, uplink, protocol, skew
                )
                latency += remote_latency
                bandwidth += remote_time / local
                volume += remote_bytes / local

    return {
        "op": op,
        "protocol": protocol,
        "n_ranks": n_ranks,
        "msg_bytes": msg_bytes,
        "link_bytes_per_rank": volume,
        "hbm_comm_bytes_per_rank": 2 * volume,  # one outgoing read and one incoming write
        "T_latency_us": latency,
        "T_bandwidth_us": bandwidth,
        "T_collective_us": latency + bandwidth,
        "comm_sms_used": sms,
    }


@dataclass(frozen=True)
class ParallelStrategy:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    zero_stage: int = 0
    sequence_parallel: bool = False
    num_microbatches: int = 1
    comm_protocol: str = _STANDARD
    async_tp_overlap: bool = False
    moe_skew_factor: float = 1.25

    def __post_init__(self) -> None:
        degree_names = ("dp", "tp", "pp", "cp", "ep", "num_microbatches")
        for attr in degree_names:
            val = getattr(self, attr)
            if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) < 1:
                raise ValueError("parallel degrees and num_microbatches must be positive integers")
            object.__setattr__(self, attr, int(val))
        if isinstance(self.zero_stage, bool) or not isinstance(self.zero_stage, numbers.Integral) or int(self.zero_stage) not in (0, 1, 2, 3):
            raise ValueError("zero_stage must be between 0 and 3")
        object.__setattr__(self, "zero_stage", int(self.zero_stage))
        if (self.dp * self.tp * self.cp) % self.ep:
            raise ValueError("ep must divide dp * tp * cp")
        if self.sequence_parallel and self.tp == 1:
            raise ValueError("sequence_parallel requires tp > 1")
        if self.comm_protocol not in _PROTOCOLS:
            raise ValueError(f"unknown communication protocol {self.comm_protocol!r}")
        if not math.isfinite(self.moe_skew_factor):
            raise ValueError("moe_skew_factor must be finite")

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp * self.cp

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Communication:
    ic: InterconnectSpec
    protocol: str
    exposed: dict[str, float] = field(default_factory=dict)
    overlapped: dict[str, float] = field(default_factory=dict)
    link_bytes: float = 0.0
    hbm_bytes: float = 0.0
    sms: int = 0

    def add(
        self, name: str, op: str, msg: float, ranks: int, calls: float,
        *, overlap: float = 0.0, bandwidth_overlap_us: float = 0.0,
        cross_node: bool = False, skew: float = 1.0,
    ) -> None:
        if calls <= 0 or msg <= 0 or ranks <= 1:
            return
        ic = replace(self.ic, ranks_per_node=1) if cross_node else self.ic
        report = analyze_collective(op, msg, ranks, ic, protocol=self.protocol, skew_factor=skew)
        duration = calls * report["T_collective_us"]
        hidden = overlap * duration + min(
            (1 - overlap) * calls * report["T_bandwidth_us"], bandwidth_overlap_us
        )
        self.exposed[name] = self.exposed.get(name, 0.0) + duration - hidden
        if hidden > 0:
            self.overlapped[name] = self.overlapped.get(name, 0.0) + hidden
            self.sms = max(self.sms, report["comm_sms_used"])
        self.link_bytes += calls * report["link_bytes_per_rank"]
        self.hbm_bytes += calls * report["hbm_comm_bytes_per_rank"]

    def add_tp(self, msg: float, calls: float, strategy: ParallelStrategy, compute_us: float) -> None:
        operations = ("reduce_scatter", "all_gather") if strategy.sequence_parallel else ("all_reduce",)
        for op in operations:
            limit = 0.0
            if strategy.async_tp_overlap and strategy.tp > 1:
                primitive = analyze_collective(op, msg, strategy.tp, self.ic, protocol=self.protocol)
                limit = min(0.65 * calls * primitive["T_bandwidth_us"], compute_us / len(operations))
            self.add("tp", op, msg, strategy.tp, calls, bandwidth_overlap_us=limit)

    def add_context(self, msg: float, rings: float, degrees: ParallelStrategy, compute_us: float) -> None:
        hops = degrees.cp - 1
        if hops <= 0 or rings <= 0 or msg <= 0:
            return
        remote = degrees.cp * degrees.tp > self.ic.ranks_per_node
        fabric = replace(self.ic, ranks_per_node=1) if remote else self.ic
        hop_us = analyze_collective("p2p", msg, 2, fabric, protocol=self.protocol)["T_collective_us"]
        calls = hops * rings
        # Expose at least the final hop when the available attention work cannot cover the ring.
        overlap = min(compute_us, max(0.0, calls * hop_us - min(rings, calls) * hop_us))
        if compute_us >= calls * hop_us:
            overlap = calls * hop_us
        self.add("cp", "p2p", msg, 2, calls, overlap=overlap / (calls * hop_us) if hop_us else 0.0,
                 cross_node=remote)


def _is_pos_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _shape_of(value: Any) -> tuple[int, ...]:
    """Recover the leading tensor shape from a supported input specification."""
    if hasattr(value, "shape") and hasattr(value, "dtype") and hasattr(value, "numel"):
        return tuple(int(d) for d in value.shape)
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (tuple, list)):
        if value and all(_is_pos_int(dim) for dim in value):
            return tuple(int(dim) for dim in value)
        children = value
    else:
        return ()
    return next((shape for child in children if (shape := _shape_of(child))), ())


@dataclass(frozen=True)
class _ModuleProfile:
    work: float
    hbm: float
    saved: float
    act_payload: float
    parameters: int
    trainable: int
    max_param_elems: int
    buffers: int
    blocks: int
    attention_blocks: int
    attention_work: float
    kv_payload: float
    batch: int
    elem_bytes: float
    dtype: str


def _module_profile(model: nn.Module, example_input: Any, gpu: GPU, dtype: Any, train: bool) -> _ModuleProfile:
    from torch import nn
    from .autodiff_bounds import dag_from_torch_module, evaluate_dag_bounds
    from .training_and_concurrency import _dag_saved_act_bytes

    dag = dag_from_torch_module(model, example_input, gpu=gpu, dtype=dtype, input_requires_grad=train)
    if dag.notes.get("trace_error"):
        raise RuntimeError(f"distributed meta trace failed: {dag.notes['trace_error']}")
    bounds = evaluate_dag_bounds(dag, gpu, phase="train_store" if train else "forward")
    gemms = [node for node in dag.nodes if node.kind == "gemm"]
    compute_ops = [
        node for node in dag.nodes
        if node.kind in ("gemm", "conv", "deform_conv", "sdpa", "recurrent_step", "local_prop")
    ]
    # Paired projections usually end at the hidden size and pass through a wider interior.
    payload = min((node.attrs["out_bytes"] for node in compute_ops if node.attrs.get("out_bytes")), default=0.0)
    attention = [node for node in dag.nodes if node.kind == "sdpa"]
    attention_work = sum(node.W_fwd + (node.W_bwd_dx + node.W_bwd_dw if train else 0.0) for node in attention)
    kv_payload = max((node.Q_fwd - 2 * node.attrs.get("out_bytes", 0.0) for node in attention), default=0.0)
    shape = _shape_of(example_input)
    container_blocks = max(
        (
            len(m) for m in model.modules()
            if (isinstance(m, nn.ModuleList) or (m is model and isinstance(m, nn.Sequential))) and len(m) >= 2
        ),
        default=0,
    )
    inferred_blocks = container_blocks or max(1, (len(gemms) // 2) if len(gemms) >= 2 else len(compute_ops))
    return _ModuleProfile(
        bounds["W_tot_GFLOP"] * 1e9,
        bounds["Q_min_io_MB"] * 1e6,
        _dag_saved_act_bytes(dag, "train" if train else "forward"),
        payload or max(dag.input_bytes, dag.output_bytes),
        sum(p.numel() for p in model.parameters()),
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        max((p.numel() for p in model.parameters()), default=0),
        sum(b.numel() * b.element_size() for b in model.buffers()),
        inferred_blocks,
        len(attention), attention_work, max(0.0, kv_payload),
        max(1, shape[0]) if shape else 1, float(dtype_bytes(dag.dtype)), dag.dtype,
    )


def _add_data_parallel(
    comm: _Communication, strategy: ParallelStrategy, weights: float, grads: float, blocks: int,
) -> None:
    dp, zero, micro = strategy.dp, strategy.zero_stage, strategy.num_microbatches
    if dp <= 1:
        return
    if zero == 0:
        comm.add("dp_fsdp", "all_reduce", grads, dp, 1, overlap=0.85)
    elif zero in (1, 2):
        comm.add("dp_fsdp", "reduce_scatter", grads, dp, 1, overlap=0.85)
        comm.add("dp_fsdp", "all_gather", weights, dp, 1)
    else:
        # Reshard after each forward and backward use. Reduce each accumulated gradient once.
        comm.add("dp_fsdp", "all_gather", weights / blocks, dp, 2 * micro)
        comm.add("dp_fsdp", "all_gather", weights / blocks, dp, 2 * (blocks - 1) * micro, overlap=1.0)
        comm.add("dp_fsdp", "reduce_scatter", grads / blocks, dp, 1)
        comm.add("dp_fsdp", "reduce_scatter", grads / blocks, dp, blocks - 1, overlap=1.0)


def _vram_result(static: float, activations: float, reserve_gib: float, gpu: GPU) -> dict[str, Any]:
    if not math.isfinite(reserve_gib) or reserve_gib < 0:
        raise ValueError("vram_reserve_gib must be finite and nonnegative")
    peak = static + activations
    usable = gpu.usable_vram_bytes(reserve_gib=reserve_gib) / _GIB
    return {
        "vram_static_per_gpu_GiB": static / _GIB,
        "vram_act_per_gpu_GiB": activations / _GIB,
        "peak_vram_per_gpu_GiB": peak / _GIB,
        "usable_vram_per_gpu_GiB": usable,
        "fits_vram_per_gpu": peak / _GIB <= usable,
    }


def _sm_avail_ratio(gpu: GPU, comm_sms: int) -> float:
    """Fraction of compute SMs/CUs left for overlapped kernels (dedicated TPU ICI / Apple DMA steals 0)."""
    if comm_sms <= 0 or gpu.vendor not in ("nvidia", "amd") or gpu.sm_count < 16:
        return 1.0
    return max(0.5, (gpu.sm_count - comm_sms) / gpu.sm_count)


def _module_result(
    profile: _ModuleProfile, gpu: GPU, s: ParallelStrategy, ic: InterconnectSpec,
    train: bool, optimizer: str, reserve: float,
) -> dict[str, Any]:
    if s.ep != 1:
        raise ValueError("expert parallelism requires an LLMConfig with routed experts")
    dp, tp, pp, cp, micro = s.dp, s.tp, s.pp, s.cp, s.num_microbatches
    b = profile.elem_bytes
    blocks = max(1, math.ceil(profile.blocks / pp))
    param_bytes = profile.parameters * b
    grad_bytes = profile.trainable * max(2.0, b) if train else 0.0
    opt_bytes, opt_hbm, opt_work = _opt_bytes_and_traffic_per_param(optimizer if train else "none", b, True)
    p_shards = dp if s.zero_stage == 3 else 1
    g_shards = dp if s.zero_stage >= 2 else 1
    o_shards = dp if s.zero_stage >= 1 else 1
    fsdp_unit_bytes = (
        param_bytes / profile.blocks if profile.blocks > 1 else min(param_bytes, profile.max_param_elems * b)
    )
    # Local rank already holds 1/dp of the active FSDP unit; gathering peers adds (dp - 1)/dp of one unit.
    weight_gather = ((dp - 1) / dp) * fsdp_unit_bytes / tp if p_shards > 1 else 0.0
    static = (param_bytes / p_shards + grad_bytes / g_shards + profile.trainable * opt_bytes / o_shards
              + profile.buffers) / (tp * pp) + weight_gather
    inflight = min(pp, micro) if train else 1
    act_shard = 1 / tp if s.sequence_parallel else 0.35 + 0.65 / tp
    act = profile.saved * act_shard * inflight / (pp * cp)
    model_work = profile.work * micro / (tp * pp * cp)
    opt_work_gpu = profile.trainable * opt_work / (tp * pp * o_shards)
    work = model_work + opt_work_gpu
    # CP shards tokens but every CP rank reads the weights for its local queries.
    weight_io = min(profile.hbm, param_bytes * (2 if train else 1))
    hbm = (weight_io + (profile.hbm - weight_io) * act_shard / cp) * micro / pp
    hbm -= weight_io * micro / pp * (1 - 1 / tp)
    hbm += profile.trainable * opt_hbm / (tp * pp * o_shards)

    peak_flops_per_us = gpu.peak_flops(profile.dtype) / 1e6
    alu_peak_per_us = gpu.peak_flops("fp32") / 1e6
    compute_us = model_work / peak_flops_per_us + opt_work_gpu / alu_peak_per_us
    comm = _Communication(ic, s.comm_protocol)
    comm.add_tp(profile.act_payload / cp, (4 if train else 2) * blocks * micro, s, compute_us)
    comm.add_context(
        profile.kv_payload / (tp * cp),
        math.ceil(profile.attention_blocks / pp) * micro * (2 if train else 1),
        s, profile.attention_work * micro / (tp * pp * cp * peak_flops_per_us),
    )
    comm.add(
        "pp", "p2p", profile.act_payload / cp, 2, (pp - 1) * micro * (2 if train else 1),
        cross_node=tp * cp * pp > ic.ranks_per_node,
    )
    if train:
        _add_data_parallel(comm, s, param_bytes / (tp * pp), grad_bytes / (tp * pp), blocks)
        # Context ranks hold replicated parameter shards and contribute gradients from different tokens.
        comm.add("cp_grad", "all_reduce", grad_bytes / (tp * pp * g_shards), cp, 1,
                 cross_node=tp * cp > ic.ranks_per_node)
    elif p_shards > 1:
        comm.add("dp_fsdp", "all_gather", param_bytes / (tp * pp * blocks), dp, micro)
        comm.add("dp_fsdp", "all_gather", param_bytes / (tp * pp * blocks), dp, (blocks - 1) * micro, overlap=1.0)

    sm_ratio = _sm_avail_ratio(gpu, comm.sms)
    flops_per_us = peak_flops_per_us * sm_ratio
    alu_flops_per_us = alu_peak_per_us * sm_ratio
    bw_per_us = gpu.BW / 1e6
    hbm += comm.hbm_bytes
    exposed = sum(comm.exposed.values())
    overlapped = sum(comm.overlapped.values())
    compute_step_us = model_work / flops_per_us + opt_work_gpu / alu_flops_per_us
    busy = max(compute_step_us, hbm / bw_per_us, overlapped)
    bubble = (pp - 1) / (micro + pp - 1)
    step = (busy + exposed) * (micro + pp - 1) / micro
    components = {"compute": compute_step_us, "hbm_memory": hbm / bw_per_us}
    components.update({f"overlapped_{name}_comm": time for name, time in comm.overlapped.items()})
    components.update({f"exposed_{name}_comm": time for name, time in comm.exposed.items()})
    components["pipeline_bubble"] = step * bubble
    global_batch = profile.batch * dp * micro
    solo_time = max(
        (profile.work * dp * micro) / peak_flops_per_us + (profile.trainable * opt_work) / alu_peak_per_us,
        ((weight_io + (profile.hbm - weight_io) * dp) * micro + profile.trainable * opt_hbm) / bw_per_us,
    )
    return {
        "strategy": s.to_dict(),
        "world_size": s.world_size,
        "interconnect": asdict(ic),
        "phase": "train" if train else "forward",
        "global_batch_size": global_batch,
        "batch_per_dp_microbatch": profile.batch,
        **_vram_result(static, act, reserve, gpu),
        "W_per_gpu_GFLOP": work / 1e9,
        "Q_hbm_per_gpu_MB": hbm / 1e6,
        "work_flops_per_gpu": work,
        "model_work_flops_per_gpu": model_work,
        "opt_work_flops_per_gpu": opt_work_gpu,
        "hbm_bytes_per_gpu": hbm,
        "flops_available_per_us": flops_per_us,
        "alu_flops_available_per_us": alu_flops_per_us,
        "hbm_bytes_per_us": bw_per_us,
        "comm_sms_used": comm.sms,
        "sm_avail_ratio": sm_ratio,
        "comm_exposed_us": exposed,
        "comm_overlapped_us": overlapped,
        "comm_exposed_by_axis_us": comm.exposed,
        "comm_overlapped_by_axis_us": comm.overlapped,
        "comm_total_MB": comm.link_bytes / 1e6,
        "hbm_comm_bytes": comm.hbm_bytes,
        "pipeline_bubble_fraction": bubble,
        "T_overlapped_us": busy,
        "T_step_floor_us": step,
        "global_samples_per_sec": global_batch * 1e6 / step if step else 0.0,
        "scaling_efficiency_pct": 100 * solo_time / (s.world_size * step) if step else 0.0,
        "bottleneck": max(components, key=components.__getitem__),
    }


def analyze_distributed_module(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, dtype: Any = "bf16",
    phase: str = "train", optimizer: str = "adamw", vram_reserve_gib: float = 2.0,
) -> dict[str, Any]:
    """Trace one per-replica microbatch on meta and evaluate a distributed step."""
    if phase not in ("train", "forward", "both"):
        raise ValueError("module phase must be train, forward, or both (training step)")
    gpu = gpu or GPU_PRESETS["rtx5090_measured"]
    train = phase != "forward"
    profile = _module_profile(model, example_input, gpu, dtype, train)
    return _module_result(profile, gpu, strategy or ParallelStrategy(), infer_interconnect(gpu, interconnect),
                          train, optimizer, vram_reserve_gib)


def _expert_partition(s: ParallelStrategy) -> tuple[int, int]:
    ranks = s.dp * s.tp * s.cp
    # The TP lanes inside an expert must partition the ranks left after forming EP groups.
    expert_tp = math.gcd(s.tp, ranks // s.ep)
    expert_degree = s.ep * expert_tp
    zero_shards = math.gcd(s.dp, ranks // expert_degree) if s.zero_stage == 3 else 1
    return expert_degree, expert_degree * zero_shards


def _llm_wave(
    cfg: LLMConfig, q: LLMQuantSpec, gpu: GPU, s: ParallelStrategy, ic: InterconnectSpec,
    batch: int, query_len: int, context_len: int, micro: int, prefill: bool,
) -> dict[str, Any]:
    """Evaluate the busiest stage over one prefill or decode wave."""
    tp, cp, pp = s.tp, s.cp, s.pp
    layers = math.ceil(cfg.n_layers / pp)
    full_layers = math.ceil((cfg.n_layers // max(1, cfg.full_attention_interval)) / pp)
    ssm_layers = max(0, layers - full_layers)
    local_queries = math.ceil(query_len / cp) if prefill else 1
    tokens = batch * local_queries
    kv_lanes = min(tp, cfg.kv_heads)
    head_width = cfg.head_dim + cfg.value_head_dim
    b_w, b_a, b_kv = q.weight_bytes_per_elem(), q.act_bytes_per_elem(), q.kv_bytes_per_elem()
    expert_degree, expert_storage_shards = _expert_partition(s)
    expert_params = cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count if cfg.is_moe else 0
    active_expert_params = min(cfg.top_k, cfg.n_routed_experts) * expert_params
    active, _, stored, ff_width = _layer_param_breakdown(cfg, tokens, "balanced_uniform")
    # Pool the tokens served by the EP group before counting distinct expert reads.
    pooled_tokens = tokens * (expert_degree // tp)
    hot_experts = min(cfg.n_routed_experts, max(0, pooled_tokens * cfg.top_k)) if cfg.is_moe else 0
    expert_skew = min(s.ep, max(1.0, s.moe_skew_factor))
    routed_reads = min(cfg.n_routed_experts / expert_degree, hot_experts / expert_degree * expert_skew)
    backbone = active - active_expert_params
    head_weights = cfg.vocab_size * cfg.d_model
    logits_tokens = tokens if prefill and cfg.prefill_full_logits else batch
    kv_budget = cfg.sparse_attn_kv_budget
    attend = min(context_len, kv_budget) if kv_budget > 0 else context_len
    attn_share = tp * (1 if prefill else cp)
    attn_work = full_layers * tokens * cfg.n_q_heads * head_width * attend * (1 if prefill else 2)
    work = (
        2 * layers * tokens * (backbone + active_expert_params * expert_skew) / tp
        + attn_work / attn_share + 2 * logits_tokens * head_weights / tp
    )
    element_work = (
        (2 * layers + 1) * 6 * tokens * cfg.d_model / (tp if s.sequence_parallel else 1)
        + layers * 4 * tokens * ff_width / tp
        + full_layers * 3 * (1 if prefill else 2) * tokens * cfg.n_q_heads * attend / attn_share
        + ssm_layers * 6 * tokens * cfg.ssm_inner_size * cfg.ssm_state_size / tp
    )
    peak = q.tensor_core_flops(gpu) / 1e6
    alu_peak = gpu.peak_flops("fp32") / 1e6
    kv_unit = batch * math.ceil(cfg.kv_heads / kv_lanes) * head_width * b_kv
    kv_write = kv_unit * local_queries / (1 if prefill else cp)
    kv_read = kv_unit * math.ceil((attend + (context_len // 32 if kv_budget else 0)) / cp) if not prefill else 0
    ssm_bytes = batch * ssm_layers * cfg.ssm_inner_size * cfg.ssm_state_size * 4 / tp
    hbm = (
        (layers * (backbone / tp + routed_reads * expert_params) + head_weights / tp) * b_w
        + full_layers * (kv_write + kv_read)
        + ssm_bytes * (1 if prefill else 2)
        + (tokens * cfg.d_model + logits_tokens * cfg.vocab_size) * b_a / tp
    )

    comm = _Communication(ic, s.comm_protocol)
    hidden = tokens * cfg.d_model * b_a
    expert_tp = math.gcd(tp, (s.dp * tp * cp) // s.ep)
    tp_ep_share = max(1, s.ep // math.gcd(s.ep, s.dp * cp))
    comm.add_tp(hidden, layers * micro, s, 0.5 * work * micro / peak)
    if not cfg.is_moe or s.ep == 1:
        comm.add_tp(hidden, layers * micro, s, 0.5 * work * micro / peak)
    elif expert_tp > 1:
        s_exp_tp = replace(s, tp=expert_tp, ep=1, sequence_parallel=False)
        comm.add_tp(hidden / tp_ep_share, layers * micro, s_exp_tp, 0.5 * work * micro / peak)
    if cfg.is_moe and s.ep > 1:
        ep_hidden = hidden / tp_ep_share
        comm.add("ep", "all_to_all", ep_hidden * cfg.top_k, s.ep, 2 * layers * micro,
                 skew=s.moe_skew_factor, cross_node=s.ep > ic.ranks_per_node)
    if prefill:
        comm.add_context(kv_unit * local_queries, full_layers * micro, s, attn_work * micro / (tp * peak))
    elif full_layers:
        # Decode queries are shared across CP ranks. Combine their partial attention outputs.
        comm.add("cp", "all_reduce", hidden / tp, cp, full_layers * micro)
    if s.zero_stage == 3:
        backbone_bytes = (stored - cfg.n_routed_experts * expert_params) * b_w / tp
        comm.add("dp_fsdp", "all_gather", backbone_bytes, s.dp, micro)
        comm.add("dp_fsdp", "all_gather", backbone_bytes, s.dp, (layers - 1) * micro, overlap=1.0)
        expert_dp = expert_storage_shards // expert_degree
        expert_bytes = cfg.n_routed_experts * expert_params * b_w / expert_degree
        comm.add("dp_fsdp", "all_gather", expert_bytes, expert_dp, micro)
        comm.add("dp_fsdp", "all_gather", expert_bytes, expert_dp, (layers - 1) * micro, overlap=1.0)
    # Separately account for the pp - 1 sequential pipeline boundaries.
    comm.add("pp", "p2p", hidden, 2, (pp - 1) * micro,
             cross_node=tp * cp * pp > ic.ranks_per_node)
    sm_ratio = _sm_avail_ratio(gpu, comm.sms)
    compute_us = max(work / peak, element_work / alu_peak) * micro / sm_ratio
    hbm_us = (hbm * micro + comm.hbm_bytes) / (gpu.BW / 1e6)
    serial_us = (2 * layers + 1) * gpu.tau_graph * 1e6 * micro
    components = {"compute": compute_us, "hbm_memory": hbm_us, "serial": serial_us}
    components.update({f"overlapped_{axis}_comm": t for axis, t in comm.overlapped.items()})
    active_us = max(compute_us, hbm_us, serial_us, sum(comm.overlapped.values()))
    exposed_us = sum(t for axis, t in comm.exposed.items() if axis != "pp")
    bubble_us = (active_us + exposed_us) * (pp - 1) / micro
    pipeline_us = comm.exposed.get("pp", 0.0)
    elapsed = active_us + exposed_us + bubble_us + pipeline_us
    components.update({f"exposed_{axis}_comm": t for axis, t in comm.exposed.items()})
    components["pipeline_bubble"] = bubble_us
    return {
        "time_us": elapsed,
        "comm": comm,
        "exposed_us": exposed_us + pipeline_us,
        "bottleneck": max(components, key=components.__getitem__),
    }


def analyze_distributed_llm(
    cfg: LLMConfig, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, prompt_len: int = 4096,
    gen_len: int = 64, batch_size: int = 1, quant: LLMQuantSpec | str = "bf16",
    phase: str = "both", vram_reserve_gib: float = 2.0,
) -> dict[str, Any]:
    """Model prefill and autoregressive generation for a global serving batch."""
    if phase not in ("both", "prefill", "decode", "forward"):
        raise ValueError("LLM serving phase must be prefill, decode, forward, or both")
    if min(prompt_len, batch_size) < 1 or gen_len < 0:
        raise ValueError("batch_size and prompt_len must be positive and gen_len nonnegative")
    if cfg.n_layers < 1 or cfg.kv_heads < 1 or cfg.n_q_heads < 1:
        raise ValueError("LLM layer and head counts must be positive")
    gpu = gpu or GPU_PRESETS["rtx5090_measured"]
    s = strategy or ParallelStrategy()
    if s.ep > 1 and (not cfg.is_moe or cfg.n_routed_experts % s.ep):
        raise ValueError("ep must divide the routed expert count")
    ic = infer_interconnect(gpu, interconnect)
    q = _coerce_quant_spec(quant)
    steps = 0 if phase in ("prefill", "forward") else gen_len
    b_dp = math.ceil(batch_size / s.dp)
    micro = min(s.num_microbatches, b_dp)
    batch = math.ceil(b_dp / micro)
    tp, pp, cp = s.tp, s.pp, s.cp
    _, _, stored, _ = _layer_param_breakdown(cfg, 1, "balanced_uniform")
    expert_params = (cfg.n_routed_experts * cfg.d_model * (cfg.d_expert or cfg.d_ff) * cfg.mlp_matrix_count
                     if cfg.is_moe else 0)
    backbone_params = (
        cfg.n_layers * (stored - expert_params) + cfg.vocab_size * cfg.d_model * (1 if cfg.tie_word_embeddings else 2)
    )
    expert_degree, expert_storage_shards = _expert_partition(s)
    dp_shard = s.dp if s.zero_stage == 3 else 1
    b_w = q.weight_bytes_per_elem()
    weights = (backbone_params / (tp * dp_shard) + cfg.n_layers * expert_params / expert_storage_shards) * b_w / pp
    # The N-gram table is host-offloaded by the LLM preset, and the optional MTP head is inactive here.
    if dp_shard > 1:
        weights += b_w * (stored - expert_params) / tp
        if expert_storage_shards > expert_degree:
            weights += b_w * expert_params / expert_degree
    full_layers = cfg.n_layers // max(1, cfg.full_attention_interval)
    kv_cache = (
        full_layers * b_dp * (prompt_len + steps) * cfg.kv_heads * (cfg.head_dim + cfg.value_head_dim)
        * q.kv_bytes_per_elem() / (min(tp, cfg.kv_heads) * cp * pp)
    )
    ssm_cache = b_dp * (cfg.n_layers - full_layers) * cfg.ssm_inner_size * cfg.ssm_state_size * 4 / (tp * pp)
    workspace = batch * math.ceil(prompt_len / cp) * cfg.d_model * q.act_bytes_per_elem()
    if s.sequence_parallel:
        workspace /= tp

    prefill = _llm_wave(cfg, q, gpu, s, ic, batch, prompt_len, prompt_len, micro, True)
    decode = [
        _llm_wave(cfg, q, gpu, s, ic, batch, 1, prompt_len + token + 1, micro, False)
        for token in range(steps)
    ]
    decode_us = sum(wave["time_us"] for wave in decode)
    tp_us = sum(wave["comm"].exposed.get("tp", 0.0) for wave in decode)
    ep_us = sum(wave["comm"].exposed.get("ep", 0.0) for wave in decode)
    ttft = prefill["time_us"] / 1000
    tpot = decode_us / (1000 * steps) if steps else 0.0
    aggregate = batch_size * steps * 1e6 / decode_us if decode_us else 0.0
    saving_ms = 0.0
    if steps and ic.supports_symmetric_mem and s.comm_protocol == _STANDARD:
        # Protocol changes preserve the tensor shapes and routing. Reprice the same decode waves.
        upgraded = replace(s, comm_protocol=_SYMMETRIC)
        symmetric_us = sum(
            _llm_wave(cfg, q, gpu, upgraded, ic, batch, 1, prompt_len + token + 1, micro, False)["time_us"]
            for token in range(steps)
        )
        saving_ms = max(0.0, (decode_us - symmetric_us) / (1000 * steps))

    return {
        "model": cfg.name,
        "phase": phase,
        "strategy": s.to_dict(),
        "interconnect": asdict(ic),
        "world_size": s.world_size,
        "global_batch_size": batch_size,
        "batch_per_dp_microbatch": batch,
        "effective_num_microbatches": micro,
        "expert_shard_way": expert_degree,
        "vram_weights_per_gpu_GiB": weights / _GIB,
        "vram_kv_cache_per_gpu_GiB": kv_cache / _GIB,
        **_vram_result(weights + kv_cache + ssm_cache, workspace, vram_reserve_gib, gpu),
        "TTFT_ms": ttft,
        "TPOT_mean_ms": tpot,
        "T_e2e_total_ms": ttft + decode_us / 1000,
        "decode_tokens_per_sec_per_gpu": aggregate / s.world_size,
        "aggregate_decode_tokens_per_sec": aggregate,
        "tp_comm_per_tok_ms": tp_us / (1000 * steps) if steps else 0.0,
        "ep_comm_per_tok_ms": ep_us / (1000 * steps) if steps else 0.0,
        "comm_exposed_us": (sum(wave["exposed_us"] for wave in decode) / steps
                            if steps else prefill["exposed_us"]),
        "protocol_saving_possible_ms": saving_ms,
        "bottleneck": (max(decode, key=lambda wave: wave["time_us"])["bottleneck"]
                       if decode else prefill["bottleneck"]),
    }


def _divisors(n: int) -> list[int]:
    low = [i for i in range(1, math.isqrt(n) + 1) if n % i == 0]
    return low + [n // i for i in reversed(low) if i * i != n]


def _parallel_candidates(
    world: int, batch: int, protocols: Sequence[str],
    *, cfg: LLMConfig | None, train: bool, blocks: int, allow_cp: bool,
) -> Sequence[ParallelStrategy]:
    candidates = []
    for tp in _divisors(world):
        if cfg and (cfg.n_q_heads % tp or max(tp, cfg.kv_heads) % min(tp, cfg.kv_heads)):
            continue
        for pp in _divisors(world // tp):
            if pp > blocks:
                continue
            for cp in _divisors(world // (tp * pp)) if allow_cp else (1,):
                dp = world // (tp * pp * cp)
                if dp > batch:
                    continue
                b_dp = math.ceil(batch / dp)
                expert_degrees = (1,)
                if cfg and cfg.is_moe:
                    expert_degrees = _divisors(math.gcd(dp * tp * cp, cfg.n_routed_experts))
                zeros = range(4) if train and dp > 1 else (0,)
                micros = _divisors(b_dp) if pp > 1 else (1,)
                for ep in expert_degrees:
                    for zero in zeros:
                        for micro in micros:
                            for sp in (True, False) if tp > 1 else (False,):
                                for protocol in protocols:
                                    candidates.append(ParallelStrategy(
                                        dp=dp, tp=tp, pp=pp, cp=cp, ep=ep, zero_stage=zero,
                                        sequence_parallel=sp, num_microbatches=micro, comm_protocol=protocol,
                                    ))
    return candidates


def _candidate_metrics(report: dict[str, Any]) -> tuple[float, float, float]:
    return report["latency_us"], -report["throughput_per_sec"], report["peak_vram_per_gpu_GiB"]


def _pareto_frontier(fitting: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frontier = []
    objectives: list[tuple[float, float, float]] = []
    for result in sorted(fitting, key=_candidate_metrics):
        current = _candidate_metrics(result)
        if any(a <= current[0] and b <= current[1] and c <= current[2] and (a, b, c) != current
               for a, b, c in objectives):
            continue
        frontier.append(result)
        if current not in objectives:
            objectives.append(current)
    return frontier


def recommend_optimal_parallelism(
    *, world_size: int, gpu: GPU | None = None, interconnect: InterconnectSpec | str | None = None,
    model: nn.Module | None = None, example_input: Any = None, llm_config: LLMConfig | None = None,
    dtype: Any = "bf16", phase: str = "train", global_batch_size: int = 8, prompt_len: int = 4096,
    gen_len: int = 64, objective: str = "max_throughput", allow_protocols: Sequence[str] = _PROTOCOLS,
) -> dict[str, Any]:
    """Rank VRAM-fitting configurations at a fixed global batch."""
    if not _is_pos_int(world_size) or not _is_pos_int(global_batch_size) or min(int(world_size), int(global_batch_size)) < 1:
        raise ValueError("world_size and global_batch_size must be positive integers")
    world_size = int(world_size)
    global_batch_size = int(global_batch_size)
    if (model is None) == (llm_config is None) or (model is not None and example_input is None):
        raise ValueError("provide either llm_config or both model and example_input")
    if objective not in ("max_throughput", "min_latency", "pareto"):
        raise ValueError("objective must be max_throughput, min_latency, or pareto")
    if not allow_protocols or any(protocol not in _PROTOCOLS for protocol in allow_protocols):
        raise ValueError("allow_protocols must contain known communication protocols")
    gpu = gpu or GPU_PRESETS["rtx5090_measured"]
    ic = infer_interconnect(gpu, interconnect)
    protocols = tuple(p for p in _PROTOCOLS if p in allow_protocols and (p == _STANDARD or ic.supports_symmetric_mem))
    if not protocols:
        raise ValueError("none of the allowed protocols are supported by the interconnect")

    profiles: dict[int, _ModuleProfile] = {}
    train = model is not None and phase != "forward"
    if model is not None:
        from .recurrent_and_gap import _scale_batch_spec

        if phase not in ("train", "forward", "both"):
            raise ValueError("module phase must be train, forward, or both (training step)")
        # A one-sample probe determines graph depth and whether sequence partitioning has an attention ring.
        profiles[1] = _module_profile(model, _scale_batch_spec(example_input, 1), gpu, dtype, train)
        blocks = profiles[1].blocks
        allow_cp = profiles[1].attention_blocks > 0
    else:
        blocks = llm_config.n_layers
        allow_cp = llm_config.n_layers >= max(1, llm_config.full_attention_interval)
        # The default module phase maps to the full generation trajectory for LLMConfig inputs.
        phase = "both" if phase == "train" else phase

    def evaluate(s: ParallelStrategy) -> dict[str, Any]:
        if model is not None:
            from .recurrent_and_gap import _scale_batch_spec

            b_dp = math.ceil(global_batch_size / s.dp)
            b = max(1, math.ceil(b_dp / s.num_microbatches))
            if b not in profiles:
                profiles[b] = _module_profile(model, _scale_batch_spec(example_input, b), gpu, dtype, train)
            result = _module_result(profiles[b], gpu, s, ic, train, "adamw", 2.0)
            latency = result["T_step_floor_us"]
            throughput = global_batch_size * 1e6 / latency if latency else 0.0
            result = {**result, "global_batch_size": global_batch_size, "global_samples_per_sec": throughput}
        else:
            result = analyze_distributed_llm(
                llm_config, gpu, s, interconnect=ic, prompt_len=prompt_len, gen_len=gen_len,
                batch_size=global_batch_size, quant=dtype, phase=phase,
            )
            if phase == "decode" and gen_len:
                latency = result["TPOT_mean_ms"] * 1000
                throughput = result["aggregate_decode_tokens_per_sec"]
            else:
                latency = result["T_e2e_total_ms"] * 1000
                served_tokens = prompt_len if phase in ("prefill", "forward") or not gen_len else gen_len
                throughput = global_batch_size * served_tokens * 1e6 / latency if latency else 0.0
        return {**result, "latency_us": latency, "throughput_per_sec": throughput}

    candidates = _parallel_candidates(
        world_size, global_batch_size, protocols,
        cfg=llm_config, train=train, blocks=blocks, allow_cp=allow_cp,
    )
    results = [evaluate(candidate) for candidate in candidates]
    fitting = [result for result in results if result["fits_vram_per_gpu"]]
    frontier = _pareto_frontier(fitting)
    if not frontier:
        if not results:
            advice = [
                f"No valid parallel factorization of world_size={world_size} matched head/layer counts and "
                f"global_batch_size={global_batch_size} (increase global_batch_size or adjust world_size)."
            ]
        else:
            advice = [f"None of the {len(results)} valid layouts fit the per-GPU VRAM budget."]
            lightest = min(results, key=lambda result: result["peak_vram_per_gpu_GiB"])
            advice.append(f"The lightest layout needs {lightest['peak_vram_per_gpu_GiB']:.2f} GiB per GPU.")
        return {"best": None, "pareto_frontier": [], "advice": advice, "world_size": world_size,
                "num_candidates": len(results), "num_fitting_candidates": 0, "symmetric_sol_upgrade_gain": None}

    def objective_key(result: dict[str, Any]) -> tuple[float, ...]:
        latency, negative_throughput, vram = _candidate_metrics(result)
        strategy = result["strategy"]
        preference = (strategy["tp"] > ic.ranks_per_node, not strategy["sequence_parallel"])
        if objective == "min_latency":
            return latency, negative_throughput, vram, *preference
        if objective == "pareto":
            tps = max(1e-9, -negative_throughput)
            return latency / tps, latency, vram, *preference
        return negative_throughput, latency, vram, *preference

    best = min(frontier, key=objective_key)
    s = ParallelStrategy(**best["strategy"])
    advice = [
        f"DP={s.dp}, TP={s.tp}, PP={s.pp}, CP={s.cp}, EP={s.ep}, ZeRO-{s.zero_stage} gives "
        f"{best['latency_us']:.2f} us and {best['throughput_per_sec']:.1f} "
        f"{'samples' if model is not None else 'tokens'}/s at {best['peak_vram_per_gpu_GiB']:.2f} GiB per GPU "
        f"for a global batch of {global_batch_size}."
    ]
    alternatives = [result for result in fitting if result["strategy"] != best["strategy"] and
                    result["strategy"]["comm_protocol"] == s.comm_protocol]
    comparison = min(alternatives, key=objective_key) if alternatives else None
    if model is not None and s.tp == 1 and ic.topology == "pcie_p2p":
        tp_options = [result for result in alternatives if result["strategy"]["tp"] > 1]
        if tp_options:
            comparison = min(tp_options, key=objective_key)
    if comparison:
        other = comparison["strategy"]
        advice.append(
            f"DP={other['dp']}, TP={other['tp']}, PP={other['pp']}, CP={other['cp']}, EP={other['ep']}, "
            f"ZeRO-{other['zero_stage']} and {other['num_microbatches']} microbatches take {comparison['latency_us']:.2f} us "
            f"with {comparison['comm_exposed_us']:.2f} us exposed communication on {ic.bw_uni_gbs:g} GB/s links."
        )
    else:
        advice.append(f"{len(fitting)} of {len(results)} candidates fit. The selected layout is limited by "
                      f"{best['bottleneck'].replace('_', ' ')} in the model.")
    gain = None
    if ic.supports_symmetric_mem:
        standard = best if s.comm_protocol == _STANDARD else evaluate(replace(s, comm_protocol=_STANDARD))
        symmetric = best if s.comm_protocol == _SYMMETRIC else evaluate(replace(s, comm_protocol=_SYMMETRIC))
        saved = standard["latency_us"] - symmetric["latency_us"]
        fraction = saved / standard["latency_us"] if standard["latency_us"] else 0.0
        gain = {"latency_saved_us": saved, "latency_reduction_pct": 100 * fraction}
        advice.append(
            f"On the same layout, symmetric_sol changes the modeled latency from {standard['latency_us']:.2f} to "
            f"{symmetric['latency_us']:.2f} us ({100 * fraction:+.1f}% latency reduction). "
            "NCCL 2.27/2.28 support depends on the selected path and hardware (arXiv:2607.16100)."
        )
    if s.tp > 1:
        toggled = evaluate(replace(s, sequence_parallel=not s.sequence_parallel))
        saved = abs(toggled["peak_vram_per_gpu_GiB"] - best["peak_vram_per_gpu_GiB"])
        advice.append(f"Sequence parallelism frees {saved:.3f} GiB per GPU here. "
                      f"With SP {'disabled' if s.sequence_parallel else 'enabled'}, the estimate is {toggled['latency_us']:.2f} us.")
    if s.pp > 1:
        b_dp_cur = math.ceil(global_batch_size / s.dp)
        next_micro = next((m for m in _divisors(b_dp_cur) if m > s.num_microbatches), None)
        if next_micro is not None:
            larger = evaluate(replace(s, num_microbatches=next_micro))
            advice.append(f"Using {next_micro} microbatches at the same global batch gives "
                          f"{larger['latency_us']:.2f} us and {larger['peak_vram_per_gpu_GiB']:.2f} GiB per GPU.")
        else:
            bubble = (s.pp - 1) / (s.num_microbatches + s.pp - 1)
            advice.append(f"The fixed batch allows at most {s.num_microbatches} microbatches per DP replica. "
                          f"The pipeline bubble is {100 * bubble:.1f}%.")
    return {
        "best": best, "pareto_frontier": frontier, "advice": advice, "world_size": world_size,
        "num_candidates": len(results), "num_fitting_candidates": len(fitting),
        "symmetric_sol_upgrade_gain": gain,
    }


def prove_distributed_step_z3(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    *, interconnect: InterconnectSpec | str | None = None, dtype: Any = "bf16",
    phase: str = "train", eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Prove the distributed step inequality in the modeled schedule."""
    if not 0 < eps_rel < 1:
        raise ValueError("eps_rel must be between zero and one")
    import z3

    report = analyze_distributed_module(model, example_input, gpu, strategy,
                                        interconnect=interconnect, dtype=dtype, phase=phase)

    def qval(val: float) -> Any:
        frac = Fraction(max(0.0, float(val)))
        return z3.Q(frac.numerator, frac.denominator)

    exposed, overlap, step = z3.Reals("T_exposed T_overlapped T_step")
    s = report["strategy"]
    micro, pp = s["num_microbatches"], s["pp"]
    solver = z3.Solver()
    solver.set(unsat_core=True)
    tc_us = qval(report["model_work_flops_per_gpu"]) / qval(max(1e-9, report["flops_available_per_us"]))
    alu_us = qval(report["opt_work_flops_per_gpu"]) / qval(max(1e-9, report["alu_flops_available_per_us"]))
    constraints = {
        "nonnegative_step": step >= 0,
        "exposed_collectives": exposed >= qval(report["comm_exposed_us"]),
        "compute_capacity": overlap >= tc_us + alu_us,
        "hbm_capacity": overlap * qval(max(1e-9, report["hbm_bytes_per_us"])) >= qval(report["hbm_bytes_per_gpu"]),
        "overlapped_collectives": overlap >= qval(report["comm_overlapped_us"]),
        "pipeline_schedule": micro * step >= (micro + pp - 1) * (overlap + exposed),
    }
    for label, constraint in constraints.items():
        solver.assert_and_track(constraint, label)

    bound = qval(report["T_step_floor_us"])
    eps_q = qval(eps_rel)
    solver.push()
    if float(report["T_step_floor_us"]) > 0.0:
        solver.assert_and_track(step < bound * (1 - eps_q), "faster_step")
    else:
        solver.assert_and_track(step < 0, "faster_step")
    lower_status = solver.check()
    core = [str(label) for label in solver.unsat_core()] if lower_status == z3.unsat else []
    solver.pop()
    solver.add(step <= bound * z3.Q(100001, 100000) + z3.Q(1, 1000000))
    witness_status = solver.check()
    return {
        "proven": lower_status == z3.unsat and witness_status == z3.sat,
        "unsat_core": core,
        "lower_status": str(lower_status),
        "witness_status": str(witness_status),
        "T_step_floor_us": report["T_step_floor_us"],
        "strategy": report["strategy"],
    }


from .lean_utils import safe_lean_ident as _safe_lean_ns
from .lean_utils import write_and_verify_lean


def _lean_certificate_source(report: dict[str, Any], model_name: str = "Model") -> tuple[str, int]:
    flops_rate = max(1, math.ceil(report["flops_available_per_us"]))
    alu_rate = max(1, math.ceil(report["alu_flops_available_per_us"]))
    hbm_rate = max(1, math.ceil(report["hbm_bytes_per_us"]))
    model_flops = max(0, math.floor(report["model_work_flops_per_gpu"]))
    opt_flops = max(0, math.floor(report["opt_work_flops_per_gpu"]))
    hbm = max(0, math.floor(report["hbm_bytes_per_gpu"]))
    exposed = max(0, math.floor(Fraction(max(0.0, float(report["comm_exposed_us"]))) * 1000))
    comm = max(0, math.floor(Fraction(max(0.0, float(report["comm_overlapped_us"]))) * 1000))
    s = report["strategy"]
    micro = max(1, int(s["num_microbatches"]))
    slots = micro + int(s["pp"]) - 1
    tc_ns = (1000 * model_flops) // flops_rate
    alu_ns = (1000 * opt_flops) // alu_rate
    compute_ns = tc_ns + alu_ns
    hbm_ns = (1000 * hbm) // hbm_rate
    busy_ns = max(compute_ns, hbm_ns, comm)
    certified_ns = slots * (exposed + busy_ns) // micro
    ns = _safe_lean_ns(f"DistStep_{model_name}_dp{s['dp']}_tp{s['tp']}_pp{s['pp']}")
    source = f"""import Std

namespace {ns}

def flopsPerUs : Nat := {flops_rate}
def aluFlopsPerUs : Nat := {alu_rate}
def hbmBytesPerUs : Nat := {hbm_rate}
def modelWorkFlops : Nat := {model_flops}
def optWorkFlops : Nat := {opt_flops}
def hbmBytes : Nat := {hbm}
def exposedNs : Nat := {exposed}
def collectiveOverlapNs : Nat := {comm}
def overlapFloorNs : Nat := {busy_ns}
def microbatches : Nat := {micro}
def pipelineSlots : Nat := {slots}
def certifiedNs : Nat := {certified_ns}

structure ValidSchedule where
  stepNs : Nat
  exposedTimeNs : Nat
  tcTimeNs : Nat
  aluTimeNs : Nat
  overlappedTimeNs : Nat
  exposed_ok : exposedNs ≤ exposedTimeNs
  tc_ok : 1000 * modelWorkFlops ≤ flopsPerUs * tcTimeNs
  alu_ok : 1000 * optWorkFlops ≤ aluFlopsPerUs * aluTimeNs
  compute_split_ok : tcTimeNs + aluTimeNs ≤ overlappedTimeNs
  hbm_ok : 1000 * hbmBytes ≤ hbmBytesPerUs * overlappedTimeNs
  comm_ok : collectiveOverlapNs ≤ overlappedTimeNs
  pipeline_ok : pipelineSlots * (exposedTimeNs + overlappedTimeNs) ≤ microbatches * stepNs

theorem distributed_step_lower_bound (s : ValidSchedule) : certifiedNs ≤ s.stepNs := by
  have htc : {tc_ns} ≤ s.tcTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : flopsPerUs * {tc_ns} ≤ 1000 * modelWorkFlops)
      s.tc_ok) (by decide)
  have halu : {alu_ns} ≤ s.aluTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : aluFlopsPerUs * {alu_ns} ≤ 1000 * optWorkFlops)
      s.alu_ok) (by decide)
  have compute : {compute_ns} ≤ s.overlappedTimeNs :=
    Nat.le_trans (Nat.add_le_add htc halu) s.compute_split_ok
  have hbm : {hbm_ns} ≤ s.overlappedTimeNs :=
    Nat.le_of_mul_le_mul_left (Nat.le_trans (by decide : hbmBytesPerUs * {hbm_ns} ≤ 1000 * hbmBytes)
      s.hbm_ok) (by decide)
  have overlap : overlapFloorNs ≤ s.overlappedTimeNs := by
    have which : overlapFloorNs ≤ {compute_ns} ∨ overlapFloorNs ≤ {hbm_ns} ∨
        overlapFloorNs ≤ collectiveOverlapNs := by decide
    rcases which with h | h | h
    · exact Nat.le_trans h compute
    · exact Nat.le_trans h hbm
    · exact Nat.le_trans h s.comm_ok
  have time : exposedNs + overlapFloorNs ≤ s.exposedTimeNs + s.overlappedTimeNs :=
    Nat.add_le_add s.exposed_ok overlap
  have rounded : microbatches * certifiedNs ≤ pipelineSlots * (exposedNs + overlapFloorNs) := by decide
  exact Nat.le_of_mul_le_mul_left
    (Nat.le_trans rounded (Nat.le_trans (Nat.mul_le_mul_left pipelineSlots time) s.pipeline_ok)) (by decide)

#print axioms distributed_step_lower_bound

end {ns}
"""
    return source, certified_ns


def emit_distributed_lean4_certificate(
    model: nn.Module, example_input: Any, gpu: GPU | None = None, strategy: ParallelStrategy | None = None,
    out_path: str | Path = "DistStepCert.lean", *, interconnect: InterconnectSpec | str | None = None,
    dtype: Any = "bf16", phase: str = "train", verify: bool = False,
) -> dict[str, Any]:
    """Write a standalone Lean certificate with conservatively rounded inputs."""
    report = analyze_distributed_module(model, example_input, gpu, strategy,
                                        interconnect=interconnect, dtype=dtype, phase=phase)
    source, certified_ns = _lean_certificate_source(report, model.__class__.__name__)
    lv = write_and_verify_lean(source, out_path, verify=verify, timeout_s=60)
    return {
        "lean_file": str(Path(out_path)),
        "certified_ns": certified_ns,
        "T_step_floor_us": report["T_step_floor_us"],
        "verified": lv["verified"],
        "exit_code": lv["exit_code"],
        "stdout": lv["stdout"],
    }



