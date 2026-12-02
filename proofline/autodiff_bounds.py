"""
autodiff_bounds -- Exact Forward + Reverse-Mode AD DAG lower-bound analyzer.

Models reverse-mode autodiff accurately without floating heuristics:
  - Splits per-op backward into dX (on serial activation-gradient chain) vs dW
    (parallel parameter-gradient branch off the dX critical path).
  - Applies exact adjoint compute ratios (e.g., Linear first-layer skips dX
    when input_requires_grad=False; FlashAttention backward is 2.5x forward, not 2x).
  - Evaluates activation storage (2*A bytes save+reload) vs optimal rematerialization
    min(2*A/BW, W_remat/F) per node.
  - Enforces Hong-Kung / Loomis-Whitney SRAM I/O traffic lower bounds on tiled
    GEMM and SDPA when problem working set exceeds device sm_sram_bytes.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from .custom_ops import (
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    bind_active_tracer,
    cast_module_for_meta,
    intercept_custom_ops,
    is_tracer_paused,
    materialize_meta_inputs,
    meta_trace_guards,
)
from .devices import GPU, GPU_PRESETS, _coarse_grid_size, dtype_bytes
from . import meter as torch_meter


@dataclass
class OpNode:
    id: int
    name: str
    kind: str
    W_fwd: float
    W_bwd_dx: float
    W_bwd_dw: float
    Q_fwd: float
    Q_bwd_store: float
    Q_bwd_remat: float
    Q_hk_fwd: float = 0.0
    Q_hk_bwd: float = 0.0
    act_save_bytes: float = 0.0
    remat_flops: float = 0.0
    tau_fwd: float = 1.0
    tau_bwd: float = 1.0
    parents: tuple[int, ...] = ()
    requires_grad_in: bool = True
    requires_grad_param: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComputeDAG:
    name: str
    nodes: list[OpNode]
    dtype: str = "fp32"
    param_bytes: float = 0.0
    input_bytes: float = 0.0
    output_bytes: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)


def _hong_kung_gemm_io(
    m: int,
    n: int,
    k: int,
    batch: int,
    b_elem: int,
    compulsory_q: float,
    sm_sram_bytes: float,
) -> float:
    """Loomis-Whitney / Hong-Kung tiled GEMM lower bound Q >= W*b / sqrt(M/b)."""
    if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
        return float(compulsory_q)
    work_elems = float(batch) * float(m) * float(n) * float(k)
    tile_elems = max(sm_sram_bytes / max(b_elem, 1), 1.0)
    # 2 * M*N*K ops with 3 tiles of sqrt(M_fast / 3) reuse factor
    tile_side = max(math.sqrt(tile_elems / 3.0), 1.0)
    q_hk = 2.0 * work_elems * float(b_elem) / tile_side
    return max(float(compulsory_q), q_hk)


def _hong_kung_sdpa_io(
    b_heads: int,
    n_q: int,
    n_kv: int,
    d: int,
    b_elem: int,
    compulsory_q: float,
    sm_sram_bytes: float,
    is_causal: bool = False,
) -> float:
    """FlashAttention exact fast-memory I/O lower bound (Dao et al. Thm 2)."""
    working = float(n_kv) * float(d) * float(b_elem)
    if sm_sram_bytes <= 0 or working <= sm_sram_bytes:
        return float(compulsory_q)
    scale = 0.5 if is_causal else 1.0
    # Need O(N_q * N_kv * d^2 * b^2 / M_sram) slow-memory transfers
    q_fa = scale * 4.0 * float(b_heads) * float(n_q) * float(n_kv) * float(d * d) * float(b_elem * b_elem) / sm_sram_bytes
    return max(float(compulsory_q), q_fa)


class _DAGTraceMeter(TorchDispatchMode):
    """Unified FakeTensor/Meta tracer capturing exact OpNode DAG edges, fused stage traffic,
    per-op counters (`rec`), and byte-range parameter L2 reuse in a single pass."""

    def __init__(
        self,
        sm_sram_bytes: float = 128.0 * 1024.0,
        b_elem: int = 2,
        input_requires_grad: bool = False,
    ) -> None:
        super().__init__()
        self.sm_sram_bytes = float(sm_sram_bytes)
        self.b_elem = int(b_elem)
        self.input_requires_grad = bool(input_requires_grad)

        self._live_tensors: list[torch.Tensor] = []
        # id(tensor) -> (root_id, node_id | None, stage_id | None, nbytes, is_param, is_model_input)
        self._tinfo: dict[int, tuple[int, int | None, int | None, int, bool, bool]] = {}
        self._root_bytes: dict[int, int] = {}
        self._tensor_range: dict[int, tuple[int, int] | None] = {}
        self._tensor_view_sig: dict[int, tuple[Any, ...]] = {}

        # DAG outputs
        self.nodes: list[OpNode] = []
        self.ext_inputs_bytes: dict[int, int] = {}
        self.param_roots: dict[int, int] = {}
        self.param_root_ids: set[int] = set()
        self.model_input_roots: set[int] = set()
        self.final_outputs_bytes: int = 0
        self.final_stage_out_bytes: int = 0

        # Unified stage-fused & per-op summary (eliminates separate CostMeter pass)
        self.rec: dict[str, dict[str, int]] = {}
        self.n_ops: int = 0
        self.n_kernels: int = 0
        self.n_views: int = 0
        self.stage_flops: list[float] = []
        self.stage_ext_read_bytes: list[int] = []
        self.stage_kinds: list[str] = []
        self.stage_serial_steps: list[float] = []
        self.stage_bwd_ratios: list[float] = []
        self._stage_read_roots: list[dict[int, int]] = []
        self._stage_param_intervals: list[dict[int, list[tuple[int, int]]]] = []
        self._stage_param_sigs: list[dict[int, dict[tuple[Any, ...], int]]] = []
        self._stage_escaped: list[dict[int, int]] = []
        self.external_inputs_seen: dict[int, int] = {}
        self.param_stage_reads: dict[int, int] = {}
        self.linalg_panel_steps: int = 0
        self.host_sync_ops: dict[str, int] = {}
        self.custom_ops_used: dict[str, int] = {}
        self.dynamic_ops_used: dict[str, int] = {}
        self.auto_inferred_ops: dict[str, str] = {}

    @property
    def n_view_ops(self) -> int:
        return self.n_views

    def _init_view_meta(self, t: torch.Tensor, tid: int, nb: int) -> None:
        self._root_bytes[tid] = nb
        self._tensor_range[tid] = (0, nb)
        try:
            self._tensor_view_sig[tid] = (
                0,
                tuple(int(s) for s in t.shape),
                tuple(int(s) for s in t.stride()),
                int(t.element_size()),
            )
        except Exception:
            self._tensor_view_sig[tid] = (0, tuple(int(s) for s in t.shape), (), int(t.element_size()))

    def register_model_inputs(self, x: Any) -> None:
        for t in torch_meter._iter_tensors(x):
            tid = id(t)
            self._live_tensors.append(t)
            nb = torch_meter._tensor_nbytes(t)
            self._tinfo[tid] = (tid, None, None, nb, False, True)
            self._init_view_meta(t, tid, nb)
            self.model_input_roots.add(tid)
            self.ext_inputs_bytes[tid] = nb

    def register_params(self, model: torch.nn.Module) -> float:
        tot = 0
        for p in list(model.parameters()) + list(model.buffers()):
            if p is None:
                continue
            tid = id(p)
            self._live_tensors.append(p)
            nb = torch_meter._tensor_nbytes(p)
            is_p = isinstance(p, torch.nn.Parameter)
            self._tinfo[tid] = (tid, None, None, nb, is_p, False)
            self._init_view_meta(p, tid, nb)
            if is_p:
                self.param_roots[tid] = nb
                self.param_root_ids.add(tid)
                tot += nb
        return float(tot)

    def register_parameters(self, model: torch.nn.Module) -> None:
        self.register_params(model)

    def _get_info(self, t: torch.Tensor) -> tuple[int, int | None, int | None, int, bool, bool]:
        tid = id(t)
        info = self._tinfo.get(tid)
        if info is not None:
            return info
        self._live_tensors.append(t)
        nb = torch_meter._tensor_nbytes(t)
        info = (tid, None, None, nb, False, False)
        self._tinfo[tid] = info
        self._init_view_meta(t, tid, nb)
        return info

    def _record_stage_read(
        self,
        sid: int,
        root_id: int,
        p_sid: int | None,
        nb: int,
        byte_range: tuple[int, int] | None = None,
        view_sig: tuple[Any, ...] | None = None,
    ) -> None:
        if nb <= 0 or p_sid == sid:
            return
        max_nb = self._root_bytes.get(root_id, nb)
        if root_id in self.param_root_ids and byte_range is not None:
            prev_ivs = self._stage_param_intervals[sid].get(root_id, [])
            new_ivs = torch_meter._merge_byte_intervals(
                [*prev_ivs, (max(0, byte_range[0]), min(max_nb, byte_range[1]))]
            )
            new_cov = min(max_nb, sum(e - s for s, e in new_ivs))
            self._stage_param_intervals[sid][root_id] = new_ivs
            already = self._stage_read_roots[sid].get(root_id, 0)
            new_total = min(max_nb, max(already, new_cov))
        else:
            already = self._stage_read_roots[sid].get(root_id, 0)
            new_total = min(max_nb, already + nb)
            if root_id in self.param_root_ids and view_sig is not None:
                sig_map = self._stage_param_sigs[sid].setdefault(root_id, {})
                sig_map[view_sig] = max(sig_map.get(view_sig, 0), min(max_nb, nb))
        delta = new_total - already
        if delta > 0:
            self._stage_read_roots[sid][root_id] = new_total
            self.stage_ext_read_bytes[sid] += delta
        if p_sid is None:
            prev_ext = self.external_inputs_seen.get(root_id, 0)
            self.external_inputs_seen[root_id] = max(prev_ext, new_total)
        else:
            prev_w = self._stage_escaped[p_sid].get(root_id, 0)
            self._stage_escaped[p_sid][root_id] = max(prev_w, min(max_nb, nb))

    def _new_stage(self, kind: str, serial_steps: float = 1.0, bwd_ratio: float = 2.0) -> int:
        sid = len(self.stage_flops)
        self.stage_flops.append(0.0)
        self.stage_ext_read_bytes.append(0)
        self.stage_kinds.append(kind)
        self.stage_serial_steps.append(max(1.0, float(serial_steps)))
        self.stage_bwd_ratios.append(max(1.0, float(bwd_ratio)))
        self._stage_read_roots.append({})
        self._stage_param_intervals.append({})
        self._stage_param_sigs.append({})
        self._stage_escaped.append({})
        return sid

    def finalize_outputs(self, out: Any) -> float:
        seen_dag: set[int] = set()
        seen_stage: dict[int, int] = {}
        tot_dag = 0
        tot_stage = 0
        for t in torch_meter._iter_tensors(out):
            info = self._tinfo.get(id(t))
            if info is None:
                nb = torch_meter._tensor_nbytes(t)
                tot_dag += nb
                if self.stage_flops:
                    tot_stage += nb
                continue
            root_id, _, p_sid, nb, _, _ = info
            if root_id not in seen_dag:
                seen_dag.add(root_id)
                tot_dag += nb
            if p_sid is None:
                continue
            max_nb = self._root_bytes.get(root_id, nb)
            prev_f = seen_stage.get(root_id, 0)
            new_f = min(max_nb, prev_f + nb)
            tot_stage += max(0, new_f - prev_f)
            seen_stage[root_id] = new_f
            prev_w = self._stage_escaped[p_sid].get(root_id, 0)
            self._stage_escaped[p_sid][root_id] = max(prev_w, new_f)
        self.final_outputs_bytes = tot_dag
        self.final_stage_out_bytes = tot_stage
        return float(tot_dag)

    def stages(self) -> list[tuple[float, int]]:
        out: list[tuple[float, int]] = []
        for sid in range(len(self.stage_flops)):
            w = self.stage_flops[sid]
            q_read = self.stage_ext_read_bytes[sid]
            q_write = sum(self._stage_escaped[sid].values())
            out.append((w, q_read + q_write))
        return out

    def compute_param_l2_reuse(self) -> tuple[list[int], int, int]:
        """Return `(per_stage_l2_hit_bytes, unique_param_bytes_read, max_overlapping_reuse_stages)`."""
        n_st = len(self.stage_flops)
        stage_hits = [0] * n_st
        cum_ivs: dict[int, list[tuple[int, int]]] = {}
        cum_sigs: dict[int, dict[tuple[Any, ...], int]] = {}
        overlap_stage_counts: dict[int, int] = {}

        for sid in range(n_st):
            hit_sid = 0
            st_roots = self._stage_read_roots[sid]
            st_ivs_map = self._stage_param_intervals[sid]
            st_sig_map = self._stage_param_sigs[sid]
            for rid, st_b in st_roots.items():
                if rid not in self.param_root_ids or st_b <= 0:
                    continue
                ivs = st_ivs_map.get(rid)
                if ivs:
                    prev = cum_ivs.get(rid, [])
                    ov = min(st_b, torch_meter._interval_overlap_bytes(ivs, prev))
                    if ov > 0:
                        hit_sid += ov
                        overlap_stage_counts[rid] = overlap_stage_counts.get(rid, 1) + 1
                    elif rid not in overlap_stage_counts:
                        overlap_stage_counts[rid] = 1
                    cum_ivs[rid] = torch_meter._merge_byte_intervals([*prev, *ivs])
                else:
                    sigs = st_sig_map.get(rid, {})
                    prev_s = cum_sigs.setdefault(rid, {})
                    ov_s = 0
                    for sg, sb in sigs.items():
                        if sg in prev_s:
                            ov_s += min(sb, prev_s[sg])
                        prev_s[sg] = max(prev_s.get(sg, 0), sb)
                    ov_s = min(st_b, ov_s)
                    if ov_s > 0:
                        hit_sid += ov_s
                        overlap_stage_counts[rid] = overlap_stage_counts.get(rid, 1) + 1
                    elif rid not in overlap_stage_counts:
                        overlap_stage_counts[rid] = 1
            stage_hits[sid] = hit_sid

        unique_param_bytes = 0
        for rid in self.param_root_ids:
            if rid in cum_ivs:
                u_b = min(self._root_bytes.get(rid, 0), sum(e - s for s, e in cum_ivs[rid]))
                self.external_inputs_seen[rid] = max(self.external_inputs_seen.get(rid, 0), u_b)
                unique_param_bytes += u_b
            elif rid in self.external_inputs_seen:
                unique_param_bytes += self.external_inputs_seen[rid]

        self.param_stage_reads = dict(overlap_stage_counts)
        max_reuse = max(overlap_stage_counts.values(), default=1) if overlap_stage_counts else 0
        return stage_hits, unique_param_bytes, max_reuse

    def build_stage_summary(self) -> dict[str, Any]:
        stage_l2_hits, unique_param_bytes, max_param_reuse = self.compute_param_l2_reuse()
        st_list = self.stages()
        max_stage_act_bytes = max(
            (
                max(0, q - sum(self._stage_read_roots[sid].get(rid, 0) for rid in self.param_root_ids))
                for sid, (_, q) in enumerate(st_list)
            ),
            default=0,
        )
        return {
            "n_ops": self.n_ops,
            "n_kernels": self.n_kernels,
            "n_view_ops": self.n_views,
            "rec": {k: dict(v) for k, v in self.rec.items()},
            "stages": st_list,
            "stage_serial_steps": list(self.stage_serial_steps),
            "stage_bwd_ratios": list(self.stage_bwd_ratios),
            "stage_l2_hits": stage_l2_hits,
            "unique_param_bytes": unique_param_bytes,
            "max_param_reuse": max_param_reuse,
            "max_stage_act_bytes": max_stage_act_bytes,
            "Q_min_io_bytes": float(sum(self.external_inputs_seen.values()) + self.final_stage_out_bytes) if st_list else 0.0,
            "host_sync_ops": dict(self.host_sync_ops),
        }

    def record_custom_op(self, cost: CustomOpCost, in_tensors: list[torch.Tensor], out: Any) -> None:
        self.n_ops += 1
        self.n_kernels += int(cost.kernels)
        if not cost.is_builtin_aten:
            self.custom_ops_used[cost.name] = self.custom_ops_used.get(cost.name, 0) + 1
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if cost.kernels == 0:
            self.n_views += 1
            if in_infos:
                root_id, p_nid, p_sid, _, is_p, is_min = in_infos[0]
                for ot in out_tensors:
                    oid = id(ot)
                    self._live_tensors.append(ot)
                    self._tinfo[oid] = (root_id, p_nid, p_sid, torch_meter._tensor_nbytes(ot), is_p, is_min)
            return

        q_read_raw = int(cost.bytes_read) if cost.bytes_read is not None else sum(torch_meter._tensor_nbytes(t) for t in in_tensors)
        q_write_raw = int(cost.bytes_write) if cost.bytes_write is not None else sum(torch_meter._tensor_nbytes(t) for t in out_tensors)
        op_key = f"aten.{cost.name}" if cost.is_builtin_aten else f"custom.{cost.name}"
        r = self.rec.setdefault(op_key, {"count": 0, "flops": 0, "bytes": 0})
        r["count"] += 1
        r["flops"] += int(cost.flops_fwd)
        r["bytes"] += int(q_read_raw + q_write_raw)

        sid = self._new_stage(cost.kind, serial_steps=cost.serial_steps, bwd_ratio=float(cost.bwd_dx_ratio + cost.bwd_dw_ratio))
        self.stage_flops[sid] = float(cost.flops_fwd)

        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        for idx_in, (root_id, p_nid, p_sid, nb, is_p, is_min) in enumerate(in_infos):
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if p_nid is not None and p_nid not in parent_ids:
                parent_ids.append(p_nid)
            if is_p:
                has_param = True
            else:
                any_act_input = True
                if not is_min:
                    depends_only_on_raw_input = False
            t_in = in_tensors[idx_in] if idx_in < len(in_tensors) else None
            b_rng = self._tensor_range.get(id(t_in)) if t_in is not None else None
            v_sig = self._tensor_view_sig.get(id(t_in)) if t_in is not None else None
            self._record_stage_read(sid, root_id, p_sid, nb, byte_range=b_rng, view_sig=v_sig)

        if cost.bytes_read is not None and self.stage_ext_read_bytes[sid] < int(cost.bytes_read):
            self.stage_ext_read_bytes[sid] = int(cost.bytes_read)

        w_fwd = float(cost.flops_fwd)
        q_in = float(cost.bytes_read) if cost.bytes_read is not None else float(sum(in_bytes_dedup.values()))
        out_bytes = float(cost.bytes_write) if cost.bytes_write is not None else float(sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors))
        q_fwd = q_in + out_bytes
        if cost.sram_hk_bytes_fwd is not None:
            q_hk_fwd = float(cost.sram_hk_bytes_fwd)
        elif cost.kind == "sdpa" and cost.extra_attrs:
            ea = cost.extra_attrs
            q_hk_fwd = _hong_kung_sdpa_io(
                int(ea.get("b_heads", 1)),
                int(ea.get("m", 1)),
                int(ea.get("n", 1)),
                int(ea.get("d", 64)),
                self.b_elem,
                q_fwd,
                self.sm_sram_bytes,
                bool(ea.get("is_causal", False)),
            )
        else:
            q_hk_fwd = q_fwd

        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_param
        w_bwd_dx = float(cost.bwd_dx_ratio) * w_fwd if req_grad_in else 0.0
        w_bwd_dw = float(cost.bwd_dw_ratio) * w_fwd if req_grad_param else 0.0
        q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0)
        if q_hk_bwd <= 0.0:
            q_hk_bwd = q_fwd

        act_save = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        param_b = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        q_bwd_store = out_bytes * (2.0 if req_grad_in else 1.0) + act_save + (param_b if req_grad_param else 0.0)
        q_bwd_remat = out_bytes * (2.0 if req_grad_in else 1.0) + (param_b if req_grad_param else 0.0)

        node_attrs: dict[str, Any] = {
            "is_custom_op": not cost.is_builtin_aten,
            "act_in_bytes": act_save,
            "param_bytes": param_b,
            "out_bytes": out_bytes,
        }
        if cost.extra_attrs:
            node_attrs.update(cost.extra_attrs)
        act_in_roots = [root_id for root_id, _, _, _, is_p, _ in in_infos if not is_p]
        if act_in_roots:
            node_attrs["input_root_id"] = act_in_roots[0]
        if cost.unit_flops is not None:
            node_attrs["unit_flops"] = dict(cost.unit_flops)

        nid = len(self.nodes)
        self.nodes.append(
            OpNode(
                id=nid,
                name=cost.name,
                kind=cost.kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=float(cost.serial_steps),
                tau_bwd=float(cost.serial_steps) if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )
        for idx_o, ot in enumerate(out_tensors):
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = int(cost.bytes_write) if (cost.bytes_write is not None and idx_o == 0 and len(out_tensors) == 1) else torch_meter._tensor_nbytes(ot)
            self._tinfo[oid] = (oid, nid, sid, nb_o, False, False)
            self._tensor_range[oid] = (0, nb_o)
            self._root_bytes[oid] = nb_o

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if is_tracer_paused():
            return func(*args, **kwargs)
        fname = str(func)
        short = torch_meter._short_op_name(fname)
        if short == "_linalg_check_errors":
            self.host_sync_ops[short] = self.host_sync_ops.get(short, 0) + 1
        out, handled_custom = torch_meter._dispatch_or_auto_synthesize(self, func, fname, short, args, kwargs)
        if handled_custom:
            return out
        kind = torch_meter._classify_op(fname)
        if kind == "prim":
            return out

        self.n_ops += 1
        in_tensors = list(torch_meter._iter_tensors((args, kwargs)))
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if kind == "view":
            self.n_views += 1
            r = self.rec.setdefault(fname, {"count": 0, "flops": 0, "bytes": 0})
            r["count"] += 1
            if in_infos:
                root_id, p_nid, p_sid, _, is_p, is_min = in_infos[0]
                base_max = self._root_bytes.get(root_id, 0)
                for ot in out_tensors:
                    oid = id(ot)
                    self._live_tensors.append(ot)
                    nb = torch_meter._tensor_nbytes(ot)
                    capped_nb = min(nb, base_max) if base_max else nb
                    self._tinfo[oid] = (root_id, p_nid, p_sid, capped_nb, is_p, is_min)
                    try:
                        if in_tensors and self._tensor_range.get(id(in_tensors[0])) is not None and ot.is_contiguous():
                            off_b = int(ot.storage_offset()) * int(ot.element_size())
                            end_b = min(base_max, off_b + nb) if base_max else (off_b + nb)
                            self._tensor_range[oid] = (off_b, end_b) if end_b >= off_b else None
                        else:
                            self._tensor_range[oid] = None
                        self._tensor_view_sig[oid] = (
                            int(ot.storage_offset()),
                            tuple(int(s) for s in ot.shape),
                            tuple(int(s) for s in ot.stride()),
                            int(ot.element_size()),
                        )
                    except Exception:
                        self._tensor_range[oid] = None
            return out

        self.n_kernels += 1
        flops_int = torch_meter._op_flops(fname, kind, args, kwargs, out)
        w_fwd = float(flops_int)
        if kind == "embedding" and len(in_tensors) >= 2:
            w_t, idx_t = in_tensors[0], in_tensors[1]
            emb_dim = int(w_t.shape[-1]) if w_t.dim() >= 2 else 1
            gathered_b = min(torch_meter._tensor_nbytes(w_t), int(idx_t.numel()) * emb_dim * int(w_t.element_size()))
            unfused_bytes = gathered_b + torch_meter._tensor_nbytes(idx_t) + sum(torch_meter._tensor_nbytes(t) for t in out_tensors)
            r0 = in_infos[0]
            in_infos = [(r0[0], r0[1], r0[2], gathered_b, r0[4], r0[5]), *in_infos[1:]]
        elif kind == "scatter_atomic" and in_tensors:
            out_primary = out_tensors[0] if out_tensors else None
            _, unfused_bytes, _, _ = torch_meter._scatter_domain_info(short, args, kwargs, in_tensors, out_primary)
        else:
            unfused_bytes = sum(torch_meter._tensor_nbytes(t) for t in in_tensors) + sum(torch_meter._tensor_nbytes(t) for t in out_tensors)

        r = self.rec.setdefault(fname, {"count": 0, "flops": 0, "bytes": 0})
        r["count"] += 1
        r["flops"] += int(flops_int)
        r["bytes"] += int(unfused_bytes)

        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        producer_sids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        for root_id, p_nid, p_sid, nb, is_p, is_min in in_infos:
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if p_nid is not None and p_nid not in parent_ids:
                parent_ids.append(p_nid)
            if p_sid is not None:
                producer_sids.append(p_sid)
            if is_p:
                has_param = True
            else:
                any_act_input = True
                if not is_min:
                    depends_only_on_raw_input = False

        if kind == "pointwise" and producer_sids:
            sid = max(producer_sids)
        else:
            sid = self._new_stage(kind, serial_steps=1.0, bwd_ratio=2.0)

        self.stage_flops[sid] += w_fwd
        for idx_in, (root_id, _, p_sid, nb, _, _) in enumerate(in_infos):
            t_in = in_tensors[idx_in] if idx_in < len(in_tensors) else None
            b_rng = self._tensor_range.get(id(t_in)) if t_in is not None else None
            if kind == "embedding" and idx_in == 0:
                b_rng = None
            v_sig = self._tensor_view_sig.get(id(t_in)) if t_in is not None else None
            self._record_stage_read(sid, root_id, p_sid, nb, byte_range=b_rng, view_sig=v_sig)

        out_bytes = sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors)
        q_in = sum(in_bytes_dedup.values())
        q_fwd = float(q_in + out_bytes)

        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_param

        q_hk_fwd = q_fwd
        q_hk_bwd = q_fwd
        w_bwd_dx = w_fwd if req_grad_in else 0.0
        w_bwd_dw = w_fwd if req_grad_param else 0.0
        tau_fwd = 1.0
        tau_bwd = 1.0
        node_attrs: dict[str, Any] = {}
        act_in_roots = [root_id for root_id, _, _, _, is_p, _ in in_infos if not is_p]
        if act_in_roots:
            node_attrs["input_root_id"] = act_in_roots[0]
        node_attrs["act_in_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        node_attrs["param_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        node_attrs["out_bytes"] = float(out_bytes)
        if any(t.is_complex() for t in in_tensors) or any(t.is_complex() for t in out_tensors):
            node_attrs["is_complex"] = True

        if kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
            n_q, d = int(qt.shape[-2]), int(qt.shape[-1])
            n_kv = int(kt.shape[-2])
            is_causal = bool(kwargs.get("is_causal", False))
            if not is_causal and len(args) > 5 and isinstance(args[5], bool):
                is_causal = args[5]
            w_bwd_dx = 2.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0
            q_hk_fwd = _hong_kung_sdpa_io(b_h, n_q, n_kv, d, self.b_elem, q_fwd, self.sm_sram_bytes, is_causal)
            q_hk_bwd = 2.5 * q_hk_fwd if req_grad_in else q_fwd
        elif kind == "gemm" and len(in_tensors) >= 2:
            t0, t1 = in_tensors[-2], in_tensors[-1]
            if short == "linear":
                x, w = in_tensors[0], in_tensors[1]
                m = x.numel() // max(1, x.shape[-1])
                k = int(x.shape[-1])
                n = int(w.shape[0])
                batch = 1
                node_attrs["has_bias"] = len(in_tensors) >= 3
                node_attrs["is_linear"] = True
            elif short in ("bmm", "baddbmm") and t0.dim() >= 3 and t1.dim() >= 3:
                batch, m, k = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
                n = int(t1.shape[2])
            elif t0.dim() >= 2 and t1.dim() >= 2:
                batch = 1
                m, k = int(t0.numel() // max(1, t0.shape[-1])), int(t0.shape[-1])
                n = int(t1.shape[-1])
            else:
                batch, m, k, n = 1, 1, 1, 1
            node_attrs.update({"batch": batch, "m": m, "k": k, "n": n})
            if has_param:
                node_attrs["is_linear"] = True
            q_hk_fwd = _hong_kung_gemm_io(m, n, k, batch, self.b_elem, q_fwd, self.sm_sram_bytes)
            q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0)
            if not req_grad_param and short in ("bmm", "mm", "matmul", "baddbmm"):
                w_bwd_dx = 2.0 * w_fwd if req_grad_in else 0.0
                w_bwd_dw = 0.0
                q_hk_bwd = 2.0 * q_hk_fwd if req_grad_in else q_fwd
        elif kind == "conv" and len(in_tensors) >= 2:
            q_hk_bwd = (q_fwd if req_grad_in else 0.0) + (q_fwd if req_grad_param else 0.0)
            x, w = in_tensors[0], in_tensors[1]
            ot = out_tensors[0] if out_tensors else None
            if x.dim() == 4 and w.dim() == 4 and ot is not None and ot.dim() == 4:
                stride = kwargs.get("stride", args[3] if len(args) > 3 else (1, 1))
                if isinstance(stride, int):
                    sh = sw = stride
                elif isinstance(stride, (tuple, list)) and len(stride) >= 2:
                    sh, sw = int(stride[0]), int(stride[1])
                else:
                    sh = sw = 1
                node_attrs.update({
                    "batch": int(x.shape[0]),
                    "c_in": int(x.shape[1]),
                    "c_out": int(w.shape[0]),
                    "kh": int(w.shape[2]),
                    "kw": int(w.shape[3]),
                    "h_out": int(ot.shape[2]),
                    "w_out": int(ot.shape[3]),
                    "stride_h": sh,
                    "stride_w": sw,
                })
        elif kind == "reduce":
            w_bwd_dx = 1.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = (0.5 * w_fwd) if req_grad_param else 0.0
        elif kind == "linalg_decomp" and in_tensors and in_tensors[0].dim() >= 2:
            p_dim = min(int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
            self.linalg_panel_steps += p_dim
            tau_fwd = 1.0
            tau_bwd = 1.0
            node_attrs["matrix_rank_min"] = p_dim
            node_attrs["panel_serial_steps"] = p_dim
            node_attrs["matrix_shape"] = (int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
        elif kind == "scatter_atomic" and in_tensors:
            out_primary = out_tensors[0] if out_tensors else None
            n_upd, unf_b, is_accum, (src_rows, dst_rows) = torch_meter._scatter_domain_info(
                short, args, kwargs, in_tensors, out_primary
            )
            q_fwd = float(unf_b)
            q_hk_fwd = q_fwd
            q_hk_bwd = q_fwd
            w_bwd_dx = float(n_upd) if (req_grad_in and is_accum) else 0.0
            w_bwd_dw = 0.0
            node_attrs["atomic_fan_in"] = float(src_rows) / float(max(1, dst_rows))
            node_attrs["src_rows"] = int(src_rows)
            node_attrs["dst_rows"] = int(dst_rows)
            node_attrs["is_accumulating_rmw"] = bool(is_accum)
        elif kind == "pointwise":
            w_bwd_dx = w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0

        act_save = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        param_in_b = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        q_bwd_store = float(out_bytes) * (2.0 if req_grad_in else 1.0) + act_save + (param_in_b if req_grad_param else 0.0)
        q_bwd_remat = float(out_bytes) * (2.0 if req_grad_in else 1.0) + (param_in_b if req_grad_param else 0.0)

        nid = len(self.nodes)
        self.nodes.append(
            OpNode(
                id=nid,
                name=short,
                kind=kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=tau_fwd,
                tau_bwd=tau_bwd if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )

        for ot in out_tensors:
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = torch_meter._tensor_nbytes(ot)
            self._tinfo[oid] = (oid, nid, sid, nb_o, False, False)
            self._tensor_range[oid] = (0, nb_o)
            self._root_bytes[oid] = nb_o
        return out


def dag_from_torch_module(
    model: torch.nn.Module,
    example_input: Any,
    dtype: Any = torch.float32,
    gpu: GPU | None = None,
    input_requires_grad: bool = False,
    custom_ops: Any = None,
    custom_modules: Any = None,
    enable_custom_ops: bool = True,
) -> ComputeDAG:
    """Build exact forward + reverse-mode AD DAG from any PyTorch nn.Module on meta/FakeTensor."""
    g = gpu or GPU_PRESETS["rtx5090_measured"]
    target_dtype = torch_meter._parse_dtype(dtype)
    b_elem = dtype_bytes(target_dtype)

    m_trace = cast_module_for_meta(model, target_dtype)

    hbm_fast_bytes = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    meter = _DAGTraceMeter(sm_sram_bytes=hbm_fast_bytes, b_elem=b_elem, input_requires_grad=input_requires_grad)
    p_bytes = meter.register_params(m_trace)

    err = None
    out_val = None
    with meta_trace_guards(target_dtype), intercept_custom_ops(
        m_trace, custom_ops=custom_ops, custom_modules=custom_modules, enabled=enable_custom_ops
    ):
        with FakeTensorMode(allow_non_fake_inputs=True):
            pos_in, kw_in = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs((pos_in, kw_in))
            with bind_active_tracer(meter), meter, torch.no_grad():
                try:
                    out_val = m_trace(*pos_in, **kw_in)
                except Exception as exc:
                    err = repr(exc)[:240]

        if out_val is None and err is not None:
            meter = _DAGTraceMeter(sm_sram_bytes=hbm_fast_bytes, b_elem=b_elem, input_requires_grad=input_requires_grad)
            p_bytes = meter.register_params(m_trace)
            err = None
            pos_m, kw_m = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs((pos_m, kw_m))
            with bind_active_tracer(meter), meter, torch.no_grad():
                try:
                    out_val = m_trace(*pos_m, **kw_m)
                except Exception as exc:
                    err = repr(exc)[:240]

    out_bytes = meter.finalize_outputs(out_val)
    in_bytes = float(sum(meter.ext_inputs_bytes.values())) if meter.nodes else 0.0
    dt_str = str(target_dtype).replace("torch.", "")
    return ComputeDAG(
        name=model.__class__.__name__,
        nodes=meter.nodes,
        dtype=dt_str,
        param_bytes=p_bytes if meter.nodes else 0.0,
        input_bytes=in_bytes,
        output_bytes=out_bytes if meter.nodes else 0.0,
        notes={
            "n_view_ops": meter.n_views,
            "trace_error": err,
            "custom_ops_used": dict(meter.custom_ops_used),
            "auto_inferred_ops": dict(meter.auto_inferred_ops),
            "dynamic_ops_used": dict(meter.dynamic_ops_used),
            "stage_summary": meter.build_stage_summary(),
        },
    )


def dag_from_op(op_name: str, gpu: GPU | None = None, **kw: Any) -> ComputeDAG:
    """Build exact symbolic AD DAG for canonical analytical operators."""
    g = gpu or GPU_PRESETS["rtx5090_measured"]
    hbm_fast_bytes = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    key = op_name.lower().strip()
    dt = kw.get("dtype", "bf16")
    b_elem = dtype_bytes(dt)

    if key == "gemm":
        B = int(kw.get("B", 1))
        M = int(kw.get("M", 1024))
        N = int(kw.get("N", 1024))
        K = int(kw.get("K", 1024))
        req_in = bool(kw.get("input_requires_grad", True))
        req_p = bool(kw.get("requires_grad_param", True))
        w = float(2 * B * M * N * K)
        q_comp = float((B * M * K + K * N + B * M * N) * b_elem)
        q_hk = _hong_kung_gemm_io(M, N, K, B, b_elem, q_comp, hbm_fast_bytes)
        act_b = float(B * M * K * b_elem)
        node = OpNode(
            0, "gemm", "gemm",
            W_fwd=w,
            W_bwd_dx=w if req_in else 0.0,
            W_bwd_dw=w if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=q_comp + float(B * M * N * b_elem),
            Q_bwd_remat=q_comp + float(B * M * N * b_elem),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0),
            act_save_bytes=act_b,
            remat_flops=w,
            tau_fwd=1.0,
            tau_bwd=1.0 if (req_in or req_p) else 0.0,
            parents=(),
            requires_grad_in=req_in,
            requires_grad_param=req_p,
        )
        return ComputeDAG(f"gemm_{B}x{M}x{N}x{K}", [node], dtype=str(dt), param_bytes=K * N * b_elem,
                          input_bytes=B * M * K * b_elem, output_bytes=B * M * N * b_elem)

    if key == "sdpa":
        B = int(kw.get("B", 1))
        H = int(kw.get("H", 8))
        N = int(kw.get("N", 1024))
        D = int(kw.get("D", 64))
        causal = bool(kw.get("causal", False))
        w = float((2 if causal else 4) * B * H * N * N * D)
        q_comp = float(4 * B * H * N * D * b_elem)
        q_hk = _hong_kung_sdpa_io(H * B, N, N, D, b_elem, q_comp, hbm_fast_bytes, causal)
        node = OpNode(
            0, "sdpa", "sdpa",
            W_fwd=w,
            W_bwd_dx=2.5 * w,
            W_bwd_dw=0.0,
            Q_fwd=q_comp,
            Q_bwd_store=2.5 * q_comp,
            Q_bwd_remat=2.5 * q_comp,
            Q_hk_fwd=q_hk,
            Q_hk_bwd=2.5 * q_hk,
            act_save_bytes=float(3 * B * H * N * D * b_elem),
            remat_flops=w,
            tau_fwd=1.0,
            tau_bwd=1.0,
            parents=(),
            requires_grad_in=True,
            requires_grad_param=False,
        )
        return ComputeDAG(f"sdpa_B{B}_H{H}_N{N}_D{D}", [node], dtype=str(dt), param_bytes=0.0,
                          input_bytes=3 * B * H * N * D * b_elem, output_bytes=B * H * N * D * b_elem)

    if key == "recurrent_wm":
        d_model = int(kw.get("d_model", 160))
        d_ff = int(kw.get("d_ff", 320))
        k_m = int(kw.get("k_m", 16))
        k_e = int(kw.get("k_e", 8))
        ctx_len = int(kw.get("ctx_len", 6))
        T = int(kw.get("T", 8))
        k_grad = int(kw.get("k_grad", min(T, 2)))
        k_warm = max(0, T - k_grad)
        horizon = int(kw.get("horizon", 4))
        B = int(kw.get("B", 1))
        dt = kw.get("dtype", "fp32")
        b_elem = dtype_bytes(dt)

        n_seq = k_m + k_e + ctx_len
        step_dyn_per_tok = float(2 * (2 * (4 * d_model * d_model + 2 * d_model * d_ff) + 4 * k_m * d_model))
        core_per_tok = float(2 * (8 * d_model * d_model + 4 * d_model * d_ff) + 2 * 4 * n_seq * d_model)
        w_step = float(B * (ctx_len * step_dyn_per_tok + n_seq * core_per_tok))
        w_roll = float(B * step_dyn_per_tok)
        param_bytes = float(1_038_251 * b_elem)
        act_bytes = float(B * n_seq * d_model * b_elem)
        q_step = act_bytes * 2.0 + (param_bytes if T == 1 else 0.0)

        nodes: list[OpNode] = []
        prev: tuple[int, ...] = ()
        for t in range(T):
            is_grad_step = t >= k_warm
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"infer_step_{t}", "recurrent_step",
                    W_fwd=w_step,
                    W_bwd_dx=w_step if is_grad_step else 0.0,
                    W_bwd_dw=w_step if is_grad_step else 0.0,
                    Q_fwd=q_step + (param_bytes if nid == 0 else 0.0),
                    Q_bwd_store=(act_bytes * 2.0 + param_bytes * 0.25) if is_grad_step else 0.0,
                    Q_bwd_remat=(act_bytes * 1.0 + param_bytes * 0.25) if is_grad_step else 0.0,
                    act_save_bytes=act_bytes if is_grad_step else 0.0,
                    remat_flops=w_step if is_grad_step else 0.0,
                    tau_fwd=6.0,
                    tau_bwd=6.0 if is_grad_step else 0.0,
                    parents=prev,
                    requires_grad_in=is_grad_step,
                    requires_grad_param=is_grad_step,
                )
            )
            prev = (nid,)
        for h in range(horizon):
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"rollout_{h}", "recurrent_rollout",
                    W_fwd=w_roll,
                    W_bwd_dx=w_roll,
                    W_bwd_dw=w_roll,
                    Q_fwd=float(B * 2 * 16 * b_elem),
                    Q_bwd_store=float(B * 4 * 16 * b_elem + param_bytes * 0.1),
                    Q_bwd_remat=float(B * 4 * 16 * b_elem + param_bytes * 0.1),
                    act_save_bytes=float(B * 16 * b_elem),
                    remat_flops=w_roll,
                    tau_fwd=4.0,
                    tau_bwd=4.0,
                    parents=prev,
                    requires_grad_in=True,
                    requires_grad_param=True,
                )
            )
            prev = (nid,)
        return ComputeDAG(
            f"RecurrentWM_T{T}_kgrad{k_grad}_H{horizon}",
            nodes,
            dtype=str(dt),
            param_bytes=param_bytes,
            input_bytes=float(B * ctx_len * 16 * b_elem),
            output_bytes=float(B * horizon * 16 * b_elem),
            notes={"k_warm": k_warm, "k_grad": k_grad, "T": T, "horizon": horizon},
        )

    if key in ("nsi", "nsi_complex", "mg_nsi"):
        C = int(kw.get("C", 32))
        H = int(kw.get("H", 256))
        W_dim = int(kw.get("W", 256))
        K = int(kw.get("K", 5))
        fused = int(kw.get("fused_steps", 1))
        B = int(kw.get("B", 1))
        N = H * W_dim
        passes = math.ceil(K / max(1, fused))
        w_pass = float(B * 40 * C * N * min(fused, K))
        q_pass = float(B * (2 * C * N + 9 * C * N) * b_elem)
        if key == "mg_nsi":
            hc, wc = _coarse_grid_size(H, W_dim)
            if hc * wc > 0:
                w_pass += float(B * 13 * C * N * min(fused, K))
        nodes = []
        prev = ()
        for p in range(passes):
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"{key}_pass_{p}", "local_prop",
                    W_fwd=w_pass,
                    W_bwd_dx=w_pass,
                    W_bwd_dw=w_pass,
                    Q_fwd=q_pass,
                    Q_bwd_store=1.8 * q_pass,
                    Q_bwd_remat=1.2 * q_pass,
                    act_save_bytes=float(B * 2 * C * N * b_elem),
                    remat_flops=w_pass,
                    tau_fwd=1.0,
                    tau_bwd=1.0,
                    parents=prev,
                )
            )
            prev = (nid,)
        return ComputeDAG(
            f"{key}_C{C}_{H}x{W_dim}_K{K}_fuse{fused}",
            nodes,
            dtype=str(dt),
            param_bytes=float(9 * C * b_elem),
            input_bytes=float(B * C * N * b_elem),
            output_bytes=float(B * C * N * b_elem),
        )

    raise ValueError(f"Unsupported op_name={op_name!r}")


def _longest_chain(nodes: list[OpNode], weights: list[float]) -> float:
    if not nodes:
        return 0.0
    dp = [0.0] * len(nodes)
    for i, node in enumerate(nodes):
        best_p = max((dp[p] for p in node.parents if 0 <= p < i), default=0.0)
        dp[i] = best_p + weights[i]
    return max(dp) if dp else 0.0


def evaluate_dag_bounds(dag: ComputeDAG, device: GPU, phase: str = "train_store") -> dict[str, Any]:
    """Compute exact DAG critical-path and hardware lower bounds for forward / backward / train."""
    f_eff = float(device.peak_flops(dag.dtype))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    nodes = dag.nodes

    # Forward totals & critical path
    w_fwd_tot = sum(n.W_fwd for n in nodes)
    q_fwd_stage_tot = sum(n.Q_fwd for n in nodes)
    q_fwd_compulsory = dag.input_bytes + dag.output_bytes + min(dag.param_bytes, q_fwd_stage_tot)
    q_fwd_hk_excess = sum(max(0.0, n.Q_hk_fwd - n.Q_fwd) for n in nodes)
    q_fwd_hk_max_op = max((n.Q_hk_fwd for n in nodes if n.Q_hk_fwd > n.Q_fwd), default=0.0)
    q_fwd_hk_tot = max(q_fwd_compulsory + q_fwd_hk_excess, q_fwd_hk_max_op)
    q_fwd_min_io = max(q_fwd_compulsory, q_fwd_hk_tot)
    s_fwd_crit = _longest_chain(nodes, [n.tau_fwd for n in nodes])
    t_fwd_abs = max(w_fwd_tot / f_eff, q_fwd_min_io / bw, s_fwd_crit * tau_g)
    t_fwd_stage = sum(max(n.W_fwd / f_eff, max(n.Q_fwd, n.Q_hk_fwd) / bw, n.tau_fwd * tau_g) for n in nodes) if nodes else 0.0
    t_fwd_eager = t_fwd_stage + len(nodes) * tau_e

    # Backward: split dX (on serial chain) vs dW (branches in parallel off dX chain, only trailing step adds at most 1*tau if on critical tail)
    # Build reverse DAG dependency order for dX
    children_map: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    for n in nodes:
        for p in n.parents:
            if 0 <= p < len(nodes):
                children_map[p].append(n.id)

    dp_bwd_dx = [0.0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        n = nodes[i]
        dx_step = n.tau_bwd if n.requires_grad_in else 0.0
        best_child = max((dp_bwd_dx[c] for c in children_map[i]), default=0.0)
        dp_bwd_dx[i] = best_child + dx_step
    s_bwd_crit_dx = max(dp_bwd_dx) if dp_bwd_dx else 0.0
    # Wait at most 1 tail kernel if last parameter op uses dW off the earliest activation
    any_dw = any(n.W_bwd_dw > 0 for n in nodes)
    s_bwd_crit = max(s_bwd_crit_dx, (s_fwd_crit * 0.0 + (1.0 if any_dw else 0.0)))

    w_bwd_tot = sum(n.W_bwd_dx + n.W_bwd_dw for n in nodes)
    q_bwd_store_tot = sum(n.Q_bwd_store for n in nodes)
    q_bwd_hk_excess_store = sum(max(0.0, n.Q_hk_bwd - n.Q_bwd_store) for n in nodes)
    q_bwd_hk_excess_remat = sum(max(0.0, n.Q_hk_bwd - n.Q_bwd_remat) for n in nodes)
    q_bwd_hk_max_op = max((n.Q_hk_bwd for n in nodes if n.Q_hk_bwd > n.Q_bwd_store), default=0.0)

    # Optimal rematerialization: per node pay min(2 * act_save / BW, remat_flops / F_eff)
    t_ckpt_extra = 0.0
    w_bwd_remat_tot = w_bwd_tot
    q_bwd_remat_tot = sum(n.Q_bwd_remat for n in nodes)
    remat_nodes = 0
    for n in nodes:
        cost_store = (2.0 * n.act_save_bytes) / bw
        cost_remat = n.remat_flops / f_eff
        if n.act_save_bytes > 0 and n.remat_flops > 0 and (n.requires_grad_in or n.requires_grad_param):
            if cost_remat < cost_store:
                t_ckpt_extra += cost_remat
                w_bwd_remat_tot += n.remat_flops
                remat_nodes += 1
            else:
                t_ckpt_extra += cost_store

    if phase == "forward":
        w_sel, q_sel, q_min_sel, s_sel = w_fwd_tot, q_fwd_stage_tot, q_fwd_min_io, s_fwd_crit
        q_comp_only = q_fwd_compulsory
        t_stage_sel = t_fwd_stage
    elif phase == "train_remat":
        w_sel = w_fwd_tot + w_bwd_remat_tot
        q_sel = q_fwd_stage_tot + q_bwd_remat_tot
        q_train_comp_remat = (
            q_fwd_compulsory
            + dag.output_bytes
            + dag.param_bytes
            + (dag.input_bytes if any(n.requires_grad_in for n in nodes) else 0.0)
        )
        q_min_sel = max(q_train_comp_remat, q_fwd_min_io + dag.param_bytes + q_bwd_hk_excess_remat, q_bwd_hk_max_op)
        q_comp_only = q_train_comp_remat
        s_sel = s_fwd_crit + s_bwd_crit
        t_stage_sel = t_fwd_stage + t_ckpt_extra + sum(
            max((n.W_bwd_dx + n.W_bwd_dw) / f_eff, n.Q_bwd_remat / bw, (n.tau_bwd if (n.requires_grad_in or n.requires_grad_param) else 0.0) * tau_g)
            for n in nodes
        )
    else:  # train_store (default)
        w_sel = w_fwd_tot + w_bwd_tot
        q_sel = q_fwd_stage_tot + q_bwd_store_tot
        q_train_comp_store = 2.0 * dag.input_bytes + 2.0 * dag.param_bytes + 2.0 * dag.output_bytes
        q_min_sel = max(q_train_comp_store, q_fwd_min_io + dag.param_bytes + q_bwd_hk_excess_store, q_bwd_hk_max_op)
        q_comp_only = q_train_comp_store
        s_sel = s_fwd_crit + s_bwd_crit
        t_stage_sel = t_fwd_stage + sum(
            max((n.W_bwd_dx + n.W_bwd_dw) / f_eff, max(n.Q_bwd_store, n.Q_hk_bwd) / bw, (n.tau_bwd if (n.requires_grad_in or n.requires_grad_param) else 0.0) * tau_g)
            for n in nodes
        )

    # Check Hong-Kung dominant term vs compulsory I/O
    q_hk_phase = q_fwd_hk_tot if phase == "forward" else q_min_sel
    t_comp_abs = w_sel / f_eff
    t_mem_abs = q_comp_only / bw
    t_hk_abs = q_hk_phase / bw
    t_ser_abs = s_sel * tau_g
    t_abs_floor = max(t_comp_abs, t_mem_abs, t_hk_abs, t_ser_abs)
    t_stage_floor = max(t_stage_sel, t_abs_floor)

    reg_parts = {
        "compute": t_comp_abs,
        "memory": t_mem_abs,
        "serial": t_ser_abs,
    }
    if t_hk_abs > t_mem_abs * 1.01:
        reg_parts["sram_io"] = t_hk_abs
    binding = max(reg_parts.items(), key=lambda kv: kv[1])[0]

    return {
        "name": dag.name,
        "device": device.name,
        "dtype": dag.dtype,
        "phase": phase,
        "n_nodes": len(nodes),
        "n_views": int(dag.notes.get("n_view_ops", 0)),
        "W_fwd_GFLOP": w_fwd_tot / 1e9,
        "W_bwd_GFLOP": w_bwd_tot / 1e9,
        "W_tot_GFLOP": w_sel / 1e9,
        "Q_min_io_MB": q_min_sel / 1e6,
        "Q_stage_MB": q_sel / 1e6,
        "Q_hk_MB": q_hk_phase / 1e6,
        "S_crit_fwd": s_fwd_crit,
        "S_crit_bwd": s_bwd_crit,
        "S_crit_tot": s_sel,
        "T_abs_floor_us": t_abs_floor * 1e6,
        "T_stage_floor_us": t_stage_floor * 1e6,
        "T_fwd_abs_us": t_fwd_abs * 1e6,
        "T_fwd_stage_us": t_fwd_stage * 1e6,
        "T_eager_us": t_fwd_eager * 1e6,
        "bwd_to_fwd_flops_ratio": (w_bwd_tot / w_fwd_tot) if w_fwd_tot > 0 else 0.0,
        "remat_preferred_nodes": remat_nodes,
        "max_throughput_hz": (1.0 / t_abs_floor) if t_abs_floor > 0 else float("inf"),
        "stage_throughput_hz": (1.0 / t_stage_floor) if t_stage_floor > 0 else float("inf"),
        "binding": binding,
    }
