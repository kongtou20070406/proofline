"""PyTorch frontend: trace tensor identity, mutations, live reads and stage boundaries.

Cost and storage calculations on the resulting graph live in the native kernel.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from proofline._native import stage_traffic
from proofline._native.access import TraceAccess
from proofline._native.graph import gemm_io as _hong_kung_gemm_io  # noqa: F401 (legacy imports)
from proofline._native.graph import sdpa_io as _hong_kung_sdpa_io
from proofline.config import settings
from proofline.graph import meter as torch_meter
from proofline.graph.adjoints import annotate_adjoint
from proofline.graph.analytical import dag_from_op as dag_from_op
from proofline.graph.bounds import evaluate_dag_bounds as evaluate_dag_bounds
from proofline.graph.custom_ops import (
    CustomOpCost,
    bind_active_tracer,
    cast_module_for_meta,
    intercept_custom_ops,
    is_tracer_paused,
    materialize_meta_inputs,
    meta_trace_guards,
)
from proofline.graph.ir import ComputeDAG, OpNode
from proofline.graph.meta_inputs import CapturedOperands
from proofline.graph.metadata import Packet, TensorInfo, _extract_layout_attrs, annotate
from proofline.graph.provenance import bind_view, grouped_heads, mask_origin
from proofline.graph.stages import default_gpu
from proofline.graph.trace import (
    TraceResult,
    trace_assumptions,
    trace_result,
    trace_warnings,
)
from proofline.hardware.devices import GPU, _dtype_key
from proofline.semantics.overload import OverloadEffects, overload_effects


def _infer_compute_dtype(
    kind: str,
    in_tensors: Sequence[torch.Tensor],
    out_tensors: Sequence[torch.Tensor],
) -> str:
    """Infer actual per-op compute dtype from traced operands (preserving mixed precision)."""
    float_in = [t for t in in_tensors if t.is_floating_point() or t.is_complex()]
    float_out = [t for t in out_tensors if t.is_floating_point() or t.is_complex()]
    if kind in ("gemm", "conv", "sdpa") and float_in:
        return str(float_in[0].dtype).replace("torch.", "")
    if float_in:
        best = max(float_in, key=lambda t: int(t.element_size()))
        return str(best.dtype).replace("torch.", "")
    if float_out:
        best = max(float_out, key=lambda t: int(t.element_size()))
        return str(best.dtype).replace("torch.", "")
    if out_tensors:
        return str(out_tensors[0].dtype).replace("torch.", "")
    if in_tensors:
        return str(in_tensors[0].dtype).replace("torch.", "")
    return ""


class _DAGTraceMeter(TorchDispatchMode):
    """Unified FakeTensor/Meta tracer capturing exact OpNode DAG edges, fused stage traffic,
    per-op counters (`rec`), and byte-range parameter L2 reuse in a single pass."""

    def __init__(
        self,
        sm_sram_bytes: float = 128.0 * 1024.0,
        b_elem: int = 2,
        input_requires_grad: bool | Sequence[bool] = False,
        respect_grad_mode: bool = False,
    ) -> None:
        super().__init__()
        self.sm_sram_bytes = float(sm_sram_bytes)
        self._backward_work_ratio: float = float(settings("stages")["backward_work_ratio"])
        self._sdpa_backward_ratio: float = float(settings("graph")["sdpa_backward_ratio"])
        self.b_elem = int(b_elem)
        if isinstance(input_requires_grad, (tuple, list)):
            if not all(isinstance(v, bool) for v in input_requires_grad):
                raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
            self._input_requires_grad_flags: list[bool] | None = [bool(v) for v in input_requires_grad]
            self.input_requires_grad = False
            self.input_grad_policy: str = "per_tensor_requires_grad"
        elif isinstance(input_requires_grad, bool):
            self._input_requires_grad_flags = None
            self.input_requires_grad = bool(input_requires_grad)
            self.input_grad_policy = "all_float_inputs" if self.input_requires_grad else "params_only"
        else:
            raise ValueError(f"input_requires_grad must be a bool or sequence of bool, got {input_requires_grad!r}")
        self.respect_grad_mode = bool(respect_grad_mode)

        self._live_tensors: list[torch.Tensor] = []
        # Aliases keep stable storage and role facts. Producer identity always
        # comes from the current storage version in the native trace session.
        self._tinfo: dict[int, tuple[int, int, bool, bool]] = {}
        self._access: TraceAccess = TraceAccess()
        self._root_bytes: dict[int, int] = {}
        self._tensor_range: dict[int, tuple[int, int] | None] = {}
        self._tensor_view_sig: dict[int, tuple[Any, ...]] = {}

        # DAG outputs
        self.nodes: list[OpNode] = []
        self.ext_inputs_bytes: dict[int, int] = {}
        self.param_roots: dict[int, int] = {}
        self.param_root_ids: set[int] = set()
        self._buffer_root_ids: set[int] = set()
        self._param_requires_grad: set[int] = set()
        self._tensor_carries_grad: dict[int, bool] = {}
        self._tensor_trainable_param: dict[int, bool] = {}
        self._causal_mask_roots: set[int] = set()
        self._causal_mask_nodes: set[int] = set()
        self._mask_provenance: dict[int, dict[str, Any] | None] = {}
        self._mask_node_provenance: dict[int, dict[str, Any]] = {}
        self._const_fill_val: dict[int, Any] = {}
        self._arange_roots: set[int] = set()
        self._tensor_view_mutated: dict[int, bool] = {}
        self._gqa_expand_pending: dict[int, tuple[int, int, int]] = {}
        self._gqa_source: dict[int, tuple[int, int, int | None]] = {}
        self.model_input_roots: set[int] = set()
        self.final_outputs_bytes: int = 0
        self.final_diff_outputs_bytes: int = 0
        self.final_stage_out_bytes: int = 0
        self.output_node_ids: list[int] = []
        self.diff_output_node_ids: list[int] = []
        self.mutated_external_node_ids: list[int] = []
        self.model_outputs: list[dict[str, Any]] = []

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
        self._reads: list[stage_traffic.StageRead] = []
        self._view_ids: dict[tuple[Any, ...], int] = {}
        self._stage_escaped: list[dict[int, int]] = []
        # Track fusible kernel-launch groups independently of legacy `sid` stage accounting
        # so fusible pointwise chains and `pointwise* -> reduce -> pointwise*` (e.g. F.rms_norm)
        # incur 1 mandatory kernel launch in `S_crit` rather than 1 per decomposed ATen op.
        self._node_launch_group: dict[int, int] = {}
        self._launch_group_has_heavy: dict[int, bool] = {}
        self._next_launch_group: int = 0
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
        self._tensor_range[tid] = (0, nb) if t.is_contiguous() else None
        try:
            self._tensor_view_sig[tid] = (
                int(t.storage_offset()),
                tuple(int(s) for s in t.shape),
                tuple(int(s) for s in t.stride()),
                int(t.element_size()),
            )
        except Exception:
            self._tensor_view_sig[tid] = (0, tuple(int(s) for s in t.shape), (), int(t.element_size()))

    def register_model_inputs(
        self,
        x: Any,
        *,
        explicit_grad_flags: Sequence[bool] | None = None,
        apply_tensor_grad: bool = False,
    ) -> None:
        flags = explicit_grad_flags if explicit_grad_flags is not None else self._input_requires_grad_flags
        for idx_t, t in enumerate(torch_meter._iter_tensors(x)):
            tid = id(t)
            self._live_tensors.append(t)
            nb = torch_meter._tensor_nbytes(t)
            self._tinfo[tid] = (tid, nb, False, True)
            self._init_view_meta(t, tid, nb)
            is_diff = bool(t.is_floating_point() or t.is_complex())
            if flags is not None:
                cg = bool((flags[idx_t] if idx_t < len(flags) else False) and is_diff)
            else:
                cg = bool(self.input_requires_grad and is_diff)
            if apply_tensor_grad and is_diff:
                try:
                    t.requires_grad_(cg)
                except Exception:
                    pass
            self._tensor_carries_grad[tid] = cg
            self._tensor_trainable_param[tid] = False
            self.model_input_roots.add(tid)
            self.ext_inputs_bytes[tid] = nb
        self._access.register_external(list(self.model_input_roots))

    def register_params(self, model: torch.nn.Module) -> float:
        tot = 0
        for p in list(model.parameters()) + list(model.buffers()):
            if p is None:
                continue
            tid = id(p)
            self._live_tensors.append(p)
            nb = torch_meter._tensor_nbytes(p)
            is_p = isinstance(p, torch.nn.Parameter)
            p_req_grad = bool(is_p and getattr(p, "requires_grad", False))
            self._tinfo[tid] = (tid, nb, is_p, False)
            self._init_view_meta(p, tid, nb)
            self._tensor_trainable_param[tid] = p_req_grad
            self._tensor_carries_grad[tid] = p_req_grad
            if is_p:
                self.param_roots[tid] = nb
                self.param_root_ids.add(tid)
                if p_req_grad:
                    self._param_requires_grad.add(tid)
                tot += nb
            else:
                self._buffer_root_ids.add(tid)
        self._access.register_external([*self.param_root_ids, *self._buffer_root_ids])
        return float(tot)

    def register_parameters(self, model: torch.nn.Module) -> None:
        self.register_params(model)

    def _resolve_views(self, tensors: Sequence[torch.Tensor]) -> list[TensorInfo]:
        views: list[tuple[int, int, bool, bool]] = []
        for t in tensors:
            tid: int = id(t)
            info: tuple[int, int, bool, bool] | None = self._tinfo.get(tid)
            if info is None:
                self._live_tensors.append(t)
                nb: int = torch_meter._tensor_nbytes(t)
                info = (tid, nb, False, False)
                self._tinfo[tid] = info
                self._init_view_meta(t, tid, nb)
                self._tensor_carries_grad[tid] = False
                self._tensor_trainable_param[tid] = False
            views.append(info)
        return self._access.resolve(views)

    def _collect_operand_attrs(
        self,
        in_tensors: Sequence[torch.Tensor],
        in_infos: Sequence[tuple[int, int | None, int | None, int, bool, bool]],
    ) -> dict[str, Any]:
        ext_inputs: list[dict[str, Any]] = []
        seen_ext: set[tuple[Any, ...]] = set()
        input_parents: list[int | None] = []
        act_shapes: list[tuple[int, ...]] = []
        param_roots_list: list[int] = []
        param_root_bytes: dict[int, int] = {}
        trainable_param_roots: list[int] = []
        trainable_param_root_bytes: dict[int, int] = {}
        first_act_root: int | None = None
        first_act_sig: tuple[Any, ...] | None = None
        has_trainable_param = False
        any_act_carries_grad = False
        gqa_hits: list[tuple[int, int, int, int | None]] = []
        operand_view_mutated: list[bool] = []
        operand_is_param: list[bool] = []
        operand_is_buffer: list[bool] = []
        operand_carries_grad: list[bool] = []
        operand_trainable_param: list[bool] = []
        operand_is_diff_dtype: list[bool] = []
        operand_dtypes: list[str] = []
        operand_bytes: list[int] = []
        operand_root_ids: list[int] = []

        for idx_i, (root_id, p_nid, _, nb, is_p, is_min) in enumerate(in_infos):
            t_in = in_tensors[idx_i] if idx_i < len(in_tensors) else None
            tid = id(t_in) if t_in is not None else -1
            operand_view_mutated.append(bool(tid != -1 and self._tensor_view_mutated.get(tid, False)))
            b_rng = self._tensor_range.get(tid) if t_in is not None else None
            v_sig = self._tensor_view_sig.get(tid) if t_in is not None else None
            is_buf = bool((not is_p) and (root_id in self._buffer_root_ids))
            is_diff_dt = bool(t_in is not None and (t_in.is_floating_point() or t_in.is_complex()))
            dt_name = str(t_in.dtype).replace("torch.", "") if t_in is not None else ""
            operand_is_param.append(bool(is_p))
            operand_is_buffer.append(is_buf)
            operand_is_diff_dtype.append(is_diff_dt)
            operand_dtypes.append(dt_name)
            operand_bytes.append(int(nb))
            operand_root_ids.append(int(root_id))
            input_parents.append(p_nid)
            if is_p:
                param_roots_list.append(root_id)
                param_root_bytes[root_id] = max(param_root_bytes.get(root_id, 0), int(nb))
                is_tp = bool(
                    is_diff_dt
                    and tid != -1
                    and self._tensor_trainable_param.get(tid, root_id in self._param_requires_grad)
                )
                operand_trainable_param.append(is_tp)
                operand_carries_grad.append(is_tp)
                if is_tp:
                    has_trainable_param = True
                    trainable_param_roots.append(root_id)
                    trainable_param_root_bytes[root_id] = max(trainable_param_root_bytes.get(root_id, 0), int(nb))
            else:
                operand_trainable_param.append(False)
                if t_in is not None:
                    act_shapes.append(tuple(int(s) for s in t_in.shape))
                if first_act_root is None:
                    first_act_root = root_id
                    first_act_sig = (root_id, b_rng, v_sig)
                act_cg = bool(is_diff_dt and (not is_buf) and tid != -1 and self._tensor_carries_grad.get(tid, False))
                operand_carries_grad.append(act_cg)
                if act_cg:
                    any_act_carries_grad = True
                if p_nid is None:
                    ek = (root_id, b_rng, v_sig)
                    if ek not in seen_ext:
                        seen_ext.add(ek)
                        ext_inputs.append(
                            {
                                "root_id": root_id,
                                "bytes": int(nb),
                                "shape": tuple(int(s) for s in t_in.shape) if t_in is not None else (),
                                "is_model_input": bool(is_min),
                                "is_buffer": is_buf,
                                "carries_grad": act_cg,
                                "is_diff_dtype": is_diff_dt,
                                "dtype": dt_name,
                                "byte_range": b_rng,
                                "view_sig": v_sig,
                            }
                        )
            if tid != -1:
                gs = self._gqa_source.get(tid)
                if gs is not None:
                    gqa_hits.append((idx_i, gs[0], gs[1], gs[2]))
                elif tid in self._gqa_expand_pending:
                    gp = self._gqa_expand_pending[tid]
                    gqa_hits.append((idx_i, gp[0], gp[1], None))

        return {
            "input_parents": tuple(input_parents),
            "external_inputs": ext_inputs,
            "input_act_shapes": tuple(act_shapes),
            "input_root_id": first_act_root,
            "input_root_sig": first_act_sig,
            "param_root_ids": tuple(param_roots_list),
            "param_root_bytes": param_root_bytes,
            "trainable_param_root_ids": tuple(trainable_param_roots),
            "trainable_param_root_bytes": trainable_param_root_bytes,
            "has_trainable_param": has_trainable_param,
            "any_act_carries_grad": any_act_carries_grad,
            "gqa_hits": gqa_hits,
            "operand_view_mutated": tuple(operand_view_mutated),
            "operand_is_param": tuple(operand_is_param),
            "operand_is_buffer": tuple(operand_is_buffer),
            "operand_carries_grad": tuple(operand_carries_grad),
            "operand_trainable_param": tuple(operand_trainable_param),
            "operand_is_diff_dtype": tuple(operand_is_diff_dtype),
            "operand_dtypes": tuple(operand_dtypes),
            "operand_bytes": tuple(operand_bytes),
            "operand_root_ids": tuple(operand_root_ids),
        }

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
        parameter: bool = root_id in self.param_root_ids
        # The host owns view identities. Only equality of opaque tokens is
        # meaningful to the native stage accountant for strided accesses.
        view: int | None = None
        span: tuple[int, int] | None = None
        if parameter:
            if byte_range is not None:
                span = (max(0, byte_range[0]), max(0, byte_range[1]))
            elif view_sig is not None:
                view = self._view_ids.setdefault(view_sig, len(self._view_ids))
        operand: stage_traffic.OperandRead = (
            root_id, self._root_bytes.get(root_id, nb), p_sid, parameter, span, view
        )
        self._reads.append((sid, nb, operand))

    def _new_stage(self, kind: str, *, serial_steps: float, bwd_ratio: float) -> int:
        sid = len(self.stage_flops)
        self.stage_flops.append(0.0)
        self.stage_ext_read_bytes.append(0)
        self.stage_kinds.append(kind)
        self.stage_serial_steps.append(max(1.0, float(serial_steps)))
        self.stage_bwd_ratios.append(float(bwd_ratio))
        self._stage_escaped.append({})
        return sid

    def finalize_outputs(self, out: Any) -> float:
        seen_dag_intervals: dict[int, list[tuple[int, int]]] = {}
        seen_dag_fallback: dict[int, int] = {}
        seen_diff_intervals: dict[int, list[tuple[int, int]]] = {}
        seen_diff_fallback: dict[int, int] = {}
        seen_stage: dict[int, int] = {}
        out_nids: list[int] = []
        seen_out_nids: set[int] = set()
        diff_out_nids: list[int] = []
        seen_diff_out_nids: set[int] = set()
        model_outs: list[dict[str, Any]] = []
        tot_untracked_dag = 0
        tot_stage = 0
        for t in torch_meter._iter_tensors(out):
            tid = id(t)
            nb_t = torch_meter._tensor_nbytes(t)
            is_diff_ot = bool(t.is_floating_point() or t.is_complex())
            if tid not in self._tinfo:
                tot_untracked_dag += nb_t
                if self.stage_flops:
                    tot_stage += nb_t
                model_outs.append(
                    {
                        "node_id": None,
                        "root_id": tid,
                        "bytes": nb_t,
                        "shape": tuple(int(s) for s in t.shape),
                        "is_model_input": False,
                        "carries_grad": False,
                    }
                )
                continue
            root_id, p_nid, p_sid, nb, _, is_min = self._resolve_views([t])[0]
            cg_out = bool(is_diff_ot and self._tensor_carries_grad.get(tid, False))
            max_nb = self._root_bytes.get(root_id, max(nb, nb_t))
            b_rng = self._tensor_range.get(tid)
            if b_rng is not None:
                prev_ivs = seen_dag_intervals.get(root_id, [])
                seen_dag_intervals[root_id] = torch_meter._merge_byte_intervals(
                    [*prev_ivs, (max(0, b_rng[0]), min(max_nb, b_rng[1]))]
                )
                if cg_out:
                    prev_divs = seen_diff_intervals.get(root_id, [])
                    seen_diff_intervals[root_id] = torch_meter._merge_byte_intervals(
                        [*prev_divs, (max(0, b_rng[0]), min(max_nb, b_rng[1]))]
                    )
            else:
                seen_dag_fallback[root_id] = min(max_nb, max(seen_dag_fallback.get(root_id, 0), nb))
                if cg_out:
                    seen_diff_fallback[root_id] = min(max_nb, max(seen_diff_fallback.get(root_id, 0), nb))
            if p_nid is not None and p_nid not in seen_out_nids:
                seen_out_nids.add(p_nid)
                out_nids.append(p_nid)
            if p_nid is not None and cg_out and p_nid not in seen_diff_out_nids:
                seen_diff_out_nids.add(p_nid)
                diff_out_nids.append(p_nid)
            view: tuple[Any, ...] | None = self._tensor_view_sig.get(tid)
            model_outs.append(
                {
                    "node_id": p_nid,
                    "root_id": root_id,
                    "bytes": int(nb),
                    "shape": tuple(int(s) for s in t.shape),
                    "strides": view[2] if view is not None else None,
                    "storage_offset": view[0] if view is not None else None,
                    "dtype": str(t.dtype).removeprefix("torch."),
                    "is_model_input": bool(is_min),
                    "carries_grad": cg_out,
                }
            )
            if p_sid is None:
                continue
            prev_f = seen_stage.get(root_id, 0)
            if b_rng is not None:
                cov = min(max_nb, sum(e - s for s, e in seen_dag_intervals.get(root_id, [])))
                new_f = max(prev_f, cov)
            else:
                new_f = min(max_nb, max(prev_f, nb))
            tot_stage += max(0, new_f - prev_f)
            seen_stage[root_id] = new_f
            prev_w = self._stage_escaped[p_sid].get(root_id, 0)
            self._stage_escaped[p_sid][root_id] = max(prev_w, new_f)

        tot_dag = tot_untracked_dag
        all_rids = set(seen_dag_intervals.keys()) | set(seen_dag_fallback.keys())
        for rid in all_rids:
            max_nb = self._root_bytes.get(rid, 0)
            iv_cov = sum(e - s for s, e in seen_dag_intervals.get(rid, []))
            fb_cov = seen_dag_fallback.get(rid, 0)
            cov = max(iv_cov, fb_cov)
            tot_dag += min(max_nb, cov) if max_nb > 0 else cov

        tot_diff_dag = 0
        all_diff_rids = set(seen_diff_intervals.keys()) | set(seen_diff_fallback.keys())
        for rid in all_diff_rids:
            max_nb = self._root_bytes.get(rid, 0)
            iv_cov = sum(e - s for s, e in seen_diff_intervals.get(rid, []))
            fb_cov = seen_diff_fallback.get(rid, 0)
            cov = max(iv_cov, fb_cov)
            tot_diff_dag += min(max_nb, cov) if max_nb > 0 else cov

        self.final_outputs_bytes = tot_dag
        self.final_diff_outputs_bytes = tot_diff_dag
        self.final_stage_out_bytes = tot_stage
        self.output_node_ids = out_nids
        self.diff_output_node_ids = diff_out_nids
        self.mutated_external_node_ids = self._access.external_mutations()
        self.model_outputs = model_outs
        return float(tot_dag)

    def _traffic(self) -> stage_traffic.StageTraffic:
        result: stage_traffic.StageTraffic = stage_traffic.account_stages(
            self._reads, self._stage_escaped
        )
        self.external_inputs_seen = result.external_inputs
        self.param_stage_reads = result.reuse
        self.stage_ext_read_bytes = result.reads
        return result

    def stages(self) -> list[tuple[float, int]]:
        return list(zip(self.stage_flops, self._traffic().traffic, strict=True))

    def compute_param_l2_reuse(self) -> tuple[list[int], int, int]:
        """Return cache-hit bytes per stage, unique parameter bytes and max reuse."""
        result: stage_traffic.StageTraffic = self._traffic()
        return result.cache_hits, result.unique_parameters, result.max_reuse

    def build_stage_summary(self) -> dict[str, Any]:
        result: stage_traffic.StageTraffic = self._traffic()
        st_list: list[tuple[float, int]] = list(zip(self.stage_flops, result.traffic, strict=True))
        return {
            "n_nodes": len(self.nodes),
            "n_ops": self.n_ops,
            "n_kernels": self.n_kernels,
            "n_view_ops": self.n_views,
            "rec": {k: dict(v) for k, v in self.rec.items()},
            "stages": st_list,
            "stage_serial_steps": list(self.stage_serial_steps),
            "stage_bwd_ratios": list(self.stage_bwd_ratios),
            "stage_l2_hits": result.cache_hits,
            "unique_param_bytes": result.unique_parameters,
            "max_param_reuse": result.max_reuse,
            "max_stage_act_bytes": result.peak_activations,
            "Q_min_io_bytes": float(sum(self.external_inputs_seen.values()) + self.final_stage_out_bytes) if st_list else 0.0,
            "host_sync_ops": dict(self.host_sync_ops),
        }

    def record_custom_op(self, cost: CustomOpCost, in_tensors: list[torch.Tensor], out: Any) -> None:
        self.n_ops += 1
        self.n_kernels += int(cost.kernels)
        if not cost.is_builtin_aten:
            self.custom_ops_used[cost.name] = self.custom_ops_used.get(cost.name, 0) + 1
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = self._resolve_views(in_tensors)

        if cost.kernels == 0:
            self.n_views += 1
            if in_infos:
                root_id, _, _, _, is_p, is_min = in_infos[0]
                in0_id = id(in_tensors[0]) if in_tensors else -1
                grad_active_v = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
                cg0 = self._tensor_carries_grad.get(in0_id, False) if grad_active_v else False
                tp0 = self._tensor_trainable_param.get(in0_id, False) if grad_active_v else False
                for ot in out_tensors:
                    oid = id(ot)
                    self._live_tensors.append(ot)
                    self._tinfo[oid] = (root_id, torch_meter._tensor_nbytes(ot), is_p, is_min)
                    self._tensor_carries_grad[oid] = bool(cg0 and (ot.is_floating_point() or ot.is_complex()))
                    self._tensor_trainable_param[oid] = tp0
            return

        q_read_raw = int(cost.bytes_read) if cost.bytes_read is not None else sum(torch_meter._tensor_nbytes(t) for t in in_tensors)
        q_write_raw = int(cost.bytes_write) if cost.bytes_write is not None else sum(torch_meter._tensor_nbytes(t) for t in out_tensors)
        op_key = f"aten.{cost.name}" if cost.is_builtin_aten else f"custom.{cost.name}"
        r = self.rec.setdefault(op_key, {"count": 0, "flops": 0, "bytes": 0})
        r["count"] += 1
        r["flops"] += int(cost.flops_fwd)
        r["bytes"] += int(q_read_raw + q_write_raw)

        sid = self._new_stage(cost.kind, serial_steps=cost.serial_steps, bwd_ratio=max(1.0, cost.bwd_dx_ratio + cost.bwd_dw_ratio))
        self.stage_flops[sid] = float(cost.flops_fwd)

        op_meta = self._collect_operand_attrs(in_tensors, in_infos)
        in_bytes_dedup: dict[int, int] = {}
        has_param = False
        any_act_input = False

        for idx_in, (root_id, p_nid, p_sid, nb, is_p, is_min) in enumerate(in_infos):
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if is_p:
                has_param = True
            else:
                any_act_input = True
            t_in = in_tensors[idx_in] if idx_in < len(in_tensors) else None
            b_rng = self._tensor_range.get(id(t_in)) if t_in is not None else None
            v_sig = self._tensor_view_sig.get(id(t_in)) if t_in is not None else None
            self._record_stage_read(sid, root_id, p_sid, nb, byte_range=b_rng, view_sig=v_sig)

        if cost.bytes_read is not None and cost.bytes_read > 0:
            self._reads.append((sid, int(cost.bytes_read), None))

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

        grad_active = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
        req_grad_in = bool(grad_active and op_meta["any_act_carries_grad"])
        req_grad_param = bool(grad_active and op_meta["has_trainable_param"])
        w_bwd_dx = float(cost.bwd_dx_ratio) * w_fwd if req_grad_in else 0.0
        w_bwd_dw = float(cost.bwd_dw_ratio) * w_fwd if req_grad_param else 0.0

        op_cg_eff = op_meta["operand_carries_grad"] if grad_active else tuple(False for _ in op_meta["operand_carries_grad"])
        op_tp_eff = op_meta["operand_trainable_param"] if grad_active else tuple(False for _ in op_meta["operand_trainable_param"])
        act_save = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        param_b = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        if not (req_grad_in or req_grad_param):
            q_bwd_remat = 0.0
            q_bwd_store = 0.0
            q_hk_bwd = 0.0
            act_save_eff = 0.0
        else:
            diff_act_in = float(
                sum(
                    nb
                    for idx_i, (_, _, _, nb, is_p, _) in enumerate(in_infos)
                    if (not is_p) and idx_i < len(op_cg_eff) and op_cg_eff[idx_i]
                )
            )
            train_param_in = float(
                sum(
                    nb
                    for idx_i, (_, _, _, nb, is_p, _) in enumerate(in_infos)
                    if is_p and idx_i < len(op_tp_eff) and op_tp_eff[idx_i]
                )
            )
            q_bwd_remat = float(out_bytes) + diff_act_in + train_param_in
            q_bwd_store = q_bwd_remat + act_save
            q_hk_bwd = max(
                q_bwd_store,
                (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0),
            )
            act_save_eff = act_save

        compute_dtype = _infer_compute_dtype(cost.kind, in_tensors, out_tensors)
        node_attrs: dict[str, Any] = {
            "is_custom_op": not cost.is_builtin_aten,
            "act_in_bytes": act_save,
            "param_bytes": param_b,
            "out_bytes": out_bytes,
            "grad_enabled": bool(grad_active),
            "compute_dtype": compute_dtype,
        }
        if cost.extra_attrs:
            node_attrs.update(cost.extra_attrs)
        if op_meta["input_root_id"] is not None:
            node_attrs["input_root_id"] = op_meta["input_root_id"]
            node_attrs["input_root_sig"] = op_meta["input_root_sig"]
        node_attrs["input_parents"] = op_meta["input_parents"]
        node_attrs["operand_view_mutated"] = op_meta["operand_view_mutated"]
        node_attrs["operand_is_param"] = op_meta["operand_is_param"]
        node_attrs["operand_is_buffer"] = op_meta["operand_is_buffer"]
        node_attrs["operand_carries_grad"] = op_cg_eff
        node_attrs["operand_trainable_param"] = op_tp_eff
        node_attrs["operand_is_diff_dtype"] = op_meta["operand_is_diff_dtype"]
        node_attrs["operand_dtypes"] = op_meta["operand_dtypes"]
        node_attrs["operand_bytes"] = op_meta["operand_bytes"]
        node_attrs["operand_root_ids"] = op_meta["operand_root_ids"]
        node_attrs["external_inputs"] = op_meta["external_inputs"]
        node_attrs["input_act_shapes"] = op_meta["input_act_shapes"]
        node_attrs["param_root_ids"] = op_meta["param_root_ids"]
        node_attrs["param_root_bytes"] = op_meta["param_root_bytes"]
        node_attrs["trainable_param_root_ids"] = op_meta["trainable_param_root_ids"] if grad_active else ()
        node_attrs["trainable_param_root_bytes"] = op_meta["trainable_param_root_bytes"] if grad_active else {}
        node_attrs["act_in_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        node_attrs["param_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        node_attrs["out_bytes"] = float(sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors))
        node_attrs["primary_out_bytes"] = (
            float(torch_meter._tensor_nbytes(out_tensors[0])) if out_tensors else node_attrs["out_bytes"]
        )
        node_attrs["eval_param_only"] = bool(has_param and not any_act_input)
        node_attrs["has_external_input"] = bool(op_meta["external_inputs"])
        node_attrs["in_shapes"] = tuple(tuple(int(s) for s in t.shape) for t in in_tensors[:4])
        if out_tensors:
            node_attrs["out_shape"] = tuple(int(s) for s in out_tensors[0].shape)
        node_attrs.update(_extract_layout_attrs(in_tensors, out_tensors))
        if cost.kind == "sdpa":
            node_attrs["q_carries_grad"] = bool(op_cg_eff[0]) if len(op_cg_eff) >= 1 else False
            node_attrs["k_carries_grad"] = bool(op_cg_eff[1]) if len(op_cg_eff) >= 2 else False
            node_attrs["v_carries_grad"] = bool(op_cg_eff[2]) if len(op_cg_eff) >= 3 else False
            if node_attrs.get("has_attn_mask"):
                mask_idx = 3 if len(in_tensors) >= 4 else -1
                if mask_idx >= 0:
                    mt = in_tensors[mask_idx]
                    m_is_float = bool(mt.is_floating_point())
                    node_attrs.setdefault("attn_mask_is_float", m_is_float)
                    node_attrs.setdefault("attn_mask_is_bool", bool(mt.dtype == torch.bool))
                    node_attrs["attn_mask_carries_grad"] = bool(m_is_float and op_cg_eff[mask_idx])
                else:
                    node_attrs.setdefault("attn_mask_carries_grad", False)
            else:
                node_attrs.setdefault("attn_mask_carries_grad", False)
        if cost.kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            vt = in_tensors[2] if len(in_tensors) >= 3 else kt
            if qt.dim() >= 2 and kt.dim() >= 2:
                b_h_c = torch_meter._prod(qt.shape[:-2])
                kv_tot_c = torch_meter._prod(kt.shape[:-2])
                h_q_c = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h_c)
                h_kv_c = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot_c) if kt.dim() >= 3 else int(h_q_c))
                batch_c = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
                sdpa_defaults = {
                    "batch": int(batch_c),
                    "b_heads": int(b_h_c),
                    "kv_heads_total": int(kv_tot_c),
                    "h_q": h_q_c,
                    "h_kv": h_kv_c,
                    "n_q": int(qt.shape[-2]),
                    "n_kv": int(kt.shape[-2]),
                    "d_head": int(qt.shape[-1]),
                    "d_qk": int(qt.shape[-1]),
                    "d_v": int(vt.shape[-1]) if vt.dim() >= 1 else int(qt.shape[-1]),
                    "b_q": float(qt.element_size()),
                    "b_k": float(kt.element_size()),
                    "b_v": float(vt.element_size()),
                    "b_o": float(out_tensors[0].element_size()) if out_tensors else float(vt.element_size()),
                    "bottom_right": False,
                    "has_attn_mask": False,
                    "attn_mask_bytes": 0,
                    "is_causal": False,
                    "dropout_p": 0.0,
                    "scale": None,
                }
                for sk, sv in sdpa_defaults.items():
                    node_attrs.setdefault(sk, sv)
            if op_meta["gqa_hits"]:
                k_hits = [h for h in op_meta["gqa_hits"] if h[0] == 1]
                v_hits = [h for h in op_meta["gqa_hits"] if h[0] == 2]
                if k_hits and v_hits and k_hits[0][1] == v_hits[0][1] and k_hits[0][2] == v_hits[0][2]:
                    node_attrs["inferred_h_kv"] = k_hits[0][1]
                    node_attrs["gqa_group_inferred"] = k_hits[0][2]
                    node_attrs["gqa_expand_node_ids"] = sorted(
                        {h[3] for h in (*k_hits, *v_hits) if h[3] is not None}
                    )
        if cost.unit_flops is not None:
            node_attrs["unit_flops"] = dict(cost.unit_flops)

        nid = len(self.nodes)
        parent_ids: list[int] = self._access.record(
            nid, sid, op_meta["operand_root_ids"], [id(t) for t in out_tensors]
        )
        lg = self._next_launch_group
        self._next_launch_group += 1
        self._node_launch_group[nid] = lg
        self._launch_group_has_heavy[lg] = cost.kind != "pointwise"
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
                act_save_bytes=act_save_eff,
                remat_flops=w_fwd,
                tau_fwd=float(cost.serial_steps),
                tau_bwd=float(cost.serial_steps) if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(parent_ids),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
                compute_dtype=compute_dtype,
            )
        )
        out_carries_grad = bool(req_grad_in or req_grad_param)
        for idx_o, ot in enumerate(out_tensors):
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = int(cost.bytes_write) if (cost.bytes_write is not None and idx_o == 0 and len(out_tensors) == 1) else torch_meter._tensor_nbytes(ot)
            self._tinfo[oid] = (oid, nb_o, False, False)
            self._tensor_range[oid] = (0, nb_o)
            self._root_bytes[oid] = nb_o
            self._tensor_carries_grad[oid] = bool(out_carries_grad and (ot.is_floating_point() or ot.is_complex()))
            self._tensor_trainable_param[oid] = False
            try:
                self._tensor_view_sig[oid] = (
                    0,
                    tuple(int(s) for s in ot.shape),
                    tuple(int(s) for s in ot.stride()),
                    int(ot.element_size()),
                )
            except Exception:
                self._tensor_view_sig[oid] = (0, tuple(int(s) for s in ot.shape), (), int(ot.element_size()))

    def __torch_dispatch__(
        self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if is_tracer_paused():
            return func(*args, **kwargs)
        fname = str(func)
        short = torch_meter._short_op_name(fname)
        if short in ("_linalg_check_errors", "_local_scalar_dense"):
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
        in_infos = self._resolve_views(in_tensors)

        if kind == "view":
            bind_view(self, fname, short, args, in_tensors, out_tensors, in_infos)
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

        op_meta = self._collect_operand_attrs(in_tensors, in_infos)
        in_bytes_dedup: dict[int, int] = {}
        producer_sids: list[int] = []
        has_param = False
        any_act_input = False

        for root_id, p_nid, p_sid, nb, is_p, is_min in in_infos:
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if p_sid is not None:
                producer_sids.append(p_sid)
            if is_p:
                has_param = True
            else:
                any_act_input = True

        # Writes can target out=, a view, or a Tensor[] with no returned
        # tensors. Resolve the same alias annotations as the FX frontend.
        effects: OverloadEffects = overload_effects(func)
        mutated: dict[int, int] = {}
        for index, name in effects.writes:
            destination: Any = args[index] if index < len(args) else kwargs.get(name)
            for t in torch_meter._iter_tensors(destination):
                mutated[id(t)] = self._tinfo[id(t)][0]
        if not effects.name:
            input_ids: set[int] = {id(t) for t in in_tensors}
            mutated = {id(t): self._tinfo[id(t)][0] for t in out_tensors if id(t) in input_ids}
            if not mutated and short.endswith("_") and not short.endswith("__") and in_infos:
                mutated[id(in_tensors[0])] = in_infos[0][0]
        if len(mutated) == len(out_tensors) == 1 and id(out_tensors[0]) not in mutated:
            # Mutation and output aliasing are distinct: a state update
            # can also return an unrelated, newly allocated result.
            if not effects.name or func._schema.returns[0].alias_info is not None:
                mutated[id(out_tensors[0])] = next(iter(mutated.values()))

        if kind == "pointwise" and producer_sids:
            sid = max(producer_sids)
        else:
            sid = self._new_stage(kind, serial_steps=1.0, bwd_ratio=self._backward_work_ratio)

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

        grad_active = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
        is_non_diff_creation = short in (
            "zeros_like", "ones_like", "full_like", "empty_like",
            "new_zeros", "new_ones", "new_empty", "new_full",
            "rand_like", "randn_like", "randint_like",
            "zeros", "ones", "full", "empty", "arange", "linspace", "eye",
        )
        eff_grad_active = bool(grad_active and not is_non_diff_creation)
        req_grad_in = bool(eff_grad_active and op_meta["any_act_carries_grad"])
        req_grad_param = bool(eff_grad_active and op_meta["has_trainable_param"])

        op_cg_eff = op_meta["operand_carries_grad"] if eff_grad_active else tuple(False for _ in op_meta["operand_carries_grad"])
        op_tp_eff = op_meta["operand_trainable_param"] if eff_grad_active else tuple(False for _ in op_meta["operand_trainable_param"])
        node_attrs: dict[str, Any] = {"grad_enabled": bool(grad_active)}
        if op_meta["input_root_id"] is not None:
            node_attrs["input_root_id"] = op_meta["input_root_id"]
            node_attrs["input_root_sig"] = op_meta["input_root_sig"]
        node_attrs["input_parents"] = op_meta["input_parents"]
        node_attrs["operand_view_mutated"] = op_meta["operand_view_mutated"]
        node_attrs["operand_is_param"] = op_meta["operand_is_param"]
        node_attrs["operand_is_buffer"] = op_meta["operand_is_buffer"]
        node_attrs["operand_carries_grad"] = op_cg_eff
        node_attrs["operand_trainable_param"] = op_tp_eff
        node_attrs["operand_is_diff_dtype"] = op_meta["operand_is_diff_dtype"]
        node_attrs["operand_dtypes"] = op_meta["operand_dtypes"]
        node_attrs["operand_bytes"] = op_meta["operand_bytes"]
        node_attrs["operand_root_ids"] = op_meta["operand_root_ids"]
        node_attrs["external_inputs"] = op_meta["external_inputs"]
        node_attrs["input_act_shapes"] = op_meta["input_act_shapes"]
        node_attrs["param_root_ids"] = op_meta["param_root_ids"]
        node_attrs["param_root_bytes"] = op_meta["param_root_bytes"]
        node_attrs["trainable_param_root_ids"] = op_meta["trainable_param_root_ids"] if eff_grad_active else ()
        node_attrs["trainable_param_root_bytes"] = op_meta["trainable_param_root_bytes"] if eff_grad_active else {}
        node_attrs["act_in_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        node_attrs["param_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        node_attrs["out_bytes"] = float(out_bytes)
        node_attrs["primary_out_bytes"] = (
            float(torch_meter._tensor_nbytes(out_tensors[0])) if out_tensors else float(out_bytes)
        )
        node_attrs["eval_param_only"] = bool(has_param and not any_act_input)
        node_attrs["has_external_input"] = bool(op_meta["external_inputs"])
        node_attrs["in_shapes"] = tuple(tuple(int(s) for s in t.shape) for t in in_tensors[:4])
        if mutated:
            node_attrs["is_inplace"] = True
            node_attrs["write_inputs"] = tuple(
                index for index, t in enumerate(in_tensors) if id(t) in mutated
            )
        elif effects.seeded:
            node_attrs["is_random"] = True
        if short == "_local_scalar_dense":
            node_attrs["is_host_sync"] = True
        if out_tensors:
            node_attrs["out_shape"] = tuple(int(s) for s in out_tensors[0].shape)
        node_attrs.update(_extract_layout_attrs(in_tensors, out_tensors))
        if any(t.is_complex() for t in in_tensors) or any(t.is_complex() for t in out_tensors):
            node_attrs["is_complex"] = True

        call: Packet = Packet(short, args, kwargs, in_tensors, out_tensors, in_infos, op_meta, eff_grad_active)
        annotate(self, call, node_attrs, func)
        out_mprov, out_cfill = mask_origin(self, call, node_attrs)
        gqa_emitted_src: tuple[int, int] | None = grouped_heads(self, call, node_attrs)

        compute_dtype = _infer_compute_dtype(kind, in_tensors, out_tensors)
        node_attrs["compute_dtype"] = compute_dtype
        act_save_raw: float = node_attrs["act_in_bytes"]
        if short in ("add", "sub", "rsub", "neg", "clone", "copy_"):
            act_save_raw = 0.0
        has_any_grad: bool = bool(req_grad_in or req_grad_param)
        if not has_any_grad:
            act_save: float = 0.0
            q_bwd_remat: float = 0.0
            q_bwd_store: float = 0.0
            q_hk_bwd_init: float = 0.0
        else:
            act_save = act_save_raw
            diff_act_in_b = float(
                sum(
                    nb
                    for idx_i, (_, _, _, nb, is_p, _) in enumerate(in_infos)
                    if (not is_p) and idx_i < len(op_cg_eff) and op_cg_eff[idx_i]
                )
            )
            train_param_in_b = float(
                sum(
                    nb
                    for idx_i, (_, _, _, nb, is_p, _) in enumerate(in_infos)
                    if is_p and idx_i < len(op_tp_eff) and op_tp_eff[idx_i]
                )
            )
            # Fix CE-12: dX write size is `diff_act_in_b` (not `out_bytes`).
            q_bwd_remat = float(out_bytes) + diff_act_in_b + train_param_in_b
            q_bwd_store = q_bwd_remat + act_save
            q_hk_bwd_init = q_bwd_store
        nid: int = len(self.nodes)
        writes: list[int] = [id(t) for t in out_tensors if id(t) not in mutated]
        if mutated:
            writes.extend(mutated.values())
        parent_ids: list[int] = self._access.record(nid, sid, op_meta["operand_root_ids"], writes)
        _elementwise_inplace = frozenset({
            "add_", "sub_", "mul_", "div_", "true_divide_", "relu_", "silu_", "gelu_",
            "sigmoid_", "tanh_", "clamp_", "neg_", "abs_", "rsqrt_", "sqrt_", "exp_",
            "log_", "reciprocal_", "pow_", "copy_", "zero_", "fill_",
        })
        is_fusible_pw = (kind == "pointwise") or (short in _elementwise_inplace)
        parent_groups = [self._node_launch_group[p] for p in parent_ids if p in self._node_launch_group]
        if is_fusible_pw and parent_groups:
            lg = max(parent_groups)
            node_tau_fwd = 0.0
            node_tau_bwd = 0.0
        elif (
            kind == "reduce"
            and parent_groups
            and all(not self._launch_group_has_heavy.get(g, True) for g in parent_groups)
        ):
            # A reduction whose inputs come purely from pointwise prologue ops (e.g. F.rms_norm
            # `_to_copy -> pow -> mean`) fuses into that same single kernel launch.
            lg = max(parent_groups)
            self._launch_group_has_heavy[lg] = True
            node_tau_fwd = 0.0
            node_tau_bwd = 0.0
        else:
            lg = self._next_launch_group
            self._next_launch_group += 1
            self._launch_group_has_heavy[lg] = not is_fusible_pw
            node_tau_fwd = 1.0
            node_tau_bwd = float(has_any_grad)
        self._node_launch_group[nid] = lg
        node: OpNode = OpNode(
            id=nid,
            name=short,
            kind=kind,
            W_fwd=w_fwd,
            W_bwd_dx=w_fwd if req_grad_in else 0.0,
            W_bwd_dw=w_fwd if req_grad_param else 0.0,
            Q_fwd=q_fwd,
            Q_bwd_store=q_bwd_store,
            Q_bwd_remat=q_bwd_remat,
            Q_hk_fwd=q_fwd,
            Q_hk_bwd=q_hk_bwd_init,
            act_save_bytes=act_save,
            remat_flops=w_fwd,
            tau_fwd=node_tau_fwd,
            tau_bwd=node_tau_bwd,
            parents=tuple(parent_ids),
            requires_grad_in=req_grad_in,
            requires_grad_param=req_grad_param,
            attrs=node_attrs,
            compute_dtype=compute_dtype,
        )
        annotate_adjoint(self, call, node)
        if out_mprov is not None:
            self._mask_node_provenance[nid] = dict(out_mprov)
            if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
                self._causal_mask_nodes.add(nid)

        self.nodes.append(node)

        out_carries_grad = bool(eff_grad_active and (req_grad_in or req_grad_param))
        for ot in out_tensors:
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = torch_meter._tensor_nbytes(ot)
            ot_cg = bool(out_carries_grad and (ot.is_floating_point() or ot.is_complex()))
            if oid in mutated:
                prev_info = self._tinfo.get(oid)
                is_p_prev = prev_info[2] if prev_info is not None else False
                is_min_prev = prev_info[3] if prev_info is not None else False
                self._tinfo[oid] = (mutated[oid], nb_o, is_p_prev, is_min_prev)
                self._tensor_carries_grad[oid] = ot_cg
            else:
                self._tinfo[oid] = (oid, nb_o, False, False)
                self._tensor_range[oid] = (0, nb_o)
                self._root_bytes[oid] = nb_o
                self._tensor_carries_grad[oid] = ot_cg
                self._tensor_trainable_param[oid] = False
                try:
                    self._tensor_view_sig[oid] = (
                        0,
                        tuple(int(s) for s in ot.shape),
                        tuple(int(s) for s in ot.stride()),
                        int(ot.element_size()),
                    )
                except Exception:
                    self._tensor_view_sig[oid] = (0, tuple(int(s) for s in ot.shape), (), int(ot.element_size()))
            if out_mprov is not None:
                self._mask_provenance[oid] = dict(out_mprov)
                if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
                    self._causal_mask_roots.add(oid)
            if out_cfill is not None:
                self._const_fill_val[oid] = out_cfill
            if short == "arange":
                if len(args) == 1:
                    ar_start, ar_step = kwargs.get("start", 0), kwargs.get("step", 1)
                elif len(args) == 2:
                    ar_start, ar_step = args[0], kwargs.get("step", 1)
                elif len(args) >= 3:
                    ar_start, ar_step = args[0], args[2]
                else:
                    ar_start, ar_step = kwargs.get("start", 0), kwargs.get("step", 1)
                if (
                    isinstance(ar_start, (int, float))
                    and not isinstance(ar_start, bool)
                    and ar_start == 0
                    and isinstance(ar_step, (int, float))
                    and not isinstance(ar_step, bool)
                    and ar_step == 1
                ):
                    self._arange_roots.add(oid)
            if gqa_emitted_src is not None:
                self._gqa_source[oid] = (gqa_emitted_src[0], gqa_emitted_src[1], nid)
        return out


def dag_from_torch_module(
    model: torch.nn.Module,
    example_input: Any,
    dtype: Any = torch.float32,
    gpu: GPU | None = None,
    input_requires_grad: bool | Sequence[bool] = False,
    custom_ops: Any = None,
    custom_modules: Any = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
    enable_grad: bool | None = None,
) -> ComputeDAG:
    """Build exact forward + reverse-mode AD DAG from a traceable PyTorch nn.Module on meta/FakeTensor."""
    if isinstance(input_requires_grad, (tuple, list)):
        if not all(isinstance(v, bool) for v in input_requires_grad):
            raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
        explicit_tuple_flags: list[bool] | None = [bool(v) for v in input_requires_grad]
    elif isinstance(input_requires_grad, bool):
        explicit_tuple_flags = None
    else:
        raise ValueError(f"input_requires_grad must be a bool or sequence of bool, got {input_requires_grad!r}")

    g = gpu or default_gpu()
    target_dtype = torch_meter._parse_dtype(dtype)
    b_elem: int = target_dtype.itemsize

    on_chip_agg = g.sm_onchip_bytes() * max(1, int(g.sm_count))
    hbm_fast_bytes = (
        float(g.sram_bytes) + on_chip_agg
        if float(g.sram_bytes) > 0.0
        else max(g.sm_onchip_bytes(), float(g.sm_sram_bytes))
    )
    respect_gm = bool(enable_grad is True)
    orig_tensors = list(torch_meter._iter_tensors(example_input))
    any_explicit_rg = any(bool(t.requires_grad) for t in orig_tensors)
    if explicit_tuple_flags is not None:
        explicit_grad_flags: list[bool] | None = explicit_tuple_flags
        grad_policy = "per_tensor_requires_grad"
        use_enable_grad = bool(
            enable_grad is True or (enable_grad is None and (not eval_mode or any(explicit_tuple_flags)))
        )
    elif respect_gm and any_explicit_rg:
        explicit_grad_flags = [bool(t.requires_grad) for t in orig_tensors]
        grad_policy = "per_tensor_requires_grad"
        use_enable_grad = bool(enable_grad is True or (enable_grad is None and not eval_mode))
    else:
        explicit_grad_flags = None
        grad_policy = "all_float_inputs" if input_requires_grad else "params_only"
        use_enable_grad = bool(enable_grad is True or (enable_grad is None and not eval_mode))
    apply_in_grad = bool(use_enable_grad or explicit_grad_flags is not None)

    err: str | None = None
    out_val: Any = None
    for use_fake in (True, False):
        # A failed call may already have mutated buffers or ordinary Python state.
        # Start the meta retry from a fresh model and a new dependency ledger.
        m_trace: torch.nn.Module = cast_module_for_meta(model, target_dtype, training=not eval_mode)
        meter: _DAGTraceMeter = _DAGTraceMeter(
            sm_sram_bytes=hbm_fast_bytes,
            b_elem=b_elem,
            input_requires_grad=input_requires_grad,
            respect_grad_mode=respect_gm,
        )
        meter.input_grad_policy = grad_policy
        p_bytes: float = meter.register_params(m_trace)
        relax_leaf: bool = explicit_grad_flags is None and err is not None and "leaf Variable" in err
        with (
            meta_trace_guards(target_dtype),
            intercept_custom_ops(
                m_trace, custom_ops=custom_ops, custom_modules=custom_modules, enabled=enable_custom_ops
            ),
            FakeTensorMode(allow_non_fake_inputs=True) if use_fake else nullcontext(),
        ):
            pos_in, kw_in = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs(
                (pos_in, kw_in),
                explicit_grad_flags=explicit_grad_flags,
                apply_tensor_grad=apply_in_grad and not relax_leaf,
            )
            with (
                bind_active_tracer(meter), meter,
                torch.enable_grad() if use_enable_grad else torch.no_grad(),
                nullcontext() if use_fake else CapturedOperands(target_dtype),
            ):
                try:
                    out_val = m_trace(*pos_in, **kw_in)
                except Exception as exc:
                    err = repr(exc)[:240]
                else:
                    err = None
                    break

    out_bytes = meter.finalize_outputs(out_val)
    in_bytes = float(sum(meter.ext_inputs_bytes.values())) if meter.nodes else 0.0
    diff_out_bytes = float(meter.final_diff_outputs_bytes) if meter.nodes else 0.0
    has_diff_out = diff_out_bytes > 0.0
    used_trainable_rids = {
        rid
        for n in meter.nodes
        for rid in n.attrs.get("trainable_param_root_ids", ())
    }
    trainable_p_bytes = (
        float(sum(nb for tid, nb in meter.param_roots.items() if tid in used_trainable_rids))
        if (meter.nodes and has_diff_out)
        else 0.0
    )
    diff_in_bytes = (
        float(
            sum(
                nb
                for tid, nb in meter.ext_inputs_bytes.items()
                if meter._tensor_carries_grad.get(tid, False)
            )
        )
        if (meter.nodes and has_diff_out)
        else 0.0
    )
    dt_str = str(target_dtype).replace("torch.", "")
    assumptions: dict[str, Any] = trace_assumptions(
        {**meter.host_sync_ops, **meter.dynamic_ops_used}, meter.auto_inferred_ops
    )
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
            "dtype_key": _dtype_key(dtype if dtype is not None else target_dtype),
            "trace_width": target_dtype.itemsize,
            "trace_assumptions": assumptions,
            "eval_mode": bool(eval_mode),
            "enable_grad": bool(use_enable_grad),
            "input_grad_policy": meter.input_grad_policy,
            "has_grad_boundary": True,
            "output_node_ids": list(meter.output_node_ids),
            "diff_output_node_ids": list(meter.diff_output_node_ids),
            "mutated_external_node_ids": list(meter.mutated_external_node_ids),
            "model_outputs": list(meter.model_outputs),
            "host_sync_ops": dict(meter.host_sync_ops),
            "warnings": trace_warnings(assumptions, err),
            "custom_ops_used": dict(meter.custom_ops_used),
            "auto_inferred_ops": dict(meter.auto_inferred_ops),
            "dynamic_ops_used": dict(meter.dynamic_ops_used),
            "stage_summary": meter.build_stage_summary(),
        },
        diff_input_bytes=diff_in_bytes,
        trainable_param_bytes=trainable_p_bytes,
        diff_output_bytes=diff_out_bytes,
    )


def trace_torch_module(
    model: torch.nn.Module,
    example_input: Any,
    dtype: Any = torch.float32,
    gpu: GPU | None = None,
    input_requires_grad: bool | Sequence[bool] = False,
    custom_ops: Any = None,
    custom_modules: Any = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
    enable_grad: bool | None = None,
) -> TraceResult:
    """Return a successful graph or a diagnostic prefix with the capture exception."""
    return trace_result(dag_from_torch_module(
        model, example_input, dtype, gpu, input_requires_grad, custom_ops, custom_modules,
        enable_custom_ops, eval_mode, enable_grad,
    ))
