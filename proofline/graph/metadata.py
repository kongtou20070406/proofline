"""Read operation-local layout, axes, scalar operands, and auxiliary tensors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Sequence, TypeAlias

import torch

from . import aten as torch_meter

if TYPE_CHECKING:
    from proofline.graph.autodiff_bounds import _DAGTraceMeter


TensorInfo: TypeAlias = tuple[int, int | None, int | None, int, bool, bool]


@dataclass(slots=True)
class Packet:
    """One ATen dispatch, borrowed only until its output bindings are recorded."""

    short: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    inputs: list[torch.Tensor]
    outputs: list[torch.Tensor]
    bindings: list[TensorInfo]
    operands: dict[str, Any]
    grad_active: bool


def _extract_layout_attrs(
    in_tensors: Sequence[torch.Tensor],
    out_tensors: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Extract stride, storage-offset, alignment, and memory-format metadata.

    Missing or unreadable attributes are encoded strictly as `None` (never defaulted to `0` or `True`),
    and coverage counts (`layout_inputs_total`, `layout_outputs_total`, `layout_truncated`) are recorded.
    """
    max_cap = 8
    in_strides: list[tuple[int, ...] | None] = []
    in_offsets: list[int | None] = []
    in_elem_sizes: list[int | None] = []
    in_contig: list[bool | None] = []
    in_cl: list[bool | None] = []
    for t in in_tensors[:max_cap]:
        try:
            in_strides.append(tuple(int(s) for s in t.stride()))
        except Exception:
            in_strides.append(None)
        try:
            in_offsets.append(int(t.storage_offset()))
        except Exception:
            in_offsets.append(None)
        try:
            in_elem_sizes.append(int(t.element_size()))
        except Exception:
            in_elem_sizes.append(None)
        try:
            in_contig.append(bool(t.is_contiguous()))
        except Exception:
            in_contig.append(None)
        try:
            in_cl.append(bool(t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last)))
        except Exception:
            in_cl.append(None)

    out: dict[str, Any] = {
        "in_strides": tuple(in_strides),
        "in_storage_offsets": tuple(in_offsets),
        "in_elem_sizes": tuple(in_elem_sizes),
        "in_contiguous": tuple(in_contig),
        "in_channels_last": tuple(in_cl),
        "layout_inputs_total": len(in_tensors),
        "layout_inputs_captured": len(in_strides),
        "layout_outputs_total": len(out_tensors),
        "layout_outputs_captured": 1 if out_tensors else 0,
        "layout_truncated": bool(len(in_tensors) > max_cap or len(out_tensors) > 1),
    }
    if out_tensors:
        ot0 = out_tensors[0]
        try:
            out["out_strides"] = tuple(int(s) for s in ot0.stride())
        except Exception:
            out["out_strides"] = None
        try:
            out["out_storage_offset"] = int(ot0.storage_offset())
        except Exception:
            out["out_storage_offset"] = None
        try:
            out["out_elem_size"] = int(ot0.element_size())
        except Exception:
            out["out_elem_size"] = None
        try:
            out["out_contiguous"] = bool(ot0.is_contiguous())
        except Exception:
            out["out_contiguous"] = None
        try:
            out["out_channels_last"] = bool(
                ot0.dim() == 4 and ot0.is_contiguous(memory_format=torch.channels_last)
            )
        except Exception:
            out["out_channels_last"] = None
    return out


@lru_cache(maxsize=256)
def _formals(target: Any) -> tuple[tuple[str, str | None], ...]:
    """Keep scalar argument identity even when the DAG contains tensor edges only."""
    schema: Any = getattr(target, "_schema", None)
    if schema is None or not schema.name.startswith("aten::"):
        return ()
    return tuple(
        (arg.name, arg.default_value if isinstance(arg.default_value, str) else None)
        for arg in schema.arguments
    )


def _record_options(target: Any, call: Packet, node_attrs: dict[str, Any]) -> None:
    # ATen's schema supplies the *dispatched* overload's names. Preserve
    # explicit scalars and dimensions; materializing symbolic tensors or
    # reading their values would change the observed execution.
    formals: tuple[tuple[str, str | None], ...] = _formals(target)
    if not formals:
        return
    node_attrs["overload_name"] = str(target)
    roles: list[str] = []
    for i, (key, default) in enumerate(formals):
        value: Any = (
            call.args[i] if i < len(call.args) else call.kwargs.get(key, default)
        )
        if type(value) in (str, bool, int, float):
            node_attrs.setdefault(key, value)
        elif isinstance(value, (tuple, list)) and all(type(v) is int for v in value):
            node_attrs.setdefault(key, tuple(value))
        elif i < len(call.args) and isinstance(value, torch.Tensor):
            roles.append(key)
    roles.extend(
        key for key, value in call.kwargs.items() if isinstance(value, torch.Tensor)
    )
    if len(roles) == len(call.inputs):
        node_attrs["operand_roles"] = tuple(roles)
        if len(roles) > len(node_attrs.get("in_shapes", ())):
            node_attrs["in_shapes"] = tuple(
                tuple(int(d) for d in tensor.shape) for tensor in call.inputs
            )
    if len(call.outputs) > 1:
        # A trace is not a tuple of tensor-returning calls. Distinct slots
        # of the same producer can have the same shape but different storage.
        node_attrs["output_root_ids"] = tuple(id(t) for t in call.outputs)
    if call.outputs:
        node_attrs["out_dtype"] = str(call.outputs[0].dtype).removeprefix("torch.")


def annotate(
    trace: _DAGTraceMeter,
    call: Packet,
    node_attrs: dict[str, Any],
    target: Any = None,
) -> None:
    if target is not None:
        _record_options(target, call, node_attrs)
    short: str = call.short
    args: tuple[Any, ...] = call.args
    kwargs: dict[str, Any] = call.kwargs
    in_tensors: list[torch.Tensor] = call.inputs
    out_tensors: list[torch.Tensor] = call.outputs
    eff_grad_active: bool = call.grad_active
    # Softmax axis metadata
    if "softmax" in short and in_tensors:
        sm_ndim = int(in_tensors[0].dim())
        sm_dim = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], int) else -1)
        sm_axis = (int(sm_dim) % sm_ndim) if sm_ndim > 0 else 0
        node_attrs["softmax_dim"] = int(sm_dim)
        node_attrs["softmax_axis"] = int(sm_axis)
        node_attrs["softmax_ndim"] = sm_ndim
        node_attrs["is_last_dim"] = bool(sm_ndim > 0 and sm_axis == sm_ndim - 1)

    # Reduction / Norm axis metadata
    if (
        short
        in (
            "sum",
            "mean",
            "amax",
            "amin",
            "prod",
            "var",
            "std",
            "var_mean",
            "std_mean",
            "norm",
            "linalg_vector_norm",
            "argmax",
            "argmin",
            "cumsum",
            "cumprod",
        )
        and in_tensors
    ):
        r_ndim = int(in_tensors[0].dim())
        dim_arg = kwargs.get(
            "dim", args[1] if len(args) > 1 and isinstance(args[1], (int, tuple, list)) else None
        )
        if dim_arg is None or (isinstance(dim_arg, (tuple, list)) and len(dim_arg) == 0):
            r_dims = tuple(range(r_ndim))
        elif isinstance(dim_arg, int):
            r_dims = (int(dim_arg) % max(1, r_ndim),) if r_ndim > 0 else ()
        else:
            r_dims = tuple(sorted({int(d) % max(1, r_ndim) for d in dim_arg})) if r_ndim > 0 else ()
        node_attrs["reduce_dims"] = r_dims
        node_attrs["reduce_ndim"] = r_ndim
    elif short == "native_group_norm":
        if len(args) > 6 and isinstance(args[6], int):
            node_attrs["num_groups"] = int(args[6])
        elif "group" in kwargs:
            node_attrs["num_groups"] = int(kwargs["group"])
    elif short in ("native_layer_norm", "rms_norm"):
        nsh = kwargs.get("normalized_shape", args[1] if len(args) > 1 else ())
        if isinstance(nsh, (tuple, list)):
            node_attrs["normalized_shape_len"] = len(nsh)
            node_attrs["normalized_shape"] = tuple(int(d) for d in nsh)
        elif isinstance(nsh, int):
            node_attrs["normalized_shape_len"] = 1
            node_attrs["normalized_shape"] = (int(nsh),)
    elif short == "native_batch_norm":
        bn_tr = bool(args[5]) if len(args) > 5 else bool(kwargs.get("training", False))
        node_attrs["bn_training"] = bn_tr
        bn_w_t = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else None
        bn_b_t = args[2] if len(args) > 2 and torch.is_tensor(args[2]) else None
        bn_rm_t = args[3] if len(args) > 3 and torch.is_tensor(args[3]) else None
        bn_rv_t = args[4] if len(args) > 4 and torch.is_tensor(args[4]) else None
        node_attrs["bn_has_weight"] = bool(bn_w_t is not None)
        node_attrs["bn_has_bias"] = bool(bn_b_t is not None)
        node_attrs["bn_weight_requires_grad"] = bool(
            eff_grad_active
            and bn_w_t is not None
            and trace._tensor_trainable_param.get(id(bn_w_t), False)
        )
        node_attrs["bn_bias_requires_grad"] = bool(
            eff_grad_active
            and bn_b_t is not None
            and trace._tensor_trainable_param.get(id(bn_b_t), False)
        )
        node_attrs["bn_running_mean_bytes"] = (
            int(torch_meter._tensor_nbytes(bn_rm_t)) if bn_rm_t is not None else 0
        )
        node_attrs["bn_running_var_bytes"] = (
            int(torch_meter._tensor_nbytes(bn_rv_t)) if bn_rv_t is not None else 0
        )
        if bn_rv_t is not None:
            node_attrs["bn_running_shape"] = tuple(int(s) for s in bn_rv_t.shape)
        elif bn_rm_t is not None:
            node_attrs["bn_running_shape"] = tuple(int(s) for s in bn_rm_t.shape)
        if len(out_tensors) >= 3:
            node_attrs["bn_stats_shape"] = tuple(int(s) for s in out_tensors[1].shape)
            node_attrs["bn_save_stats_bytes"] = int(
                torch_meter._tensor_nbytes(out_tensors[1])
                + torch_meter._tensor_nbytes(out_tensors[2])
            )
        elif in_tensors and in_tensors[0].dim() >= 2:
            c_bn = int(in_tensors[0].shape[1])
            node_attrs["bn_stats_shape"] = (c_bn,)
            node_attrs["bn_save_stats_bytes"] = int(2 * c_bn * 4)
    elif short in ("native_dropout", "_fused_dropout"):
        dp_val = kwargs.get(
            "p", args[1] if len(args) > 1 and isinstance(args[1], (int, float)) else 0.0
        )
        dp_tr = bool(
            kwargs.get("train", args[2] if len(args) > 2 and isinstance(args[2], bool) else True)
        )
        node_attrs["dropout_p"] = float(dp_val)
        node_attrs["dropout_train"] = dp_tr
        if len(out_tensors) >= 2:
            node_attrs["dropout_mask_shape"] = tuple(int(s) for s in out_tensors[1].shape)
            node_attrs["dropout_mask_bytes"] = int(torch_meter._tensor_nbytes(out_tensors[1]))
        elif in_tensors:
            node_attrs["dropout_mask_shape"] = tuple(int(s) for s in in_tensors[0].shape)
            node_attrs["dropout_mask_bytes"] = int(in_tensors[0].numel())

    # FFT metadata (`_fft_r2c`, `_fft_c2r`, `_fft_c2c`)
    if short in ("_fft_r2c", "_fft_c2r", "_fft_c2c") and in_tensors:
        dim_raw = kwargs.get("dim", args[1] if len(args) > 1 else (-1,))
        if isinstance(dim_raw, int):
            f_dims = (int(dim_raw),)
        elif isinstance(dim_raw, (tuple, list)):
            f_dims = tuple(int(d) for d in dim_raw)
        else:
            f_dims = (-1,)
        norm_raw = kwargs.get("normalization", args[2] if len(args) > 2 else 0)
        norm_map = {0: "backward", 1: "ortho", 2: "forward"}
        if isinstance(norm_raw, int):
            f_norm = norm_map.get(norm_raw, "backward")
        else:
            f_norm = str(norm_raw or "backward")
        in0_f = in_tensors[0]
        sig_sz = (
            [int(in0_f.shape[d % max(1, in0_f.dim())]) for d in f_dims] if in0_f.dim() > 0 else []
        )
        if short == "_fft_r2c":
            f_onesided = bool(args[3]) if len(args) > 3 and isinstance(args[3], bool) else True
        elif short == "_fft_c2r":
            f_onesided = True
            c2r_last = kwargs.get("last_dim_size", args[3] if len(args) > 3 else None)
            if isinstance(c2r_last, int) and sig_sz:
                sig_sz[-1] = int(c2r_last)
        else:
            f_onesided = False
        node_attrs["fft_direction"] = (
            "r2c" if short == "_fft_r2c" else ("c2r" if short == "_fft_c2r" else "c2c")
        )
        if short == "_fft_c2c":
            node_attrs["fft_forward"] = (
                bool(args[3])
                if len(args) > 3 and isinstance(args[3], bool)
                else bool(kwargs.get("forward", True))
            )
        node_attrs["fft_dims"] = f_dims
        node_attrs["fft_ndim"] = len(f_dims)
        node_attrs["fft_norm"] = f_norm
        node_attrs["fft_onesided"] = f_onesided
        node_attrs["fft_signal_sizes"] = tuple(sig_sz)
        node_attrs["fft_last_dim_even"] = bool(sig_sz[-1] % 2 == 0) if sig_sz else True

    # Upsample / resample metadata
    if "upsample" in short:
        if "nearest_exact" in short:
            u_mode = "nearest-exact"
        elif "nearest" in short:
            u_mode = "nearest"
        elif "bicubic" in short:
            u_mode = "bicubic"
        elif "trilinear" in short:
            u_mode = "trilinear"
        elif "bilinear" in short:
            u_mode = "bilinear"
        elif "linear" in short:
            u_mode = "linear"
        else:
            u_mode = "nearest"
        u_ndim = 3 if "3d" in short else (1 if "1d" in short else 2)
        node_attrs["upsample_mode"] = u_mode
        node_attrs["upsample_ndim"] = u_ndim
        if in_tensors and in_tensors[0].dim() >= 3:
            node_attrs["upsample_in_spatial"] = tuple(int(s) for s in in_tensors[0].shape[2:])
        if out_tensors and out_tensors[0].dim() >= 3:
            node_attrs["upsample_out_spatial"] = tuple(int(s) for s in out_tensors[0].shape[2:])
        if "align_corners" in kwargs:
            node_attrs["align_corners"] = bool(kwargs["align_corners"])
        elif len(args) > 2 and isinstance(args[2], bool):
            node_attrs["align_corners"] = bool(args[2])

    # Record captured Python scalar arguments, operand positions, alpha, and rounding_mode
    node_attrs["n_tensor_inputs"] = len(in_tensors)
    pos_scalars: list[tuple[int, float | int]] = []
    scalar_args: list[float | int] = []
    for pos_i, a_item in enumerate(args):
        if isinstance(a_item, (int, float)) and not isinstance(a_item, bool):
            scalar_args.append(a_item)
            pos_scalars.append((pos_i, a_item))
    for k_item, v_item in kwargs.items():
        if (
            k_item in ("alpha", "beta", "value", "other", "min", "max", "diagonal")
            and isinstance(v_item, (int, float))
            and not isinstance(v_item, bool)
        ):
            scalar_args.append(v_item)
            if k_item == "alpha":
                node_attrs["kw_alpha"] = float(v_item)
            elif k_item == "beta":
                node_attrs["kw_beta"] = float(v_item)
    rm_val = kwargs.get("rounding_mode")
    if rm_val is None and short in ("div", "divide"):
        for a_item in args[2:]:
            if isinstance(a_item, str):
                rm_val = a_item
                break
    if rm_val is not None:
        node_attrs["rounding_mode"] = str(rm_val)
    if pos_scalars:
        node_attrs["pos_scalar_idx"] = int(pos_scalars[0][0])
        node_attrs["pos_scalar_val"] = float(pos_scalars[0][1])
        if short in ("addmm", "baddbmm"):
            # Positional `(input, mat1, mat2, beta, alpha)` fallback if passed positionally
            for pos_i, p_val in pos_scalars:
                if pos_i == 3 and "kw_beta" not in node_attrs:
                    node_attrs["kw_beta"] = float(p_val)
                elif pos_i == 4 and "kw_alpha" not in node_attrs:
                    node_attrs["kw_alpha"] = float(p_val)
    if scalar_args:
        node_attrs["scalar_args"] = tuple(scalar_args)
        if (
            short in ("mul", "div", "true_divide", "add", "sub", "rsub")
            and len(in_tensors) == 1
            and pos_scalars
        ):
            node_attrs["scalar_val"] = float(pos_scalars[0][1])
    elif short in ("mul", "div", "true_divide", "add", "sub", "rsub") and len(in_tensors) == 2:
        for t_pos, t_s in enumerate(in_tensors):
            if t_s.ndim == 0 and id(t_s) in trace._const_fill_val:
                sv_c = float(trace._const_fill_val[id(t_s)])
                node_attrs["scalar_val"] = sv_c
                node_attrs["scalar_args"] = (sv_c,)
                node_attrs["const_tensor_pos"] = int(t_pos)
                node_attrs["const_tensor_val"] = sv_c
                break
