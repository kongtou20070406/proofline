"""
Analytical registry and meta-trace guards for custom CUDA/Triton extensions and black-box modules.

Allows FakeTensorMode / DAG tracing to seamlessly cross custom C++/CUDA/Triton boundaries
(such as Mamba/VMamba `selective_scan_fn`, `cross_scan_fn`, `cross_merge_fn`, Mamba-2 chunk scan,
and external `flash_attn_func`) without requiring a GPU or falling back to slow/unfused Python loops,
while preserving exact tensor lineage, fused HBM traffic, and stage/DAG dependencies.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import functools
import inspect
import sys
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn

_ACTIVE_TRACER: contextvars.ContextVar[Any] = contextvars.ContextVar("proofline_active_tracer", default=None)
_TRACER_PAUSED: contextvars.ContextVar[bool] = contextvars.ContextVar("proofline_tracer_paused", default=False)


@contextlib.contextmanager
def bind_active_tracer(tracer: Any) -> Iterator[Any]:
    tok = _ACTIVE_TRACER.set(tracer)
    ptok = _TRACER_PAUSED.set(False)
    try:
        yield tracer
    finally:
        _TRACER_PAUSED.reset(ptok)
        _ACTIVE_TRACER.reset(tok)


@contextlib.contextmanager
def pause_active_tracer() -> Iterator[None]:
    tok = _TRACER_PAUSED.set(True)
    try:
        yield
    finally:
        _TRACER_PAUSED.reset(tok)


def get_active_tracer() -> Any | None:
    if _TRACER_PAUSED.get():
        return None
    return _ACTIVE_TRACER.get()


def is_tracer_paused() -> bool:
    return bool(_TRACER_PAUSED.get())


@dataclass(frozen=True)
class CustomOpCost:
    """Analytical hardware work and memory traffic for a single fused custom operator."""

    name: str
    kind: str = "custom"
    flops_fwd: float = 0.0
    bytes_read: int | None = None
    bytes_write: int | None = None
    kernels: int = 1
    serial_steps: float = 1.0
    bwd_dx_ratio: float = 2.0
    bwd_dw_ratio: float = 0.5
    sram_hk_bytes_fwd: float | None = None
    unit_flops: dict[str, float] | None = None


_CANONICAL_DECOMPOSE_REFS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "proofline_canonical_decompose_refs", default=False
)


@contextlib.contextmanager
def decompose_custom_refs_context(enabled: bool = True) -> Iterator[None]:
    tok = _CANONICAL_DECOMPOSE_REFS.set(bool(enabled))
    try:
        yield
    finally:
        _CANONICAL_DECOMPOSE_REFS.reset(tok)


def should_decompose_custom_refs() -> bool:
    return bool(_CANONICAL_DECOMPOSE_REFS.get())


@dataclass(frozen=True)
class CustomOpSpec:
    """Specification for intercepting a custom Python/CUDA/Triton callable during meta tracing."""

    name: str
    meta_fn: Callable[..., Any]
    cost_fn: Callable[..., CustomOpCost]
    match_names: tuple[str, ...] = ()
    ref_fn: Callable[..., Any] | None = None


@dataclass(frozen=True)
class CustomModuleSpec:
    """Specification for intercepting an entire opaque nn.Module class during meta tracing."""

    name: str
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any]
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost]
    match_types: tuple[type, ...] = ()
    match_class_names: tuple[str, ...] = ()


_GLOBAL_CUSTOM_OPS: dict[str, CustomOpSpec] = {}
_GLOBAL_CUSTOM_MODULES: dict[str, CustomModuleSpec] = {}


def register_custom_op(
    spec_or_name: CustomOpSpec | str,
    meta_fn: Callable[..., Any] | None = None,
    cost_fn: Callable[..., CustomOpCost] | None = None,
    *,
    match_names: Sequence[str] = (),
    ref_fn: Callable[..., Any] | None = None,
) -> CustomOpSpec:
    """Register a custom operator analytical handler globally."""
    if isinstance(spec_or_name, CustomOpSpec):
        spec = spec_or_name
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering by name")
        names = tuple(dict.fromkeys([spec_or_name, *match_names]))
        spec = CustomOpSpec(name=spec_or_name, meta_fn=meta_fn, cost_fn=cost_fn, match_names=names, ref_fn=ref_fn)
    if not spec.match_names:
        spec = CustomOpSpec(
            name=spec.name,
            meta_fn=spec.meta_fn,
            cost_fn=spec.cost_fn,
            match_names=(spec.name,),
            ref_fn=spec.ref_fn,
        )
    _GLOBAL_CUSTOM_OPS[spec.name] = spec
    return spec


def unregister_custom_op(name: str) -> None:
    """Remove a previously registered custom operator by name."""
    _GLOBAL_CUSTOM_OPS.pop(name, None)


def list_custom_ops() -> list[str]:
    """Return sorted names of registered custom operator handlers."""
    return sorted(_GLOBAL_CUSTOM_OPS.keys())


def register_custom_module(
    spec_or_cls: CustomModuleSpec | type | str,
    meta_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any]], Any] | None = None,
    cost_fn: Callable[[nn.Module, tuple[Any, ...], dict[str, Any], Any], CustomOpCost] | None = None,
) -> CustomModuleSpec:
    """Register an opaque nn.Module analytical handler globally."""
    if isinstance(spec_or_cls, CustomModuleSpec):
        spec = spec_or_cls
    elif isinstance(spec_or_cls, type):
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module class")
        spec = CustomModuleSpec(
            name=spec_or_cls.__name__,
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_types=(spec_or_cls,),
            match_class_names=(spec_or_cls.__name__,),
        )
    else:
        if meta_fn is None or cost_fn is None:
            raise ValueError("meta_fn and cost_fn are required when registering a module name")
        spec = CustomModuleSpec(
            name=str(spec_or_cls),
            meta_fn=meta_fn,
            cost_fn=cost_fn,
            match_class_names=(str(spec_or_cls),),
        )
    _GLOBAL_CUSTOM_MODULES[spec.name] = spec
    return spec


def unregister_custom_module(name: str) -> None:
    _GLOBAL_CUSTOM_MODULES.pop(name, None)


def _iter_tensors(obj: Any) -> Iterator[torch.Tensor]:
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_tensors(val)


def _tensor_nbytes(t: torch.Tensor) -> int:
    try:
        return int(t.numel()) * int(t.element_size())
    except Exception:
        return 0


def _dedup_tensor_bytes(tensors: Sequence[torch.Tensor]) -> int:
    seen: dict[int, int] = {}
    for t in tensors:
        try:
            key = int(t._typed_storage()._cdata) if t.device.type != "meta" else id(t)
        except Exception:
            key = id(t)
        nb = _tensor_nbytes(t)
        seen[key] = max(seen.get(key, 0), nb)
    return sum(seen.values())


def cast_module_for_meta(model: nn.Module, target_dtype: torch.dtype) -> nn.Module:
    """Deep-copy a module onto meta device while preserving complex and integer dtypes safely.

    Unlike a blanket `model.to(device="meta", dtype=target_dtype)`, this helper:
    - Converts real floating-point parameters/buffers to `target_dtype`;
    - Preserves complex parameters/buffers in `complex128` (for fp64) or `complex64`
      (avoiding PyTorch's incomplete `ComplexHalf` meta kernels and never stripping imaginary parts);
    - Preserves integer/boolean index buffers untouched.
    """
    m_copy = copy.deepcopy(model).eval()
    complex_target = torch.complex128 if target_dtype == torch.float64 else torch.complex64

    try:
        for mod in m_copy.modules():
            for k, p in list(mod._parameters.items()):
                if p is None:
                    continue
                if p.is_complex():
                    dt = complex_target
                elif p.is_floating_point():
                    dt = target_dtype
                else:
                    dt = p.dtype
                new_t = torch.empty(p.shape, device="meta", dtype=dt)
                mod._parameters[k] = nn.Parameter(new_t, requires_grad=p.requires_grad)
            for k, b in list(mod._buffers.items()):
                if b is None:
                    continue
                if b.is_complex():
                    dt = complex_target
                elif b.is_floating_point():
                    dt = target_dtype
                else:
                    dt = b.dtype
                mod._buffers[k] = torch.empty(b.shape, device="meta", dtype=dt)
            w_param = mod._parameters.get("weight")
            if w_param is not None and w_param.is_floating_point():
                def _align_in_dtype(m: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
                    w = m._parameters.get("weight")
                    if (
                        w is not None
                        and inputs
                        and torch.is_tensor(inputs[0])
                        and inputs[0].is_floating_point()
                        and inputs[0].dtype != w.dtype
                    ):
                        return (inputs[0].to(w.dtype), *inputs[1:])
                    return None

                mod.register_forward_pre_hook(_align_in_dtype)
        return m_copy
    except Exception:
        try:
            return copy.deepcopy(model).eval().to(device="meta", dtype=target_dtype)
        except Exception:
            return copy.deepcopy(model).eval()


@contextlib.contextmanager
def meta_trace_guards(target_dtype: torch.dtype = torch.float32) -> Iterator[None]:
    """Guard common PyTorch device/autocast idioms that otherwise fail on `meta` tensors.

    1. `torch.autocast(x.device.type, ...)` raises `RuntimeError('unsupported scalarType')`
       when `x.device.type == 'meta'` because `torch.get_autocast_dtype('meta')` is undefined.
    2. `with torch.cuda.device(x.device):` raises `ValueError('Expected a cuda device, but got: meta')`
       inside custom Triton/CUDA wrappers (e.g., 2D cross-scan wrappers).
    """
    orig_autocast_cls = torch.amp.autocast_mode.autocast
    orig_autocast_init = orig_autocast_cls.__init__
    orig_cuda_device = torch.cuda.device

    safe_amp_dtype = target_dtype if target_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16

    def _patched_autocast_init(
        self: Any,
        device_type: str,
        dtype: torch.dtype | None = None,
        enabled: bool = True,
        cache_enabled: bool | None = None,
    ) -> None:
        if device_type == "meta" or not isinstance(device_type, str):
            device_type = "cuda"
            if dtype is None:
                dtype = safe_amp_dtype
        orig_autocast_init(self, device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)

    class _SafeCudaDeviceCtx:
        def __init__(self, device: Any) -> None:
            is_meta = False
            if isinstance(device, torch.device) and device.type == "meta":
                is_meta = True
            elif isinstance(device, str) and device.startswith("meta"):
                is_meta = True
            elif torch.is_tensor(device) and device.device.type == "meta":
                is_meta = True
            self._inner = contextlib.nullcontext() if is_meta else orig_cuda_device(device)

        def __enter__(self) -> Any:
            return self._inner.__enter__()

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc_val, exc_tb)

    orig_autocast_cls.__init__ = _patched_autocast_init  # type: ignore[method-assign]
    torch.cuda.device = _SafeCudaDeviceCtx  # type: ignore[assignment]
    try:
        yield
    finally:
        orig_autocast_cls.__init__ = orig_autocast_init  # type: ignore[method-assign]
        torch.cuda.device = orig_cuda_device  # type: ignore[assignment]


def _make_op_wrapper(spec: CustomOpSpec, orig_callable: Any = None) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            if orig_callable is not None:
                return orig_callable(*args, **kwargs)
            with pause_active_tracer():
                return spec.meta_fn(*args, **kwargs)

        if should_decompose_custom_refs() and spec.ref_fn is not None:
            return spec.ref_fn(*args, **kwargs)

        in_tensors = list(_iter_tensors((args, kwargs)))
        any_meta = any(t.device.type == "meta" for t in in_tensors)
        if not any_meta and in_tensors and orig_callable is not None:
            # Not on meta/FakeTensor; still allow custom recording if tracer active on meta
            pass

        with pause_active_tracer():
            out = spec.meta_fn(*args, **kwargs)
            cost = spec.cost_fn(*args, out=out, **kwargs)

        tracer.record_custom_op(cost, in_tensors, out)
        return out

    _wrapped.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    _wrapped.__name__ = spec.name
    return _wrapped


def _make_module_forward_wrapper(spec: CustomModuleSpec, mod: nn.Module, orig_forward: Callable[..., Any]) -> Callable[..., Any]:
    def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            return orig_forward(*args, **kwargs)
        in_tensors = list(_iter_tensors((args, kwargs)))
        param_tensors = [p for p in mod.parameters() if p is not None]
        with pause_active_tracer():
            out = spec.meta_fn(mod, args, kwargs)
            cost = spec.cost_fn(mod, args, kwargs, out)
        tracer.record_custom_op(cost, [*in_tensors, *param_tensors], out)
        return out

    _wrapped_forward.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    return _wrapped_forward


def _normalize_extra_ops(
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None,
) -> tuple[dict[str, CustomOpSpec], dict[int, CustomOpSpec]]:
    by_name: dict[str, CustomOpSpec] = {}
    by_obj_id: dict[int, CustomOpSpec] = {}
    for spec in _GLOBAL_CUSTOM_OPS.values():
        for nm in spec.match_names or (spec.name,):
            by_name[nm] = spec

    if custom_ops is None:
        return by_name, by_obj_id

    if isinstance(custom_ops, Mapping):
        for key, spec in custom_ops.items():
            if not isinstance(spec, CustomOpSpec):
                raise TypeError(f"Expected CustomOpSpec, got {type(spec)!r}")
            if isinstance(key, str):
                by_name[key] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
            else:
                by_obj_id[id(key)] = spec
                for nm in spec.match_names:
                    by_name[nm] = spec
    else:
        for spec in custom_ops:
            for nm in spec.match_names or (spec.name,):
                by_name[nm] = spec
    return by_name, by_obj_id


def _normalize_extra_modules(
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None,
) -> list[CustomModuleSpec]:
    specs = list(_GLOBAL_CUSTOM_MODULES.values())
    if custom_modules is None:
        return specs
    if isinstance(custom_modules, Mapping):
        for key, spec in custom_modules.items():
            if isinstance(key, type) and key not in spec.match_types:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=(*spec.match_types, key),
                    match_class_names=(*spec.match_class_names, key.__name__),
                )
            elif isinstance(key, str) and key not in spec.match_class_names:
                spec = CustomModuleSpec(
                    name=spec.name,
                    meta_fn=spec.meta_fn,
                    cost_fn=spec.cost_fn,
                    match_types=spec.match_types,
                    match_class_names=(*spec.match_class_names, key),
                )
            specs.append(spec)
    else:
        specs.extend(custom_modules)
    return specs


def _is_torch_or_stdlib_dict(gdict: dict[str, Any]) -> bool:
    mod_name = str(gdict.get("__name__", ""))
    if not mod_name:
        return False
    return mod_name == "builtins" or mod_name.startswith(("torch.", "torch._", "_")) and mod_name.startswith("torch")


@contextlib.contextmanager
def intercept_custom_ops(
    model: nn.Module | None = None,
    *,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    enabled: bool = True,
) -> Iterator[None]:
    """Temporarily intercept registered custom CUDA/Triton callables and opaque modules.

    Scans the target `model`'s method `__globals__`, instance callable attributes (including
    `functools.partial` bindings), `torch.autograd.Function` subclasses, and relevant
    non-PyTorch loaded modules, restoring all bindings deterministically upon exit.
    """
    if not enabled:
        yield
        return

    by_name, by_obj_id = _normalize_extra_ops(custom_ops)
    mod_specs = _normalize_extra_modules(custom_modules)
    if not by_name and not by_obj_id and not mod_specs:
        yield
        return

    dict_patches: list[tuple[dict[str, Any], str, Any]] = []
    attr_patches: list[tuple[Any, str, Any]] = []
    seen_dicts: set[int] = set()
    seen_cells: set[int] = set()
    candidate_globals: list[dict[str, Any]] = []
    candidate_cells: list[Any] = []

    def _collect_globals(gdict: Any) -> None:
        if isinstance(gdict, dict) and id(gdict) not in seen_dicts and not _is_torch_or_stdlib_dict(gdict):
            seen_dicts.add(id(gdict))
            candidate_globals.append(gdict)

    def _collect_fn(fn: Any) -> None:
        if not inspect.isfunction(fn):
            return
        _collect_globals(fn.__globals__)
        for cell in fn.__closure__ or ():
            if id(cell) not in seen_cells:
                seen_cells.add(id(cell))
                candidate_cells.append(cell)

    if model is not None:
        # 1. Intercept opaque nn.Module classes on the traced model copy
        for submod in model.modules():
            mcls = type(submod)
            matched_mspec: CustomModuleSpec | None = None
            for mspec in mod_specs:
                if (mspec.match_types and isinstance(submod, mspec.match_types)) or (
                    mcls.__name__ in mspec.match_class_names
                ):
                    matched_mspec = mspec
                    break
            if matched_mspec is not None and not getattr(submod.forward, "__proofline_wrapped__", False):
                orig_fwd = submod.forward
                attr_patches.append((submod, "forward", orig_fwd))
                submod.forward = _make_module_forward_wrapper(matched_mspec, submod, orig_fwd)  # type: ignore[method-assign]
                continue

            # Collect globals & closures from all methods defined on the submodule's MRO
            for cls in mcls.__mro__:
                if cls is nn.Module or cls is object:
                    continue
                for val in vars(cls).values():
                    fn = val.__func__ if isinstance(val, (staticmethod, classmethod)) else val
                    _collect_fn(fn)

            # Check callable attributes stored directly on submodule instances (including functools.partial)
            for attr_k, attr_v in list(vars(submod).items()):
                if attr_k.startswith("_") or getattr(attr_v, "__proofline_wrapped__", False):
                    continue
                if isinstance(attr_v, functools.partial):
                    inner = attr_v.func
                    _collect_fn(inner)
                    spec = by_obj_id.get(id(inner)) or by_name.get(getattr(inner, "__name__", ""))
                    if spec is not None:
                        wrapped_inner = _make_op_wrapper(spec, inner)
                        new_partial = functools.partial(wrapped_inner, *attr_v.args, **attr_v.keywords)
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, new_partial)
                elif callable(attr_v) and not isinstance(attr_v, nn.Module):
                    _collect_fn(attr_v)
                    spec = by_obj_id.get(id(attr_v)) or by_name.get(attr_k) or by_name.get(getattr(attr_v, "__name__", ""))
                    if spec is not None:
                        attr_patches.append((submod, attr_k, attr_v))
                        setattr(submod, attr_k, _make_op_wrapper(spec, attr_v))

    # Also scan loaded user/third-party modules that define matching custom op names
    for sys_mod in list(sys.modules.values()):
        mod_dict = getattr(sys_mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue
        mname = str(mod_dict.get("__name__", ""))
        if mname.startswith(("torch", "builtins", "sys", "os", "typing", "proofline")):
            continue
        if any(k in mod_dict for k in by_name) or (by_obj_id and any(id(v) in by_obj_id for v in mod_dict.values())):
            _collect_globals(mod_dict)

    patched_autograd_cls: set[type] = set()
    for gdict in candidate_globals:
        for key, val in list(gdict.items()):
            if getattr(val, "__proofline_wrapped__", False):
                continue
            # Direct function / callable match
            spec = by_obj_id.get(id(val)) or by_name.get(key)
            if spec is None and callable(val) and not isinstance(val, type):
                fn_name = getattr(val, "__name__", "")
                if fn_name:
                    spec = by_name.get(fn_name)
            if spec is not None and not isinstance(val, type):
                dict_patches.append((gdict, key, val))
                gdict[key] = _make_op_wrapper(spec, val)
                continue

            # torch.autograd.Function subclass match (e.g. SelectiveScanCuda, _SelectiveScanOflex, CrossScanTritonF)
            if isinstance(val, type) and issubclass(val, torch.autograd.Function) and val is not torch.autograd.Function:
                aspec = by_obj_id.get(id(val)) or by_name.get(key) or by_name.get(val.__name__)
                if aspec is not None and val not in patched_autograd_cls:
                    patched_autograd_cls.add(val)
                    orig_apply = val.apply
                    attr_patches.append((val, "apply", orig_apply))
                    val.apply = _make_op_wrapper(aspec, orig_apply)  # type: ignore[method-assign]

    for cell in candidate_cells:
        try:
            cval = cell.cell_contents
        except ValueError:
            continue
        if getattr(cval, "__proofline_wrapped__", False):
            continue
        cspec = by_obj_id.get(id(cval))
        if cspec is None and callable(cval) and not isinstance(cval, type):
            fn_name = getattr(cval, "__name__", "")
            if fn_name:
                cspec = by_name.get(fn_name)
        if cspec is not None and not isinstance(cval, type):
            attr_patches.append((cell, "cell_contents", cval))
            cell.cell_contents = _make_op_wrapper(cspec, cval)

    try:
        yield
    finally:
        for obj, attr_k, old_val in reversed(attr_patches):
            try:
                setattr(obj, attr_k, old_val)
            except Exception:
                pass
        for gdict, key, old_val in reversed(dict_patches):
            gdict[key] = old_val


# ---------------------------------------------------------------------------
# Built-in analytical handlers for widely used custom CUDA / Triton kernels
# ---------------------------------------------------------------------------


def _selective_scan_meta(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    return_last_state = bool(kwargs.get("return_last_state", False))
    oflex = kwargs.get("oflex", None)
    # Disambiguate mamba_ssm signature `(..., D, z, delta_bias, delta_softplus, return_last_state)`
    # vs VMamba csms6s signature `(..., D, delta_bias, delta_softplus, oflex, backend)`
    # vs _SelectiveScanOflex.apply `(u, delta, A, B, C, D, delta_bias, delta_softplus, nrows, backnrows, oflex)`
    if oflex is None:
        if len(rest) >= 5 and isinstance(rest[4], bool):
            oflex = rest[4]
        elif len(rest) >= 3 and isinstance(rest[2], bool) and (not torch.is_tensor(rest[0]) or rest[0].dim() == 1):
            # In csms6s: rest = (delta_bias, delta_softplus, oflex, backend)
            oflex = rest[2]
    if not return_last_state and len(rest) >= 4 and isinstance(rest[3], bool):
        if rest[0] is None or (torch.is_tensor(rest[0]) and rest[0].dim() == u.dim()):
            return_last_state = rest[3]

    out_dtype = u.dtype
    if oflex is True and u.dtype in (torch.float16, torch.bfloat16):
        out_dtype = torch.float32

    out = torch.empty(u.shape, device=u.device, dtype=out_dtype)
    if return_last_state:
        d_state = int(A.shape[-1])
        state_dtype = torch.complex64 if A.is_complex() else torch.float32
        last_state = torch.empty((u.shape[0], u.shape[1], d_state), device=u.device, dtype=state_dtype)
        return out, last_state
    return out


def _selective_scan_cost(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    batch = int(u.shape[0])
    d_inner = int(u.shape[1])
    seqlen = int(u.shape[-1])
    d_state = int(A.shape[-1])
    is_cplx = A.is_complex() or B.is_complex() or C.is_complex()

    z = kwargs.get("z", None)
    if z is None and len(rest) >= 1 and torch.is_tensor(rest[0]) and rest[0].dim() == u.dim():
        z = rest[0]
    delta_softplus = bool(kwargs.get("delta_softplus", False))
    if not delta_softplus:
        for r in rest[:3]:
            if isinstance(r, bool):
                delta_softplus = r
                break

    # Standard S6 recurrence: 9 * B * D * L * N real FLOPs (or 2x for complex state)
    factor = 18.0 if is_cplx else 9.0
    flops = factor * batch * d_inner * seqlen * d_state
    if D is not None:
        flops += float(batch * d_inner * seqlen)
    if delta_softplus:
        flops += float(2 * batch * d_inner * seqlen)
    if z is not None:
        flops += float(4 * batch * d_inner * seqlen)

    in_ts = [t for t in _iter_tensors((u, delta, A, B, C, D, rest, kwargs))]
    out_ts = list(_iter_tensors(out))
    q_read = _dedup_tensor_bytes(in_ts)
    q_write = sum(_tensor_nbytes(t) for t in out_ts)

    # Discretization exp(dt * A) uses SFU (~1/9 of work); recurrence uses FP32 ALU
    w_sfu = (1.0 / 9.0) * flops
    w_alu = flops - w_sfu

    return CustomOpCost(
        name="selective_scan_fn",
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.5,
        unit_flops={"tensor": 0.0, "alu": w_alu, "sfu": w_sfu},
    )


def _selective_scan_chunk_meta(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    del dt, B, C, chunk_size, rest
    return_final = bool(kwargs.get("return_final_states", False))
    out = torch.empty_like(x)
    if return_final:
        # x: (B, L, H, P) or (B, H, L, P), A: (H,) or (H, N)
        b_sz = int(x.shape[0])
        h_heads = int(A.shape[0])
        p_dim = int(x.shape[-1])
        d_state = int(A.shape[-1]) if A.dim() > 1 else 64
        final_st = torch.empty((b_sz, h_heads, p_dim, d_state), device=x.device, dtype=torch.float32)
        return out, final_st
    return out


def _selective_scan_chunk_cost(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    # Mamba-2 SSD chunk scan: ~6 * B * L * (H*P) * N on Tensor Cores + ~3 * B * L * (H*P) * N state pass
    b_sz = int(x.shape[0])
    seqlen = int(x.shape[1]) if x.dim() == 4 else int(x.shape[-1])
    d_inner = int(x.numel() // max(1, b_sz * seqlen))
    d_state = int(B.shape[-1]) if B.dim() >= 3 else 64
    flops_tc = float(6 * b_sz * seqlen * d_inner * d_state)
    flops_alu = float(3 * b_sz * seqlen * d_inner * d_state)
    flops = flops_tc + flops_alu

    in_ts = list(_iter_tensors((x, dt, A, B, C, rest, kwargs)))
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="mamba_chunk_scan",
        kind="ssm_scan",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.5,
        unit_flops={"tensor": flops_tc, "alu": 0.9 * flops_alu, "sfu": 0.1 * flops_alu},
    )


def _cross_scan_meta(
    x: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del scans, rest, kwargs
    if one_by_one:
        if in_channel_first:
            b, k, c, h, w = x.shape
        else:
            b, h, w, k, c = x.shape
    else:
        k = 4
        if in_channel_first:
            b, c, h, w = x.shape
        else:
            b, h, w, c = x.shape
    l_seq = int(h) * int(w)
    shape = (b, k, c, l_seq) if out_channel_first else (b, l_seq, k, c)
    return torch.empty(shape, device=x.device, dtype=x.dtype)


def _cross_scan_cost(
    x: torch.Tensor,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del rest, kwargs
    q_read = _tensor_nbytes(x)
    q_write = _tensor_nbytes(out) if torch.is_tensor(out) else 4 * q_read
    return CustomOpCost(
        name="cross_scan_fn",
        kind="spatial_mem",
        flops_fwd=0.0,
        bytes_read=q_read,
        bytes_write=q_write,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=1.0,
        bwd_dw_ratio=0.0,
    )


def _cross_merge_meta(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    scans: int = 0,
    *rest: Any,
    **kwargs: Any,
) -> torch.Tensor:
    del scans, rest, kwargs
    if y.dim() == 5:
        if out_channel_first:
            b, k, c, h, w = y.shape
        else:
            b, h, w, k, c = y.shape
        l_seq = int(h) * int(w)
    else:
        if out_channel_first:
            b, k, c, l_seq = y.shape
        else:
            b, l_seq, k, c = y.shape
    if one_by_one:
        shape = (b, k, c, l_seq) if in_channel_first else (b, l_seq, k, c)
    else:
        shape = (b, c, l_seq) if in_channel_first else (b, l_seq, c)
    return torch.empty(shape, device=y.device, dtype=y.dtype)


def _cross_merge_cost(
    y: torch.Tensor,
    in_channel_first: bool = True,
    out_channel_first: bool = True,
    one_by_one: bool = False,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    del in_channel_first, out_channel_first, rest, kwargs
    out_el = int(out.numel()) if torch.is_tensor(out) else int(y.numel() // 4)
    flops = 0.0 if one_by_one else float(3 * out_el)
    return CustomOpCost(
        name="cross_merge_fn",
        kind="spatial_mem",
        flops_fwd=flops,
        bytes_read=_tensor_nbytes(y),
        bytes_write=_tensor_nbytes(out) if torch.is_tensor(out) else _tensor_nbytes(y) // 4,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=1.0,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
    )


def _flash_attn_meta(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    **kwargs: Any,
) -> Any:
    del k, rest
    return_softmax = bool(kwargs.get("return_attn_probs", False))
    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        out = torch.empty((q.shape[0], q.shape[1], q.shape[3], q.shape[4]), device=q.device, dtype=q.dtype)
    elif v is not None and v.shape[-1] != q.shape[-1]:
        out_shape = (*q.shape[:-1], v.shape[-1])
        out = torch.empty(out_shape, device=q.device, dtype=q.dtype)
    else:
        out = torch.empty_like(q)
    if return_softmax:
        return out, torch.empty((q.shape[0], q.shape[-2], q.shape[1]), device=q.device, dtype=torch.float32), None
    return out


def _flash_attn_cost(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    *rest: Any,
    out: Any = None,
    **kwargs: Any,
) -> CustomOpCost:
    causal = bool(kwargs.get("causal", False))
    if not causal and len(rest) >= 3 and isinstance(rest[2], bool):
        causal = rest[2]
    if q.dim() == 5:
        # qkvpacked: (B, N, 3, H, D)
        b_sz, n_q, _, heads, d_head = (int(s) for s in q.shape)
        n_kv = n_q
        d_v = d_head
    else:
        # q: (B, N_q, H_q, D)
        b_sz, n_q, heads, d_head = (int(s) for s in q.shape)
        n_kv = int(k.shape[1]) if k is not None else n_q
        d_v = int(v.shape[-1]) if v is not None else d_head
    factor = 1.0 if causal else 2.0
    flops_tc = factor * float(b_sz * heads * n_q * n_kv * (d_head + d_v))
    flops_sm = (0.5 if causal else 1.0) * float(5 * b_sz * heads * n_q * n_kv)
    flops = flops_tc + flops_sm
    in_ts = list(_iter_tensors((q, k, v)))
    out_ts = list(_iter_tensors(out))
    return CustomOpCost(
        name="flash_attn_func",
        kind="sdpa",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_ts),
        bytes_write=sum(_tensor_nbytes(t) for t in out_ts[:1]),
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.5,
        bwd_dw_ratio=0.0,
        unit_flops={"tensor": flops_tc, "alu": 0.4 * flops_sm, "sfu": 0.6 * flops_sm},
    )


def _register_builtin_ops() -> None:
    register_custom_op(
        "selective_scan_fn",
        meta_fn=_selective_scan_meta,
        cost_fn=_selective_scan_cost,
        match_names=(
            "selective_scan_fn",
            "selective_scan_ref",
            "selective_scan_bridge",
            "_selective_scan_fn",
            "SelectiveScanCuda",
            "_SelectiveScanOflex",
            "SelectiveScanFn",
        ),
    )
    register_custom_op(
        "mamba_chunk_scan",
        meta_fn=_selective_scan_chunk_meta,
        cost_fn=_selective_scan_chunk_cost,
        match_names=(
            "selective_scan_chunk_fn",
            "mamba_chunk_scan_combined",
        ),
    )
    register_custom_op(
        "cross_scan_fn",
        meta_fn=_cross_scan_meta,
        cost_fn=_cross_scan_cost,
        match_names=("cross_scan_fn", "CrossScanTritonF", "CrossScanF"),
    )
    register_custom_op(
        "cross_merge_fn",
        meta_fn=_cross_merge_meta,
        cost_fn=_cross_merge_cost,
        match_names=("cross_merge_fn", "CrossMergeTritonF", "CrossMergeF"),
    )
    register_custom_op(
        "flash_attn_func",
        meta_fn=_flash_attn_meta,
        cost_fn=_flash_attn_cost,
        match_names=("flash_attn_func", "flash_attn_qkvpacked_func", "FlashAttnFunc", "FlashAttnQKVPackedFunc"),
    )


_register_builtin_ops()
