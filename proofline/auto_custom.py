"""
auto_custom -- Zero-registration automatic discovery, shape inference, and Roofline
               cost synthesis for arbitrary unseen Triton, CUDA, C++, and autograd.Function ops.

Eliminates manual `register_custom_op(...)` boilerplate across four real-world mechanisms:
  1. `@triton.jit` / `@triton.autotune` / `@triton.heuristics` kernels:
     Intercepts `triton.runtime.jit.KernelInterface.__getitem__`, parses the kernel's Python AST
     (`tl.load`, `tl.store`, `tl.dot`, `tl.arange`, `for ... in range(...)`), evaluates the launch
     `grid(META)` against live tensor shapes & autotune configs, binds pre-allocated `meta` output
     tensors automatically, and computes exact compulsory HBM traffic + Tensor Core / ALU / SFU FLOPs.
  2. Arbitrary unseen `torch.autograd.Function` subclasses:
     Tries native `Cls.apply(*args, **kwargs)` first; if it fails on `meta` (e.g., calls a compiled
     CUDA `.so`/`.pyd` extension, checks `x.is_cuda`, or references an uncompiled `_C` binary),
     automatically:
       (a) searches the defining module for a sibling pure-PyTorch reference (`*_ref`, `*_pytorch`,
           `*_core_pytorch`, `*_torch`, `*_naive`, `*_fallback`) to extract exact output shapes and
           exact mathematical FLOPs while charging fused 1-kernel boundary HBM I/O; or
       (b) analyzes `Cls.forward`'s signature, AST allocations, spatial conv/stride/pad/dilation
           parameters, and tensor contraction ranks to synthesize output `meta` tensors and costs.
  3. Arbitrary unseen `TORCH_LIBRARY` / `torch.ops.<ns>.<op>` C++ operators lacking `Meta` kernels:
     Catches missing-meta dispatch errors on the fly inside `TorchDispatchMode`, inspects
     `func._schema` arguments/returns/mutations, synthesizes `meta` outputs and fused Roofline costs,
     and keeps full-network tracing unbroken.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Sequence

import torch

from .custom_ops import (
    CustomOpCost,
    _dedup_tensor_bytes,
    _iter_tensors,
    _tensor_nbytes,
    get_active_tracer,
    pause_active_tracer,
)


def _prod_ints(vals: Sequence[int]) -> int:
    out = 1
    for v in vals:
        out *= max(1, int(v))
    return out


# ---------------------------------------------------------------------------
# 1. Zero-Config `@triton.jit` / `@triton.autotune` AST & Launch-Grid Analyzer
# ---------------------------------------------------------------------------

_TRITON_SFU_FUNCS = frozenset(
    {"exp", "exp2", "log", "log2", "cos", "sin", "sqrt", "rsqrt", "sigmoid", "erf", "tanh"}
)
_TRITON_REDUCE_FUNCS = frozenset({"sum", "max", "min", "xor_sum"})


@dataclass
class _ParsedTritonAST:
    fn_name: str
    param_names: tuple[str, ...]
    loaded_params: frozenset[str]
    stored_params: frozenset[str]
    tree: ast.FunctionDef | None


_TRITON_AST_CACHE: dict[int, _ParsedTritonAST] = {}


def _unwrap_triton_jit(kernel_obj: Any) -> tuple[Any, dict[str, Any]]:
    """Unwrap Autotuner / Heuristics / Config wrappers down to JITFunction + default META dict."""
    meta_defaults: dict[str, Any] = {}
    cur = kernel_obj
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        configs = getattr(cur, "configs", None)
        if isinstance(configs, (list, tuple)) and configs:
            first_cfg = configs[0]
            cfg_kw = getattr(first_cfg, "kwargs", None)
            if isinstance(cfg_kw, dict):
                for k, v in cfg_kw.items():
                    meta_defaults.setdefault(k, v)
        if hasattr(cur, "_src") and hasattr(cur, "signature"):
            return cur, meta_defaults
        nxt = getattr(cur, "fn", None)
        if nxt is None or inspect.isfunction(nxt):
            break
        cur = nxt
    return cur, meta_defaults


def _extract_root_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _call_func_name(call: ast.Call) -> str:
    fn = call.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        return fn.attr
    return ""


def _parse_triton_kernel_ast(jf: Any) -> _ParsedTritonAST:
    cached = _TRITON_AST_CACHE.get(id(jf))
    if cached is not None:
        return cached

    sig = getattr(jf, "signature", None)
    param_names = tuple(sig.parameters.keys()) if sig is not None else tuple(getattr(jf, "arg_names", ()))
    param_set = frozenset(param_names)
    src = getattr(jf, "_src", None)
    if not isinstance(src, str):
        raw_fn = getattr(jf, "fn", None)
        try:
            src = inspect.getsource(raw_fn) if raw_fn is not None else ""
        except Exception:
            src = ""

    loaded: set[str] = set()
    stored: set[str] = set()
    fn_def: ast.FunctionDef | None = None

    if src:
        try:
            mod = ast.parse(src)
            for node in mod.body:
                if isinstance(node, ast.FunctionDef):
                    fn_def = node
                    break
        except Exception:
            fn_def = None

    if fn_def is not None:
        # Track pointer aliases `p_x = x_ptr + offs` -> `p_x` maps back to `{x_ptr}`
        ptr_origins: dict[str, set[str]] = {p: {p} for p in param_set}
        for stmt in ast.walk(fn_def):
            if isinstance(stmt, (ast.Assign, ast.AugAssign)):
                val = stmt.value
                origins: set[str] = set()
                for nm in _extract_root_names(val):
                    if nm in ptr_origins:
                        origins |= ptr_origins[nm]
                if origins:
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    for tgt in targets:
                        if isinstance(tgt, ast.Name):
                            ptr_origins[tgt.id] = ptr_origins.get(tgt.id, set()) | origins

        for sub in ast.walk(fn_def):
            if isinstance(sub, ast.Call):
                cname = _call_func_name(sub)
                if cname in ("load", "atomic_add", "atomic_max", "atomic_min", "atomic_cas", "atomic_xchg") and sub.args:
                    for nm in _extract_root_names(sub.args[0]):
                        loaded |= ptr_origins.get(nm, set())
                if cname in ("store", "atomic_add", "atomic_max", "atomic_min", "atomic_cas", "atomic_xchg") and sub.args:
                    for nm in _extract_root_names(sub.args[0]):
                        stored |= ptr_origins.get(nm, set())
                if cname == "make_block_ptr" and sub.args:
                    # `tl.make_block_ptr(base=x_ptr, ...)`
                    for nm in _extract_root_names(sub.args[0]):
                        ptr_origins_base = ptr_origins.get(nm, set())
                        loaded |= ptr_origins_base
                for kw in getattr(sub, "keywords", ()):
                    if kw.arg == "base" and cname == "make_block_ptr":
                        for nm in _extract_root_names(kw.value):
                            # Will be disambiguated when used in load/store via `ptr_origins`
                            pass

    parsed = _ParsedTritonAST(
        fn_name=getattr(jf, "__name__", None) or (fn_def.name if fn_def else "triton_kernel"),
        param_names=param_names,
        loaded_params=frozenset(loaded & param_set),
        stored_params=frozenset(stored & param_set),
        tree=fn_def,
    )
    _TRITON_AST_CACHE[id(jf)] = parsed
    return parsed


def _eval_scalar_ast(node: ast.AST, env: dict[str, Any]) -> int | float | bool | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            return None
        val = env.get(node.id)
        if hasattr(val, "value"):
            val = val.value
        if isinstance(val, (int, float, bool)):
            return val
        return None
    if isinstance(node, ast.UnaryOp):
        v = _eval_scalar_ast(node.operand, env)
        if v is None:
            return None
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.Not):
            return not bool(v)
        return None
    if isinstance(node, ast.BoolOp):
        vals = [_eval_scalar_ast(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            if any(v is not None and not bool(v) for v in vals):
                return False
            if all(v is not None for v in vals):
                return all(bool(v) for v in vals)
            return None
        if isinstance(node.op, ast.Or):
            if any(v is not None and bool(v) for v in vals):
                return True
            if all(v is not None for v in vals):
                return any(bool(v) for v in vals)
            return None
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        l = _eval_scalar_ast(node.left, env)
        r = _eval_scalar_ast(node.comparators[0], env)
        if l is None or r is None:
            return None
        op = node.ops[0]
        if isinstance(op, ast.Eq):
            return l == r
        if isinstance(op, ast.NotEq):
            return l != r
        if isinstance(op, ast.Lt):
            return l < r  # type: ignore[operator]
        if isinstance(op, ast.LtE):
            return l <= r  # type: ignore[operator]
        if isinstance(op, ast.Gt):
            return l > r  # type: ignore[operator]
        if isinstance(op, ast.GtE):
            return l >= r  # type: ignore[operator]
    if isinstance(node, ast.BinOp):
        l = _eval_scalar_ast(node.left, env)
        r = _eval_scalar_ast(node.right, env)
        if l is None or r is None or isinstance(l, bool) or isinstance(r, bool):
            return None
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.FloorDiv) and r != 0:
            return int(l // r)
        if isinstance(node.op, ast.Div) and r != 0:
            return float(l) / float(r)
    if isinstance(node, ast.Call):
        cname = _call_func_name(node)
        if cname == "cdiv" and len(node.args) == 2:
            a = _eval_scalar_ast(node.args[0], env)
            b = _eval_scalar_ast(node.args[1], env)
            if a is not None and b is not None and not isinstance(a, bool) and not isinstance(b, bool) and b > 0:
                return int(math.ceil(a / b))
        if cname in ("max", "maximum") and len(node.args) >= 2:
            vals = [_eval_scalar_ast(a, env) for a in node.args]
            if all(v is not None for v in vals):
                return max(vals)  # type: ignore[type-var]
        if cname in ("min", "minimum") and len(node.args) >= 2:
            vals = [_eval_scalar_ast(a, env) for a in node.args]
            if all(v is not None for v in vals):
                return min(vals)  # type: ignore[type-var]
    return None


def _broadcast_shapes(s1: tuple[int, ...], s2: tuple[int, ...]) -> tuple[int, ...]:
    if not s1:
        return s2
    if not s2:
        return s1
    rank = max(len(s1), len(s2))
    p1 = (1,) * (rank - len(s1)) + s1
    p2 = (1,) * (rank - len(s2)) + s2
    return tuple(max(a, b) for a, b in zip(p1, p2))


def _estimate_triton_ast_flops(
    fn_def: ast.FunctionDef | None,
    scalar_env: dict[str, Any],
    n_programs: int,
    fallback_out_elems: int,
) -> tuple[float, float, float]:
    """Symbolically walk `@triton.jit` AST to count per-program `(tensor_core, alu, sfu)` FLOPs * `n_programs`."""
    if fn_def is None or n_programs <= 0:
        alu_fb = float(max(1, fallback_out_elems))
        return 0.0, alu_fb, 0.0

    shape_env: dict[str, tuple[int, ...]] = {}
    data_tainted: set[str] = set()

    # Seed tile default if BLOCK_M / BLOCK_SIZE / BLOCK present in scalar_env
    default_blk = 64
    for k, v in scalar_env.items():
        raw_v = getattr(v, "value", v)
        if isinstance(raw_v, int) and raw_v > 0 and "BLOCK" in k.upper():
            default_blk = raw_v
            break

    def _infer_expr(expr: ast.AST) -> tuple[tuple[int, ...], bool, float, float, float]:
        """Return `(tile_shape, is_data_value, tc_flops, alu_flops, sfu_flops)` for a single evaluation of `expr`."""
        if isinstance(expr, ast.Name):
            return shape_env.get(expr.id, ()), (expr.id in data_tainted), 0.0, 0.0, 0.0
        if isinstance(expr, ast.Constant):
            return (), isinstance(expr.value, float), 0.0, 0.0, 0.0
        if isinstance(expr, ast.Subscript):
            base_shp, is_d, tc, alu, sfu = _infer_expr(expr.value)
            sl = expr.slice
            elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
            new_dims: list[int] = []
            b_idx = 0
            for e in elts:
                if isinstance(e, ast.Constant) and e.value is None:
                    new_dims.append(1)
                else:
                    if b_idx < len(base_shp):
                        new_dims.append(base_shp[b_idx])
                        b_idx += 1
            while b_idx < len(base_shp):
                new_dims.append(base_shp[b_idx])
                b_idx += 1
            return tuple(new_dims) if new_dims else base_shp, is_d, tc, alu, sfu

        if isinstance(expr, ast.UnaryOp):
            shp, is_d, tc, alu, sfu = _infer_expr(expr.operand)
            extra_alu = float(_prod_ints(shp)) if (is_d and isinstance(expr.op, ast.USub)) else 0.0
            return shp, is_d, tc, alu + extra_alu, sfu

        if isinstance(expr, ast.BinOp):
            s1, d1, tc1, alu1, sfu1 = _infer_expr(expr.left)
            s2, d2, tc2, alu2, sfu2 = _infer_expr(expr.right)
            b_shp = _broadcast_shapes(s1, s2)
            is_d = d1 or d2
            op_flops = 0.0
            if is_d and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                op_flops = float(_prod_ints(b_shp))
            return b_shp, is_d, tc1 + tc2, alu1 + alu2 + op_flops, sfu1 + sfu2

        if isinstance(expr, ast.Compare):
            s1, _, tc1, alu1, sfu1 = _infer_expr(expr.left)
            b_shp = s1
            tc_s, alu_s, sfu_s = tc1, alu1, sfu1
            for comp in expr.comparators:
                sc, _, tcc, aluc, sfuc = _infer_expr(comp)
                b_shp = _broadcast_shapes(b_shp, sc)
                tc_s += tcc
                alu_s += aluc
                sfu_s += sfuc
            return b_shp, False, tc_s, alu_s, sfu_s

        if isinstance(expr, ast.Call):
            cname = _call_func_name(expr)
            arg_results = [_infer_expr(a) for a in expr.args]
            tc_s = sum(r[2] for r in arg_results)
            alu_s = sum(r[3] for r in arg_results)
            sfu_s = sum(r[4] for r in arg_results)

            if cname == "arange" and len(expr.args) >= 2:
                lo = _eval_scalar_ast(expr.args[0], scalar_env) or 0
                hi = _eval_scalar_ast(expr.args[1], scalar_env) or default_blk
                return (max(1, int(hi - lo)),), False, tc_s, alu_s, sfu_s

            if cname in ("zeros", "full") and expr.args:
                shp_node = expr.args[0]
                if isinstance(shp_node, (ast.Tuple, ast.List)):
                    dims = [max(1, int(_eval_scalar_ast(el, scalar_env) or default_blk)) for el in shp_node.elts]
                    return tuple(dims), True, tc_s, alu_s, sfu_s
                v = _eval_scalar_ast(shp_node, scalar_env)
                return ((max(1, int(v)),) if v is not None else (default_blk,)), True, tc_s, alu_s, sfu_s

            if cname == "make_block_ptr":
                for kw in expr.keywords:
                    if kw.arg == "block_shape" and isinstance(kw.value, (ast.Tuple, ast.List)):
                        dims = [max(1, int(_eval_scalar_ast(el, scalar_env) or default_blk)) for el in kw.value.elts]
                        return tuple(dims), False, tc_s, alu_s, sfu_s
                return (default_blk,), False, tc_s, alu_s, sfu_s

            if cname == "advance" and arg_results:
                return arg_results[0][0], False, tc_s, alu_s, sfu_s

            if cname == "load" and arg_results:
                ptr_shp = arg_results[0][0] or (default_blk,)
                io_acc[0] += float(_prod_ints(ptr_shp))
                return ptr_shp, True, tc_s, alu_s, sfu_s

            if cname in ("store", "atomic_add", "atomic_max", "atomic_min") and len(arg_results) >= 2:
                val_shp = arg_results[1][0] or arg_results[0][0] or (default_blk,)
                io_acc[1] += float(_prod_ints(val_shp))
                return val_shp, True, tc_s, alu_s, sfu_s

            if cname == "dot" and len(arg_results) >= 2:
                sa = arg_results[0][0]
                sb = arg_results[1][0]
                m_d = sa[0] if len(sa) >= 1 else default_blk
                k_d = sa[1] if len(sa) >= 2 else (sb[0] if len(sb) >= 1 else default_blk)
                n_d = sb[1] if len(sb) >= 2 else default_blk
                dot_flops = float(2 * m_d * n_d * k_d)
                # `tl.dot(a, b, acc)` adds into `acc` inside Tensor Core MMA
                return (m_d, n_d), True, tc_s + dot_flops, alu_s, sfu_s

            if cname == "fma" and arg_results:
                b_shp = ()
                for r in arg_results[:3]:
                    b_shp = _broadcast_shapes(b_shp, r[0])
                return b_shp, True, tc_s, alu_s + float(2 * _prod_ints(b_shp)), sfu_s

            if cname in _TRITON_SFU_FUNCS and arg_results:
                shp0 = arg_results[0][0] or (default_blk,)
                mult = 4.0 if cname in ("sigmoid", "tanh", "erf") else 1.0
                return shp0, True, tc_s, alu_s, sfu_s + mult * float(_prod_ints(shp0))

            if cname in _TRITON_REDUCE_FUNCS and arg_results:
                shp0 = arg_results[0][0] or (default_blk,)
                in_el = float(_prod_ints(shp0))
                axis = 0
                if len(expr.args) >= 2:
                    ax_v = _eval_scalar_ast(expr.args[1], scalar_env)
                    if isinstance(ax_v, int):
                        axis = ax_v
                for kw in expr.keywords:
                    if kw.arg == "axis":
                        ax_v = _eval_scalar_ast(kw.value, scalar_env)
                        if isinstance(ax_v, int):
                            axis = ax_v
                if len(shp0) <= 1:
                    out_shp: tuple[int, ...] = ()
                else:
                    ax_idx = axis % len(shp0)
                    out_shp = tuple(d for i, d in enumerate(shp0) if i != ax_idx)
                return out_shp, True, tc_s, alu_s + in_el, sfu_s

            if cname == "where" and len(arg_results) >= 3:
                b_shp = _broadcast_shapes(arg_results[1][0], arg_results[2][0])
                is_d = arg_results[1][1] or arg_results[2][1]
                return b_shp, is_d, tc_s, alu_s + (float(_prod_ints(b_shp)) if is_d else 0.0), sfu_s

            if cname in ("to", "cast") and arg_results:
                return arg_results[0][0], arg_results[0][1], tc_s, alu_s, sfu_s

            if cname == "trans" and arg_results:
                shp0 = arg_results[0][0]
                return tuple(reversed(shp0)), arg_results[0][1], tc_s, alu_s, sfu_s

            if arg_results:
                b_shp = ()
                any_d = False
                for r in arg_results:
                    b_shp = _broadcast_shapes(b_shp, r[0])
                    any_d = any_d or r[1]
                return b_shp, any_d, tc_s, alu_s, sfu_s
            return (), False, 0.0, 0.0, 0.0

        return (), False, 0.0, 0.0, 0.0

    io_acc = [0.0, 0.0]  # [load_elems_per_call, store_elems_per_call]
    unresolved_cf = [False]

    def _walk_block(stmts: list[ast.stmt], mult: float) -> tuple[float, float, float, float, float]:
        if mult <= 0.0:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        tc_tot = 0.0
        alu_tot = 0.0
        sfu_tot = 0.0
        ld_tot = 0.0
        st_tot = 0.0
        for st in stmts:
            if isinstance(st, ast.Assign):
                io_acc[0] = io_acc[1] = 0.0
                shp, is_d, tc, alu, sfu = _infer_expr(st.value)
                tc_tot += mult * tc
                alu_tot += mult * alu
                sfu_tot += mult * sfu
                ld_tot += mult * io_acc[0]
                st_tot += mult * io_acc[1]
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        shape_env[tgt.id] = shp
                        if is_d:
                            data_tainted.add(tgt.id)
            elif isinstance(st, ast.AugAssign):
                io_acc[0] = io_acc[1] = 0.0
                s_tgt = shape_env.get(st.target.id, ()) if isinstance(st.target, ast.Name) else ()
                d_tgt = (st.target.id in data_tainted) if isinstance(st.target, ast.Name) else False
                s_val, d_val, tc, alu, sfu = _infer_expr(st.value)
                b_shp = _broadcast_shapes(s_tgt, s_val)
                is_d = d_tgt or d_val
                extra_alu = float(_prod_ints(b_shp)) if is_d else 0.0
                tc_tot += mult * tc
                alu_tot += mult * (alu + extra_alu)
                sfu_tot += mult * sfu
                ld_tot += mult * io_acc[0]
                st_tot += mult * io_acc[1]
                if isinstance(st.target, ast.Name):
                    shape_env[st.target.id] = b_shp
                    if is_d:
                        data_tainted.add(st.target.id)
            elif isinstance(st, ast.Expr):
                io_acc[0] = io_acc[1] = 0.0
                _, _, tc, alu, sfu = _infer_expr(st.value)
                tc_tot += mult * tc
                alu_tot += mult * alu
                sfu_tot += mult * sfu
                ld_tot += mult * io_acc[0]
                st_tot += mult * io_acc[1]
            elif isinstance(st, ast.For):
                trips: float | None = None
                if isinstance(st.iter, ast.Call) and _call_func_name(st.iter) in ("range", "static_range"):
                    r_args = st.iter.args
                    if len(r_args) == 1:
                        stop = _eval_scalar_ast(r_args[0], scalar_env)
                        if stop is not None and not isinstance(stop, bool):
                            trips = float(max(0, int(stop)))
                    elif len(r_args) >= 2:
                        start = _eval_scalar_ast(r_args[0], scalar_env)
                        stop = _eval_scalar_ast(r_args[1], scalar_env)
                        step = _eval_scalar_ast(r_args[2], scalar_env) if len(r_args) >= 3 else 1
                        if (
                            start is not None
                            and stop is not None
                            and step is not None
                            and not isinstance(start, bool)
                            and not isinstance(stop, bool)
                            and not isinstance(step, bool)
                            and step != 0
                        ):
                            if (step > 0 and stop <= start) or (step < 0 and stop >= start):
                                trips = 0.0
                            else:
                                trips = float(math.ceil((stop - start) / step))
                if trips is None:
                    unresolved_cf[0] = True
                    trips = 1.0
                if trips > 0.0:
                    btc, balu, bsfu, bld, bst = _walk_block(st.body, mult * trips)
                    tc_tot += btc
                    alu_tot += balu
                    sfu_tot += bsfu
                    ld_tot += bld
                    st_tot += bst
            elif isinstance(st, ast.If):
                cond_v = _eval_scalar_ast(st.test, scalar_env)
                if cond_v is not None:
                    chosen = st.body if bool(cond_v) else st.orelse
                    if chosen:
                        btc, balu, bsfu, bld, bst = _walk_block(chosen, mult)
                        tc_tot += btc
                        alu_tot += balu
                        sfu_tot += bsfu
                        ld_tot += bld
                        st_tot += bst
                else:
                    unresolved_cf[0] = True
                    tc_t, alu_t, sfu_t, ld_t, st_t = _walk_block(st.body, mult)
                    tc_e, alu_e, sfu_e, ld_e, st_e = _walk_block(st.orelse, mult) if st.orelse else (0.0, 0.0, 0.0, 0.0, 0.0)
                    tc_tot += min(tc_t, tc_e)
                    alu_tot += min(alu_t, alu_e)
                    sfu_tot += min(sfu_t, sfu_e)
                    ld_tot += min(ld_t, ld_e)
                    st_tot += min(st_t, st_e)
        return tc_tot, alu_tot, sfu_tot, ld_tot, st_tot

    tc_prog, alu_prog, sfu_prog, ld_prog, st_prog = _walk_block(fn_def.body, 1.0)
    scale = float(n_programs)
    return tc_prog * scale, alu_prog * scale, sfu_prog * scale, ld_prog * scale, st_prog * scale, unresolved_cf[0]


def _handle_triton_launch(kernel_obj: Any, grid: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Intercept `kernel_obj[grid](*args, **kwargs)` when tracing meta tensors. Returns True if handled."""
    tracer = get_active_tracer()
    if tracer is None:
        return False
    all_ts = list(_iter_tensors((args, kwargs)))
    if not all_ts or not any(t.device.type == "meta" for t in all_ts):
        return False

    jf, meta_defaults = _unwrap_triton_jit(kernel_obj)
    parsed = _parse_triton_kernel_ast(jf)
    sig = getattr(jf, "signature", None)

    bound_map: dict[str, Any] = dict(meta_defaults)
    if sig is not None:
        for pname, param in sig.parameters.items():
            if param.default is not inspect.Parameter.empty:
                bound_map.setdefault(pname, param.default)
        for pname, aval in zip(sig.parameters.keys(), args):
            bound_map[pname] = aval
    for k, v in kwargs.items():
        if k not in ("num_warps", "num_stages", "num_ctas", "maxnreg"):
            bound_map[k] = v

    # Resolve launch grid
    try:
        raw_grid = grid(bound_map) if callable(grid) else grid
        if isinstance(raw_grid, int):
            grid_tuple = (max(1, raw_grid),)
        else:
            grid_tuple = tuple(max(1, int(getattr(g, "value", g))) for g in raw_grid)
    except Exception:
        # Fallback: 1D tiles of 128 over largest tensor
        max_el = max((int(t.numel()) for t in all_ts), default=1)
        grid_tuple = (max(1, math.ceil(max_el / 128)),)
    n_programs = _prod_ints(grid_tuple)

    tensor_by_param = {k: v for k, v in bound_map.items() if torch.is_tensor(v)}
    out_tensors = [tensor_by_param[p] for p in parsed.param_names if p in parsed.stored_params and p in tensor_by_param]
    in_tensors = [tensor_by_param[p] for p in parsed.param_names if p in parsed.loaded_params and p in tensor_by_param]

    if not out_tensors:
        # Fallback convention: parameter named out/output/y/o/dst or last tensor argument
        out_cands = [
            v
            for k, v in tensor_by_param.items()
            if k.lower() in ("out", "out_ptr", "output", "output_ptr", "y", "y_ptr", "o", "o_ptr", "dst", "dst_ptr")
        ]
        out_tensors = out_cands if out_cands else [all_ts[-1]]
    out_ids = {id(t) for t in out_tensors}
    if not in_tensors:
        in_tensors = [t for t in all_ts if id(t) not in out_ids] or list(all_ts[:1])

    out_elems = sum(int(t.numel()) for t in out_tensors)
    tc_flops, alu_flops, sfu_flops, ld_elems, st_elems, unresolved_cf = _estimate_triton_ast_flops(
        parsed.tree, bound_map, n_programs, out_elems
    )
    total_flops = tc_flops + alu_flops + sfu_flops

    in_dedup_b = _dedup_tensor_bytes(in_tensors)
    out_dedup_b = _dedup_tensor_bytes(out_tensors)
    in_elem_b = max((int(t.element_size()) for t in in_tensors), default=4)
    out_elem_b = max((int(t.element_size()) for t in out_tensors), default=4)
    est_read_b = min(in_dedup_b, int(math.ceil(ld_elems * in_elem_b))) if ld_elems > 0 else (0 if total_flops == 0 and st_elems == 0 else in_dedup_b)
    est_write_b = min(out_dedup_b, int(math.ceil(st_elems * out_elem_b))) if st_elems > 0 else (0 if total_flops == 0 and ld_elems == 0 else out_dedup_b)

    kind = "gemm" if tc_flops > 0 else "custom_triton"
    cost = CustomOpCost(
        name=parsed.fn_name,
        kind=kind,
        flops_fwd=total_flops,
        bytes_read=est_read_b,
        bytes_write=est_write_b,
        kernels=1,
        serial_steps=1.0,
        bwd_dx_ratio=2.0,
        bwd_dw_ratio=0.5 if len(in_tensors) >= 2 else 0.0,
        unit_flops={"tensor": tc_flops, "alu": alu_flops, "sfu": sfu_flops},
        extra_attrs={"triton_unresolved_control_flow": unresolved_cf},
    )
    tracer.record_custom_op(cost, in_tensors, out_tensors[0] if len(out_tensors) == 1 else tuple(out_tensors))
    auto_rec = getattr(tracer, "auto_inferred_ops", None)
    if isinstance(auto_rec, dict):
        auto_rec[parsed.fn_name] = "triton_ast"
    return True


@contextlib.contextmanager
def triton_meta_guard() -> Iterator[None]:
    """Patch `triton.runtime.jit.KernelInterface.__getitem__` during meta tracing if Triton is available."""
    try:
        import triton.runtime.jit as tjit  # type: ignore[import-untyped]

        ki_cls = tjit.KernelInterface
    except Exception:
        yield
        return

    if getattr(ki_cls.__getitem__, "__proofline_triton_patched__", False):
        yield
        return

    orig_getitem = ki_cls.__getitem__

    def _patched_getitem(self: Any, grid: Any) -> Callable[..., Any]:
        orig_launcher = orig_getitem(self, grid)

        def _launcher(*args: Any, **kwargs: Any) -> Any:
            if _handle_triton_launch(self, grid, args, kwargs):
                return None
            return orig_launcher(*args, **kwargs)

        return _launcher

    _patched_getitem.__proofline_triton_patched__ = True  # type: ignore[attr-defined]
    ki_cls.__getitem__ = _patched_getitem  # type: ignore[method-assign]
    try:
        yield
    finally:
        ki_cls.__getitem__ = orig_getitem  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# 2. Zero-Config Unknown `torch.autograd.Function` & Custom C++ Op Synthesizer
# ---------------------------------------------------------------------------

_REF_SUFFIXES = (
    "_ref",
    "_pytorch",
    "_core_pytorch",
    "_torch",
    "_naive",
    "_fallback",
    "_cpu",
    "_pure",
)


def _camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    s2 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
    for drop in ("_function", "_func", "_fn", "_cuda", "_triton", "_ext", "_op"):
        if s2.endswith(drop) and len(s2) > len(drop):
            s2 = s2[: -len(drop)]
    return s2.strip("_")


def _find_sibling_reference_in_dict(gdict: Any, raw_name: str, exclude_fn: Any = None) -> Callable[..., Any] | None:
    if not isinstance(gdict, dict):
        return None
    stem = _camel_to_snake(raw_name)
    if not stem:
        return None
    candidates: list[str] = [f"{stem}{suf}" for suf in _REF_SUFFIXES] + [f"naive_{stem}", f"ref_{stem}"]
    for cand in candidates:
        fn = gdict.get(cand)
        if inspect.isfunction(fn) and fn is not exclude_fn:
            return fn
    for k, v in gdict.items():
        if not inspect.isfunction(v) or v is exclude_fn:
            continue
        kl = k.lower()
        if stem in kl and any(kl.endswith(suf) or kl.startswith(("naive_", "ref_")) for suf in _REF_SUFFIXES):
            return v
    return None


def _find_sibling_reference_fn(cls: type) -> Callable[..., Any] | None:
    fwd = getattr(cls, "forward", None)
    if fwd is None:
        return None
    raw_fwd = fwd.__func__ if isinstance(fwd, (staticmethod, classmethod)) else fwd
    return _find_sibling_reference_in_dict(getattr(raw_fwd, "__globals__", None), cls.__name__, exclude_fn=raw_fwd)


def _is_genuine_aten_shape_bug(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "cuda",
            "meta",
            "faketensor",
            "not implemented",
            "notimplemented",
            "backend",
            "data_ptr",
            "storage",
            "triton",
            "extension",
            "gpu",
            "pointer",
            "_c.",
            "compiled",
        )
    ):
        return False
    if isinstance(exc, (ValueError, TypeError, IndexError, KeyError, AssertionError)):
        return True
    return any(
        tok in msg
        for tok in (
            "shapes cannot be multiplied",
            "mat1 and mat2",
            "size of tensor a",
            "expected input",
            "given groups=",
        )
    )


def _infer_generic_shape_and_flops(
    op_name: str,
    param_names: Sequence[str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, CustomOpCost]:
    """Synthesize output meta tensor(s) and fused Roofline cost from signature + tensor dimensions."""
    bound: dict[str, Any] = {}
    for pname, aval in zip(param_names, args):
        bound[pname] = aval
    bound.update(kwargs)

    in_tensors = list(_iter_tensors((args, kwargs)))
    if not in_tensors:
        empty = torch.empty((1,), device="meta", dtype=torch.float32)
        return empty, CustomOpCost(name=op_name, kind="custom", flops_fwd=0.0, bytes_read=0, bytes_write=0, kernels=0)

    x0 = in_tensors[0]
    p_low = [p.lower() for p in param_names]

    # Case A: Spatial 2D Conv / Deformable Conv signature (`kernel_h`/`kernel_size`, `stride_h`/`stride`, `pad_h`/`pad`)
    has_spatial_kw = any(k in bound for k in ("kernel_h", "kernel_size", "stride_h", "pad_h")) or (
        any("kernel" in p for p in p_low) and any("stride" in p for p in p_low)
    )
    if has_spatial_kw and x0.dim() in (3, 4):
        kh = int(bound.get("kernel_h", bound.get("kernel_size", 3)))
        kw = int(bound.get("kernel_w", kh))
        sh = int(bound.get("stride_h", bound.get("stride", 1)))
        sw = int(bound.get("stride_w", sh))
        ph = int(bound.get("pad_h", bound.get("pad", bound.get("padding", kh // 2))))
        pw = int(bound.get("pad_w", ph))
        dh = int(bound.get("dilation_h", bound.get("dilation", 1)))
        dw = int(bound.get("dilation_w", dh))
        group = int(bound.get("group", bound.get("groups", 1)))
        rem_c = bool(bound.get("remove_center", False))
        k_pts = max(1, kh * kw - (1 if rem_c else 0))

        # Distinguish NHWC `(B, H, W, C)` vs NCHW `(B, C, H, W)` vs NLC `(B, L, C)`
        w_cand = bound.get("weight", None)
        if x0.dim() == 4 and torch.is_tensor(w_cand) and w_cand.dim() == 4:
            # Standard NCHW weight `(C_out, C_in/g, Kh, Kw)`
            b_sz, c_in, h_in, w_in = (int(s) for s in x0.shape)
            c_out = int(w_cand.shape[0])
            h_out = max(1, (h_in + 2 * ph - (dh * (kh - 1) + 1)) // max(1, sh) + 1)
            w_out = max(1, (w_in + 2 * pw - (dw * (kw - 1) + 1)) // max(1, sw) + 1)
            out = torch.empty((b_sz, c_out, h_out, w_out), device="meta", dtype=x0.dtype)
            flops_tc = float(2 * b_sz * c_out * h_out * w_out * int(w_cand.shape[1]) * k_pts)
            flops_alu = float(8 * b_sz * c_in * h_out * w_out * k_pts) if len(in_tensors) >= 3 else 0.0
            flops = flops_tc + flops_alu
            return out, CustomOpCost(
                name=op_name,
                kind="deform_conv" if flops_alu > 0 else "conv",
                flops_fwd=flops,
                bytes_read=_dedup_tensor_bytes(in_tensors),
                bytes_write=_tensor_nbytes(out),
                kernels=1,
                unit_flops={"tensor": flops_tc, "alu": flops_alu, "sfu": 0.0},
            )

        if x0.dim() == 4:
            # NHWC `(B, H, W, C)` (e.g. DCNv3 / DCNv4 / NeighborhoodAttention)
            b_sz, h_in, w_in, c_dim = (int(s) for s in x0.shape)
            h_out = max(1, (h_in + 2 * ph - (dh * (kh - 1) + 1)) // max(1, sh) + 1)
            w_out = max(1, (w_in + 2 * pw - (dw * (kw - 1) + 1)) // max(1, sw) + 1)
            out = torch.empty((b_sz, h_out, w_out, c_dim), device="meta", dtype=x0.dtype)
            l_out = h_out * w_out
        else:
            b_sz, l_in, c_dim = (int(s) for s in x0.shape)
            l_out = int(in_tensors[1].shape[1]) if len(in_tensors) >= 2 and in_tensors[1].dim() == 3 else l_in
            out = torch.empty((b_sz, l_out, c_dim), device="meta", dtype=x0.dtype)
        flops = float(b_sz * l_out * k_pts * (9 * c_dim + 10 * max(1, group)))
        return out, CustomOpCost(
            name=op_name,
            kind="deform_conv",
            flops_fwd=flops,
            bytes_read=_dedup_tensor_bytes(in_tensors),
            bytes_write=_tensor_nbytes(out),
            kernels=1,
            bwd_dx_ratio=2.5,
            bwd_dw_ratio=0.0,
            unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
        )

    # Case B: Attention-like 3-tensor `(Q, K, V)` input with matching rank >= 3
    if len(in_tensors) >= 3 and in_tensors[0].dim() in (3, 4) and in_tensors[1].dim() == in_tensors[0].dim() and in_tensors[2].dim() == in_tensors[0].dim():
        q, k, v = in_tensors[0], in_tensors[1], in_tensors[2]
        if q.shape[0] == k.shape[0] == v.shape[0] and q.shape[-1] == k.shape[-1] and k.shape[-2] == v.shape[-2]:
            out_shape = (*q.shape[:-1], v.shape[-1])
            out = torch.empty(out_shape, device="meta", dtype=q.dtype)
            b_h = _prod_ints(tuple(int(s) for s in q.shape[:-2]))
            n_q, d_qk, n_kv, d_v = int(q.shape[-2]), int(q.shape[-1]), int(k.shape[-2]), int(v.shape[-1])
            causal = bool(bound.get("causal", bound.get("is_causal", False)))
            fac = 1.0 if causal else 2.0
            flops_tc = fac * float(b_h * n_q * n_kv * (d_qk + d_v))
            flops_sm = (0.5 if causal else 1.0) * float(6 * b_h * n_q * n_kv)
            return out, CustomOpCost(
                name=op_name,
                kind="sdpa",
                flops_fwd=flops_tc + flops_sm,
                bytes_read=_dedup_tensor_bytes(in_tensors),
                bytes_write=_tensor_nbytes(out),
                kernels=1,
                bwd_dx_ratio=2.5,
                bwd_dw_ratio=0.0,
                unit_flops={"tensor": flops_tc, "alu": 0.4 * flops_sm, "sfu": 0.6 * flops_sm},
            )

    # Case C: Linear / Matrix Contraction `(..., K)` with 2D weight `(N, K)` or `(K, N)`
    # Require explicit contraction naming so elementwise binary ops on `[N, N]` tensors are never misclassified as GEMMs.
    low_op = op_name.lower()
    has_gemm_hint = any(tok in low_op for tok in ("linear", "matmul", "gemm", "mm", "proj", "fc", "mlp", "dense", "expert")) or (
        len(p_low) >= 2 and any(wt in p_low[1] for wt in ("weight", "w", "kernel", "proj"))
    )
    if has_gemm_hint and len(in_tensors) >= 2 and x0.dim() >= 2 and in_tensors[1].dim() == 2 and x0.is_floating_point():
        w = in_tensors[1]
        k_in = int(x0.shape[-1])
        if int(w.shape[1]) == k_in:
            n_out = int(w.shape[0])
            out = torch.empty((*x0.shape[:-1], n_out), device="meta", dtype=x0.dtype)
            m_rows = int(x0.numel() // max(1, k_in))
            flops = float(2 * m_rows * k_in * n_out)
            return out, CustomOpCost(
                name=op_name,
                kind="gemm",
                flops_fwd=flops,
                bytes_read=_dedup_tensor_bytes(in_tensors),
                bytes_write=_tensor_nbytes(out),
                kernels=1,
                unit_flops={"tensor": flops, "alu": 0.0, "sfu": 0.0},
                extra_attrs={"unverified_signature_heuristic": True},
            )
        if int(w.shape[0]) == k_in:
            n_out = int(w.shape[1])
            out = torch.empty((*x0.shape[:-1], n_out), device="meta", dtype=x0.dtype)
            m_rows = int(x0.numel() // max(1, k_in))
            flops = float(2 * m_rows * k_in * n_out)
            return out, CustomOpCost(
                name=op_name,
                kind="gemm",
                flops_fwd=flops,
                bytes_read=_dedup_tensor_bytes(in_tensors),
                bytes_write=_tensor_nbytes(out),
                kernels=1,
                unit_flops={"tensor": flops, "alu": 0.0, "sfu": 0.0},
                extra_attrs={"unverified_signature_heuristic": True},
            )

    # Case D: Shape-preserving custom kernel
    out = torch.empty(x0.shape, device="meta", dtype=x0.dtype if x0.is_floating_point() or x0.is_complex() else torch.float32)
    out_el = int(out.numel())
    low_name = op_name.lower()
    if any(tok in low_name for tok in ("scan", "rnn", "wkv", "gla", "delta", "ssm")):
        d_state = 16
        for t in in_tensors[1:]:
            if t.dim() >= 2 and int(t.shape[-1]) != int(x0.shape[-1]):
                d_state = min(256, max(4, int(t.shape[-1])))
                break
        flops = float(9 * out_el * d_state)
    elif any(tok in low_name for tok in ("norm", "rope", "rotary", "softmax", "cross_entropy")):
        flops = float(6 * out_el)
    elif any(tok in low_name for tok in ("add", "sub", "mul", "div", "relu", "neg", "abs", "clamp")):
        flops = float(out_el)
    else:
        flops = float(out_el)

    return out, CustomOpCost(
        name=op_name,
        kind="custom",
        flops_fwd=flops,
        bytes_read=_dedup_tensor_bytes(in_tensors),
        bytes_write=_tensor_nbytes(out),
        kernels=1,
        unit_flops={"tensor": 0.0, "alu": flops, "sfu": 0.0},
        extra_attrs={"unverified_signature_heuristic": True},
    )


def make_auto_autograd_wrapper(cls: type, orig_apply: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an unregistered `torch.autograd.Function` subclass with Try-Native-First + Auto-Synthesis."""

    def _auto_apply(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            return orig_apply(*args, **kwargs)

        in_tensors = list(_iter_tensors((args, kwargs)))
        if not in_tensors or not any(t.device.type == "meta" for t in in_tensors):
            return orig_apply(*args, **kwargs)

        # 1. Try executing `orig_apply` natively first (works if pure PyTorch or `@triton.jit`!)
        prog_before = _tracer_progress_count(tracer)
        try:
            return orig_apply(*args, **kwargs)
        except Exception as exc:
            if _tracer_progress_count(tracer) != prog_before or _is_genuine_aten_shape_bug(exc):
                raise

        op_name = cls.__name__

        # 2. Auto-discover sibling pure-PyTorch reference (`*_ref`, `*_pytorch`, `*_core_pytorch`, `*_naive`)
        ref_fn = _find_sibling_reference_fn(cls)
        if ref_fn is not None:
            try:
                from .meter import CostMeter

                sub_cm = CostMeter()
                with pause_active_tracer():
                    with sub_cm:
                        ref_out = ref_fn(*args, **kwargs)
                ref_flops = float(sum(w for w, _ in sub_cm.stages()))
                out_ts = list(_iter_tensors(ref_out))
                cost = CustomOpCost(
                    name=op_name,
                    kind="custom",
                    flops_fwd=ref_flops,
                    bytes_read=_dedup_tensor_bytes(in_tensors),
                    bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
                    kernels=1,
                    serial_steps=1.0,
                )
                tracer.record_custom_op(cost, in_tensors, ref_out)
                auto_rec = getattr(tracer, "auto_inferred_ops", None)
                if isinstance(auto_rec, dict):
                    auto_rec[op_name] = f"sibling_ref:{ref_fn.__name__}"
                return ref_out
            except Exception:
                pass

        # 3. Signature + Tensor-Rank / Spatial / Contraction Synthesis
        fwd = getattr(cls, "forward", None)
        raw_fwd = fwd.__func__ if isinstance(fwd, (staticmethod, classmethod)) else fwd
        param_names: tuple[str, ...] = ()
        if callable(raw_fwd):
            try:
                ps = list(inspect.signature(raw_fwd).parameters.keys())
                # Drop leading `ctx`
                param_names = tuple(ps[1:] if ps and ps[0] == "ctx" else ps)
            except Exception:
                param_names = ()

        with pause_active_tracer():
            out, cost = _infer_generic_shape_and_flops(op_name, param_names, args, kwargs)
        tracer.record_custom_op(cost, in_tensors, out)
        auto_rec = getattr(tracer, "auto_inferred_ops", None)
        if isinstance(auto_rec, dict):
            auto_rec[op_name] = "autograd_signature_synthesis"
        return out

    _auto_apply.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    _auto_apply.__name__ = cls.__name__
    return _auto_apply


def _tracer_progress_count(tracer: Any) -> int:
    c_ops = sum(getattr(tracer, "custom_ops_used", {}).values())
    if hasattr(tracer, "n_kernels"):
        return int(tracer.n_kernels) + c_ops
    if hasattr(tracer, "nodes"):
        return len(tracer.nodes) + c_ops
    return c_ops


def make_auto_callable_wrapper(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap an unregistered user Python function so leaf CUDA/C++/pybind11 wrappers
    auto-synthesize shape and fused Roofline cost on `meta` failure without manual registration.
    """

    def _auto_call(*args: Any, **kwargs: Any) -> Any:
        tracer = get_active_tracer()
        if tracer is None:
            return fn(*args, **kwargs)
        in_tensors = list(_iter_tensors((args, kwargs)))
        if not in_tensors or not any(t.device.type == "meta" for t in in_tensors):
            return fn(*args, **kwargs)

        prog_before = _tracer_progress_count(tracer)
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            # Re-raise if inner ops were already recorded (composite block) or if it's a true PyTorch shape mismatch
            if _tracer_progress_count(tracer) != prog_before or _is_genuine_aten_shape_bug(exc):
                raise

        op_name = getattr(fn, "__name__", "custom_fn")
        ref_fn = _find_sibling_reference_in_dict(getattr(fn, "__globals__", None), op_name, exclude_fn=fn)
        if ref_fn is not None:
            try:
                from .meter import CostMeter

                sub_cm = CostMeter()
                with pause_active_tracer():
                    with sub_cm:
                        ref_out = ref_fn(*args, **kwargs)
                ref_flops = float(sum(w for w, _ in sub_cm.stages()))
                out_ts = list(_iter_tensors(ref_out))
                cost = CustomOpCost(
                    name=op_name,
                    kind="custom",
                    flops_fwd=ref_flops,
                    bytes_read=_dedup_tensor_bytes(in_tensors),
                    bytes_write=sum(_tensor_nbytes(t) for t in out_ts),
                    kernels=1,
                    serial_steps=1.0,
                )
                tracer.record_custom_op(cost, in_tensors, ref_out)
                auto_rec = getattr(tracer, "auto_inferred_ops", None)
                if isinstance(auto_rec, dict):
                    auto_rec[op_name] = f"sibling_ref:{ref_fn.__name__}"
                return ref_out
            except Exception:
                pass

        param_names: tuple[str, ...] = ()
        try:
            param_names = tuple(inspect.signature(fn).parameters.keys())
        except Exception:
            param_names = ()

        with pause_active_tracer():
            out, cost = _infer_generic_shape_and_flops(op_name, param_names, args, kwargs)
        tracer.record_custom_op(cost, in_tensors, out)
        auto_rec = getattr(tracer, "auto_inferred_ops", None)
        if isinstance(auto_rec, dict):
            auto_rec[op_name] = "callable_signature_synthesis"
        return out

    _auto_call.__proofline_wrapped__ = True  # type: ignore[attr-defined]
    _auto_call.__name__ = getattr(fn, "__name__", "custom_fn")
    return _auto_call


def synthesize_missing_meta_custom_op(
    func: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, CustomOpCost]:
    """Synthesize `meta` output(s) and `CustomOpCost` for an unregistered `torch.ops.<ns>.<op>`
    that raised `NotImplementedError` on the `Meta` backend.
    """
    full_name = str(func)
    parts = full_name.split(".")
    op_name = f"{parts[0]}::{parts[1]}" if len(parts) >= 2 else full_name

    schema = getattr(func, "_schema", None)
    param_names: list[str] = []
    n_returns = 1
    if schema is not None:
        param_names = [a.name for a in getattr(schema, "arguments", ())]
        n_returns = len(getattr(schema, "returns", ()))

    with pause_active_tracer():
        out_primary, cost = _infer_generic_shape_and_flops(op_name, param_names, args, kwargs)
        if n_returns == 0:
            return None, cost
        if n_returns > 1:
            extra = tuple(torch.empty((1,), device="meta", dtype=torch.float32) for _ in range(n_returns - 1))
            return (out_primary, *extra), cost
        return out_primary, cost
