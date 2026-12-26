"""Adapt a pure, sequential training region to native activation planning.

Model only storage retained for backward, measured on meta tensors. The
allocator's temporary peak, parameters and optimizer slots are separate costs.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from proofline._native import checkpoints
from proofline.graph.autodiff_bounds import trace_torch_module
from proofline.graph.bounds import compile_dag
from proofline.graph.meta_inputs import cast_module_for_meta
from proofline.graph.stage_checks import parse_dtype
from proofline.graph.trace import PartialTrace
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.host.source import forwards

from .rewrites import RewriteResult, _helpers


@dataclass(frozen=True)
class _Chain:
    modules: tuple[nn.Module, ...]
    calls: tuple[ast.Call, ...]
    loop: ast.For | None
    extra_arg_indices: tuple[int, ...] = ()


def _static_steps(node: ast.expr, owner: str, model: nn.Module) -> int | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
        and len(node.args) == 1
        and not node.keywords
    ):
        arg: ast.expr = node.args[0]
        if isinstance(arg, ast.Constant) and type(arg.value) is int and arg.value > 0:
            return arg.value
        if (
            isinstance(arg, ast.Attribute)
            and isinstance(arg.value, ast.Name)
            and arg.value.id == owner
        ):
            value: object = getattr(model, arg.attr, None)
            if type(value) is int and value > 0:
                return value
    return None


def _chain(method: ast.FunctionDef, model: nn.Module) -> _Chain | None:
    params: list[ast.arg] = method.args.posonlyargs + method.args.args
    if len(params) < 2:
        return None
    owner: str = params[0].arg
    input_names: dict[str, int] = {
        param.arg: idx for idx, param in enumerate(params[1:])
    }
    variable: str = params[1].arg
    statements: list[ast.stmt] = method.body[
        int(ast.get_docstring(method) is not None) :
    ]
    if not statements or not isinstance(statements[-1], ast.Return):
        return None

    def member(node: ast.expr) -> nn.Module | None:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == owner
        ):
            return model._modules.get(node.attr)
        return None

    def unary(value: ast.expr | None) -> ast.Call | None:
        if isinstance(value, ast.Call) and not value.keywords and len(value.args) == 1:
            arg: ast.expr = value.args[0]
            if isinstance(arg, ast.Name) and arg.id == variable:
                return value
        return None

    def assign(node: ast.stmt) -> ast.Call | None:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            dest: ast.expr = node.targets[0]
            if isinstance(dest, ast.Name) and dest.id == variable:
                return unary(node.value)
        return None

    returned: ast.expr | None = statements[-1].value
    # Support shared-weight recurrent loops:
    #   for _ in range(T): x = self.core(x[, x0, ...])
    #   h = x; for _ in range(T): h = self.core(h[, x, ...]); return h
    loop_start: int = 0
    state_var: str = variable
    if (
        len(statements) == 3
        and isinstance(statements[0], ast.Assign)
        and len(statements[0].targets) == 1
        and isinstance(statements[0].targets[0], ast.Name)
        and isinstance(statements[0].value, ast.Name)
        and statements[0].value.id == variable
        and isinstance(statements[1], ast.For)
    ):
        state_var = statements[0].targets[0].id
        loop_start = 1
    if (
        len(statements) == loop_start + 2
        and isinstance(statements[loop_start], ast.For)
        and isinstance(returned, ast.Name)
        and returned.id == state_var
    ):
        loop: ast.For = statements[loop_start]
        if len(loop.body) != 1 or loop.orelse or not isinstance(loop.target, ast.Name):
            return None
        stmt = loop.body[0]
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == state_var
            and isinstance(stmt.value, ast.Call)
            and not stmt.value.keywords
            and stmt.value.args
        ):
            call = stmt.value
            if (
                loop_start == 0
                and len(params) == 2
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == state_var
            ):
                stack: nn.Module | None = member(loop.iter)
                if (
                    isinstance(stack, (nn.Sequential, nn.ModuleList))
                    and type(stack) in {nn.ModuleList, nn.Sequential}
                    and isinstance(call.func, ast.Name)
                    and call.func.id == loop.target.id
                ):
                    return _Chain(tuple(stack), (call,), loop)
            steps: int | None = _static_steps(loop.iter, owner, model)
            core: nn.Module | None = member(call.func)
            if (
                steps is not None
                and core is not None
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == state_var
                and all(
                    isinstance(arg, ast.Name)
                    and arg.id in input_names
                    and arg.id != loop.target.id
                    and arg.id != state_var
                    for arg in call.args[1:]
                )
            ):
                extra_indices: tuple[int, ...] = tuple(
                    input_names[arg.id]
                    for arg in call.args[1:]
                    if isinstance(arg, ast.Name)
                )
                return _Chain((core,) * steps, (call,), loop, extra_indices)
        return None
    if len(params) != 2:
        return None
    final_input: bool = isinstance(returned, ast.Name) and returned.id == variable
    calls: list[ast.Call] = []
    blocks: list[nn.Module] = []
    for statement in statements:
        if isinstance(statement, ast.Return) and final_input:
            continue
        direct: ast.Call | None = (
            unary(statement.value)
            if isinstance(statement, ast.Return)
            else assign(statement)
        )
        if direct is None:
            return None
        block: nn.Module | None = member(direct.func)
        if block is None:
            return None
        calls.append(direct)
        blocks.append(block)
    return _Chain(tuple(blocks), tuple(calls), None) if blocks else None


# Modules on this list have no running-state update in the admitted mode.
_LEAVES: frozenset[type[nn.Module]] = frozenset(
    {
        nn.Linear,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.Conv1d,
        nn.Conv2d,
        nn.Conv3d,
        nn.ReLU,
        nn.ReLU6,
        nn.GELU,
        nn.SiLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Softmax,
        nn.LeakyReLU,
        nn.ELU,
        nn.Dropout,
        nn.Dropout1d,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.Flatten,
        nn.Identity,
        nn.Sequential,
        nn.ModuleList,
        *(
            (nn.RMSNorm,)
            if hasattr(nn, "RMSNorm")
            else ()
        ),
    }
)
_PURE: frozenset[str] = frozenset(
    {
        "relu",
        "gelu",
        "silu",
        "sigmoid",
        "tanh",
        "softmax",
        "matmul",
        "mm",
        "sin",
        "cos",
        "mean",
        "sum",
        "square",
        "sqrt",
        "rsqrt",
        "transpose",
        "permute",
        "reshape",
        "view",
        "contiguous",
        "flatten",
        "dropout",
        "rms_norm",
        "layer_norm",
        "linear",
        "chunk",
        "split",
        "cat",
        "stack",
        "unbind",
        "unsqueeze",
        "squeeze",
        "expand",
        "clamp",
        "exp",
        "log",
        "abs",
        "neg",
        "where",
    }
)


def _trusted_pure_receiver(
    receiver: ast.expr, owner: str, local_names: set[str], fn_globals: dict[str, Any]
) -> bool:
    """Verify the receiver of a pure call cannot be a stateful attribute (e.g. self.meter.log)."""
    # Reject any attribute chain rooted at `self` (e.g. `self.meter.log(...)`).
    base: ast.expr = receiver
    chain: list[str] = []
    while isinstance(base, ast.Attribute):
        chain.append(base.attr)
        base = base.value
    if isinstance(base, ast.Name):
        if base.id == owner:
            return False
        if base.id in local_names:
            return not chain
        # Module/global receiver must resolve strictly to torch or torch.nn.functional.
        obj: Any = fn_globals.get(base.id)
        for attr in reversed(chain):
            obj = getattr(obj, attr, None)
        return obj is torch or obj is torch.nn.functional
    # Allow pure tensor expressions like `(a + b).sin()` or `self.norm(h).reshape(...)`.
    return not chain and isinstance(base, (ast.Call, ast.BinOp, ast.UnaryOp, ast.Subscript))


def _replayable(module: nn.Module) -> bool:
    """Reject mutable forwards before invoking anything, even on proxy tensors."""
    for child in module.modules():
        if child._buffers or vars(child).get("inplace") or "forward" in vars(child):
            return False
        if any(
            getattr(child, f"_{name}_hooks", None)
            for name in ("forward", "forward_pre", "backward", "backward_pre")
        ):
            return False
        if type(child) in _LEAVES:
            continue
        fwd_fn: Any = type(child).forward
        try:
            source: str = textwrap.dedent(inspect.getsource(fwd_fn))
        except (OSError, TypeError):
            return False
        node: ast.stmt = ast.parse(source).body[0]
        if not isinstance(node, ast.FunctionDef) or node.decorator_list:
            return False
        fn_globals: dict[str, Any] = getattr(fwd_fn, "__globals__", {})
        all_params: list[ast.arg] = (
            node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        )
        owner: str = all_params[0].arg
        local_names: set[str] = {p.arg for p in all_params[1:]}
        for statement in node.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Return)):
                return False
            if isinstance(statement, ast.Assign):
                if any(not isinstance(t, ast.Name) for t in statement.targets):
                    return False
            if isinstance(statement, ast.AnnAssign) and not isinstance(
                statement.target, ast.Name
            ):
                return False
            for op in ast.walk(statement):
                if isinstance(op, ast.Call):
                    if not isinstance(op.func, ast.Attribute):
                        return False
                    rooted: bool = (
                        isinstance(op.func.value, ast.Name)
                        and op.func.value.id == owner
                    )
                    if rooted:
                        if op.func.attr not in child._modules:
                            return False
                    else:
                        if op.func.attr not in _PURE or not _trusted_pure_receiver(
                            op.func.value, owner, local_names, fn_globals
                        ):
                            return False
                    if any(k.arg in ("inplace", "out") for k in op.keywords):
                        return False
                elif isinstance(
                    op, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Lambda)
                ):
                    return False
            if isinstance(statement, ast.Assign):
                for t in statement.targets:
                    if isinstance(t, ast.Name):
                        local_names.add(t.id)
            elif isinstance(statement, ast.AnnAssign) and isinstance(
                statement.target, ast.Name
            ):
                local_names.add(statement.target.id)
    return True


@dataclass(frozen=True, slots=True)
class _Block:
    saved: frozenset[torch.UntypedStorage]
    retained: frozenset[torch.UntypedStorage]
    seconds: float
    shape: tuple[int, ...]
    extra_shapes: tuple[tuple[int, ...], ...] = ()


def _measure(
    chain: _Chain,
    examples: tuple[torch.Tensor | None, ...],
    dtype: str,
    target: str | GPU,
) -> tuple[list[checkpoints.Block], list[_Block], int]:
    """Capture saved-storage identity and estimate recompute time on the same input."""
    gpu: GPU = parse_device_spec(target)[0]
    precision: torch.dtype = parse_dtype(dtype)
    needed_indices: set[int] = {0, *chain.extra_arg_indices}
    meta_inputs: dict[int, torch.Tensor] = {}
    for idx in sorted(needed_indices):
        sample = examples[idx]
        assert isinstance(sample, torch.Tensor)
        meta_inputs[idx] = torch.empty(
            sample.shape, device="meta", dtype=precision, requires_grad=True
        )
    x: torch.Tensor = meta_inputs[0]
    extra_metas: tuple[torch.Tensor, ...] = tuple(
        meta_inputs[i] for i in chain.extra_arg_indices
    )
    records: list[_Block] = []
    saved: list[torch.UntypedStorage] = []
    overhead: dict[tuple[int, tuple[tuple[int, ...], ...]], float] = {}
    meta_modules: dict[int, tuple[nn.Module, set[torch.UntypedStorage]]] = {}

    def record(tensor: torch.Tensor) -> torch.Tensor:
        saved.append(tensor.untyped_storage())
        # Returning the original introduces a grad_fn -> saved tensor cycle.
        return tensor.detach()

    with torch.enable_grad(), torch.random.fork_rng(devices=[]):
        for module in chain.modules:
            cached = meta_modules.get(id(module))
            if cached is None:
                meta: nn.Module = cast_module_for_meta(
                    module, precision, training=True
                )
                params: set[torch.UntypedStorage] = {
                    p.untyped_storage() for p in meta.parameters()
                }
                meta_modules[id(module)] = (meta, params)
            else:
                meta, params = cached
            shape: tuple[int, ...] = tuple(x.shape)
            extra_shapes: tuple[tuple[int, ...], ...] = tuple(
                tuple(t.shape) for t in extra_metas
            )
            all_shapes: tuple[tuple[int, ...], ...] = (shape, *extra_shapes)
            key: tuple[int, tuple[tuple[int, ...], ...]] = id(module), all_shapes
            if key not in overhead:
                trace_input: Any = (
                    shape
                    if not extra_metas
                    else tuple(
                        torch.empty(
                            s, device="meta", dtype=precision, requires_grad=True
                        )
                        for s in all_shapes
                    )
                )
                trace = trace_torch_module(
                    module,
                    trace_input,
                    dtype=dtype,
                    gpu=gpu,
                    input_requires_grad=True,
                    eval_mode=False,
                    enable_grad=True,
                )
                if isinstance(trace, PartialTrace):
                    raise ValueError(f"Incomplete block cost: {trace.error}")
                overhead[key] = compile_dag(trace).estimate(gpu, "forward").stages
            saved.clear()
            with torch.autograd.graph.saved_tensors_hooks(
                record, lambda tensor: tensor
            ):
                y: torch.Tensor = meta(x, *extra_metas)
            if not isinstance(y, torch.Tensor):
                raise TypeError("Block must produce a single tensor")
            records.append(
                _Block(
                    frozenset(saved).difference(params),
                    frozenset(
                        (x.untyped_storage(), *(t.untyped_storage() for t in extra_metas))
                    ).difference(params),
                    overhead[key],
                    shape,
                    extra_shapes,
                )
            )
            x = y
    # Charge cross-block aliases once, conservatively retaining them when either
    # consumer can require that storage. Block choices are then independent.
    seen: set[torch.UntypedStorage] = set()
    shared: set[torch.UntypedStorage] = set()
    for block in records:
        required: set[torch.UntypedStorage] = {*block.saved, *block.retained}
        shared.update(seen & required)
        seen.update(required)
    facts: list[checkpoints.Block] = [
        checkpoints.Block(
            sum(s.nbytes() for s in block.saved - shared),
            sum(s.nbytes() for s in block.retained - shared),
            block.seconds,
            True,
        )
        for block in records
    ]
    return facts, records, sum(s.nbytes() for s in shared)


_HELPER: str = """def _pl_checkpoint(
    block: _pl_torch.nn.Module,
    value: _pl_torch.Tensor,
    position: int,
    *extra: _pl_torch.Tensor,
    contracts: tuple[tuple[tuple[int, ...], tuple[tuple[int, ...], ...], str, tuple[str, ...]] | None, ...] = (
_CONTRACTS_
    ),
) -> _pl_torch.Tensor:
    import torch

    if (_pl_execution_mode() or position >= len(contracts) or not block.training or not torch.is_grad_enabled()
            or type(value) is not torch.Tensor
            or any(type(t) is not torch.Tensor for t in extra)):
        return block(value, *extra)
    contract = contracts[position]
    if contract is None:
        return block(value, *extra)
    shape, extra_shapes, dtype, signature = contract
    if (tuple(value.shape) != shape or str(value.dtype) != dtype
            or tuple(tuple(t.shape) for t in extra) != extra_shapes
            or any(str(t.dtype) != dtype for t in extra)):
        return block(value, *extra)
    layers: tuple[torch.nn.Module, ...] = tuple(block.modules())
    if tuple(type(m).__qualname__ for m in layers) != signature:
        return block(value, *extra)
    registry = torch.nn.modules.module
    for hooks in ('forward_hooks', 'forward_pre_hooks', 'backward_hooks', 'backward_pre_hooks'):
        if (getattr(registry, '_global_' + hooks, None)
                or any(getattr(m, '_' + hooks, None) for m in layers)):
            return block(value, *extra)
    if any(m._buffers or vars(m).get('inplace') or 'forward' in vars(m) for m in layers):
        return block(value, *extra)
    from torch.utils.checkpoint import checkpoint
    return checkpoint(block, value, *extra, use_reentrant=False, preserve_rng_state=True)


"""


def checkpoint_source(
    source: str,
    name: str,
    model: nn.Module,
    examples: tuple[torch.Tensor | None, ...],
    *,
    target: str | GPU,
    dtype: str,
    memory_budget_mb: float | None,
    objective: str,
) -> RewriteResult:
    tree: ast.Module = ast.parse(source)
    entries: list[ast.FunctionDef] = forwards(tree).get(name, [])
    row: dict[str, Any] = {
        "kind": "activation_checkpoint",
        "line": entries[0].lineno if entries else 1,
        "status": "skipped",
        "reason": "requires a unary sequential block chain",
        "scope": name,
        "objective": objective,
        "memory_budget_mb": memory_budget_mb,
        "basis": "meta_autograd_saved_storage_and_estimated_forward_stages",
    }

    def skip(reason: str) -> RewriteResult:
        row["reason"] = reason
        return RewriteResult(source, {}, [row])

    chain: _Chain | None = _chain(entries[0], model) if len(entries) == 1 else None
    if chain is None or not chain.modules:
        return skip(row["reason"])
    if any("#" in (ast.get_source_segment(source, call) or "") for call in chain.calls):
        return skip("preserve comments within a multiline call")
    needed_indices: tuple[int, ...] = (0, *chain.extra_arg_indices)
    if any(
        idx >= len(examples)
        or not isinstance(examples[idx], torch.Tensor)
        or not examples[idx].is_floating_point()
        for idx in needed_indices
    ):
        return skip("requires a floating-point input signature")
    if any(
        getattr(nn.modules.module, "_global_" + name + "_hooks", None)
        for name in ("forward", "forward_pre", "backward", "backward_pre")
    ):
        return skip("global module hooks require ordinary execution")
    seen_blocks: set[int] = set()
    for block in chain.modules:
        if id(block) in seen_blocks:
            continue
        seen_blocks.add(id(block))
        if not _replayable(block):
            return skip(
                "block replay requires pure, hook-free modules with no mutable buffers"
            )
    try:
        facts, blocks, shared = _measure(chain, examples, dtype, target)
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        return skip(f"Unavailable block accounting: {exc}")
    limit: int | None = (
        None if memory_budget_mb is None else int(memory_budget_mb * 1_000_000)
    )
    selected: checkpoints.Plan = checkpoints.plan(
        facts, limit, objective == "memory", shared
    )
    sites: list[int] = selected.indices
    row.update(
        {
            "reason": selected.reason,
            "line": chain.calls[0].lineno,
            "feasible": selected.feasible,
            "block_indices": sites if selected.feasible else [],
            "saved_bytes_before": selected.baseline_bytes,
            "saved_bytes_after": selected.selected_bytes
            if selected.feasible
            else selected.baseline_bytes,
            "minimum_candidate_bytes": selected.selected_bytes
            if not selected.feasible
            else None,
            "blocks": [
                {
                    "index": i,
                    "shape": list(block.shape),
                    "saved_bytes": fact.saved_bytes,
                    "checkpoint_bytes": fact.checkpoint_bytes,
                    "recompute_seconds": fact.recompute_seconds,
                }
                for i, (block, fact) in enumerate(zip(blocks, facts, strict=True))
            ],
            "fixed_bytes": shared,
            "extra_forward_seconds": selected.recompute_seconds
            if selected.feasible
            else 0.0,
            "scope_detail": "saved activation storage; excludes weights, optimizer state and workspace",
        }
    )
    if not sites or not selected.feasible:
        return skip(selected.reason)
    contracts: dict[
        int, tuple[tuple[int, ...], tuple[tuple[int, ...], ...], str, tuple[str, ...]]
    ] = {
        i: (
            blocks[i].shape,
            blocks[i].extra_shapes,
            str(parse_dtype(dtype)),
            tuple(type(m).__qualname__ for m in chain.modules[i].modules()),
        )
        for i in sites
    }
    prefix: str = "_pl_"
    while prefix in source:
        prefix += "_"
    replacements: list[tuple[int, int, str]] = []
    offsets: list[int] = [0]
    code: bytes = source.encode("utf-8")
    for line in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))

    def change(node: ast.expr, text: str) -> None:
        first: int = offsets[node.lineno - 1] + node.col_offset
        assert node.end_lineno is not None and node.end_col_offset is not None
        last: int = offsets[node.end_lineno - 1] + node.end_col_offset
        replacements.append((first, last, text))

    if chain.loop is not None:
        loop: ast.For = chain.loop
        change(loop.target, f"{prefix}index, {ast.unparse(loop.target)}")
        change(loop.iter, f"{prefix}enumerate({ast.unparse(loop.iter)})")
    for i, call in enumerate(chain.calls):
        if chain.loop is None and i not in sites:
            continue
        position: str = prefix + "index" if chain.loop else str(i)
        extra_tail: str = "".join(
            f", {ast.unparse(arg)}" for arg in call.args[1:]
        )
        change(
            call,
            f"{prefix}checkpoint({ast.unparse(call.func)}, {ast.unparse(call.args[0])}, {position}{extra_tail})",
        )
    for start, end, text in sorted(replacements, reverse=True):
        code = code[:start] + text.encode() + code[end:]
    outer: ast.stmt = next(item for item in tree.body if entries[0] in ast.walk(item))
    insert_at: int = offsets[
        min([outer.lineno, *(d.lineno for d in getattr(outer, "decorator_list", []))])
        - 1
    ]
    helper: str = (
        ("from builtins import enumerate as _pl_enumerate\n" if chain.loop else "")
        + _helpers(_HELPER, "_pl_")
        + _HELPER
    )
    signatures: str = "\n".join(
        f"        {contracts.get(i)!r}," for i in range(len(blocks))
    )
    helper = helper.replace("_CONTRACTS_", signatures)
    if "\r\n" in source:
        helper = helper.replace("\n", "\r\n")
    row["status"] = "applied"
    emitted: bytes = (
        code[:insert_at] + helper.replace("_pl_", prefix).encode() + code[insert_at:]
    )
    return RewriteResult(emitted.decode(), {}, [row])
