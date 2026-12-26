"""Materialize native specialization plans as editable source and one adjacent helper."""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from proofline._native.engine import Compilation
from proofline._utils import resolve_gpu
from proofline.hardware.devices import GPU
from proofline.hardware.formats import _dtype_key

from .capture import capture
from .contract import Lowered, Site
from .planning import compile_sites

if TYPE_CHECKING:
    from torch import nn


def _adjacent_import(name: str) -> str:
    # Top-level model files are often loaded with spec_from_file_location:
    # the model directory need not occur on sys.path. Resolve against __file__
    # and keep the module registered for inspect, pickle and dispatch evidence.
    return f'''
def _load{name}():
    import importlib.util
    import sys
    from pathlib import Path

    path: Path = Path(__file__).with_name("{name}.py")
    spec = importlib.util.spec_from_file_location(__name__ + ".{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {{path}}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


{name} = _load{name}()
del _load{name}

'''


def _insert_import(source: str, name: str) -> str:
    module: ast.Module = ast.parse(source)
    for i, statement in enumerate(module.body):
        if (
            i == 0
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        ):
            continue
        if isinstance(statement, ast.ImportFrom) and statement.module == "__future__":
            continue
        line: int = statement.lineno
        if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            line = min([line, *(dec.lineno for dec in statement.decorator_list)])
        rows: list[str] = source.split("\n")
        return (
            "\n".join(rows[: line - 1])
            + "\n"
            + _adjacent_import(name)
            + "\n".join(rows[line - 1 :])
        )
    raise ValueError(f"Unable to insert kernel import {name}")


def _rewrite(site: Site, symbol: str) -> str:
    # Keep evaluation inside the original control-flow arm. Names and plain
    # parameters are the only live-ins admitted by capture.
    original: str = f"({site.reference})"
    pad: str = " " * site.column
    body: str = pad + ("        " if site.guard else "    ")
    helper: str = symbol.rpartition(".")[0]

    def operand(name: str) -> str:
        # A miss must execute user attribute lookup exactly as written. Probing
        # the registered state does not run overridden getters or descriptors.
        if not name.startswith("self."):
            return name
        resolved: str = "self"
        for field in name.split(".")[1:]:
            resolved = f"{helper}._pl_member({resolved}, {field!r})"
        return resolved

    inputs: str = (",\n" + body).join(operand(name) for name in site.kernel.inputs)
    call: str = f"{symbol}(\n{body}lambda: {original},\n{body}{inputs},\n{body[:-4]})"
    expression: str = call
    if site.guard:
        local_inputs: str = ", ".join(
            name for name in site.kernel.inputs if not name.startswith("self.")
        )
        guard: str = ("\n" + body + "and ").join(
            [
                f"{helper}._plain_inputs({local_inputs})",
                *site.guard.replace("_runtime.", helper + ".").split(" and "),
            ]
        )
        expression = (
            f"(\n{pad}    {call}\n"
            f"{pad}    if (\n{body}{guard}\n{pad}    )\n"
            f"{pad}    else {original}\n{pad})"
        )
    return site.replacement_prefix + expression


def lower(
    source: str,
    class_name: str,
    model: nn.Module | None,
    examples: tuple[Any, ...],
    *,
    target: str | GPU,
    backend: str,
    specialize: str,
    dynamic: bool,
    mode: str,
    semantics: str,
    profile: Mapping[str, Any] | None,
    dtype: str,
) -> Lowered:
    device: GPU = resolve_gpu(target, single_only=True, caller="specialization")
    dtype = _dtype_key(dtype)
    if backend == "python":
        return Lowered(source, {}, [])
    if backend not in {"auto", "cuda", "triton"}:
        raise ValueError(f"Unknown specialization backend {backend!r}")
    if backend == "auto":
        backend = "triton"
    sites: list[Site] = capture(source, class_name, model, examples=examples)
    if not sites:
        reason: str = "no supported tensor region in forward"
        return Lowered(
            source,
            {},
            [
                {
                    "kind": "specialization",
                    "status": "skipped",
                    "reason": reason,
                    "line": 1,
                    "column": 0,
                }
            ],
        )
    example: tuple[int, ...] = next(
        (tuple(arg.shape) for arg in examples if hasattr(arg, "shape")), ()
    )
    compilation: Compilation = compile_sites(
        sites,
        example,
        target=device,
        backend=backend,
        dtype=dtype,
        semantics=semantics,
        mode=specialize,
        dynamic=dynamic,
        profile=profile,
        autograd=(mode == "training"),
    )
    decisions: list[dict[str, Any]] = []
    replacements: list[tuple[Site, str]] = []
    for site, plan in zip(sites, compilation.decisions, strict=True):
        key: str = site.symbol
        decision: dict[str, Any] = {
            "kind": f"{backend}_{site.kernel.family}",
            "status": "skipped" if plan.reason else "applied",
            "reason": plan.reason or "native specialization portfolio",
            "line": site.line,
            "column": site.column,
            "site": key,
            "backend": backend,
            "dtype": dtype,
            "mode": mode,
            "semantics": semantics,
            "specialize": specialize,
            "dynamic": dynamic,
            "guard": site.guard,
            "operations": [i.op for i in site.kernel.program],
            "broadcast_inputs": list(site.kernel.broadcast_inputs),
            "variants": [
                {
                    "shape": v.shape,
                    "block": v.block,
                    "warps": v.warps,
                    "min_sm": v.guard.min_sm,
                    "max_width": v.guard.max_width,
                    "max_elements": v.guard.max_elements,
                    "buckets": [] if v.shape else v.guard.buckets,
                }
                for v in plan.variants
            ],
            "excluded_shapes": plan.excluded_shapes,
            "estimated_reference_us": plan.baseline_us,
            "estimated_dispatch_total_us": plan.expected_us,
        }
        decisions.append(decision)
        if plan.reason:
            continue
        replacements.append((site, key))
    if not replacements:
        return Lowered(source, {}, decisions)
    helper: str = compilation.source
    digest: str = hashlib.sha256(
        (class_name + "\n" + source + "\n" + helper).encode()
    ).hexdigest()[:16]
    name: str = f"_proofline_kernels_{digest}"
    for record in decisions:
        if record["status"] == "applied":
            record["helper"] = f"{name}.py"
    for site, key in sorted(replacements, key=lambda pair: pair[0].start, reverse=True):
        source = (
            source[: site.start]
            + _rewrite(site, f"{name}.dispatch_{key}")
            + source[site.end :]
        )
    return Lowered(_insert_import(source, name), {f"{name}.py": helper}, decisions)
