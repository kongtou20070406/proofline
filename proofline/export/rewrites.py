"""Source-preserving region adapter for native transformation decisions.

Positions are UTF-8 byte spans, matching CPython's AST even for Unicode
identifiers. The original expression is the fallback; a branch condition is
never replayed by a generated guard.
"""

from __future__ import annotations

import ast
import hashlib
import math
import textwrap
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

import torch
from torch import nn

from proofline.compiler import source_plans as plans
from proofline.compiler.rewrite_policy import resolve_rewrite_policy
from proofline.compiler.specialization._dispatch import _pl_member
from proofline.export import _patterns as patterns
from proofline.hardware.devices import GPU
from proofline.host.source import SourceEdits, forwards

RewriteResult = SourceEdits


@dataclass(frozen=True, slots=True)
class _Projection:
    member: str
    operand: str
    layer: nn.Linear


@dataclass(frozen=True)
class _Edit:
    span: tuple[int, int]
    text: str
    record: dict[str, Any]


@cache
def _helper_definitions() -> dict[str, str]:
    # The standalone GPU and portable paths must agree on when PyTorch can
    # observe a rewrite. Embed these predicates without an analyzer dependency.
    definitions: dict[str, str] = {}
    for package, filename in (
        ("proofline.compiler.specialization", "_dispatch.py"),
        ("proofline.export", "_portable.py"),
    ):
        text: str = files(package).joinpath(filename).read_text(encoding="utf-8")
        lines: list[str] = text.splitlines(keepends=True)
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_pl_"):
                definitions[node.name] = "".join(
                    lines[node.lineno - 1 : node.end_lineno]
                ).rstrip()
    return definitions


def _helpers(text: str, prefix: str) -> str:
    """Embed the transitive closure of the helpers actually called by these edits."""
    defs: dict[str, str] = _helper_definitions()
    selected: set[str] = set()
    for symbol in reversed(defs):
        if prefix + symbol[4:] in text or any(symbol in defs[key] for key in selected):
            selected.add(symbol)
    body: str = "\n\n\n".join(defs[key] for key in defs if key in selected)
    imports: str = "import torch as _pl_torch"
    if prefix + "math" in text:
        imports = "import math as _pl_math\n" + imports
    if "_pl_Any" in body:
        imports = "from typing import Any as _pl_Any\n" + imports
    return (imports + "\n\n\n" + body + "\n\n\n").replace("_pl_", prefix)


def _blocks(node: ast.AST) -> Iterator[list[ast.stmt]]:
    """Descend into individual branch/loop suites, stopping at lexical boundaries."""
    for _, value in ast.iter_fields(node):
        if isinstance(value, list):
            if value and isinstance(value[0], ast.stmt):
                yield value
            for child in value:
                if isinstance(
                    child, (ast.stmt, ast.ExceptHandler, ast.match_case)
                ) and not isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    yield from _blocks(child)


def _parameters(method: ast.FunctionDef) -> list[ast.arg]:
    # The capture adapter uses inspect.signature order for bound arguments,
    # including placeholders for omitted arguments before a named input.
    args: ast.arguments = method.args
    params: list[ast.arg] = args.posonlyargs + args.args
    if args.vararg:
        params.append(args.vararg)
    params.extend(args.kwonlyargs)
    if args.kwarg:
        params.append(args.kwarg)
    return params


def _shape(value: object) -> tuple[int, ...]:
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, (tuple, list)) and all(
        isinstance(item, int) for item in value
    ):
        return tuple(value)
    return ()


def _safe_split(
    names: set[str], uses: dict[str, list[ast.Name]], parents: dict[ast.AST, ast.AST]
) -> bool:
    # All outputs must meet in one allocating expression. Otherwise
    # backward through a packed projection can turn an unused gradient
    # into a zero tensor, changing optimizer updates such as weight decay.
    roots: set[ast.AST] = set()
    for key in names:
        if key not in uses:
            return False
        for use in uses[key]:
            root: ast.AST = use
            while isinstance(parents.get(root), ast.BinOp):
                root = parents[root]
            if not isinstance(root, ast.BinOp):
                return False
            roots.add(root)
    if len(roots) != 1:
        return False
    return all(
        isinstance(node, (ast.BinOp, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.MatMult))
        or isinstance(node, ast.Name)
        and node.id in names
        for node in ast.walk(roots.pop())
    )


class _Editor:
    def __init__(
        self,
        source: str,
        scope: str,
        method: ast.FunctionDef,
        model: nn.Module,
        shapes: Mapping[str, tuple[int, ...]],
        *,
        target: str | GPU,
        dtype: str,
        mode: str,
        semantics: str,
        policy: str | None,
        profile: Mapping[str, Any] | None,
    ) -> None:
        self.code: bytes = source.encode()
        self.newline: str = "\r\n" if "\r\n" in source else "\n"
        self.prefix: str = "_pl_"
        while self.prefix in source:
            self.prefix += "_"
        self.lines: list[int] = [0]
        for line in self.code.splitlines(keepends=True):
            self.lines.append(self.lines[-1] + len(line))
        self.model: nn.Module = model
        self.owner: str = _parameters(method)[0].arg
        self.scope: str = scope
        self.shapes: Mapping[str, tuple[int, ...]] = shapes
        self.target: str | GPU = target
        self.dtype: str = dtype
        self.mode: str = mode
        self.semantics: str = semantics
        self.policy: str | None = policy
        self.profile: Mapping[str, Any] | None = profile
        params: list[ast.arg] = _parameters(method)
        self.primary: str = params[1].arg if len(params) > 1 else ""
        self.edits: list[_Edit] = []
        self.suites: set[ast.expr] = set()
        self.captures_locals: bool = any(
            isinstance(
                child,
                (
                    ast.Global,
                    ast.Nonlocal,
                    ast.Lambda,
                    ast.ClassDef,
                    ast.AsyncFunctionDef,
                ),
            )
            or isinstance(child, ast.FunctionDef)
            and child is not method
            or isinstance(child, ast.Name)
            and child.id in {"locals", "vars", "eval", "exec"}
            for child in ast.walk(method)
        )
        self.records: list[dict[str, Any]] = []
        self.parents: dict[ast.AST, ast.AST] = {
            child: parent
            for parent in ast.walk(method)
            for child in ast.iter_child_nodes(parent)
        }
        self.uses: dict[str, list[ast.Name]] = {}
        for node in self.parents:
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                self.uses.setdefault(node.id, []).append(node)

    def span(
        self, node: ast.expr | ast.stmt, last: ast.stmt | None = None
    ) -> tuple[int, int]:
        end: ast.expr | ast.stmt = last or node
        assert end.end_lineno is not None and end.end_col_offset is not None
        return self.lines[node.lineno - 1] + node.col_offset, self.lines[
            end.end_lineno - 1
        ] + end.end_col_offset

    def record(
        self,
        node: ast.expr | ast.stmt,
        kind: str,
        decision: plans.Decision | str,
        *,
        last: ast.stmt | None = None,
        **facts: Any,
    ) -> dict[str, Any]:
        start, end = self.span(node, last)
        record: dict[str, Any] = {
            "scope": self.scope,
            "kind": kind,
            "line": node.lineno,
            "column": node.col_offset,
            "span": [start, end],
            "expression_sha256": hashlib.sha256(self.code[start:end]).hexdigest(),
            "status": "skipped",
            "reason": decision if isinstance(decision, str) else decision.reason,
            **facts,
        }
        if not isinstance(decision, str):
            record["costs"] = decision.costs
        self.records.append(record)
        return record

    def conditional(
        self,
        node: ast.expr,
        record: dict[str, Any],
        expression: str,
        predicate: str,
    ) -> None:
        self.alternatives(node, record, [(predicate, expression)])

    def alternatives(
        self,
        node: ast.expr,
        record: dict[str, Any],
        variants: list[tuple[str, str]],
    ) -> None:
        span: tuple[int, int] = self.span(node)
        original: str = self.code[slice(*span)].decode()
        line: str = self.code[self.lines[node.lineno - 1] : span[0]].decode()
        indent: str = line[: len(line) - len(line.lstrip())]
        indentation: str = "\t" if indent.endswith("\t") else "    "
        inner: str = self.newline + indent + indentation
        if node in self.suites:
            if line.strip() or ";" in original:
                record["reason"] = "inline suite retained"
                return
            text: str = (
                "".join(
                    f"if {guard}:{inner}return {code}{self.newline}{indent}"
                    for guard, code in variants
                )
                + original
            )
        else:
            cases: str = "".join(
                f"{inner}{code}{inner}if {guard}{inner}else "
                for guard, code in variants
            )
            text = f"({cases}({original}){self.newline}{indent})"
        self.edits.append(_Edit(span, text, record))

    def member(self, attr: str) -> str:
        return f"{self.prefix}member({self.owner}, {attr!r})"

    def chain(self, node: ast.expr) -> None:
        product: patterns.Product = patterns.Product()
        product.visit(node)
        if len(product.leaves) < 3:
            return
        variants: list[tuple[str, str]] = []
        site: dict[str, Any] | None = None
        ordered: list[str] = [ast.unparse(leaf) for leaf in product.leaves]
        from proofline.compiler.specialization.planning import Profile, profile_at

        example: tuple[int, ...] = self.shapes.get(self.primary, ())
        profile: Profile = profile_at(
            self.profile, example, node.lineno, node.col_offset
        )
        shapes: list[tuple[int, ...] | None] = []
        guards: list[str] = []
        for leaf in product.leaves:
            attr: str = patterns.member(leaf, self.owner)
            key: str = patterns.name(leaf)
            guards.append(self.member(attr) if attr else key)
            shapes.append(
                _shape(_pl_member(self.model, attr))
                if attr
                else None
                if key and key == self.primary
                else self.shapes.get(key, ())
            )
        samples: list[tuple[tuple[int, ...], float]] = [
            (row.shape, row.weight) for row in profile.shapes
        ]
        if self.profile is None and not samples:
            samples.append((example, 1.0))
        choices: list[tuple[tuple[int, ...], plans.Decision]] = plans.matrix_chains(
            shapes,
            product.original(),
            samples,
            max_variants=profile.max_variants,
            semantics=self.semantics,
            rewrite_policy=self.policy,
        )
        if not choices:
            self.record(node, "matrix_chain", "empty specialization profile")
        for sample_shape, decision in choices:
            dimensions: list[tuple[int, ...]] = [
                sample_shape if shape is None else shape for shape in shapes
            ]
            if decision.apply and site is not None:
                site["additional_variants"].append(
                    {
                        "shapes": dimensions,
                        "steps": decision.steps,
                        "costs": decision.costs,
                    }
                )
            else:
                record: dict[str, Any] = self.record(
                    node,
                    "matrix_chain",
                    decision,
                    shapes=dimensions,
                    steps=decision.steps,
                    guard="dense floating-point matrices matching planned shapes, dtype and device",
                    additional_variants=[],
                )
                if decision.apply:
                    site = record
            if decision.apply:
                operands: list[str] = ordered.copy()
                for i, j in decision.steps:
                    operands.append(f"({operands[i]} @ {operands[j]})")
                predicate: str = (
                    f"{self.prefix}chain({tuple(dimensions)!r}, {', '.join(guards)})"
                )
                if "torch" in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}:
                    predicate = f"torch is {self.prefix}torch and {predicate}"
                variants.append((predicate, operands[-1][1:-1]))
        if site is not None:
            self.alternatives(node, site, variants)

    def expression(self, node: ast.expr) -> None:
        args: tuple[str, str, str] | None = patterns.attention(node)
        decision: plans.Decision
        record: dict[str, Any]
        if args:
            decision = plans.sdpa(semantics=self.semantics, rewrite_policy=self.policy)
            record = self.record(node, "manual_sdpa", decision)
            if decision.apply:
                inputs: str = ", ".join(args)
                self.conditional(
                    node,
                    record,
                    f"{self.prefix}torch.nn.functional.scaled_dot_product_attention({inputs}, dropout_p=0.0)",
                    f"torch is {self.prefix}torch and math is {self.prefix}math and {self.prefix}attention_domain({inputs})",
                )
            return
        if patterns.matmul(node):
            self.chain(node)
            return
        reuse: patterns.Reuse | None = patterns.repeated_call(
            node, self.prefix + "value"
        )
        if reuse:
            if self.mode == "training":
                self.record(
                    node,
                    "cse",
                    "training mode omits inference-only CSE guard",
                    expression=reuse.expression,
                )
                return
            decision = plans.cse(
                pure=reuse.operations.isdisjoint(
                    resolve_rewrite_policy(self.policy).impure
                ),
                observable=False,
                crosses_effect=False,
                rewrite_policy=self.policy,
            )
            record = self.record(node, "cse", decision, expression=reuse.expression)
            if decision.apply:
                self.conditional(
                    node,
                    record,
                    f"(lambda {self.prefix}value: {reuse.reduced})({reuse.expression})",
                    (f"torch is {self.prefix}torch and " if reuse.uses_torch else "")
                    + f"{self.prefix}cse_input({reuse.operand})",
                )
            return
        ce: patterns.ChunkedCE | None = patterns.cross_entropy_linear(node, self.owner)
        if ce is not None:
            self.chunked_ce(node, ce)
            return
        outer: tuple[str, ast.expr] | None = patterns.one_input(node, self.owner)
        if outer and isinstance(
            _pl_member(self.model, outer[0]), nn.modules.batchnorm._BatchNorm
        ):
            inner: tuple[str, ast.expr] | None = patterns.one_input(
                outer[1], self.owner
            )
            if (
                inner
                and patterns.name(inner[1])
                and type(_pl_member(self.model, inner[0]))
                in {
                    nn.Linear,
                    nn.Conv1d,
                    nn.Conv2d,
                    nn.Conv3d,
                }
            ):
                x: str = patterns.name(inner[1])
                decision = plans.batch_norm(
                    semantics=self.semantics,
                    mode=self.mode,
                    rewrite_policy=self.policy,
                )
                record = self.record(
                    node,
                    "eval_batch_norm",
                    decision,
                    state="fold live parameters at call",
                )
                if decision.apply:
                    self.conditional(
                        node,
                        record,
                        f"{self.prefix}fold({x}, {self.owner}.{inner[0]}, {self.owner}.{outer[0]})",
                        f"{self.prefix}can_fold({x}, {self.member(inner[0])}, {self.member(outer[0])})",
                    )

    def chunked_ce(
        self,
        first: ast.expr | ast.stmt,
        ce: patterns.ChunkedCE,
        *,
        last: ast.stmt | None = None,
        return_stmt: bool = False,
        assign_target: str = "",
    ) -> None:
        is_module: bool = ce.linear_kind == "module"
        obj: object = _pl_member(self.model, ce.head_member)
        if is_module:
            if type(obj) is not nn.Linear:
                return
            weight = obj.weight
        else:
            if not isinstance(obj, torch.Tensor) or obj.ndim != 2:
                return
            weight = obj
        vocab: int = int(weight.shape[0])
        if ce.vocab_literal is not None and ce.vocab_literal != vocab:
            self.record(
                first,
                "chunked_linear_ce",
                "reshape target width does not match linear output vocab size",
                last=last,
                vocab=vocab,
            )
            return
        x_shape: tuple[int, ...] = self.shapes.get(ce.x_name, ())
        tokens: int = math.prod(x_shape[:-1]) if len(x_shape) >= 2 else 0
        logits_bytes: int = tokens * vocab * 4
        if self.mode != "training":
            self.record(
                first,
                "chunked_linear_ce",
                "chunked linear cross-entropy targets training activation memory",
                last=last,
                vocab=vocab,
            )
            return
        if self.semantics == "exact":
            self.record(
                first,
                "chunked_linear_ce",
                "chunked accumulation changes reduction order under exact semantics",
                last=last,
                vocab=vocab,
            )
            return
        if vocab < 4096 and logits_bytes < 32 * 1024 * 1024:
            self.record(
                first,
                "chunked_linear_ce",
                "logits buffer is below the chunking memory threshold",
                last=last,
                vocab=vocab,
                logits_bytes=logits_bytes,
            )
            return
        chunk_size: int = max(256, min(2048, (32 * 1024 * 1024) // max(vocab * 4, 1)))
        chunk_bytes: int = min(tokens or chunk_size, chunk_size) * vocab * 4
        record: dict[str, Any] = self.record(
            first,
            "chunked_linear_ce",
            "chunked linear + cross-entropy avoids materializing the full (N, V) logits buffer",
            last=last,
            vocab=vocab,
            chunk_size=chunk_size,
            logits_bytes_before=logits_bytes,
            logits_bytes_after=chunk_bytes,
            head=ce.head_member,
        )
        checks: list[str] = [
            f"{ce.ce_func} is {self.prefix}torch.nn.functional.cross_entropy"
        ]
        if not is_module:
            checks.append(
                f"{ce.linear_func} is {self.prefix}torch.nn.functional.linear"
            )
        require_2d: bool = not ce.flattened_2d
        checks.append(
            f"{self.prefix}can_chunk_ce({ce.x_name}, {self.member(ce.head_member)}, "
            f"{ce.target_name}, {is_module!r}, {require_2d!r}, {ce.target_flattened!r}, {ce.target_used_view!r})"
        )
        if ce.vocab_literal is not None:
            w_expr = (
                f"{self.owner}.{ce.head_member}.out_features"
                if is_module
                else f"{self.owner}.{ce.head_member}.shape[0]"
            )
            checks.append(f"{w_expr} == {ce.vocab_literal!r}")
        guard: str = " and ".join(checks)
        call: str = (
            f"{self.prefix}chunked_ce({ce.x_name}, {self.owner}.{ce.head_member}, "
            f"{ce.target_name}, {is_module!r}, {ce.ignore_index!r}, {ce.reduction!r}, {chunk_size!r})"
        )
        if isinstance(first, ast.expr):
            self.conditional(first, record, call, guard)
            return
        span: tuple[int, int] = self.span(first, last)
        indent: str = self.code[self.lines[first.lineno - 1] : span[0]].decode()
        assert last and last.end_lineno
        suffix: bytes = self.code[span[1] : self.lines[last.end_lineno]].lstrip()
        if (
            indent.strip()
            or suffix.startswith(b";")
            or b";" in self.code[span[0] : span[1]]
        ):
            record["reason"] = "inline suite retained"
            return
        nl: str = self.newline
        original: str = self.code[slice(*span)].decode()
        unit: str = "\t" if indent.endswith("\t") else "    "
        fallback: str = textwrap.indent(indent + original, unit)
        head_stmt: str = (
            f"return {call}" if return_stmt else f"{assign_target} = {call}"
        )
        text: str = (
            f"if {guard}:{nl}{indent}{unit}{head_stmt}{nl}{indent}else:{nl}{fallback}"
        )
        self.edits.append(_Edit(span, text, record))

    def projection(self, node: ast.expr) -> _Projection | None:
        call: tuple[str, ast.expr] | None = patterns.one_input(node, self.owner)
        if call is None:
            return None
        x: str = patterns.name(call[1])
        if not x:
            return None
        layer: object = _pl_member(self.model, call[0])
        if type(layer) is nn.Linear:
            return _Projection(call[0], x, layer)
        return None

    def pack(
        self,
        first: ast.expr | ast.stmt,
        projections: list[_Projection],
        targets: list[str],
        last: ast.stmt | None = None,
    ) -> None:
        x: str = projections[0].operand
        layers: list[str] = [p.member for p in projections]
        modules: list[nn.Linear] = [p.layer for p in projections]
        widths: tuple[int, ...] = tuple(layer.out_features for layer in modules)
        source_shape: tuple[int, ...] = self.shapes.get(x, ())
        if (
            not source_shape
            or source_shape[-1] != modules[0].in_features
            or any(layer.in_features != source_shape[-1] for layer in modules)
        ):
            self.record(
                first, "shared_input", "requires a known shared input shape", last=last
            )
            return
        copies: bool = (
            self.captures_locals
            or not targets
            or not _safe_split(set(targets), self.uses, self.parents)
        )
        decision: plans.Decision = plans.projections(
            widths,
            modules[0].in_features,
            math.prod(source_shape[:-1]),
            modules[0].weight.element_size(),
            semantics=self.semantics,
            mode=self.mode,
            target=self.target,
            dtype=self.dtype,
            has_bias=any(layer.bias is not None for layer in modules),
            copy_outputs=copies,
            pack_each_call=True,
            rewrite_policy=self.policy,
        )
        record: dict[str, Any] = self.record(
            first,
            "shared_input",
            decision,
            last=last,
            layers=layers,
            split_widths=widths,
            input_shape=source_shape,
            copy_outputs=copies,
            state="differentiable packing from the original parameters on each call",
        )
        if not decision.apply:
            return
        guard: str = f"{self.prefix}can_pack({x}, {source_shape!r}, {widths!r}, {', '.join(map(self.member, layers))})"
        if copies:
            if self.mode == "training":
                record["reason"] = (
                    "independent gradient participation requires the original projections"
                )
                return
            guard = f"not {self.prefix}torch.is_grad_enabled() and {guard}"
        members: str = ", ".join(f"{self.owner}.{key}" for key in layers)
        replacement: str = f"{self.prefix}project({x}, ({members}), {copies!r})"
        if isinstance(first, ast.expr):
            self.conditional(first, record, replacement, guard)
            return
        span: tuple[int, int] = self.span(first, last)
        indent: str = self.code[self.lines[first.lineno - 1] : span[0]].decode()
        assert last and last.end_lineno
        suffix: bytes = self.code[span[1] : self.lines[last.end_lineno]].lstrip()
        if (
            indent.strip()
            or suffix.startswith(b";")
            or b";" in self.code[span[0] : span[1]]
        ):
            record["reason"] = "inline suite retained"
            return
        nl: str = self.newline
        original: str = self.code[slice(*span)].decode()
        unit: str = "\t" if indent.endswith("\t") else "    "
        fallback: str = textwrap.indent(indent + original, unit)
        text: str = f"if {guard}:{nl}{indent}{unit}{', '.join(targets)} = {replacement}{nl}{indent}else:{nl}{fallback}"
        self.edits.append(_Edit(span, text, record))

    def block(self, body: list[ast.stmt]) -> None:
        inlined_ce_lines: tuple[int, int] | None = None
        if not self.captures_locals:
            expanded: ast.expr | None = patterns.inline_return(body, self.uses)
            if expanded is not None:
                before_records: int = len(self.records)
                self.suites.add(expanded)
                self.expression(expanded)
                if any(
                    r["kind"] == "chunked_linear_ce"
                    for r in self.records[before_records:]
                ):
                    assert expanded.end_lineno is not None
                    inlined_ce_lines = (expanded.lineno, expanded.end_lineno)
        group: list[tuple[ast.Assign, _Projection, str]] = []

        def flush() -> None:
            if len(group) > 1:
                self.pack(
                    group[0][0],
                    [item[1] for item in group],
                    [item[2] for item in group],
                    group[-1][0],
                )
            group.clear()

        for idx, statement in enumerate(body):
            if (
                not isinstance(statement, (ast.Return, ast.Assign, ast.AnnAssign))
                or statement.value is None
            ):
                flush()
                continue
            value: ast.expr = statement.value
            # Detect adjacent 2-statement LM head + CE where logits is dead after CE:
            #   logits = self.lm_head(x)
            #   return/loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if (
                not self.captures_locals
                and idx + 1 < len(body)
                and isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and not (
                    inlined_ce_lines is not None
                    and inlined_ce_lines[0] <= statement.lineno
                    and (body[idx + 1].end_lineno or 0) <= inlined_ce_lines[1]
                )
            ):
                logits_var: str = patterns.name(statement.targets[0])
                proj_info = (
                    patterns.linear_projection(value, self.owner)
                    if logits_var
                    else None
                )
                nxt = body[idx + 1]
                if (
                    proj_info is not None
                    and isinstance(nxt, (ast.Return, ast.Assign))
                    and nxt.value is not None
                ):
                    ce_pair = patterns.cross_entropy_linear(
                        nxt.value, self.owner, logits_alias=(logits_var, proj_info)
                    )
                    if ce_pair is not None and not any(
                        use.lineno < statement.lineno or use.lineno > nxt.lineno
                        for use in self.uses.get(logits_var, ())
                    ):
                        if isinstance(nxt, ast.Return):
                            self.chunked_ce(
                                statement, ce_pair, last=nxt, return_stmt=True
                            )
                        elif len(nxt.targets) == 1 and patterns.name(nxt.targets[0]):
                            self.chunked_ce(
                                statement,
                                ce_pair,
                                last=nxt,
                                assign_target=patterns.name(nxt.targets[0]),
                            )
            self.expression(value)
            if isinstance(value, ast.Tuple) and len(value.elts) >= 2:
                parts: list[_Projection] = [
                    p for expr in value.elts if (p := self.projection(expr))
                ]
                if (
                    len(parts) == len(value.elts)
                    and len({p.operand for p in parts}) == 1
                ):
                    self.pack(value, parts, [])
            projection: _Projection | None = self.projection(value)
            if not (
                projection
                and isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
            ):
                flush()
                continue
            x: str = projection.operand
            dest: str = patterns.name(statement.targets[0])
            if not dest or dest in {x, self.owner}:
                flush()
                continue
            if group and (
                x != group[0][1].operand or any(dest == old[2] for old in group)
            ):
                flush()
            group.append((statement, projection, dest))
        flush()

    def render(self, insert: int) -> RewriteResult:
        data: bytes = self.code
        if self.edits:
            chosen: set[int] = set(
                plans.select_edits([edit.span for edit in self.edits])
            )
            selected: list[_Edit] = []
            for index, edit in enumerate(self.edits):
                if index in chosen:
                    selected.append(edit)
                    edit.record["status"] = "applied"
                else:
                    edit.record["reason"] = "overlapping source rewrite selected"
            for edit in sorted(selected, key=lambda e: e.span, reverse=True):
                start, end = edit.span
                data = data[:start] + edit.text.encode() + data[end:]
            if selected:
                helpers: str = _helpers(
                    "\n".join(edit.text for edit in selected), self.prefix
                )
                data = (
                    data[:insert]
                    + helpers.replace("\n", self.newline).encode()
                    + data[insert:]
                )
        return RewriteResult(data.decode(), {}, self.records)


def rewrite_source(
    source: str,
    class_name: str,
    model: nn.Module,
    examples: tuple[Any, ...],
    *,
    target: str | GPU,
    dtype: str,
    mode: str,
    semantics: str,
    rewrite_policy: str | None,
    profile: Mapping[str, Any] | None,
) -> RewriteResult:
    """Select a uniquely anchored class and keep edits inside its forward method."""
    module: ast.Module = ast.parse(source)
    methods: list[ast.FunctionDef] = forwards(module).get(class_name, [])
    if len(methods) != 1:
        return RewriteResult(
            source,
            {},
            [
                {
                    "kind": "scope",
                    "line": 1,
                    "status": "skipped",
                    "reason": "requires a unique class and forward method",
                }
            ],
        )
    method: ast.FunctionDef = methods[0]
    params: list[ast.arg] = _parameters(method)
    if not params or any(
        patterns.name(item) in {"staticmethod", "classmethod"}
        for item in method.decorator_list
    ):
        return RewriteResult(source, {}, [])
    shapes: dict[str, tuple[int, ...]] = {
        arg.arg: _shape(tensor) for arg, tensor in zip(params[1:], examples)
    }
    editor: _Editor = _Editor(
        source,
        f"{class_name}.forward",
        method,
        model,
        shapes,
        target=target,
        dtype=dtype,
        mode=mode,
        semantics=semantics,
        policy=rewrite_policy,
        profile=profile,
    )
    for suite in _blocks(method):
        editor.block(suite)
    outer: ast.stmt = next(
        statement for statement in module.body if method in ast.walk(statement)
    )
    decorators: list[ast.expr] = getattr(outer, "decorator_list", [])
    line: int = min([outer.lineno, *(item.lineno for item in decorators)])
    return editor.render(editor.lines[line - 1])
