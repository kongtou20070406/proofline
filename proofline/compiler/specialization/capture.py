"""Recover branch-local tensor expressions without executing a Python predicate.

Only the matched expression is replaced. A region never crosses a block or
a call with unknown effects. Source offsets count characters, whereas the AST
records UTF-8 bytes.
"""

from __future__ import annotations

import ast
import copy
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from proofline.host.source import forwards

from .capture_expression import _literal, translate
from .contract import Kernel, Site

if TYPE_CHECKING:
    from torch import nn


_COMPOUND_STMTS: tuple[type[ast.stmt], ...] = tuple(
    cls
    for name in (
        "If",
        "For",
        "AsyncFor",
        "While",
        "With",
        "AsyncWith",
        "Try",
        "TryStar",
        "Match",
    )
    if (cls := getattr(ast, name, None)) is not None
)
_MATCH_NAME_NODES: tuple[type[ast.AST], ...] = tuple(
    cls
    for name in ("MatchAs", "MatchStar", "MatchMapping")
    if (cls := getattr(ast, name, None)) is not None
)


def _bound_name(entry: ast.alias) -> str:
    return entry.asname or entry.name.split(".")[0]


def _collect_tainted(node: ast.AST, tainted: set[str]) -> bool:
    """Collect names possibly bound, imported, or deleted outside straight-line imports."""
    star_import: bool = False
    stack: list[ast.AST] = [node]
    while stack:
        current: ast.AST = stack.pop()
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            tainted.add(current.name)
            stack.extend(current.decorator_list)
            if isinstance(current, ast.ClassDef):
                stack.extend(current.bases)
                stack.extend(current.keywords)
            else:
                stack.extend(current.args.defaults)
                stack.extend(d for d in current.args.kw_defaults if d is not None)
            for inner in ast.walk(current):
                if isinstance(inner, ast.Global):
                    tainted.update(inner.names)
            continue
        if isinstance(current, ast.Lambda):
            stack.extend(current.args.defaults)
            stack.extend(d for d in current.args.kw_defaults if d is not None)
            continue
        if isinstance(
            current, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            for inner in ast.walk(current):
                if isinstance(inner, ast.NamedExpr) and isinstance(
                    inner.target, ast.Name
                ):
                    tainted.add(inner.target.id)
                elif isinstance(inner, ast.Name) and inner.id in {
                    "globals",
                    "eval",
                    "exec",
                }:
                    star_import = True
            continue
        if isinstance(current, ast.Import):
            for entry in current.names:
                tainted.add(_bound_name(entry))
            continue
        if isinstance(current, ast.ImportFrom):
            for entry in current.names:
                if entry.name == "*":
                    star_import = True
                else:
                    tainted.add(entry.asname or entry.name)
            continue
        if isinstance(current, ast.Name):
            if isinstance(current.ctx, (ast.Store, ast.Del)):
                tainted.add(current.id)
            elif current.id in {"globals", "eval", "exec"}:
                star_import = True
            continue
        if isinstance(current, ast.ExceptHandler) and current.name:
            tainted.add(current.name)
        elif isinstance(current, ast.Global):
            tainted.update(current.names)
        elif _MATCH_NAME_NODES and isinstance(current, _MATCH_NAME_NODES):
            bound: object = getattr(current, "name", None) or getattr(
                current, "rest", None
            )
            if isinstance(bound, str):
                tainted.add(bound)
        stack.extend(ast.iter_child_nodes(current))
    return star_import


def _imports(module: ast.Module, fn: ast.FunctionDef) -> dict[str, str]:
    imports: dict[str, str] = {}
    tainted: set[str] = set()
    star_tainted: bool = False
    for stmt in module.body:
        if isinstance(stmt, ast.Import):
            for entry in stmt.names:
                name: str = entry.name.split(".")[0]
                key: str = _bound_name(entry)
                imports.pop(key, None)
                if name == "torch":
                    imports[key] = entry.name if entry.asname else name
        elif isinstance(stmt, ast.ImportFrom):
            for entry in stmt.names:
                key = entry.asname or entry.name
                if key == "*":
                    imports.clear()
                else:
                    imports.pop(key, None)
                    if (
                        stmt.module in {"torch", "torch.nn.functional", "torch.nn"}
                        and not stmt.level
                    ):
                        imports[key] = f"{stmt.module}.{entry.name}"
        elif isinstance(
            stmt,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, *_COMPOUND_STMTS),
        ):
            if _collect_tainted(stmt, tainted):
                star_tainted = True
        else:
            if _collect_tainted(stmt, tainted):
                star_tainted = True
    if star_tainted:
        return {}
    for name in tainted:
        imports.pop(name, None)
    for child in ast.walk(fn):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            imports.pop(child.id, None)
        elif isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            imports.pop(child.name, None)
        elif isinstance(child, ast.arg):
            imports.pop(child.arg, None)
        elif isinstance(child, ast.alias):
            imports.pop(_bound_name(child), None)
        elif isinstance(child, (ast.Global, ast.Nonlocal)):
            for declared in child.names:
                imports.pop(declared, None)
    return imports


class _Inline(ast.NodeTransformer):
    """Inline only a unique local read within the immediately following statement."""

    def __init__(self, symbol: str, replacement: ast.expr) -> None:
        self.symbol: str = symbol
        self.replacement: ast.expr = replacement

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self.replacement if node.id == self.symbol else node


class _Capture(ast.NodeVisitor):
    def __init__(
        self,
        source: str,
        fn: ast.FunctionDef,
        names: dict[str, str],
        model: nn.Module | None,
        examples: tuple[Any, ...],
    ) -> None:
        self.source: str = source
        # str.splitlines also splits on formfeeds inside otherwise valid source.
        self.lines: list[str] = [row + "\n" for row in source.split("\n")]
        self.starts: list[int] = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))
        self.model: nn.Module | None = model
        self.names: dict[str, str] = names
        self.sites: list[Site] = []
        self.reads: Counter[str] = Counter(
            v.id
            for v in ast.walk(fn)
            if isinstance(v, ast.Name) and isinstance(v.ctx, (ast.Load, ast.Del))
        )
        self.locals: set[str] = {
            v.id
            for v in ast.walk(fn)
            if isinstance(v, ast.Name) and isinstance(v.ctx, ast.Store)
        }
        self.locals.update(v.arg for v in ast.walk(fn) if isinstance(v, ast.arg))
        self.locals.discard("self")
        self.scope_escaped: bool = any(
            isinstance(v, ast.Name)
            and v.id in {"locals", "eval", "exec", "vars", "dir"}
            for v in ast.walk(fn)
        )
        self.declarations: set[str] = {
            name
            for v in ast.walk(fn)
            if isinstance(v, (ast.Global, ast.Nonlocal))
            for name in v.names
        }

        self.branch_shapes: dict[str, tuple[int, ...]] = {}
        self.samples: dict[str, tuple[int, ...]] = {}
        args: list[ast.arg] = [*fn.args.posonlyargs, *fn.args.args][1:]
        values: tuple[Any, ...] = (
            (examples,) if all(type(v) is int for v in examples) else examples
        )
        for arg, value in zip(args, values, strict=False):
            shape: Any = getattr(value, "shape", value)
            if isinstance(shape, (tuple, list)) and all(
                type(d) is int and d > 0 for d in shape
            ):
                self.samples[arg.arg] = tuple(shape)

    def _branch(self, node: ast.If) -> None:
        test: ast.expr = node.test
        outer: dict[str, tuple[int, ...]] = self.branch_shapes
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and isinstance(test.left, ast.Attribute)
            and test.left.attr == "shape"
            and isinstance(test.left.value, ast.Name)
            and isinstance(test.comparators[0], ast.Tuple)
        ):
            dims: list[ast.expr] = test.comparators[0].elts
            if all(
                isinstance(d, ast.Constant) and type(d.value) is int and d.value > 0
                for d in dims
            ):
                self.branch_shapes = {
                    **outer,
                    test.left.value.id: tuple(
                        d.value
                        for d in dims
                        if isinstance(d, ast.Constant) and type(d.value) is int
                    ),
                }
        elif (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and isinstance(test.left, ast.Subscript)
            and isinstance(test.left.value, ast.Attribute)
            and test.left.value.attr == "shape"
            and isinstance(test.left.value.value, ast.Name)
            and isinstance(test.comparators[0], ast.Constant)
            and type(test.comparators[0].value) is int
            and test.comparators[0].value > 0
        ):
            # A width guard supplies an extra candidate, never proof of a
            # runtime shape. Carry over the remaining *sample* dimensions.
            symbol: str = test.left.value.value.id
            shape: list[int] = list(outer.get(symbol, self.samples.get(symbol, ())))
            axis: float | None = _literal(test.left.slice)
            if (
                axis is not None
                and axis.is_integer()
                and -len(shape) <= axis < len(shape)
            ):
                shape[int(axis)] = test.comparators[0].value
                self.branch_shapes = {**outer, symbol: tuple(shape)}
        self.block(node.body)
        self.branch_shapes = outer
        self.block(node.orelse)

    def _index(self, line: int, column: int) -> int:
        return self.starts[line - 1] + len(
            self.lines[line - 1].encode()[:column].decode()
        )

    def _layout(self, kernel: Kernel) -> Kernel:
        """Publish contiguous broadcast candidates, never a concrete invocation shape."""
        if kernel.family == "gemm" or len(kernel.inputs) < 2:
            return kernel
        operands: tuple[str, ...] = kernel.data_inputs
        # The first argument owns the result layout. A leading learned
        # parameter, e.g. self.scale * h, is a repeated operand instead.
        base: int = next(
            (i for i, name in enumerate(operands) if not name.startswith("self.")), 0
        )
        if base:
            names: list[str] = list(kernel.inputs)
            names[base], names[0] = names[0], names[base]
            remap: dict[int, int] = {0: base, base: 0}
            kernel = replace(
                kernel,
                inputs=tuple(names),
                program=tuple(
                    replace(
                        step,
                        inputs=tuple(remap.get(slot, slot) for slot in step.inputs),
                    )
                    for step in kernel.program
                ),
            )
        primary: tuple[int, ...] | None = self.samples.get(kernel.inputs[0])
        repeated: tuple[int, ...] = tuple(
            i
            for i in range(1, len(operands))
            if kernel.inputs[i].startswith("self.")
            or (primary and self.samples.get(kernel.inputs[i], primary) != primary)
        )
        return replace(kernel, broadcast_inputs=repeated)

    def _match(
        self, expr: ast.expr, span: ast.expr | ast.stmt, prefix: str = ""
    ) -> bool:
        result: tuple[Kernel, str] | None = translate(expr, self.names, self.model)
        if result is None:
            return False
        kernel, guard = result
        kernel = self._layout(kernel)
        if any(
            name not in self.locals and not name.startswith("self.")
            for name in kernel.inputs
        ):
            return False
        assert span.end_lineno is not None and span.end_col_offset is not None
        start: int = self._index(span.lineno, span.col_offset)
        end: int = self._index(span.end_lineno, span.end_col_offset)
        original: str = self.source[start:end]
        if "#" in original:
            return False
        peers: tuple[str, ...] = kernel.data_inputs
        hint: tuple[int, ...] = next(
            (self.branch_shapes[n] for n in peers if n in self.branch_shapes), ()
        )
        # A folded parameter-only subexpression may have a completely
        # different row count from the model input. Record the observed
        # operand shape as a planning hint; runtime still checks actual sizes.
        if not hint:
            first: str = kernel.inputs[0]
            hint = self.samples.get(first, ())
            if self.model is not None and first.startswith("self."):
                import torch

                name: str = first.removeprefix("self.")
                value: torch.Tensor | None = self.model._parameters.get(
                    name, self.model._buffers.get(name)
                )
                if value is not None and not torch.nn.parameter.is_lazy(value):
                    hint = tuple(value.shape)
        self.sites.append(
            Site(
                kernel=kernel,
                start=start,
                end=end,
                line=span.lineno,
                column=start - self.starts[span.lineno - 1],
                reference=ast.unparse(expr) if prefix else original,
                shape_hint=hint,
                replacement_prefix=prefix,
                guard=guard,
            )
        )
        return True

    def _chain(self, block: list[ast.stmt], index: int) -> int:
        first: ast.stmt = block[index]
        if self.scope_escaped or not isinstance(first, ast.Assign):
            return index
        combined: ast.expr = first.value
        span: ast.Assign = copy.copy(first)
        options: list[tuple[int, ast.expr, str]] = []
        # Inline at a single lexical use only. Traversing adjacent assignments
        # keeps arbitrary calls, branches, comments and rebindings as barriers.
        for j in range(index + 1, len(block)):
            prev: ast.stmt = block[j - 1]
            if (
                not isinstance(prev, ast.Assign)
                or len(prev.targets) != 1
                or not isinstance(prev.targets[0], ast.Name)
            ):
                break
            name: str = prev.targets[0].id
            if name in self.declarations or self.reads[name] != 1:
                break
            following: ast.stmt = block[j]
            if isinstance(following, ast.Return) and following.value is not None:
                prefix: str = "return "
            elif (
                isinstance(following, ast.Assign)
                and len(following.targets) == 1
                and isinstance(following.targets[0], ast.Name)
            ):
                prefix = f"{following.targets[0].id} = "
            else:
                break
            assert following.value is not None
            expression: ast.expr = following.value
            use: ast.Name | None = next(
                (
                    v
                    for v in ast.walk(expression)
                    if isinstance(v, ast.Name) and v.id == name
                ),
                None,
            )
            if use is None:
                break
            # A reference thunk must preserve call order too. For example
            # t=x.sin(); return x.cos()+t may be observed by a dispatch mode.
            # Do not move an earlier assignment past another operation.
            if any(
                isinstance(
                    v, (ast.Call, ast.BinOp, ast.UnaryOp, ast.Attribute, ast.Compare)
                )
                and v.end_lineno is not None
                and v.end_col_offset is not None
                and (v.end_lineno, v.end_col_offset) <= (use.lineno, use.col_offset)
                and not (
                    isinstance(v, ast.Attribute)
                    and isinstance(v.value, ast.Name)
                    and v.value.id in self.names
                )
                for v in ast.walk(expression)
            ):
                break
            combined = _Inline(name, combined).visit(copy.deepcopy(expression))
            options.append((j, combined, prefix))
        for end, expr, text in reversed(options):
            span.end_lineno = block[end].end_lineno
            span.end_col_offset = block[end].end_col_offset
            if self._match(expr, span, text):
                return end
        return index

    def block(self, statements: list[ast.stmt]) -> None:
        i: int = 0
        while i < len(statements):
            end: int = self._chain(statements, i) if i + 1 < len(statements) else i
            if end == i:
                self.visit(statements[i])
            i = end + 1

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.If):
            self._branch(node)
            return
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.ClassDef,
                ast.Lambda,
                ast.JoinedStr,
                ast.Assert,
                ast.AnnAssign,
            ),
        ):
            return
        if isinstance(node, (ast.Call, ast.BinOp, ast.UnaryOp)) and self._match(
            node, node
        ):
            return
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                if value and isinstance(value[0], ast.stmt):
                    self.block(value)
                else:
                    for part in value:
                        if isinstance(part, ast.AST):
                            self.visit(part)
            elif isinstance(value, ast.AST):
                self.visit(value)


def capture(
    source: str,
    class_name: str,
    model: nn.Module | None,
    *,
    examples: tuple[Any, ...] = (),
) -> list[Site]:
    """Collect maximal supported regions inside the selected forward method."""
    module: ast.Module = ast.parse(source)
    candidates: list[ast.FunctionDef] = forwards(module).get(class_name, [])
    if len(candidates) != 1:
        return []
    fn: ast.FunctionDef = candidates[0]
    visitor: _Capture = _Capture(source, fn, _imports(module, fn), model, examples)
    visitor.block(fn.body)
    return sorted(visitor.sites, key=lambda site: site.start)
