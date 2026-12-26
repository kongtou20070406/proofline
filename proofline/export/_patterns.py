"""Map unambiguous Python expressions to typed compiler facts, never executing user code."""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import TypeAlias

Expression: TypeAlias = ast.expr


def name(node: Expression) -> str:
    return node.id if isinstance(node, ast.Name) else ""


def member(node: Expression, owner: str) -> str:
    return (
        node.attr
        if isinstance(node, ast.Attribute) and name(node.value) == owner
        else ""
    )


def one_input(node: Expression, owner: str) -> tuple[str, Expression] | None:
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        attr: str = member(node.func, owner)
        if attr:
            return attr, node.args[0]
    return None


def matmul(node: Expression) -> tuple[Expression, Expression] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
        return node.left, node.right
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
    ) and node.func.attr in {"matmul", "mm"}:
        if len(node.args) == 1 and name(node.func.value) != "torch":
            return node.func.value, node.args[0]
        if len(node.args) == 2 and name(node.func.value) == "torch":
            return node.args[0], node.args[1]
    return None


@dataclass
class Product:
    leaves: list[Expression] = field(default_factory=list)
    steps: list[tuple[int, int]] = field(default_factory=list)

    def visit(self, node: Expression) -> int:
        pair: tuple[Expression, Expression] | None = matmul(node)
        if pair is None:
            self.leaves.append(node)
            return len(self.leaves) - 1
        left: int = self.visit(pair[0])
        right: int = self.visit(pair[1])
        self.steps.append((left, right))
        return -len(self.steps)

    def original(self) -> tuple[tuple[int, int], ...]:
        def slot(index: int) -> int:
            return index if index >= 0 else len(self.leaves) - 1 - index

        return tuple((slot(i), slot(j)) for i, j in self.steps)


_PURE: frozenset[str] = frozenset(
    {"sin", "cos", "relu", "tanh", "exp", "square", "sigmoid", "abs"}
)


@dataclass(frozen=True)
class Reuse:
    operand: str
    expression: str
    reduced: str
    operations: frozenset[str]
    uses_torch: bool


def repeated_call(node: Expression, replacement: str) -> Reuse | None:
    """Only reuse ephemeral results consumed by arithmetic, never two observable outputs."""
    if not isinstance(node, ast.BinOp):
        return None
    calls: dict[str, int] = {}
    operations: set[str] = set()
    uses_torch: bool = False
    operand: str = ""

    def pure(expression: Expression) -> bool:
        nonlocal operand, uses_torch
        if isinstance(expression, ast.Constant):
            return isinstance(expression.value, (int, float))
        if isinstance(expression, ast.BinOp) and isinstance(
            expression.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            return pure(expression.left) and pure(expression.right)
        if isinstance(expression, ast.Call) and not expression.keywords:
            arg: str = ""
            if len(expression.args) == 1 and member(expression.func, "torch") in _PURE:
                arg = name(expression.args[0])
                uses_torch = True
            elif (
                isinstance(expression.func, ast.Attribute)
                and not expression.args
                and expression.func.attr in _PURE
            ):
                arg = name(expression.func.value)
            if arg and (not operand or arg == operand):
                assert isinstance(expression.func, ast.Attribute)
                operations.add(expression.func.attr)
                operand = arg
                call: str = ast.unparse(expression)
                calls[call] = calls.get(call, 0) + 1
                return True
        return False

    if not pure(node):
        return None
    duplicate: str | None = next(
        (call for call, count in calls.items() if count > 1), None
    )
    if duplicate is None:
        return None

    # The grammar above admits only literal arithmetic and pure calls over
    # one name. Substitute the repeated call as a node, not a string prefix.
    class Substitute(ast.NodeTransformer):
        def visit_Call(self, call: ast.Call) -> ast.expr:
            if ast.unparse(call) == duplicate:
                return ast.Name(replacement, ast.Load())
            return call

    reduced: ast.AST = Substitute().visit(copy.deepcopy(node))
    return Reuse(
        operand, duplicate, ast.unparse(reduced), frozenset(operations), uses_torch
    )


def _negative(node: Expression, value: int) -> bool:
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and node.operand.value == value
    )


def attention(node: Expression) -> tuple[str, str, str] | None:
    """Recognize unmasked softmax(Q @ K.transpose / sqrt(head_dim)) @ V."""
    pair: tuple[Expression, Expression] | None = matmul(node)
    if pair is None or not isinstance(pair[0], ast.Call):
        return None
    softmax: ast.Call = pair[0]
    if member(softmax.func, "torch") != "softmax":
        return None
    if (
        len(softmax.args) == 1
        and len(softmax.keywords) == 1
        and softmax.keywords[0].arg == "dim"
    ):
        dim: Expression = softmax.keywords[0].value
    elif len(softmax.args) == 2 and not softmax.keywords:
        dim = softmax.args[1]
    else:
        return None
    logits: Expression = softmax.args[0]
    if not (
        _negative(dim, 1)
        and isinstance(logits, ast.BinOp)
        and isinstance(logits.op, ast.Div)
    ):
        return None
    scale: tuple[str, Expression] | None = one_input(logits.right, "math")
    product: tuple[Expression, Expression] | None = matmul(logits.left)
    if scale is None or scale[0] != "sqrt" or product is None:
        return None
    q: str = name(product[0])
    k_t: Expression = product[1]
    if not (
        q
        and isinstance(k_t, ast.Call)
        and isinstance(k_t.func, ast.Attribute)
        and k_t.func.attr == "transpose"
        and len(k_t.args) == 2
        and not k_t.keywords
        and _negative(k_t.args[0], 2)
        and _negative(k_t.args[1], 1)
        and ast.unparse(scale[1]) in {f"{q}.shape[-1]", f"{q}.size(-1)"}
    ):
        return None
    k: str = name(k_t.func.value)
    v: str = name(pair[1])
    return (q, k, v) if k and v else None


def inline_return(
    body: list[ast.stmt], uses: dict[str, list[ast.Name]]
) -> ast.expr | None:
    """Recover a pattern across a suffix of single-use local assignments.

    The expanded tree is only *matched*. Code generation always keeps the
    original statements as the fallback; normal effect checks still apply.
    """
    if len(body) < 2 or not isinstance(body[-1], ast.Return):
        return None
    value: ast.expr | None = body[-1].value
    if not isinstance(value, (ast.BinOp, ast.Call)):
        return None
    expanded: ast.expr = copy.deepcopy(value)
    first: ast.Assign | None = None

    class Inline(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(assignment.value) if node.id == key else node

    for statement in reversed(body[:-1]):
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            break
        assignment: ast.Assign = statement
        key: str = name(assignment.targets[0])
        if not key or not isinstance(assignment.value, (ast.Call, ast.BinOp)):
            break
        if (
            sum(isinstance(n, ast.Name) and n.id == key for n in ast.walk(expanded))
            != 1
        ):
            break
        if any(
            use.lineno < statement.lineno or use.lineno > body[-1].lineno
            for use in uses.get(key, ())
        ):
            return None
        expanded = Inline().visit(expanded)
        first = assignment
    if first is None:
        return None
    expanded.lineno, expanded.col_offset = first.lineno, first.col_offset
    expanded.end_lineno, expanded.end_col_offset = (
        body[-1].end_lineno,
        body[-1].end_col_offset,
    )
    return expanded


@dataclass(frozen=True)
class ChunkedCE:
    ce_func: str
    linear_kind: str  # "module" or "functional"
    linear_func: str
    head_member: str
    x_name: str
    target_name: str
    ignore_index: int
    reduction: str
    flattened_2d: bool
    vocab_literal: int | None
    target_flattened: bool
    target_used_view: bool = False


def _vocab_dim_kind(
    dim_expr: Expression,
    logits_var: str | None,
    owner: str,
    head_member: str,
    linear_kind: str,
) -> tuple[bool, int | None]:
    """Verify `.reshape(-1, dim_expr)` provably equals vocab V with zero side effects."""
    if isinstance(dim_expr, ast.Constant) and type(dim_expr.value) is int and dim_expr.value > 0:
        return True, dim_expr.value
    if logits_var:
        # logits.shape[-1]
        if (
            isinstance(dim_expr, ast.Subscript)
            and isinstance(dim_expr.value, ast.Attribute)
            and name(dim_expr.value.value) == logits_var
            and dim_expr.value.attr == "shape"
            and _negative(dim_expr.slice, 1)
        ):
            return True, None
        # logits.size(-1)
        if (
            isinstance(dim_expr, ast.Call)
            and not dim_expr.keywords
            and len(dim_expr.args) == 1
            and isinstance(dim_expr.func, ast.Attribute)
            and name(dim_expr.func.value) == logits_var
            and dim_expr.func.attr == "size"
            and _negative(dim_expr.args[0], 1)
        ):
            return True, None
    # self.<head>.out_features
    if (
        linear_kind == "module"
        and isinstance(dim_expr, ast.Attribute)
        and dim_expr.attr == "out_features"
        and member(dim_expr.value, owner) == head_member
    ):
        return True, None
    # self.<weight>.shape[0]
    if (
        linear_kind == "functional"
        and isinstance(dim_expr, ast.Subscript)
        and isinstance(dim_expr.value, ast.Attribute)
        and dim_expr.value.attr == "shape"
        and member(dim_expr.value.value, owner) == head_member
        and isinstance(dim_expr.slice, ast.Constant)
        and dim_expr.slice.value == 0
    ):
        return True, None
    return False, None


def _unwrap_flatten_2d(node: Expression) -> tuple[Expression, bool, Expression | None]:
    """Strip `.reshape(-1, dim)` / `.view(-1, dim)` / `.flatten(0, -2)` and return `(inner, flattened, dim_expr)`."""
    if not isinstance(node, ast.Call) or node.keywords:
        return node, False, None
    if not isinstance(node.func, ast.Attribute):
        return node, False, None
    attr: str = node.func.attr
    if attr in {"reshape", "view"} and len(node.args) == 2 and _negative(node.args[0], 1):
        return node.func.value, True, node.args[1]
    if (
        attr == "flatten"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == 0
        and _negative(node.args[1], 2)
    ):
        return node.func.value, True, None
    return node, False, None


def _unwrap_flatten_1d(node: Expression) -> tuple[Expression, bool, bool]:
    """Strip `.reshape(-1)` / `.view(-1)` / `.flatten()` around integer targets -> `(inner, flattened, used_view)`."""
    if not isinstance(node, ast.Call) or node.keywords:
        return node, False, False
    if not isinstance(node.func, ast.Attribute):
        return node, False, False
    attr: str = node.func.attr
    if attr in {"reshape", "view"} and len(node.args) == 1 and _negative(node.args[0], 1):
        return node.func.value, True, (attr == "view")
    if attr == "flatten" and not node.args:
        return node.func.value, True, False
    return node, False, False


def linear_projection(node: Expression, owner: str) -> tuple[str, str, str, str] | None:
    """Match self.<linear>(x) or F.linear(x, self.<weight>) -> (kind, func, attr, x_name)."""
    direct: tuple[str, Expression] | None = one_input(node, owner)
    if direct is not None:
        x_name: str = name(direct[1])
        if x_name:
            return ("module", "", direct[0], x_name)
    if (
        isinstance(node, ast.Call)
        and not node.keywords
        and len(node.args) == 2
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "linear"
    ):
        func_str: str = ast.unparse(node.func)
        if func_str in {
            "F.linear",
            "torch.nn.functional.linear",
            "nn.functional.linear",
        }:
            x_name = name(node.args[0])
            weight_attr: str = member(node.args[1], owner)
            if x_name and weight_attr:
                return ("functional", func_str, weight_attr, x_name)
    return None


def cross_entropy_linear(
    node: Expression,
    owner: str,
    *,
    logits_alias: tuple[str, tuple[str, str, str, str]] | None = None,
) -> ChunkedCE | None:
    """Recognize F.cross_entropy(self.lm_head(x)[.reshape(-1, V)], targets[.reshape(-1)])."""
    if not isinstance(node, ast.Call) or len(node.args) != 2:
        return None
    if not isinstance(node.func, ast.Attribute) or node.func.attr != "cross_entropy":
        return None
    ce_func: str = ast.unparse(node.func)
    if ce_func not in {
        "F.cross_entropy",
        "torch.nn.functional.cross_entropy",
        "nn.functional.cross_entropy",
    }:
        return None
    ignore_index: int = -100
    reduction: str = "mean"
    for kw in node.keywords:
        if kw.arg == "ignore_index":
            if (
                isinstance(kw.value, ast.Constant)
                and type(kw.value.value) is int
            ):
                ignore_index = kw.value.value
            elif (
                isinstance(kw.value, ast.UnaryOp)
                and isinstance(kw.value.op, ast.USub)
                and isinstance(kw.value.operand, ast.Constant)
                and type(kw.value.operand.value) is int
            ):
                ignore_index = -kw.value.operand.value
            else:
                return None
        elif kw.arg == "reduction":
            if isinstance(kw.value, ast.Constant) and kw.value.value in {"mean", "sum"}:
                reduction = str(kw.value.value)
            else:
                return None
        else:
            return None
    logits_base, flattened_2d, dim_expr = _unwrap_flatten_2d(node.args[0])
    target_base, target_flattened, target_used_view = _unwrap_flatten_1d(node.args[1])
    target_name: str = name(target_base)
    if not target_name:
        return None
    alias_name: str | None = None
    if logits_alias is not None:
        # Two-statement match MUST prove CE consumes the aliased logits variable
        # (never swallow an unrelated preceding statement like `x = self.norm(x)`!).
        if name(logits_base) != logits_alias[0] or target_name == logits_alias[0]:
            return None
        alias_name = logits_alias[0]
        proj: tuple[str, str, str, str] | None = logits_alias[1]
    else:
        proj = linear_projection(logits_base, owner)
    if proj is None:
        return None
    kind, linear_func, head_member, x_name = proj
    vocab_literal: int | None = None
    if dim_expr is not None:
        ok, vocab_literal = _vocab_dim_kind(
            dim_expr, alias_name, owner, head_member, kind
        )
        if not ok:
            return None
    return ChunkedCE(
        ce_func=ce_func,
        linear_kind=kind,
        linear_func=linear_func,
        head_member=head_member,
        x_name=x_name,
        target_name=target_name,
        ignore_index=ignore_index,
        reduction=reduction,
        flattened_2d=flattened_2d,
        vocab_literal=vocab_literal,
        target_flattened=target_flattened,
        target_used_view=target_used_view,
    )
