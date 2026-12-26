"""Translate supported Python and torch operator spellings into tensor SSA."""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING, TypeVar

from .contract import Instruction, Kernel

if TYPE_CHECKING:
    from torch import nn

_Module = TypeVar("_Module", bound="nn.Module")

_BINARY: dict[type[ast.operator], str] = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "div",
}
_COMPARE: dict[type[ast.cmpop], str] = {
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
    ast.Eq: "eq",
    ast.NotEq: "ne",
}
_UNARY: frozenset[str] = frozenset(
    [
        "relu",
        "neg",
        "exp",
        "log",
        "sin",
        "cos",
        "sigmoid",
        "tanh",
        "abs",
        "rsqrt",
        "sqrt",
        "square",
    ]
)
_BINARY_NAMES: frozenset[str] = frozenset(
    {"add", "sub", "mul", "div", "maximum", "minimum"}
)
_INPLACE_ACTIVATIONS: frozenset[str] = frozenset(
    {"relu", "silu", "relu6", "hardswish", "hardsigmoid"}
)
_F: str = "torch.nn.functional."


class _OutsideRegion(Exception):
    """The enclosing expression stays in Python; its operands may still lower."""


def _path(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_path(node.value)}.{node.attr}"
    raise _OutsideRegion


def _literal(node: ast.expr) -> float | None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and (node.value == 0 or 1.40129846e-45 <= abs(node.value) <= 3.402823466e38)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        n: float | None = _literal(node.operand)
        if n is not None:
            return -n if isinstance(node.op, ast.USub) else n
    return None


def _same(x: ast.expr, y: ast.expr) -> bool:
    return ast.dump(x) == ast.dump(y)


def _param(
    args: list[ast.expr], kwargs: dict[str, ast.expr], index: int, name: str
) -> ast.expr:
    if index < len(args):
        if name in kwargs:
            raise _OutsideRegion
        return args[index]
    if name not in kwargs:
        raise _OutsideRegion
    return kwargs[name]


class _Expression:
    def __init__(self, names: dict[str, str], model: nn.Module | None) -> None:
        self.names: dict[str, str] = names
        self.model: nn.Module | None = model
        self.inputs: list[str] = []
        self.code: list[Instruction] = []
        self.guards: list[str] = []
        self.product: tuple[bool, bool] | None = None

    def _call(self, node: ast.expr) -> tuple[str, list[ast.expr], dict[str, ast.expr]]:
        if not isinstance(node, ast.Call) or any(k.arg is None for k in node.keywords):
            raise _OutsideRegion
        kwargs: dict[str, ast.expr] = {k.arg: k.value for k in node.keywords if k.arg}
        try:
            path: str = _path(node.func)
        except _OutsideRegion:
            path = ""
        root: str = path.partition(".")[0]
        if root in self.names:
            name: str = self.names[root] + path[len(root) :]
            if name.startswith(_F) and name.removeprefix(_F) in _INPLACE_ACTIVATIONS | {
                "gelu",
                "softmax",
                "linear",
                "rms_norm",
                "tanh",
                "sigmoid",
            }:
                return name.removeprefix(_F), node.args, kwargs
            if name.startswith("torch.") and "." not in name[6:]:
                return name[6:], node.args, kwargs
        if isinstance(node.func, ast.Attribute):
            if (
                path.startswith("self.")
                and path.count(".") == 1
                and self.model is not None
            ):
                return path, node.args, kwargs
            return node.func.attr, [node.func.value, *node.args], kwargs
        raise _OutsideRegion

    def _operand(self, node: ast.expr) -> int:
        path: str = _path(node)
        if "." in path:
            if (
                not path.startswith("self.")
                or path.count(".") != 1
                or self.model is None
            ):
                raise _OutsideRegion
            import torch

            from ._dispatch import _pl_member

            # Dynamic __getattr__, descriptors and shadowed state can return
            # different values on each lookup. Leave those accesses in Python.
            if type(_pl_member(self.model, path[5:])) not in (
                torch.Tensor,
                torch.nn.Parameter,
            ):
                raise _OutsideRegion
        return self._input(path)

    def _input(self, name: str) -> int:
        if self.product is not None:
            raise _OutsideRegion
        if name not in self.inputs:
            self.inputs.append(name)
        # Keep leaves in negative slots until all external inputs are known.
        return -1 - self.inputs.index(name)

    def _append(self, op: str, *slots: int, literal: float | None = None) -> int:
        self.code.append(Instruction(op, slots, literal))
        return len(self.code) - 1

    def _predicate(self, node: ast.expr) -> int:
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and type(node.ops[0]) in _COMPARE
        ):
            return self._append(
                _COMPARE[type(node.ops[0])],
                self._visit(node.left),
                self._visit(node.comparators[0]),
            )
        raise _OutsideRegion

    def _gemm(
        self, a: ast.expr, b: ast.expr, transpose: bool, bias: ast.expr | None = None
    ) -> int:
        if self.inputs or self.product is not None:
            raise _OutsideRegion
        self._operand(a)
        if not transpose and isinstance(b, ast.Attribute) and b.attr == "T":
            b = b.value
            transpose = True
        self._operand(b)
        if bias is not None:
            self._operand(bias)
        if len(self.inputs) != 2 + int(bias is not None):
            raise _OutsideRegion
        self.product = (transpose, bias is not None)
        return -1

    def _module(self, name: str, kind: type[_Module]) -> _Module:
        torch_name: str | None = next(
            (k for k, v in self.names.items() if v == "torch"), None
        )
        if (
            self.model is None
            or self.inputs
            or name.count(".") != 1
            or torch_name is None
        ):
            raise _OutsideRegion
        from ._dispatch import _pl_member

        layer: object = _pl_member(self.model, name[5:])
        if type(layer) is not kind:
            raise _OutsideRegion
        # The same class may have different hooks and submodules by the time
        # an emitted artifact is instantiated. Probe registries, not getattr.
        self.guards.append(
            f"_runtime._pl_plain(_runtime._pl_member(self, {name[5:]!r}), {torch_name}.nn.{kind.__name__})"
        )
        return layer

    def _linear(self, name: str, x: ast.expr) -> int:
        from torch import nn

        layer: nn.Linear = self._module(name, nn.Linear)
        bias: bool = layer.bias is not None
        self.guards.append(f"({name}.bias is {'not ' if bias else ''}None)")
        self._operand(x)
        self._input(f"{name}.weight")
        if bias:
            self._input(f"{name}.bias")
        self.product = (True, bias)
        return -1

    def _visit(self, node: ast.expr) -> int:
        scalar: float | None = _literal(node)
        if scalar is not None:
            return self._append("constant", literal=scalar)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._append("neg", self._visit(node.operand))
        if isinstance(node, ast.BinOp):
            if (
                isinstance(node.op, ast.Add)
                and isinstance(node.left, ast.BinOp)
                and isinstance(node.left.op, ast.MatMult)
                and isinstance(node.right, (ast.Name, ast.Attribute))
            ):
                return self._gemm(node.left.left, node.left.right, False, node.right)
            if isinstance(node.op, ast.MatMult):
                return self._gemm(node.left, node.right, False)
            if isinstance(node.op, ast.Pow) and _literal(node.right) == 2:
                return self._append("square", self._visit(node.left))
            if type(node.op) in _BINARY:
                return self._append(
                    _BINARY[type(node.op)],
                    self._visit(node.left),
                    self._visit(node.right),
                )
            raise _OutsideRegion
        if not isinstance(node, ast.Call):
            return self._operand(node)
        op, args, kw = self._call(node)
        if (
            op in _INPLACE_ACTIVATIONS
            and set(kw) == {"inplace"}
            and isinstance(kw["inplace"], ast.Constant)
            and kw["inplace"].value is False
        ):
            kw.clear()
        if op == "gelu" and set(kw) == {"approximate"}:
            mode: ast.expr = kw.pop("approximate")
            if not isinstance(mode, ast.Constant) or mode.value not in ("none", "tanh"):
                raise _OutsideRegion
            if mode.value == "tanh":
                op = "gelu_tanh"
        if kw:
            raise _OutsideRegion
        if op.startswith("self.") and len(args) == 1:
            return self._linear(op, args[0])
        if op in {"linear", "mm", "matmul"} and (
            len(args) == 2 or (len(args) == 3 and op == "linear")
        ):
            bias: ast.expr | None = args[2] if len(args) == 3 else None
            if isinstance(bias, ast.Constant) and bias.value is None:
                bias = None
            result: int = self._gemm(args[0], args[1], op == "linear", bias)
            # torch.mm, unlike matmul and linear, rejects batch dimensions.
            if op == "mm":
                self.guards.append(f"{self.inputs[0]}.ndim == 2")
            return result
        if (
            op in _UNARY | _INPLACE_ACTIVATIONS | {"gelu", "gelu_tanh"}
            and len(args) == 1
        ):
            return self._append(op, self._visit(args[0]))
        if op in _BINARY_NAMES and len(args) == 2:
            if op in {"maximum", "minimum"} and any(
                _literal(a) is not None for a in args
            ):
                raise _OutsideRegion
            return self._append(op, self._visit(args[0]), self._visit(args[1]))
        if (
            op == "where"
            and len(args) == 3
            and isinstance(node.func, (ast.Name, ast.Attribute))
            and self.names.get(_path(node.func).split(".")[0])
            in {"torch", "torch.where"}
            and any(_literal(a) is None for a in args[1:])
        ):
            return self._append(
                op, self._predicate(args[0]), self._visit(args[1]), self._visit(args[2])
            )
        raise _OutsideRegion

    def _program(self) -> tuple[Instruction, ...]:
        # Scalar-only subexpressions execute with Python precision and may
        # raise Python exceptions, e.g. x + (1 / 0). Keep those at the source.
        for item in self.code:
            if item.inputs and all(
                s >= 0 and self.code[s].op == "constant" for s in item.inputs
            ):
                raise _OutsideRegion
        size: int = len(self.inputs)
        return tuple(
            Instruction(
                i.op, tuple(-s - 1 if s < 0 else size + s for s in i.inputs), i.literal
            )
            for i in self.code
        )

    def _rms(self, node: ast.expr) -> tuple[ast.expr, float, ast.expr | None]:
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Mult):
            raise _OutsideRegion
        core: ast.expr = node
        weight: ast.expr | None = None
        if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Mult):
            core, weight = node.left, node.right
        assert isinstance(core, ast.BinOp)
        name, args, kwargs = self._call(core.right)
        if name != "rsqrt" or kwargs or len(args) != 1:
            raise _OutsideRegion
        total: ast.expr = args[0]
        if not isinstance(total, ast.BinOp) or not isinstance(total.op, ast.Add):
            raise _OutsideRegion
        epsilon: float | None = _literal(total.right)
        if epsilon is None and self.model is not None:
            path: str = _path(total.right)
            if path.startswith("self.") and path.count(".") == 1:
                raw: object = vars(self.model).get(path[5:])
                if (
                    isinstance(raw, (float, int))
                    and not isinstance(raw, bool)
                    and 0 <= raw <= 3.402823466e38
                ):
                    epsilon = float(raw)
                    self.guards.append(
                        f"_runtime._scalar_member(self, {path[5:]!r}, {epsilon!r})"
                    )
        if epsilon is None or epsilon < 0:
            raise _OutsideRegion
        op, terms, kw = self._call(total.left)
        if op != "mean" or not terms or len(terms) > 3 or set(kw) - {"dim", "keepdim"}:
            raise _OutsideRegion
        keep: ast.expr = _param(terms, kw, 2, "keepdim")
        if (
            _literal(_param(terms, kw, 1, "dim")) != -1
            or not isinstance(keep, ast.Constant)
            or keep.value is not True
        ):
            raise _OutsideRegion
        # Match the syntax, not just slot equality: reduction over an independent
        # tensor with the same shape would normalize by the wrong denominator.
        square: ast.expr = terms[0]
        if isinstance(square, ast.BinOp) and isinstance(square.op, ast.Mult):
            if not _same(square.left, core.left) or not _same(square.right, core.left):
                raise _OutsideRegion
        elif isinstance(square, ast.BinOp) and isinstance(square.op, ast.Pow):
            if not _same(square.left, core.left) or _literal(square.right) != 2:
                raise _OutsideRegion
        else:
            opname, fields, keywords = self._call(square)
            if (
                opname != "square"
                or keywords
                or len(fields) != 1
                or not _same(fields[0], core.left)
            ):
                raise _OutsideRegion
        return core.left, epsilon, weight

    def _rms_call(
        self, op: str, args: list[ast.expr], kw: dict[str, ast.expr]
    ) -> Kernel:
        # A declared normalized_shape is part of the call contract. Preserve
        # PyTorch's shape error (or multi-axis behavior) outside this width.
        if not args or not isinstance(args[0], ast.Name):
            raise _OutsideRegion
        x: ast.Name = args[0]
        width: int | None = None
        epsilon: float | None = None
        weighted: bool = False
        if op.startswith("self.") and len(args) == 1 and not kw:
            from torch import nn

            if not hasattr(nn, "RMSNorm"):
                raise _OutsideRegion
            module: nn.RMSNorm = self._module(op, nn.RMSNorm)
            if len(module.normalized_shape) != 1:
                raise _OutsideRegion
            width = module.normalized_shape[0]
            epsilon = module.eps
            if epsilon is not None and (
                type(epsilon) not in (float, int) or not math.isfinite(epsilon)
            ):
                raise _OutsideRegion
            weighted = module.weight is not None
            self.guards.extend(
                (
                    f"{op}.normalized_shape == ({width},)",
                    f"{op}.eps == {epsilon!r}",
                    f"({op}.weight is {'not ' if weighted else ''}None)",
                )
            )
            self._operand(x)
            if weighted:
                self._input(f"{op}.weight")
        elif (
            op == "rms_norm"
            and len(args) <= 4
            and not set(kw) - {"normalized_shape", "weight", "eps"}
        ):
            dims: ast.expr = _param(args, kw, 1, "normalized_shape")
            if not isinstance(dims, (ast.List, ast.Tuple)) or len(dims.elts) != 1:
                raise _OutsideRegion
            dim: ast.expr = dims.elts[0]
            if isinstance(dim, ast.Constant) and type(dim.value) is int:
                width = dim.value
            elif ast.unparse(dim) != f"{x.id}.shape[-1]":
                raise _OutsideRegion
            self._operand(x)
            if len(args) > 2 or "weight" in kw:
                weight: ast.expr = _param(args, kw, 2, "weight")
                if not (isinstance(weight, ast.Constant) and weight.value is None):
                    if self._operand(weight) != -2:
                        raise _OutsideRegion
                    weighted = True
            if len(args) > 3 or "eps" in kw:
                eps: ast.expr = _param(args, kw, 3, "eps")
                if not (isinstance(eps, ast.Constant) and eps.value is None):
                    epsilon = _literal(eps)
                    if epsilon is None:
                        raise _OutsideRegion
        else:
            raise _OutsideRegion
        if width is not None:
            self.guards.append(f"{x.id}.shape[-1:] == ({width},)")
        return Kernel("rmsnorm", tuple(self.inputs), (), epsilon=epsilon, bias=weighted)

    def reduction(self, node: ast.expr) -> Kernel:
        if isinstance(node, ast.BinOp):
            x, epsilon, weight = self._rms(node)
            self._visit(x)
            if not self.inputs or self.product is not None:
                raise _OutsideRegion
            if weight is not None:
                slot: int = len(self.inputs)
                if self._operand(weight) != -1 - slot:
                    raise _OutsideRegion
            return Kernel(
                "rmsnorm",
                tuple(self.inputs),
                self._program(),
                epsilon=epsilon,
                bias=weight is not None,
            )
        op, args, kw = self._call(node)
        if op != "softmax":
            return self._rms_call(op, args, kw)
        if not args or len(args) > 2 or set(kw) - {"dim"}:
            raise _OutsideRegion
        if _literal(_param(args, kw, 1, "dim")) != -1:
            raise _OutsideRegion
        self._visit(args[0])
        if not self.inputs or self.product is not None:
            raise _OutsideRegion
        return Kernel("softmax", tuple(self.inputs), self._program())

    def expression(self, node: ast.expr) -> Kernel:
        self._visit(node)
        if self.product is not None:
            return Kernel(
                "gemm",
                tuple(self.inputs),
                self._program(),
                transpose_b=self.product[0],
                bias=self.product[1],
            )
        if not self.inputs or not self.code:
            raise _OutsideRegion
        return Kernel("pointwise", tuple(self.inputs), self._program())


def translate(
    node: ast.expr, names: dict[str, str], model: nn.Module | None
) -> tuple[Kernel, str] | None:
    for builder in (_Expression.reduction, _Expression.expression):
        emitter: _Expression = _Expression(names, model)
        try:
            return builder(emitter, node), " and ".join(emitter.guards)
        except _OutsideRegion:
            continue
    return None
