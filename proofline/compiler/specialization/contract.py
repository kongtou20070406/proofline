"""Region facts accepted by the standalone GPU source emitters.

Only the host adapter retains source spans and Python names. Slots in a
program refer to inputs first and then to prior instruction results.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from proofline._native import emission
from proofline.host.source import SourceEdits

Lowered = SourceEdits


@dataclass(frozen=True, slots=True)
class Instruction:
    op: str
    inputs: tuple[int, ...] = ()
    literal: float | None = None


@dataclass(frozen=True, slots=True)
class Kernel:
    """One pure, single-result tensor region.

    A row program runs before its reduction. For RMSNorm a learned weight is
    the final input if bias is true. A GEMM epilogue reads slot zero as the
    product (including optional bias), not the raw left operand.
    """

    family: Literal["pointwise", "softmax", "rmsnorm", "gemm", "layernorm"]
    inputs: tuple[str, ...]
    program: tuple[Instruction, ...]
    epsilon: float | None = None
    transpose_b: bool = False
    bias: bool = False
    broadcast_inputs: tuple[int, ...] = ()
    normalized_shape: tuple[int, ...] = ()
    weight: bool = False
    approx_sfu: bool = False

    @property
    def data_inputs(self) -> tuple[str, ...]:
        """Pointwise data precedes optional normalization scale and shift."""
        if self.family == "gemm":
            return self.inputs[:1]
        return self.inputs[: len(self.inputs) - int(self.bias) - int(self.weight)]

    def native(self) -> emission.KernelProgram:
        return emission.KernelProgram(
            self.family,
            len(self.inputs),
            [(ins.op, ins.inputs, ins.literal) for ins in self.program],
            self.epsilon,
            self.transpose_b,
            self.bias,
            self.broadcast_inputs,
            self.normalized_shape,
            self.weight,
            self.approx_sfu,
        )


@dataclass(frozen=True, slots=True)
class Site:
    """A replaceable source expression, plus the expression to replay on a miss."""

    kernel: Kernel
    start: int
    end: int
    line: int
    column: int
    reference: str
    shape_hint: tuple[int, ...] = ()
    replacement_prefix: str = ""
    guard: str = ""

    @property
    def symbol(self) -> str:
        return f"op_{self.line}_{self.column}"
