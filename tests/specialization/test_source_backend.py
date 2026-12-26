"""One backend implementation serves the typed C++ SDK and source exports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline._native import emission
from proofline.compiler.specialization import Lowered, lower_regions
from proofline.compiler.specialization._dispatch import _span
from proofline.compiler.specialization.contract import Instruction, Kernel

_SCALE: str = """import torch
from torch import nn

class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1,8,1,1))
        self.proj = nn.Linear(31,47)
        self.register_buffer("calls", torch.zeros((),dtype=torch.int32))

    def forward(self, x):
        self.calls.add_(1)
        if x.ndim == 4:
            return self.scale * x.relu() + x
        if x.sum().item() > 0:
            return self.proj(x).relu()
        return torch.softmax(x + 2.0, dim=-1)
"""


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ((1, 8, 1, 1), 35),
        ((8, 1, 1), 35),
        ((7,), 1),
        ((1, 1, 5, 7), 1),
        ((2, 1, 5, 1), 0),
        ((1, 8, 1, 7), 0),
        ((3,), 0),
    ],
)
def test_inferred_broadcast_span(shape: tuple[int, ...], expected: int) -> None:
    assert _span(torch.empty(2, 8, 5, 7), torch.empty(shape)) == expected


def _program() -> emission.KernelProgram:
    return Kernel(
        "pointwise",
        ("x", "scale"),
        (
            Instruction("relu", (0,)),
            Instruction("mul", (1, 2)),
            Instruction("add", (3, 0)),
        ),
        broadcast_inputs=(1,),
    ).native()


@pytest.mark.parametrize("kind", ["triton", "cuda"])
def test_standalone_module_obeys_reference_fallback(tmp_path: Path, kind: str) -> None:
    result: emission.KernelArtifact = emission.emit_kernel(
        _program(), emission.parse_backend(kind), "fp32", "exact", [2, 8, 5, 7]
    )
    assert result.guard.supported
    assert "import proofline" not in result.source
    script: Path = tmp_path / "generated.py"
    script.write_text(
        """import sys, torch
accelerators = {name for name in sys.modules if name.startswith(("triton", "cuda."))}
"""
        + result.source
        + """
assert {name for name in sys.modules if name.startswith(("triton", "cuda."))} == accelerators
x = torch.randn(2, 8, 5, 7, requires_grad=True)
scale = torch.randn(1, 8, 1, 1, requires_grad=True)
output = run(lambda: scale * x.relu() + x, x, scale)
output.sum().backward()
assert scale.grad is not None
assert proofline_dispatch_stats()["region"]["last"].startswith("reference:")
""",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(script)], check=True)


def test_concurrent_interpreter_modules_share_a_grid_cursor(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    result: emission.KernelArtifact = emission.emit_kernel(
        _program(), emission.Backend.TRITON, "fp32", "exact", [2, 8, 5, 7]
    )
    for name in ("left", "right"):
        (tmp_path / f"{name}.py").write_text(result.source, encoding="utf-8")
    script: Path = tmp_path / "interpret_workers.py"
    script.write_text(
        """from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import torch
import left, right

start = Barrier(2)

def worker(side: int) -> None:
    run = (left.run, right.run)[side]
    scale = (1.0 + torch.arange(8)).view(1, 8, 1, 1)
    for i in range(6):
        x = torch.linspace(-1, 1, 560).view(2, 8, 5, 7) + i - side
        start.wait(timeout=30)
        value = run(lambda: torch.full_like(x, -1234), x, scale)
        torch.testing.assert_close(value, scale * x.relu() + x)
    assert run.last.startswith("triton_interpreter:"), run.last

with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(worker, (0, 1)))
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


@pytest.mark.parametrize(
    ("kind", "device"), [("triton", "cpu"), ("triton", "cuda"), ("cuda", "cuda")]
)
def test_scalar_and_row_contracts(tmp_path: Path, kind: str, device: str) -> None:
    if device == "cuda" and (
        not torch.cuda.is_available() or torch.version.hip is not None
    ):
        pytest.skip("CUDA hardware required for native execution")
    if kind == "triton":
        pytest.importorskip("triton", minversion="3.3")
    else:
        pytest.importorskip("cuda.bindings.nvrtc")

    backend: emission.Backend = emission.parse_backend(kind)
    unary: tuple[str, ...] = (
        "gelu",
        "gelu_tanh",
        "relu",
        "relu6",
        "hardswish",
        "hardsigmoid",
        "neg",
        "sqrt",
    )
    programs: dict[str, Kernel] = {
        op: Kernel("pointwise", ("x",), (Instruction(op, (0,)),)) for op in unary
    }
    for op in ("maximum", "minimum"):
        programs[op] = Kernel("pointwise", ("x", "y"), (Instruction(op, (0, 1)),))
    programs["linear"] = Kernel(
        "gemm",
        ("x", "w", "b"),
        (Instruction("gelu_tanh", (0,)),),
        transpose_b=True,
        bias=True,
    )
    programs["layer"] = Kernel("layernorm", ("x",), ())
    for suffix in ("w", "b", "wb"):
        programs["layer" + suffix] = Kernel(
            "layernorm",
            ("x", *suffix),
            (),
            normalized_shape=(3, 37),
            weight="w" in suffix,
            bias="b" in suffix,
        )
    # Invoke the exported launchers directly: a fallthrough to PyTorch would
    # conceal a missing mode or an incorrectly typed low-precision product.
    code: str = emission.kernel_preamble(backend) + "\n".join(
        emission.emit_launcher(program.native(), backend, op)
        for op, program in programs.items()
    )
    replay: Path = tmp_path / "scalar_and_row.py"
    replay.write_text(
        code
        + f'\nDEVICE = "{device}"\n'
        + """
import math
from torch.nn import functional as F

def gelu_reference(x: torch.Tensor, mode: str) -> torch.Tensor:
    if x.is_cuda:
        return F.gelu(x, approximate=mode)
    # The interpreter simulates the CUDA formula. CPU F.gelu can return
    # NaN for +inf on some instruction sets (pytorch/pytorch#185770).
    # Evaluate every lane, including both infinities, with scalar libm.
    def gate(v: float) -> float:
        if mode == 'none':
            return math.erf(v / math.sqrt(2.0))
        return math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3))
    return x.new_tensor([0.5 * v * (1.0 + gate(v)) for v in x.tolist()])

torch.manual_seed(1747)
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
dtypes = [torch.float32, torch.float16]
if DEVICE == 'cpu' or torch.cuda.is_bf16_supported():
    dtypes.append(torch.bfloat16)
for dtype in dtypes:
    x = torch.linspace(-9, 9, 257, device=DEVICE, dtype=dtype)
    edge = torch.tensor([-float('inf'), -3., -0., 0., 3., 6., float('inf'), float('nan')],
                        device=DEVICE, dtype=dtype)
    x = torch.cat((x, edge))
    y = torch.cat((x[:-8].flip(0), edge[[7, 0, 3, 2, 1, 4, 5, 6]]))
    exact = [(_launch_relu, (x,), F.relu(x)), (_launch_relu6, (x,), F.relu6(x)),
             (_launch_neg, (x,), -x), (_launch_sqrt, (x,), x.sqrt()),
             (_launch_maximum, (x, y), torch.maximum(x, y)),
             (_launch_minimum, (x, y), torch.minimum(x, y)),
             (_launch_hardswish, (x,), F.hardswish(x)),
             (_launch_hardsigmoid, (x,), F.hardsigmoid(x))]
    eps = torch.finfo(dtype).eps
    for launch, inputs, ref in exact:
        actual = launch(inputs, 64, 4)
        # CUDA and CPU have different signed-zero conventions. The
        # interpreter also emulates bfloat16 conversion through NumPy.
        tol = 0 if DEVICE == 'cuda' else eps
        torch.testing.assert_close(actual, ref, rtol=tol, atol=tol, equal_nan=True)
        if DEVICE == 'cuda':
            assert torch.equal(actual[ref == 0].signbit(), ref[ref == 0].signbit())
    for launch, mode in [(_launch_gelu, 'none'), (_launch_gelu_tanh, 'tanh')]:
        tol = max(2e-6, eps)
        actual = launch((x,), 64, 4)
        torch.testing.assert_close(actual, gelu_reference(x, mode),
                                   rtol=tol, atol=tol, equal_nan=True)
        if DEVICE == 'cpu':
            finite = torch.isfinite(x)
            torch.testing.assert_close(actual[finite], F.gelu(x[finite], approximate=mode),
                                       rtol=tol, atol=tol)
    w = torch.randn(37, 29, device=DEVICE, dtype=dtype) * 0.125
    b = torch.randn(37, device=DEVICE, dtype=dtype)
    for leading in [(), (17,), (2, 3)]:
        a = torch.randn((*leading, 29), device=DEVICE, dtype=dtype)
        actual = _launch_linear((a, w, b), 16, 2)
        expected = F.gelu(F.linear(a, w, b), approximate='tanh')
        tol = max(3e-6, 3 * eps)
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    row = torch.randn(4, 3, 37, device=DEVICE, dtype=dtype)
    weight = torch.randn(3, 37, device=DEVICE, dtype=dtype)
    bias = torch.randn_like(weight)
    for launch, scale, shift in [(_launch_layerw, weight, None),
                                 (_launch_layerb, None, bias),
                                 (_launch_layerwb, weight, bias)]:
        inputs = tuple(v for v in (row, scale, shift) if v is not None)
        expected = F.layer_norm(row, (3, 37), scale, shift)
        torch.testing.assert_close(launch(inputs, 128, 4), expected, rtol=tol, atol=tol)

# Summing this repeated FP32 value and dividing by 513 can lose one ULP
# of the mean. After normalization that would produce a residual of 0.0193.
constant = torch.full((4, 513), 1000.0000610351562, dtype=torch.float32, device=DEVICE)
assert _launch_layer((constant,), 1024, 4).count_nonzero().item() == 0
""",
        encoding="utf-8",
    )
    env: dict[str, str] = {**os.environ, "TRITON_INTERPRET": "0"}
    if device == "cpu":
        env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, str(replay)], env=env, check=True)


def test_native_kernel_assembly_replays_original_forward(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    namespace: dict[str, Any] = {}
    exec(compile(_SCALE, "original.py", "exec"), namespace)  # noqa: S102
    program: Lowered = lower_regions(
        _SCALE,
        "Block",
        namespace["Block"](),
        (torch.randn(2, 8, 31),),
        target="h100",
        backend="triton",
        specialize="aot",
        dynamic=True,
        mode="inference",
        semantics="algebraic",
    )
    assert program.decisions[0]["broadcast_inputs"] == [1]
    helper: str = next(iter(program.helpers))
    (tmp_path / "original.py").write_text(_SCALE, encoding="utf-8")
    (tmp_path / "candidate.py").write_text(program.source, encoding="utf-8")
    (tmp_path / helper).write_text(program.helpers[helper], encoding="utf-8")
    replay: Path = tmp_path / "replay.py"
    replay.write_text(
        f"""import torch, sys
sys.modules["proofline"] = None
import candidate, original
torch.manual_seed(7)
a = original.Block().eval()
b = candidate.Block().eval()
dispatch = candidate.{Path(helper).stem}
with torch.no_grad():
    for batch in (2, 3):
        a.scale.normal_()
        a.proj.weight.normal_()
        b.load_state_dict(a.state_dict())
        for x in (torch.randn(batch,8,5,7), torch.rand(batch,8,31), -torch.rand(batch,8,31)):
            torch.testing.assert_close(b(x), a(x), atol=1e-4, rtol=1e-4)
            assert a.calls == b.calls
    for stats in dispatch.proofline_dispatch_stats().values():
        assert sum(stats["counts"].values()) == 2, stats
        assert stats["last"].startswith("triton_interpreter:bucket"), stats
    handle = b.proj.register_forward_hook(lambda m, args, output: output + 3)
    x = torch.rand(3,8,31)
    torch.testing.assert_close(b(x), (a.proj(x) + 3).relu())
    handle.remove()
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(replay)],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        check=True,
    )
