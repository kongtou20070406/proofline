"""Exercise opt-in launch diagnostics from standalone exports and CUDA graphs."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files

torch: Any = pytest.importorskip("torch")


def _export(
    root: Path, text: str, inputs: dict[str, list[int]], backend: Backend
) -> Path:
    source: Path = root / "source"
    source.mkdir(exist_ok=True)
    (source / "model.py").write_text(text, encoding="utf-8")
    output: Path = root / backend
    result: dict[str, Any] = compile_files(
        source,
        project_root=source,
        stage="optimize",
        entry="Layer",
        backend=backend,
        semantics="algebraic",
        inputs=inputs,
        inference=True,
        instrument_dispatch=True,
        emit_source=output,
    )
    assert any(
        item["selected"].startswith(backend + ".")
        for item in result["deployment"]["decisions"]
    )
    return output / "model.py"


def _run(script: str, *models: Path, backend: Backend | None = None) -> None:
    # Triton selects its interpreter at import time. Isolate that setting
    # from other compiler tests and leave the export directory off sys.path.
    env: dict[str, str] = dict(os.environ)
    env["TRITON_INTERPRET"] = "1" if backend == "triton" else "0"
    if backend != "cuda":
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, *map(str, models)],
        check=True,
        env=env,
    )


def test_standalone_gpu_sites_share_code_and_keep_cpu_gradients(tmp_path: Path) -> None:
    text: str = """from __future__ import annotations
from torch import nn, relu

torch = "application value"
class Layer(nn.Module):
    def forward(self, x, y):
        return relu(x + y) * x, relu(y + x) * y
"""
    shapes: dict[str, list[int]] = {"x": [3, 37], "y": [3, 37]}
    _run(
        """import runpy, sys, torch
sys.modules["proofline"] = sys.modules["triton"] = sys.modules["cuda.bindings"] = None
for path in sys.argv[1:]:
    module = runpy.run_path(path)
    assert module["torch"] == "application value"
    layer = module["Layer"]()
    runtime = module["_proofline_gpu"]
    x = torch.linspace(-1, 1, 111).view(3, 37).requires_grad_()
    y = torch.full_like(x, 0.125)
    a, b = layer(x, y)
    expected = torch.relu(x + y)
    torch.testing.assert_close(a, expected * x)
    torch.testing.assert_close(b, expected * y)
    (a + b).sum().backward()
    torch.testing.assert_close(x.grad, 2 * expected)
    left, right = runtime.proofline_dispatch_stats().values()
    assert left["last"] == right["last"] == "reference:device"
    assert len([name for name in vars(runtime) if name.startswith("_launch_")]) == 1
""",
        _export(tmp_path, text, shapes, "cuda"),
        _export(tmp_path, text, shapes, "triton"),
    )


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_emitted_norm_reads_live_epsilon_and_scale(
    tmp_path: Path, backend: Backend
) -> None:
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    else:
        if not torch.cuda.is_available() or torch.version.hip:
            pytest.skip("CUDA hardware required for NVRTC launches")
        pytest.importorskip("cuda.bindings.nvrtc")
    model: Path = _export(
        tmp_path,
        """import torch
from torch import nn

class Layer(nn.Module):
    def __init__(self, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(37))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
""",
        {"x": [5, 37]},
        backend,
    )
    _run(
        """import os, runpy, sys, torch
sys.modules["proofline"] = None
module = runpy.run_path(sys.argv[1])
device: str = "cpu" if os.environ["TRITON_INTERPRET"] == "1" else "cuda"
layer = module["Layer"]().to(device)
runtime = module["_proofline_gpu"]
def last() -> str:
    return next(iter(runtime.proofline_dispatch_stats().values()))["last"]
# Repeat the same geometry with a new scalar and new tensor contents.
# A cached launch must refresh both its float and its pointer arguments.
for eps, rows in [(1e-5, 5), (0.25, 5), (1, 3), (0.03125, 3)]:
    layer.eps = eps
    x: torch.Tensor = torch.linspace(-1., 1., rows * 37, device=device).view(rows, 37)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(0.5, 1.5, 37, device=device) + eps)
        expected: torch.Tensor = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * layer.weight
        torch.testing.assert_close(layer(x), expected)
        assert last().startswith("triton_interpreter:" if device == "cpu" else "cuda:"), last()
# A downstream compiler must see the expression instead of a call into
# the interpreter or the dispatcher's mutable state.
if hasattr(torch.compiler, "is_compiling"):
    with torch.no_grad():
        counts = runtime.proofline_dispatch_stats()
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), expected)
        assert runtime.proofline_dispatch_stats() == counts
x.requires_grad_()
loss = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * layer.weight).sum()
dx, dw = torch.autograd.grad(loss, (x, layer.weight))
layer(x).sum().backward()
assert last() == "reference:grad"
torch.testing.assert_close(x.grad, dx)
torch.testing.assert_close(layer.weight.grad, dw)
""",
        model,
        backend=backend,
    )


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_prepared_site_follows_live_operands_and_streams(
    tmp_path: Path, backend: Backend
) -> None:
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or os.getenv("TRITON_INTERPRET") == "1"
    ):
        pytest.skip("direct NVIDIA GPU launch required")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    else:
        pytest.importorskip("cuda.bindings.nvrtc")

    path: Path = _export(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(x + y) * x
""",
        {"x": [13, 37], "y": [13, 37]},
        backend,
    )
    module: dict[str, Any] = runpy.run_path(str(path))
    runtime: Any = module["_proofline_gpu"]
    layer: Any = module["Layer"]()

    def last() -> str:
        return next(iter(runtime.proofline_dispatch_stats().values()))["last"]

    device: int = torch.cuda.current_device()
    stream: Any = torch.cuda.Stream()
    with torch.no_grad(), torch.cuda.stream(stream):
        x: Any = torch.randn(13, 37, device="cuda")
        y: Any = torch.randn_like(x, requires_grad=True)
        layer(x, y)
        assert last().startswith(backend + ":graph:")
        runtime.reset_proofline_dispatch_stats()
        graph: Any = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output: Any = layer(x, y)
        assert last().startswith(backend + ":graph:")
        x.add_(2)
        graph.replay()
        torch.testing.assert_close(output, torch.relu(x + y) * x)

        # A distinct shape cannot compile for the first time in a capture.
        other: Any = torch.randn(3, 41, device="cuda")
        cold: Any = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cold, stream=stream):
            fallback: Any = layer(other, other)
        assert last() == "reference:cold_capture"
        cold.replay()
        torch.testing.assert_close(fallback, torch.relu(other + other) * other)
    stream.synchronize()
    with torch.no_grad():
        # Same shape with a shifted storage offset needs a different Triton
        # alignment specialization. Keep all earlier outputs alive.
        shifted: Any = torch.randn(x.numel() + 1, device="cuda")[1:].view_as(x)
        for value in (shifted, x.clone(), other, x):
            peer: Any = torch.rand_like(value)
            torch.testing.assert_close(
                layer(value, peer), torch.relu(value + peer) * value
            )
            assert last().startswith(backend + ":graph:")
        layer(x.double(), y.double())
        assert last() == "reference:dtype"
        if torch.cuda.device_count() > 1:
            peer_device: int = (device + 1) % torch.cuda.device_count()
            remote: Any = x.to(peer_device)
            bias: Any = y.to(peer_device)
            torch.testing.assert_close(
                layer(remote, bias), torch.relu(remote + bias) * remote
            )
            assert torch.cuda.current_device() == device
    layer(x, y).sum().backward()
    assert last() == "reference:grad"
    torch.testing.assert_close(y.grad, x * (x + y > 0))


def test_prepared_gemm_reads_the_snapshot_only_after_admission(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    source: Path = tmp_path / "source"
    source.mkdir()
    original: Path = source / "model.py"
    original.write_text(
        """from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(23, 41)

    def forward(self, x):
        return F.silu(self.a(x))
""",
        encoding="utf-8",
    )
    outputs: list[Path] = []
    modes: tuple[Dispatch, ...] = ("static", "multiversion")
    for dispatch in modes:
        output: Path = tmp_path / dispatch
        decision: dict[str, Any] = compile_files(
            source,
            project_root=source,
            stage="optimize",
            entry="Layer",
            backend="triton",
            semantics="numerical",
            inputs={"x": [5, 23]},
            frozen=True,
            cuda_graphs=False,
            dispatch=dispatch,
            profile={"choices": {"gpu_linear": "triton.prepack_epilogue"}},
            emit_source=output,
        )
        assert any(
            row["selected"] == "triton.prepack_epilogue"
            for row in decision["deployment"]["decisions"]
        )
        outputs.append(output / "model.py")
    _run(
        """import runpy, sys, torch
sys.modules["proofline"] = None
torch.set_num_threads(1)
torch.manual_seed(893)
reference = runpy.run_path(sys.argv[1])["Layer"]().eval()
for path in sys.argv[2:]:
    module = runpy.run_path(path)
    layer = module["Layer"]().eval()
    runtime = module["_proofline_gpu"]
    name, = [name for name in vars(runtime) if name.endswith("_transpose_rhs")]
    prepare = getattr(runtime, name)
    snapshots = []
    def record(*args):
        result = prepare(*args)
        snapshots.append(result[0])
        return result
    setattr(runtime, name, record)
    layer.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(5, 23)
    guarded = "multiversion" in path
    if guarded:
        torch.testing.assert_close(layer(x), reference(x))
        assert not snapshots
    with torch.inference_mode():
        for sample in (x, -x):
            torch.testing.assert_close(layer(sample), reference(sample))
        assert len(snapshots) == 1 and snapshots[0].is_contiguous()
        torch.testing.assert_close(snapshots[0], reference.a.weight.T)
        reference.a.weight.mul_(0.5)
        layer.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(layer(x), reference(x))
        assert len(snapshots) == 2
        if guarded:
            reference.a.weight.add_(0.1)
            layer.a.weight.add_(0.1)
            torch.testing.assert_close(layer(x), reference(x))
            assert len(snapshots) == 3
""",
        original,
        *outputs,
        backend="triton",
    )
