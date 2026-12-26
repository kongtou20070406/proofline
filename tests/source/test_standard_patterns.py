"""The tensor graph owns standard computations; syntax binds their alternatives."""

from __future__ import annotations

import json
import runpy
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Record = dict[str, Any]


def _model(tmp_path: Path, body: str) -> Path:
    source: Path = tmp_path / "example.py"
    source.write_text(
        "import torch\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x):\n" + textwrap.indent(body, "        ") + "\n"
    )
    return source


def _forward(report: Record) -> Record:
    return next(
        fn
        for fn in report["optimization"]["functions"]
        if fn["symbol"].endswith(".forward")
    )


@pytest.mark.parametrize(
    ("op", "body", "axes"),
    [
        ("silu", "return x * x.sigmoid()", 1),
        ("silu", "t = x.sigmoid(); return torch.mul(other=x, input=t)", 1),
        ("softmax", "e = x.exp()\nreturn e / e.sum(-1, True)", 1),
        ("softmax", "e = x.exp()\ns = e.sum(keepdim=True, dim=-1)\nreturn e / s", 1),
        ("rms_norm", "return x * torch.rsqrt(x.square().mean(-1, True) + 1e-5)", 1),
        (
            "rms_norm",
            (
                "s = x * x\nm = s.mean(dim=(-1, -2), keepdim=True)\n"
                "return torch.rsqrt(1e-5 + m) * x"
            ),
            2,
        ),
        (
            "layer_norm",
            (
                "d = x - x.mean((-2, -1), True)\n"
                "return d / torch.sqrt(d.square().mean((-2, -1), True) + 1e-5)"
            ),
            2,
        ),
    ],
)
def test_pattern_reaches_physical_plan_before_publication(
    tmp_path: Path, op: str, body: str, axes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    source: Path = _model(tmp_path, body)
    options: Record = {
        "stage": "optimize",
        "entry": "Layer",
        "semantics": "numerical",
        "inputs": {"x": [3, 5, 11]},
        "inference": True,
    }
    image: Record = json.loads(json.dumps(compile_files(source)))
    planned: Record = compile_files(source, backend="triton", **options)
    library: Record = compile_files(source, backend="torch", **options)
    automatic: Record = compile_files(source, backend="auto", **options)
    source.unlink()
    offline: Record = from_ir(image, backend="triton", **options)
    fn: Record = _forward(planned)
    assert (
        _forward(offline)["patterns"] == fn["patterns"] == _forward(library)["patterns"]
    )
    assert _forward(offline)["gpu_choices"] == fn["gpu_choices"]
    (pattern,) = (p for p in fn["patterns"] if p["op"] == op)
    assert pattern["trailing_axes"] == axes
    (choice,) = (c for c in fn["gpu_choices"] if c.get("pattern") == op)
    assert choice["outputs"] == [pattern["root"]]
    assert choice["members"] == pattern["members"]
    variants: Record = {variant["name"]: variant for variant in choice["alternatives"]}
    assert variants["fuse"]["launches"][0]["inputs"] == pattern["inputs"]
    named: Record = variants["named_library"]
    assert named["library"] == [pattern["root"]]
    assert not named["launches"]
    assert any(
        choice["id"] in site["choice_ids"]
        for site in planned["deployment"]["device_regions"]
    )
    for report in (library, automatic):
        deployment: Record = report["deployment"]
        assert any(
            row["selected"] == "torch." + op and choice["id"] in row["choice_ids"]
            for row in deployment["decisions"]
        )
        assert not deployment["device_regions"]


@pytest.mark.parametrize(
    "body",
    [
        "gate = x.sigmoid()\nreturn gate, x * gate",
        "gate = x.sigmoid()\nx.add_(1)\nreturn x * gate",
        "e = x.exp()\nreturn e / e.sum(-2, True)",
        "e = x.exp()\nreturn torch.div(e, e.sum(-1, True), rounding_mode='floor')",
        "v = x.square().mean(-1, True)\nreturn x * torch.rsqrt(torch.add(v, 1e-5, alpha=2))",
    ],
)
def test_region_ownership_and_operand_modes_survive_normalization(
    tmp_path: Path, body: str
) -> None:
    source: Path = _model(tmp_path, body)
    report: Record = compile_files(
        source, stage="optimize", semantics="numerical", inputs={"x": [7, 7]}
    )
    assert _forward(report)["patterns"] == []


def test_conditional_gate_binds_imported_class_and_nested_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "input"
    root.mkdir()
    (root / "ramp_fixture.py").write_text(
        """import torch
class Ramp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cut = torch.nn.ReLU6()

    def forward(self, x):
        return self.cut(x + 3) / 6
"""
    )
    (root / "layer.py").write_text(
        """import torch
from ramp_fixture import Ramp as Gate
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = torch.nn.ModuleList([Gate()])

    def forward(self, x, Gate=None):
        h = self.gates[0](x)
        return h * x
"""
    )
    target: Path = tmp_path / "published"
    report: Record = compile_files(
        root,
        project_root=root,
        stage="optimize",
        entry="Layer",
        inputs={"x": [3, 5]},
        backend="triton",
        inference=True,
        semantics="numerical",
        emit_source=target,
    )
    assert any(
        row["selected"] == "triton.hardswish"
        for row in report["deployment"]["decisions"]
    )
    emitted: str = (target / "layer.py").read_text()
    assert emitted[emitted.index("def forward(") :].count("self.gates[0]") == 1
    monkeypatch.syspath_prepend(str(target))
    try:
        layer: Any = runpy.run_path(str(target / "layer.py"))["Layer"]().eval()
        x: Any = torch.linspace(-5, 5, 15).view(3, 5)
        with torch.inference_mode():
            torch.testing.assert_close(layer(x), torch.nn.functional.hardswish(x))
            with layer.gates[0].cut.register_forward_hook(
                lambda _module, _args, y: torch.ones_like(y) * 6
            ):
                torch.testing.assert_close(layer(x), x)
            layer.gates[0] = torch.nn.Identity()
            torch.testing.assert_close(layer(x), x.square())
    finally:
        sys.modules.pop("ramp_fixture", None)


@pytest.mark.parametrize("backend", ["torch", "auto"])
def test_positive_axes_belong_to_the_workload_rank(
    tmp_path: Path, backend: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "input"
    root.mkdir()
    source: Path = root / "example.py"
    source.write_text(
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, q, k, v):
        e = x.exp()
        y = e / e.sum(1, True)
        z = x * torch.rsqrt(x.square().mean(1, True) + 1e-5)
        p = (q @ k.transpose(1, 2)).softmax(-1)
        a = (q @ k.mT).softmax(2)
        return y, z, p @ v, a @ v
"""
    )
    target: Path = tmp_path / "published"
    report: Record = compile_files(
        source,
        project_root=root,
        entry="Layer",
        inputs={"x": [5, 11], **{name: [4, 4, 4] for name in ("q", "k", "v")}},
        backend=backend,
        stage="optimize",
        semantics="numerical",
        inference=True,
        emit_source=target,
    )
    names: list[str] = [row["op"] for row in _forward(report)["patterns"]]
    assert "softmax" in names and "rms_norm" in names
    assert names.count("scaled_dot_product_attention") == 2
    eager: Any = runpy.run_path(str(source))["Layer"]().eval()
    actual: Any = runpy.run_path(str(target / "example.py"))["Layer"]().eval()
    with torch.inference_mode():
        # All dimensions of q/k/v are equal so a wrong axis would silently
        # produce the correct shape, rather than a matrix product error.
        for batch in ((), (3,)):
            args: list[Any] = [torch.randn(*batch, 5, 11)]
            args.extend(torch.randn(*batch, 4, 4, 4) for _ in range(3))
            torch.testing.assert_close(
                actual(*args), eager(*args), atol=2e-5, rtol=2e-5
            )


@pytest.mark.parametrize("backend", ["auto", "torch", "inductor"])
def test_framework_projection_is_independent_of_kernel_precision(
    tmp_path: Path, backend: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "input"
    root.mkdir()
    source: Path = _model(root, "return x @ w + b")
    source.write_text(source.read_text().replace("self, x", "self, x, w, b"))
    inputs: Record = {
        name: {"shape": axes, "device": "cpu", "dtype": "fp64"}
        for name, axes in {"x": [13, 11], "w": [11, 5], "b": [5]}.items()
    }
    out: Path = tmp_path / "out"
    report: Record = compile_files(
        source,
        project_root=root,
        stage="optimize",
        backend=backend,
        entry="Layer",
        inputs=inputs,
        semantics="algebraic",
        emit_source=out,
    )
    (cut,) = _forward(report)["gpu_choices"]
    (implementation,) = cut["alternatives"]
    assert implementation["name"] == "named_library"
    assert implementation["launches"][0]["implementation"] == "library"
    assert cut["dtype"] == "fp64"
    assert report["deployment"]["placements"][0]["status"] == "library"
    assert report["deployment"]["decisions"][0]["selected"] == "torch.linear"
    assert not report["deployment"]["device_regions"]
    x, w, b = [
        torch.randn(item["shape"], dtype=torch.double) for item in inputs.values()
    ]
    model: Any = runpy.run_path(str(out / source.name))["Layer"]()
    torch.testing.assert_close(model(x, w, b), x @ w + b)


@pytest.mark.parametrize(
    ("body", "weight_shape"),
    [
        ("return x @ w + b", (5, 7)),
        ("h = torch.mm(x, w)\nreturn torch.add(other=h, input=b)", (5, 7)),
        ("return b + torch.matmul(x, w.mT)", (7, 5)),
        ("return torch.nn.functional.linear(x, w) + b", (7, 5)),
    ],
)
@pytest.mark.parametrize("backend", ["torch", "auto"])
def test_projection_and_bias_share_one_framework_call(
    tmp_path: Path, body: str, weight_shape: tuple[int, int], backend: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "input"
    root.mkdir()
    source: Path = _model(root, body)
    source.write_text(source.read_text().replace("self, x", "self, x, w, b"))
    target: Path = tmp_path / "published"
    report: Record = compile_files(
        source,
        project_root=root,
        entry="Layer",
        stage="optimize",
        backend=backend,
        inputs={"x": [3, 5], "w": list(weight_shape), "b": [7]},
        semantics="numerical",
        emit_source=target,
    )
    choice: Record = next(
        item
        for item in _forward(report)["gpu_choices"]
        if item.get("pattern") == "linear"
    )
    assert any(item["name"] == "named_library" for item in choice["alternatives"])
    assert any(
        decision["selected"] == "torch.linear"
        and choice["id"] in decision["choice_ids"]
        for decision in report["deployment"]["decisions"]
    )
    assert not report["deployment"]["device_regions"]
    emitted: str = (target / "example.py").read_text()
    assert ".nn.functional.linear(" in emitted
    eager: Any = runpy.run_path(str(source))["Layer"]()
    compiled: Any = runpy.run_path(str(target / "example.py"))["Layer"]()
    x: Any = torch.randn(3, 5, requires_grad=True)
    w: Any = torch.randn(*weight_shape, requires_grad=True)
    b: Any = torch.randn(7, requires_grad=True)
    args: tuple[Any, ...] = (x, w, b)
    expected: Any = eager(*args)
    actual: Any = compiled(*args)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), args),
        torch.autograd.grad(expected.sum(), args),
    )
    with torch.autocast("cpu"):
        torch.testing.assert_close(compiled(*args), eager(*args))
    for other in (b.double(), b.expand(3, 7), b[0]):
        torch.testing.assert_close(compiled(x, w, other), eager(x, w, other))


def test_projection_preserves_implicit_weight_and_live_module_call(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "input"
    root.mkdir()
    source: Path = root / "example.py"
    source.write_text(
        """import torch
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(5, 7, bias=False)

    def forward(self, x, b):
        return self.proj(x) + b
"""
    )
    target: Path = tmp_path / "published"
    report: Record = compile_files(
        source,
        project_root=root,
        entry="Layer",
        stage="optimize",
        inputs={"x": [2, 3, 5], "b": [7]},
        semantics="numerical",
        inference=True,
        emit_source=target,
    )
    assert any(
        row["selected"] == "torch.linear" for row in report["deployment"]["decisions"]
    )
    model: Any = runpy.run_path(str(target / "example.py"))["Layer"]().eval()
    x: Any = torch.randn(2, 3, 5)
    b: Any = torch.randn(7)
    with torch.inference_mode():
        torch.testing.assert_close(model(x, b), model.proj(x) + b)
        with model.proj.register_forward_hook(lambda m, args, result: 2 * result):
            torch.testing.assert_close(model(x, b), model.proj(x) + b)
        model.proj.bias = torch.nn.Parameter(torch.randn(7))
        torch.testing.assert_close(model(x, b), model.proj(x) + b)
