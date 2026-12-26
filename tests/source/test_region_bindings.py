"""Check physical region placement against Python's original lexical bindings."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files


def _publish(
    folder: Path,
    source: str,
    *,
    frozen: bool = False,
    implementation: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    root: Path = folder / "source"
    root.mkdir()
    path: Path = root / "layer.py"
    path.write_text(source, encoding="utf-8")
    target: Path = folder / "project"
    options: dict[str, Any] = {
        "project_root": root,
        "entry": "Layer",
        "stage": "optimize",
        "inputs": {"x": [7, 17], "y": [7, 17]},
        "inference": True,
        "frozen": frozen,
        "backend": "triton",
        "semantics": "numerical",
        "cuda_graphs": False,
    }
    if implementation:
        # Address this physical alternative only. Other choices in the
        # function may use the same public rule name with different kernels.
        plan: dict[str, Any] = compile_files(path, **options)["deployment"]
        site: str = next(
            row["site"]
            for row in plan["decisions"]
            if any(alt["name"] == implementation for alt in row["alternatives"])
        )
        options["profile"] = {"choices": {site: implementation}}
    report: dict[str, Any] = compile_files(path, emit_source=target, **options)
    deployed: Path = target / path.name
    compile(deployed.read_bytes(), str(deployed), "exec")
    return deployed, report["deployment"]


def test_alias_chain_survives_rebinding_and_preserves_input_order(
    tmp_path: Path,
) -> None:
    # The binding that supplies x has changed by the time the activation
    # runs. Bias appears before weight in the source but after it in the ABI.
    path, plan = _publish(
        tmp_path,
        """from torch import Tensor, nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(17, 17)

    def forward(self, x, y):
        原始: Tensor = F.linear(input=x, bias=self.proj.bias, weight=self.proj.weight)
        first = 原始; second = first
        x = y
        return F.relu(second), x
""",
    )
    assert len(plan["device_regions"]) == 1
    torch: Any = pytest.importorskip("torch")
    reads: list[str] = []

    class Observed(torch.nn.Linear):
        def __getattribute__(self, name: str) -> Any:
            if name in {"weight", "bias"}:
                reads.append(name)
            return super().__getattribute__(name)

    layer: Any = runpy.run_path(str(path))["Layer"]()
    layer.proj = Observed(17, 17)
    layer.eval()
    x: Any = torch.linspace(-1, 1, 119).view(7, 17)
    y: Any = x + 3
    with torch.inference_mode():
        expected: Any = torch.relu(layer.proj(x))
        reads.clear()
        actual: tuple[Any, Any] = layer(x, y)
    assert reads == ["bias", "weight"]
    torch.testing.assert_close(actual, (expected, y))


def test_shared_alias_is_evaluated_once_and_escaping_local_is_preserved(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    path, plan = _publish(
        tmp_path,
        """import torch

class Layer(torch.nn.Module):
    def forward(self, x, y):
        def later():
            return hidden
        original = torch.relu(x + y)
        alias = original
        hidden = torch.sigmoid(alias) + original
        return torch.tanh(hidden), later
""",
    )
    assert plan["device_regions"]
    layer: Any = runpy.run_path(str(path))["Layer"]().eval()
    x: Any = torch.linspace(-1, 1, 119).view(7, 17)
    y: Any = torch.full_like(x, 0.25)
    with torch.inference_mode():
        out, deferred = layer(x, y)
        shared: Any = torch.relu(x + y)
        expected: Any = torch.sigmoid(shared) + shared
        torch.testing.assert_close(deferred(), expected)
        torch.testing.assert_close(out, torch.tanh(expected))


def test_module_alias_is_bound_before_receiver_reassignment(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    path, plan = _publish(
        tmp_path,
        """from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(17, 17)
        self.right = nn.Linear(17, 17)

    def forward(self, x, y):
        op = self.left
        h = op(x)
        op = self.right
        return F.relu(h), op(y)
""",
    )
    assert plan["device_regions"]
    layer: Any = runpy.run_path(str(path))["Layer"]().eval()
    x: Any = torch.linspace(-1, 1, 119).view(7, 17)
    y: Any = x + 3
    with torch.inference_mode():
        expected: tuple[Any, Any] = torch.relu(layer.left(x)), layer.right(y)
        torch.testing.assert_close(layer(x, y), expected)


@pytest.mark.parametrize(
    ("body", "order", "output"),
    [
        ("return self.act(self.up(x))", ["act", "up", "hook"], 0.0),
        ("h = self.up(x); return self.act(h)", ["up", "hook", "act"], -1.0),
    ],
)
def test_module_receivers_observe_python_lookup_order(
    tmp_path: Path, body: str, order: list[str], output: float
) -> None:
    torch: Any = pytest.importorskip("torch")
    path, plan = _publish(
        tmp_path,
        f"""from torch import nn

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(17, 17)
        self.act = nn.ReLU()

    def forward(self, x, y):
        {body}
""",
    )
    assert plan["device_regions"]
    reads: list[str] = []
    base: Any = runpy.run_path(str(path))["Layer"]

    class Observed(base):
        def __getattr__(self, key: str) -> Any:
            if key in {"up", "act"}:
                reads.append(key)
            return super().__getattr__(key)

    layer: Any = Observed().eval()
    x: Any = torch.ones(7, 17)

    def replace(*_: Any) -> Any:
        reads.append("hook")
        layer.act = torch.nn.Identity().eval()
        return -x

    with torch.inference_mode(), layer._modules["up"].register_forward_hook(replace):
        reads.clear()
        torch.testing.assert_close(layer(x, x), torch.full_like(x, output))
        assert reads == order


def test_packed_projection_preserves_module_order_on_a_hook_miss(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    path, plan = _publish(
        tmp_path,
        """from torch import nn

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(17, 39)
        self.gate = nn.Linear(17, 39)
        self.down = nn.Linear(39, 17)

    def forward(self, x, y):
        from torch.nn import functional as local
        value = self.up(x)
        gate = self.gate(x)
        return self.down(local.silu(gate) * value)
""",
        frozen=True,
        implementation="triton.packed_linear",
    )
    assert any(d["selected"] == "triton.packed_linear" for d in plan["decisions"])
    layer: Any = runpy.run_path(str(path))["Layer"]().eval()
    x: Any = torch.linspace(-1, 1, 119).view(7, 17)
    with torch.inference_mode():
        reference: Any = layer.down(
            torch.nn.functional.silu(layer.gate(x)) * layer.up(x)
        )
        torch.testing.assert_close(layer(x, x), reference)
        seen: list[str] = []
        with (
            layer.up.register_forward_hook(lambda *args: seen.append("up")),
            layer.gate.register_forward_hook(lambda *args: seen.append("gate")),
            layer.down.register_forward_hook(lambda *args: seen.append("down")),
        ):
            torch.testing.assert_close(layer(x, x), reference)
        assert seen == ["up", "gate", "down"]


@pytest.mark.parametrize(
    "body",
    [
        "a = self.layers[0](x); b = self.layers[1](x); return self.down(F.silu(b) * a)",
        "return self.down(self.layers[0](x) * F.silu(self.layers[1](x)))",
    ],
)
def test_packed_lookup_follows_prior_module_hooks(tmp_path: Path, body: str) -> None:
    torch: Any = pytest.importorskip("torch")
    path, plan = _publish(
        tmp_path,
        f"""from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(17, 39), nn.Linear(17, 39)])
        self.down = nn.Linear(39, 17)

    def forward(self, x, y):
        {body}
""",
        frozen=True,
        implementation="triton.packed_linear",
    )
    assert any(d["selected"] == "triton.packed_linear" for d in plan["decisions"])
    layer: Any = runpy.run_path(str(path))["Layer"]().eval()
    reads: list[str] = []

    class Observed(torch.nn.ModuleList):
        def __getitem__(self, index: int) -> Any:
            reads.append(str(index))
            return super().__getitem__(index)

    first, second = layer.layers
    layer.layers = Observed(layer.layers)
    replacement: Any = torch.nn.Linear(17, 39).eval()

    def change(*_: Any) -> None:
        reads.append("hook")
        layer.layers[1] = replacement

    x: Any = torch.linspace(-1, 1, 119).view(7, 17)
    with torch.inference_mode():
        expected: Any = layer.down(torch.nn.functional.silu(second(x)) * first(x))
        torch.testing.assert_close(layer(x, x), expected)
        assert reads == ["0", "1"]
        reads.clear()
        expected = layer.down(torch.nn.functional.silu(replacement(x)) * first(x))
        with first.register_forward_hook(change):
            torch.testing.assert_close(layer(x, x), expected)
        assert reads == ["0", "hook", "1"]
