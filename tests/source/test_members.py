"""Model bindings are symbolic: a constructor is read, never invoked."""

from itertools import product
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir


def _bindings(path: Path, symbol: str) -> dict[str, dict[str, Any]]:
    document: dict[str, Any] = compile_files([path], stage="compile")
    models: list[dict[str, Any]] = document["program"]["models"]
    model: dict[str, Any] = next(
        m for m in models if m["symbol"].endswith("." + symbol)
    )
    result: dict[str, dict[str, Any]] = {m["name"]: m for m in model["members"]}
    assert len(result) == len(model["members"])
    return result


def test_module_parameters_and_registered_state(tmp_path: Path) -> None:
    path: Path = tmp_path / "bindings.py"
    path.write_text(
        """from torch import nn as layers
import torch as t

class Stack(layers.Module):
    features = 64
    def __init__(this, n=16, /, *, width=32, device):
        super().__init__()
        this.hidden = 2 * width
        local = layers.Linear(n, out_features=this.hidden, bias=False)
        this.linear = local
        this.other = this.linear
        this.p = layers.Parameter(t.randn(n, width) * 0.125)
        this.register_buffer("mask", t.ones((n, n), dtype=t.bool).triu(1))
        this.register_parameter(name="bias", param=layers.Parameter(t.zeros(width)))
        this.add_module("norm", layers.LayerNorm(width))
        raise RuntimeError("constructor executed")
    def forward(this, x):
        return this.linear(x)
""",
        encoding="utf-8",
    )
    fields: dict[str, dict[str, Any]] = _bindings(path, "Stack")
    assert fields["features"]["attributes"]["value"] == "64"
    assert fields["linear"]["target"] == "torch.nn.Linear"
    assert fields["linear"]["attributes"]["in_features"] == "n"
    assert fields["linear"]["attributes"]["out_features"] == "2 * width"
    assert fields["linear"]["attributes"]["default.width"] == "32"
    assert fields["other"]["attributes"]["alias"] == "linear"
    assert fields["p"]["kind"] == fields["bias"]["kind"] == "parameter"
    assert fields["p"]["type"]["shape"] == ["n", "width"]
    assert fields["p"]["attributes"]["default.n"] == "16"
    assert fields["p"]["attributes"]["default.width"] == "32"
    assert fields["bias"]["type"]["shape"] == ["width"]
    assert fields["mask"]["kind"] == "buffer"
    assert fields["mask"]["type"]["shape"] == ["n", "n"]
    assert fields["norm"]["target"] == "torch.nn.LayerNorm"


def test_rebinding_and_conditional_constructor(tmp_path: Path) -> None:
    path: Path = tmp_path / "conditional.py"
    path.write_text(
        """import torch.nn as nn

class Block(nn.Module):
    def __init__(self, mode):
        self.choice = nn.ReLU()
        if mode:
            self.choice = nn.Sigmoid()
            self.fixed = nn.Linear(8, 8)
        self.fixed = nn.Linear(16, 8)
    def forward(self, x):
        return self.choice(self.fixed(x))

class Parent(nn.Module):
    def __init__(self, mode):
        self.child = Block(mode=mode)
""",
        encoding="utf-8",
    )
    fields: dict[str, dict[str, Any]] = _bindings(path, "Block")
    assert not fields["choice"]["target"]
    assert fields["choice"]["attributes"]["conditional"] == "true"
    assert fields["fixed"]["attributes"]["in_features"] == "16"
    child: dict[str, Any] = _bindings(path, "Parent")["child"]
    assert child["target"].endswith(".Block")
    assert child["attributes"]["kw.mode"] == "mode"


@pytest.mark.parametrize(
    ("device", "dtype", "expected", "can_fuse"),
    [
        ("t.device('cuda')", "t.float32", ("cuda", "fp32"), True),
        ("place(type='cuda', index=0)", "precision", ("cuda:0", "fp32"), True),
        ("dev if use_cuda else None", "typ", ("cuda:0", "fp32"), True),
        ("sample.device", "sample.dtype", ("cuda:0", "fp32"), True),
        ("place('cuda', 1)", "precision", ("cuda:1", "fp32"), False),
        ("'cpu'", "t.get_default_dtype()", ("cpu", "fp32"), False),
        ("'next_device:7'", "t.float8_e5m2", ("next_device:7", "float8_e5m2"), False),
    ],
)
def test_module_state_uses_resolved_device_and_dtype(
    tmp_path: Path,
    device: str,
    dtype: str,
    expected: tuple[str, str],
    can_fuse: bool,
) -> None:
    path: Path = tmp_path / "declaration.py"
    path.write_text(
        f"""import torch as t
from torch import device as place, float32 as precision, nn
class Projection(nn.Module):
    def __init__(self, dev, use_cuda, sample, typ):
        super().__init__()
        self.fc = nn.Linear(8, 32, device={device}, dtype={dtype})
    def forward(self, x):
        return t.relu(self.fc(x))
""",
        encoding="utf-8",
    )
    opts: dict[str, Any] = {
        "entry": "Projection",
        "stage": "optimize",
        "inputs": {"x": {"shape": [3, 8], "device": "cuda:0", "dtype": "fp32"}},
        "semantics": "numerical",
        "frozen": True,
    }
    image: dict[str, Any] = compile_files(path, stage="compile")
    attrs: dict[str, str] = image["program"]["models"][0]["members"][0]["attributes"]
    assert attrs["device"] == device and attrs["dtype"] == dtype
    direct: dict[str, Any] = compile_files(path, **opts)
    path.unlink()
    for report in (direct, from_ir(image, **opts)):
        fn: dict[str, Any] = next(
            f
            for f in report["optimization"]["functions"]
            if f["symbol"].endswith(".forward")
        )
        states: list[dict[str, Any]] = fn["computation"]["states"]
        assert {s["role"] for s in states} == {"weight", "bias"}
        assert {(s["type"]["device"], s["type"]["dtype"]) for s in states} == {expected}
        assert bool(fn["gpu_choices"]) is can_fuse


def test_computational_ports_match_registered_torch_state(tmp_path: Path) -> None:
    """Compare native slot binding to framework declarations in one model."""
    torch: Any = pytest.importorskip("torch")
    declarations: list[str] = []
    calls: list[str] = []
    expected: dict[str, tuple[str, tuple[int, ...]]] = {}

    def layer(kind: str, *args: Any, arity: int = 1, **kwargs: Any) -> None:
        # The reference needs only state metadata. The compiler receives
        # Python text with the original constructor arguments, never objects.
        with torch.device("meta"):
            instance: Any = getattr(torch.nn, kind)(*args, **kwargs)
        i: int = len(calls)
        name: str = f"op{i}"
        package: str = ("torch.nn", "torch.nn.modules", type(instance).__module__)[
            i % 3
        ]
        options: list[str] = [repr(v) for v in args]
        options.extend(f"{k}={v!r}" for k, v in kwargs.items())
        declarations.append(f"self.{name} = {package}.{kind}({', '.join(options)})")
        inputs: str = ", ".join(f"xs[{i}][{j}]" for j in range(arity))
        calls.append(f"self.{name}({inputs})")
        for role, value in instance.named_parameters():
            expected[f"{name}.{role}"] = ("parameter", tuple(value.shape))
        for role, value in instance.named_buffers():
            # A training counter is not an eval-mode activation input.
            if role != "num_batches_tracked":
                expected[f"{name}.{role}"] = ("buffer", tuple(value.shape))

    for bias in (False, True):
        layer("Linear", 4, 8, bias=bias)
        layer("Bilinear", 4, 3, 8, arity=2, bias=bias)
        layer("LayerNorm", (3, 2), bias=bias)
        layer("GroupNorm", 2, 8, affine=bias)
        if hasattr(torch.nn, "RMSNorm"):
            layer("RMSNorm", 12, elementwise_affine=bias)
        for cell in ("LSTMCell", "RNNCell", "GRUCell"):
            layer(cell, 12, 8, bias=bias)
        for k, v, add in product((None, 16), (None, 4), (True, False)):
            layer(
                "MultiheadAttention",
                8,
                2,
                arity=3,
                kdim=k,
                vdim=v,
                bias=bias,
                add_bias_kv=add,
            )
        for op, rank, groups in product(
            ("Conv", "ConvTranspose"), (1, 2, 3), (1, 2, 4)
        ):
            for kernel in (3, tuple(range(2, rank + 2))):
                layer(f"{op}{rank}d", 4, 8, kernel, groups=groups, bias=bias)
        for norm in ("BatchNorm1d", "BatchNorm2d", "InstanceNorm3d", "SyncBatchNorm"):
            for track in (False, True):
                layer(norm, 6, affine=bias, track_running_stats=track)
    layer("Embedding", 32, 16)
    layer("EmbeddingBag", 32, 16)
    layer("PReLU", 8)

    path: Path = tmp_path / "slots.py"
    path.write_text(
        "import torch\nclass Slots(torch.nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n        "
        + "\n        ".join(declarations)
        + "\n    def forward(self, xs):\n        return ("
        + ", ".join(calls)
        + ")\n",
        encoding="utf-8",
    )
    report: dict[str, Any] = compile_files(
        path, entry="Slots", stage="optimize", backend="torch"
    )
    graph: dict[str, Any] = next(
        fn["computation"]
        for fn in report["optimization"]["functions"]
        if fn["symbol"].endswith(".Slots.forward")
    )
    actual: dict[str, tuple[str, tuple[int, ...]]] = {
        port["member"]: (port["kind"], tuple(map(int, port["type"]["shape"])))
        for port in graph["states"]
    }
    assert len(graph["calls"]) == len(calls)
    assert len(graph["states"]) == len(expected)
    assert actual == expected
