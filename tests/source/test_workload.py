"""One static definition, multiple concrete receiver and invocation shapes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def _function(linked: Document, suffix: str) -> Document:
    return next(
        row for row in linked["linkage"]["functions"] if row["symbol"].endswith(suffix)
    )


def _shapes(linked: Document, suffix: str) -> list[list[str] | None]:
    return [t["type"]["shape"] for t in _function(linked, suffix)["facts"]]


def test_sequential_calls_share_a_definition_and_keep_distinct_shapes(
    tmp_path: Path,
) -> None:
    (tmp_path / "projection.py").write_text(
        """import torch
from torch import nn
class Project(nn.Module):
    def __init__(self, adj, k, n):
        self.mix = adj + torch.eye(adj.size(0))
        degree = torch.diag(torch.sum(adj, 1)).inverse().sqrt()
        self.mix = degree @ self.mix @ degree
        self.w = nn.Parameter(torch.randn(k, n))
        raise RuntimeError("an analysis must never instantiate a module")
    def forward(self, x):
        return torch.relu((self.mix @ x) @ self.w)
"""
    )
    (tmp_path / "net.py").write_text(
        """from torch import nn
from projection import Project
class Net(nn.Module):
    def __init__(self, a, width=128, hidden=32, out=8):
        self.up = Project(a, width, hidden)
        self.down = Project(a, hidden, out)
    def forward(self, x):
        return self.down(self.up(x))
"""
    )
    image: Document = compile_files(tmp_path)
    linked: Document = from_ir(
        image,
        stage="link",
        entry="Net",
        inputs={"x": ["M", 128]},
        members={"a": ["M", "M"]},
        bindings={"M": 512, "hidden": 16},
    )
    calls: list[Document] = [e for e in linked["linkage"]["calls"] if e["target"]]
    assert [call["members"]["w"]["shape"] for call in calls] == [
        ["128", "16"],
        ["16", "8"],
    ]
    assert calls[0]["members"]["mix"]["shape"] == ["512", "512"]
    assert calls[1]["inputs"]["x"]["shape"] == ["512", "16"]
    assert _shapes(linked, "Net.forward")[calls[1]["site"]] == ["512", "8"]
    assert _function(linked, "Project.forward")["inputs"]["x"]["shape"] == [
        "512",
        "x_axis1",
    ]
    # A constructor tensor, a class member and an instance member are three
    # independently usable entry points for the same query.
    other: Document = from_ir(
        linked,
        stage="link",
        entry="Net",
        inputs={"x": [40, 128]},
        members={"Project.mix": [40, 40], "down.w": [32, 7]},
    )
    assert _shapes(other, "Net.forward")[calls[1]["site"]] == ["40", "7"]
    assert other["program"] == image["program"]


def test_nested_linear_arguments_and_tuple_selection(tmp_path: Path) -> None:
    (tmp_path / "wrap.py").write_text(
        """import torch as t
from torch.nn import Linear as Dense, Module
class Wrapper(Module):
    def __init__(self, base, rank=4):
        self.proj = base
        self.u = t.nn.Parameter(t.zeros(rank, base.in_features))
        self.v = t.nn.Parameter(t.zeros(base.out_features, rank))
    def forward(self, x):
        return self.proj(x) + ((self.v @ self.u) @ x.T).T
class Net(Module):
    def __init__(self, dim=128):
        self.a = Wrapper(Dense(dim, 32, bias=False))
        self.b = Wrapper(base=Dense(32, 10))
    def forward(self, x):
        return self.b(self.a(x))
"""
    )
    linked: Document = compile_files(
        tmp_path, stage="link", entry="Net", inputs={"x": [16, 128]}
    )
    calls: list[Document] = [e for e in linked["linkage"]["calls"] if e["target"]]
    assert calls[0]["members"]["proj.weight"]["shape"] == ["32", "128"]
    assert "proj.bias" not in calls[0]["members"]
    assert calls[1]["members"]["u"]["shape"] == ["4", "32"]
    assert calls[1]["members"]["v"]["shape"] == ["10", "4"]
    assert _shapes(linked, "Net.forward")[calls[1]["site"]] == ["16", "10"]


def test_appended_layers_and_returned_rows(tmp_path: Path) -> None:
    (tmp_path / "net.py").write_text(
        """from torch import nn
class Block(nn.Module):
    def __init__(self, args):
        local = 2
        self.head_dim = args.dim // local
        self.q = nn.Linear(args.dim, self.head_dim)
        self.k = nn.Linear(args.dim, self.head_dim)
    def forward(self, x):
        q, k = self.q(x), self.k(x)
        return x
class Stack(nn.Module):
    def __init__(self, cfg):
        self.depth = cfg.depth
        self.layers = nn.ModuleList()
        for i in range(self.depth):
            self.layers.append(Block(cfg))
        self.final = nn.Sequential(nn.Linear(cfg.dim, 32), nn.ReLU())
        self.final.append(nn.Linear(32, 7))
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final(x[:, [-1], :])
"""
    )
    linked: Document = compile_files(
        tmp_path,
        stage="link",
        entry="Stack",
        inputs={"x": [2, 128, 64]},
        bindings={"cfg.dim": 64, "cfg.depth": 5},
    )
    call: Document = next(e for e in linked["linkage"]["calls"] if e["target"])
    assert (
        call["receiver"] == "self.layers[*]" and call["target"] == "net.Block.forward"
    )
    assert call["members"]["q.weight"]["shape"] == ["32", "64"]
    assert _shapes(linked, "Stack.forward")[-2] == ["2", "1", "7"]
    # Unpacking q,k borrows each value, not its producer's work.
    work: list[str] = [
        t["flops"] for t in _function(linked, "Block.forward")["facts"] if t["flops"]
    ]
    assert work == ["1048576", "1048576"]


def test_addmm_keyword_order_and_shape(tmp_path: Path) -> None:
    (tmp_path / "affine.py").write_text(
        """import torch
class Affine(torch.nn.Module):
    def forward(self, bias, x, weight):
        return torch.addmm(mat2=weight, alpha=2, input=bias, mat1=x, beta=3)
"""
    )
    linked: Document = compile_files(
        tmp_path,
        stage="link",
        entry="Affine",
        inputs={"bias": [12], "x": [5, 7], "weight": [7, 12]},
    )
    op: Document = next(
        t for t in linked["program"]["functions"][0]["terms"] if t["op"] == "addmm"
    )
    assert op["inputs"][:3] == [1, 2, 3]
    assert op["attributes"]["keywords"] == "alpha,beta"
    assert _shapes(linked, "Affine.forward")[op["id"]] == ["5", "12"]


def test_decode_window_clips_symbolic_and_concrete_sequences(tmp_path: Path) -> None:
    (tmp_path / "cache.py").write_text(
        """from torch import nn
class Tail(nn.Module):
    def forward(self, x):
        return x[..., -8::2, :]
"""
    )
    image: Document = compile_files(tmp_path)
    for length, expected in (
        ("T", "ceildiv(min(T, 8), 2)"),
        (5, "3"),
        (32, "4"),
        (0, "0"),
    ):
        linked: Document = from_ir(
            image, stage="link", entry="Tail", inputs={"x": [2, 4, length, 32]}
        )
        assert _shapes(linked, "Tail.forward")[-2] == ["2", "4", expected, "32"]


def test_static_factory_and_cnn_head(tmp_path: Path) -> None:
    (tmp_path / "layers.py").write_text(
        """import torch.nn as layers
def conv3x3(inputs, outputs, stride=1):
    'A convolution preserving spatial size by default.'
    return layers.Conv2d(inputs, outputs, kernel_size=3, stride=stride, padding=1)
"""
    )
    (tmp_path / "encoder.py").write_text(
        """from torch import nn
from layers import conv3x3 as spatial
class Encoder(nn.Module):
    def __init__(self, width=16):
        self.stem = spatial(3, outputs=width)
        self.body = nn.Sequential(
            nn.MaxPool2d(3, stride=2, padding=1, ceil_mode=True),
            spatial(width, 32, stride=2),
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Flatten(),
        )
    def forward(self, x):
        return self.body(self.stem(x))
"""
    )
    linked: Document = compile_files(
        tmp_path,
        stage="link",
        entry="Encoder",
        inputs={"x": [2, 3, 32, 31]},
        bindings={"width": 24},
    )
    shapes: list[list[str] | None] = _shapes(linked, "Encoder.forward")
    assert ["2", "24", "32", "31"] in shapes
    assert shapes[-2] == ["2", "288"]


def test_shared_sequential_returns_resolve_indexed_axes(tmp_path: Path) -> None:
    (tmp_path / "shared_seq.py").write_text(
        """from torch import nn
class Unit(nn.Module):
    def __init__(self, width, hidden, out):
        self.ffn = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, out))
    def forward(self, x):
        return self.ffn(x)
class Model(nn.Module):
    def __init__(self):
        self.a = Unit(4, 9, 7)
        self.b = Unit(7, 15, 2)
    def forward(self, x):
        return self.b(self.a(x))[:, -1:, :]
"""
    )
    linked: Document = compile_files(
        tmp_path, stage="link", entry="Model", inputs={"x": [2, 64, 4]}
    )
    calls: list[Document] = [e for e in linked["linkage"]["calls"] if e["target"]]
    shapes: list[list[str] | None] = _shapes(linked, "Model.forward")
    assert _shapes(linked, "Unit.forward")[-2] == [
        "2",
        "64",
        "state.ffn[2].weight_axis0",
    ]
    assert shapes[calls[0]["site"]] == ["2", "64", "7"]
    assert calls[1]["inputs"]["x"]["shape"] == ["2", "64", "7"]
    assert shapes[calls[1]["site"]] == ["2", "64", "2"]
    assert shapes[-2] == ["2", "1", "2"]


def test_helper_keywords_are_distinct_from_operator_option_aliases(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "example.py"
    source.write_text(
        """from torch import nn
def choose(*, dim, axis):
    return dim
class Net(nn.Module):
    def forward(self, x, y):
        return choose(axis=x, dim=y)
"""
    )
    image: Document = compile_files(source)
    source.unlink()
    linked: Document = from_ir(
        image, stage="link", entry="Net", inputs={"x": [2, 4], "y": [5, 8]}
    )
    (call,) = linked["linkage"]["calls"]
    assert call["inputs"]["axis"]["shape"] == ["2", "4"]
    assert call["inputs"]["dim"]["shape"] == ["5", "8"]
    assert _shapes(linked, "Net.forward")[call["site"]] == ["5", "8"]
