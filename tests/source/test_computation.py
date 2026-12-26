"""Semantic identities that matter before selecting or publishing a backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir

Record = dict[str, Any]


def _function(report: Record, symbol: str = "model.Net.forward") -> Record:
    return next(
        fn for fn in report["optimization"]["functions"] if fn["symbol"] == symbol
    )


def test_forwarding_calls_share_math_but_keep_their_own_observations(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(
        """from torch import nn
class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(17, 31, bias=False)
    def forward(self, x):
        h = self.affine(x)
        return h
class Outer(nn.Module):
    def __init__(self):
        super().__init__()
        self.child = Inner()
    def forward(self, value):
        return self.child(value)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Outer(), nn.GELU(approximate='tanh'))
    def forward(self, x):
        return self.layers(x)
""",
        encoding="utf-8",
    )
    saved: Record = compile_files(path, project_root=tmp_path)
    path.unlink()
    report: Record = from_ir(
        saved,
        stage="optimize",
        entry="Net",
        inputs={"x": [3, 17]},
        semantics="numerical",
    )
    fn: Record = _function(report)
    logical: list[Record] = fn["blocks"][0]["instructions"]
    call: Record = next(t for t in logical if t["op"] == "call_module")
    assert call["effect"] == "opaque"
    graph: Record = fn["computation"]
    first: Record = next(t for t in graph["steps"] if t["op"] == "linear")
    assert first["origin"] == call["id"]
    assert first["member"] == "layers[0].child.affine"
    assert [w["forward"] for w in first["wrappers"]] == [
        "model.Outer.forward",
        "model.Inner.forward",
    ]
    assert first["type"]["shape"] == ["3", "31"]
    assert [(s["member"], s["role"]) for s in graph["states"]] == [
        ("layers[0].child.affine.weight", "weight")
    ]
    assert any(c["members"] == [first["id"], call["id"]] for c in fn["gpu_choices"])
    assert len({f["symbol"] for f in report["optimization"]["functions"]}) == 3


def test_explicit_and_implicit_state_share_the_same_computational_cuts(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    source: str = """from torch import nn
from torch.nn import functional as F
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.proj = nn.Linear(128, 256, bias=False)
        self.gate = nn.GELU(approximate='tanh')
    def forward(self, x, y):
        return {expression}
"""

    def cuts(expression: str) -> set[tuple[str, ...]]:
        path.write_text(source.format(expression=expression), encoding="utf-8")
        report: Record = compile_files(
            path,
            project_root=tmp_path,
            stage="optimize",
            entry="Net",
            inputs={"x": [8, 128], "y": [8, 128]},
            semantics="numerical",
            frozen=True,
        )
        fn: Record = _function(report)
        graph: Record = fn["computation"]
        if "self.proj.bias" in expression:
            absent: Record = next(s for s in graph["states"] if s["role"] == "bias")
            assert absent["absent"] and not absent["implicit"]
        ids: dict[int, str] = {
            t["id"]: t["op"]
            for b in graph.get("blocks", fn["blocks"])
            for t in b["instructions"]
        }
        return {tuple(ids[i] for i in c["members"]) for c in fn["gpu_choices"]}

    residual: set[tuple[str, ...]] = cuts("self.norm(x + y)")
    assert ("add", "layer_norm") in residual
    assert (
        cuts("F.layer_norm(x+y, (128,), self.norm.weight, self.norm.bias)") == residual
    )
    activation: set[tuple[str, ...]] = cuts("self.gate(self.proj(x + y))")
    assert ("add", "linear", "gelu") in activation
    assert (
        cuts(
            "F.gelu(F.linear(x+y, self.proj.weight, self.proj.bias), approximate='tanh')"
        )
        == activation
    )


def test_inherited_workload_resolves_state_on_the_selected_receiver(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(
        """from torch import nn
class Base(nn.Module):
    def forward(self, x):
        return self.layers(x)
class Rows(Base):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))
class Image(Base):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 8, 3, 1, 1), nn.ReLU(), nn.Conv2d(8, 3, 3, 1, 1))
""",
        encoding="utf-8",
    )
    saved: Record = compile_files(path, project_root=tmp_path)
    for entry, shape, category, op in (
        ("Rows", [16, 8], "row_choices", "linear"),
        ("Image", [1, 3, 128, 128], "spatial_choices", "conv2d"),
    ):
        options: Record = {
            "entry": entry,
            "stage": "optimize",
            "inputs": {"x": shape},
            "semantics": "numerical",
            "frozen": True,
        }
        direct: Record = compile_files(path, project_root=tmp_path, **options)
        detached: Record = from_ir(saved, **options)
        (plan,) = detached["optimization"][category]
        assert direct["optimization"][category] == [plan]
        assert plan["symbol"] == "model.Base.forward"
        body: Record = _function(detached, plan["symbol"])["computation"]
        assert {step["op"] for step in body["steps"]} == {op, "relu"}
        assert detached["program"] == saved["program"]


def test_receiver_resolution_crosses_helpers_and_sequential_children(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(
        """from torch import nn
class Base(nn.Module):
    def encode(self, x):
        return self.project(x)
    def forward(self, x):
        return self.encode(x)
class Child(Base):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(8, 16)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(Child(), nn.ReLU())
    def forward(self, x):
        return self.path(x)
""",
        encoding="utf-8",
    )
    saved: Record = compile_files(path, project_root=tmp_path)
    path.unlink()
    report: Record = from_ir(saved, stage="optimize", entry="Net", inputs={"x": [7, 8]})
    helper: Record = _function(report, "model.Base.encode")["computation"]
    (linear,) = helper["steps"]
    assert linear["member"] == "project" and linear["op"] == "linear"
    assert linear["type"]["shape"] == ["7", "16"]
    assert linear["receiver"] == "self.project"
    assert {read["receiver"] for read in helper["states"]} == {
        "self.project.weight",
        "self.project.bias",
    }
    assert all(
        step["type"]["shape"] == ["7", "16"]
        for step in _function(report)["computation"]["steps"]
    )


def test_inherited_method_joins_receivers_without_choosing_the_first(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    source: str = """from torch import nn
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Linear(8, 32)
    def forward(self, x):
        return self.transform(x)
class Left(Base):
    def __init__(self):
        super().__init__()
        self.transform = nn.Linear(8, 24)
class Right(Base):
    def __init__(self):
        super().__init__()
        self.transform = nn.LayerNorm(8)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = Left()
        self.r = Right()
    def forward(self, x):
        return {outputs}
"""
    for outputs in ("self.l(x), self.r(x)", "self.r(x), self.l(x)"):
        path.write_text(source.format(outputs=outputs))
        report: Record = compile_files(
            path,
            project_root=tmp_path,
            stage="optimize",
            entry="Net",
            inputs={"x": [7, 8]},
        )
        assert len(report["optimization"]["functions"]) == 2
        helper: Record = _function(report, "model.Base.forward")
        assert not helper["computation"]["steps"]
        assert {
            call["receiver"]: call["members"]["transform.weight"]["shape"]
            for call in report["linkage"]["calls"]
            if call["target"] == "model.Base.forward"
        } == {"self.l": ["24", "8"], "self.r": ["8"]}


def test_virtual_helpers_keep_possible_edges_to_only_the_live_overrides(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(
        """from torch import nn
class Base(nn.Module):
    def forward(self, x): return self.activate(x)
    def activate(self, x): return x.abs()
class Positive(Base):
    def activate(self, x): return x.relu()
class Smooth(Base):
    def activate(self, x): return x.sigmoid()
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Positive(), Smooth())
    def forward(self, x): return self.layers(x)
"""
    )
    report: Record = compile_files(
        path, project_root=tmp_path, stage="link", entry="Net", inputs={"x": [3, 5]}
    )
    edges: list[Record] = [
        call
        for call in report["linkage"]["calls"]
        if call["caller"] == "model.Base.forward" and call["target"]
    ]
    assert {edge["target"] for edge in edges} == {
        "model.Positive.activate",
        "model.Smooth.activate",
    }
    assert all(edge["possible"] for edge in edges)
    assert len({edge["origin"] for edge in edges}) == 1
    assert "model.Base.activate" not in {
        body["symbol"] for body in report["linkage"]["functions"]
    }
