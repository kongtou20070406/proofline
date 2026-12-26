"""Model container slots bind to definitions; iteration stays symbolic."""

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir


@pytest.mark.parametrize(
    "contents, count",
    [
        ("[Block(width) for _ in range(depth)]", "depth"),
        ("Block(width) for i in range(depth)", "depth"),
        ("[Block(width), Block(width)]", "2"),
    ],
)
def test_shared_block_definition(tmp_path: Path, contents: str, count: str) -> None:
    (tmp_path / "blocks.py").write_text(
        """import torch.nn as nn
class Block(nn.Module):
    def __init__(self, width):
        self.proj = nn.Linear(width, width)
    def forward(self, x):
        return self.proj(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "model.py").write_text(
        f"""from blocks import Block
import torch.nn as nn
class Stack(nn.Module):
    def __init__(self, depth=128, width=512):
        self.layers = nn.ModuleList({contents})
    def forward(self, x):
        for block in self.layers:
            x = block(x)
        return self.layers[0](x)
""",
        encoding="utf-8",
    )
    image: dict[str, Any] = compile_files([tmp_path])
    linked: dict[str, Any] = from_ir(image, stage="link", entry="model.Stack")
    fn: dict[str, Any] = next(
        f for f in image["program"]["functions"] if f["symbol"] == "model.Stack.forward"
    )
    ops: dict[str, Any] = {t["op"]: t for t in fn["terms"]}
    assert ops["loop"]["attributes"]["trip_count"] == count
    assert ops["iterate"]["attributes"]["name"] == "block"
    assert ops["iterate"]["attributes"]["module_slot"] == "layers[*]"
    calls: list[dict[str, Any]] = [
        c for c in linked["linkage"]["calls"] if c["target"] == "blocks.Block.forward"
    ]
    assert [c["receiver"] for c in calls] == ["self.layers[*]", "self.layers[0]"]
    assert (
        sum(
            f["symbol"] == "blocks.Block.forward" for f in image["program"]["functions"]
        )
        == 1
    )


def test_heterogeneous_list_dictionary_and_indirect_calls(tmp_path: Path) -> None:
    source: str = """import torch.nn as nn
class A(nn.Module):
    def forward(self, x):
        return x
class B(nn.Module):
    def forward(self, x):
        return x * x
class Dispatch(nn.Module):
    def __init__(self):
        self.routes = nn.ModuleDict({'one': A(), 'two': B()})
        self.blocks = nn.ModuleList([B(), A()])
    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        z = x.relu
        return self.routes["two"](self.blocks[1](z()))
"""
    (tmp_path / "dispatch.py").write_text(source, encoding="utf-8")
    linked: dict[str, Any] = compile_files([tmp_path], stage="link", entry="Dispatch")
    calls: list[dict[str, Any]] = linked["linkage"]["calls"]
    assert {
        c["receiver"]: c["target"]
        for c in calls
        if c["target"] and not c.get("possible")
    } == {
        "self.blocks[1]": "dispatch.A.forward",
        'self.routes["two"]': "dispatch.B.forward",
    }
    # The indirect loop has two potential callees, distinct from the fixed slots.
    assert {(c["receiver"], c["target"]) for c in calls if c.get("possible")} == {
        ("self.blocks[*]", "dispatch.A.forward"),
        ("self.blocks[*]", "dispatch.B.forward"),
    }
    fn: dict[str, Any] = next(
        f
        for f in linked["program"]["functions"]
        if f["symbol"].endswith("Dispatch.forward")
    )
    terms: dict[int, Any] = {t["id"]: t for t in fn["terms"]}
    assert [
        terms[t["inputs"][0]]["op"]
        for t in fn["terms"]
        if t["attributes"].get("indirect") == "true"
    ] == ["iterate", "attribute"]


def test_static_paths_separate_lexical_receiver_and_declared_state(
    tmp_path: Path,
) -> None:
    (tmp_path / "blocks.py").write_text(
        """from collections import OrderedDict
from torch import nn

def make(width):
    return nn.Sequential(OrderedDict([
        ("up", nn.Linear(width, 2 * width, False)),
        ("act", nn.GELU("tanh")),
    ]))

class Inner(nn.Module):
    def __init__(self, width):
        self.net = make(width)
"""
    )
    (tmp_path / "model.py").write_text(
        """from blocks import Inner
from torch import nn
class Stack(nn.Module):
    def __init__(self):
        self.parts = nn.ModuleList([Inner(11)])
        self.head = nn.Module()
        self.head.act = nn.ReLU(False)
    def forward(self, x, i):
        block = self.parts[0]
        a = block.net.up(x)
        b = self.parts[-1].net[-1](a)
        c = self.head.act(b)
        d = self.parts[0].net[0].weight
        return c, d, self.parts[i](x)
"""
    )
    program: dict[str, Any] = compile_files(tmp_path)["program"]
    inner: dict[str, Any] = next(
        m for m in program["models"] if m["symbol"] == "blocks.Inner"
    )
    fields: dict[str, Any] = {m["name"]: m for m in inner["members"]}
    assert fields["net"]["attributes"]["factory"] == "blocks.make"
    assert fields["net[0]"]["attributes"]["bias"] == "False"
    assert fields["net[1]"]["attributes"]["approximate"] == '"tanh"'
    forward: dict[str, Any] = next(
        f for f in program["functions"] if f["symbol"] == "model.Stack.forward"
    )
    calls: list[dict[str, Any]] = [
        t for t in forward["terms"] if t["op"] == "call_module"
    ]
    assert [(t["receiver"], t["attributes"]["member"]) for t in calls] == [
        ("block.net.up", "parts[0].net[0]"),
        ("self.parts[-1].net[-1]", "parts[0].net[1]"),
        ("self.head.act", "head.act"),
    ]
    assert calls[0]["attributes"]["binding"] == "block.net.up"
    state: dict[str, Any] = next(
        t for t in forward["terms"] if t["attributes"].get("kind") == "parameter"
    )
    assert state["attributes"]["member"] == "parts[0].net[0]"
    assert state["attributes"]["name"] == "weight"
    assert state["receiver"] == "self.parts[0].net[0]"
    assert any(t["attributes"].get("indirect") for t in forward["terms"])


def test_repeated_containers_keep_nested_slots_and_iteration_binding(
    tmp_path: Path,
) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn

class Stack(nn.Module):
    def __init__(self, width=8, depth=6):
        self.stages = nn.ModuleList(
            nn.Sequential(nn.LayerNorm((width,)), nn.Sequential(
                nn.Linear(width, width), nn.Softmax(-1),
            )) for _ in range(depth)
        )
    def forward(self, x):
        for i, stage in enumerate(self.stages):
            x = stage(x)
        return x
"""
    )
    image: dict[str, Any] = compile_files(tmp_path)
    model: dict[str, Any] = image["program"]["models"][0]
    fields: dict[str, dict[str, str]] = {
        m["name"]: m["attributes"] for m in model["members"]
    }
    assert fields["stages"]["length"] == "depth"
    assert fields["stages[*]"]["length"] == "2"
    assert fields["stages[*][0]"]["normalized_rank"] == "1"
    assert fields["stages[*][1]"]["length"] == "2"
    assert fields["stages[*][1][1]"]["dim"] == "-1"
    linked: dict[str, Any] = from_ir(image, stage="link", entry="Stack")
    forward: dict[str, Any] = next(
        f for f in linked["program"]["functions"] if f["symbol"].endswith(".forward")
    )
    terms: dict[str, Any] = {op["op"]: op for op in forward["terms"]}
    assert terms["loop"]["attributes"]["member"] == "stages"
    assert terms["loop"]["attributes"]["trip_count"] == "depth"
    assert terms["call_module"]["attributes"]["binding"] == "stage"
    assert terms["call_module"]["attributes"]["member"] == "stages[*]"


def test_unknown_iteration_options_remain_distinct_from_defaults(
    tmp_path: Path,
) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
class Stack(nn.Module):
    def __init__(self):
        layers = [nn.Linear(8, 8), nn.GELU()]
        self.pipeline = nn.Sequential(*layers)
        self.alternating = nn.ModuleList([nn.GELU(), nn.GELU(approximate='tanh')])
        self.mixed = nn.ModuleList([nn.Linear(8, 8, False), nn.Linear(8, 8)])
    def forward(self, x):
        for activation in self.alternating:
            x = activation(x)
        return self.pipeline(x)
"""
    )
    model: dict[str, Any] = compile_files(tmp_path)["program"]["models"][0]
    fields: dict[str, Any] = {m["name"]: m for m in model["members"]}
    assert fields["pipeline[1]"]["target"] == "torch.nn.GELU"
    assert "approximate" not in fields["alternating[0]"]["attributes"]
    assert fields["alternating[*]"]["attributes"]["approximate"] == ""
    assert fields["mixed[*]"]["attributes"]["bias"] == ""
    assert fields["mixed[*]"]["attributes"]["out_features"] == "8"


def test_composed_slots_are_bound_once_and_relinked_by_address(tmp_path: Path) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
class Stack(nn.Module):
    def __init__(self):
        self.trunk = nn.Sequential(
            *(nn.Linear(i, o) for i, o in [(8, 16), (16, 12)]),
            *(nn.Linear(12, 12) for _ in range(3)),
            nn.GELU(),
        )
        self.end = nn.Sequential()
        self.end.add_module("last", nn.ReLU())
        self.end.add_module("last", nn.Linear(12, 4))
        self.operations = nn.ModuleList([nn.Tanh(), nn.Identity()])
        self.operations[-1] = nn.SiLU()
        self.activation = self.operations[1]
    def forward(self, x):
        return self.end(self.activation(self.trunk(x)))
"""
    )
    image: dict[str, Any] = compile_files(tmp_path)
    declarations: list[dict[str, Any]] = image["program"]["models"][0]["members"]
    fields: dict[str, Any] = {m["name"]: m for m in declarations}
    assert len(fields) == len(declarations)
    assert fields["trunk"]["attributes"]["run.2"] == "3"
    assert fields["trunk"]["attributes"]["length"] == "6"
    assert fields["trunk[5]"]["target"] == "torch.nn.GELU"
    assert fields["end"]["attributes"]["length"] == "1"
    assert fields["end[0]"]["target"] == "torch.nn.Linear"
    assert fields["operations[1]"]["target"] == "torch.nn.SiLU"
    assert fields["activation"]["attributes"]["alias"] == "operations[1]"
    study: dict[str, Any] = from_ir(
        image, stage="link", entry="Stack", inputs={"x": [2, 8]}
    )
    facts: list[dict[str, Any]] = study["linkage"]["functions"][0]["facts"]
    assert facts[-2]["type"]["shape"] == ["2", "4"]
