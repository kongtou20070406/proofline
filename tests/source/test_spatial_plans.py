"""Receptive fields travel with the computation, independently of the source."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir, from_spec, from_trace

Record = dict[str, Any]

_MODEL: str = """from torch import nn
from torch.nn import functional as F

class Image(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv2d(3, 32, 3, padding=1),
            nn.Conv2d(32, 3, 3, padding=1),
        ])

    def forward(self, x):
        {body}
"""

_OPTIONS: Record = {
    "stage": "optimize",
    "inference": True,
    "semantics": "numerical",
    "objective": "memory",
}


def _strip_locations(obj: Any) -> None:
    if isinstance(obj, dict):
        if "location" in obj:
            obj["location"] = None
        for value in obj.values():
            _strip_locations(value)
    if isinstance(obj, list):
        for value in obj:
            _strip_locations(value)


def test_composed_cost_uses_the_receiving_slot_for_each_convolution(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "components.py"
    source.write_text("""from torch import nn
class Unit(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Conv2d(3, width, 3, padding=1)
        self.down = nn.Conv2d(width, 3, 3, padding=1)
    def forward(self, x):
        return self.down(self.up(x).relu())

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Unit(8)
        self.second = Unit(32)
    def forward(self, x):
        return self.second(self.first(x))
""")
    report: Record = compile_files(
        source, entry="Stack", inputs={"x": [1, 3, 47, 19]}, **_OPTIONS
    )
    (plan,) = [
        p
        for p in report["optimization"]["spatial_choices"]
        if p["symbol"] == "components.Stack.forward"
    ]
    assert [op["member"] for op in plan["convolutions"]] == [
        "first.up",
        "first.down",
        "second.up",
        "second.down",
    ]
    # Each hidden channel contributes two 3x3 RGB convolutions and one ReLU.
    assert plan["original"]["work"] == 47 * 19 * (8 + 32) * (2 * 2 * 3 * 9 + 1)


def test_same_strip_costs_with_aliases_detached_ir_and_functional_spec(
    tmp_path: Path,
) -> None:
    image: list[int] = [2, 3, 63, 31]
    source: Path = tmp_path / "image.py"
    costs: list[list[Record]] = []
    for body in (
        "return self.layers[1](self.layers[0](x).relu())",
        (
            "stem = self.layers[0]\n        first = stem(x)\n"
            "        middle = F.relu(input=first)\n        return self.layers[1](middle)"
        ),
    ):
        source.write_text(_MODEL.format(body=body))
        saved: Record = compile_files(source)
        settings: Record = dict(_OPTIONS, entry="Image", inputs={"x": image})
        compiled: Record = compile_files(source, **settings)
        plans: list[Record] = compiled["optimization"]["spatial_choices"]
        assert len(plans) == 1
        _strip_locations(saved["program"])
        saved.update(files=[], classes=[], diagnostics=[])
        detached: Record = from_ir(saved, **settings)
        assert detached["optimization"]["spatial_choices"] == plans
        costs.append(plans[0]["alternatives"])

    spec: Record = {
        "name": "photo",
        "inputs": {"image": image},
        "parameters": {"up": [32, 3, 3, 3], "down": [3, 32, 3, 3]},
        "nodes": [
            {
                "name": "x",
                "op": "conv2d",
                "inputs": ["image", "up"],
                "attributes": {"padding": 1},
            },
            {"name": "a", "op": "relu", "inputs": ["x"]},
            {
                "name": "result",
                "op": "conv2d",
                "inputs": ["a", "down"],
                "attributes": {"padding": 1},
            },
        ],
        "outputs": ["result"],
    }
    (functional,) = from_spec(spec, **_OPTIONS)["optimization"]["spatial_choices"]
    assert functional["before"] == functional["after"] == 2
    assert len(functional["origins"]) == 3
    assert costs[0] == costs[1] == functional["alternatives"]

    def conv(
        node: int, parent: int | None, x: list[int], y: list[int], name: str
    ) -> Record:
        return {
            "id": node,
            "name": "aten.convolution.default",
            "attrs": {
                "input_parents": [parent, None],
                "operand_is_param": [False, True],
                "operand_names": ["image", name],
                "in_shapes": [x, [y[1], x[1], 3, 3]],
                "out_shape": y,
                "padding": [1, 1],
                "stride": [1, 1],
                "groups": 1,
                "dilation": [1, 1],
                "transposed": False,
            },
        }

    activation: list[int] = [2, 32, 63, 31]
    trace: Record = {
        "name": "photo",
        "nodes": [
            conv(0, None, image, activation, "up"),
            {
                "id": 1,
                "name": "aten.relu.default",
                "attrs": {
                    "input_parents": [0],
                    "in_shapes": [activation],
                    "out_shape": activation,
                },
            },
            conv(2, 1, activation, image, "down"),
        ],
        "notes": {"output_node_ids": [2]},
    }
    (observed,) = from_trace(trace, **_OPTIONS)["optimization"]["spatial_choices"]
    assert observed["convolutions"] == functional["convolutions"]
    assert observed["alternatives"] == functional["alternatives"]
