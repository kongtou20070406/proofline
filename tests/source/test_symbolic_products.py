"""Use the same symbolic product plan with a checkout, IR alone, and other dialects."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace

Record = dict[str, Any]


@pytest.mark.parametrize("op", ["mm", "matmul", "bmm"])
def test_shape_predicate_survives_frontend_and_checkout(
    tmp_path: Path, op: str
) -> None:
    prefix: list[int | str] = ["B"] if op == "bmm" else []
    x: list[int | str] = [*prefix, "M", 8]
    weights: list[int | str] = [*prefix, 8, 64]
    readout: list[int | str] = [*prefix, 64, 8]
    inputs: Record = {"x": x, "up": weights, "down": readout}
    settings: Record = {
        "stage": "optimize",
        "semantics": "algebraic",
        "backend": "torch",
    }
    path: Path = tmp_path / "model.py"
    path.write_text(
        f"""import torch

def project(a, b):
    return torch.{op}(a, b)

class Chain(torch.nn.Module):
    def forward(self, x, up, down):
        hidden = project(x, up)
        return hidden.{op}(down)
""",
        encoding="utf-8",
    )
    source: Record = compile_files(path, entry="Chain", inputs=inputs, **settings)
    image: Record = json.loads(json.dumps(compile_files(path)))
    path.unlink()
    detached: Record = from_ir(image, entry="Chain", inputs=inputs, **settings)
    assert (
        detached["optimization"]["product_choices"]
        == source["optimization"]["product_choices"]
    )
    (proposal,) = detached["optimization"]["product_choices"]
    assert proposal["absorbed_calls"] == [proposal["inner"]]
    assert proposal["selection"] == {
        "kind": "predicate",
        "fallback": "improve",
        "overrides": [],
    }
    assert source["deployment"]["decisions"][0]["selected"] == "shape_dispatch"

    spec: Record = {
        "name": "chain",
        "inputs": inputs,
        "nodes": [
            {"name": "h", "op": op, "inputs": ["x", "up"]},
            {"name": "y", "op": op, "inputs": ["h", "down"]},
        ],
        "outputs": ["y"],
    }
    intermediate: list[int | str] = [*prefix, "M", 64]
    trace: Record = {
        "name": "chain",
        "nodes": [
            {
                "id": 31,
                "name": f"aten.{op}.default",
                "attrs": {
                    "input_parents": [None, None],
                    "in_shapes": [x, weights],
                    "out_shape": intermediate,
                },
            },
            {
                "id": 79,
                "name": f"aten.{op}.default",
                "attrs": {
                    "input_parents": [31, None],
                    "in_shapes": [intermediate, readout],
                    "out_shape": x,
                },
            },
        ],
        "notes": {"output_node_ids": [79]},
    }
    for report in (from_spec(spec, **settings), from_trace(trace, **settings)):
        (rotation,) = report["optimization"]["product_choices"]
        assert rotation["op"] == proposal["op"] == op
        assert rotation["left"] is proposal["left"] is True
        assert rotation["selection"] == proposal["selection"]
    assert not from_spec(spec, stage="optimize", semantics="exact")["optimization"][
        "product_choices"
    ]


def test_shared_edges_price_the_same_helper_before_publication(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    src: Path = tmp_path / "src"
    src.mkdir()
    path: Path = src / "model.py"
    path.write_text(
        """from torch import nn

def project(x, weight):
    return x @ weight

class Unit(nn.Module):
    def forward(self, x, up, down):
        return project(x, up) @ down

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Unit()
    def forward(self, x, y, up, down):
        return self.layer(x, up, down), self.layer(y, up, down)
""",
        encoding="utf-8",
    )
    image: Record = compile_files(path)
    options: Record = {
        "entry": "Net",
        "stage": "optimize",
        "backend": "torch",
        "semantics": "algebraic",
    }
    inputs: Record = {"x": [2, 8], "y": [4, 32, 8], "up": [8, 64], "down": [64, 8]}
    detached: Record = from_ir(image, inputs=inputs, **options)
    (table,) = detached["optimization"]["product_choices"]
    assert table["selection"]["kind"] == "linked"
    (group,) = table["selection"]["groups"]
    assert group["shapes"] == [[[4, 32, 8], [8, 64], [64, 8]]]
    assert [tuple(pair) for pair in group["steps"]] == [(1, 2), (0, 3)]
    exported: Path = tmp_path / "out"
    published: Record = from_ir(
        image, project_root=src, emit_source=exported, inputs=inputs, **options
    )
    assert published["optimization"]["product_choices"] == [table]
    layer: Any = runpy.run_path(str(exported / "model.py"))["Net"]()
    rng: Any = torch.Generator().manual_seed(7)
    x, y, up, down = [torch.randn(*dims, generator=rng) for dims in inputs.values()]
    small, large = layer(x, y, up, down)
    torch.testing.assert_close(small, (x @ up) @ down, rtol=0, atol=0)
    torch.testing.assert_close(large, y @ (up @ down), rtol=0, atol=0)

    # Different ranks, one physically preferable tree; no dispatch table.
    inputs["x"] = [64, 8]
    fixed: Record = from_ir(image, inputs=inputs, **options)
    (rotation,) = fixed["optimization"]["product_choices"]
    assert rotation["selection"]["kind"] == "fixed"
    assert rotation["selection"]["steps"] == group["steps"]
    # A fully concrete definition is owned by tensor SSA, not repriced.
    inputs["y"] = inputs["x"]
    concrete: Record = from_ir(image, inputs=inputs, **options)["optimization"]
    assert not concrete["product_choices"]
    assert any(
        edit["action"] == "reassociate"
        for fn in concrete["functions"]
        for edit in fn["edits"]
    )


def test_linked_price_counts_every_visit_including_original_orders(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from torch import nn
class Unit(nn.Module):
    def forward(self, x, up, down):
        return x @ up @ down
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = Unit()
    def forward(self, left, right, large, up, down):
        return self.layer(left, up, down), self.layer(right, up, down), self.layer(large, up, down)
""",
        encoding="utf-8",
    )
    inputs: Record = {
        "left": [2, 8],
        "right": [2, 8],
        "large": [128, 8],
        "up": [8, 64],
        "down": [64, 8],
    }
    site: str = "model.Unit.forward:5"
    prices: Record = {
        f"{site}@2,8,64,8": {"original": 4, "reassociate": 6},
        f"{site}@128,8,64,8": {"original": 16, "reassociate": 7},
    }
    result: Record = compile_files(
        model,
        project_root=tmp_path,
        entry="Net",
        inputs=inputs,
        stage="optimize",
        backend="torch",
        semantics="algebraic",
        profile={"measurements": prices},
    )
    (plan,) = result["optimization"]["product_choices"]
    assert plan["saving_us"] == 3  # (0 + 0 + 9) / 3
    assert plan["original"]["work"] == (2 * 4096 + 262144) / 3
    assert plan["cost"]["work"] == (2 * 4096 + 24576) / 3
    # The unchanged two-row calls now own the largest intermediate.
    assert plan["cost"]["peak_bytes"] == 2 * 64 * 4
    (decision,) = result["deployment"]["decisions"]
    assert decision["calls"] == 3
    assert decision["selected"] == "shape_dispatch"
    assert decision["peak_saving_bytes"] == 128 * 64 * 4 - 2 * 64 * 4


def test_linked_trees_choose_complete_schedules_for_repeated_operands(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    src: Path = tmp_path / "input"
    src.mkdir()
    path: Path = src / "model.py"
    path.write_text(
        """from torch import nn

class Shared(nn.Module):
    def forward(self, x, weight, down):
        first = x @ weight
        return (first @ weight) @ down

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.chain = Shared()
    def forward(self, a, b, c, weight, down):
        return self.chain(a, weight, down), self.chain(b, weight, down), self.chain(c, weight, down)
""",
        encoding="utf-8",
    )
    opts: Record = {
        "entry": "Model",
        "inputs": {
            "a": [2, 4],
            "b": [7, 4],
            "c": [31, 4],
            "weight": [4, 4],
            "down": [4, 8],
        },
        "stage": "optimize",
        "semantics": "algebraic",
        "backend": "torch",
    }
    out: Path = tmp_path / "published"
    report: Record = compile_files(path, project_root=src, emit_source=out, **opts)
    (plan,) = report["optimization"]["product_choices"]
    assert plan["inputs"][1] == plan["inputs"][2]
    assert len(plan["members"]) == 3 and len(plan["inputs"]) == 4
    schedules: dict[int, list[tuple[int, int]]] = {
        shapes[0][0]: [tuple(step) for step in group["steps"]]
        for group in plan["selection"]["groups"]
        for shapes in group["shapes"]
    }
    assert schedules == {
        7: [(1, 2), (0, 4), (5, 3)],
        31: [(1, 2), (4, 3), (0, 5)],
    }
    image: Record = compile_files(path)
    path.unlink()
    assert from_ir(image, **opts)["optimization"]["product_choices"] == [plan]
    published: Any = runpy.run_path(str(out / "model.py"))["Shared"]()
    generator: Any = torch.Generator().manual_seed(938)
    w: Any = torch.randn(4, 4, generator=generator)
    d: Any = torch.randn(4, 8, generator=generator)
    # A size absent from the finite domain uses the original order.
    for rows in (2, 7, 31, 16):
        x: Any = torch.randn(rows, 4, generator=generator)
        expected: Any = (
            x @ ((w @ w) @ d)
            if rows == 31
            else (x @ (w @ w)) @ d
            if rows == 7
            else ((x @ w) @ w) @ d
        )
        torch.testing.assert_close(published(x, w, d), expected, rtol=0, atol=0)


def test_open_tree_exposes_both_rotations_and_dispatches_once(tmp_path: Path) -> None:
    torch: Any = pytest.importorskip("torch")
    src: Path = tmp_path / "input"
    src.mkdir()
    path: Path = src / "model.py"
    path.write_text(
        """from torch import nn
class Balanced(nn.Module):
    def forward(self, a, b, c, d):
        return (a @ b) @ (c @ d)
""",
        encoding="utf-8",
    )
    out: Path = tmp_path / "out"
    report: Record = compile_files(
        path,
        project_root=src,
        emit_source=out,
        entry="Balanced",
        stage="optimize",
        semantics="algebraic",
        backend="torch",
    )
    rotations: list[Record] = report["optimization"]["product_choices"]
    assert {row["left"] for row in rotations} == {True, False}
    (selected,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["selected"] == "shape_dispatch"
    ]
    (plan,) = [row for row in rotations if row["members"] == selected["origins"]]
    layer: Any = runpy.run_path(str(out / "model.py"))["Balanced"]()
    generator: Any = torch.Generator().manual_seed(938)
    a, b, c, d = [
        torch.randn(m, n, generator=generator)
        for m, n in [(16, 2), (2, 8), (8, 2), (2, 32)]
    ]
    expected: Any = a @ (b @ (c @ d)) if plan["left"] else ((a @ b) @ c) @ d
    torch.testing.assert_close(layer(a, b, c, d), expected, rtol=0, atol=0)
