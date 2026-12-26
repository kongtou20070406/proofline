"""Model-lifetime decisions survive removal of the source tree and framework."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace

_OPTIONS: dict[str, Any] = {
    "stage": "optimize",
    "frozen": True,
    "semantics": "algebraic",
}


def _pack(report: dict[str, Any]) -> dict[str, Any]:
    (pack,) = [
        row
        for row in report["optimization"]["weight_choices"]
        if row["rule"] == "pack_projections"
    ]
    return pack


def _observed(site: int, name: str, width: int) -> dict[str, Any]:
    return {
        "id": site,
        "name": "aten.linear.default",
        "attrs": {
            "input_parents": [None, None],
            "operand_names": ["x", name],
            "operand_is_param": [False, True],
            "operand_root_ids": [1, site],
            "in_shapes": [[7, 8], [width, 8]],
            "in_strides": [[8, 1], [8, 1]],
            "in_storage_offsets": [0, 0],
            "out_shape": [7, width],
        },
    }


def test_frozen_state_has_the_same_ports_without_python(tmp_path: Path) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """from torch import nn
class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(8, 5, bias=False)
        self.k = nn.Linear(8, 9, bias=False)
    def forward(self, x):
        return self.q(x), self.k(x)
""",
        encoding="utf-8",
    )
    saved: dict[str, Any] = compile_files(source)
    direct: dict[str, Any] = compile_files(
        source, entry="Pair", inputs={"x": [7, 8]}, **_OPTIONS
    )
    source.unlink()
    spec: dict[str, Any] = {
        "name": "pair",
        "inputs": {"x": [7, 8]},
        "parameters": {"q.weight": [5, 8], "k.weight": [9, 8]},
        "nodes": [
            {"name": "q", "op": "linear", "inputs": ["x", "q.weight"]},
            {"name": "k", "op": "linear", "inputs": ["x", "k.weight"]},
        ],
        "outputs": ["q", "k"],
    }
    trace: dict[str, Any] = {
        "name": "pair",
        "nodes": [_observed(40, "q.weight", 5), _observed(41, "k.weight", 9)],
        "notes": {"output_node_ids": [40, 41]},
    }
    for report in (
        direct,
        from_ir(
            json.loads(json.dumps(saved)),
            entry="Pair",
            inputs={"x": [7, 8]},
            **_OPTIONS,
        ),
        from_spec(spec, **_OPTIONS),
        from_ir(from_spec(spec), **_OPTIONS),
        from_trace(trace, **_OPTIONS),
    ):
        plan: dict[str, Any] = _pack(report)
        assert plan["state"] == ["q.weight", "k.weight"]
        assert plan["operations"] == ["linear", "linear"]
        assert plan["channels"] == ["5", "9"]
        # Both published outputs own independent storage, including a
        # captured graph with output IDs rather than a return statement.
        assert plan["implementation"] == "split_materialized"
        assert plan["cost"]["retained_bytes"] == 8 * (5 + 9) * 4


@pytest.mark.parametrize(("scale", "merged"), [(1, True), (2, False)])
def test_addmm_scalar_contract_controls_affine_composition(
    scale: int, merged: bool
) -> None:
    spec: dict[str, Any] = {
        "inputs": {"x": [32, 4]},
        "parameters": {"up": [4, 8], "bias": [8], "down": [3, 8]},
        "nodes": [
            {
                "name": "h",
                "op": "addmm",
                "inputs": ["bias", "x", "up"],
                "attributes": {"alpha": scale},
            },
            {"name": "y", "op": "linear", "inputs": ["h", "down"]},
        ],
        "outputs": ["y"],
    }
    plans: list[dict[str, Any]] = from_spec(spec, **_OPTIONS)["optimization"][
        "weight_choices"
    ]
    assert [row["rule"] for row in plans] == (["affine_merge"] if merged else [])
    if merged:
        assert set(plans[0]["state"]) == {"up", "bias", "down"}
        assert plans[0]["cost"]["retained_bytes"] == 4 * (4 * 3 + 3)


@pytest.mark.parametrize("training", [False, True])
def test_stored_statistics_are_distinct_from_training_updates(training: bool) -> None:
    spec: dict[str, Any] = {
        "inputs": {"x": [13, 8]},
        "parameters": {"w": [5, 8], "gamma": [5], "beta": [5]},
        "buffers": {"mean": [5], "variance": [5]},
        "nodes": [
            {"name": "a", "op": "linear", "inputs": ["x", "w"]},
            {
                "name": "y",
                "op": "batch_norm",
                "inputs": ["a", "mean", "variance", "gamma", "beta"],
                "attributes": {"training": training},
            },
        ],
        "outputs": ["y"],
    }
    for report in (from_spec(spec, **_OPTIONS), from_ir(from_spec(spec), **_OPTIONS)):
        plans: list[dict[str, Any]] = report["optimization"]["weight_choices"]
        if training:
            assert plans == []
        else:
            (plan,) = plans
            assert plan["operations"] == ["linear", "batch_norm"]
            assert plan["state"] == ["w", "mean", "variance", "gamma", "beta"]


def test_intervening_parameter_write_separates_affine_regions(tmp_path: Path) -> None:
    source: Path = tmp_path / "changing.py"
    source.write_text(
        """from torch import nn
class Changing(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)
        self.bn = nn.BatchNorm1d(8)

    def forward(self, x):
        a = self.proj(x)
        self.proj.weight.zero_()
        return self.bn(a)
""",
        encoding="utf-8",
    )
    graph: dict[str, Any] = compile_files(source)
    result: dict[str, Any] = from_ir(
        graph, entry="Changing", inputs={"x": [7, 8]}, **_OPTIONS
    )
    assert result["optimization"]["weight_choices"] == []
