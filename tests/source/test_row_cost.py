"""Cost the same producer cut whose row demand is changed in emitted Python."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace

torch: Any = pytest.importorskip("torch")

_PROJECT: str = """import torch
from torch import nn

class Recent(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 9), nn.GELU(), nn.Linear(9, 4))

    def forward(self, x):
        return self.net(x)[:, -1:, :]

class Tail(nn.Module):
    def forward(self, q, k, v):
        y = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return y[..., -1:, :]

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(4, 9)

    def forward(self, x):
        return nn.functional.gelu(self.up(x))[:, -1:, :]

class Pair(nn.Module):
    def __init__(self):
        super().__init__()
        self.readout = Shared()

    def forward(self, x, y):
        return self.readout(x), self.readout(y)

class Variable(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(4, 9)

    def forward(self, x, keep):
        return self.up(x)[:, -keep:, :]
"""


def _publish(
    tmp_path: Path, entry: str, inputs: dict[str, list[int]], **settings: Any
) -> tuple[dict[str, Any], torch.nn.Module, torch.nn.Module]:
    project: Path = tmp_path / "source"
    project.mkdir()
    path: Path = project / "model.py"
    path.write_text(_PROJECT, encoding="utf-8")
    output: Path = tmp_path / "deployed"
    report: dict[str, Any] = compile_files(
        project,
        entry=entry,
        inputs=inputs,
        stage="optimize",
        inference=True,
        semantics="algebraic",
        backend="torch",
        emit_source=output,
        **settings,
    )
    (site,) = [
        d for d in report["deployment"]["decisions"] if d["rule"] == "row_demand"
    ]
    before: torch.nn.Module = runpy.run_path(str(path))[entry]().eval()
    after: torch.nn.Module = runpy.run_path(str(output / path.name))[entry]().eval()
    after.load_state_dict(before.state_dict(), strict=True)
    return site, before, after


def test_budget_prices_overlapping_sequential_slots(tmp_path: Path) -> None:
    site, before, after = _publish(
        tmp_path, "Recent", {"x": [2, 64, 4]}, gpu="a10g", memory_budget="1KiB"
    )
    assert site["selected"] == "slice_pushdown"
    full, last = site["alternatives"]
    # GELU's output is allocated while its input (the 9-wide up projection)
    # is live. Both are wider than either endpoint of the whole Sequential.
    assert full["peak_bytes"] == 2 * 64 * 2 * 9 * 4
    assert last["peak_bytes"] == 2 * 2 * 9 * 4
    assert last["feasible"] and not full["feasible"]
    assert full["cost"]["work"] == last["cost"]["work"] * 64
    assert 0 < last["score_us"] < full["score_us"]
    x: torch.Tensor = torch.randn(2, 64, 4)
    with torch.inference_mode():
        expected: torch.Tensor = before(x)
        result: torch.Tensor = after(x)
        torch.testing.assert_close(result, expected)
        assert (
            result.untyped_storage().nbytes() * 64
            == expected.untyped_storage().nbytes()
        )


def test_sdpa_reads_every_key_and_value_at_the_last_position(tmp_path: Path) -> None:
    site, before, after = _publish(
        tmp_path, "Tail", {name: [2, 3, 16, 8] for name in "qkv"}, objective="memory"
    )
    assert site["selected"] == "attention_tail"
    full, last = site["alternatives"]
    # Each query writes one vector plus a float32 log-sum-exp. K/V remain
    # external, and each is read at the full physical length in both plans.
    assert full["cost"]["bytes"] == 6 * (4 * 16 * 8 + 16) * 4
    assert last["cost"]["bytes"] == 6 * ((1 + 16 + 16 + 1) * 8 + 1) * 4
    assert full["peak_bytes"] == 6 * (15 * 8 + 16) * 4
    assert last["peak_bytes"] == 6 * 4
    assert full["cost"]["work"] * 16 == last["cost"]["work"] * (16 * 17 // 2)
    args: list[torch.Tensor] = [torch.randn(2, 3, 16, 8) for _ in range(3)]
    with torch.inference_mode():
        torch.testing.assert_close(after(*args), before(*args))


def test_shared_readout_uses_mean_work_and_maximum_storage(tmp_path: Path) -> None:
    site, before, after = _publish(
        tmp_path, "Pair", {"x": [2, 64, 4], "y": [8, 16, 4]}, objective="memory"
    )
    full, last = site["alternatives"]
    # The same definition handles 128 rows twice; the two consumers request
    # 2 and 8 rows. Only the larger intermediate is needed at peak.
    assert last["cost"]["work"] * 128 == full["cost"]["work"] * 5
    assert last["peak_bytes"] == 8 * 9 * 4
    x: torch.Tensor = torch.randn(2, 64, 4)
    y: torch.Tensor = torch.randn(8, 16, 4)
    with torch.inference_mode():
        torch.testing.assert_close(after(x, y), before(x, y))


def test_unknown_width_keeps_a_structural_candidate(tmp_path: Path) -> None:
    site, before, after = _publish(
        tmp_path, "Variable", {"x": [2, 64, 4]}, objective="memory"
    )
    full, suffix = site["alternatives"]
    assert suffix["name"] == "slice_pushdown"
    assert full.get("peak_bytes") is None and suffix.get("peak_bytes") is None
    x: torch.Tensor = torch.randn(2, 64, 4)
    with torch.inference_mode():
        for keep in (1, 0, 7):
            torch.testing.assert_close(after(x, keep), before(x, keep))


def test_saved_nested_sequence_prices_every_leaf_after_removing_the_checkout(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "chain.py"
    path.write_text(
        """from torch import nn
class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Sequential(nn.Linear(4, 17), nn.GELU()),
                                 nn.Sequential(nn.Linear(17, 7), nn.Identity()))
    def forward(self, x):
        return self.net(x)[..., -2:, :]
""",
        encoding="utf-8",
    )
    options: dict[str, Any] = {
        "entry": "Project",
        "inputs": {"x": [2, 31, 4]},
        "stage": "optimize",
        "inference": True,
        "semantics": "algebraic",
        "backend": "torch",
    }
    original: dict[str, Any] = compile_files(path, **options)
    image: dict[str, Any] = compile_files(path)
    path.unlink()
    restored: dict[str, Any] = from_ir(image, **options)
    (proposal,) = restored["optimization"]["row_choices"]
    assert proposal == original["optimization"]["row_choices"][0]
    assert proposal["kind"] == "demand"
    assert proposal["original"]["peak_bytes"] == 2 * 31 * 17 * 2 * 4
    assert proposal["pushdown_cost"]["peak_bytes"] == 2 * 2 * 17 * 2 * 4


def test_tensor_selection_has_the_same_demand_on_spec_trace_and_saved_ir() -> None:
    shape: list[int] = [2, 37, 8]
    attrs: dict[str, int] = {"dim": -2, "start": -3, "end": 2**63 - 1}
    spec: dict[str, Any] = {
        "inputs": {"x": shape},
        "nodes": [
            {"name": "y", "op": "relu", "inputs": ["x"]},
            {"name": "z", "op": "slice", "inputs": ["y"], "attributes": attrs},
        ],
        "outputs": ["z"],
    }
    trace: dict[str, Any] = {
        "nodes": [
            {
                "id": 31,
                "name": "aten.relu.default",
                "attrs": {
                    "input_parents": [None],
                    "in_shapes": [shape],
                    "out_shape": shape,
                },
            },
            {
                "id": 83,
                "name": "aten.slice.Tensor",
                "attrs": {
                    "input_parents": [31],
                    "in_shapes": [shape],
                    "out_shape": [2, 3, 8],
                    **attrs,
                },
            },
        ],
        "notes": {"output_node_ids": [83]},
    }
    settings: dict[str, Any] = {
        "stage": "optimize",
        "inference": True,
        "semantics": "algebraic",
    }
    for report in (
        from_spec(spec, **settings),
        from_trace(trace, **settings),
        from_ir(from_trace(trace), **settings),
    ):
        (proposal,) = report["optimization"]["row_choices"]
        assert proposal["kind"] == "demand"
        assert proposal["rows"]["start"] == -3 and proposal["rows"]["axis"] == -2
        assert proposal["original"]["work"] == 2 * 37 * 8
        assert proposal["pushdown_cost"]["work"] == 2 * 3 * 8

    # Both values are public results. A graph may express this through
    # its result list rather than through an explicit return terminator.
    spec["outputs"] = ["y", "z"]
    assert from_spec(spec, **settings)["optimization"]["row_choices"] == []


def test_custom_sequential_child_keeps_its_physical_width(tmp_path: Path) -> None:
    path: Path = tmp_path / "nested.py"
    path.write_text(
        """from torch import nn
class Expand(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 17)
    def forward(self, x):
        return nn.functional.gelu(self.proj(x))

class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Identity(), nn.Sequential(Expand(), nn.Linear(17, 7)))
    def forward(self, x):
        return self.net(x)[..., -2:, :]
""",
        encoding="utf-8",
    )
    report: dict[str, Any] = compile_files(
        path,
        entry="Project",
        inputs={"x": [2, 31, 4]},
        stage="optimize",
        inference=True,
        semantics="algebraic",
        backend="torch",
    )
    (proposal,) = (
        choice
        for choice in report["optimization"]["row_choices"]
        if choice["kind"] == "demand"
    )
    assert proposal["original"]["peak_bytes"] == 2 * 31 * 17 * 2 * 4
    assert proposal["pushdown_cost"]["peak_bytes"] == 2 * 2 * 17 * 2 * 4
    assert proposal["original"]["work"] * 2 == proposal["pushdown_cost"]["work"] * 31
