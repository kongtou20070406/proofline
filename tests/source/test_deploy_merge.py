"""Different spellings of a frozen affine map use the same deployment strategy."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Dispatch, compile_files

torch: Any = pytest.importorskip("torch")


_GRAPH: str = """import torch
from torch import nn
from torch.nn import functional as f

class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = nn.Linear(6, 5)
        self.read = nn.Linear(6, 3)
        self.write = nn.Linear(3, 5, bias=False)
        self.strength = 0.75

    def forward(self, sample):
        y = torch.relu(sample)
        a = self.branch(y)
        b = self.write(self.read(y))
        combined = a - self.strength * b
        return combined.tanh()

class Factors(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Parameter(torch.randn(5, 2))
        self.right = nn.Parameter(torch.randn(2, 6))
        self.weight = nn.Parameter(torch.randn(5, 6))
        self.bias = nn.Parameter(torch.randn(5))

    def forward(self, sample):
        return f.linear(sample, self.weight, self.bias) + (
            self.left @ (self.right @ sample.transpose(-2, -1))
        ).transpose(-1, -2) * 0.5

class Composition(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(6, 32)
        self.down = nn.Linear(32, 5)

    def forward(self, sample):
        return self.down(self.up(sample))

class InlineActivation(Composition):
    def forward(self, sample):
        return self.down(self.up(sample.sin())).tanh()

class ReverseResidual(Residual):
    def forward(self, sample):
        first = self.branch(sample)
        second = self.write(self.read(sample))
        return (second + first).tanh()

class Pipeline(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = self.make()
        self.b = self.make()

    def make(self):
        return nn.Sequential(nn.Linear(6, 6), nn.SiLU())

    def forward(self, sample):
        return self.b(self.a(sample))
"""


def _export(
    tmp_path: Path, entry: str, *, dispatch: Dispatch = "multiversion"
) -> tuple[torch.nn.Module, torch.nn.Module]:
    project: Path = tmp_path / "input"
    project.mkdir()
    path: Path = project / "adapters.py"
    path.write_text(_GRAPH, encoding="utf-8")
    output: Path = tmp_path / "deployment"
    result: dict[str, Any] = compile_files(
        project,
        stage="optimize",
        entry=entry,
        project_root=project,
        inputs={"sample": [32, 6]},
        emit_source=output,
        frozen=True,
        dispatch=dispatch,
        semantics="algebraic",
        backend="torch",
    )
    assert any(
        row["rule"] in {"lora_merge", "affine_merge"}
        and row["selected"] == "cached_linear"
        for row in result["deployment"]["decisions"]
    )
    reference: torch.nn.Module = runpy.run_path(str(path))[entry]().double().eval()
    candidate: torch.nn.Module = (
        runpy.run_path(str(output / path.name))[entry]().double().eval()
    )
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_branch_scale_and_inner_bias_change_after_first_call(tmp_path: Path) -> None:
    reference, candidate = _export(tmp_path, "Residual")
    x: torch.Tensor = torch.randn(32, 6, dtype=torch.float64)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(x), reference(x))
        for model in (candidate, reference):
            model.strength = -0.5
        torch.testing.assert_close(candidate(x), reference(x))
        for model in (candidate, reference):
            model.read.bias.add_(2)
        torch.testing.assert_close(candidate(x), reference(x))
        assert tuple(candidate.state_dict()) == tuple(reference.state_dict())

        calls: list[int] = []
        with candidate.read.register_forward_hook(
            lambda m, args, y: calls.append(y.size(-1))
        ):
            torch.testing.assert_close(candidate(x), reference(x))
        assert calls == [3]


def test_transposed_factorized_updates_apply_to_batch_dimensions(
    tmp_path: Path,
) -> None:
    reference, candidate = _export(tmp_path, "Factors")
    with torch.no_grad():
        for shape in ((32, 6), (2, 9, 6)):
            x: torch.Tensor = torch.randn(shape, dtype=torch.float64)
            torch.testing.assert_close(candidate(x), reference(x))
        candidate.left.zero_()
        reference.left.zero_()
        torch.testing.assert_close(candidate(x), reference(x))


def test_one_frozen_recipe_for_autocast_and_full_precision(tmp_path: Path) -> None:
    reference, candidate = _export(tmp_path, "Composition")
    reference.float()
    candidate.float()
    x: torch.Tensor = torch.randn(32, 6)
    with torch.inference_mode():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            assert candidate(x).dtype == torch.bfloat16
        torch.testing.assert_close(candidate(x), reference(x))


@pytest.mark.parametrize("entry", ["InlineActivation", "ReverseResidual"])
def test_activation_cut_preserves_module_order_on_fallback(
    tmp_path: Path, entry: str
) -> None:
    reference, candidate = _export(tmp_path, entry)
    sample: torch.Tensor = torch.randn(2, 4, 6, dtype=torch.float64)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(sample), reference(sample))
        seen: list[torch.nn.Module] = []
        expected: list[torch.nn.Module] = (
            [candidate.up, candidate.down]
            if entry == "InlineActivation"
            else [candidate.branch, candidate.read, candidate.write]
        )
        for module in expected:
            module.register_forward_hook(lambda m, args, y: seen.append(m))
        torch.testing.assert_close(candidate(sample), reference(sample))
        assert seen == expected


def test_factory_products_are_not_linear_branches(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(_GRAPH, encoding="utf-8")
    report: dict[str, Any] = compile_files(
        path, stage="optimize", semantics="algebraic", frozen=True, entry="Pipeline"
    )
    assert all(
        row["rule"] not in {"lora_merge", "affine_merge"}
        for row in report["deployment"]["decisions"]
    )


def test_one_weight_recipe_prices_both_receiver_widths(tmp_path: Path) -> None:
    path: Path = tmp_path / "stack.py"
    path.write_text(
        """from torch import nn
class Projection(nn.Module):
    def __init__(self, width, height):
        super().__init__()
        self.affine = nn.Linear(width, height)
        self.left = nn.Linear(width, 3, bias=False)
        self.right = nn.Linear(3, height, bias=False)
    def forward(self, x):
        return self.affine(x) + self.right(self.left(x))

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Projection(8, 16)
        self.second = Projection(16, 12)
    def forward(self, x):
        return self.second(self.first(x))
""",
        encoding="utf-8",
    )
    report: dict[str, Any] = compile_files(
        path,
        stage="optimize",
        semantics="algebraic",
        frozen=True,
        entry="Stack",
        inputs={"x": [32, 8]},
        profile={
            "peak_flops": 20e12,
            "bandwidth": 600e9,
            "launch_us": 3.0,
            "element_bytes": 4,
        },
    )
    (decision,) = [
        row for row in report["deployment"]["decisions"] if row["rule"] == "lora_merge"
    ]
    assert decision["selected"] == "cached_linear"
    variants: dict[str, Any] = {a["name"]: a for a in decision["alternatives"]}
    cost: dict[str, Any] = variants["cached_linear"]["cost"]
    # Each use contributes once to the per-call cost of the same definition.
    assert cost["work"] == (2 * 32 * 8 * 16 + 2 * 32 * 16 * 12) / 2
    assert cost["setup_us"] > 0
    # Distinct owners retain both matrices. The base biases are shared.
    assert cost["retained_bytes"] == 4 * (8 * 16 + 16 * 12)
    assert variants["cached_linear"]["peak_bytes"] == cost["retained_bytes"]
    assert variants["original"]["peak_bytes"] == 4 * 32 * (16 + 3 + 16)


@pytest.mark.parametrize(
    ("batch", "selection"), [(1, "original"), (32, "cached_linear")]
)
def test_bias_snapshot_can_outweigh_a_small_activation(
    tmp_path: Path, batch: int, selection: str
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(_GRAPH, encoding="utf-8")
    report: dict[str, Any] = compile_files(
        path,
        stage="optimize",
        semantics="algebraic",
        frozen=True,
        entry="Composition",
        inputs={"sample": [batch, 6]},
        profile={"element_bytes": 4},
        objective="memory",
    )
    (decision,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "affine_merge"
    ]
    variants: dict[str, Any] = {a["name"]: a for a in decision["alternatives"]}
    snapshot: dict[str, Any] = variants["cached_linear"]["cost"]
    assert snapshot["retained_bytes"] == snapshot["peak_bytes"] == 4 * (6 * 5 + 5)
    assert variants["original"]["peak_bytes"] == 4 * batch * 32
    assert decision["selected"] == selection


@pytest.mark.parametrize("entry", ["Residual", "Composition", "Factors"])
def test_static_affine_recipe_and_reload(tmp_path: Path, entry: str) -> None:
    reference, candidate = _export(tmp_path, entry, dispatch="static")
    source: str = (tmp_path / "deployment/adapters.py").read_text(encoding="utf-8")
    assert "weights_eligible" not in source and "weights_pair" not in source
    if entry == "Residual":
        assert "a = self.branch(y)" not in source
    x: torch.Tensor = torch.randn(32, 6, dtype=torch.float64)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(x), reference(x))
        next(reference.parameters()).zero_()
        candidate.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(candidate(x), reference(x))
