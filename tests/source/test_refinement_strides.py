"""Static element strides follow the Python view, not its logical shape."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

Document = dict[str, Any]


def _result(study: Document, projection: str = "refinements") -> Document:
    summary: Document = study["linkage"]["functions"][-1]
    body: Document = next(
        fn for fn in study["program"]["functions"] if fn["symbol"] == summary["symbol"]
    )
    output: int = body["outputs"][0]
    return next(row for row in summary[projection]["values"] if row["id"] == output)


@pytest.mark.parametrize(
    ("shape", "expression"),
    [
        ((7, 37), "x.transpose(-2, -1)"),
        ((7, 37), "x.T.clone()"),
        ((7, 37), "x.T.contiguous()"),
        ((7, 37), "x[:, ::2]"),
        ((7, 37), "x.T[1::3, 1::2].clone()"),
        ((7, 37), "x[1:, None, 2:21:3]"),
        ((7, 37), "x.T.view(37, 1, 7)"),
        ((7, 37), "x.T.reshape(-1)"),
        ((7, 37), "x[:, :1].expand(7, 37)"),
        ((4, 6), "x[:, ::2].flatten()"),
        ((2, 7, 37), "x.permute(2, 1, 0)"),
        ((2, 7, 37), "x.permute((-1, 0, 1))"),
        ((2, 7, 37), "x.movedim((1, 2), (2, 0))"),
        ((2, 7, 37), "x.moveaxis(1, -1)"),
        ((2, 7, 37), "x.narrow(1, 2, 4)"),
        ((2, 7, 37), "x.select(-2, 2)"),
        ((2, 7, 36), "x.unflatten(-1, (4, -1))"),
        ((2, 7, 13), "x.chunk(6, dim=-1)[-1]"),
        ((2, 7, 0), "x.chunk(6, dim=-1)[5]"),
        ((2, 7, 13), "x.split((2, 6, 5), -1)[1]"),
        ((2, 7, 13), "x.tensor_split([2, -4], -1)[1]"),
        ((2, 7, 13), "x.tensor_split(5, dim=-1)[2]"),
        ((2, 7, 13), "x.unbind(-1)[0]"),
        ((2, 7, 2), "torch.view_as_complex(x)"),
        ((2, 7, 2), "torch.view_as_real(torch.view_as_complex(x))"),
        ((2, 7, 2), "torch.view_as_complex(x).imag"),
        ((2, 7, 37), "x.mT.unsqueeze(-1)"),
        ((2, 7, 37), "x[0, ..., None]"),
        ((2, 1, 3, 1), "x.squeeze((1, 3))"),
        ((2, 3, 5, 7), "x.contiguous(memory_format=torch.channels_last)"),
    ],
)
def test_static_strides_match_pytorch_views(
    tmp_path: Path, shape: tuple[int, ...], expression: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    path: Path = tmp_path / "model.py"
    path.write_text(
        f"""import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        return {expression}
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path, stage="link", entry="Layer", inputs={"x": list(shape)}
    )
    actual: Document = _result(study)
    expected: Any = runpy.run_path(str(path))["Layer"]()(
        torch.empty(shape, device="cpu")
    )
    assert actual["type"]["shape"] == list(map(str, expected.shape))
    assert actual["dense_input_strides"] == list(expected.stride())
    source: Document = _result(study, "invariants")
    assert source["dense_input_strides"] is None


def test_shape_only_guard_and_explicitly_strided_argument_are_not_dense(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "views.py"
    path.write_text(
        """from torch.nn import Module
class Views(Module):
    def forward(self, x):
        if x.shape == (7, 37):
            return x.T
        return x
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path,
        stage="link",
        entry="Views",
        inputs={"x": {"shape": [7, 37], "layout": "strided"}},
    )
    for projection in ("invariants", "refinements"):
        view: Document = _result(study, projection)
        assert view["type"]["layout"] == "strided"
        assert view["dense_input_strides"] is None
    path.write_text(
        path.read_text().replace("if x.shape", "if x.is_contiguous() and x.shape")
    )
    proven: Document = compile_files(path, stage="link", entry="Views")
    assert _result(proven, "invariants")["dense_input_strides"] == [1, 37]


def test_shared_helper_and_phi_keep_only_agreed_strides(tmp_path: Path) -> None:
    path: Path = tmp_path / "routes.py"
    path.write_text(
        """from torch.nn import Module
def route(t):
    return t.detach()
class Views(Module):
    def forward(self, x, flag):
        return route(x.T) if flag else route(x)
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path, stage="link", entry="Views", inputs={"x": [7, 7]}
    )
    assert len(study["linkage"]["functions"]) == 2
    assert _result(study)["dense_input_strides"] is None
    assert _result(study)["type"]["layout"] == "strided"
    path.write_text(
        path.read_text().replace("else route(x)", "else route(x.transpose(0, 1))")
    )
    agreed: Document = compile_files(
        path, stage="link", entry="Views", inputs={"x": [7, 7]}
    )
    assert _result(agreed)["dense_input_strides"] == [1, 7]


@pytest.mark.parametrize(
    ("expression", "other", "steps"),
    [
        ("x.T.clone()", [37, 7], "(1, 37)"),
        ("x[:, ::2]", [7, 19], "(37, 2)"),
    ],
)
def test_static_region_folds_the_actual_view_map(
    tmp_path: Path, expression: str, other: list[int], steps: str
) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(
        f"""import torch
class Layer(torch.nn.Module):
    def forward(self, x, y):
        z = {expression}
        return torch.relu(z + y) * 2.0
""",
        encoding="utf-8",
    )
    report: Document = compile_files(
        path,
        stage="optimize",
        entry="Layer",
        inputs={"x": [7, 37], "y": other},
        dispatch="static",
        semantics="numerical",
        backend="triton",
        inference=True,
    )
    (region,) = report["deployment"]["device_regions"]
    assert f"x0.strides={steps}" in region["folded"]


@pytest.mark.parametrize(
    ("left", "right", "expression"),
    [
        ((7, 37), (37, 7), "torch.relu(x.T + y) * 2.0"),
        ((7, 37), (37, 7), "torch.relu(y + x.T) * 2.0"),
        ((7, 37), (37, 7), "torch.add(other=y, input=x.T)"),
        ((7, 37), (7,), "torch.sigmoid(y + x.T)"),
        ((2, 3, 5), (1, 2, 1), "x.permute(2, 0, 1) * y"),
        ((2, 3, 5), (4, 5, 2, 3), "x.permute(2, 0, 1) + y"),
        ((4, 6), (6, 2), "x.T[:, ::2] + y"),
        ((4, 6), (0, 4), "x.T[:0] * 2.0"),
        ((7, 37), (37, 7), "torch.softmax(x.T + y, dim=-1)"),
        ((7, 37), (7, 5), "x.T @ y"),
    ],
)
def test_result_layout_matches_tensor_iterator_and_dense_reductions(
    tmp_path: Path, left: tuple[int, ...], right: tuple[int, ...], expression: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    path: Path = tmp_path / "layout.py"
    path.write_text(
        f"""import torch
class Layer(torch.nn.Module):
    def forward(self, x, y):
        return {expression}
""",
        encoding="utf-8",
    )
    study: Document = compile_files(
        path, stage="link", entry="Layer", inputs={"x": list(left), "y": list(right)}
    )
    actual: Document = _result(study)
    expected: Any = runpy.run_path(str(path))["Layer"]()(
        torch.ones(left, device="cpu"), torch.ones(right, device="cpu")
    )
    assert actual["dense_input_strides"] == list(expected.stride())
