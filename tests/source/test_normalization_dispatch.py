"""Normalized axes survive physical planning, specialization and execution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files

_CALLS: dict[str, str] = {
    "affine": "F.layer_norm(x + y, (2, 11), w, b, 0.0003)",
    "scale": "F.layer_norm(x + y, (2, 11), weight=w)",
    "shift": "F.layer_norm(x + y, (2, 11), bias=b)",
    "plain": "F.layer_norm(x + y, (2, 11))",
    "rms": "F.rms_norm(x + y, (2, 11), w)",
    "module": "self.norm(x + y)",
}


def _publish(root: Path, case: str, backend: Backend, dispatch: Dispatch) -> Path:
    project: Path = root / case / "input"
    project.mkdir(parents=True, exist_ok=True)
    name: str = "norms.py"
    (project / name).write_text(
        """from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm((2, 11))

    def forward(self, x, y, w, b):
        return """
        + _CALLS[case]
        + "\n",
        encoding="utf-8",
    )
    output: Path = project.parent / dispatch
    plan: dict[str, Any] = compile_files(
        project,
        project_root=project,
        entry="Layer",
        stage="optimize",
        inputs={"x": ["B", 2, 11], "y": ["B", 2, 11], "w": [2, 11], "b": [2, 11]},
        backend=backend,
        dispatch=dispatch,
        semantics="numerical",
        frozen=True,
        instrument_dispatch=True,
        emit_source=output,
    )["deployment"]
    (region,) = plan["device_regions"]
    assert any(value.endswith(".width=22") for value in region["folded"])
    return output / name


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_static_normalization_flattens_the_whole_row(
    tmp_path: Path, backend: Backend
) -> None:
    for case in _CALLS:
        _publish(tmp_path, case, backend, "static")


def test_normalization_accepts_new_batch_axes_but_preserves_affine_axes(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    paths: list[Path] = [
        _publish(tmp_path, case, "triton", "multiversion")
        for case in _CALLS
        if case != "rms" or hasattr(torch.nn.functional, "rms_norm")
    ]
    # This one is direct: with no Python fallback, the result itself checks
    # that the emitted grid and the reduction loop use the same row width.
    paths.append(_publish(tmp_path, "affine", "triton", "static"))
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", _RUN, *map(str, paths)],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


_RUN: str = """from __future__ import annotations
import runpy
import sys
from pathlib import Path
from typing import Any
import torch

sys.modules["proofline"] = None
torch.manual_seed(256)
with torch.inference_mode():
    w: torch.Tensor = torch.randn(2, 11)
    b: torch.Tensor = torch.randn(2, 11)
    for path in map(Path, sys.argv[1:]):
        case: Path = path.parent.parent
        reference: Any = runpy.run_path(str(case / "input" / path.name))["Layer"]().eval()
        module: dict[str, Any] = runpy.run_path(str(path))
        layer: Any = module["Layer"]().eval()
        layer.load_state_dict(reference.state_dict())
        stats: Any = module["_proofline_gpu"].proofline_dispatch_stats
        def last() -> str:
            return next(iter(stats().values()))["last"]
        shapes: tuple[tuple[int, ...], ...] = (
            ((3,), (9,)) if path.parent.name == "static" else ((3,), (2, 7), ())
        )
        for leading in shapes:
            x: torch.Tensor = torch.randn(*leading, 2, 11)
            y: torch.Tensor = torch.randn_like(x)
            torch.testing.assert_close(layer(x, y, w, b), reference(x, y, w, b),
                                       rtol=3e-5, atol=3e-6, check_stride=True)
            assert last().startswith("triton_interpreter:"), (path, last())
        if case.name == "affine" and path.parent.name == "multiversion":
            strided: torch.Tensor = x.T.contiguous().T
            torch.testing.assert_close(layer(strided, y, w, b), reference(strided, y, w, b))
            assert last() == "reference:layout"
            # The same element count with different axes is a different
            # normalization. Preserve the author's shape error on each miss.
            for args, reason in (
                ((x.reshape(11, 2), y.reshape(11, 2), w, b), "width"),
                ((x, y, w.reshape(11, 2), b), "weight"),
                ((x, y, w, b.reshape(11, 2)), "bias"),
            ):
                try:
                    layer(*args)
                except RuntimeError as err:
                    assert "shape" in str(err), err
                else:
                    raise AssertionError("an invalid normalization ran as a flat row")
                assert last() == "reference:" + reason, (path, last())
"""


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_normalization_schedule_has_independent_live_scalar_slots(
    tmp_path: Path, backend: Backend
) -> None:
    torch: Any = pytest.importorskip("torch")
    env: dict[str, str] = dict(os.environ)
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
        env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    else:
        if not torch.cuda.is_available() or torch.version.hip:
            pytest.skip("CUDA driver required")
        pytest.importorskip("cuda.bindings.nvrtc")
    source: Path = tmp_path / "source"
    source.mkdir()
    output: Path = tmp_path / "export"
    (source / "norms.py").write_text(
        """from torch import nn
from torch.nn import functional as F
class Pair(nn.Module):
    def forward(self, x, y, z, first, second):
        middle = F.layer_norm(x + y, (2, 11), eps=first)
        return F.layer_norm(middle + z, (2, 11), eps=second)
""",
        encoding="utf-8",
    )
    plan: dict[str, Any] = compile_files(
        source,
        project_root=source,
        entry="Pair",
        stage="optimize",
        inputs={name: [3, 2, 11] for name in ("x", "y", "z")},
        backend=backend,
        semantics="numerical",
        inference=True,
        instrument_dispatch=True,
        emit_source=output,
    )["deployment"]
    (region,) = plan["device_regions"]
    assert len(region["launches"]) == 2
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from typing import Any
sys.modules["proofline"] = None
torch.manual_seed(319)
backend: str = sys.argv[3]
device: str = "cpu" if backend == "triton" else "cuda"
before: Any = runpy.run_path(sys.argv[1])["Pair"]().eval()
module: dict[str, Any] = runpy.run_path(sys.argv[2])
after: Any = module["Pair"]().eval()
with torch.inference_mode():
    inputs: tuple[torch.Tensor, ...] = tuple(torch.randn(3, 2, 11, device=device) for _ in range(3))
    for eps in ((0.0, 0.1), (0.25, 1e-5), (1e-4, 0.25)):
        torch.testing.assert_close(after(*inputs, *eps), before(*inputs, *eps),
                                   rtol=3e-5, atol=3e-6)
    stats: dict[str, Any] = module["_proofline_gpu"].proofline_dispatch_stats()
    prefix: str = "triton_interpreter:" if device == "cpu" else "cuda:graph:"
    assert len(stats) == 2 and all(row["last"].startswith(prefix) for row in stats.values()), stats
""",
            str(source / "norms.py"),
            str(output / "norms.py"),
            backend,
        ],
        check=True,
        env=env,
    )


def test_non_affine_module_suffix_is_live_on_a_cached_schedule(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    project: Path = tmp_path / "input"
    project.mkdir()
    (project / "block.py").write_text(
        """from torch import nn
class Block(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(nn.ReLU(), nn.LayerNorm(width, elementwise_affine=False))

    def forward(self, x):
        return self.layers(x)
""",
        encoding="utf-8",
    )
    output: Path = tmp_path / "export"
    plan: dict[str, Any] = compile_files(
        project,
        project_root=project,
        entry="Block",
        stage="optimize",
        inputs={"x": ["B", "D"]},
        backend="triton",
        semantics="numerical",
        frozen=True,
        instrument_dispatch=True,
        emit_source=output,
    )["deployment"]
    assert plan["device_regions"]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from typing import Any
module: dict[str, Any] = runpy.run_path(sys.argv[1])
layer: Any = module["Block"](17).eval()
stats: Any = module["_proofline_gpu"].proofline_dispatch_stats
with torch.inference_mode():
    for batch, width in ((3, 17), (5, 19)):
        x: torch.Tensor = torch.linspace(-1, 1, batch * width).view(batch, width)
        # Both normalizations are valid. One reduces over the feature
        # dimension, the other also mixes samples with one another.
        for _ in range(2):
            for shape in ((batch, width), (width,)):
                layer.layers[1].normalized_shape = shape
                expected: torch.Tensor = torch.nn.functional.layer_norm(torch.relu(x), shape)
                torch.testing.assert_close(layer(x), expected, rtol=3e-5, atol=3e-6)
                prefix: str = "reference:width" if len(shape) == 2 else "triton_interpreter:"
                assert all(row["last"].startswith(prefix) for row in stats().values()), stats()
""",
            str(output / "block.py"),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
