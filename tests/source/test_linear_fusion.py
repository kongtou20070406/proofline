"""Exercise a jointly selected projection pack and tiled SwiGLU projection."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files


def test_automatic_linear_uses_the_same_priced_boundary(tmp_path: Path) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """from torch import nn, relu

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.out = nn.Linear(64, 32)
    def forward(self, x):
        return relu(self.out(x))
""",
        encoding="utf-8",
    )
    profile: dict[str, Any] = {
        "vendor": "nvidia",
        "peak_flops": 20e12,
        "bandwidth": 600e9,
        "measurements": {
            "gpu_linear": {"original": 5.0, "triton.linear_epilogue": 9.0}
        },
    }

    def choose(budget: int) -> dict[str, Any]:
        answer: dict[str, Any] = compile_files(
            source,
            stage="optimize",
            entry="Layer",
            inputs={"x": [256, 64]},
            inference=True,
            semantics="numerical",
            memory_budget=budget,
            profile=profile,
        )
        return next(
            d for d in answer["deployment"]["decisions"] if d["rule"] == "gpu_linear"
        )

    assert choose(32768)["selected"] == "original"
    compact: dict[str, Any] = choose(0)
    assert compact["selected"] == "triton.linear_epilogue"
    assert compact["peak_saving_bytes"] == 256 * 32 * 4
    assert compact["latency_saving_us"] == -4.0
    frontier: set[str] = {
        alt["name"] for alt in compact["alternatives"] if alt["pareto"]
    }
    assert {"original", "triton.linear_epilogue"} <= frontier

    # A provider observed at the same boundary can meet the same zero-byte
    # budget with less latency. The original still wins with room for its
    # intermediate and this cut remains on the same legacy profile key.
    profile["measurements"]["gpu_linear"]["torch.library_epilogue"] = 7.0
    assert choose(32768)["selected"] == "original"
    library: dict[str, Any] = choose(0)
    assert library["selected"] == "torch.library_epilogue"
    assert library["latency_saving_us"] == -2.0
    assert library["peak_saving_bytes"] == compact["peak_saving_bytes"]


def test_packed_linear_runs_as_one_tile_with_live_modules(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    project: Path = tmp_path / "source"
    project.mkdir()
    model: Path = project / "model.py"
    model.write_text(
        """from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(17, 39)
        self.up = nn.Linear(17, 39, bias=False)
        self.down = nn.Linear(39, 17)

    def forward(self, x):
        return F.relu(self.down(F.silu(self.gate(x)) * self.up(x)))
""",
        encoding="utf-8",
    )
    output: Path = tmp_path / "optimized"
    result: dict[str, Any] = compile_files(
        project,
        stage="optimize",
        entry="Layer",
        inputs={"x": [2, 5, 17]},
        semantics="numerical",
        dtype="fp32",
        backend="triton",
        frozen=True,
        instrument_dispatch=True,
        emit_source=output,
    )
    assert any(
        decision["selected"] == "triton.packed_linear"
        for decision in result["deployment"]["decisions"]
    )
    # Triton's interpreter flag is consumed at import time. Execute the
    # actual published project in an isolated process with Proofline absent.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(101)
reference = runpy.run_path(sys.argv[1])["Layer"]().eval()
module = runpy.run_path(sys.argv[2])
layer = module["Layer"]().eval()
layer.load_state_dict(reference.state_dict(), strict=True)
runtime = module["_proofline_gpu"]
x = torch.randn(2, 5, 17)
with torch.no_grad():
    torch.testing.assert_close(layer(x), reference(x))
    stats = runtime.proofline_dispatch_stats()
    site, = stats.values()
    assert site["last"] == "triton_interpreter:graph:16x2", stats
    # One packed projection can see prefill, a short query and single-token
    # decode. Count rows across every leading axis, not the packed width.
    # The rectangular product reuses its 32-row tile on larger batches.
    for batch, length, tile in (
        (8, 448, "32x4"), (8, 1, "16x2"), (8, 2, "16x2"),
        (1, 17, "32x4"), (8, 4, "32x4"), (1, 33, "32x4"), (8, 1, "16x2"),
    ):
        active = torch.randn(batch, length, 17)
        torch.testing.assert_close(layer(active), reference(active))
        stats = runtime.proofline_dispatch_stats()
        site, = stats.values()
        assert site["last"] == "triton_interpreter:graph:" + tile, stats
    hits = []
    handle = layer.up.register_forward_hook(lambda *args: hits.append(1))
    torch.testing.assert_close(layer(x), reference(x))
    handle.remove()
    assert hits == [1] and runtime.proofline_dispatch_stats() == stats
layer.train()
layer(x).sum().backward()
reference(x).sum().backward()
torch.testing.assert_close(layer.gate.weight.grad, reference.gate.weight.grad)
""",
            str(model),
            str(output / model.name),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
