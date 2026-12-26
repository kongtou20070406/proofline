"""A shared gated layer keeps one physical cut across pricing and execution."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Record = dict[str, Any]


@pytest.fixture(scope="module")
def gated(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, Record, Record]:
    folder: Path = tmp_path_factory.mktemp("shared-gate")
    root: Path = folder / "source"
    root.mkdir()
    model: Path = root / "network.py"
    model.write_text(
        """from torch import nn
from torch.nn import functional as F

class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(16, 32, bias=False)
        self.gate = nn.Linear(16, 32)
        self.down = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        a = self.up(x)
        b = self.gate(x)
        return self.down(F.silu(a) * b)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = Gated()
        self.b = Gated()

    def forward(self, x, y):
        return self.a(x), self.a(x), self.b(y)
""",
        encoding="utf-8",
    )
    opts: Record = {
        "stage": "optimize",
        "entry": "Model",
        "inputs": {"x": [8, 16], "y": [32, 16]},
        "semantics": "numerical",
        "frozen": True,
        "instrument_dispatch": True,
    }
    image: Record = compile_files(model, stage="compile", project_root=root)
    detached: Record = from_ir(image, **opts)
    project: Path = folder / "export"
    report: Record = compile_files(
        model, project_root=root, emit_source=project, **opts
    )
    return model, project / model.name, report, detached


def test_unpriced_work_storage_and_execution_identity(
    gated: tuple[Path, Path, Record, Record],
) -> None:
    _, _, report, detached = gated
    assert detached["optimization"] == report["optimization"]
    body: Record = next(
        fn
        for fn in detached["optimization"]["functions"]
        if fn["symbol"].endswith("Gated.forward")
    )
    choice: Record = next(
        cut
        for cut in body["gpu_choices"]
        if any("pack" in alt for alt in cut["alternatives"])
    )
    packed: Record = next(alt for alt in choice["alternatives"] if "pack" in alt)
    # Work is averaged over 3 calls, snapshots belong to 2 receivers and
    # the largest of the 3 activations determines temporary storage.
    average_rows: int = (8 + 8 + 32) // 3
    snapshots: int = 2 * (16 + 1) * 64 * 4
    activation: int = 32 * 64 * 4
    assert choice["original"]["work"] == average_rows * (3 * 2 * 16 * 32 + 6 * 32)
    assert choice["original"]["launches"] == 5
    assert packed["cost"]["launches"] == 2
    assert packed["cost"]["retained_bytes"] == snapshots
    assert packed["cost"]["peak_bytes"] == snapshots + activation
    assert choice["decision"]["selected"] == packed["name"]
    deployment: Record = report["deployment"]
    projection: Record = next(
        d for d in deployment["decisions"] if d["selected"] == "triton.packed_linear"
    )
    assert projection["calls"] == 3 and choice["id"] in projection["choice_ids"]
    assert deployment["memory"]["peak_bytes"] == snapshots + activation
    region: Record = next(
        r for r in deployment["device_regions"] if choice["id"] in r["choice_ids"]
    )
    # The prepared projection is one library launch. The generated tile
    # performs the rest of the physical cut and reads the packed buffer.
    producers: set[int] = set(packed["pack"]["projections"])
    performed: set[int] = set(region["performed"])
    assert producers.isdisjoint(performed)
    assert producers | performed == set(choice["members"])
    assert len(region["launches"]) == 1
    assert not any(
        d["rule"] == "pack_projections" and d["selected"] != "original"
        for d in deployment["decisions"]
    )


def test_automatic_schedule_runs_all_three_visits(
    gated: tuple[Path, Path, Record, Record],
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    source, project, _, _ = gated
    # Two independent edits (split views and a dense tile) can produce
    # numerically correct outputs via fallback while every launch misses.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.set_num_threads(1)
torch.manual_seed(21)
reference = runpy.run_path(sys.argv[1])["Model"]().eval()
module = runpy.run_path(sys.argv[2])
model = module["Model"]().eval()
model.load_state_dict(reference.state_dict(), strict=True)
x, y = torch.randn(8, 16), torch.randn(32, 16)
with torch.inference_mode():
    torch.testing.assert_close(model(x, y), reference(x, y))
    site, = module["_proofline_gpu"].proofline_dispatch_stats().values()
    assert sum(site["counts"].values()) == 3, site
    assert all(key.startswith("triton_interpreter:") for key in site["counts"]), site
""",
            str(source),
            str(project),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
