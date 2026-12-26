"""A generated token step and the final prefill query can shrink an inner GEMM."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_decode_generation import _NET

from proofline.source import compile_files

_GATE: str = """class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(16, 39)
        self.up = nn.Linear(16, 39)
        self.down = nn.Linear(39, 16)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))

"""


def test_static_packed_tiles_follow_only_selected_row_changes(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    project: Path = tmp_path / "source"
    project.mkdir()
    model: Path = project / "model.py"
    model.write_text(
        _NET.replace("class Cell(", _GATE + "class Cell(").replace(
            "nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16))", "Gate()"
        ),
        encoding="utf-8",
    )
    targets: list[str] = []
    for cache, rows in (
        ("original", "original"),
        ("compact_kv", "original"),
        ("graph_kv", "original"),
        ("original", "attention_tail"),
    ):
        output: Path = tmp_path / f"{cache}-{rows}"
        plan: dict[str, Any] = compile_files(
            project,
            stage="optimize",
            entry="Net",
            inputs={"tokens": {"shape": [8, 5], "dtype": "int64"}},
            semantics="numerical",
            backend="triton",
            dispatch="static",
            frozen=True,
            instrument_dispatch=True,
            profile={"choices": {"decode_cache": cache, "row_demand": rows}},
            emit_source=output,
        )["deployment"]
        (gate,) = (
            r for r in plan["device_regions"] if r["symbol"] == "model.Gate.forward"
        )
        (launch,) = gate["launches"]
        fixed: bool = cache == rows == "original"
        # Prefill has 8*5 rows. The packed product retains its rectangular
        # N and K panels when M switches between 32 and 16 rows.
        folded: list[str] = [
            fact for fact in gate["folded"] if fact.startswith(launch + ".tile=")
        ]
        assert folded == ([launch + ".tile=32x4"] if fixed else [])
        targets.extend((str(output / model.name), launch))

    # Two blocks and three predictions. A compact cache narrows both
    # blocks after prefill; attention_tail narrows only the final block.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
torch.manual_seed(77)
model = runpy.run_path(sys.argv[1])["Net"]().eval()
tokens = torch.randint(0, 29, (8, 5))
expected = model.generate(tokens, 3)
for path, key, small in zip(sys.argv[2::2], sys.argv[3::2], (0, 4, 4, 3), strict=True):
    scope = runpy.run_path(path)
    deployed = scope["Net"]().eval()
    deployed.load_state_dict(model.state_dict())
    assert torch.equal(deployed.generate(tokens, 3), expected)
    counts = scope["_proofline_gpu"].proofline_dispatch_stats()[key]["counts"]
    assert counts.get("triton_interpreter:graph:16x2", 0) == small, counts
    assert counts["triton_interpreter:graph:32x4"] == 6 - small, counts
""",
            str(model),
            *targets,
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
