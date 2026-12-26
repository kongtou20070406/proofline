"""A tensor conversion changes the arithmetic at its consumers, not at entry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_MODEL: str = """import torch
class Mixed(torch.nn.Module):
    def forward(self, x, y):
        a = x.half()
        b = y.half()
        c = x.bfloat16()
        d = y.bfloat16()
        low = (a + b) * a
        wide = (c + d) * c
        return low, wide, torch.relu((x - y) * x)
"""


def _publish(root: Path, dtype: str = "") -> Path:
    source: Path = root / "input"
    source.mkdir(exist_ok=True)
    (source / "model.py").write_text(_MODEL, encoding="utf-8")
    output: Path = root / (dtype or "inferred")
    report: dict[str, Any] = compile_files(
        source,
        project_root=source,
        entry="Mixed",
        stage="optimize",
        inputs={name: {"shape": [31, 37], "dtype": "fp32"} for name in ("x", "y")},
        dtype=dtype,
        instrument_dispatch=True,
        emit_source=output,
    )
    regions: list[dict[str, Any]] = report["deployment"]["device_regions"]
    # Each region has a single arithmetic ABI. An explicit format applies
    # to every device cut; otherwise each cast governs its own consumers.
    forward: dict[str, Any] = next(
        fn
        for fn in report["optimization"]["functions"]
        if fn["symbol"].endswith(".Mixed.forward")
    )
    types: dict[int, str] = {
        op["id"]: op["type"]["dtype"]
        for block in forward["blocks"]
        for op in block["instructions"]
    }
    formats: list[set[str]] = [
        {types[term] for term in region["performed"]} for region in regions
    ]
    assert all(len(group) == 1 for group in formats)
    assert sorted(next(iter(group)) for group in formats) == (
        [dtype] if dtype else ["bf16", "fp16", "fp32"]
    )
    return output / "model.py"


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_explicit_dtype_keeps_other_arithmetic_in_the_library(
    tmp_path: Path, dtype: str
) -> None:
    _publish(tmp_path, dtype)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_region_precision_follows_live_conversions(tmp_path: Path, device: str) -> None:
    torch: Any = pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    env: dict[str, str] = {**os.environ, "TRITON_INTERPRET": "0"}
    if device == "cpu":
        env.update(TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    elif (
        not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability()[0] < 8
    ):
        pytest.skip("CUDA device with bfloat16 support required")
    model: Path = _publish(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from typing import Any
sys.modules["proofline"] = None
torch.manual_seed(1737)
device: str = sys.argv[3]
before: Any = runpy.run_path(sys.argv[1])["Mixed"]().eval()
module: dict[str, Any] = runpy.run_path(sys.argv[2])
after: Any = module["Mixed"]().eval()
with torch.inference_mode():
    x: torch.Tensor = torch.randn(31, 37, device=device)
    y: torch.Tensor = torch.randn_like(x)
    for i in range(3):
        # Halfway cases include both even and odd low bits and carry
        # across 2.0. Rounding only the final result changes these values.
        x[0, :8] = torch.tensor([1., 1.0078125, 1.9921875, 1., 1.0009765625, 1.9990234375, 0., -0.], device=device)
        y[0, :3] = 2.0 ** -8
        y[0, 3:6] = 2.0 ** -11
        y[0, 6:8] = 1.
        actual: tuple[torch.Tensor, ...] = after(x, y)
        expected: tuple[torch.Tensor, ...] = before(x, y)
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        for low, reference in zip(actual[:2], expected[:2]):
            assert torch.equal(low.signbit(), reference.signbit())
        x.mul_(-0.75)
    stats: dict[str, Any] = module["_proofline_gpu"].proofline_dispatch_stats()
    prefix: str = "triton_interpreter:" if device == "cpu" else "triton:graph:"
    assert len(stats) == 3 and all(rec["last"].startswith(prefix) for rec in stats.values()), stats
""",
            str(tmp_path / "input" / "model.py"),
            str(model),
            device,
        ],
        env=env,
        check=True,
    )
