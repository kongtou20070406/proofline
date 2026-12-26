"""Use one exported program on a worker without compiler or GPU packages."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, Dispatch, compile_files

pytest.importorskip("torch")


def _export(root: Path, backend: Backend, dispatch: Dispatch) -> Path:
    project: Path = root / "source"
    project.mkdir(exist_ok=True)
    (project / "model.py").write_text(
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(x + y) * x
""",
        encoding="utf-8",
    )
    output: Path = root / f"{backend}-{dispatch}"
    report: dict[str, Any] = compile_files(
        project,
        project_root=project,
        entry="Layer",
        stage="optimize",
        backend=backend,
        dispatch=dispatch,
        inputs={"x": [3, 37], "y": [3, 37]},
        inference=True,
        instrument_dispatch=True,
        emit_source=output,
    )
    assert report["deployment"]["device_regions"]
    return output / "model.py"


# The worker imports torch before installing the finder. Both CPU-only
# wheels and CUDA wheels running on a machine without a driver take part.
_WORKER: str = """from __future__ import annotations
import os
import runpy
import sys
from typing import Any
import torch

attempts: list[str] = []
class MissingAccelerators:
    def find_spec(self, name: str, *args: Any) -> None:
        if name.split(".")[0] in {"triton", "cuda"}:
            attempts.append(name)
            raise OSError("optional accelerator library is unavailable")

def no_probe(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("a CPU forward tried to initialize CUDA")

sys.modules["proofline"] = None
for name in list(sys.modules):
    if name.split(".")[0] in {"triton", "cuda"}:
        del sys.modules[name]
sys.meta_path.insert(0, MissingAccelerators())
torch.cuda.is_available = torch.cuda.get_device_capability = no_probe
torch.cuda.current_device = torch.cuda.is_current_stream_capturing = no_probe
interpret: bool = os.environ["TRITON_INTERPRET"] == "1"
for path in sys.argv[1:]:
    attempts.clear()
    module: dict[str, Any] = runpy.run_path(path)
    layer: Any = module["Layer"]().eval()
    assert not attempts, attempts
    x: torch.Tensor = torch.linspace(-1, 1, 111).reshape(3, 37)
    y: torch.Tensor = torch.full_like(x, 0.125)
    with torch.inference_mode():
        for sample in (x, x + 1):
            torch.testing.assert_close(layer(sample, y), torch.relu(sample + y) * sample)
    (record,) = module["_proofline_gpu"].proofline_dispatch_stats().values()
    reason: str = "backend_unavailable" if interpret else "device"
    assert record["counts"] == {"reference:" + reason: 2}, record
    assert attempts == (["triton"] if interpret else []), attempts
    x.requires_grad_()
    layer(x, y).sum().backward()
    torch.testing.assert_close(x.grad, torch.relu(x + y) + x * (x + y > 0))
    assert attempts == (["triton"] if interpret else []), attempts
"""


def test_cpu_import_and_forward_leave_optional_backends_unloaded(
    tmp_path: Path,
) -> None:
    default: Path = _export(tmp_path, "auto", "multiversion")
    cuda: Path = _export(tmp_path, "cuda", "adaptive")
    # The interpreter exercises the same cold import as a real Triton launch
    # without requiring a GPU. Failed resolution is cached across calls.
    for mode, paths in (("0", (default, cuda)), ("1", (default,))):
        subprocess.run(
            [sys.executable, "-I", "-B", "-c", _WORKER, *map(str, paths)],
            check=True,
            env={**os.environ, "TRITON_INTERPRET": mode, "CUDA_VISIBLE_DEVICES": ""},
        )
