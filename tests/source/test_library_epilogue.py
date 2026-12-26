"""A Torch GEMM epilogue is a physical alternative, not a generated kernel."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files


def _export(
    folder: Path,
    activation: str,
    *,
    bias: bool = True,
    **options: Any,
) -> dict[str, Any]:
    project: Path = folder / "source"
    project.mkdir()
    (project / "model.py").write_text(
        f"""from torch import nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(128, 512, bias={bias})

    def forward(self, x):
        hidden = self.project(x)
        return {activation}
""",
        encoding="utf-8",
    )
    return compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Layer",
        inputs={"x": [2, 7, 128]},
        inference=True,
        semantics="numerical",
        cuda_graphs=False,
        emit_source=folder / "export",
        **options,
    )["deployment"]


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
@pytest.mark.parametrize("gelu", [True, False])
def test_library_is_selected_offline_without_optional_kernel_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch: str, gelu: bool
) -> None:
    activation: str = "F.gelu(hidden, approximate='tanh')" if gelu else "F.relu(hidden)"
    plan: dict[str, Any] = _export(tmp_path, activation, dispatch=dispatch)
    assert any(d["selected"] == "torch.library_epilogue" for d in plan["decisions"])
    (region,) = plan["device_regions"]
    assert region["providers"] == ["torch"]
    assert region["kernels"] == ["torch._addmm_activation"]
    output: Path = tmp_path / "export"
    code: str = "\n".join(p.read_text(encoding="utf-8") for p in output.rglob("*.py"))
    assert "import triton" not in code
    assert "_addmm_activation" in code
    assert "def _kernel_" not in code
    assert "def _lookup(" not in code

    torch: Any = pytest.importorskip("torch")
    # Test the normal import on a deployment lacking the private ATen entry.
    monkeypatch.delattr(torch, "_addmm_activation", raising=False)
    module: dict[str, Any] = runpy.run_path(str(output / "model.py"))
    layer: Any = module["Layer"]().eval()
    x: Any = torch.randn(2, 7, 128, requires_grad=True)
    with torch.inference_mode():
        for _ in range(2):
            layer.project.bias.add_(0.25)
            hidden: Any = layer.project(x)
            expected: Any = (
                torch.nn.functional.gelu(hidden, approximate="tanh")
                if gelu
                else torch.relu(hidden)
            )
            torch.testing.assert_close(layer(x), expected)
    layer(x).sum().backward()
    assert x.grad is not None
    assert layer.project.weight.grad is not None


@pytest.mark.parametrize(
    ("activation", "bias", "dtype", "backend"),
    [
        ("F.gelu(hidden)", True, "fp32", "auto"),
        ("F.gelu(hidden, approximate='tanh')", True, "fp16", "auto"),
        ("F.relu(hidden)", False, "fp32", "auto"),
        ("F.relu(hidden)", True, "fp32", "triton"),
    ],
)
def test_library_respects_math_storage_bias_and_provider_choice(
    tmp_path: Path, activation: str, bias: bool, dtype: str, backend: str
) -> None:
    plan: dict[str, Any] = _export(
        tmp_path, activation, bias=bias, dtype=dtype, backend=backend
    )
    assert all(d["selected"] != "torch.library_epilogue" for d in plan["decisions"])
    assert all(
        "torch._addmm_activation" not in region["kernels"]
        for region in plan["device_regions"]
    )


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
def test_cuda_library_call_uses_live_parameters_and_yields_to_autocast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dispatch: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    native: Any = getattr(torch, "_addmm_activation", None)
    if not (torch.version.cuda and torch.cuda.is_available() and native):
        pytest.skip("CUDA Torch with the GEMM activation entry required")
    _export(tmp_path, "F.gelu(hidden, approximate='tanh')", dispatch=dispatch)
    calls: list[tuple[int, ...]] = []

    def observe(bias: Any, x: Any, weight: Any, *, use_gelu: bool = False) -> Any:
        assert use_gelu
        calls.append(tuple(x.shape))
        return native(bias, x, weight, use_gelu=True)

    monkeypatch.setattr(torch, "_addmm_activation", observe)
    module: dict[str, Any] = runpy.run_path(str(tmp_path / "export" / "model.py"))
    layer: Any = module["Layer"]().cuda().eval()
    x: Any = torch.randn(2, 7, 128, device="cuda")
    with torch.inference_mode():
        for _ in range(2):
            layer.project.weight.normal_(0, 0.1)
            expected: Any = torch.nn.functional.gelu(
                layer.project(x), approximate="tanh"
            )
            torch.testing.assert_close(layer(x), expected, atol=1e-5, rtol=2e-5)
        with torch.autocast(device_type="cuda"):
            expected = torch.nn.functional.gelu(layer.project(x), approximate="tanh")
            torch.testing.assert_close(layer(x), expected)
    assert calls == [(14, 128), (14, 128)]
