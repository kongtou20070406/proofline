"""Exercise generated launchers, independently of CPU group simulation."""

import os
import subprocess
import sys

import pytest
import torch
from torch import nn

from proofline import lower_fx_module_to_triton as lower


@pytest.mark.parametrize("verify", [True, False])
def test_only_fresh_dense_floating_results_use_the_vector_launcher(tmp_path, verify):
    import runpy

    pytest.importorskip("triton")

    class Add(nn.Module):
        def forward(self, x):
            return x + 1

    model = Add().eval()
    for x, reason in [
        (torch.tensor([2**60]), "dtype"),
        (torch.tensor([2**30], dtype=torch.float64), "dtype"),
        (torch.arange(8.0).view(2, 4).T, "strides"),
    ]:
        report = lower(model, x, dtype="fp32", verify_cpu=verify)
        (kernel,) = report["kernels"]
        assert kernel["sample_dispatch"]["route"] == "reference"
        assert reason in kernel["fallback_reason"]
        if verify:
            assert report["cpu_semantic_parity"]["verified"]
        # Run the exported reference branch; no GPU or interpreter required.
        path = tmp_path / "fallback.py"
        path.write_text(report["combined_code"], encoding="utf-8")
        result = runpy.run_path(str(path))["run_fused_module"](model, x)
        torch.testing.assert_close(result, model(x), check_stride=True, atol=0, rtol=0)


def test_forwarding_an_input_does_not_prevent_an_independent_fusion():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.same = nn.Identity()

        def forward(self, x):
            return self.same(x), torch.relu(x + 1)

    report = lower(Block(), torch.ones(2, 4), dtype="fp32")
    by_pattern = {k["pattern"]: k for k in report["kernels"]}
    assert "alias" in by_pattern["unfused_fallback"]["fallback_reason"]
    assert by_pattern["fused_pointwise_dag"]["fx_nodes"] == ["add", "relu"]
    assert report["fused_kernels"] == 1 and report["unfused_kernels"] == 2
    assert report["cpu_semantic_parity"]["verified"]


@pytest.mark.parametrize("rank", [2, 3, 4])
def test_only_elide_a_linear_view_when_it_does_not_escape(rank, tmp_path):
    import runpy

    class Project(nn.Module):
        def __init__(self, activate):
            super().__init__()
            self.layer = nn.Linear(16, 19)
            self.activate = activate

        def forward(self, x):
            y = self.layer(x)
            return torch.relu(y) if self.activate else y

    x = torch.randn(*(2,) * (rank - 1), 16)
    plain = Project(False).eval()
    with torch.no_grad():
        expected = plain(x)
    report = lower(plain, x, dtype="fp32")
    (kernel,) = report["kernels"]
    # Some Torch versions return a view of a flattened addmm allocation.
    if expected._base is not None:
        assert kernel["sample_dispatch"]["route"] == "reference"
        assert "view" in kernel["fallback_reason"]
        pytest.importorskip("triton")
        path = tmp_path / "linear.py"
        path.write_text(report["combined_code"], encoding="utf-8")
        with torch.no_grad():
            actual = runpy.run_path(str(path))["run_fused_module"](plain, x)
        assert actual._base.shape == expected._base.shape
        torch.testing.assert_close(actual, expected, check_stride=True, atol=0, rtol=0)
    else:
        assert kernel["sample_dispatch"]["route"] == "triton"
    assert report["cpu_semantic_parity"]["verified"]

    fused = lower(Project(True), x, dtype="fp32")
    (kernel,) = fused["kernels"]
    assert kernel["pattern"] == "fused_gemm_epilogue"
    assert kernel["fx_nodes"] == ["layer", "relu"]
    assert fused["cpu_semantic_parity"]["verified"]


def test_stitched_product_and_saved_residual_own_their_outputs(tmp_path):
    pytest.importorskip("triton", minversion="3.3")

    class Block(nn.Module):
        def forward(self, x, w):
            product = x @ w
            residual = product + product
            return product, residual, torch.softmax(residual, dim=-1)

    args = (torch.randn(2, 3, 16), torch.randn(16, 19))
    report = lower(Block(), args, "h100", dtype="fp32")
    assert [k["pattern"] for k in report["kernels"]] == [
        "fused_gemm_epilogue",
        "fused_rowwise_reduction",
    ]
    assert all(k["sample_dispatch"]["route"] == "triton" for k in report["kernels"])
    (tmp_path / "block.py").write_text(report["combined_code"], encoding="utf-8")
    # Triton selects its interpreter on import. Exercise both emitted kernels
    # on a partial tile, not the reference op or the FP32 group simulator.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import torch
from proofline.hardware.triton_compat import patch_triton_cpu_interpreter
patch_triton_cpu_interpreter()
from block import run_fused_module
torch.manual_seed(7)
x = torch.randn(2, 3, 16)
w = torch.randn(16, 19) / 4
p = x @ w
r = p + p
expected = (p, r, torch.softmax(r, dim=-1))
out = run_fused_module({}, x, w)
torch.testing.assert_close(out, expected, check_stride=True)
assert [t._base is not None for t in out] == [False, False, False]
assert len({t.data_ptr() for t in out}) == 3
""",
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(__import__("pathlib").Path(__file__).resolve().parents[2]),
            "TRITON_INTERPRET": "1",
        },
        cwd=tmp_path,
        check=True,
    )
