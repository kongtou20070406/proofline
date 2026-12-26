"""Use the same physical plan on both sides of a composed module call."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

_TYPES: str = """
class Dense(nn.Linear):
    pass

class Tube(nn.Sequential):
    pass

class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = Dense(5, 11)

    def forward(self, x):
        return self.proj(x)

"""


_MODELS: dict[str, str] = {
    "wrapped": """        self.seq = Tube(Adapter(), nn.ReLU())

    def forward(self, x):
        return self.seq(x)
""",
    "prefix": """        self.seq = nn.Sequential(nn.Flatten(), nn.Linear(15, 11))

    def forward(self, x):
        state = self.seq(input=x)
        return F.relu(state)
""",
    "suffix": """        self.seq = nn.Sequential(nn.ReLU(), nn.Flatten())

    def forward(self, x):
        return self.seq(x + x)
""",
    "through": """        self.seq = nn.Sequential(
            nn.Linear(5, 11), nn.GELU(approximate="tanh"), nn.Linear(11, 5)
        )

    def forward(self, x):
        return F.relu(self.seq(x))
""",
    "absent": """        self.proj = nn.Linear(5, 11, bias=False)

    def forward(self, x):
        h = F.linear(x, self.proj.weight, self.proj.bias)
        return F.relu(h)
""",
}


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from proofline.source import compile_files

    root: Path = tmp_path_factory.mktemp("continuations")
    for label, body in _MODELS.items():
        src: Path = root / label / "original"
        src.mkdir(parents=True)
        model: Path = src / "layer.py"
        model.write_text(
            "from torch import nn\n"
            "from torch.nn import functional as F\n"
            + (_TYPES if label == "wrapped" else "")
            + "class Layer(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n" + body,
            encoding="utf-8",
        )
        out: Path = src.parent / "export"
        # Exercise the multi-launch alternative independently of relative
        # prices; the two kernels share a hidden edge inside one invocation.
        profile: dict[str, Any] | None = (
            {"choices": {"gpu_chain": "triton.materialize"}}
            if label == "through"
            else None
        )
        report: dict[str, Any] = compile_files(
            model,
            project_root=src,
            entry="Layer",
            stage="optimize",
            inputs={"x": [7, 3, 5]},
            semantics="numerical",
            backend="triton",
            profile=profile,
            inference=True,
            instrument_dispatch=True,
            cuda_graphs=False,
            emit_source=out,
        )
        region: dict[str, Any]
        (region,) = report["deployment"]["device_regions"]
        assert len(region["launches"]) == (2 if label == "through" else 1)
        assert set(region["choice_ids"]) <= {
            choice["id"]
            for fn in report["optimization"]["functions"]
            for choice in fn["gpu_choices"]
        }
        compile((out / model.name).read_bytes(), str(out / model.name), "exec")
    return root


@pytest.mark.parametrize("interpret", [False, True], ids=["torch", "triton"])
def test_dispatch_preserves_host_work_before_and_after_the_region(
    projects: Path, interpret: bool
) -> None:
    pytest.importorskip("torch")
    if interpret:
        pytest.importorskip("triton", minversion="3.3")
    subprocess.run(
        [sys.executable, "-I", "-B", __file__, str(projects), str(int(interpret))],
        check=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TRITON_INTERPRET": "1" if interpret else "0",
        },
    )


def _run(folder: Path, label: str, interpret: bool) -> None:
    import torch
    from torch import Tensor, nn

    original: nn.Module = runpy.run_path(str(folder / "original/layer.py"))[
        "Layer"
    ]().eval()
    project: dict[str, Any] = runpy.run_path(str(folder / "export/layer.py"))
    deployed: nn.Module = project["Layer"]().eval()
    deployed.load_state_dict(original.state_dict())
    x: Tensor = torch.randn(7, 3, 5)
    expected: Tensor = original(x)
    if label in ("prefix", "suffix"):
        calls: list[int] = []

        def watch(layer: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
            calls.append(output.numel())

        position: int = 0 if label == "prefix" else 1
        with deployed.seq[position].register_forward_hook(watch):
            torch.testing.assert_close(deployed(x), expected)
        assert calls == [x.numel()]
    else:
        torch.testing.assert_close(deployed(x), expected)
    if interpret:
        stats: dict[str, Any] = project["_proofline_gpu"].proofline_dispatch_stats()
        assert all(
            row["last"].startswith("triton_interpreter:") for row in stats.values()
        )
    if label == "wrapped":

        def substitute(
            layer: nn.Module, args: tuple[Tensor, ...], output: Tensor
        ) -> Tensor:
            return output + 5.0

        for receiver in (deployed.seq[0], deployed.seq[0].proj):
            with (
                receiver.register_forward_hook(substitute),
                original.seq[0].register_forward_hook(substitute),
            ):
                torch.testing.assert_close(deployed(x), original(x))

        class Alternative(nn.Linear):
            def forward(self, x: Tensor) -> Tensor:
                return super().forward(x) - 5.0

        replacement: nn.Module = Alternative(5, 11).eval()
        original.seq[0].proj = replacement
        deployed.seq[0].proj = replacement
        torch.testing.assert_close(deployed(x), original(x))

    if label == "absent":
        for layer in (original, deployed):
            layer.proj.bias = nn.Parameter(torch.full((11,), 3.0))
        torch.testing.assert_close(deployed(x), original(x))


if __name__ == "__main__":
    import torch

    sys.modules["proofline"] = None
    torch.manual_seed(31)
    torch.set_num_threads(1)
    with torch.inference_mode():
        for key in _MODELS:
            _run(Path(sys.argv[1]) / key, key, bool(int(sys.argv[2])))
