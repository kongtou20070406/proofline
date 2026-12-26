"""A physical candidate can share math without sharing module-call effects."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any, NamedTuple

import pytest


class _Case(NamedTuple):
    constructor: str
    body: str
    receiver: str
    result: str = "Tensor"


_LINEAR: str = "self.up = nn.Linear(17, 17)"
_CASES: dict[str, _Case] = {
    "direct": _Case(_LINEAR, "return F.relu(self.up(x))", "up"),
    "pre_norm": _Case(
        _LINEAR + "\n        self.norm = nn.LayerNorm(17)",
        "return F.relu(self.up(self.norm(x)))",
        "up",
    ),
    "indexed": _Case(
        "self.paths = nn.ModuleList([nn.Linear(17, 17), nn.Linear(17, 17)])",
        "x = self.paths[1](input=x)\n        return F.relu(x)",
        "paths.1",
    ),
    "functional": _Case(
        _LINEAR,
        "h = F.linear(x, self.up.weight, self.up.bias)\n        return F.relu(h)",
        "up",
    ),
    "sequence": _Case(
        "self.net = nn.Sequential(nn.Sequential(nn.Linear(17, 23), "
        "nn.GELU(approximate='tanh')), nn.Linear(23, 17))",
        "return self.net(x)",
        "net",
    ),
    "write": _Case(
        _LINEAR,
        "h = self.up(x)\n        x.add_(1.0)\n        return F.relu(h)",
        "up",
    ),
    "intervening": _Case(
        _LINEAR,
        "h = self.up(x)\n        x = x + 1.0\n        return F.relu(h), x",
        "up",
        "tuple[Tensor, Tensor]",
    ),
}
_EFFECT_BOUNDARIES: set[str] = {"write", "intervening"}


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, set[str]]:
    from proofline.source import compile_files

    root: Path = tmp_path_factory.mktemp("projections")
    published: set[str] = set()
    for label, case in _CASES.items():
        src: Path = root / label / "original"
        src.mkdir(parents=True)
        path: Path = src / "layer.py"
        path.write_text(
            f"""from torch import Tensor, nn
from torch.nn import functional as F

class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        {case.constructor}

    def forward(self, x: Tensor) -> {case.result}:
        {case.body}
""",
            encoding="utf-8",
        )
        out: Path = src.parent / "export"
        report: dict[str, Any] = compile_files(
            path,
            project_root=src,
            stage="optimize",
            entry="Layer",
            inputs={"x": [5, 17]},
            inference=True,
            semantics="numerical",
            backend="triton",
            instrument_dispatch=True,
            emit_source=out,
        )
        if report["deployment"]["device_regions"]:
            published.add(label)
        compile((out / path.name).read_bytes(), str(out / path.name), "exec")
    return root, published


def test_module_and_tensor_projections_emit_executable_regions(
    projects: tuple[Path, set[str]],
) -> None:
    # A mutation can split a cut. Every other case must offer more than
    # a faithful reference copy, even on a compiler host without PyTorch.
    _, published = projects
    assert _CASES.keys() - _EFFECT_BOUNDARIES <= published


@pytest.mark.parametrize("interpret", [False, True], ids=["torch-only", "triton-cpu"])
def test_published_module_follows_live_python_bindings(
    projects: tuple[Path, set[str]], interpret: bool
) -> None:
    pytest.importorskip("torch")
    if interpret:
        pytest.importorskip("triton", minversion="3.3")
    # Triton's interpreter is selected on import. Run the entire lifecycle
    # under the selected policy in one process without the compiler.
    root, _ = projects
    subprocess.run(
        [sys.executable, "-I", "-B", __file__, str(root)],
        check=True,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TRITON_INTERPRET": "1" if interpret else "0",
        },
    )


def _exercise(folder: Path, label: str, receiver: str, interpret: bool) -> None:
    import torch
    from torch import Tensor, nn

    source: dict[str, Any] = runpy.run_path(str(folder / "original" / "layer.py"))
    export: dict[str, Any] = runpy.run_path(str(folder / "export" / "layer.py"))
    original: nn.Module = source["Layer"]().eval()
    deployed: nn.Module = export["Layer"]().eval()
    deployed.load_state_dict(original.state_dict(), strict=True)
    sample: Tensor = torch.linspace(-2, 2, 85).reshape(5, 17)

    def compare() -> None:
        x: Tensor = sample.clone()
        y: Tensor = sample.clone()
        torch.testing.assert_close(deployed(x), original(y))
        torch.testing.assert_close(x, y)

    compare()
    if interpret and label not in _EFFECT_BOUNDARIES:
        stats: dict[str, Any] = export["_proofline_gpu"].proofline_dispatch_stats()
        assert any(
            row["last"].startswith("triton_interpreter:") for row in stats.values()
        ), (label, stats)

    # A checkpoint can replace parameter objects after the first launch.
    original.load_state_dict(source["Layer"]().state_dict(), strict=True, assign=True)
    deployed.load_state_dict(
        {key: value.clone() for key, value in original.state_dict().items()},
        strict=True,
        assign=True,
    )
    compare()

    def hooked(
        layer: nn.Module, path: str
    ) -> tuple[Tensor | tuple[Tensor, Tensor], list[tuple[int, ...]]]:
        events: list[tuple[int, ...]] = []

        def shift(
            module: nn.Module,
            args: tuple[Tensor, ...],
            kwargs: dict[str, Tensor],
            result: Tensor,
        ) -> Tensor:
            events.append((len(args), len(kwargs)))
            return result + 0.75

        with layer.get_submodule(path).register_forward_hook(shift, with_kwargs=True):
            return layer(sample.clone()), events

    # Register one hook at a time: an outer hook must not mask a missed
    # activation hook. F.linear reads the parameters without calling up.
    paths: tuple[str, ...] = (
        (receiver, "net.0", "net.0.1") if label == "sequence" else (receiver,)
    )
    for path in paths:
        expected, calls = hooked(original, path)
        actual, observed = hooked(deployed, path)
        assert len(calls) == (0 if label == "functional" else 1)
        assert observed == calls
        torch.testing.assert_close(actual, expected)

    if label == "intervening":
        # A local read after the invocation must observe the pre-hook write,
        # even when the activation consuming the result comes later.
        def update(_: nn.Module, args: tuple[Tensor, ...]) -> None:
            args[0].add_(2.0)

        with (
            original.up.register_forward_pre_hook(update),
            deployed.up.register_forward_pre_hook(update),
        ):
            compare()

    if label == "indexed":
        # A wrapper installed after publication can observe a slot lookup.
        # The receiver, its parameters and the original call share one read.
        class Watched(nn.ModuleList):
            reads: int = 0

            def __getitem__(self, index: int) -> nn.Module:
                self.reads += 1
                return super().__getitem__(index)

        for layer in (original, deployed):
            layer.paths = Watched(layer.paths).eval()
        compare()
        assert original.paths.reads == deployed.paths.reads == 1

    if label == "pre_norm":
        # Python binds the receiver before evaluating the argument. Switching
        # the head from a norm hook affects the NEXT call, not the current one.
        def transition(layer: nn.Module) -> Tensor:
            def switch(_: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
                layer.up = nn.Identity().eval()

            with layer.norm.register_forward_hook(switch):
                return layer(sample.clone())

        torch.testing.assert_close(transition(deployed), transition(original))
        compare()
    elif label == "sequence":
        original.net[0][1].approximate = deployed.net[0][1].approximate = "none"
        compare()
        for layer in (original, deployed):
            layer.net[0][1].approximate = "tanh"
            layer.net.append(nn.Sigmoid().eval())
        compare()
        for layer in (original, deployed):
            del layer.net[-1]
            layer.net[0][1] = nn.SiLU().eval()
        compare()
    elif label != "functional":
        # A newly installed module may expose neither weight nor bias.
        parent, _, name = receiver.rpartition(".")
        for layer in (original, deployed):
            setattr(layer.get_submodule(parent), name, nn.Identity().eval())
        compare()


if __name__ == "__main__":
    import torch

    sys.modules["proofline"] = None
    interpreted: bool = os.environ["TRITON_INTERPRET"] == "1"
    if not interpreted:
        sys.modules["triton"] = None
    torch.manual_seed(101)
    torch.set_num_threads(1)
    with torch.no_grad():
        for name, spec in _CASES.items():
            _exercise(Path(sys.argv[1]) / name, name, spec.receiver, interpreted)
