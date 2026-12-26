"""A sequence of live modules shares one dispatch, including on a late miss."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pytest

_MODELS: dict[str, str] = {
    "statements": """        self.first = nn.Linear(23, 41)
        self.last = nn.Linear(41, 19)

    def forward(self, x):
        x: Tensor = F.relu(self.first(x))
        return F.relu(self.last(x))
""",
    "container": """        self.layers = nn.Sequential(
            nn.Linear(23, 41), nn.ReLU(),
            nn.Sequential(nn.Linear(41, 19), nn.ReLU()),
        )

    def forward(self, x):
        return self.layers(x)
""",
}

_HOST: str = """from torch import nn

class Reverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.visits = 0

    def forward(self, x):
        self.visits += 1
        return x.flip(-1)

class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(13, 17), nn.ReLU(), Reverse(), nn.Linear(17, 7), nn.ReLU()
        )

    def forward(self, x):
        return self.layers(x)
"""


# Exercise independent physical cuts rather than a whole-chain quote.
_SPLIT: dict[str, str] = {"gpu_linear": "triton.linear_epilogue"}


def _publish(
    folder: Path,
    source: str,
    entry: str,
    inputs: dict[str, Any],
    *,
    dispatch: Literal["static", "multiversion"] = "multiversion",
    backend: Literal["auto", "triton"] = "triton",
    choices: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    from proofline.source import compile_files

    src: Path = folder / "original"
    src.mkdir(parents=True, exist_ok=True)
    model: Path = src / "m.py"
    model.write_text(source, encoding="utf-8")
    out: Path = folder / dispatch
    result: dict[str, Any] = compile_files(
        model,
        project_root=src,
        entry=entry,
        stage="optimize",
        inputs=inputs,
        semantics="numerical",
        backend=backend,
        profile={"choices": choices} if choices else None,
        dispatch=dispatch,
        inference=True,
        cuda_graphs=False,
        instrument_dispatch=dispatch != "static",
        emit_source=out,
    )
    for path in out.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    return result["deployment"]["device_regions"]


class Exports(NamedTuple):
    root: Path
    schedules: dict[str, list[dict[str, Any]]]


@pytest.fixture(scope="module")
def projects(tmp_path_factory: pytest.TempPathFactory) -> Exports:
    root: Path = tmp_path_factory.mktemp("region-composition")
    schedules: dict[str, list[dict[str, Any]]] = {}
    for label, body in _MODELS.items():
        source: str = (
            "from torch import Tensor, nn\n"
            "from torch.nn import functional as F\n"
            "class Chain(nn.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n" + body
        )
        schedules[label + "-static"] = _publish(
            root / label,
            source,
            "Chain",
            {"x": [23]},
            dispatch="static",
            choices=_SPLIT,
        )
        schedules[label] = _publish(
            root / label, source, "Chain", {"x": [5, 23]}, choices=_SPLIT
        )
    for label, expr in (("vector", "x @ w"), ("matrix", "torch.mm(x, w)")):
        source = (
            "import torch\n"
            "class Product(torch.nn.Module):\n"
            "    def forward(self, x, w):\n"
            f"        return torch.relu({expr})\n"
        )
        schedules[label] = _publish(
            root / label,
            source,
            "Product",
            {"x": [23] if label == "vector" else [5, 23], "w": [23, 19]},
        )
    schedules["host"] = _publish(root / "host", _HOST, "Chain", {"x": [5, 13]})
    return Exports(root, schedules)


def test_implicit_ports_and_named_activations_share_a_schedule(
    projects: Exports,
) -> None:
    plans: dict[str, list[dict[str, Any]]] = projects.schedules
    for label in _MODELS:
        # The second product's K comes from inside the container.
        # No host-local name exists for that intermediate.
        widths: set[str] = {
            item.split(".")[-1]
            for row in plans[label + "-static"]
            for item in row["folded"]
        }
        assert {"k=23", "n=41", "k=41", "n=19"} <= widths
        region: dict[str, Any]
        (region,) = plans[label]
        assert len(region["launches"]) == 2
        assert len(set(region["choice_ids"])) == 2
        assert len(region["inputs"]) == 5  # activation and four live slots
    assert len(plans["vector"]) == len(plans["matrix"]) == 1
    assert [len(row["launches"]) for row in plans["host"]] == [1, 1]


def test_distinct_arithmetic_domains_keep_independent_launches(tmp_path: Path) -> None:
    source: str = (
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        return torch.relu(x * 2.) + x, torch.relu(y * 2.) + y\n"
    )
    for peer, dtype, expected in (
        ("cuda:0", "fp32", 1),
        ("cuda:1", "fp32", 2),
        ("cuda:0", "fp16", 2),
    ):
        regions: list[dict[str, Any]] = _publish(
            tmp_path / (dtype + str(expected)),
            source,
            "Block",
            {
                "x": {"shape": [4, 23], "device": "cuda:0", "dtype": "fp32"},
                "y": {"shape": [4, 23], "device": peer, "dtype": dtype},
            },
        )
        assert len(regions) == expected
        assert sum(len(region["launches"]) for region in regions) == 2


def test_library_and_generated_share_one_preflight(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch
    from torch import Tensor, nn

    source: str = """from torch import nn
from torch.nn import functional as F

class Parallel(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(23, 41)
        self.b = nn.Linear(23, 19)

    def forward(self, x, y):
        return F.relu(self.a(x)), F.silu(self.b(y))
"""
    region: dict[str, Any]
    (region,) = _publish(
        tmp_path,
        source,
        "Parallel",
        {"x": [5, 23], "y": [5, 23]},
        backend="auto",
        choices={
            f"m.Parallel.forward:gpu_linear:{source.index('F.silu(')}": "triton.linear_epilogue"
        },
    )
    assert region["providers"] == ["torch", "triton"]
    assert region["kernels"][0] == "torch._addmm_activation"
    assert len(set(region["choice_ids"])) == 2
    original: nn.Module = runpy.run_path(str(tmp_path / "original" / "m.py"))[
        "Parallel"
    ]().eval()
    module: dict[str, Any] = runpy.run_path(str(tmp_path / "multiversion" / "m.py"))
    layer: nn.Module = module["Parallel"]().eval()
    layer.load_state_dict(original.state_dict())
    x: Tensor = torch.randn(5, 23)
    y: Tensor = torch.randn(5, 23)
    with torch.no_grad():
        torch.testing.assert_close(layer(x, y), original(x, y))
    stats: dict[str, Any] = module["_proofline_gpu"].proofline_dispatch_stats()
    assert {row["backend"] for row in stats.values()} == {"torch", "triton"}
    assert {row["last"] for row in stats.values()} == {"reference:device"}


def test_late_module_change_precedes_every_launch(projects: Exports) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    subprocess.run(
        [sys.executable, "-I", "-B", __file__, str(projects.root)],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


def _exercise(folder: Path, label: str) -> None:
    import torch
    from torch import Tensor, nn

    original: nn.Module = runpy.run_path(str(folder / "original" / "m.py"))[
        "Chain"
    ]().eval()
    module: dict[str, Any] = runpy.run_path(str(folder / "multiversion" / "m.py"))
    layer: nn.Module = module["Chain"]().eval()
    layer.load_state_dict(original.state_dict())
    direct: nn.Module = runpy.run_path(str(folder / "static" / "m.py"))[
        "Chain"
    ]().eval()
    direct.load_state_dict(original.state_dict())
    stats: Any = module["_proofline_gpu"].proofline_dispatch_stats
    name: str = "layers.2.0" if label == "container" else "last"
    x: Tensor = torch.randn(5, 23)
    torch.testing.assert_close(direct(x[0]), original(x[0]))

    def shift(owner: nn.Module, inputs: tuple[Tensor, ...], value: Tensor) -> Tensor:
        return value + 1

    torch.testing.assert_close(layer(x), original(x))
    warm: dict[str, Any] = stats()
    assert len(warm) == 2
    assert all(v["last"].startswith("triton_interpreter:") for v in warm.values())
    late: nn.Module = layer.get_submodule(name)
    peer: nn.Module = original.get_submodule(name)
    with late.register_forward_hook(shift), peer.register_forward_hook(shift):
        torch.testing.assert_close(layer(x), original(x))
    assert stats() == warm

    # A preceding hook can replace a later receiver. The fallback must
    # resolve that receiver when its statement runs, not at region entry.
    first: str = "layers.0" if label == "container" else "first"

    def replace_last(owner: nn.Module) -> None:
        parent, _, field = name.rpartition(".")
        previous: nn.Module = owner.get_submodule(name)
        scope: nn.Module = owner.get_submodule(parent)

        def replace(mod: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
            setattr(scope, field, nn.Identity().eval())

        early: nn.Module = owner.get_submodule(first)
        expected: Tensor = torch.relu(early(x))
        with early.register_forward_hook(replace):
            torch.testing.assert_close(owner(x), expected)
        setattr(scope, field, previous)

    replace_last(layer)
    assert stats() == warm

    # The second operation alone misses its physical layout domain.
    # Validate that the first one was also sent to the reference branch.
    saved: nn.Parameter = late.weight
    late.weight = nn.Parameter(saved.T.contiguous().T)
    torch.testing.assert_close(layer(x), original(x))
    assert all(v["last"].startswith("reference:") for v in stats().values())
    late.weight = saved
    # A vector has an empty batch prefix and one physical row. The next
    # product must see the vector shape of the intermediate, not (1, K).
    torch.testing.assert_close(layer(x[0]), original(x[0]))
    assert all(v["last"].startswith("triton_interpreter:") for v in stats().values())


def _vector_contract(root: Path) -> None:
    import torch
    from torch import Tensor

    x: Tensor = torch.randn(23)
    w: Tensor = torch.randn(23, 19)
    for label in ("vector", "matrix"):
        module: dict[str, Any] = runpy.run_path(
            str(root / label / "multiversion" / "m.py")
        )
        fn: torch.nn.Module = module["Product"]().eval()
        if label == "vector":
            torch.testing.assert_close(fn(x, w), torch.relu(x @ w))
            path: str = "triton_interpreter:"
        else:
            with pytest.raises(RuntimeError):
                fn(x, w)
            path = "reference:rank"
        (row,) = module["_proofline_gpu"].proofline_dispatch_stats().values()
        assert row["last"].startswith(path)


def _host_boundary(folder: Path) -> None:
    import torch
    from torch import Tensor, nn

    original: nn.Module = runpy.run_path(str(folder / "original" / "m.py"))[
        "Chain"
    ]().eval()
    module: dict[str, Any] = runpy.run_path(str(folder / "multiversion" / "m.py"))
    layer: nn.Module = module["Chain"]().eval()
    layer.load_state_dict(original.state_dict())
    x: Tensor = torch.randn(5, 13)
    torch.testing.assert_close(layer(x), original(x))
    stats: dict[str, Any] = module["_proofline_gpu"].proofline_dispatch_stats()
    assert all(v["last"].startswith("triton_interpreter:") for v in stats.values())

    def evaluate(net: nn.Module) -> Tensor:
        def rebind(mod: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
            net.layers[3] = nn.Identity().eval()

        with net.layers[2].register_forward_hook(rebind):
            return net(x)

    # A host operator can change the next receiver. A late miss resumes
    # from that operator's output instead of evaluating the prefix twice.
    torch.testing.assert_close(evaluate(layer), evaluate(original))
    assert layer.layers[2].visits == original.layers[2].visits == 2


if __name__ == "__main__":
    import torch

    sys.modules["proofline"] = None
    torch.manual_seed(17)
    torch.set_num_threads(1)
    with torch.no_grad():
        for key in _MODELS:
            _exercise(Path(sys.argv[1]) / key, key)
        _vector_contract(Path(sys.argv[1]))
        _host_boundary(Path(sys.argv[1]) / "host")
