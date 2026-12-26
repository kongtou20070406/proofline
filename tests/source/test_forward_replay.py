"""Exercise ordinary exported entry points; neither caller nor test captures them."""

from __future__ import annotations

import copy
import gc
import inspect
import runpy
import subprocess
import sys
import weakref
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

pytest.importorskip("torch")
import torch
from torch import Tensor, nn

_MODEL: str = """import torch
from torch import nn

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(17, 15)
        self.register_buffer("gain", torch.ones(15))
        self.factor = 0.25

    def forward(self, x):
        return self.proj(x).sin().relu() * self.gain + self.factor
"""

_PAIR: str = """import torch
from torch import nn

class Block(nn.Module):
    def forward(self, x, y, *, scale=0.25):
        z = (x + y).relu()
        return {"a": z.sin() * scale, "b": (z.cos(), z.tanh())}
"""

_CUDA: Any = pytest.mark.skipif(
    not torch.cuda.is_available() or not torch.version.cuda, reason="CUDA Graph replay"
)


def _publish(
    root: Path, source: str = _MODEL, **options: Any
) -> tuple[Path, dict[str, Any]]:
    project: Path = root / "input"
    project.mkdir(exist_ok=True)
    (project / "model.py").write_text(source)
    output: Path = root / "project"
    report: dict[str, Any] = compile_files(
        project, project_root=project, stage="optimize", emit_source=output, **options
    )
    return output / "model.py", report["deployment"]


def _load(file: Path) -> nn.Module:
    return runpy.run_path(str(file))["Block"]().eval()


def _observe(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    replays: list[int] = []
    original: Any = torch.cuda.CUDAGraph.replay

    def invoke(graph: torch.cuda.CUDAGraph) -> None:
        replays.append(id(graph))
        original(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", invoke)
    return replays


def test_replay_prices_both_boundaries_instead_of_charging_the_math_twice(
    tmp_path: Path,
) -> None:
    source: str = """from torch import nn
class Block(nn.Module):
    def forward(self, x):
        return x.relu().sin().cos().tanh()
"""

    def plan(rows: int, host_us: float = 0.0) -> dict[str, Any]:
        _, report = _publish(
            tmp_path,
            source,
            inputs={"x": [rows, 1024]},
            profile={
                "vendor": "nvidia",
                "peak_flops": 1e12,
                "bandwidth": 50e9,
                "launch_us": 2.0,
                "host_launch_us": host_us,
            },
        )
        return report

    small: dict[str, Any] = plan(4)
    assert small["replay_entries"] == ["model.Block.forward"]
    wide: dict[str, Any] = plan(1024)
    assert wide["cuda_graphs"] and not wide["replay_entries"]
    (cost,) = wide["replay_costs"]
    assert cost["selected"] == "direct" and not wide["companions"]
    assert cost["input_bytes"] == cost["output_bytes"] == 4 * 1024**2
    assert cost["submission_us"] == 6.0
    assert cost["boundary_us"] == pytest.approx(4 + 16 * 1024**2 / 50_000)
    assert plan(1024, 500.0)["replay_entries"] == ["model.Block.forward"]


def test_plain_export_has_a_replay_entry_and_keeps_the_author_api(
    tmp_path: Path,
) -> None:
    file, report = _publish(tmp_path)
    assert report["replay_entries"] == ["model.Block.forward"]
    eager: nn.Module = _load(tmp_path / "input/model.py")
    deployed: nn.Module = _load(file)
    deployed.load_state_dict(eager.state_dict(), strict=True)
    assert inspect.signature(deployed.forward) == inspect.signature(eager.forward)
    x: Tensor = torch.randn(4, 17)
    with torch.inference_mode():
        torch.testing.assert_close(deployed(x=x), eager(x))
    deployed.train()
    deployed(x).sum().backward()
    eager(x).sum().backward()
    torch.testing.assert_close(deployed.proj.weight.grad, eager.proj.weight.grad)
    # Replacing a deployment removes replay independently of any surviving
    # compiled regions. Only a file with no remaining GPU work loses its helper.
    for opts in (
        {"cuda_graphs": False},
        {"backend": "inductor"},
        {"training": True},
        {"objective": "memory"},
        {"memory_budget": "2MiB"},
    ):
        file, report = _publish(tmp_path, **opts)
        assert not report["replay_entries"]
        siblings: list[Path] = [p for p in file.parent.glob("*.py") if p != file]
        if report["device_regions"]:
            (helper,) = siblings
            assert "def make_replay(" not in helper.read_text()
            candidate: nn.Module = _load(file)
            candidate.load_state_dict(eager.state_dict())
            with torch.inference_mode():
                torch.testing.assert_close(candidate(x), eager(x))
        else:
            assert file.read_text() == _MODEL
            assert not siblings


@_CUDA
def test_optional_loss_resets_do_not_retire_a_warm_inference_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, report = _publish(
        tmp_path,
        """from torch import nn
class Block(nn.Module):
    def forward(self, x, targets=None):
        y = x.sin().tanh().relu()
        if targets is None:
            self.last_loss = None
        else:
            self.last_loss = (y - targets).square().mean()
        return y
""",
    )
    assert report["replay_entries"] == ["model.Block.forward"]
    model: nn.Module = _load(file).cuda()
    replays: list[int] = _observe(monkeypatch)
    with torch.inference_mode():
        x: Tensor = torch.randn(4, 17, device="cuda")
        model(x)
        model(x)
        # A long generation request calls the underlying forward with
        # additional arguments and may assign the same None repeatedly.
        model(x, targets=None)
        model(x)
        assert len(replays) == 2 and replays[0] == replays[1]
        model(x, targets=x)
        assert model.last_loss is not None
        model(x)
        assert model.last_loss is None


@_CUDA
def test_repeated_inputs_and_staging_survive_changes_to_the_live_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = _publish(tmp_path)
    net: nn.Module = _load(file).cuda()
    ref: nn.Module = _load(tmp_path / "input/model.py").cuda()
    ref.load_state_dict(net.state_dict())
    calls: list[int] = _observe(monkeypatch)
    retained: list[tuple[Tensor, Tensor]] = []

    def step(x: Tensor, replay: bool) -> None:
        count: int = len(calls)
        want: Tensor = ref(x)
        actual: Tensor = net(x)
        assert len(calls) == count + int(replay)
        retained.append((want, actual))

    with torch.inference_mode():
        x: Tensor = torch.randn(3, 17, device="cuda")
        step(x, False)
        step(x, True)
        x.normal_()
        step(x, True)
        assert calls[-1] == calls[-2]
        # The same Python handle now refers to a different allocation.
        x.set_(torch.randn_like(x))
        step(x, True)
        for _ in range(3):
            step(torch.randn_like(x), True)
        assert len(set(calls[-4:])) == 1
        for i in range(2):
            step(torch.randn(17, 3, device="cuda").T, i > 0)

        net.proj.weight.neg_()
        ref.proj.weight.neg_()
        step(x, False)
        step(x, True)
        ref.proj.bias.fill_(0.75)
        net.load_state_dict(ref.state_dict(), assign=True)
        step(x, False)
        step(x, True)

        def shift(layer: nn.Module, args: tuple[Tensor, ...], y: Tensor) -> Tensor:
            return y + 3

        with (
            net.proj.register_forward_hook(shift),
            ref.proj.register_forward_hook(shift),
        ):
            step(x, False)
            step(x, False)
        step(x, True)
        clone: nn.Module = copy.deepcopy(net)
        torch.testing.assert_close(clone(x), ref(x))
        for expected, actual in retained:
            torch.testing.assert_close(actual, expected)
        assert list(net.state_dict()) == list(ref.state_dict())


@_CUDA
def test_replay_preserves_multiple_results_and_external_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, _ = _publish(tmp_path, _PAIR)
    net: nn.Module = _load(file).cuda()
    ref: nn.Module = _load(tmp_path / "input/model.py").cuda()
    calls: list[int] = _observe(monkeypatch)
    streams: list[torch.cuda.Stream] = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs: list[tuple[Any, Any]] = []
    with torch.inference_mode():
        for i in range(8):
            with torch.cuda.stream(streams[i % 2]):
                x: Tensor = torch.randn(8, 24, device="cuda")
                y: Tensor = torch.randn_like(x)
                scale: float = 0.5 if i % 4 < 2 else 1.5
                outputs.append((net(x, y=y, scale=scale), ref(x, y=y, scale=scale)))
        assert len(calls) == 4
        torch.cuda.synchronize()
        for actual, expected in outputs:
            torch.testing.assert_close(actual, expected)
        external: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(external, stream=streams[-1]):
            out: Any = net(x, y=y, scale=scale)
        assert len(calls) == 4
        x.normal_()
        external.replay()
        torch.testing.assert_close(out, ref(x, y=y, scale=scale))


@_CUDA
def test_graph_cache_releases_models_with_bound_checkpoint_callbacks(
    tmp_path: Path,
) -> None:
    file, _ = _publish(
        tmp_path,
        _MODEL
        + """
    def restored(self, module, incompatible_keys):
        self.loads = getattr(self, "loads", 0) + 1
""",
    )
    model: nn.Module = _load(file).cuda()
    # A global weak-key cache can keep its own key alive through this hook.
    model.register_load_state_dict_post_hook(model.restored)
    model.load_state_dict(model.state_dict())
    assert model.loads == 1
    weak: weakref.ReferenceType[nn.Module] = weakref.ref(model)
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(3, 17, device="cuda"))
    del model
    gc.collect()
    assert weak() is None


@_CUDA
@pytest.mark.parametrize("cache", [True, False])
def test_recording_owns_cast_weights_across_autocast_scopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: bool
) -> None:
    file, _ = _publish(
        tmp_path,
        """from torch import nn
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(256, 256, bias=False)

    def forward(self, x):
        return self.proj(x).sin().cos()
""",
    )
    net: nn.Module = _load(file).cuda()
    calls: list[int] = _observe(monkeypatch)
    with torch.no_grad():
        x: Tensor = torch.randn(8, 256, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=cache):
            # Populate the caller's cast cache before warm-up and recording.
            expected: Tensor = net.proj(x).sin().cos()
            net(x)
            torch.testing.assert_close(net(x), expected)
            assert torch.is_autocast_cache_enabled() is cache
        torch.cuda.synchronize()
        # Reuse the released casts' size class while the recording is live.
        scratch: list[Tensor] = [
            torch.ones_like(net.proj.weight, dtype=torch.float16) for _ in range(32)
        ]
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=cache):
            torch.testing.assert_close(net(x), expected)
            assert torch.is_autocast_cache_enabled() is cache
        assert len(calls) == 2 and calls[0] == calls[1]
        del scratch


@_CUDA
def test_recorded_gemm_survives_another_clients_workspace_cleanup(
    tmp_path: Path,
) -> None:
    # Cora's tall, narrow projection can use a split-K cuBLAS workspace.
    # Isolate this journey: replay of a retired pointer poisons a CUDA context.
    source: str = """import torch
class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(1433, 16))

    def forward(self, x):
        return (x @ self.weight).relu().sin()
"""
    file, report = _publish(tmp_path, source)
    assert report["replay_entries"] == ["model.Block.forward"]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
net = runpy.run_path(sys.argv[1])["Block"]().eval().cuda()
with torch.inference_mode():
    x = torch.randn(2708, 1433, device="cuda")
    for i in range(7):
        if i in (3, 5):
            # Match CUDAGraph Trees' cache boundary without a whole compile.
            torch.cuda.synchronize()
            torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
        if i == 4:
            x = x.clone()
        x.normal_()
        out = net(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, (x @ net.weight).relu().sin())
""",
            str(file),
        ],
        check=True,
    )
