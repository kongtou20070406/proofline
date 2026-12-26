"""Publish static activation schedules and train the resulting Python modules."""

from __future__ import annotations

import runpy
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_EXAMPLE: Path = Path(__file__).parents[2] / "examples" / "source_export.py"


def _decision(report: dict[str, Any]) -> dict[str, Any]:
    (site,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    return site


def test_training_frontier_prices_replay_against_peak_not_total_bytes(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "source"
    source.mkdir()
    (source / "model.py").write_bytes(_EXAMPLE.read_bytes())

    def compile_stack(**options: Any) -> dict[str, Any]:
        return compile_files(
            source,
            stage="optimize",
            entry="TrainingStack",
            backend="torch",
            inputs={"x": [8, 32]},
            bindings={"depth": 8, "width": 32},
            **options,
        )

    ordinary: dict[str, Any] = _decision(compile_stack(training=True))
    assert ordinary["selected"] == "original"
    site: dict[str, Any] = _decision(compile_stack(training=True, objective="memory"))
    options: list[dict[str, Any]] = site["alternatives"]
    assert [row["cost"] for row in options] == [
        row["cost"] for row in ordinary["alternatives"]
    ]
    # A full-replay schedule can be dominated under early stop but
    # remains available for host-bound and explicitly measured choices.
    frontier: list[dict[str, Any]] = [row for row in options if row["pareto"]]
    assert len(frontier) > 2
    assert site["selected"] == frontier[-1]["name"]
    assert all(
        fast["cost"]["work"] < compact["cost"]["work"]
        and fast["peak_bytes"] > compact["peak_bytes"]
        for fast, compact in pairwise(frontier)
    )
    # Each activation is 1 KiB. 8 blocks retain 9 KiB each plus 7 internal
    # boundaries. The transient dropout output adds 4 KiB to the high water.
    assert frontier[0]["peak_bytes"] == 83 * 1024
    assert frontier[0]["cost"]["saved_activation_bytes"] == 79 * 1024
    assert frontier[-1]["cost"]["saved_activation_bytes"] == 16 * 1024
    assert "saved_activations=" in frontier[-1]["reason"]
    middle: dict[str, Any] = frontier[len(frontier) // 2]
    paired: dict[str, Any] = _decision(
        compile_stack(
            training=True,
            profile={
                "measurements": {site["site"]: {"original": 20, middle["name"]: 17}}
            },
        )
    )
    assert paired["selected"] == middle["name"]
    budgeted: dict[str, Any] = _decision(
        compile_stack(
            training=True,
            memory_budget=int(middle["peak_bytes"]),
            profile={"peak_flops": 20e12, "bandwidth": 600e9, "launch_us": 3.0},
        )
    )
    fitting: list[dict[str, Any]] = [
        row
        for row in budgeted["alternatives"]
        if row["legal"] and row["peak_bytes"] <= middle["peak_bytes"]
    ]
    assert (
        budgeted["selected"]
        == min(fitting, key=lambda row: (row["score_us"], row["peak_bytes"]))["name"]
    )
    fit: dict[str, Any] = _decision(
        compile_stack(training=True, memory_budget=int(frontier[0]["peak_bytes"]))
    )
    assert fit["selected"] == "original"
    measured: dict[str, Any] = _decision(
        compile_stack(
            training=True,
            objective="memory",
            profile={
                "peak_measurements": {
                    site["site"]: {"original": 100000, middle["name"]: 15000}
                }
            },
        )
    )
    assert measured["selected"] == middle["name"]


def test_nonreentrant_projection_tail_can_reverse_replay_ranking() -> None:
    # Same two cuts as the paired CUDA trace in docs/train-programs.md.
    def plans(**profile: Any) -> dict[str, Any]:
        return _decision(
            compile_files(
                _EXAMPLE,
                stage="optimize",
                entry="TrainingStack",
                inputs={"x": [8192, 256]},
                bindings={"depth": 8, "width": 256},
                training=True,
                backend="torch",
                memory_budget="352MiB",
                profile=profile,
            )
        )

    def by_cut(row: dict[str, Any]) -> dict[str, Any]:
        return {item["name"]: item for item in row["alternatives"]}

    singles: str = "checkpoint_0_1_1_2_2_3_3_4_4_5_5_6_6_7"
    pairs: str = "checkpoint_0_2_2_4_4_6"
    fast: dict[str, Any] = plans()
    full: dict[str, Any] = plans(checkpoint_early_stop=False)
    assert fast["selected"] == "checkpoint_0_1_1_2_2_3_3_4_4_5"
    assert full["selected"] == "checkpoint_0_4"
    early: dict[str, Any] = by_cut(fast)
    ordinary: dict[str, Any] = by_cut(full)
    assert not early[pairs]["pareto"] and ordinary[pairs]["pareto"]
    assert early[singles]["peak_bytes"] < early[pairs]["peak_bytes"]
    assert early[singles]["replay"]["work"] < early[pairs]["replay"]["work"]
    assert ordinary[singles]["replay"]["work"] > ordinary[pairs]["replay"]["work"]
    for name, count, blocks in [(pairs, 3, 6), (singles, 7, 7)]:
        before: dict[str, Any] = ordinary[name]["replay"]
        after: dict[str, Any] = early[name]["replay"]
        assert after["blocks"] == blocks
        assert len(after["intervals"]) == count
        assert before["launches"] - after["launches"] == count
        assert before["work"] - after["work"] == count * 2 * 8192 * 1024 * 256
        assert early[name]["peak_bytes"] == ordinary[name]["peak_bytes"]

    device: dict[str, float] = {"peak_flops": 17.5e12, "bandwidth": 448e9}
    calibrated: dict[str, Any] = by_cut(plans(**device, checkpoint_us=200.0))
    plain: dict[str, Any] = by_cut(plans(**device))
    for name, count in [(pairs, 3), (singles, 7)]:
        extra: float = calibrated[name]["replay"]["us"] - plain[name]["replay"]["us"]
        assert extra == pytest.approx(count * 200.0)


_BLOCKS: str = """from torch import nn

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 32)
        self.down = nn.Linear(32, 8)
        self.act = nn.GELU()
        self.drop = nn.Dropout(.3)

    def forward(self, x, bias, scale):
        assert x.ndim == 2 and x.shape[-1] == 8
        return self.down(self.drop(self.act(self.up(x + bias)))) * scale + x

class Stack(nn.Module):
    def __init__(self, depth=6):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(depth))

    def forward(self, x, bias):
        for layer in self.layers:
            x = layer(x, bias, scale=0.5)
        return x, bias
"""

_SEQUENTIAL: str = """from torch import nn

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, 8),
            nn.BatchNorm1d(8),
            nn.Linear(8, 32), nn.GELU(), nn.Dropout(.2), nn.Linear(32, 8),
        )

    def forward(self, x, bias):
        return self.layers(x), bias
"""


_ENCODER: str = """from torch import nn

class Stack(nn.Module):
    def __init__(self, width=8):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width, 2, dim_feedforward=4 * width, batch_first=True,
                norm_first=True, activation="gelu",
            ) for _ in range(4)
        )

    def forward(self, x, bias):
        for _, layer in enumerate(self.layers):
            x = layer(x)
        return x, bias
"""


@pytest.mark.parametrize(
    "source", [_BLOCKS, _SEQUENTIAL, _ENCODER], ids=["stack", "sequential", "encoder"]
)
def test_replay_preserves_rng_gradients_state_hooks_and_evaluation(
    tmp_path: Path, source: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "source"
    root.mkdir()
    original: Path = root / "stack.py"
    original.write_text(source, encoding="utf-8")
    published: Path = tmp_path / "published"
    shape: list[int] = [4, 8, 8] if source == _ENCODER else [8, 8]
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        entry="Stack",
        backend="torch",
        inputs={"x": shape, "bias": [8]},
        training=True,
        objective="memory",
        emit_source=published,
    )
    assert _decision(report)["selected"].startswith("checkpoint_")
    if source == _BLOCKS:
        # A shape assertion executes on the original forward and incurs no
        # tensor save. The outer loop can still replay whole child calls.
        (cut,) = [
            item
            for item in report["optimization"]["training_choices"]
            if item["symbol"] == "stack.Stack.forward"
        ]
        assert _decision(report)["symbol"] == cut["symbol"]
        assert [stage["depth"] for stage in cut["stacks"]] == [6]
    module: dict[str, Any] = runpy.run_path(str(published / "stack.py"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        a: Any = runpy.run_path(str(original))["Stack"]()
        b: Any = module["Stack"]()
        b.load_state_dict(a.state_dict())
        x: Any = torch.randn(shape)
        bias: Any = torch.randn(8, requires_grad=True)

        def step(model: Any) -> tuple[Any, ...]:
            outputs: tuple[Any, Any] = model(x, bias)
            loss: Any = sum(t.square().mean() for t in outputs)
            grads: tuple[Any, ...] = torch.autograd.grad(
                loss, (bias, *model.parameters())
            )
            return outputs, grads, model.state_dict(), torch.get_rng_state()

        seed: Any = torch.get_rng_state()
        expected: tuple[Any, ...] = step(a)
        torch.set_rng_state(seed)
        torch.testing.assert_close(step(b), expected, rtol=0, atol=0)

        calls: list[str] = []
        layer: Any = b.layers if source == _SEQUENTIAL else b.layers[0]
        hook: Any = layer.register_forward_hook(lambda *_: calls.append("forward"))
        step(b)
        hook.remove()
        assert calls == ["forward"]
        a.load_state_dict(b.state_dict())
        if source == _BLOCKS:
            b.layers.append(module["Block"]())
            a.layers.append(b.layers[-1])
        torch.testing.assert_close(a.eval()(x, bias), b.eval()(x, bias))
        with torch.no_grad():
            torch.testing.assert_close(a(x, bias), b(x, bias))
