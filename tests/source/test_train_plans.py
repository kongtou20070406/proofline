"""Use the same activation schedules with and without Python source."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace

Record = dict[str, Any]


def _cut(document: Record, symbol: str | None = None) -> Record:
    (cut,) = [
        row
        for row in document["optimization"]["training_choices"]
        if symbol is None or row["symbol"] == symbol
    ]
    return cut


def test_activation_cut_is_independent_of_frontend_and_lexical_nesting(
    tmp_path: Path,
) -> None:
    shape: list[int] = [7, 11]
    ops: list[str] = ["tanh", "sigmoid", "relu", "tanh", "sigmoid", "tanh"]
    ids: list[int] = [91, 24, 53, 26, 118, 130]
    spec: Record = {
        "name": "chain",
        "inputs": {"z0": shape},
        "nodes": [
            {"name": f"z{i + 1}", "op": op, "inputs": [f"z{i}"]}
            for i, op in enumerate(ops)
        ],
        "outputs": [f"z{len(ops)}"],
    }
    trace: Record = {
        "name": "chain",
        "nodes": [
            {
                "id": ids[i],
                "name": op,
                "attrs": {
                    "input_parents": [ids[i - 1] if i else None],
                    "in_shapes": [shape],
                    "out_shape": shape,
                },
            }
            for i, op in enumerate(ops)
        ],
        "notes": {"output_node_ids": [ids[-1]]},
    }
    options: Record = {"stage": "optimize", "training": True, "objective": "memory"}
    expected: list[Record] = _cut(from_spec(spec, **options))["alternatives"]
    assert len(expected) > 1
    assert expected[0]["retained_bytes"] == 5 * 7 * 11 * 4
    traced: Record = _cut(from_trace(trace, **options))
    assert traced["origins"] == traced["exits"] == ids
    assert traced["alternatives"] == expected

    header: str = """import torch
from torch import nn

class Chain(nn.Module):
    def forward(self, z0):
"""
    assignments: list[str] = [
        f"        z{i + 1} = torch.{op}(z{i})" for i, op in enumerate(ops)
    ]
    nested: str = "z0"
    op: str
    for op in ops:
        nested = f"torch.{op}({nested})"
    source: Path = tmp_path / "chain.py"
    body: str
    for body in (
        "\n".join([*assignments, f"        return z{len(ops)}"]),
        f"        return {nested}",
    ):
        source.write_text(header + body + "\n")
        query: Record = {**options, "entry": "Chain", "inputs": {"z0": shape}}
        fresh: Record = compile_files(source, **query)
        assert _cut(fresh)["alternatives"] == expected
        image: Record = json.loads(json.dumps(compile_files(source, stage="compile")))
        source.unlink()
        assert _cut(from_ir(image, **query)) == _cut(fresh)
        assert any(
            row["selected"].startswith("checkpoint_")
            for row in fresh["deployment"]["decisions"]
        )


@pytest.mark.parametrize("method", ["", ".forward"], ids=["module", "explicit"])
def test_constructor_bindings_and_keyword_invocation_survive_replay(
    tmp_path: Path,
    method: str,
) -> None:
    torch: Any = pytest.importorskip("torch")
    root: Path = tmp_path / "source"
    root.mkdir()
    source: Path = root / "training.py"
    source.write_text(
        f"""from torch import nn

class Cell(nn.Module):
    def __init__(self, hidden, *, p=0.0):
        super().__init__()
        self.up = nn.Linear(8, hidden)
        self.mid = nn.Sequential(nn.GELU(), nn.Dropout(p))
        self.down = nn.Linear(hidden, 8)

    def forward(self, x):
        return self.down(self.mid(self.up(x)))

class Deep(nn.Module):
    def __init__(self):
        super().__init__()
        self.groups = nn.ModuleList([
            nn.Sequential(Cell(16), Cell(hidden=32), Cell(64), Cell(16, p=0.0)),
        ])

    def forward(self, x):
        return self.groups[0]{method}(input=x)
"""
    )
    output: Path = tmp_path / "emitted"
    opts: Record = {
        "stage": "optimize",
        "entry": "Deep",
        "inputs": {"x": {"shape": [16, 8], "device": "cpu"}},
        "training": True,
        "objective": "memory",
    }
    report: Record = compile_files(source, emit_source=output, **opts)
    choice: Record = _cut(report, "training.Deep.forward")
    image: Record = from_ir(compile_files(source, stage="compile"), **opts)
    assert _cut(image, "training.Deep.forward") == choice
    assert [s["depth"] for s in choice["stacks"]] == [4]
    # GELU saves its input; the next projection saves its output. Zero
    # dropout introduces neither a mask nor a second activation allocation.
    saved: int = 16 * 4 * (2 * (16 + 32 + 64 + 16) + 3 * 8)
    assert choice["alternatives"][0]["retained_bytes"] == saved
    (applied,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    assert applied["symbol"] == choice["symbol"]
    assert applied["selected"].startswith("checkpoint_")
    with torch.random.fork_rng(devices=[]):
        original: Any = runpy.run_path(str(source))["Deep"]()
        deployed: Any = runpy.run_path(str(output / source.name))["Deep"]()
        deployed.load_state_dict(original.state_dict())
        x: Any = torch.randn(16, 8, requires_grad=True)

        def backward(network: Any) -> tuple[Any, ...]:
            y: Any = network(x)
            return y, torch.autograd.grad(y.sum(), (x, *network.parameters()))

        torch.testing.assert_close(
            backward(deployed), backward(original), rtol=0, atol=0
        )

        def observe(_: Any, args: tuple[Any, ...], kwargs: Record) -> None:
            assert args == ()
            assert kwargs["input"] is x
            seen.append(True)

        seen: list[bool] = []
        with deployed.groups[0].register_forward_pre_hook(observe, with_kwargs=True):
            backward(deployed)
        assert seen == ([] if method else [True])


def test_parent_and_child_are_alternatives_until_python_placement(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "nested.py"
    body: str = """import torch
from torch import nn

class Block(nn.Module):
    def forward(self, x):
        x = torch.tanh(x)
        x = torch.sigmoid(x)
        x = torch.tanh(x)
        x = torch.sigmoid(x)
        return torch.tanh(x)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(4))

    def forward(self, x):
        for layer in self.layers:
            {extra}
            x = layer(x)
        return x
"""
    variants: list[str] = ["", "assert x.ndim == 2"]
    symbol: str
    extra: str
    for symbol, extra in zip(("Model", "Block"), variants, strict=True):
        source.write_text(body.format(extra=extra))
        report: Record = compile_files(
            source,
            stage="optimize",
            entry="Model",
            training=True,
            inputs={"x": [11, 8]},
            objective="memory",
        )
        # A check inside the loop must still run once per layer. Its presence
        # blocks the whole-loop edit, leaving the shared Block.forward viable.
        assert {
            cut["symbol"] for cut in report["optimization"]["training_choices"]
        } == {
            "nested.Model.forward",
            "nested.Block.forward",
        }
        (applied,) = [
            row
            for row in report["deployment"]["decisions"]
            if row["rule"] == "activation_checkpoint"
        ]
        assert applied["symbol"] == f"nested.{symbol}.forward"
        assert applied["selected"].startswith("checkpoint_")


@pytest.mark.parametrize(
    "expression",
    [
        "torch.cat(dim=-1, tensors=[x, x])",
        "torch.stack(dim=-1, tensors=[x, x]).flatten(1)",
    ],
)
def test_tuple_storage_keeps_tensor_roles_across_join(
    tmp_path: Path,
    expression: str,
) -> None:
    source: Path = tmp_path / "join.py"
    source.write_text(f"""import torch
from torch import nn

class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = nn.GELU()
        self.down = nn.Linear(16, 8)

    def forward(self, x):
        x = {expression}
        return self.down(self.act(x))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Cell(), Cell(), Cell())

    def forward(self, x):
        return self.layers(x)
""")
    report: Record = compile_files(
        source,
        stage="optimize",
        entry="Model",
        training=True,
        inputs={"x": [11, 8]},
        objective="memory",
    )
    cut: Record = _cut(report, "join.Model.forward")
    # Cat and stack read the same storage twice, saving neither reference.
    # GELU and the final projection each retain one joined activation.
    assert cut["alternatives"][0]["retained_bytes"] == 3 * 2 * 11 * 16 * 4


def test_keyword_calls_retain_the_correct_storage_after_binding(tmp_path: Path) -> None:
    source: Path = tmp_path / "keyword.py"
    body: str = """import torch.nn.functional as F
from torch import nn

class Gate(nn.Module):
    def forward(self, main, skip):
        return F.gelu(main) + skip

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 16)
        self.down = nn.Linear(16, 8)
        self.gate = Gate()

    def forward(self, x):
        y = self.up(x)
        return self.down(self.gate({order}))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(Block(), Block(), Block())

    def forward(self, x):
        return self.layers(x)
"""
    frontiers: list[list[Record]] = []
    order: str
    for order in ("y, x[:, :1]", "skip=x[:, :1], main=y"):
        source.write_text(body.format(order=order))
        report: Record = compile_files(
            source,
            stage="optimize",
            entry="Model",
            training=True,
            inputs={"x": [11, 8]},
            objective="memory",
        )
        frontiers.append(_cut(report, "keyword.Model.forward")["alternatives"])
    # GELU saves the expanded activation even when the skip view is
    # evaluated before it. The two inter-block boundaries are saved once.
    assert frontiers[0][0]["retained_bytes"] == 11 * 4 * (3 * 2 * 16 + 2 * 8)
    assert frontiers[0] == frontiers[1]


def test_equal_inputs_price_distinct_owner_widths_without_copying_forward(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "visits.py"
    source.write_text("""from torch import nn

class Block(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, hidden), nn.GELU(), nn.Linear(hidden, 8), nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Block(16)
        self.second = Block(32)

    def forward(self, x):
        return self.first(x), self.second(x)
""")
    report: Record = compile_files(
        source,
        stage="optimize",
        entry="Model",
        training=True,
        inputs={"x": [11, 8]},
        objective="memory",
    )
    cut: Record = _cut(report, "visits.Block.forward")
    assert [visit[0]["saved_activation_bytes"] for visit in cut["visits"]] == [
        2 * 11 * 16 * 4,
        2 * 11 * 32 * 4,
    ]
    (applied,) = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    assert applied["symbol"] == cut["symbol"]
    assert applied["selected"].startswith("checkpoint_")
