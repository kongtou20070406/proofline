"""Train the emitted activation regions with real backward and saved-tensor hooks."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

torch: Any = pytest.importorskip("torch")

_MODEL: str = """import torch
from torch import nn
import torch.nn.functional as F

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
        self.bn = nn.BatchNorm1d(8)
        self.drop = nn.Dropout(.25)
        self.borrow = nn.Sequential(nn.Identity(), nn.Dropout(0.0))

    def forward(self, x):
"""

_RESIDUAL: str = """        skip = self.fc(x)
        分支 = self.fc(skip)
        h = self.drop(F.gelu(分支)) + skip  # residual
        h = self.bn(h)
        a = self.fc(h)
        b = self.fc(h)
        h = F.silu(a) * b
        h = self.fc(h) + h
        h = self.drop(torch.sigmoid(h) * h)
        out = self.fc(F.relu(self.fc(h)))
        return out, skip
"""

_NESTED: str = """        return self.fc(F.gelu(self.fc(F.silu(self.fc(
            self.drop(self.fc(F.gelu(self.fc(F.relu(self.fc(x))))))
        )))))
"""


def _export(tmp_path: Path, body: str) -> tuple[Any, Any]:
    source: Path = tmp_path / "source"
    source.mkdir()
    module: Path = source / "network.py"
    module.write_text(_MODEL + body, encoding="utf-8")
    output: Path = tmp_path / "published"
    report: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="Network",
        inputs={"x": [32, 8]},
        backend="torch",
        training=True,
        objective="memory",
        emit_source=output,
    )
    decisions: list[dict[str, Any]] = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "activation_checkpoint"
    ]
    assert any(row["selected"].startswith("checkpoint_") for row in decisions)
    original: Any = runpy.run_path(str(module))["Network"]()
    emitted: Any = runpy.run_path(str(output / module.name))["Network"]()
    emitted.load_state_dict(original.state_dict())
    return original, emitted


def _step(model: Any, batch: Any, requires_grad: bool) -> tuple[int, tuple[Any, ...]]:
    x: Any = batch.detach().requires_grad_(requires_grad)
    inputs: tuple[Any, ...] = (
        (x, *model.parameters()) if requires_grad else tuple(model.parameters())
    )
    resident: set[int] = {
        t.untyped_storage().data_ptr()
        for t in (x, *model.parameters(), *model.buffers())
    }
    saved: dict[int, int] = {}

    def pack(tensor: Any) -> Any:
        storage: Any = tensor.untyped_storage()
        if storage.data_ptr() not in resident:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        result: Any = model(x)
    outputs: tuple[Any, ...] = result if isinstance(result, tuple) else (result,)
    loss: Any = sum(output.square().sum() for output in outputs)
    gradients: tuple[Any, ...] = torch.autograd.grad(loss, inputs, allow_unused=True)
    return sum(saved.values()), (
        outputs,
        gradients,
        model.state_dict(),
        torch.get_rng_state(),
    )


@pytest.mark.parametrize(
    ("body", "requires_grad"), [(_RESIDUAL, True), (_NESTED, False)]
)
def test_activation_replay_preserves_autograd_and_reduces_saved_storage(
    tmp_path: Path, body: str, requires_grad: bool
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(731)
        original, emitted = _export(tmp_path, body)
        batch: Any = torch.randn(32, 8)
        rng: Any = torch.get_rng_state()
        before, expected = _step(original, batch, requires_grad)
        torch.set_rng_state(rng)
        after, actual = _step(emitted, batch, requires_grad)
        assert after < before
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if body == _RESIDUAL:
            assert emitted.bn.num_batches_tracked.item() == 1
        torch.testing.assert_close(emitted.eval()(batch), original.eval()(batch))


@pytest.mark.parametrize(
    "view", ["x[:, :]", "self.borrow(x)"], ids=["slice", "module-alias"]
)
def test_later_write_through_view_keeps_checkpoint_off_mutated_input(
    tmp_path: Path, view: str
) -> None:
    # ReLU's ordinary backward reads its output, not the input modified below.
    # A checkpoint starting at ReLU would introduce a new version dependency.
    original, emitted = _export(
        tmp_path,
        f"""        x = x.clone()
        view = {view}
        h = torch.relu(x)
        h = torch.tanh(h)
        h = torch.sigmoid(h)
        h = torch.tanh(h)
        h = torch.sigmoid(h)
        h = torch.tanh(h)
        h = torch.sigmoid(h)
        h = torch.tanh(h)
        y = torch.sigmoid(h)
        view.add_(2)
        return y + x
""",
    )
    x: Any = torch.linspace(-1, 1, 32 * 8).reshape(32, 8).requires_grad_()
    before: Any = original(x)
    after: Any = emitted(x)
    torch.testing.assert_close(after, before)
    torch.testing.assert_close(
        torch.autograd.grad(after.sum(), x), torch.autograd.grad(before.sum(), x)
    )


@pytest.mark.parametrize(
    "body",
    [
        "return x + {path}",
        "return torch.add(x, {path})",
        "residual = {path}\n        return x + residual",
        "if self.training:\n            return x + {path}\n        return x",
    ],
)
def test_replay_preserves_an_external_residual_operand(
    tmp_path: Path, body: str
) -> None:
    path: str = "x"
    for _ in range(3):
        path = f"torch.sigmoid(torch.tanh({path}))"
    original, emitted = _export(tmp_path, "        " + body.format(path=path) + "\n")
    x: Any = torch.randn(32, 8)
    before, expected = _step(original, x, True)
    after, actual = _step(emitted, x, True)
    assert after < before
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
