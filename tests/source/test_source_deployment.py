"""Check published code against the original computation and its observable work."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from proofline.source import compile_files

pytest.importorskip("torch")
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode


@pytest.fixture(autouse=True)
def _initial_weights() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(723)
        yield


class _Calls(TorchDispatchMode):
    """Observe actual tensor work after warm-up, without installing module hooks."""

    def __init__(self) -> None:
        super().__init__()
        self.products: list[tuple[int, ...]] = []
        self.ops: list[str] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        result: Any = func(*args, **(kwargs or {}))
        op: str = func._schema.name
        self.ops.append(op)
        # Inference dispatch can expose a whole linear or matmul operation;
        # autograd dispatch can instead expose its matrix primitive.
        if op in {"aten::mm", "aten::addmm", "aten::linear", "aten::matmul"}:
            self.products.append(tuple(result.shape))
        return result


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def _load(path: Path) -> ModuleType:
    spec: Any = importlib.util.spec_from_file_location(path.parent.name, path)
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_publish_an_existing_package_and_apply_its_patch(tmp_path: Path) -> None:
    author: Path = tmp_path / "author"
    package: Path = author / "layers"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("from .model import Projection\n")
    (package / "base.py").write_text(
        """import torch
from torch import nn

class Basis(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(8, 64))
        self.down = nn.Parameter(torch.randn(64, 8))
"""
    )
    (package / "ops.py").write_text(
        """import torch
def expand(x, w):
    return x @ w

def activate(x):
    return torch.relu(x) * x
"""
    )
    (package / "model.py").write_text(
        '''"""Application projections."""
from __future__ import annotations
from .base import Basis as Parent
from .ops import activate, expand
import torch

class Projection(Parent):
    def forward(self, 输入):
        small = expand(输入, self.up) @ self.down  # keep the residual width
        return activate(small) + torch.relu(small)
''',
        encoding="utf-8",
    )
    # This file is part of the checkout but outside the selected entry's closure.
    (package / "other.py").write_text(
        """from .base import Basis
raise AssertionError('static analysis executed project code')
class Unused(Basis):
    def forward(self, x):
        return (x @ self.up) @ self.down
"""
    )
    before: dict[str, bytes] = _tree(author)
    exported: Path = tmp_path / "deploy"
    patch: Path = tmp_path / "speed.patch"
    compile_files(
        author,
        root=author,
        project_root=author,
        stage="optimize",
        entry="Projection",
        inputs={"输入": [128, 8]},
        semantics="algebraic",
        backend="torch",
        emit_source=exported,
        emit_patch=patch,
    )
    assert _tree(author) == before
    after: dict[str, bytes] = _tree(exported)
    for path in before.keys() - {"layers/model.py"}:
        assert after[path] == before[path], path
    assert after["layers/model.py"] != before["layers/model.py"]
    assert b"# keep the residual width" in after["layers/model.py"]
    clone: Path = tmp_path / "checkout"
    shutil.copytree(author, clone)
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    subprocess.run(["git", "apply", str(patch)], cwd=clone, check=True)
    assert _tree(clone) == after

    # PyTorch imports its own fx during startup. The generated user program
    # must work with neither FX nor the source compiler available afterwards.
    shutil.rmtree(author)
    script: str = """import sys
from typing import Any
import torch
from torch.utils._python_dispatch import TorchDispatchMode
products: list[tuple[int, ...]] = []
relu_calls: list[tuple[int, ...]] = []
class Record(TorchDispatchMode):
    def __torch_dispatch__(self, func: Any, types: tuple[type, ...],
                           args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        y: Any = func(*args, **(kwargs or {}))
        if func._schema.name in {"aten::mm", "aten::matmul"}:
            products.append(tuple(y.shape))
        if func == torch.ops.aten.relu.default:
            relu_calls.append(tuple(y.shape))
        return y
torch.random.default_generator.manual_seed(31)
with Record():
    torch.ones(1)  # load PyTorch's dispatch infrastructure before hiding FX
sys.modules["proofline"] = None
sys.modules["torch.fx"] = None
del torch.fx
sys.path.insert(0, ".")
from layers import Projection
from layers import model
assert model.__doc__ == "Application projections."
m: Projection = Projection().eval()
x: torch.Tensor = torch.randn(128, 8)
small: torch.Tensor = (x @ m.up) @ m.down
expected: torch.Tensor = torch.relu(small) * small + torch.relu(small)
with torch.no_grad(), Record():
    actual: torch.Tensor = m(x)
assert products == [(8, 8), (128, 8)], products
assert relu_calls == [(128, 8)], relu_calls
torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", script], cwd=clone, check=True)


def _export(
    directory: Path,
    source: str,
    entry: str,
    shape: list[int] | dict[str, list[int]],
    *,
    frozen: bool = False,
    choices: dict[str, str] | None = None,
) -> tuple[nn.Module, nn.Module]:
    root: Path = directory / "original"
    root.mkdir()
    path: Path = root / "network.py"
    path.write_text(source, encoding="utf-8")
    output: Path = directory / "optimized"
    compile_files(
        root,
        stage="optimize",
        entry=entry,
        inputs=shape if isinstance(shape, dict) else {"x": shape},
        backend="torch",
        semantics="numerical",
        inference=True,
        frozen=frozen,
        profile={"choices": choices} if choices else None,
        emit_source=output,
    )
    assert path.read_text(encoding="utf-8") == source
    reference: nn.Module = getattr(_load(path), entry)()
    candidate: nn.Module = getattr(_load(output / path.name), entry)()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference.eval(), candidate.eval()


def test_one_shared_layer_serves_two_different_matrix_shapes(tmp_path: Path) -> None:
    source: str = """import torch
from torch import nn
class Chain(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(8, 64))
        self.down = nn.Parameter(torch.randn(64, 8))

    def forward(self, x):
        return (x @ self.up) @ self.down

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = Chain()

    def forward(self, a, b):
        return self.proj(a), self.proj(b)
"""
    reference, candidate = _export(
        tmp_path, source, "Shared", {"a": [2, 8], "b": [128, 8]}
    )
    small: Tensor = torch.randn(2, 8)
    large: Tensor = torch.randn(128, 8)
    for a, b in ((small, large), (large, small)):
        with torch.inference_mode(), _Calls() as trace:
            actual: tuple[Tensor, Tensor] = candidate(a, b)
        torch.testing.assert_close(actual, reference(a, b), atol=1e-4, rtol=1e-4)
        # Multiplying the weights first wins for the large matrix only. The
        # decision belongs to the shape, independent of call-site order.
        assert trace.products == [
            shape
            for operand in (a, b)
            for shape in ((2, 64) if operand is small else (8, 8), tuple(operand.shape))
        ]


def test_private_intermediates_do_not_survive_the_rewrite(tmp_path: Path) -> None:
    original: str = """import torch
from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Parameter(torch.randn(8, 64))
        self.down = nn.Parameter(torch.randn(64, 8))

    def forward(self, x):
        wide = x @ self.up  # temporary before projection
        z = wide @ self.down
        return torch.relu(z) * torch.relu(z)
"""
    reference, candidate = _export(tmp_path, original, "Network", [128, 8])
    x: Tensor = torch.randn(128, 8)
    with torch.inference_mode(), _Calls() as trace:
        actual: Tensor = candidate(x)
    torch.testing.assert_close(actual, reference(x), atol=1e-4, rtol=1e-4)
    assert trace.products == [(8, 8), (128, 8)]
    assert trace.ops.count("aten::relu") == 1
    assert (
        "# temporary before projection"
        in (tmp_path / "optimized/network.py").read_text()
    )


_AFFINE: str = """from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Linear(16, 12)
        self.a = nn.Parameter(torch.randn(4, 16))
        self.b = nn.Parameter(torch.randn(12, 4))
        self.scaling = 0.125

    def forward(self, x):
        base_out = self.base(x)
        delta = (self.b @ self.a) @ x.T
        delta = delta.T * self.scaling
        return base_out + delta

class Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(16, 16, bias=False)
        self.k = nn.Linear(16, 8)
        self.v = nn.Linear(16, 8)

    def forward(self, x):
        return self.q(x), self.k(x), self.v(x)

class Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.wide = nn.Linear(16, 32, bias=False)
        self.gate = nn.Linear(16, 32, bias=False)
        self.out = nn.Linear(32, 16, bias=False)

    def forward(self, x):
        return self.out(F.silu(self.gate(x)) * self.wide(x))

class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(8)

    def forward(self, x):
        return F.relu(self.norm(self.features(x)))
"""


@pytest.mark.parametrize(
    ("entry", "shape", "products"),
    [
        ("Adapter", [32, 16], [(32, 12)]),
        ("Branches", [32, 16], [(32, 32)]),
        ("Gated", [32, 16], [(32, 64), (32, 16)]),
        ("Vision", [2, 3, 8, 8], []),
    ],
)
def test_reuse_then_reload_and_retrain(
    tmp_path: Path, entry: str, shape: list[int], products: list[tuple[int, int]]
) -> None:
    # Exercise checkpoint replacement for the packed implementation even
    # when three escaping slices make it more expensive than the original.
    reference, candidate = _export(
        tmp_path,
        _AFFINE,
        entry,
        shape,
        frozen=True,
        choices={"pack_projections": "split_materialized"}
        if entry == "Branches"
        else None,
    )
    x: Tensor = torch.randn(shape)
    with torch.inference_mode():
        torch.testing.assert_close(candidate(x), reference(x), rtol=1e-4, atol=1e-5)
        with _Calls() as trace:
            output: Any = candidate(-x)
        torch.testing.assert_close(output, reference(-x), rtol=1e-4, atol=1e-5)
        assert trace.products == products
        if entry == "Vision":
            assert not any("batch_norm" in op for op in trace.ops)
        if entry == "Branches":
            assert isinstance(output, tuple)
            assert all(t.is_contiguous() for t in output)
            assert len({t.untyped_storage().data_ptr() for t in output}) == 3

    # A user replaces a checkpoint on the warmed instance, then changes precision.
    fresh: nn.Module = type(reference)()
    reference.load_state_dict(fresh.state_dict())
    candidate.load_state_dict(fresh.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(candidate(x), reference(x), rtol=1e-4, atol=1e-5)
        x = x.double()
        torch.testing.assert_close(candidate.double()(x), reference.double()(x))

    # Training must still update the original named parameters and BN state.
    for model in (reference, candidate):
        y: Any = model.train()(x)
        outputs: tuple[Tensor, ...] = (y,) if isinstance(y, Tensor) else y
        loss: Tensor = torch.stack([t.square().mean() for t in outputs]).sum()
        loss.backward()
        with torch.no_grad():
            for weight in model.parameters():
                assert weight.grad is not None
                weight.add_(weight.grad, alpha=-0.01)
    torch.testing.assert_close(candidate.state_dict(), reference.state_dict())
    with torch.inference_mode():
        torch.testing.assert_close(candidate.eval()(x), reference.eval()(x))


def test_escaping_outputs_charge_the_work_of_independent_storage(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "affine.py"
    source.write_text(_AFFINE, encoding="utf-8")
    report: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="Branches",
        inputs={"x": [32, 16]},
        inference=True,
        frozen=True,
        semantics="numerical",
    )
    pack: dict[str, Any] = next(
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "pack_projections"
    )
    before, after = pack["alternatives"]
    assert before["cost"]["launches"] == 3
    assert after["cost"]["launches"] == 4  # One product, then three copies.
    assert before["cost"]["bytes"] < after["cost"]["bytes"]
    assert before["peak_bytes"] < after["peak_bytes"]
    assert pack["selected"] == "original"


def test_sibling_projections_do_not_share_an_unexecuted_binding(tmp_path: Path) -> None:
    source: str = """from torch import nn
class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(12, 4)
        self.right = nn.Linear(12, 4)
        self.skip = nn.Linear(12, 4)

    def forward(self, x, flag):
        if flag:
            branch = self.left(x)
        else:
            branch = self.right(x)
        return branch + self.skip(x)
"""
    reference, candidate = _export(tmp_path, source, "Routed", [32, 12], frozen=True)
    with torch.inference_mode():
        for flag in (False, True, False):
            x: Tensor = torch.randn(32, 12)
            torch.testing.assert_close(candidate(x, flag), reference(x, flag))


_DECODER: str = """import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(8, 8)
        self.k = nn.Linear(8, 8)
        self.v = nn.Linear(8, 8)
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        batch, length, _ = x.shape
        q = self.q(x).view(batch, length, 2, 4).transpose(1, 2)
        k = self.k(x).view(batch, length, 2, 4).transpose(1, 2)
        v = self.v(x).view(batch, length, 2, 4).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.proj(y)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.mlp = nn.Linear(8, 8)

    def forward(self, x):
        h = x + self.attention(x)
        return h + self.mlp(h)

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block(), Block()])
        self.norm = nn.LayerNorm(8)
        self.output = nn.Linear(8, 11)

    def forward(self, x, targets=None):
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        if targets is not None:
            logits = self.output(x)
        else:
            logits = self.output(x[:, [-1], :])
        return logits
"""


def test_only_last_consumer_can_narrow_causal_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdpa: Any = nn.functional.scaled_dot_product_attention
    calls: list[tuple[int, int, int]] = []

    def record(q: Tensor, k: Tensor, v: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        calls.append((q.size(-2), k.size(-2), v.size(-2)))
        return sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(nn.functional, "scaled_dot_product_attention", record)
    reference, candidate = _export(
        tmp_path, _DECODER, "Decoder", [2, 13, 8], frozen=True
    )
    with torch.inference_mode():
        for length in (13, 7):
            x: Tensor = torch.randn(2, length, 8)
            whole: tuple[int, int, int] = (length, length, length)
            for targets in (None, torch.zeros(2, length, dtype=torch.long)):
                expected: Tensor = reference(x, targets)
                calls.clear()
                with _Calls() as trace:
                    actual: Tensor = candidate(x, targets)
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                assert calls == [
                    whole,
                    (1, length, length) if targets is None else whole,
                ]
                # Both blocks still need complete K/V. Each can project its
                # three 8-wide branches in one matrix product independently.
                assert sum(shape[-1] == 24 for shape in trace.products) == 2
    train_input: Tensor = torch.randn(2, 5, 8)
    expected = reference.train()(train_input)
    calls.clear()
    actual = candidate.train()(train_input)
    torch.testing.assert_close(actual, expected)
    assert calls == [(5, 5, 5), (5, 5, 5)]
