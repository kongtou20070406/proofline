"""BatchNorm folds preserve the defining module tree across deployment and reuse."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Dispatch, compile_files

torch: Any = pytest.importorskip("torch")

_MODEL: str = """from collections import OrderedDict
from torch import nn

def up():
    return nn.ConvTranspose2d(4, 6, 3, padding=1, groups=2)

def stage():
    return nn.Sequential(OrderedDict([
        ("up", up()),
        ("normalize", nn.BatchNorm2d(6, affine=False)),
        ("activate", nn.ReLU()),
    ]))

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = stage()
        self.proj = nn.Conv2d(6, 4, 1, bias=False)
        self.norm = nn.BatchNorm2d(4)

    def forward(self, sample):
        h = self.encoder(sample)
        h = self.proj(input=h)
        h = self.norm(input=h)
        return h
"""


def _export(
    tmp_path: Path, source: str, folds: int, *, dispatch: Dispatch = "multiversion"
) -> tuple[torch.nn.Module, torch.nn.Module]:
    project: Path = tmp_path / "input"
    project.mkdir()
    original: Path = project / "network.py"
    original.write_text(source, encoding="utf-8")
    output: Path = tmp_path / "output"
    report: dict[str, Any] = compile_files(
        project,
        project_root=project,
        stage="optimize",
        entry="Network",
        semantics="algebraic",
        frozen=True,
        dispatch=dispatch,
        backend="torch",
        emit_source=output,
    )
    assert (
        sum(
            decision["rule"] == "batch_norm_fold" and decision["selected"] != "original"
            for decision in report["deployment"]["decisions"]
        )
        == folds
    )
    reference: torch.nn.Module = runpy.run_path(str(original))["Network"]().eval()
    candidate: torch.nn.Module = runpy.run_path(str(output / "network.py"))[
        "Network"
    ]().eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_frozen_container_and_direct_fold_lifecycle(tmp_path: Path) -> None:
    reference, candidate = _export(tmp_path, _MODEL, folds=2)
    x: torch.Tensor = torch.randn(3, 4, 5, 6)
    # A real cold compiled call prepares the folded tensors, then replays
    # the same model with ordinary eager dispatch and an updated checkpoint.
    with torch.inference_mode():
        compiled: Any = torch.compile(candidate, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), reference(x))
        assert tuple(candidate.state_dict()) == tuple(reference.state_dict())
        reference.encoder.normalize.running_mean.fill_(0.75)
        reference.norm.bias.add_(3)
        candidate.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(candidate(x), reference(x))
        torch.testing.assert_close(compiled(x), reference(x))

    # Re-entering training updates both running statistics and parameters.
    for model in (candidate, reference):
        model.train()(x).square().sum().backward()
        assert model.encoder.up.weight.grad is not None
        assert model.proj.weight.grad is not None
        model.eval()
    with torch.no_grad():
        torch.testing.assert_close(candidate(x), reference(x))
        torch.testing.assert_close(
            candidate.double()(x.double()), reference.double()(x.double())
        )

    observed: list[torch.Tensor] = []
    with (
        candidate.encoder.normalize.register_forward_hook(
            lambda layer, args, result: observed.append(result.detach())
        ),
        candidate.norm.register_forward_pre_hook(
            lambda layer, args, kwargs: observed.append(kwargs["input"].detach()),
            with_kwargs=True,
        ),
        torch.inference_mode(),
    ):
        torch.testing.assert_close(candidate(x.double()), reference(x.double()))
    assert len(observed) == 2


def test_linear_channel_axis_and_escaping_producer(tmp_path: Path) -> None:
    reference, candidate = _export(
        tmp_path,
        """from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = nn.Linear(4, 3)
        self.norm = nn.BatchNorm1d(3)
        self.reduce = nn.Linear(3, 3)
        self.tail = nn.BatchNorm1d(3)

    def forward(self, x):
        y = self.norm(self.expand(x))
        z = self.reduce(y)
        return self.tail(z), z
""",
        folds=1,
    )
    with torch.no_grad():
        for model in (reference, candidate):
            model.norm.running_mean.copy_(torch.tensor([3.0, -0.5, 1.0]))
            model.tail.bias.fill_(1)
        # Linear acts on the last dimension, while BatchNorm1d uses axis 1.
        # Equal extents on a rank-three input do not make those axes equal.
        for shape in ((6, 4), (6, 3, 4)):
            x: torch.Tensor = torch.randn(shape)
            torch.testing.assert_close(candidate(x), reference(x))


def test_stateless_norm_uses_batch_statistics_at_inference(tmp_path: Path) -> None:
    reference, candidate = _export(
        tmp_path,
        """from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(4, 3)
        self.norm = nn.BatchNorm1d(3, track_running_stats=False)
        self.block = nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3, 1e-5, 0.1, True, False))

    def forward(self, x):
        return self.block(self.norm(self.mix(x)))
""",
        folds=0,
    )
    with torch.inference_mode():
        x: torch.Tensor = torch.randn(6, 4)
        torch.testing.assert_close(candidate(x), reference(x))


def test_price_the_extra_bias_and_amortize_snapshot(tmp_path: Path) -> None:
    source: Path = tmp_path / "blocks.py"
    source.write_text(
        """from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Conv2d(4, 3, 3, bias=False)
        self.right = nn.Conv2d(4, 3, 3, bias=True)
        self.a = nn.BatchNorm2d(3)
        self.b = nn.BatchNorm2d(3)

    def forward(self, x):
        return self.a(self.left(x)) + self.b(self.right(x))
""",
        encoding="utf-8",
    )

    def choices(reuse: int, **options: Any) -> list[str]:
        result: dict[str, Any] = compile_files(
            source,
            stage="optimize",
            entry="Network",
            inputs={"x": [2, 4, 8, 8]},
            semantics="algebraic",
            frozen=True,
            backend="torch",
            profile={
                "peak_flops": 1e13,
                "bandwidth": 4e11,
                "launch_us": 3,
                "reuse": reuse,
                **options,
            },
        )
        return [
            item["selected"]
            for item in result["deployment"]["decisions"]
            if item["rule"] == "batch_norm_fold"
        ]

    # At high reuse only the right branch removes a modeled launch.
    assert choices(1) == ["original", "original"]
    assert sorted(choices(1024)) == ["folded", "original"]
    assert choices(
        1024, measurements={"batch_norm_fold": {"original": 8, "folded": 1}}
    ) == ["folded", "folded"]


def test_activation_peak_and_persistent_snapshots_across_calls(tmp_path: Path) -> None:
    source: Path = tmp_path / "stack.py"
    source.write_text(
        """from torch import nn
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Conv2d(4, 4, 1)
        self.norm = nn.BatchNorm2d(4)
        self.layers = nn.Sequential(
            nn.Conv2d(4, 8, 3, padding=1, groups=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Conv2d(8, 4, 1),
            nn.BatchNorm2d(4),
        )

    def forward(self, x):
        x = self.norm(self.mix(x))
        return self.layers(x) + self.layers(x)

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Block()
        self.second = Block()

    def forward(self, x):
        return self.first(x), self.first(x.transpose(0, 2)), self.second(x)
""",
        encoding="utf-8",
    )
    report: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="Stack",
        inputs={"x": [2, 4, 8, 8]},
        semantics="algebraic",
        frozen=True,
        profile={"element_bytes": 4},
        objective="memory",
    )
    peaks: dict[str, dict[str, int]] = {}
    for row in report["deployment"]["decisions"]:
        if row["rule"] != "batch_norm_fold":
            continue
        method: str = row["symbol"].split(".")[-1]
        peaks[method] = {}
        for alt in row["alternatives"]:
            cost: dict[str, Any] = alt["cost"]
            peaks[method][alt["name"]] = alt["peak_bytes"]
            assert alt["peak_bytes"] == cost["peak_bytes"]
            assert cost["retained_bytes"] == (
                cost["peak_bytes"] if alt["name"] == "folded" else 0
            )
    # Activations do not overlap. Both owners retain their prepared filters
    # and biases, regardless of how many times the same instance is called.
    assert peaks == {
        "__init__": {
            "original": 4 * (2 * 8 * 8 * 8),
            "folded": 4 * 2 * ((8 * 2 * 3 * 3 + 8) + (4 * 8 + 4)),
        },
        "forward": {"original": 4 * (2 * 4 * 8 * 8), "folded": 4 * 2 * (4 * 4 + 4)},
    }


def test_static_fold_specializes_only_selected_layers(tmp_path: Path) -> None:
    reference, candidate = _export(tmp_path, _MODEL, folds=2, dispatch="static")
    source: str = (tmp_path / "output/network.py").read_text(encoding="utf-8")
    assert "weights_eligible" not in source and "weights_fold_reference" not in source
    assert "conv_transpose2d(" in source and "conv_transpose3d" not in source
    x: torch.Tensor = torch.randn(3, 4, 5, 6)
    with torch.inference_mode():
        compiled: Any = torch.compile(candidate, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), reference(x))
        reference.norm.bias.add_(2)
        reference.encoder.normalize.running_mean.fill_(0.75)
        candidate.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(compiled(x), reference(x))


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
@pytest.mark.parametrize(
    ("filter_type", "moment_type", "operation", "shape"),
    [
        (
            "nn.Linear(4, 6)",
            "nn.BatchNorm1d(6)",
            """return F.batch_norm(self.mix(x), self.bn.running_mean, self.bn.running_var,
                            training=self.training)""",
            (7, 4),
        ),
        (
            "nn.Linear(4, 6, bias=False)",
            "nn.BatchNorm1d(6)",
            """return self.bn(F.linear(x, self.mix.weight, self.mix.bias))""",
            (7, 4),
        ),
        (
            "nn.Linear(4, 6)",
            "nn.BatchNorm1d(6)",
            """y = torch.addmm(self.mix.bias, x, self.mix.weight.T)
        return F.batch_norm(y, self.bn.running_mean, self.bn.running_var,
                            weight=self.bn.weight, bias=self.bn.bias, eps=0.01)""",
            (7, 4),
        ),
        (
            "nn.Conv2d(4, 6, 3)",
            "nn.BatchNorm2d(6)",
            """y = F.conv2d(x, self.mix.weight, self.mix.bias, padding=1, stride=2)
        return self.bn(y)""",
            (2, 4, 5, 6),
        ),
        (
            "nn.ConvTranspose2d(4, 6, 3, groups=2)",
            "nn.BatchNorm2d(6, affine=False)",
            """return F.batch_norm(self.mix(x), self.bn.running_mean, self.bn.running_var)""",
            (2, 4, 5, 6),
        ),
    ],
)
def test_folding_consumes_explicit_and_implicit_state_ports(
    tmp_path: Path,
    dispatch: Dispatch,
    filter_type: str,
    moment_type: str,
    operation: str,
    shape: tuple[int, ...],
) -> None:
    source: str = f"""import torch
from torch import nn
from torch.nn import functional as F
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = {filter_type}
        self.bn = {moment_type}

    def forward(self, x):
        {operation}
"""
    reference, candidate = _export(tmp_path, source, folds=1, dispatch=dispatch)
    sample: torch.Tensor = torch.randn(shape)
    with torch.inference_mode():
        for offset in (0.25, 1.0):
            reference.bn.running_mean.fill_(offset)
            reference.bn.running_var.uniform_(0.5, 1.5)
            candidate.load_state_dict(reference.state_dict(), strict=True)
            torch.testing.assert_close(candidate(sample), reference(sample))
    if dispatch == "multiversion":
        if reference.mix.bias is None:
            for model in (candidate, reference):
                model.mix.bias = torch.nn.Parameter(torch.ones(6))
            with torch.inference_mode():
                torch.testing.assert_close(candidate(sample), reference(sample))
        for model in (candidate, reference):
            model.train()(sample).sum().backward()
        torch.testing.assert_close(candidate.mix.weight.grad, reference.mix.weight.grad)
        torch.testing.assert_close(candidate.bn.running_mean, reference.bn.running_mean)


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
def test_sequential_uses_slots_at_the_splat(tmp_path: Path, dispatch: Dispatch) -> None:
    source: str = """from torch import nn
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Linear(8, 8), nn.BatchNorm1d(8)]
        layers.append(nn.ReLU())
        layers += [nn.Linear(8, 8)]
        layers.extend((nn.BatchNorm1d(8), nn.Sigmoid()))
        self.body = nn.Sequential(*layers)
        layers.append(nn.Identity())

    def forward(self, sample):
        return self.body(sample)
"""
    reference, candidate = _export(tmp_path, source, folds=1, dispatch=dispatch)
    sample: torch.Tensor = torch.randn((7, 8))
    with torch.inference_mode():
        torch.testing.assert_close(candidate(sample), reference(sample))
        assert tuple(candidate.state_dict()) == tuple(reference.state_dict())
