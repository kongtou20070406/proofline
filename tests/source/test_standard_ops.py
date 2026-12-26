"""Published library calls preserve dataflow, precision and externally used results."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

torch: Any = pytest.importorskip("torch")


def _export(
    tmp_path: Path, text: str, *, inference: bool = True
) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    root: Path = tmp_path / "source"
    root.mkdir()
    source: Path = root / "network.py"
    source.write_text(text, encoding="utf-8")
    target: Path = tmp_path / "published"
    report: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        project_root=root,
        entry="Layer",
        backend="torch",
        inference=inference,
        semantics="numerical",
        emit_source=target,
    )
    selected: set[str] = {row["selected"] for row in report["deployment"]["decisions"]}
    return (
        runpy.run_path(str(source)),
        runpy.run_path(str(target / source.name)),
        selected,
    )


def test_nested_activation_normalizes_after_reaching_a_child(tmp_path: Path) -> None:
    source, target, selected = _export(
        tmp_path,
        """from torch import nn

class Ramp(nn.Module):
    def __init__(self):
        super().__init__()
        self.cut = nn.ReLU6(inplace=True)

    def forward(self, sample):
        return self.cut(3.0 + sample) / 6.0

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = Ramp()

    def forward(self, sample):
        return self.project(sample) * sample, sample.sigmoid() * sample
""",
        inference=False,
    )
    assert {"torch.hardswish", "torch.silu"} <= selected
    # Ramp is now reached only by the hook fallback of the fused parent.
    assert "torch.hardsigmoid" not in selected
    expected: Any = source["Layer"]()
    actual: Any = target["Layer"]()
    x: Any = torch.tensor([-4.0, -3.0, -0.5, 0.0, 0.5, 3.0, 4.0], requires_grad=True)
    torch.testing.assert_close(actual.project(x), expected.project(x))
    before: Any = expected(x)
    after: Any = actual(x)
    torch.testing.assert_close(before, after)
    torch.testing.assert_close(
        torch.autograd.grad(sum(before).sum(), x),
        torch.autograd.grad(sum(after).sum(), x),
    )
    with actual.project.register_forward_hook(
        lambda module, args, y: torch.ones_like(y)
    ):
        torch.testing.assert_close(actual(x)[0], x)
    with actual.project.cut.register_forward_hook(
        lambda module, args, y: torch.full_like(y, 6)
    ):
        torch.testing.assert_close(actual(x)[0], x)


def test_weighted_norm_lifts_helper_and_keeps_mixed_precision(tmp_path: Path) -> None:
    source, target, selected = _export(
        tmp_path,
        """from torch import nn, ones, rsqrt

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = 1e-5
        self.gain = nn.Parameter(ones(8))

    def unit(self, y):
        return rsqrt(self.offset + (y * y).mean(keepdim=True, dim=-1)) * y

    def forward(self, x):
        tmp = self.unit(x.float()).type_as(x)
        return self.gain * tmp
""",
    )
    assert "torch.rms_norm" in selected
    generated: str = (tmp_path / "published" / "network.py").read_text()
    # The shared binder gives each nontrivial incoming read a single
    # evaluation, including when both the library call and fallback use it.
    assert ".rms_norm(x, x.shape[-1:]," in generated
    assert generated[generated.index("def forward(") :].count("self.gain") == 1
    assert "tmp = self.unit" not in generated
    expected: Any = source["Layer"]()
    actual: Any = target["Layer"]()
    with torch.no_grad():
        expected.gain.copy_(torch.linspace(0.5, 1.5, 8))
    actual.load_state_dict(expected.state_dict(), strict=True)
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        x: Any = torch.linspace(-1, 1, 48, dtype=dtype).view(2, 3, 8)
        torch.testing.assert_close(actual(x), expected(x))
    actual.offset = expected.offset = 0.03
    torch.testing.assert_close(actual(x.float()), expected(x.float()))


def test_mixed_precision_cut_keeps_one_conversion_and_source_comments(
    tmp_path: Path,
) -> None:
    source, target, selected = _export(
        tmp_path,
        """# coding: utf-8
import torch

class Layer(torch.nn.Module):
    def forward(self, 输入, gain):
        y = 输入.float()  # 一次转换
        z = (y / torch.sqrt((y * y).mean(-1, True) + 1e-5)).type_as(输入)
        return z * gain
""".replace("\n", "\r\n"),
    )
    assert "torch.rms_norm" in selected
    generated: str = (tmp_path / "published" / "network.py").read_text(encoding="utf-8")
    assert generated.count("输入.float()") == 1
    assert "# 一次转换" in generated
    x: Any = torch.randn(3, 5, 16, dtype=torch.bfloat16)
    gain: Any = torch.linspace(0.5, 1.5, 16)
    torch.testing.assert_close(target["Layer"]()(x, gain), source["Layer"]()(x, gain))


def test_normalization_and_attention_keep_axis_scale_and_live_probabilities(
    tmp_path: Path,
) -> None:
    source, target, selected = _export(
        tmp_path,
        """from torch import nn, softmax
import math

class Layer(nn.Module):
    def forward(self, q, k, v, bias, excluded):
        unscaled = softmax(q @ k.transpose(-2, -1), -1) @ v
        score = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        p = softmax(score + bias, dim=-1)
        shifted = p @ v
        masked = softmax((q @ k.mT).masked_fill(excluded, float("-inf")), -1) @ v
        centered = q - q.amax(-1, keepdim=True)
        exponential = centered.exp()
        stable = exponential / exponential.sum(-1, keepdim=True)
        live = softmax(q @ k.mT, dim=-1)
        return unscaled, shifted, masked, stable, live @ v, live
""",
    )
    assert {"torch.softmax", "torch.scaled_dot_product_attention"} <= selected
    generated: str = (tmp_path / "published" / "network.py").read_text()
    assert (
        ".scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=1.0)" in generated
    )
    assert "live @ v, live" in generated
    args: tuple[Any, ...] = (
        torch.randn(1, 2, 6, 8),
        torch.randn(1, 2, 11, 8),
        torch.randn(1, 2, 11, 4),
        torch.randn(6, 11),
        torch.arange(11) > 5,
    )
    with torch.inference_mode():
        expected: Any = source["Layer"]()(*args)
        actual: Any = target["Layer"]()(*args)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        # A dense softmax over a row of -inf differs from SDPA's zero row.
        args[3][0].fill_(float("-inf"))
        args[4].fill_(True)
        expected = source["Layer"]()(*args)
        actual = target["Layer"]()(*args)
        assert expected[2].isnan().all()
        torch.testing.assert_close(
            actual, expected, rtol=2e-5, atol=2e-5, equal_nan=True
        )
        empty: tuple[Any, ...] = (
            args[0],
            args[1][..., :0, :],
            args[2][..., :0, :],
            args[3][:, :0],
            args[4][:0],
        )
        torch.testing.assert_close(target["Layer"]()(*empty), source["Layer"]()(*empty))


@pytest.mark.parametrize(
    "statistic",
    [
        "x.var(-1, keepdim=True, correction=0)",
        "x.var(dim=-1, unbiased=False, keepdim=True)",
        "delta.square().mean(-1, keepdim=True)",
    ],
)
def test_centered_layernorm_uses_population_variance(
    tmp_path: Path, statistic: str
) -> None:
    source, target, selected = _export(
        tmp_path,
        f"""import torch
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.linspace(0.5, 1.5, 8))
        self.bias = torch.nn.Parameter(torch.arange(8).float() / 4)

    def forward(self, x):
        delta = x - x.mean(-1, keepdim=True)
        variance = {statistic}
        return self.scale * delta / torch.sqrt(variance + 1e-5) + self.bias
""",
        inference=False,
    )
    assert "torch.layer_norm" in selected
    expected: Any = source["Layer"]()
    actual: Any = target["Layer"]()
    x: Any = torch.linspace(-1, 1, 72).reshape(3, 3, 8).requires_grad_()
    a: Any = expected(x)
    b: Any = actual(x)
    torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-5)
    torch.testing.assert_close(
        torch.autograd.grad(a.sum(), (x, *expected.parameters())),
        torch.autograd.grad(b.sum(), (x, *actual.parameters())),
        rtol=2e-4,
        atol=2e-4,
    )


def test_sample_variance_and_mixed_reduction_axes_remain_distinct(
    tmp_path: Path,
) -> None:
    source, target, selected = _export(
        tmp_path,
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        centered = x - x.mean(-1, keepdim=True)
        sigma = x.var(dim=-1, unbiased=True, keepdim=True)
        return centered / torch.sqrt(sigma + 0.02), x * torch.rsqrt(x.square().mean(-2, True) + 1e-5)
""",
    )
    assert {"torch.layer_norm", "torch.rms_norm"}.isdisjoint(selected)
    x: Any = torch.randn(4, 7)
    torch.testing.assert_close(target["Layer"]()(x), source["Layer"]()(x))


def _priced(
    root: Path,
    text: str,
    shapes: dict[str, list[int]],
    **options: Any,
) -> list[dict[str, Any]]:
    source: Path = root / "layer.py"
    source.write_text("import torch\n" + text)
    return compile_files(
        source,
        stage="optimize",
        project_root=root,
        entry="Layer",
        inputs=shapes,
        semantics="numerical",
        **options,
    )["deployment"]["decisions"]


def test_price_the_expanded_method_and_bound_device_kernel(tmp_path: Path) -> None:
    rows: int = 14
    width: int = 8
    n: int = rows * width
    decisions: list[dict[str, Any]] = _priced(
        tmp_path,
        """
class Layer(torch.nn.Module):
    def unit(self, y):
        return y * torch.rsqrt((y * y).mean(-1, True) + 1e-5)
    def forward(self, x, gain):
        return self.unit(x.float()).type_as(x) * gain
""",
        {"x": [2, 7, width], "gain": [width]},
        backend="auto",
        inference=True,
        profile={
            "vendor": "nvidia",
            # Compute-bound kernels tie here. Prefer the ordinary library.
            "peak_flops": 1e10,
            "bandwidth": 1e11,
            "launch_us": 3,
        },
    )
    site: dict[str, Any] = next(
        row
        for row in decisions
        if row["rule"] == "rms_norm" and row["symbol"].endswith(".forward")
    )
    costs: dict[str, Any] = {v["name"]: v["cost"] for v in site["alternatives"]}
    assert site["selected"] == "torch.rms_norm"
    base: dict[str, Any] = costs["original"]
    # y*y reads a single allocation. The casts between identical types
    # are aliases. The row mean overlaps its square input at the peak.
    assert base["launches"] == 6
    assert base["peak_bytes"] == 4 * (n + rows)
    assert base["bytes"] == 4 * (7 * n + 6 * rows + width)
    for key in ("torch.rms_norm", "triton.rms_norm"):
        cost: dict[str, Any] = costs[key]
        statistics: int = 4 * rows if key == "torch.rms_norm" else 0
        assert cost["work"] == base["work"] == 4 * n + 2 * rows
        assert cost["bytes"] == 4 * (2 * n + width) + statistics
        assert cost["launches"] == 1
        assert cost["peak_bytes"] == statistics
        assert cost["saved_activation_bytes"] is None
        assert 0 < cost["us"] < base["us"]
    assert costs["triton.rms_norm"]["scratch"] > 0


def test_training_prices_layer_statistics_and_attention_logsumexp(
    tmp_path: Path,
) -> None:
    decisions: list[dict[str, Any]] = _priced(
        tmp_path,
        """
class Layer(torch.nn.Module):
    def forward(self, q, k, v):
        x = q - q.mean(-1, keepdim=True)
        z = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        return z, (q @ k.mT).softmax(-1) @ v
""",
        {"q": [2, 3, 7, 8], "k": [2, 3, 11, 8], "v": [2, 3, 11, 4]},
        backend="torch",
        objective="memory",
        training=True,
    )
    rows: int = 2 * 3 * 7
    for rule, stats in [("layer_norm", 2), ("scaled_dot_product_attention", 1)]:
        site: dict[str, Any] = next(row for row in decisions if row["rule"] == rule)
        base, named = [v["cost"] for v in site["alternatives"]]
        assert (
            named["peak_bytes"] == named["saved_activation_bytes"] == rows * stats * 4
        )
        assert base["peak_bytes"] > named["peak_bytes"]
        assert base["saved_activation_bytes"] > named["saved_activation_bytes"]
        assert site["selected"] == "torch." + rule


@pytest.mark.parametrize("training", [False, True])
def test_shared_call_prices_are_means_with_distinct_tapes(
    tmp_path: Path, training: bool
) -> None:
    decisions: list[dict[str, Any]] = _priced(
        tmp_path,
        """
class Gate(torch.nn.Module):
    def forward(self,x):
        return x * x.sigmoid()
class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=Gate()
    def forward(self,x,y):
        return self.gate(x), self.gate(y)
""",
        {"x": [2, 32], "y": [6, 32]},
        backend="torch",
        objective="memory",
        inference=not training,
        training=training,
    )
    site: dict[str, Any] = next(row for row in decisions if row["rule"] == "silu")
    base, named = [v["cost"] for v in site["alternatives"]]
    assert named["work"] == 5 * 4 * 32
    assert named["bytes"] == 2 * 4 * 32 * 4
    assert base["peak_bytes"] == (8 if training else 6) * 32 * 4
    assert named["peak_bytes"] == 0
    if training:
        assert base["saved_activation_bytes"] == 8 * 32 * 4
        assert named["saved_activation_bytes"] == 0


@pytest.mark.parametrize("vendor", ["", "nvidia"])
def test_symbolic_auto_offers_devices_without_fabricated_timing(
    tmp_path: Path, vendor: str
) -> None:
    text: str = """
class Layer(torch.nn.Module):
    def forward(self,x):
        return x * x.sigmoid()
"""

    def selection(**profile: Any) -> dict[str, Any]:
        decisions: list[dict[str, Any]] = _priced(
            tmp_path,
            text,
            {},
            backend="auto",
            inference=True,
            profile=({"vendor": vendor, **profile} if vendor else profile or None),
        )
        return next(row for row in decisions if row["rule"] == "silu")

    symbolic: dict[str, Any] = selection()
    assert {v["name"] for v in symbolic["alternatives"]} == {
        "original",
        "torch.silu",
        "triton.silu",
    }
    assert symbolic["selected"] == "torch.silu"
    assert all(
        v.get("cost") is None and v["score_us"] is None
        for v in symbolic["alternatives"]
    )
    assert selection(choices={"silu": "triton.silu"})["selected"] == "triton.silu"
    measured: dict[str, Any] = selection(
        measurements={"silu": {"original": 6, "torch.silu": 3, "triton.silu": 2}}
    )
    assert measured["selected"] == "triton.silu"
