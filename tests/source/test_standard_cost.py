"""A named operation has one physical price before any source is placed."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace


def _named(report: dict[str, Any], op: str) -> list[dict[str, Any]]:
    return [
        choice
        for fn in report["optimization"]["functions"]
        for choice in fn["gpu_choices"]
        if choice.get("pattern") == op
    ]


def _device(choice: dict[str, Any]) -> dict[str, Any]:
    return next(alt for alt in choice["alternatives"] if alt["launches"])


@pytest.mark.parametrize(("dtype", "width"), [("fp32", 4), ("bf16", 2)])
def test_offline_gate_price_survives_frontend_and_source_erasure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str, width: int
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    shape: list[int] = [3, 7, 17]
    samples: int = 3 * 7 * 17
    source: Path = tmp_path / "gate.py"
    source.write_text(
        """from torch import nn
class Gate(nn.Module):
    def forward(self, x):
        y = x.relu()
        gate = y.sigmoid()
        return y, y * gate
"""
    )
    spec: dict[str, Any] = {
        "name": "gate",
        "inputs": {"x": {"shape": shape, "dtype": dtype}},
        "nodes": [
            {"name": "y", "op": "relu", "inputs": ["x"]},
            {"name": "gate", "op": "sigmoid", "inputs": ["y"]},
            {"name": "result", "op": "mul", "inputs": ["y", "gate"]},
        ],
        "outputs": ["y", "result"],
    }
    # Trace IDs deliberately run backwards. The sigmoid must be priced before
    # its consumer; the pre-existing relu result is a shared boundary tensor.
    trace: dict[str, Any] = {
        "name": "gate",
        "nodes": [
            {
                "id": 71,
                "name": "aten.relu.default",
                "attrs": {
                    "input_parents": [None],
                    "in_shapes": [shape],
                    "operand_dtypes": [dtype],
                    "out_shape": shape,
                    "out_dtype": dtype,
                },
            },
            {
                "id": 34,
                "name": "aten.sigmoid.default",
                "attrs": {
                    "input_parents": [71],
                    "out_shape": shape,
                    "out_dtype": dtype,
                },
            },
            {
                "id": 4,
                "name": "aten.mul.Tensor",
                "attrs": {
                    "input_parents": [71, 34],
                    "out_shape": shape,
                    "out_dtype": dtype,
                },
            },
        ],
        "notes": {"output_node_ids": [71, 4]},
    }
    options: dict[str, Any] = {
        "stage": "optimize",
        "dtype": dtype,
        "semantics": "numerical",
        "inference": True,
    }
    workload: dict[str, Any] = dict(options, entry="Gate", inputs=spec["inputs"])
    compiled: dict[str, Any] = compile_files(source, **workload)
    image: dict[str, Any] = compile_files(source)
    source.unlink()
    for report in (
        compiled,
        from_ir(image, **workload),
        from_spec(spec, **options),
        from_trace(trace, **options),
    ):
        (choice,) = _named(report, "silu")
        original: dict[str, Any] = choice["original"]
        fused: dict[str, Any] = _device(choice)["cost"]
        assert original["launches"] == 2
        assert fused["launches"] == 1
        assert original["work"] == fused["work"] == 5 * samples
        assert original["bytes"] == 5 * samples * width
        assert fused["bytes"] == 2 * samples * width
        assert original["peak_bytes"] == samples * width
        assert fused["peak_bytes"] == 0


def test_symbolic_rows_keep_implementations_separate_from_latency() -> None:
    def plans(width: str | int) -> list[dict[str, Any]]:
        spec: dict[str, Any] = {
            "name": "probabilities",
            "inputs": {"x": ["rows", width]},
            "nodes": [
                {"name": "e", "op": "exp", "inputs": ["x"]},
                {
                    "name": "total",
                    "op": "sum",
                    "inputs": ["e"],
                    "attributes": {"dim": -1, "keepdim": True},
                },
                {"name": "p", "op": "div", "inputs": ["e", "total"]},
            ],
            "outputs": ["p"],
        }
        return _named(
            from_spec(spec, stage="optimize", semantics="numerical"), "softmax"
        )

    for width in ("width", 1024):
        (choice,) = plans(width)
        assert "original" not in choice
        assert "cost" not in _device(choice)
    # A symbolic row count cannot make a row fit into a single reduction block.
    (wide,) = plans(16384)
    assert all(not option["launches"] for option in wide["alternatives"])


@pytest.mark.parametrize("named", [False, True])
def test_normalized_suffix_prices_rows_and_live_scale(
    tmp_path: Path, named: bool
) -> None:
    source: Path = tmp_path / "norm.py"
    reduction: str = "x.square().mean((-2, -1), keepdim=True)"
    setup: str = f"mean = {reduction}\n        " if named else ""
    operand: str = "mean" if named else reduction
    source.write_text(
        f"""import torch
class Norm(torch.nn.Module):
    def forward(self, x, scale):
        {setup}return x * torch.rsqrt({operand} + 1e-5) * scale
"""
    )
    rows: int = 3
    columns: int = 7 * 17
    volume: int = rows * columns
    report: dict[str, Any] = compile_files(
        source,
        entry="Norm",
        inputs={"x": [rows, 7, 17], "scale": [7, 17]},
        stage="optimize",
        semantics="numerical",
        inference=True,
    )
    weighted: dict[str, Any] = next(
        plan
        for plan in _named(report, "rms_norm")
        if len(_device(plan)["launches"][0]["inputs"]) == 2
    )
    site: dict[str, Any] = next(
        row
        for row in report["deployment"]["decisions"]
        if weighted["id"] in row["choice_ids"]
    )
    costs: dict[str, Any] = {v["name"]: v["cost"] for v in site["alternatives"]}
    original: dict[str, Any] = costs["original"]
    # Each row reduction and the following scalar pair operate once per
    # normalized [7,17] suffix. A [7,17] scale is shared over all three rows.
    assert original["work"] == 4 * volume + 2 * rows
    assert original["bytes"] == 4 * (7 * volume + 6 * rows + columns)
    assert weighted["original"]["peak_bytes"] == 4 * (volume + rows)
    # CPython keeps an assigned mean alive beside rsqrt and the unscaled
    # activation. Its extra storage belongs to source placement, not SSA.
    local_bytes: int = 4 * rows if named else 0
    assert original["peak_bytes"] == weighted["original"]["peak_bytes"] + local_bytes
    for name in ("torch.rms_norm", "triton.rms_norm"):
        price: dict[str, Any] = costs[name]
        stats: int = rows * 4 if name == "torch.rms_norm" else 0
        assert price["bytes"] == 4 * (2 * volume + columns) + stats
        assert price["peak_bytes"] == stats
        assert price["work"] == original["work"]


@pytest.mark.parametrize("method", [True, False])
def test_saved_ir_prices_the_helper_body_across_shared_calls(
    tmp_path: Path, method: bool
) -> None:
    source: Path = tmp_path / "norm.py"
    helper: str = "return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)"
    if not method:
        (tmp_path / "helper.py").write_text(
            f"import torch\ndef unit(x):\n    {helper}\n"
        )
    imports: str = "" if method else "from helper import unit"
    member: str = f"def unit(self, x):\n        {helper}" if method else ""
    operand: str = "self.unit" if method else "unit"
    # Two direct calls expose a shared expression and trigger inlining.
    # The unscaled second result belongs outside the weighted region.
    extra: str = "" if method else ", unit(x)"
    source.write_text(
        f"""import torch
{imports}
class Scale(torch.nn.Module):
    {member}
    def forward(self, x, gain):
        return {operand}(x.float()).type_as(x) * gain{extra}

class Shared(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = Scale()
    def forward(self, a, b, weight):
        return self.scale(a, weight), self.scale(b, weight)
"""
    )
    saved: dict[str, Any] = compile_files(tmp_path)
    source.unlink()
    (tmp_path / "helper.py").unlink(missing_ok=True)
    report: dict[str, Any] = from_ir(
        saved,
        entry="Shared",
        stage="optimize",
        inputs={"a": [2, 32], "b": [6, 32], "weight": [32]},
        semantics="numerical",
        inference=True,
    )
    (weighted,) = [
        plan
        for plan in _named(report, "rms_norm")
        if len(_device(plan)["launches"][0]["inputs"]) == 2
    ]
    # One physical choice serves both visits. Charge the six operations of
    # the original helper + caller at the mean rows, and storage at peak.
    original: dict[str, Any] = weighted["original"]
    fused: dict[str, Any] = _device(weighted)["cost"]
    assert original["launches"] == 6 and fused["launches"] == 1
    assert original["work"] == fused["work"] == 4 * (4 * 32) + 2 * 4
    assert original["peak_bytes"] == 4 * (6 * 32 + 6)
    assert fused["bytes"] == 4 * (2 * 4 * 32 + 32)


def test_shared_row_domain_keeps_a_partial_schedule_unpriced(tmp_path: Path) -> None:
    source: Path = tmp_path / "probability.py"
    source.write_text(
        """from torch import nn
class Probabilities(nn.Module):
    def forward(self, x):
        y = x.exp()
        return y / y.sum(-1, keepdim=True)

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.prob = Probabilities()
    def forward(self, a, b):
        return self.prob(a), self.prob(b)
"""
    )
    saved: dict[str, Any] = compile_files(source)

    def estimate(a: int, b: int) -> list[dict[str, Any]]:
        return _named(
            from_ir(
                saved,
                stage="optimize",
                entry="Shared",
                inputs={"a": [3, a], "b": [3, b]},
                semantics="numerical",
                inference=True,
            ),
            "softmax",
        )

    # One physical implementation serves more than one shape. Reversing
    # the visits cannot turn a partial sample into a workload-wide quote.
    for pair in ((128, 16384), (16384, 128)):
        (choice,) = estimate(*pair)
        assert "cost" not in _device(choice)
    (wide,) = estimate(16384, 32768)
    assert all(not option["launches"] for option in wide["alternatives"])


@pytest.mark.parametrize(
    ("body", "count"),
    [
        ("return x.exp() / x.exp().sum(-1, True)", 4),
        ("y = x.exp(); return y / y.sum(-1, True)", 3),
    ],
)
def test_reference_schedule_predates_expression_reuse(
    tmp_path: Path, body: str, count: int
) -> None:
    source: Path = tmp_path / "weights.py"
    source.write_text(
        "from torch import nn\n"
        "class Weights(nn.Module):\n"
        f"    def forward(self, x):\n        {body}\n"
    )
    saved: dict[str, Any] = compile_files(source)
    source.unlink()
    report: dict[str, Any] = from_ir(
        saved,
        entry="Weights",
        stage="optimize",
        inputs={"x": [2, 32]},
        semantics="numerical",
    )
    (choice,) = _named(report, "softmax")
    # An eliminated exponential remains work saved relative to the author.
    assert choice["original"]["launches"] == count
    assert _device(choice)["cost"]["launches"] == 1


def test_multiple_activation_formats_keep_distinct_byte_counts(tmp_path: Path) -> None:
    source: Path = tmp_path / "formats.py"
    source.write_text(
        """from torch import nn
class Gate(nn.Module):
    def forward(self, a, b, c):
        return a * a.sigmoid(), b * b.sigmoid(), c * c.sigmoid()
"""
    )
    count: int = 3 * 7 * 17
    report: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        entry="Gate",
        inputs={
            "a": {"shape": [3, 7, 17], "dtype": "bf16"},
            "b": {"shape": [3, 7, 17], "dtype": "fp32"},
            "c": {"shape": [3, 7, 17], "dtype": "fp64"},
        },
        inference=True,
        semantics="numerical",
    )
    choices: list[dict[str, Any]] = _named(report, "silu")
    assert len(choices) == 3
    physical: dict[str, int] = {}
    for plan in choices:
        prices: set[int] = {alt["cost"]["bytes"] for alt in plan["alternatives"]}
        assert len(prices) == 1
        physical[plan["id"]] = prices.pop()
        assert 2 * plan["original"]["bytes"] == 5 * physical[plan["id"]]
        if physical[plan["id"]] == 2 * count * 8:
            # FP64 is still a valid library operation. It must not inherit the
            # FP32 launcher or bandwidth estimate from an adjacent operation.
            assert all(not alt["launches"] for alt in plan["alternatives"])
    assert set(physical.values()) == {2 * count * width for width in (2, 4, 8)}
    bound: dict[str, int] = {}
    for site in report["deployment"]["decisions"]:
        if site["rule"] != "silu":
            continue
        (origin,) = site["choice_ids"]
        for alt in site["alternatives"]:
            if alt["name"] != "original":
                assert alt["cost"]["bytes"] == physical[origin]
                bound[origin] = alt["cost"]["bytes"]
    assert bound == physical


def test_source_erased_attention_keeps_training_prices(tmp_path: Path) -> None:
    source: Path = tmp_path / "attention.py"
    source.write_text(
        """from torch import nn
class Attention(nn.Module):
    def forward(self, q, k, v):
        return (q @ k.mT).softmax(-1) @ v
"""
    )
    saved: dict[str, Any] = compile_files(source)
    source.unlink()
    report: dict[str, Any] = from_ir(
        saved,
        stage="optimize",
        entry="Attention",
        inputs={"q": [2, 3, 7, 8], "k": [2, 3, 11, 8], "v": [2, 3, 11, 4]},
        semantics="numerical",
        training=True,
    )
    (choice,) = _named(report, "scaled_dot_product_attention")
    library: dict[str, Any] = next(
        alt for alt in choice["alternatives"] if alt["library"] and not alt["launches"]
    )
    assert library["cost"]["saved_activation_bytes"] == 2 * 3 * 7 * 4
    assert (
        library["cost"]["saved_activation_bytes"]
        < choice["original"]["saved_activation_bytes"]
    )
