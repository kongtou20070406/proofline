"""A workload's declared tensor types choose the same resources in every frontend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.source import compile_files, from_ir, from_spec, from_trace

Record = dict[str, Any]


def _program(dtype: str, device: str = "cuda:1", name: str = "activation") -> Record:
    return {
        "name": name,
        "inputs": {
            key: {"shape": [32, 64], "dtype": dtype, "device": device}
            for key in ("x", "y")
        },
        "nodes": [
            {"name": "a", "op": "add", "inputs": ["x", "y"]},
            {"name": "b", "op": "relu", "inputs": ["a"]},
        ],
        "outputs": ["b"],
    }


@pytest.mark.parametrize(
    ("dtype", "format_name"), [("float16", "fp16"), ("torch.bfloat16", "bf16")]
)
def test_source_free_inputs_set_launch_traffic(dtype: str, format_name: str) -> None:
    spec: Record = _program(dtype)
    trace: Record = {
        "name": "activation",
        "nodes": [
            {
                "id": 40,
                "name": "aten.add.Tensor",
                "attrs": {
                    "input_parents": [None, None],
                    "in_shapes": [[32, 64], [32, 64]],
                    "operand_dtypes": [dtype, format_name],
                    "operand_devices": ["cuda:1", "cuda:1"],
                    "out_shape": [32, 64],
                },
            },
            {
                "id": 52,
                "name": "relu",
                "attrs": {"input_parents": [40], "out_shape": [32, 64]},
            },
        ],
    }
    query: Record = {"stage": "optimize", "gpu": "h100", "semantics": "numerical"}
    for report in (
        from_spec(spec, **query),
        from_trace(trace, **query),
        from_ir(from_spec(spec), inputs={"x": [32, 64]}, **query),
    ):
        plan: Record = report["optimization"]
        target: Record = plan["target"]
        assert target["placement"] == "cuda"
        assert target["dtype"] == format_name
        assert target["element_bytes"] == 2
        choices: list[Record] = plan["functions"][0]["gpu_choices"]
        fused: Record = next(
            arm
            for cut in choices
            for arm in cut["alternatives"]
            if arm["name"] == "fuse"
        )
        # Two input reads and one output write, at the same width as the IR.
        assert fused["cost"]["bytes"] == 3 * 32 * 64 * 2


def test_legacy_trace_precision_is_a_price_hint_not_an_operand_type() -> None:
    # Older captures have only a workload dtype. Their individual arguments
    # may include masks or indices, so the declared argument types stay open.
    trace: Record = {
        "name": "pair",
        "dtype": "torch.float16",
        "nodes": [
            {
                "id": 40,
                "name": "aten.add.Tensor",
                "attrs": {
                    "input_parents": [None, None],
                    "in_shapes": [[32, 64], [32, 64]],
                    "out_shape": [32, 64],
                    "out_dtype": "fp16",
                },
            },
            {
                "id": 52,
                "name": "aten.relu.default",
                "attrs": {"input_parents": [40], "out_shape": [32, 64]},
            },
        ],
    }
    image: Record = from_trace(trace)
    units: list[Record] = [image, from_spec(_program("fp32"))]
    for result in (
        from_trace(trace, stage="optimize"),
        from_ir(image, stage="optimize", gpu="h100"),
        from_ir(units, stage="optimize", entry="pair", gpu="h100"),
    ):
        plan: Record = result["optimization"]
        assert plan["target"]["dtype"] == "fp16"
        function: Record = plan["functions"][0]
        assert function["gpu_choices"][0]["alternatives"][0]["cost"]["bytes"] == 12288
        assert all(
            not term["type"]["dtype"]
            for block in function["blocks"]
            for term in block["instructions"]
            if term["op"] == "argument"
        )
    rebound: Record = from_ir(image, stage="optimize", inputs={"0": {"dtype": "bf16"}})
    assert rebound["optimization"]["target"]["dtype"] == "bf16"
    del trace["dtype"]
    trace["nodes"][1]["attrs"]["out_dtype"] = "torch.float16"
    uniform: Record = from_trace(trace, stage="optimize", gpu="h100")
    assert uniform["optimization"]["target"]["dtype"] == "fp16"
    trace["nodes"][1]["attrs"]["out_dtype"] = "fp32"
    mixed: Record = from_trace(trace, stage="optimize", gpu="h100")
    assert mixed["optimization"]["target"]["dtype"] == "fp32"


def test_selected_entry_owns_device_and_arithmetic(tmp_path: Path) -> None:
    units: list[Record] = [
        from_spec(_program("float16", "cuda", "enc.project")),
        from_spec(_program("float32", "cpu", "dec.sum")),
    ]
    profile: Record = {"F": 12e12, "BW": 50e9, "F_fp16": 7e12, "F_fp32": 3e12}
    for entry, device, rate in [
        ("enc.project", "cuda", 7e12),
        ("dec.sum", "cpu", 3e12),
    ]:
        result: Record = from_ir(units, entry=entry, stage="optimize", profile=profile)
        target: Record = result["optimization"]["target"]
        assert target["placement"] == device and target["peak_flops"] == rate
    saved: Path = tmp_path / "enc.json"
    saved.write_text(json.dumps(units[0]), encoding="utf-8")
    rebound: Record = from_ir(
        json.loads(saved.read_text(encoding="utf-8")),
        entry="enc.project",
        stage="optimize",
        inputs={"0": {"device": "cpu"}, "y": {"device": "cpu"}},
        profile=profile,
    )
    target = rebound["optimization"]["target"]
    assert target["dtype"] == "fp16" and target["placement"] == "cpu"
    arguments: Record = rebound["linkage"]["functions"][0]["inputs"]
    assert arguments["x"]["shape"] == ["32", "64"]
    assert arguments["x"]["device"] == "cpu"
    assert arguments["x"]["dtype"] == "fp16"


def test_cpu_metadata_does_not_place_an_open_tensor_port(tmp_path: Path) -> None:
    model: Path = tmp_path / "ports.py"
    model.write_text(
        """import torch
class Sequence(torch.nn.Module):
    def forward(self, x, lengths):
        return torch.relu(x + x), lengths

class Host(torch.nn.Module):
    def forward(self, x, n: int, *args, scale=1, **kwargs):
        return torch.relu(x + x)
""",
        encoding="utf-8",
    )
    metadata: Record = {"lengths": {"device": "cpu", "dtype": "int64"}}
    source: Record = compile_files(
        model, stage="optimize", entry="Sequence", inputs=metadata
    )
    (region,) = source["deployment"]["device_regions"]
    assert region["inputs"] == ["x"]
    for query in (
        source,
        from_ir(
            compile_files(model),
            stage="optimize",
            entry="Sequence",
            inputs=metadata,
            gpu="h100",
        ),
    ):
        target: Record = query["optimization"]["target"]
        assert target["placement"] == "mixed" and target["allows_device_kernels"]
        assert set(query["linkage"]["functions"][0]["inputs"]) == {"lengths"}
    host: Record = compile_files(
        model, stage="optimize", entry="Host", inputs=["x=4,64@cpu"]
    )
    assert host["optimization"]["target"]["placement"] == "cpu"


def test_integer_entry_uses_typed_weight_rate(tmp_path: Path) -> None:
    model: Path = tmp_path / "table.py"
    model.write_text(
        """from torch import nn
class Table(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight)
    def forward(self, tokens):
        return nn.functional.embedding(tokens, self.weight)
""",
        encoding="utf-8",
    )
    request: Record = {
        "stage": "optimize",
        "entry": "Table",
        "inputs": {"tokens": {"shape": [4, 8], "dtype": "int64"}},
        "members": {"Table.weight": {"shape": [256, 64], "dtype": "bfloat16"}},
    }
    rates: Record = {"F_bf16": 48e12, "F_fp32": 12e12, "BW": 120e9}
    image: Record = compile_files(model)
    assert compile_files(model, **request)["optimization"]["target"]["dtype"] == "bf16"
    for query in (
        compile_files(model, profile=rates, **request),
        from_ir(image, profile=rates, **request),
    ):
        target: Record = query["optimization"]["target"]
        assert target["dtype"] == "bf16"
        assert target["peak_flops"] == 48e12 and target["element_bytes"] == 2
    override: Record = from_ir(image, profile=rates, dtype="torch.float32", **request)
    assert override["optimization"]["target"]["peak_flops"] == 12e12


def test_saved_profile_uses_inherited_argument_order(tmp_path: Path) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from torch import nn
class Base(nn.Module):
    def forward(self, x, mask):
        return x * mask
class Child(Base):
    pass
""",
        encoding="utf-8",
    )
    saved: Record = compile_files(model)
    model.unlink()
    result: Record = from_ir(
        saved,
        stage="optimize",
        entry="Child.forward",
        inputs={
            "0": {"shape": [4, 8], "dtype": "half"},
            "1": {"shape": [4, 8], "dtype": "bool"},
        },
        profile={"F_fp16": 7e12, "F_fp32": 3e12, "BW": 50e9},
    )
    assert result["linkage"]["roots"] == ["model.Base.forward"]
    assert result["linkage"]["functions"][-1]["inputs"]["x"]["dtype"] == "fp16"
    assert result["optimization"]["target"]["peak_flops"] == 7e12


def test_cli_and_api_share_input_binding_and_measured_channels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from torch import nn
class Layer(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.bias = nn.Parameter(bias)
    def forward(self, x, y):
        return (x + y + self.bias).relu()
""",
        encoding="utf-8",
    )
    profile: Record = {
        "vendor": "NVIDIA",
        "F": 10e12,
        "BW": 300e9,
        "F_fp16": 14e12,
        "F_fp32": 4e12,
        "format_rates": [["torch.float16", 19e12]],
        "tau_graph": 1.5e-6,
        "tau_eager": 8e-6,
        "sm_count": 64,
        "l2_bw_gbs": 700,
        "smem_per_sm_kb": 96,
    }
    saved: Path = tmp_path / "rates.json"
    saved.write_text(json.dumps(profile), encoding="utf-8")
    main(
        [
            "source",
            "optimize",
            str(model),
            "--entry",
            "Layer",
            "--input",
            "x=B,64:torch.float16@cuda:1;y=B,64:half@cuda:1",
            "--member",
            "Layer.bias=64:fp16@cuda:1",
            "--profile",
            str(saved),
            "--json",
        ]
    )
    cli: Record = json.loads(capsys.readouterr().out)
    direct: Record = compile_files(
        model,
        stage="optimize",
        entry="Layer",
        inputs={
            name: {"shape": ["B", 64], "device": "cuda:1", "dtype": fmt}
            for name, fmt in (("x", "fp16"), ("y", "float16"))
        },
        members={"Layer.bias": {"shape": [64], "dtype": "fp16", "device": "cuda:1"}},
        profile={**profile, "format_rates": {"fp16": 19e12}},
    )
    assert cli["linkage"] == json.loads(json.dumps(direct["linkage"]))
    target: Record = cli["deployment"]["target"]
    assert target == cli["optimization"]["target"] == direct["optimization"]["target"]
    assert target["vendor"] == "nvidia" and target["placement"] == "cuda"
    assert target["dtype"] == "fp16" and target["peak_flops"] == 19e12
    assert target["scalar_flops"] == 4e12 and target["bandwidth"] == 300e9
    assert target["host_launch_us"] == 8 and target["launch_us"] == 1.5
    assert target["shared_bytes"] == 96 * 1024 and target["sms"] == 64
    assert target["cache_bandwidth"] == 700e9
    main(["source", "optimize", str(model), "--input", "2,64@cpu;2,64@cpu", "--json"])
    cpu: Record = json.loads(capsys.readouterr().out)
    assert cpu["deployment"]["target"]["placement"] == "cpu"
    assert not cpu["deployment"]["device_regions"]


@pytest.mark.parametrize(
    ("profile", "device"),
    [
        ({"device": "cpu:0"}, "cpu"),
        ({"backend": "mps"}, "other"),
        ({"device_type": "cuda", "device": "Vendor board name"}, "cuda"),
        ({"device": "Vendor board name"}, "unspecified"),
    ],
)
def test_calibration_labels_and_deployment_overrides(
    profile: Record, device: str
) -> None:
    query: Record = {
        **profile,
        "F": 7e12,
        "BW": 500e9,
        "F_fp16": 9e12,
        "format_rates": {"fp16": 4e12},
        "peak_flops": 6e12,
        "bandwidth": 200e9,
        "tau_graph": 2e-6,
        "tau_eager": 10e-6,
        "eager": True,
    }
    target: Record = from_spec(_program("half", ""), stage="optimize", profile=query)[
        "optimization"
    ]["target"]
    assert target["placement"] == device
    assert target["peak_flops"] == 6e12 and target["bandwidth"] == 200e9
    assert target["launch_us"] == pytest.approx(10)


@pytest.mark.parametrize(
    "pricing",
    [
        {"gpu": "h100"},
        {
            "profile": {
                "F_fp32": 7e12,
                "format_rates": {"torch.float16": 27e12},
                "BW": 750e9,
                "sm_count": 62,
                "launch_us": 3.0,
            }
        },
    ],
)
def test_cast_regions_use_the_same_rates_as_direct_inputs(
    tmp_path: Path, pricing: Record
) -> None:
    model: Path = tmp_path / "regions.py"
    model.write_text(
        """from torch import nn
class Mixed(nn.Module):
    def forward(self, x, w):
        return (x @ w).relu(), (x.half() @ w.half()).relu()

class Plain(nn.Module):
    def forward(self, x, w):
        return (x @ w).relu()
""",
        encoding="utf-8",
    )

    def quotes(entry: str, element: str) -> dict[str, tuple[Record, Record]]:
        report: Record = compile_files(
            model,
            stage="optimize",
            entry=entry,
            inputs={
                "x": {"shape": [512, 768], "dtype": element, "device": "cuda"},
                "w": {"shape": [768, 1024], "dtype": element, "device": "cuda"},
            },
            semantics="numerical",
            **pricing,
        )
        plan: Record = report["optimization"]
        assert plan["target"]["dtype"] == element
        costs: dict[str, tuple[Record, Record]] = {}
        for choice in plan["functions"][0]["gpu_choices"]:
            for arm in choice["alternatives"]:
                if arm["name"] == "fuse":
                    (launch,) = arm["launches"]
                    costs[launch["dtype"]] = (choice["original"], arm["cost"])
        return costs

    mixed: dict[str, tuple[Record, Record]] = quotes("Mixed", "fp32")
    assert set(mixed) == {"fp16", "fp32"}
    for dtype, local in mixed.items():
        # The casts are outside the priced contraction. Both its library
        # and generated implementations must describe the same device work.
        reference: tuple[Record, Record] = quotes("Plain", dtype)[dtype]
        for actual, expected in zip(local, reference, strict=True):
            assert actual["bytes"] == expected["bytes"]
            assert actual["us"] == pytest.approx(expected["us"])
            assert actual["us"] > 0
    assert mixed["fp16"][1]["bytes"] < mixed["fp32"][1]["bytes"]


def test_legacy_zero_format_rates_fall_back_for_gemm_cost(tmp_path: Path) -> None:
    model: Path = tmp_path / "gemm_fallback.py"
    model.write_text(
        """from torch import nn
class LinearRelu(nn.Module):
    def forward(self, x, w):
        return (x @ w).relu()
""",
        encoding="utf-8",
    )
    cases: tuple[tuple[str, Record, float], ...] = (
        ("fp16", {"F": 12e12, "F_fp16": 0.0, "BW": 50e9}, 12e12),
        ("bf16", {"F_fp16": 7e12, "F_bf16": 0.0, "BW": 50e9}, 7e12),
    )
    for dtype, profile, expected_rate in cases:
        report: Record = compile_files(
            model,
            stage="optimize",
            entry="LinearRelu",
            inputs={
                "x": {"shape": [128, 256], "dtype": dtype, "device": "cuda"},
                "w": {"shape": [256, 256], "dtype": dtype, "device": "cuda"},
            },
            semantics="numerical",
            profile=profile,
        )
        plan: Record = report["optimization"]
        assert plan["target"]["peak_flops"] == expected_rate
        choice: Record = plan["functions"][0]["gpu_choices"][0]
        assert choice["original"]["us"] > 0

    disabled: Record = compile_files(
        model,
        stage="optimize",
        entry="LinearRelu",
        inputs={
            "x": {"shape": [128, 256], "dtype": "fp16", "device": "cuda"},
            "w": {"shape": [256, 256], "dtype": "fp16", "device": "cuda"},
        },
        semantics="numerical",
        profile={"F": 12e12, "BW": 50e9, "peak_flops": 0.0},
    )
    assert disabled["optimization"]["target"]["peak_flops"] == 0.0
