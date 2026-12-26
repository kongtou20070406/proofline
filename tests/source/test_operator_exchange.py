"""Equivalent computations must survive capture, wire replay and projection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir, from_spec, from_trace

Record = dict[str, Any]


def _terms(image: Record) -> list[Record]:
    return image["program"]["functions"][0]["terms"]


def test_overload_effects_preserve_tensor_roles() -> None:
    spec: Record = {
        "inputs": {
            "x": {"shape": [2, 4], "device": " CUDA:0 ", "dtype": "FP16"},
            "y": [2, 4],
        },
        "buffers": {"result": [2, 4]},
        "nodes": [
            {
                "name": "a",
                "op": "torch.ops.aten.add.out",
                "inputs": ["x", "y", "result"],
            },
            {
                "name": "b",
                "op": "torch.nn.functional.relu",
                "inputs": ["a"],
                "attributes": {"inplace": True},
            },
            {
                "name": "c",
                "op": "aten::true_divide.Tensor",
                "inputs": ["x", "y"],
            },
            {"name": "d", "op": "vendor.add", "inputs": ["c", "a"]},
        ],
        "outputs": ["b", "c", "d"],
    }
    image: Record = from_spec(spec)
    terms: list[Record] = _terms(image)
    assert terms[0]["type"]["device"] == "cuda:0"
    assert terms[0]["type"]["dtype"] == "fp16"
    assert terms[2]["op"] == "buffer"
    assert [t["effect"] for t in terms[3:]] == ["write", "write", "pure", "opaque"]
    assert terms[3]["alias"] == 2 and terms[4]["alias"] == 3
    assert terms[5]["op"] == "div" and terms[5]["target"] == "aten::true_divide.Tensor"
    assert from_ir(json.loads(json.dumps(image)))["program"] == image["program"]


def test_constant_operands_and_attributes_share_effect_rules() -> None:
    record: Record = from_spec(
        {
            "inputs": {"x": [2, 5], "runtime": []},
            "nodes": [
                {"name": "zero", "op": "constant", "attributes": {"value": 0.0}},
                {"name": "yes", "op": "constant", "attributes": {"value": True}},
                {
                    "name": "active",
                    "op": "torch.nn.functional.silu",
                    "inputs": ["x", "yes"],
                },
                {
                    "name": "deterministic",
                    "op": "scaled_dot_product_attention",
                    "inputs": ["x", "x", "x", "zero"],
                    "attributes": {"keywords": "dropout_p"},
                },
                {
                    "name": "sample",
                    "op": "scaled_dot_product_attention",
                    "inputs": ["x", "x", "x", "runtime"],
                    "attributes": {"keywords": "dropout_p"},
                },
            ],
        }
    )
    active, deterministic, sample = _terms(record)[-3:]
    assert active["effect"] == "write" and active["alias"] == 0
    assert deterministic["effect"] == "pure"
    assert sample["effect"] == "random"


@pytest.mark.parametrize(
    "projection",
    ["linear", "aten::linear", "torch.nn.Linear", "torch.nn.modules.linear.Linear"],
)
def test_named_operator_with_explicit_state_ports(projection: str) -> None:
    image: Record = from_spec(
        {
            "inputs": {"x": [2, 5]},
            "parameters": {"kernel": [9, 5]},
            "nodes": [
                {"name": "y", "op": projection, "inputs": ["x", "kernel"]},
                {
                    "name": "z",
                    "op": "torch.nn.GELU",
                    "inputs": ["y"],
                    "attributes": {"approximate": "tanh"},
                },
            ],
        },
        stage="optimize",
        semantics="numerical",
        inference=True,
    )
    product, activation = _terms(image)[-2:]
    assert product["op"] == "linear" and product["target"] == projection
    assert activation["op"] == "gelu" and activation["effect"] == "pure"
    assert any(
        choice["members"] == [product["id"], activation["id"]]
        for choice in image["optimization"]["functions"][0]["gpu_choices"]
    )


def test_typed_observation_distinguishes_storage_from_operand_identity() -> None:
    trace: Record = {
        "nodes": [
            {
                "id": 11,
                "name": "aten.mul.Tensor",
                "attrs": {
                    "input_parents": [None, None],
                    "operand_root_ids": [77, 77],
                    "in_shapes": [[3, 5], [3, 5]],
                    "in_strides": [[5, 1], [5, 1]],
                    "in_storage_offsets": [0, 0],
                    "out_shape": [3, 5],
                },
            },
            {
                "id": 28,
                "name": "aten.add.Tensor",
                "attrs": {
                    "input_parents": [11, None],
                    "operand_root_ids": [78, 77],
                    "in_shapes": [[3, 5], [3, 5]],
                    "in_strides": [[5, 1], [5, 1]],
                    "in_storage_offsets": [0, 5],
                },
            },
            {
                "id": 42,
                "name": "aten.add.Scalar",
                "attrs": {"input_parents": [28], "other": 1.25, "alpha": 2},
            },
        ],
    }
    image: Record = from_trace(trace)
    values: dict[int, Record] = {t["id"]: t for t in _terms(image)}
    x, y = values[11]["inputs"]
    assert x == y
    shifted: int = values[28]["inputs"][1]
    assert shifted != x and values[shifted]["alias"] == x
    constant: Record = values[values[42]["inputs"][1]]
    assert constant["op"] == "constant" and constant["attributes"]["value"] == "1.25"
    assert values[42]["effect"] == "pure"
    assert values[42]["attributes"]["trace.alpha"] == "2"


@pytest.mark.parametrize("slot", [0, 1, 2])
def test_native_normalization_uses_observed_tuple_slot(slot: int) -> None:
    trace: Record = {
        "nodes": [
            {
                "id": 0,
                "name": "native_layer_norm",
                "attrs": {
                    "input_parents": [None, None],
                    "in_shapes": [[4, 17], [17]],
                    "operand_roles": ["input", "bias"],
                    "normalized_shape": [17],
                    "output_root_ids": [10, 11, 12],
                    "out_shape": [4, 17],
                },
            },
            {
                "id": 1,
                "name": "relu",
                "attrs": {
                    "input_parents": [0],
                    "in_shapes": [[4, 17 if slot == 0 else 1]],
                    "operand_root_ids": [10 + slot],
                },
            },
        ],
    }
    terms: list[Record] = _terms(from_trace(trace))
    producer: Record = next(t for t in terms if t["id"] == 0)
    assert producer["attributes"]["keywords"] == "bias"
    if slot == 0:
        assert producer["op"] == "layer_norm"
        assert terms[-1]["inputs"] == [0]
    else:
        assert producer["op"] == "native_layer_norm"
        result: Record = terms[-2]
        assert result["op"] == "trace_result" and result["alias"] is None
        assert result["attributes"]["index"] == str(slot)


def test_final_view_recovers_shared_affine_ports_without_cloning_the_weights() -> None:
    nodes: list[Record] = [
        {
            "id": i,
            "name": "aten.addmm.default",
            "attrs": {
                "operand_root_ids": [100 + i, 8, 9],
                "operand_is_param": [True, False, True],
                "input_parents": [None, None, None],
                "in_shapes": [[5], [6, 3], [3, 5]],
                "in_strides": [[1], [3, 1], [1, 3]],
                "in_storage_offsets": [0, 0, 0],
                "out_shape": [6, 5],
                "out_strides": [5, 1],
                "out_storage_offset": 0,
            },
        }
        for i in (27, 38)
    ]
    outputs: list[Record] = [
        {
            "node_id": node["id"],
            "root_id": node["id"],
            "shape": [2, 3, 5],
            "strides": [15, 5, 1],
            "storage_offset": 0,
        }
        for node in nodes
    ]
    trace: Record = {
        "nodes": nodes,
        "notes": {"output_node_ids": [27, 38], "model_outputs": outputs},
    }

    def operations() -> list[Record]:
        record: Record = from_trace(trace, stage="optimize")
        # The observed dispatch and its outputs remain independently readable.
        logical: list[Record] = _terms(record)
        assert [x["op"] for x in logical].count("addmm") == 2
        assert [x["op"] for x in logical].count("trace_view") == 2
        assert [x["op"] for x in logical].count("parameter") == 3
        graph: Record = record["optimization"]["functions"][0]
        blocks: list[Record] = graph["computation"].get("blocks", graph["blocks"])
        return [t for block in blocks for t in block["instructions"]]

    ops: list[Record] = operations()
    matrices: list[Record] = [op for op in ops if op["op"] == "linear"]
    assert len(matrices) == 2
    assert matrices[0]["inputs"][:2] == matrices[1]["inputs"][:2]
    assert matrices[0]["inputs"][2] != matrices[1]["inputs"][2]
    ports: dict[int, Record] = {node["id"]: node for node in ops}
    x, w, b = [ports[i] for i in matrices[0]["inputs"]]
    assert x["type"]["shape"] == ["2", "3", "3"]
    assert w["type"]["shape"] == ["5", "3"] and b["type"]["shape"] == ["5"]
    assert [op["type"]["shape"] for op in matrices] == [["2", "3", "5"]] * 2
    # A consumer requiring a different view must keep the original input
    # geometry for both products. Neither change may leak into the other.
    outputs[1].update(shape=[3, 2, 5], strides=[10, 5, 1])
    assert [op["op"] for op in operations()].count("trace_view") == 2


@pytest.mark.parametrize("mode", ["'tanh'", "approximate='tanh'"])
def test_detached_v1_recovers_constructor_options_and_named_children(
    tmp_path: Path, mode: str
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        f"""from collections import OrderedDict
from torch import nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.stages = nn.Sequential(OrderedDict([
            ("transform", nn.Linear(17, 29, bias=False)),
            ("gate", nn.GELU({mode})),
        ]))

    def forward(self, x):
        return self.stages(x)
""",
        encoding="utf-8",
    )
    image: Record = compile_files(source)
    source.unlink()
    # Early v1 producers retained the constructor dataflow but only emitted
    # a single field for Sequential(OrderedDict(...)).
    model: Record = image["program"]["models"][0]
    model.pop("components", None)
    model["members"] = [f for f in model["members"] if f["name"] == "stages"]
    model["members"][0]["attributes"] = {"length": "1"}
    for fn in image["program"]["functions"]:
        fn.pop("references", None)
        for t in fn["terms"]:
            if t["op"] == "call":
                t["attributes"] = {
                    k: v for k, v in t["attributes"].items() if k == "keywords"
                }
    restored: Record = from_ir(json.loads(json.dumps(image)))
    fields: dict[str, Record] = {
        f["name"]: f for f in restored["program"]["models"][0]["members"]
    }
    assert fields["stages"]["attributes"]["length"] == "2"
    assert fields["stages[0]"]["attributes"]["bias"] == "False"
    assert fields["stages[1]"]["attributes"]["approximate"].strip("'\"") == "tanh"
    assert fields["stages[1]"]["attributes"]["registration"].strip("'\"") == "gate"
    optimized: Record = from_ir(
        restored, stage="optimize", entry="Model", inputs={"x": [2, 17]}
    )
    graph: Record = next(
        fn["computation"]
        for fn in optimized["optimization"]["functions"]
        if fn["symbol"].endswith(".Model.forward")
    )
    index: dict[int, Record] = {node["id"]: node for node in graph["steps"]}
    steps: list[Record] = [index[slot] for slot in graph["calls"][0]["steps"]]
    assert [step["op"] for step in steps] == ["linear", "gelu"]
    assert steps[1]["observations"]["approximate"] == "tanh"


def test_detached_v1_recovers_state_type_from_constructor_operands(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "device.py"
    source.write_text(
        """import torch
from torch import nn

class Layer(nn.Module):
    def __init__(self, ordinal):
        super().__init__()
        self.explicit = nn.Linear(6, 8, device=torch.device('cuda', 2), dtype=torch.float16)
        self.variable = nn.Linear(6, 8, device=torch.device(type='cuda', index=ordinal))
        self.literal = nn.Linear(6, 8, device='cuda:1')
        self.dynamic = nn.Linear(6, 8, dtype=torch.get_default_dtype())

    def forward(self, x):
        return self.explicit(x)
""",
        encoding="utf-8",
    )
    image: Record = compile_files(source)
    source.unlink()
    image["program"]["attributes"].pop("source_schema", None)
    members: list[Record] = image["program"]["models"][0]["members"]
    for member in members:
        member["attributes"] = {
            key: value
            for key, value in member["attributes"].items()
            if not key.endswith(".target")
        }
    restored: Record = from_ir(json.loads(json.dumps(image)))
    facts: dict[str, Record] = {
        row["name"]: row["attributes"]
        for row in restored["program"]["models"][0]["members"]
    }
    assert facts["explicit"]["device.target"] == "cuda:2"
    assert facts["explicit"]["dtype.target"] == "torch.float16"
    assert facts["literal"]["device.target"] == "cuda:1"
    assert facts["variable"]["device.target"] == "cuda"
    assert "dtype.target" not in facts["dynamic"]


def test_v1_factory_recovery_distinguishes_dynamic_and_static_slots(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "factory.py"
    source.write_text(
        """from torch import nn

class Gate(nn.Module):
    def forward(self, x):
        return x.sigmoid()

def projection(width):
    return nn.Sequential(nn.Linear(width, width, bias=False), Gate())

class Stages(nn.Module):
    def __init__(self, width, n):
        super().__init__()
        chain = [nn.SiLU()]
        for _ in range(n):
            chain.append(Gate())
        self.layers = nn.Sequential(*chain)
        self.out = projection(width)

    def forward(self, x):
        return self.out(self.layers(x))
""",
        encoding="utf-8",
    )
    image: Record = compile_files(source)
    source.unlink()
    program: Record = image["program"]
    program["attributes"].pop("source_schema", None)
    model: Record = next(
        m for m in program["models"] if m["symbol"] == "factory.Stages"
    )
    layers, out = [m for m in model["members"] if m["name"] in ("layers", "out")]
    layers["attributes"] = {}
    out.update(kind="field", target="factory.projection", attributes={"arg.0": "width"})
    model["members"] = [layers, out]
    for fn in program["functions"]:
        fn.pop("references", None)
        for term in fn["terms"]:
            term["attributes"].pop("constructor", None)
            if term["receiver"] == "self.out":
                term.update(
                    op="call_method",
                    target="",
                    receiver="self",
                    attributes={"callee": "self.out", "member": "out"},
                )
    restored: Record = from_ir(
        image, stage="link", entry="Stages", inputs={"x": [2, 17]}
    )
    fields: dict[str, Record] = {
        row["name"]: row
        for m in restored["program"]["models"]
        if m["symbol"] == "factory.Stages"
        for row in m["members"]
    }
    assert fields["layers"]["attributes"].get("length") != "1"
    assert fields["out"]["attributes"]["length"] == "2"
    assert fields["out[0]"]["attributes"]["in_features"] == "width"
    assert fields["out[1]"]["target"] == "factory.Gate"
    paths: set[str] = {
        edge["receiver"]
        for edge in restored["linkage"]["calls"]
        if edge["target"] == "factory.Gate.forward"
    }
    assert paths == {"self.layers[*]", "self.out[1]"}
