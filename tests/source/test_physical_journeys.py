"""A physical plan survives changing both the input dialect and the output adapter."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import proofline
import proofline._native
from proofline.source import (
    SourceSession,
    compile_files,
    from_ir,
    from_spec,
    from_trace,
)

Record = dict[str, Any]


def _choices(report: Record) -> list[Record]:
    return [
        choice
        for fn in report["optimization"]["functions"]
        for choice in fn["gpu_choices"]
    ]


def _bindings(report: Record) -> set[str]:
    candidates: list[Record] = _choices(report)
    identities: set[str] = {plan["id"] for plan in candidates}
    assert len(identities) == len(candidates)
    decisions: list[Record] = report["deployment"]["decisions"]
    selected: set[str] = {
        key
        for decision in decisions
        if decision["selected"] != "original"
        for key in decision["choice_ids"]
    }
    assert selected <= identities
    bound: set[str] = set()
    # A packed or bundled region can realize several choices, and two
    # unrelated regions can share the same emitted kernel definition.
    for region in report["deployment"]["device_regions"]:
        assert region["choice_ids"] and set(region["choice_ids"]) <= selected
        bound.update(region["choice_ids"])
    placements: list[Record] = report["deployment"]["placements"]
    assert {row["choice_id"] for row in placements} == identities
    assert {
        row["choice_id"] for row in placements if row["status"] == "installed"
    } == bound
    return bound


def test_physical_choice_controls_the_export_after_relocation(tmp_path: Path) -> None:
    source: Path = tmp_path / "module.py"
    body: str = """import torch
class Block(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(x + y)
"""
    source.write_text(body, encoding="utf-8")
    options: Record = {
        "stage": "optimize",
        "entry": "Block",
        "inputs": {"x": [31, 29], "y": [31, 29]},
        "cuda_graphs": False,
    }
    initial: Record = compile_files(source, **options)
    (cut,) = _choices(initial)
    (before,) = initial["deployment"]["decisions"]
    key: str = cut["id"]
    source.write_text("# A changed source offset.\n" + body, encoding="utf-8")
    saved: Record = json.loads(json.dumps(compile_files(source, stage="compile")))
    for profile in (
        {"choices": {key: "original"}},
        {"measurements": {key: {"original": 2, "fuse": 4}}},
        {"choices": {"gpu_fusion": "triton.fuse", key: "original"}},
    ):
        detached: Record = from_ir(saved, **options, profile=profile)
        published: Record = from_ir(
            saved, project_root=tmp_path, **options, profile=profile
        )
        (new_cut,) = _choices(published)
        assert _choices(detached) == [new_cut]
        assert new_cut["id"] == key
        (after,) = published["deployment"]["decisions"]
        assert after["site"] != before["site"]
        assert after["selected"] == new_cut["decision"]["selected"] == "original"
        assert after["alternatives"][1]["physical_name"] == "fuse"
        assert not _bindings(published)
        assert not published["deployment"]["companions"]
    site: str = after["site"]
    direct: Record = compile_files(
        source, **options, profile={"choices": {key: "original", site: "triton.fuse"}}
    )
    assert _bindings(direct) == {key}


def test_joint_product_keeps_the_terminal_choice_and_its_measurement_boundary(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "chain.py"
    source.write_text(
        """import torch
class Tree(torch.nn.Module):
    def forward(self, x, y, z):
        p = x @ y
        return torch.relu(p @ z)
""",
        encoding="utf-8",
    )

    def solve(profile: Record, **options: Any) -> Record:
        return compile_files(
            source,
            stage="optimize",
            entry="Tree",
            inputs={"x": [65, 4], "y": [4, 256], "z": [256, 8]},
            semantics="numerical",
            inference=True,
            cuda_graphs=False,
            profile=profile,
            **options,
        )

    first: Record = solve({})
    (terminal,) = _choices(first)
    key: str = terminal["id"]
    (whole,) = first["deployment"]["decisions"]
    assert whole["choice_ids"] == [key] and whole["rule"] == "gpu_product_tree"
    assert whole["alternatives"][-1]["physical_name"] == "fuse"
    site: str = whole["site"]
    fused: str = "triton.reassociate_fuse"
    for pins, winner in (
        ({key: "original"}, "original"),
        ({key: "fuse"}, fused),
        ({key: "original", site: fused}, fused),
    ):
        report: Record = solve({"choices": pins})
        (joint,) = report["deployment"]["decisions"]
        assert joint["requested"] and joint["selected"] == winner
        assert bool(_bindings(report)) == (winner == fused)

    # Either suffix consumes y @ z. Its isolated clock can compare the
    # suffixes but cannot stand in for the time or peak of the entire tree.
    evidence: Record = {
        "measurements": {key: {"original": 1, "fuse": 8}},
        "peak_measurements": {key: {"original": 2080, "fuse": 0}},
    }
    slower: Record = solve(evidence)
    (joint,) = slower["deployment"]["decisions"]
    assert joint["selected"] == "product_tree"
    assert joint["alternatives"][-1]["legal"] and key in joint["reason"]
    assert not _bindings(slower)
    assert all(
        v["measured_us"] is None and v["measured_peak_bytes"] is None
        for v in joint["alternatives"]
    )
    smaller: Record = solve(evidence, objective="memory")
    (compact,) = smaller["deployment"]["decisions"]
    assert compact["selected"] == fused
    assert compact["alternatives"][-1]["peak_bytes"] == 4 * 8 * 4
    evidence["measurements"][site] = {"original": 100, "product_tree": 30, fused: 15}
    complete: Record = solve(evidence)
    (priced,) = complete["deployment"]["decisions"]
    assert priced["selected"] == fused and priced["latency_saving_us"] == 85


def test_library_and_generated_offers_share_a_measurement_domain(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "layer.py"
    source.write_text(
        """import torch
class Layer(torch.nn.Module):
    def forward(self, x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)
""",
        encoding="utf-8",
    )
    options: Record = {
        "entry": "Layer",
        "stage": "optimize",
        "semantics": "numerical",
        "inputs": {"x": [17, 127]},
        "cuda_graphs": False,
    }
    initial: Record = compile_files(source, **options)
    key: str = next(
        c["id"] for c in _choices(initial) if c.get("pattern") == "rms_norm"
    )
    assert any(p["status"] == "library" for p in initial["deployment"]["placements"])
    for provider, expected in (
        ("named_library", "torch.rms_norm"),
        ("fuse", "triton.rms_norm"),
    ):
        times: Record = {"original": 8, "named_library": 6, "fuse": 6}
        times[provider] = 3
        observed: Record = compile_files(
            source, **options, profile={"measurements": {key: times}}
        )
        choice: Record = next(c for c in _choices(observed) if c["id"] == key)
        site: Record = next(
            row
            for row in observed["deployment"]["decisions"]
            if key in row["choice_ids"]
        )
        assert choice["decision"]["selected"] == provider
        assert site["selected"] == expected
        assert site["latency_saving_us"] == 5
        assert site["library_call"] == (provider == "named_library")
        assert bool(_bindings(observed)) == (provider == "fuse")


def test_module_spec_and_observed_projection_share_physical_work(
    tmp_path: Path,
) -> None:
    x: list[int] = [3, 11, 23]
    weight: list[int] = [41, 23]
    y: list[int] = [3, 11, 41]
    spec: Record = {
        "name": "head",
        "inputs": {"x": x},
        "parameters": {"kernel": weight},
        "nodes": [
            {
                "op": "torch.nn.functional.linear",
                "name": "h",
                "inputs": ["x", "kernel"],
            },
            {
                "op": "gelu",
                "name": "y",
                "inputs": ["h"],
                "attributes": {"approximate": "tanh"},
            },
        ],
        "outputs": ["y"],
    }
    trace: Record = {
        "name": "head",
        "nodes": [
            {
                "id": 31,
                "name": "torch.ops.aten.linear.default",
                "attrs": {
                    "input_parents": [None, None],
                    "operand_is_param": [False, True],
                    "in_shapes": [x, weight],
                    "out_shape": y,
                },
            },
            {
                "id": 79,
                "name": "aten::gelu",
                "attrs": {"input_parents": [31], "approximate": "tanh", "out_shape": y},
            },
        ],
        "notes": {"output_node_ids": [79]},
    }
    path: Path = tmp_path / "module.py"
    path.write_text(
        """from torch import nn
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(23, 41, bias=False), nn.GELU(approximate='tanh'))

    def forward(self, x):
        return self.net(x)
""",
        encoding="utf-8",
    )
    opts: Record = {"stage": "optimize", "semantics": "numerical", "inference": True}
    source: Record = compile_files(path, entry="Head", inputs={"x": x}, **opts)
    image: Record = json.loads(json.dumps(compile_files(path)))
    path.unlink()
    detached: Record = from_ir(image, entry="Head", inputs={"x": x}, **opts)
    assert _choices(detached) == _choices(source)
    graph: Record = next(
        fn["computation"]
        for fn in detached["optimization"]["functions"]
        if fn["symbol"].endswith(".Head.forward")
    )
    (call,) = graph["calls"]
    terms: dict[int, Record] = {node["id"]: node for node in graph["steps"]}
    first, second = (terms[identity] for identity in call["steps"])
    (state,) = graph["states"]
    assert state["role"] == "weight" and state["implicit"]
    assert first["inputs"] == [*call["inputs"], state["id"]]
    assert second["inputs"][0] == first["id"]
    assert second["observations"]["approximate"] == "tanh"
    assert first["origin"] == second["origin"] == call["origin"]

    # IDs, call boundaries and parameter names differ. The tensor computation
    # on the optimized path reads one activation and one weight in every case.
    costs: list[tuple[float, float, float]] = []
    for report in (detached, from_spec(spec, **opts), from_trace(trace, **opts)):
        fused: list[Record] = [
            variant
            for choice in _choices(report)
            for variant in choice["alternatives"]
            if variant["name"] == "fuse"
        ]
        assert fused, report["program"]["attributes"]
        (launch,) = fused[0]["launches"]
        assert len(launch["inputs"]) == 2
        cost: Record = fused[0]["cost"]
        costs.append((cost["work"], cost["bytes"], cost["launches"]))
    assert len(set(costs)) == 1
    assert costs[0][0] >= 2 * 3 * 11 * 23 * 41


@pytest.mark.parametrize("shape", [(33, 23), (3, 11, 23)])
def test_real_dispatch_preserves_activation_and_bias_in_the_saved_plan(
    shape: tuple[int, ...],
) -> None:
    torch: Any = pytest.importorskip("torch")
    from proofline.graph.autodiff_bounds import trace_torch_module
    from proofline.graph.trace import CompleteTrace, TraceResult

    # Real PyTorch dispatch lowers biased Linear to addmm and can restore
    # the leading dimensions with a view. An aten.linear fixture skips both.
    for mode in ("none", "tanh"):
        model: Any = torch.nn.Sequential(
            torch.nn.Linear(23, 41), torch.nn.GELU(approximate=mode)
        )
        observed: TraceResult = trace_torch_module(model.eval(), shape)
        assert isinstance(observed, CompleteTrace)
        options: Record = {
            "stage": "optimize",
            "semantics": "numerical",
            "inference": True,
        }
        report: Record = from_trace(observed, **options)
        saved: Record = from_ir(json.loads(json.dumps(from_trace(observed))), **options)
        fn: Record = saved["program"]["functions"][0]
        activation: Record = next(t for t in fn["terms"] if t["op"] == "gelu")
        assert activation["attributes"]["trace.approximate"] == mode
        assert _choices(saved) == _choices(report)
        assert any(
            launch["root"] == activation["id"] and len(launch["inputs"]) == 3
            for cut in _choices(saved)
            for variant in cut["alternatives"]
            for launch in variant["launches"]
        )


def test_session_relocates_calls_without_losing_or_duplicating_choices(
    tmp_path: Path,
) -> None:
    path: Path = tmp_path / "body.py"
    (tmp_path / "base.py").write_text(
        """from torch import nn
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.slots = nn.ModuleList([nn.Linear(23, 41), nn.Linear(23, 41)])
""",
        encoding="utf-8",
    )
    prefix: str = """from base import Base
from torch.nn import functional as F

class Twin(Base):
    def forward(self, left, right):
"""
    session: SourceSession = SourceSession()
    options: Record = {
        "entry": "Twin",
        "stage": "optimize",
        "semantics": "numerical",
        "inputs": {"left": [3, 11, 23], "right": [3, 11, 23]},
        "inference": True,
    }
    path.write_text(
        prefix
        + "        return F.relu(self.slots[0](left)), F.relu(self.slots[1](right))\n",
        encoding="utf-8",
    )
    nested: Record = compile_files(tmp_path, session=session, **options)
    original: set[str] = _bindings(nested)
    assert len(original) == 2
    (tmp_path / "a.py").write_text("# Move the file index.\n", encoding="utf-8")
    path.write_text(
        prefix
        + """        # Keep the local reads separate from the two input calls.
        隐 = self.slots[0](left)
        a = F.relu(隐)
        b = self.slots[1](right)
        return a, F.relu(b)
""",
        encoding="utf-8",
    )
    named: Record = compile_files(tmp_path, session=session, **options)
    assert named == compile_files(tmp_path, **options)
    assert _bindings(named) == original
    assert _choices(named) == _choices(nested)
    for site in named["deployment"]["device_regions"]:
        assert named["files"][site["location"]["file"]]["path"] == path.name
    warm: Record = compile_files(tmp_path, session=session, **options)
    assert warm == named and session.stats["reused_linkage"]
    # A framework-only publication reuses the same physical identities.
    # Switching back must retire any stale disabled placements in the session.
    library: Record = compile_files(
        tmp_path, session=session, backend="torch", **options
    )
    assert _bindings(library) == set()
    assert {row["id"] for row in _choices(library)} == original
    assert {row["status"] for row in library["deployment"]["placements"]} == {
        "disabled"
    }
    assert _bindings(compile_files(tmp_path, session=session, **options)) == original
    assert session.stats["reused_linkage"]


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_cpu_build_worker_can_ship_targetless_and_cross_compiled_edits(
    tmp_path: Path,
) -> None:
    checkout: Path = tmp_path / "original"
    checkout.mkdir()
    (checkout / "model.py").write_text(
        """import torch
class Gate(torch.nn.Module):
    def forward(self, x, scale):
        features = torch.relu(x * scale + x)
        rows = len(features)
        return features, 2 * rows + 1
""",
        encoding="utf-8",
    )
    # -S bypasses site packages and editable-install hooks. Supply only the
    # source package, the native extension and Python 3.10's TOML reader.
    command: list[str] = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        "-c",
        """
import sys
sys.path.insert(0, sys.argv[1])
import proofline
proofline.__path__.append(sys.argv[2])
if sys.version_info < (3, 11):
    sys.path.append(sys.argv[3])
sys.modules.update(dict.fromkeys(("torch", "triton", "cuda")))
from proofline.cli import main
main(sys.argv[4:])
""",
        str(Path(proofline.__file__).resolve().parents[1]),
        str(Path(proofline._native.__file__).resolve().parent),
    ]
    if sys.version_info < (3, 11):
        import tomli

        command.append(str(Path(tomli.__file__).resolve().parents[1]))
    else:
        command.append("")
    for target, flags in (
        ("portable", []),
        (
            "triton",
            [
                "--input",
                "x=7,23:fp32",
                "--input",
                "scale=7,23:fp32",
                "--backend",
                "triton",
                "--gpu",
                "h100",
            ],
        ),
    ):
        exported: Path = tmp_path / target
        patch: Path = tmp_path / f"{target}.patch"
        output: bytes = subprocess.check_output(
            [
                *command,
                "source",
                "optimize",
                str(checkout),
                "--entry",
                "Gate",
                *flags,
                "--emit-source",
                str(exported),
                "--emit-patch",
                str(patch),
                "--json",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        report: Record = json.loads(output)
        assert _bindings(report)
        # Both formulas contain a multiply and an add. Only the activation
        # computes tensors, even before a caller supplies a shape contract.
        fn: Record = report["optimization"]["functions"][0]
        result: Record = next(
            i for b in fn["blocks"] for i in b["instructions"] if i["op"] == "tuple"
        )
        assert {cut["root"] for cut in _choices(report)} == {result["inputs"][0]}
        patched: Path = shutil.copytree(checkout, tmp_path / f"applied-{target}")
        subprocess.run(
            ["git", "apply", "--no-index", str(patch)],
            cwd=patched,
            check=True,
            env={**os.environ, "GIT_CEILING_DIRECTORIES": str(patched.parent)},
        )
        assert {file.name: file.read_bytes() for file in patched.iterdir()} == {
            file.name: file.read_bytes() for file in exported.iterdir()
        }
