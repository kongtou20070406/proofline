"""Use separately compiled Python bodies after removing the author's sources."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.source import compile_files, from_ir


def test_link_library_and_model_after_checkout_is_gone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package: Path = tmp_path / "source_ir"
    shutil.copytree(Path(__file__).parents[2] / "examples/source_ir", package)
    model: Path = tmp_path / "network.json"
    library: Path = tmp_path / "helpers.json"
    main(
        [
            "source",
            "compile",
            str(package / "model.py"),
            str(package / "layers.py"),
            "-o",
            str(model),
        ]
    )
    main(
        ["source", "compile", str(package / "ops.py"), "--library", "-o", str(library)]
    )
    shutil.rmtree(package)
    main(
        [
            "source",
            "optimize",
            "--from",
            "ir",
            str(library),
            str(model),
            "--entry",
            "Projection",
            "--input",
            "x=256,16:fp32",
            "--semantics",
            "algebraic",
            "--json",
        ]
    )
    doc: dict[str, Any] = json.loads(capsys.readouterr().out)
    bodies: dict[str, Any] = {fn["symbol"]: fn for fn in doc["program"]["functions"]}
    caller: str = "source_ir.model.Projection.forward"
    helper: str = "source_ir.ops.project"
    assert bodies[caller]["location"]["file"] != bodies[helper]["location"]["file"]
    for symbol in (caller, helper):
        body: dict[str, Any] = bodies[symbol]
        loc: dict[str, Any] = body["location"]
        assert doc["files"][loc["file"]]["path"] == loc["path"]
        assert loc["path"].endswith(symbol.split(".")[1] + ".py")
    assert bodies[helper]["attributes"]["python.source"].endswith("return x @ weight")
    call: dict[str, Any] = doc["linkage"]["calls"][0]
    assert call["caller"] == caller and call["target"] == helper
    transformed: dict[str, Any] = next(
        f for f in doc["optimization"]["functions"] if f["symbol"] == caller
    )
    assert transformed["inlines"][0]["call"] == call["site"]
    assert transformed["edits"][0]["replacement_work"] == 262144

    # The saved image retains equations and unedited bodies. A different
    # consumer can still run an exact symbolic analysis of the input program.
    study: dict[str, Any] = from_ir(
        doc, stage="analyze", entry=caller, inputs={"x": ["M", 16]}, bindings={"M": 8}
    )
    flops: dict[str, int] = {
        row["function"]: row["flops"]["value"]
        for row in study["analysis"]["sites"]
        if row["flops"]
    }
    assert flops == {helper: 65536, caller: 65536}


def test_separate_module_instance_and_constructor_binding(tmp_path: Path) -> None:
    base: Path = tmp_path / "base.py"
    base.write_text(
        """from torch import nn
class Child(nn.Module):
    def __init__(self, width=128):
        self.layer = nn.Linear(16, width)
    def forward(self, x):
        return self.layer(x)
""",
        encoding="utf-8",
    )
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from base import Child
from torch import nn
class Network(nn.Module):
    def __init__(self):
        self.child = Child(32)
    def forward(self, x):
        return self.child(x)
""",
        encoding="utf-8",
    )
    units: list[dict[str, Any]] = [compile_files([path]) for path in (base, model)]
    study: dict[str, Any] = from_ir(
        units, stage="analyze", entry="Network", inputs={"x": [2, 16]}
    )
    assert [
        row["flops"]["value"] for row in study["analysis"]["sites"] if row["flops"]
    ] == [2048]


def test_element_identity_across_syntax_and_signatures(tmp_path: Path) -> None:
    source: Path = tmp_path / "chain.py"
    source.write_text(
        """import torch as t
class Chain(t.nn.Module):
    def __init__(self):
        self.b = t.nn.Parameter(t.randn(16, 256, dtype=t.float, device='cpu'))
        self.c = t.nn.Parameter(t.randn(256, 16, dtype=t.float32, device='cpu'))
    def forward(self, x):
        return (x @ self.b) @ self.c
""",
        encoding="utf-8",
    )
    result: dict[str, Any] = compile_files(
        [source],
        stage="optimize",
        semantics="algebraic",
        inputs={"x": {"shape": [256, 16], "dtype": "fp32", "device": "cpu"}},
    )
    body: dict[str, Any] = result["optimization"]["functions"][0]
    assert body["edits"][0]["replacement_work"] == 262144
    # Host examples still describe a physical schedule for offline planning.
    # The published CPU program applies the algebraic edit directly.
    assert [row["mapping"] for row in body["blocks"][0]["launches"]] == [
        "matrix",
        "matrix",
    ]
    assert result["deployment"]["device_regions"] == []
