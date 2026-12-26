"""Choose a measured complete program, then regenerate its exact local recipe."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from proofline.cli import main
from proofline.source import compile_files, from_ir

Doc = dict[str, Any]
_SOURCE: str = """from torch import nn
class Layer(nn.Module):
    def forward(self, x, u, d):
        return (x @ u) @ d
"""
_OPTS: Doc = {
    "stage": "optimize",
    "entry": "Layer",
    "semantics": "algebraic",
    "backend": "torch",
    "inputs": {"x": [8, 16], "u": [16, 256], "d": [256, 16]},
}


def test_original_recipe_explains_every_unpublished_cut(tmp_path: Path) -> None:
    path: Path = tmp_path / "branch.py"
    original: str = """import torch
class Branch(torch.nn.Module):
    def forward(self, x, y):
        return torch.relu(x + y)
"""
    path.write_text(original, encoding="utf-8")
    profile: Doc = {
        "programs": {
            "original": {"us": 5.0},
            "alternative": {
                "us": 7.0,
                "recipe": {"choices": {"gpu_fusion": "triton.fuse"}},
            },
        }
    }
    output: Path = tmp_path / "selected"
    report: Doc = compile_files(
        path,
        entry="Branch",
        inputs={"x": [7, 37], "y": [7, 37]},
        stage="optimize",
        profile=profile,
        project_root=tmp_path,
        emit_source=output,
    )
    (choice,) = report["optimization"]["functions"][0]["gpu_choices"]
    deployment: Doc = report["deployment"]
    (placement,) = deployment["placements"]
    assert placement["choice_id"] == choice["id"]
    assert placement["status"] == "disabled"
    assert "original" in placement["reason"]
    assert deployment["program"]["selected"] == "original"
    assert deployment["device_regions"] == []
    assert deployment["changes"] == []
    assert (output / path.name).read_text(encoding="utf-8") == original


def test_application_budget_selects_the_whole_artifact_not_a_mixture(
    tmp_path: Path,
) -> None:
    root: Path = tmp_path / "src"
    root.mkdir()
    module: Path = root / "net.py"
    module.write_text(_SOURCE, encoding="utf-8")
    (root / "assets.bin").write_bytes(b"weights")
    patch: Path = tmp_path / "expected.patch"
    compact: Doc = compile_files(root, **_OPTS, objective="memory", emit_patch=patch)
    assert b"x @ (u @ d)" in patch.read_bytes()
    # Application measurements include the private and common live tensors.
    # The complete program budget must never leak into a recipe's local query.
    profile: Doc = {
        "dispatch_us": 15.0,
        "programs": {
            "compact": {
                "us": 19.0,
                "peak_bytes": 4096,
                "recipe": {"memory_budget": "1KiB"},
            },
            "original": {"us": 12.0, "peak_bytes": 11264},
        },
    }
    for budget, selected, fits in [
        (4096, "compact", True),
        (16384, "original", True),
        (1, "compact", False),
    ]:
        emitted: Path = tmp_path / f"{budget}.patch"
        output: Path = tmp_path / f"program-{budget}"
        replay: Doc = from_ir(
            compact,
            project_root=root,
            **_OPTS,
            profile=profile,
            memory_budget=budget,
            emit_source=output,
            emit_patch=emitted,
        )
        plan: Doc = replay["deployment"]
        metric: Doc = plan["program"]
        assert metric["selected"] == selected and metric["feasible"] == fits
        assert metric["target"]["memory_budget"] == budget
        assert all(row["pareto"] for row in metric["alternatives"])
        assert (output / "assets.bin").read_bytes() == b"weights"
        if selected == "original":
            assert metric["score_us"] == 12 and plan["changes"] == []
            assert emitted.read_bytes() == b""
            assert (output / module.name).read_text() == _SOURCE
        else:
            assert metric["peak_saving_bytes"] == 7168
            assert metric["latency_saving_us"] == -7
            assert metric["score_us"] == 19
            assert plan["target"]["memory_budget"] == 1024
            assert plan["memory"]["feasible"]
            assert emitted.read_bytes() == patch.read_bytes()
    assert module.read_text(encoding="utf-8") == _SOURCE
    # The same decision can be inspected with only the saved program.
    only_ir: Doc = from_ir(compact, **_OPTS, profile=profile, objective="memory")
    assert only_ir["optimization"]["program"]["selected"] == "compact"


def test_whole_program_chooses_by_observations_and_replays_pins(tmp_path: Path) -> None:
    project: Path = tmp_path / "src"
    project.mkdir()
    path: Path = project / "net.py"
    path.write_text(_SOURCE, encoding="utf-8")
    selected: Doc = compile_files(project, **_OPTS, objective="memory")
    site: str = selected["optimization"]["functions"][0]["decisions"][0]["site"]
    programs: Doc = {"original": {"us": 30, "peak_bytes": 65536}}
    profile: Doc = {"programs": programs}
    unchanged: Doc = compile_files(project, **_OPTS, profile=profile)
    assert unchanged["deployment"]["program"]["score_us"] == 30
    assert not unchanged["deployment"]["changes"]
    programs["observed"] = {
        "us": 20,
        "peak_bytes": 8192,
        "recipe": {"choices": {site: "reassociate"}},
    }
    document: Path = tmp_path / "profile.json"
    document.write_text(json.dumps(profile), encoding="utf-8")
    artifact: Path = tmp_path / "measured.patch"
    report: Path = tmp_path / "report.json"
    main(
        [
            "source",
            "optimize",
            str(project),
            "--entry",
            "Layer",
            "--semantics",
            "algebraic",
            "--input",
            "x=8,16",
            "--input",
            "u=16,256",
            "--input",
            "d=256,16",
            "--profile",
            str(document),
            "--emit-patch",
            str(artifact),
            "-o",
            str(report),
        ]
    )
    result: Doc = json.loads(report.read_text(encoding="utf-8"))
    decision: Doc = result["deployment"]["program"]
    assert decision["selected"] == "observed"
    assert decision["alternatives"][1]["recipe"]["choices"] == {site: "reassociate"}
    assert result["optimization"]["functions"][0]["decisions"][0]["requested"]
    assert b"x @ (u @ d)" in artifact.read_bytes()

    # A memory-only study represents elapsed time as unknown, even when
    # the caller's device profile contains a numerical throughput rate.
    for row in programs.values():
        del row["us"]
    small: Doc = compile_files(project, **_OPTS, profile=profile, objective="memory")
    metric: Doc = small["deployment"]["program"]
    assert metric["selected"] == "observed"
    assert metric["score_us"] is None
