"""Execution placement, structural planning and observed prices are independent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

Report = dict[str, Any]


def _compile(
    folder: Path,
    *,
    devices: tuple[str, str] = ("", ""),
    expression: str = "torch.relu(x + y)",
    **options: Any,
) -> Report:
    source: Path = folder / "layer.py"
    source.write_text(
        "import torch\n"
        "class Layer(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        f"        return {expression}\n",
        encoding="utf-8",
    )
    inputs: Report = {
        key: {"shape": [32, 64], "dtype": "fp32", "device": device}
        for key, device in zip(("x", "y"), devices, strict=True)
    }
    return compile_files(
        source,
        project_root=folder,
        stage="optimize",
        entry="Layer",
        inputs=inputs,
        **options,
    )


def _cut(report: Report) -> Report:
    return next(
        row for row in report["deployment"]["decisions"] if row["rule"] == "gpu_fusion"
    )


def test_offline_default_compares_real_traffic_without_inventing_time(
    tmp_path: Path,
) -> None:
    report: Report = _compile(tmp_path)
    physical: Report = report["optimization"]["functions"][0]["gpu_choices"][0]
    decision: Report = physical["decision"]
    assert decision["selected"] == "fuse"
    source: Report = _cut(report)
    assert source["selected"] == "triton.fuse"
    for record in (decision, source):
        baseline, replacement = record["alternatives"]
        assert baseline["score_us"] is replacement["score_us"] is None
        assert record["latency_saving_us"] is None
        assert baseline["cost"]["launches"] == 2
        assert replacement["cost"]["launches"] == 1
        assert replacement["cost"]["bytes"] < baseline["cost"]["bytes"]
        assert replacement["structural_gain"] > 0
        assert "structural" in record["reason"]
    assert len(report["deployment"]["device_regions"]) == 1


@pytest.mark.parametrize(
    ("profile", "chosen"),
    [
        ({"choices": {"gpu_fusion": "original"}}, "original"),
        ({"choices": {"gpu_fusion": "triton.fuse"}}, "triton.fuse"),
        (
            {"measurements": {"gpu_fusion": {"original": 2, "triton.fuse": 3}}},
            "original",
        ),
        (
            {"measurements": {"gpu_fusion": {"original": 4, "triton.fuse": 3}}},
            "triton.fuse",
        ),
    ],
)
def test_measurements_and_pins_need_no_vendor(
    tmp_path: Path, profile: Report, chosen: str
) -> None:
    report: Report = _compile(tmp_path, profile=profile)
    cut: Report = _cut(report)
    assert cut["selected"] == chosen
    assert cut["requested"] == ("choices" in profile)
    assert bool(report["deployment"]["device_regions"]) == (chosen != "original")


@pytest.mark.parametrize(
    ("options", "device", "policy"),
    [
        ({}, "cpu:0", "non_cuda_placement"),
        ({}, "xpu:1", "non_cuda_placement"),
        ({"profile": {"device_type": "mps"}}, "", "non_cuda_placement"),
        ({"profile": {"vendor": "amd"}}, "", "unsupported_vendor"),
        ({"training": True}, "", "training"),
        ({"backend": "torch"}, "cuda:0", "framework"),
        ({"backend": "inductor"}, "", "framework"),
        ({"dispatch": "static"}, "", "static_requires_target"),
        ({"dispatch": "static", "backend": "triton"}, "", "direct"),
        ({"dispatch": "static"}, "cuda:1", "direct"),
        ({"dispatch": "adaptive"}, "", "portable"),
        ({"profile": {"vendor": "generic"}}, "", "portable"),
    ],
)
def test_placement_constrains_realization_not_graph_planning(
    tmp_path: Path, options: Report, device: str, policy: str
) -> None:
    report: Report = _compile(tmp_path, devices=(device, device), **options)
    assert report["optimization"]["functions"][0]["gpu_choices"]
    deployment: Report = report["deployment"]
    assert deployment["target"]["device_policy"] == policy
    assert bool(deployment["device_regions"]) == (policy in ("direct", "portable"))


def test_mixed_placement_keeps_cuda_work_and_ordinary_host_work(
    tmp_path: Path,
) -> None:
    report: Report = _compile(
        tmp_path,
        devices=("cpu", "cuda:0"),
        expression="torch.relu(x + x), torch.relu(y + y)",
    )
    deployment: Report = report["deployment"]
    assert deployment["target"]["placement"] == "mixed"
    assert len(deployment["device_regions"]) == 1
    assert deployment["device_regions"][0]["inputs"] == ["y"]


def test_cpu_input_can_feed_an_explicit_device_region(tmp_path: Path) -> None:
    report: Report = _compile(
        tmp_path,
        devices=("cpu", "cpu"),
        expression="torch.relu(x.cuda() + y.cuda())",
    )
    deployment: Report = report["deployment"]
    assert deployment["target"]["placement"] == "mixed"
    assert len(deployment["device_regions"]) == 1


def test_explicit_cpu_still_optimizes_with_the_tensor_library(tmp_path: Path) -> None:
    report: Report = _compile(
        tmp_path,
        devices=("cpu", "cpu"),
        expression="x * x.sigmoid() + y",
        semantics="numerical",
    )
    deployment: Report = report["deployment"]
    assert deployment["target"]["placement"] == "cpu"
    assert not deployment["device_regions"]
    assert not deployment["replay_entries"]
    assert any(row["selected"] == "torch.silu" for row in deployment["decisions"])


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "torch.rms_norm"),
        ({"backend": "triton"}, "triton.rms_norm"),
        ({"profile": {"choices": {"rms_norm": "triton.rms_norm"}}}, "triton.rms_norm"),
        (
            {
                "profile": {
                    "measurements": {
                        "rms_norm": {
                            "original": 10,
                            "torch.rms_norm": 3,
                            "triton.rms_norm": 3,
                        }
                    }
                }
            },
            "torch.rms_norm",
        ),
        (
            {
                "profile": {
                    "measurements": {
                        "rms_norm": {
                            "original": 10,
                            "torch.rms_norm": 4,
                            "triton.rms_norm": 3,
                        }
                    }
                }
            },
            "triton.rms_norm",
        ),
    ],
)
def test_complete_library_call_precedes_equivalent_untimed_kernel(
    tmp_path: Path, options: Report, expected: str
) -> None:
    report: Report = _compile(
        tmp_path,
        expression="x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5)",
        semantics="numerical",
        **options,
    )
    deployment: Report = report["deployment"]
    row: Report = next(d for d in deployment["decisions"] if d["rule"] == "rms_norm")
    assert row["selected"] == expected
    assert row["choice_ids"]
    if expected == "torch.rms_norm":
        assert not deployment["device_regions"]
    else:
        assert len(deployment["device_regions"]) == 1


def test_internal_arithmetic_follows_the_cast_not_the_entry_input(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "cast.py"
    source.write_text(
        """import torch

class Cast(torch.nn.Module):
    def forward(self, x, y):
        x = x.half()
        y = y.half()
        return torch.relu(x + y)
""",
        encoding="utf-8",
    )
    inputs: Report = {
        key: {"shape": [32, 64], "dtype": "fp32", "device": "cuda:0"}
        for key in ("x", "y")
    }

    def execute(**options: Any) -> Report:
        return compile_files(
            source, stage="optimize", entry="Cast", inputs=inputs, **options
        )

    derived: Report = execute()
    physical: Report = derived["optimization"]["functions"][0]["gpu_choices"][0]
    assert derived["deployment"]["target"]["dtype"] == "fp32"
    assert physical["alternatives"][0]["launches"][0]["dtype"] == "fp16"
    assert physical["alternatives"][0]["cost"]["bytes"] == 3 * 32 * 64 * 2
    assert _cut(derived)["selected"] == "triton.fuse"
    locked: Report = execute(dtype="fp32")
    assert not locked["deployment"]["device_regions"]
    assert execute(dtype="fp16")["deployment"]["device_regions"]


@pytest.mark.parametrize(
    ("profile", "expected"),
    [
        ({"choices": {"gpu_fanout": "original"}}, ()),
        ({"choices": {"gpu_fusion": "original"}}, ()),
        ({"choices": {"gpu_fusion": "triton.fuse"}}, ("triton.fuse",)),
        (
            {"measurements": {"gpu_fanout": {"original": 2, "triton.recompute": 4}}},
            (),
        ),
        (
            {"measurements": {"gpu_fanout": {"original": 6, "triton.recompute": 4}}},
            ("triton.recompute",),
        ),
    ],
)
def test_joint_offers_preserve_the_chosen_profile_boundary(
    tmp_path: Path, profile: Report, expected: tuple[str, ...]
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """import torch

class Shared(torch.nn.Module):
    def forward(self, x, y):
        state = torch.relu(x + y)
        return torch.softmax(state, dim=-1), torch.sigmoid(state)
""",
        encoding="utf-8",
    )
    report: Report = compile_files(
        source,
        stage="optimize",
        entry="Shared",
        inputs={"x": [32, 64], "y": [32, 64]},
        semantics="numerical",
        profile=profile,
        cuda_graphs=False,
    )
    decisions: list[Report] = report["deployment"]["decisions"]
    # Both bindings stay inspectable, including the one competing with
    # a pinned reference that has no text edit of its own.
    assert {"gpu_fanout", "gpu_fusion"} <= {row["rule"] for row in decisions}
    assert (
        tuple(row["selected"] for row in decisions if row["selected"] != "original")
        == expected
    )
