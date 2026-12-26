"""Replay stages literal index data without changing observable gathers."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

_MODEL: str = """from torch import nn

class Bands(nn.Module):
    def forward(self, x):
        bands = x.sin().cos().tanh().transpose(1, 2)
        edge = bands[:, [-1], :]
        interleaved = bands[:, [2, 0, 2], :]
        return edge, interleaved
"""


def _publish(tmp_path: Path) -> tuple[Path, Path]:
    project: Path = tmp_path / "source"
    project.mkdir()
    model: Path = project / "bands.py"
    model.write_text(_MODEL)
    target: Path = tmp_path / "published"
    report: dict[str, Any] = compile_files(
        model,
        project_root=project,
        stage="optimize",
        entry="Bands",
        backend="torch",
        inference=True,
        emit_source=target,
    )
    assert report["deployment"]["replay_entries"] == ["bands.Bands.forward"]
    return model, target / model.name


def test_staged_constants_are_replay_local_but_results_remain_owned(
    tmp_path: Path,
) -> None:
    torch: Any = pytest.importorskip("torch")
    reference, optimized = _publish(tmp_path)
    before: Any = runpy.run_path(str(reference))["Bands"]().eval()
    after: Any = runpy.run_path(str(optimized))["Bands"]().eval()
    x: Any = torch.randn(4, 5, 6, requires_grad=True)
    original: tuple[Any, Any] = before(x)
    results: tuple[Any, Any] = after(x)
    for expected, result in zip(original, results, strict=True):
        torch.testing.assert_close(result, expected, check_stride=True)
        assert result.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    old: Any = torch.autograd.grad(sum(item.sum() for item in original), x)[0]
    new: Any = torch.autograd.grad(sum(item.sum() for item in results), x)[0]
    torch.testing.assert_close(old, new)
    assert not after.state_dict()


@pytest.mark.parametrize("outer", ["[1, 1]", "[1, 0]"])
def test_nested_gathers_preserve_axis_order_and_duplicate_operations(
    tmp_path: Path, outer: str
) -> None:
    torch: Any = pytest.importorskip("torch")
    path: Path = tmp_path / "source" / "items.py"
    path.parent.mkdir()
    path.write_text(
        f"""from torch import nn
class Apply(nn.Module):
    def forward(self, x):
        return x.sin().relu().tanh()[:, [1, 0], :][:, {outer}, :]
"""
    )
    export: Path = tmp_path / "export"
    report: dict[str, Any] = compile_files(
        path,
        project_root=path.parent,
        stage="optimize",
        backend="torch",
        inference=True,
        emit_source=export,
    )
    assert report["deployment"]["replay_entries"] == ["items.Apply.forward"]
    before: Any = runpy.run_path(str(path))["Apply"]().eval()
    after: Any = runpy.run_path(str(export / path.name))["Apply"]().eval()
    x: Any = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) / 32
    with torch.inference_mode():
        torch.testing.assert_close(after(x), before(x), check_stride=True)


def test_actual_capture_uses_device_indices_across_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch: Any = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not torch.version.cuda:
        pytest.skip("CUDA graph recording")
    reference, optimized = _publish(tmp_path)
    before: Any = runpy.run_path(str(reference))["Bands"]().eval()
    after: Any = runpy.run_path(str(optimized))["Bands"]().eval()
    launches: list[int] = []
    replay: Any = torch.cuda.CUDAGraph.replay

    def observe(graph: Any) -> None:
        launches.append(id(graph))
        replay(graph)

    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", observe)
    with torch.inference_mode():
        for _ in range(5):
            x: Any = torch.randn(4, 5, 6, device="cuda")
            for expected, result in zip(before(x), after(x), strict=True):
                torch.testing.assert_close(
                    result, expected, check_stride=True, rtol=0, atol=0
                )
    assert len(launches) == 4 and len(set(launches)) == 1


@pytest.mark.parametrize("mutate", [False, True])
def test_index_staging_follows_the_value_at_the_use(
    tmp_path: Path, mutate: bool
) -> None:
    source: Path = tmp_path / "indices.py"
    update: str = "ids[0] = 0" if mutate else "pass"
    source.write_text(f"""from torch import nn
class Bins(nn.Module):
    def forward(self, x):
        ids = [-1]
        {update}
        y = x.sin().relu().tanh()
        return y[:, ids, :]
""")
    report: dict[str, Any] = compile_files(
        source,
        stage="optimize",
        backend="torch",
        inference=True,
    )
    bindings: list[str] = [
        edit["replacement"]
        for edit in report["deployment"]["changes"]
        if edit["replacement"].startswith("_proofline_index(")
    ]
    assert len(bindings) == (0 if mutate else 1)
