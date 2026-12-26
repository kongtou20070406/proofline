"""Reprice one revision, then edit its declarations and reattach locations."""

from __future__ import annotations

import ast
import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

import proofline.source as frontend
from proofline.source import SourceSession, compile_files

_PROJECT: Path = Path(__file__).parents[2] / "examples" / "source_ir"


def test_reprice_without_reimport_and_publish_original_preimage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Path = tmp_path / "source_ir"
    shutil.copytree(_PROJECT, source)
    model: Path = source / "model.py"
    model.write_bytes(
        b"# coding: latin-1\r\n# caf\xe9\r\n"
        + model.read_bytes().replace(b"\n", b"\r\n")
    )
    opts: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Projection",
        "inputs": {"x": [8, 16]},
        "backend": "torch",
        "semantics": "algebraic",
    }
    session: SourceSession = SourceSession()
    initial: dict[str, Any] = compile_files(source, session=session, **opts)
    assert session.stats["parsed_files"] == 4
    assert not session.reused_query
    initial["classes"].clear()
    initial["linkage"]["functions"].clear()
    opts["objective"] = "memory"
    patch: Path = tmp_path / "compact.patch"
    opts.update(emit_source=tmp_path / "copy", emit_patch=patch)
    with monkeypatch.context() as m:
        m.setattr(ast, "parse", lambda *a, **k: pytest.fail("warm query parsed Python"))
        warm: dict[str, Any] = compile_files(source, session=session, **opts)
        assert not session.reused_query and session.stats["reused_linkage"]
        first: bytes = patch.read_bytes()
        assert first and b"\r\n" in first
        assert compile_files(source, session=session, **opts) == warm
        assert session.reused_query
        assert patch.read_bytes() == first
    assert session.stats == {
        "parsed_files": 0,
        "reused_files": 4,
        "reused_image": True,
        "reused_linkage": True,
    }
    assert warm == compile_files(source, **opts)
    assert first == patch.read_bytes()
    assert b"# caf\xe9\r\n" in (tmp_path / "copy" / "model.py").read_bytes()
    warm["deployment"].clear()
    warm["optimization"]["functions"].clear()
    opts.update(emit_source=tmp_path / "other", emit_patch=tmp_path / "other.patch")
    other: dict[str, Any] = compile_files(source, session=session, **opts)
    assert session.reused_query
    assert (tmp_path / "other.patch").read_bytes() == first
    assert (tmp_path / "other" / "model.py").read_bytes() == (
        tmp_path / "copy" / "model.py"
    ).read_bytes()
    assert other == compile_files(source, **opts)
    opts["inputs"] = {"x": [128, 16]}
    assert compile_files(source, session=session, **opts) == compile_files(
        source, **opts
    )
    assert session.stats["reused_image"] and not session.stats["reused_linkage"]
    assert not session.reused_query
    for batch in (8, 128, 8):
        opts["inputs"] = {"x": [batch, 16]}
        assert compile_files(source, session=session, **opts) == compile_files(
            source, **opts
        )
        assert session.reused_query and session.stats["reused_linkage"]
    session.clear()
    assert not any(session.stats.values())
    assert not session.reused_query
    compile_files(source, session=session, **opts)
    assert session.stats["parsed_files"] == 4


def test_repricing_and_failed_projections_preserve_comparison_pair() -> None:
    session: SourceSession = SourceSession()
    measurements: dict[str, Any] = {"original": {"us": 10}, "tuned": {"us": 6}}
    options: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Projection",
        "inputs": {"x": [8, 16]},
        "gpu": "h100",
        "profile": {"programs": measurements},
    }

    def query(reused: bool) -> dict[str, Any]:
        actual: dict[str, Any] = compile_files(_PROJECT, session=session, **options)
        assert session.reused_query is reused
        assert actual == compile_files(_PROJECT, **options)
        return actual

    fast: dict[str, Any] = query(False)
    measurements["tuned"]["us"] = 20
    assert query(False) != fast
    assert session.stats["reused_linkage"]
    # A bad recipe reaches native selection after linking. Neither cached
    # alternative may lose its image or its common workload on failure.
    with pytest.raises(ValueError, match="original program observation"):
        compile_files(
            _PROJECT,
            session=session,
            **{**options, "profile": {"programs": {"tuned": {"us": 6}}}},
        )
    for us in (6, 20, 6):
        measurements["tuned"]["us"] = us
        assert (query(True) == fast) is (us == 6)
    options["gpu"] = "a100"
    query(False)
    options["gpu"] = "h100"
    assert query(True) == fast
    measurements["tuned"]["us"] = 20
    query(False)  # The least recently used comparison was evicted.


def test_parser_and_overlapping_calls_own_their_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session: SourceSession = SourceSession()
    path: Path = tmp_path / "model.py"
    path.write_text("from torch.nn import Module\nclass Model(Module): pass\n")
    original: dict[str, Any] = compile_files(path, session=session)
    parse: Callable[..., tuple[str, ast.Module, str, bytes]] = frontend._parse
    overlap: Barrier = Barrier(2, timeout=15)

    def changed(file: Path, data: bytes) -> tuple[str, ast.Module, str, bytes]:
        overlap.wait()
        text, tree, encoding, _ = parse(file, data.replace(b"Model", b"Other"))
        return text, tree, encoding, data

    with monkeypatch.context() as m, ThreadPoolExecutor(max_workers=2) as pool:
        m.setattr(frontend, "_parse", changed)
        pending = [pool.submit(compile_files, path, session=session) for _ in range(2)]
        left, right = (job.result() for job in pending)
        assert left["classes"][0]["symbol"] == "model.Other"
        assert left == right
        left["classes"].clear()
        assert right["classes"]
    assert compile_files(path, session=session) == original
    assert not session.reused_query and session.stats["parsed_files"] == 1


def test_same_size_edit_rebuilds_dependents_and_moves_locations(tmp_path: Path) -> None:
    session: SourceSession = SourceSession()
    source: Path = tmp_path / "source"
    source.mkdir()
    base: Path = source / "base.py"
    base.write_text("from torch.nn import Module\nclass Base(Module): pass\n")
    (source / "child.py").write_text(
        "from base import Base\nclass Child(Base):\n    def forward(self, x): return x\n"
    )

    def query(**options: Any) -> dict[str, Any]:
        fresh: dict[str, Any] = compile_files(source, **options)
        assert fresh == compile_files(source, session=session, **options)
        return fresh

    first: dict[str, Any] = query()
    assert first["classes"][-1]["symbol"] == "child.Child"
    earlier: Path = source / "a.py"
    earlier.write_text("# shifts file IDs\n")
    moved: dict[str, Any] = query()
    assert session.stats["parsed_files"] == 1
    assert moved["classes"][-1]["location"]["file"] == 2
    earlier.unlink()
    assert query() == first
    assert session.stats["parsed_files"] == 0
    stat: os.stat_result = base.stat()
    original: bytes = base.read_bytes()
    base.write_bytes(original.replace(b"(Module)", b"(object)"))
    os.utime(base, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert query()["classes"] == []
    assert session.stats["parsed_files"] == session.stats["reused_files"] == 1
    assert not session.stats["reused_image"]
    base.write_bytes(original)
    assert query() == first
    base.write_bytes(b"class Incomplete(")
    with pytest.raises(SyntaxError):
        compile_files(source, session=session)
    base.write_bytes(original)
    assert query() == first
    assert session.stats["reused_image"]
    query(root=tmp_path)
    assert session.stats["reused_files"] == 2 and not session.stats["reused_image"]
    query(library=True)
    query(stage="index")
    query(stage="extract")
    assert session.stats["reused_files"] == 2
    assert query() == first


def test_nested_query_can_use_the_same_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session: SourceSession = SourceSession()
    other: Path = tmp_path / "other.py"
    other.write_text("from torch.nn import Module\nclass Other(Module): pass\n")
    parse: Callable[..., ast.AST] = ast.parse
    original: dict[str, Any] = compile_files(_PROJECT)
    nested: dict[str, Any] = compile_files(other)

    def parse_and_reenter(*args: Any, **kwargs: Any) -> ast.AST:
        monkeypatch.setattr(ast, "parse", parse)
        assert compile_files(other, session=session) == nested
        return parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", parse_and_reenter)
    assert compile_files(_PROJECT, session=session) == original
    assert compile_files(other, session=session) == nested
    assert session.stats["reused_image"]
