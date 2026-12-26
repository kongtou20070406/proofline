"""Export and execute one joint real/imaginary kernel per complex rotation."""

from __future__ import annotations

import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from proofline.source import (
    Backend,
    Dispatch,
    compile_files,
    from_ir,
    from_spec,
    from_trace,
)

_PAIR: str = """        qr, qi = q.float().reshape(q.shape[:-1] + (-1, 2)).unbind(-1)
        kr, ki = k.float().reshape(k.shape[:-1] + (-1, 2)).unbind(-1)
        qre = qr * cos - qi * sin
        qim = qr * sin + qi * cos
        kre = kr * cos - ki * sin
        kim = kr * sin + ki * cos
        qo = torch.stack([qre, qim], dim=-1).flatten(3)
        ko = torch.stack([kre, kim], dim=-1).flatten(3)
        return qo.type_as(q), ko.type_as(k)"""
_PREFILL: dict[str, list[int]] = {
    "q": [2, 128, 6, 32],
    "k": [2, 128, 3, 32],
    "cos": [1, 128, 1, 16],
    "sin": [1, 128, 1, 16],
}


def _export(
    root: Path,
    body: str,
    *,
    backend: Backend = "triton",
    shapes: dict[str, list[int]] | None = None,
    instrument_dispatch: bool = False,
    dispatch: Dispatch = "multiversion",
) -> list[dict[str, Any]]:
    source: Path = root / "source"
    source.mkdir()
    if shapes is None:
        shapes = {key: [1, 7, 1 if key in ("c", "s") else 3, 5] for key in "abcsuv"}
    (source / "model.py").write_text(
        "import torch\n"
        "class Block(torch.nn.Module):\n"
        f"    def forward(self, {', '.join(shapes)}):\n"
        f"{body}\n"
    )
    report: dict[str, Any] = compile_files(
        source,
        project_root=source,
        stage="optimize",
        entry="Block",
        inputs=shapes,
        inference=True,
        semantics="numerical",
        backend=backend,
        instrument_dispatch=instrument_dispatch,
        dispatch=dispatch,
        emit_source=root / "export",
    )["deployment"]
    return [row for row in report["decisions"] if row["rule"] == "gpu_rotary"]


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_direct_rotation_uses_the_same_axes_during_prefill_and_decode(
    tmp_path: Path, backend: Backend
) -> None:
    cuts: list[dict[str, Any]] = _export(
        tmp_path, _PAIR, backend=backend, shapes=_PREFILL, dispatch="static"
    )
    assert [cut["selected"] for cut in cuts] == [f"{backend}.rotary"] * 2
    output: Path = tmp_path / "export"
    helper: str = next(output.glob("_proofline_gpu_*.py")).read_text()
    assert helper.count("def _launch_") == 1
    assert "_layout(" not in helper and "_mapping(" not in helper
    assert "_lookup(" not in helper and "lru_cache" not in helper
    torch: Any = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("direct NVIDIA GPU launch required")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    else:
        pytest.importorskip("cuda.bindings.nvrtc")
    original: Any = runpy.run_path(str(tmp_path / "source" / "model.py"))[
        "Block"
    ]().eval()
    deployed: Any = runpy.run_path(str(output / "model.py"))["Block"]().eval()
    with torch.inference_mode():
        for tokens in (128, 1):
            # Reuse the same artifact with a different token count. Key and
            # query share a packed row stride but start at different offsets.
            packed: Any = torch.randn(2, tokens, 12, 32, device="cuda")
            phase: Any = torch.randn(1, tokens, 1, 16, device="cuda")
            args: tuple[Any, ...] = (
                packed[:, :, :6],
                packed[:, :, 6:9],
                phase.cos(),
                phase.sin(),
            )
            torch.testing.assert_close(deployed(*args), original(*args), rtol=0, atol=0)


@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_stories_rotation_wraps_frequencies_across_packed_qkv_batches(
    tmp_path: Path, backend: Backend
) -> None:
    pytest.importorskip("torch")
    if backend == "triton":
        pytest.importorskip("triton", minversion="3.3")
    cuts: list[dict[str, Any]] = _export(
        tmp_path,
        _PAIR,
        backend=backend,
        instrument_dispatch=True,
        shapes=_PREFILL,
    )
    assert [cut["selected"] for cut in cuts] == [f"{backend}.rotary"] * 2
    if backend == "cuda":
        sidecar: Path = next((tmp_path / "export").glob("_proofline_gpu_*.py"))
        assert sidecar.read_text().count("__global__") == 1
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
backend = sys.argv[3]
if backend == "cuda":
    sys.modules["triton"] = sys.modules["cuda.bindings"] = None
torch.set_num_threads(1)
torch.manual_seed(17)
reference = runpy.run_path(sys.argv[1])["Block"]().eval()
module = runpy.run_path(sys.argv[2])
layer = module["Block"]().eval()
runtime = module["_proofline_gpu"]
assert len([key for key in vars(runtime) if key.startswith("_launch_")]) == 1
with torch.inference_mode():
    for batch, steps, width in ((2, 128, 32), (2, 128, 32), (3, 13, 10)):
        # Q and K are separate views with different head counts, both
        # keeping the row stride of the entire packed QKV allocation.
        packed = torch.randn(batch, steps, 12, width)
        q, k = packed[:, :, :6], packed[:, :, 6:9]
        assert q.stride(1) == k.stride(1) == 12 * width
        assert k.storage_offset() == 6 * width
        angles = torch.randn(1, steps, 1, width // 2)
        args = q, k, angles.cos(), angles.sin()
        torch.testing.assert_close(layer(*args), reference(*args), rtol=0, atol=0)
        stats = runtime.proofline_dispatch_stats()
        assert len(stats) == 2, stats
        for row in stats.values():
            if backend == "triton":
                assert row["last"].startswith("triton_interpreter:"), stats
            else:
                assert row["last"] == "reference:device", stats
""",
            str(tmp_path / "source" / "model.py"),
            str(tmp_path / "export" / "model.py"),
            backend,
        ],
        env={
            **os.environ,
            "TRITON_INTERPRET": "1" if backend == "triton" else "0",
            "CUDA_VISIBLE_DEVICES": "",
        },
        check=True,
    )


def test_joint_rotations_share_one_entry_and_report_both_launches(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    cuts: list[dict[str, Any]] = _export(
        tmp_path,
        """        qr = a * c - b * s  # diagonal
        qi = a * s + b * c
        ki, kr = v * c + u * s, c * u - s * v
        return qr, qi, ki, kr""",
        instrument_dispatch=True,
    )
    assert [cut["selected"] for cut in cuts] == ["triton.rotary"] * 2
    for cut in cuts:
        original, fused = [variant["cost"] for variant in cut["alternatives"]]
        assert original["work"] == fused["work"] == 6 * 105
        assert (original["launches"], fused["launches"]) == (6, 1)
        assert (original["peak_bytes"], fused["peak_bytes"]) == (2 * 105 * 4, 0)
        assert fused["bytes"] == (4 * 105 + 2 * 35) * 4
    directory: Path = tmp_path / "export"
    module: Path = directory / "model.py"
    assert "# diagonal" in module.read_text()
    assert module.read_text().count("_proofline_gpu.region_") == 1
    sidecar: Path = next(directory.glob("_proofline_gpu_*.py"))
    assert sidecar.read_text().count("@triton.jit") == 1
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
sys.modules["proofline"] = None
module = runpy.run_path(sys.argv[1])
layer = module["Block"]().eval()
stats = module["_proofline_gpu"].proofline_dispatch_stats
torch.manual_seed(7)
with torch.inference_mode():
    for heads in (3, 3, 1):
        a, b = torch.randn(1, 7, heads, 5, 2).unbind(-1)
        u, v = torch.randn(1, 7, heads, 5, 2).unbind(-1)
        c, s = torch.randn(2, 1, 7, 1, 5)
        expected = a*c-b*s, a*s+b*c, v*c+u*s, u*c-v*s
        actual = layer(a, b, c, s, u, v)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert len(stats()) == 2, stats()
        assert all(r["last"].startswith("triton_interpreter:") for r in stats().values()), stats()
    actual = layer(a.double(), b, c, s, u.double(), v)
    expected = a.double()*c-b*s, a.double()*s+b*c, v*c+u.double()*s, u.double()*c-v*s
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(r["last"].startswith("reference:") for r in stats().values()), stats()
""",
            str(module),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


@pytest.mark.parametrize(
    "body",
    [
        "        return a * c - b * s, a * c + b * s",
        """        r = a * c - b * s
        a.add_(u)
        i = a * s + b * c
        return r, i""",
    ],
)
def test_rotary_requires_matching_cross_terms_and_adjacent_evaluation(
    tmp_path: Path, body: str
) -> None:
    assert _export(tmp_path, body) == []


@pytest.mark.parametrize(
    ("phase", "tensor_ports"),
    [
        ("", True),
        ("c = c.item()\n        s = s.item()", False),
        ("c, s = c.item(), s.item()", False),
        ("c = float(1)\n        s = float(2)", False),
        ("c = 1.0\n        s = 2.0", False),
    ],
)
def test_rotary_distinguishes_rank_zero_tensor_ports_from_host_scalars(
    tmp_path: Path, phase: str, tensor_ports: bool
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        "import torch\n"
        "class Rotation(torch.nn.Module):\n"
        "    def forward(self, a, b, c, s):\n"
        f"        {phase}\n"
        "        return a * c - b * s, a * s + b * c\n"
    )
    report: dict[str, Any] = compile_files(
        source,
        entry="Rotation",
        inputs={"a": [3, 5], "b": [3, 5], "c": [], "s": []},
        stage="optimize",
        inference=True,
        semantics="numerical",
    )
    choices: list[dict[str, Any]] = report["optimization"]["functions"][0][
        "gpu_choices"
    ]
    assert any(c.get("pattern") == "rotary" for c in choices) is tensor_ports


def test_rotary_prices_and_executes_mixed_precision_regions(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "source" / "model.py"
    source.parent.mkdir()
    source.write_text(
        """import torch

class Rotation(torch.nn.Module):
    def forward(self, a, b, c, s):
        x = a * c - b * s
        y = b * c + a * s
        u = a.float()
        v = b.float()
        p = c.float()
        q = s.float()
        r = u * p - v * q
        i = v * p + u * q
        return x, y, r, i
"""
    )
    for dtype in ("fp16", "bf16"):
        report: dict[str, Any] = compile_files(
            source,
            entry="Rotation",
            project_root=source.parent,
            inputs={
                k: {
                    "shape": [2, 5, 3, 7] if k in "ab" else [1, 5, 1, 7],
                    "dtype": dtype,
                }
                for k in "abcs"
            },
            stage="optimize",
            inference=True,
            semantics="numerical",
            instrument_dispatch=True,
            emit_source=tmp_path / dtype,
        )
        plans: list[dict[str, Any]] = [
            row
            for row in report["optimization"]["functions"][0]["gpu_choices"]
            if row.get("pattern") == "rotary"
        ]
        assert {p["dtype"] for p in plans} == {dtype, "fp32"}
        assert all(
            p["alternatives"][0]["launches"][0]["dtype"] == p["dtype"] for p in plans
        )
        # Two data inputs and both outputs span 210 elements each. The two
        # broadcast coefficients contribute only 35 elements apiece.
        assert sorted(p["alternatives"][0]["cost"]["bytes"] for p in plans) == [
            (4 * 210 + 2 * 35) * width for width in (2, 4)
        ]
        installed: set[str] = {
            key
            for region in report["deployment"]["device_regions"]
            for key in region["choice_ids"]
        }
        assert all(p["id"] in installed for p in plans)

    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from pathlib import Path
root = Path(sys.argv[1])
torch.manual_seed(235)
original = runpy.run_path(str(root / "source" / "model.py"))["Rotation"]().eval()
with torch.inference_mode():
    for label, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        module = runpy.run_path(str(root / label / "model.py"))
        deployed = module["Rotation"]().eval()
        pair = torch.randn(2, 5, 3, 7, 2, dtype=dtype)
        phase = torch.randn(1, 5, 1, 7)
        args = *pair.unbind(-1), phase.cos().to(dtype), phase.sin().to(dtype)
        torch.testing.assert_close(deployed(*args), original(*args), rtol=0, atol=0)
        stats = module["_proofline_gpu"].proofline_dispatch_stats()
        assert len(stats) == 2, stats
        assert all(v["last"].startswith("triton_interpreter:") for v in stats.values()), stats
""",
            str(tmp_path),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


def test_rotary_is_a_two_output_plan_without_a_source_checkout(tmp_path: Path) -> None:
    shape: list[int] = [3, 5]
    source: Path = tmp_path / "model.py"
    source.write_text(
        """import torch

class Rotation(torch.nn.Module):
    def forward(self, a, b, c, s):
        x = torch.mul(c, a)
        y = torch.mul(s, b)
        r = torch.sub(other=y, input=x, alpha=1)
        u = b.mul(c)
        v = a.mul(s)
        i = torch.add(input=u, other=v)
        return r, i
"""
    )
    args: dict[str, list[int]] = {k: shape for k in "abcs"}
    # Keep the same dataflow but use unrelated SSA numbering, materialized
    # trace inputs and the opposite order for the addition's two operands.
    steps: list[tuple[str, str, str, str]] = [
        ("x", "mul", "a", "c"),
        ("y", "mul", "b", "s"),
        ("r", "sub", "x", "y"),
        ("v", "mul", "a", "s"),
        ("u", "mul", "b", "c"),
        ("i", "add", "v", "u"),
    ]
    spec: dict[str, Any] = {
        "name": "rotation",
        "inputs": args,
        "nodes": [
            {"name": name, "op": op, "inputs": [left, right]}
            for name, op, left, right in steps
        ],
        "outputs": ["r", "i"],
    }
    ids: dict[str, int] = dict(
        zip("abcsxyrvui", (31, 32, 33, 34, 20, 1, 21, 70, 23, 8))
    )
    trace: dict[str, Any] = {
        "name": "rotation",
        "nodes": [
            {
                "id": ids[name],
                "name": "relu",
                "attrs": {
                    "input_parents": [None],
                    "in_shapes": [shape],
                    "out_shape": shape,
                },
            }
            for name in args
        ]
        + [
            {
                "id": ids[name],
                "name": f"aten.{op}.Tensor",
                "attrs": {"input_parents": [ids[left], ids[right]], "out_shape": shape},
            }
            for name, op, left, right in steps
        ],
        "notes": {"output_node_ids": [ids["r"], ids["i"]]},
    }
    options: dict[str, Any] = {
        "stage": "optimize",
        "semantics": "numerical",
        "inference": True,
    }
    published: dict[str, Any] = compile_files(
        source, project_root=tmp_path, entry="Rotation", inputs=args, **options
    )
    for report in (
        from_spec(spec, **options),
        from_trace(trace, **options),
        from_ir(from_spec(spec), **options),
        from_ir(compile_files(source), entry="Rotation", inputs=args, **options),
        published,
    ):
        function: dict[str, Any] = report["optimization"]["functions"][0]
        plan: dict[str, Any] = next(
            c for c in function["gpu_choices"] if c.get("pattern") == "rotary"
        )
        ops: dict[int, str] = {
            i["id"]: i["op"] for b in function["blocks"] for i in b["instructions"]
        }
        assert [ops[i] for i in plan["outputs"]] == ["sub", "add"]
        assert len(plan["members"]) == 6
        fused: dict[str, Any] = plan["alternatives"][0]
        assert len(fused["launches"]) == 1
        assert len(fused["launches"][0]["inputs"]) == 4
        assert fused["cost"]["bytes"] == 6 * 15 * 4
    decision: dict[str, Any] = next(
        row
        for row in published["deployment"]["decisions"]
        if row["rule"] == "gpu_rotary"
    )
    assert decision["selected"] == "triton.rotary"
    assert decision["choice_ids"] == [plan["id"]]
    assert published["deployment"]["device_regions"][0]["choice_ids"] == [plan["id"]]


@pytest.mark.parametrize(
    ("body", "rotations"),
    [
        (
            """        x = torch.mul(c, a)
        y = torch.mul(s, b)
        r = torch.sub(other=y, input=x)
        u1 = b.mul(c)
        v1 = a.mul(s)
        i = torch.add(input=u1, other=v1)
        return r, i""",
            1,
        ),
        (
            """        qr = c * a - b * s
        kr = u * c - v * s
        qi = c * b + s * a
        ki = u * s + v * c
        return qr, qi, kr, ki""",
            2,
        ),
        ("        return [(a * s + b * c), (a * c - b * s)]", 1),
        ("        return (a * c - b * s), (a * s + b * c), u, v", 1),
        (
            """        y = u
        x = a * c - b * s
        observer = x, y
        y = a * s + b * c
        return observer, y""",
            1,
        ),
    ],
)
def test_rotations_bind_syntax_after_planning(
    tmp_path: Path, body: str, rotations: int
) -> None:
    cuts: list[dict[str, Any]] = _export(tmp_path, body)
    assert [cut["selected"] for cut in cuts] == ["triton.rotary"] * rotations
    torch: Any = pytest.importorskip("torch")
    model: Path = tmp_path / "source" / "model.py"
    output: Path = tmp_path / "export" / "model.py"
    original: Any = runpy.run_path(str(model))["Block"]().eval()
    deployed: Any = runpy.run_path(str(output))["Block"]().eval()
    with torch.inference_mode():
        args: tuple[Any, ...] = tuple(
            torch.randn(1, 7, 1 if key in "cs" else 3, 5) for key in "abcsuv"
        )
        actual: Any = deployed(*args)
        expected: Any = original(*args)
        assert type(actual) is type(expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_distinct_pairs_with_one_shared_exit_compete_for_that_value(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """import torch

class Rotation(torch.nn.Module):
    def forward(self, a, b, c, s):
        x = a * c - b * s
        y = a * b - c * s
        z = a * s + b * c
        return x, y, z
"""
    )
    report: dict[str, Any] = compile_files(
        source,
        entry="Rotation",
        project_root=tmp_path,
        inputs={k: [4, 17] for k in "abcs"},
        stage="optimize",
        inference=True,
        semantics="numerical",
        backend="triton",
    )
    plans: list[dict[str, Any]] = [
        row
        for row in report["optimization"]["functions"][0]["gpu_choices"]
        if row.get("pattern") == "rotary"
    ]
    assert len(plans) == 2
    assert plans[0]["outputs"][0] != plans[1]["outputs"][0]
    assert plans[0]["outputs"][1] == plans[1]["outputs"][1]
    assert plans[0]["id"] != plans[1]["id"]
    selected: list[str] = [
        row["choice_ids"][0]
        for row in report["deployment"]["decisions"]
        if row["selected"] == "triton.rotary"
    ]
    assert len(selected) == 1
    assert selected[0] in {row["id"] for row in plans}


def test_lexical_exit_constraint_keeps_the_physical_choice(tmp_path: Path) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """import torch

class Rotation(torch.nn.Module):
    def forward(self, a, b, c, s):
        x = a * c - b * s
        observer = x
        later = a
        y = later * s + b * c
        return observer, y
"""
    )
    report: dict[str, Any] = compile_files(
        source,
        entry="Rotation",
        project_root=tmp_path,
        inputs={k: [4, 17] for k in "abcs"},
        stage="optimize",
        inference=True,
        semantics="numerical",
        backend="triton",
    )
    plan: dict[str, Any] = next(
        row
        for row in report["optimization"]["functions"][0]["gpu_choices"]
        if row.get("pattern") == "rotary"
    )
    placement: dict[str, Any] = next(
        p for p in report["deployment"]["placements"] if p["choice_id"] == plan["id"]
    )
    assert placement["status"] == "unplaced"
    assert "assignments" in placement["reason"]


@pytest.mark.parametrize("dispatch", ["multiversion", "static"])
def test_rotary_training_autograd_saved_tensor_hooks_stride_mutation(
    tmp_path: Path, dispatch: str
) -> None:
    """Verify both ranked (multiversion) and unranked (static) Rotary autograd kernels hit Triton and survive saved_tensors_hooks stride repacking."""
    pytest.importorskip("torch")
    pytest.importorskip("triton", minversion="3.3")
    src: Path = tmp_path / "source" / "model.py"
    src.parent.mkdir()
    src.write_text(
        "import torch\n"
        "class Rotation(torch.nn.Module):\n"
        "    def forward(self, a, b, c, s):\n"
        "        return a * c - b * s, a * s + b * c\n",
        encoding="utf-8",
    )
    out: Path = tmp_path / f"out_{dispatch}"
    report: dict[str, Any] = compile_files(
        src,
        entry="Rotation",
        project_root=src.parent,
        inputs={"a": [2, 5, 3, 4], "b": [2, 5, 3, 4], "c": [1, 5, 1, 4], "s": [1, 5, 1, 4]},
        stage="optimize",
        training=True,
        backend="triton",
        dispatch=dispatch,
        semantics="numerical",
        instrument_dispatch=True,
        emit_source=out,
    )
    cuts = [d["selected"] for d in report["deployment"]["decisions"] if d["rule"] == "gpu_rotary"]
    assert cuts == ["triton.rotary"], cuts
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            """import runpy, sys, torch
from pathlib import Path
src_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
torch.manual_seed(321)
orig = runpy.run_path(str(src_path))["Rotation"]().train()
mod = runpy.run_path(str(out_path))
opt = mod["Rotation"]().train()
a0 = torch.randn(2, 5, 3, 4)
b0 = torch.randn(2, 5, 3, 4)
c0 = torch.randn(1, 5, 1, 4)
s0 = torch.randn(1, 5, 1, 4)
ga, gb = torch.randn_like(a0), torch.randn_like(b0)

def pack(t):
    return t

def unpack(t):
    if t.ndim >= 2 and t.shape[-2] > 1 and t.shape[-1] > 1:
        return t.transpose(-2, -1).contiguous().transpose(-2, -1)
    return t

ar, br, cr, sr = (x.clone().requires_grad_(True) for x in (a0, b0, c0, s0))
ao, bo, co, so = (x.clone().requires_grad_(True) for x in (a0, b0, c0, s0))
yr0, yr1 = orig(ar, br, cr, sr)
((yr0 * ga).sum() + (yr1 * gb).sum()).backward()
with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
    yo0, yo1 = opt(ao, bo, co, so)
    ((yo0 * ga).sum() + (yo1 * gb).sum()).backward()
torch.testing.assert_close(yo0, yr0, atol=1e-5, rtol=1e-5)
torch.testing.assert_close(yo1, yr1, atol=1e-5, rtol=1e-5)
for got, ref in ((ao.grad, ar.grad), (bo.grad, br.grad), (co.grad, cr.grad), (so.grad, sr.grad)):
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
stats = mod["_proofline_gpu"].proofline_dispatch_stats()
assert len(stats) == 1 and all(v["last"].startswith("triton_interpreter:") for v in stats.values()), stats
""",
            str(src),
            str(out / "model.py"),
        ],
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
