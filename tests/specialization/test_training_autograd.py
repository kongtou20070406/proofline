"""End-to-end forward and analytic backward parity for fused Triton autograd."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from proofline._native import emission
from proofline.compiler.specialization import Lowered, lower_regions
from proofline.source import compile_files

_INTERPRET_SCRIPT: str = r'''
import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from proofline._native import emission
from proofline.compiler.specialization import lower_regions
from proofline.source import compile_files


def _exec_launcher(program: emission.KernelProgram, key: str, dynamic_epsilon: bool = False):
    src = emission.emit_autograd_launcher(program, key, dynamic_epsilon)
    ns: dict = {}
    exec(compile(src, f"<autograd_{key}>", "exec"), ns)
    return ns[f"_launch_{key}"], src


def _check_parity(
    name: str,
    program: emission.KernelProgram,
    ref_fn,
    inputs: list[torch.Tensor],
    *,
    block: int = 128,
    warps: int = 4,
    dynamic_epsilon: float | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    grad_out: torch.Tensor | None = None,
    req_mask: tuple[bool, ...] | None = None,
):
    launcher, src = _exec_launcher(program, name, dynamic_epsilon is not None)
    assert "atomic_add" not in src, f"{name} unexpectedly used atomic_add"
    if req_mask is None:
        req_mask = tuple(True for _ in inputs)
    ref_in = [t.detach().clone().requires_grad_(r) for t, r in zip(inputs, req_mask)]
    cand_in = [t.detach().clone().requires_grad_(r) for t, r in zip(inputs, req_mask)]

    ref_out = ref_fn(*ref_in)
    args = tuple(cand_in) + (() if dynamic_epsilon is None else (dynamic_epsilon,))
    cand_out = launcher(args, block, warps)

    torch.testing.assert_close(cand_out, ref_out, atol=atol, rtol=rtol, msg=f"{name} forward")

    if any(req_mask):
        if grad_out is None:
            torch.manual_seed(1234)
            g = torch.randn_like(ref_out)
        else:
            g = grad_out
        ref_out.backward(g)
        cand_out.backward(g)
        for idx, (ri, ci, r) in enumerate(zip(ref_in, cand_in, req_mask)):
            if r and ri.grad is not None:
                assert ci.grad is not None, f"{name} missing grad[{idx}]"
                torch.testing.assert_close(
                    ci.grad, ri.grad, atol=atol, rtol=rtol, msg=f"{name} grad[{idx}]"
                )
            else:
                assert ci.grad is None, f"{name} unexpected grad[{idx}]"

    # no_grad fast path must also match bit-for-bit without autograd tape
    with torch.no_grad():
        nograd_out = launcher(args, block, warps)
    assert not nograd_out.requires_grad
    torch.testing.assert_close(nograd_out, ref_out.detach(), atol=atol, rtol=rtol, msg=f"{name} no_grad")


def test_all_pointwise_ops():
    torch.manual_seed(7)
    x = torch.randn(9, 37)
    y = torch.randn(9, 37)
    pos = torch.rand(9, 37) + 0.5
    pos2 = torch.rand(9, 37) + 0.5

    # 1. SwiGLU: silu(x) * y
    _check_parity(
        "swiglu",
        emission.KernelProgram("pointwise", 2, [("silu", [0], None), ("mul", [2, 1], None)]),
        lambda a, b: F.silu(a) * b,
        [x, y],
    )
    # 2. GeGLU exact & tanh
    _check_parity(
        "geglu",
        emission.KernelProgram("pointwise", 2, [("gelu", [0], None), ("mul", [2, 1], None)]),
        lambda a, b: F.gelu(a) * b,
        [x, y],
    )
    _check_parity(
        "geglu_tanh",
        emission.KernelProgram("pointwise", 2, [("gelu_tanh", [0], None), ("mul", [2, 1], None)]),
        lambda a, b: F.gelu(a, approximate="tanh") * b,
        [x, y],
    )
    # 3. Duplicate input accumulation: (x * x) + (x - y) / pos2 + neg(y)
    _check_parity(
        "dup_arith",
        emission.KernelProgram(
            "pointwise",
            3,
            [
                ("mul", [0, 0], None),
                ("sub", [0, 1], None),
                ("div", [4, 2], None),
                ("add", [3, 5], None),
                ("neg", [1], None),
                ("add", [6, 7], None),
            ],
        ),
        lambda a, b, c: (a * a) + (a - b) / c + (-b),
        [x, y, pos2],
    )
    # 4. Transcendentals: sin(tanh(sigmoid(x))) + cos(exp(log(pos))) + sqrt(pos) + rsqrt(pos2) + square(y)
    _check_parity(
        "transcendentals",
        emission.KernelProgram(
            "pointwise",
            4,
            [
                ("sigmoid", [0], None),
                ("tanh", [4], None),
                ("sin", [5], None),
                ("log", [2], None),
                ("exp", [7], None),
                ("cos", [8], None),
                ("add", [6, 9], None),
                ("sqrt", [2], None),
                ("rsqrt", [3], None),
                ("add", [11, 12], None),
                ("square", [1], None),
                ("add", [10, 13], None),
                ("add", [15, 14], None),
            ],
        ),
        lambda a, b, p1, p2: (
            torch.sin(torch.tanh(torch.sigmoid(a)))
            + torch.cos(torch.exp(torch.log(p1)))
            + torch.sqrt(p1)
            + torch.rsqrt(p2)
            + (b * b)
        ),
        [x, y, pos, pos2],
    )
    # 5. Piecewise activations + exact boundary points (-3, 0, 3, 6) + ties
    edges = torch.tensor(
        [-5.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0, 7.5], dtype=torch.float32
    ).repeat(8, 1)
    edges_b = torch.tensor(
        [-5.0, -2.0, -1.5, 0.0, 2.0, 3.0, 5.0, 8.0], dtype=torch.float32
    ).repeat(8, 1)
    for op_name, ref_op in [
        ("abs", torch.abs),
        ("relu", F.relu),
        ("relu6", F.relu6),
        ("hardsigmoid", F.hardsigmoid),
        ("hardswish", F.hardswish),
    ]:
        _check_parity(
            f"edge_{op_name}",
            emission.KernelProgram("pointwise", 1, [(op_name, [0], None)]),
            ref_op,
            [edges],
        )
    _check_parity(
        "edge_maximum",
        emission.KernelProgram("pointwise", 2, [("maximum", [0, 1], None)]),
        torch.maximum,
        [edges, edges_b],
    )
    _check_parity(
        "edge_minimum",
        emission.KernelProgram("pointwise", 2, [("minimum", [0, 1], None)]),
        torch.minimum,
        [edges, edges_b],
    )
    # 6. Where with non-differentiable comparison input (cond_x only feeds > 0)
    _check_parity(
        "where_unused_pred_input",
        emission.KernelProgram(
            "pointwise",
            3,
            [
                ("constant", [], 0.0),
                ("gt", [0, 3], None),
                ("where", [4, 1, 2], None),
            ],
        ),
        lambda cond_x, a, b: torch.where(cond_x > 0.0, a, b),
        [x, y, pos],
    )
    # 7. Partial requires_grad + non-contiguous expanded grad_out (from y.sum().backward())
    _check_parity(
        "swiglu_partial_and_expanded_grad",
        emission.KernelProgram("pointwise", 2, [("silu", [0], None), ("mul", [2, 1], None)]),
        lambda a, b: F.silu(a) * b,
        [x, y],
        grad_out=torch.tensor(1.0).expand_as(x),
        req_mask=(True, False),
    )


def test_row_families():
    torch.manual_seed(11)
    # Use rows=160 > 128 so grid-stride partial reduction exercises multi-iteration + tail masking!
    x = torch.randn(160, 45)
    y = torch.randn(160, 45)
    w = torch.randn(45)
    b = torch.randn(45)

    # Pure softmax (saves only out) + fused prefix softmax
    _check_parity(
        "softmax_pure",
        emission.KernelProgram("softmax", 1, []),
        lambda a: F.softmax(a, dim=-1),
        [x],
        block=64,
    )
    _check_parity(
        "softmax_prefix",
        emission.KernelProgram("softmax", 2, [("add", [0, 1], None)]),
        lambda a, c: F.softmax(a + c, dim=-1),
        [x, y],
        block=64,
    )

    # RMSNorm: unweighted, weighted, dynamic epsilon, fused prefix, partial requires_grad
    _check_parity(
        "rmsnorm_unweighted",
        emission.KernelProgram("rmsnorm", 1, [], epsilon=1e-5, bias=False),
        lambda a: F.rms_norm(a, (a.shape[-1],), None, 1e-5),
        [x],
        block=64,
    )
    _check_parity(
        "rmsnorm_weighted",
        emission.KernelProgram("rmsnorm", 2, [], epsilon=1e-5, bias=True),
        lambda a, wt: F.rms_norm(a, (a.shape[-1],), wt, 1e-5),
        [x, w],
        block=64,
        atol=2e-5,
    )
    _check_parity(
        "rmsnorm_dynamic_eps",
        emission.KernelProgram("rmsnorm", 2, [], epsilon=None, bias=True),
        lambda a, wt: F.rms_norm(a, (a.shape[-1],), wt, 1e-6),
        [x, w],
        block=64,
        dynamic_epsilon=1e-6,
        atol=2e-5,
    )
    _check_parity(
        "rmsnorm_prefix_weight_only_grad",
        emission.KernelProgram("rmsnorm", 3, [("add", [0, 1], None)], epsilon=1e-5, bias=True),
        lambda a, c, wt: F.rms_norm(a + c, (a.shape[-1],), wt, 1e-5),
        [x, y, w],
        block=64,
        req_mask=(False, True, True),
        atol=2e-5,
    )

    # LayerNorm: unweighted, weighted+bias, huge offset (anchor shift), multi-axis normalized_shape, prefix
    _check_parity(
        "layernorm_weighted_bias",
        emission.KernelProgram("layernorm", 3, [], epsilon=1e-5, weight=True, bias=True),
        lambda a, wt, bs: F.layer_norm(a, (a.shape[-1],), wt, bs, 1e-5),
        [x, w, b],
        block=64,
        atol=2e-5,
    )
    # Large-offset anchor-shift stability: compare against exact FP64 LayerNorm
    # (naive FP32 F.layer_norm loses ~2e-2 accuracy on x + 1e5, while anchor-shifted
    # Triton forward+backward matches FP64 ground truth to ~1e-5!).
    _check_parity(
        "layernorm_large_offset_vs_fp64",
        emission.KernelProgram("layernorm", 3, [], epsilon=1e-5, weight=True, bias=True),
        lambda a, wt, bs: F.layer_norm(a.double(), (a.shape[-1],), wt.double(), bs.double(), 1e-5).float(),
        [x + 1e5, w, b],
        block=64,
        atol=5e-5,
    )
    x_2d = torch.randn(10, 4, 8)
    w_2d = torch.randn(4, 8)
    b_2d = torch.randn(4, 8)
    _check_parity(
        "layernorm_multiaxis",
        emission.KernelProgram(
            "layernorm", 3, [], epsilon=1e-5, normalized_shape=[4, 8], weight=True, bias=True
        ),
        lambda a, wt, bs: F.layer_norm(a, (4, 8), wt, bs, 1e-5),
        [x_2d, w_2d, b_2d],
        block=32,
        atol=2e-5,
    )
    _check_parity(
        "layernorm_prefix_bias_only",
        emission.KernelProgram("layernorm", 3, [("add", [0, 1], None)], epsilon=1e-5, weight=False, bias=True),
        lambda a, c, bs: F.layer_norm(a + c, (a.shape[-1],), None, bs, 1e-5),
        [x, y, b],
        block=64,
        req_mask=(True, False, True),
        atol=2e-5,
    )


def test_finite_difference_gradcheck():
    torch.manual_seed(29)
    # Verify analytic VJP independently against numerical finite differences
    for name, prog, tensors, block in [
        (
            "gc_swiglu",
            emission.KernelProgram("pointwise", 2, [("silu", [0], None), ("mul", [2, 1], None)]),
            (torch.randn(4, 8, requires_grad=True), torch.randn(4, 8, requires_grad=True)),
            16,
        ),
        (
            "gc_rmsnorm",
            emission.KernelProgram("rmsnorm", 2, [], epsilon=1e-4, bias=True),
            (torch.randn(5, 8, requires_grad=True), torch.randn(8, requires_grad=True)),
            16,
        ),
        (
            "gc_layernorm",
            emission.KernelProgram("layernorm", 3, [], epsilon=1e-4, weight=True, bias=True),
            (
                torch.randn(5, 8, requires_grad=True),
                torch.randn(8, requires_grad=True),
                torch.randn(8, requires_grad=True),
            ),
            16,
        ),
        (
            "gc_softmax",
            emission.KernelProgram("softmax", 1, []),
            (torch.randn(5, 8, requires_grad=True),),
            16,
        ),
    ]:
        launcher, _ = _exec_launcher(prog, name)
        assert torch.autograd.gradcheck(
            lambda *ts: launcher(ts, block, 4),
            tensors,
            eps=1e-3,
            atol=2e-2,
            rtol=2e-2,
            check_undefined_grad=False,
        ), f"gradcheck failed for {name}"


def test_lower_regions_training_ffn(tmp_dir: Path):
    src = """import torch
import torch.nn.functional as F
from torch import nn

class SwiGLUFFN(nn.Module):
    def __init__(self, d: int = 32, h: int = 64):
        super().__init__()
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.w_gate = nn.Linear(d, h, bias=False)
        self.w_up = nn.Linear(d, h, bias=False)
        self.w_down = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gate = self.w_gate(h)
        up = self.w_up(h)
        act = F.silu(gate) * up
        return self.w_down(act)
"""
    ns_ref: dict = {}
    exec(compile(src, "<ref_ffn>", "exec"), ns_ref)
    torch.manual_seed(42)
    ref_model = ns_ref["SwiGLUFFN"]()
    sample = torch.randn(8, 32)

    lowered = lower_regions(
        src,
        "SwiGLUFFN",
        ref_model,
        (sample,),
        target="h100",
        backend="triton",
        specialize="aot",
        dynamic=True,
        mode="training",
        semantics="numerical",
        profile=None,
        dtype="fp32",
    )
    applied = [d for d in lowered.decisions if d["status"] == "applied"]
    skipped = [d for d in lowered.decisions if d["status"] == "skipped"]
    assert any("rmsnorm" in d["kind"] for d in applied), lowered.decisions
    assert any("pointwise" in d["kind"] for d in applied), lowered.decisions
    # Linear / GEMM sites must NOT emit dead forward-only guarded wrappers in training mode
    assert all("gemm" not in d["kind"] for d in applied), lowered.decisions
    for d in skipped:
        if "gemm" in d["kind"]:
            assert "analytic backward" in d["reason"] or "cuBLAS" in d["reason"] or "reference" in d["reason"]

    pkg = tmp_dir / "ffn_train"
    pkg.mkdir()
    (pkg / "model.py").write_text(lowered.source, encoding="utf-8")
    ((helper_name, helper_src),) = lowered.helpers.items()
    (pkg / helper_name).write_text(helper_src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("ffn_train_mod", pkg / "model.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    helper = getattr(mod, Path(helper_name).stem)

    cand_model = mod.SwiGLUFFN()
    cand_model.load_state_dict(ref_model.state_dict())

    x_ref = sample.detach().clone().requires_grad_(True)
    x_cand = sample.detach().clone().requires_grad_(True)
    y_ref = ref_model(x_ref)
    y_cand = cand_model(x_cand)
    torch.testing.assert_close(y_cand, y_ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_cand.backward(g)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=2e-5, rtol=2e-5)
    for (pname, pref), (_, pcand) in zip(ref_model.named_parameters(), cand_model.named_parameters()):
        torch.testing.assert_close(
            pcand.grad, pref.grad, atol=2e-5, rtol=2e-5, msg=f"param grad mismatch: {pname}"
        )

    stats = helper.proofline_dispatch_stats()
    assert len(stats) == len(applied)
    for site_key, row in stats.items():
        counts = row["counts"]
        assert "reference:grad" not in counts, f"{site_key} hit reference:grad: {counts}"
        assert any(k.startswith("triton_interpreter:autograd:") for k in counts), f"{site_key}: {counts}"

    # forward_ad dual tensors must still fall back safely to reference (never run Triton)
    helper.reset_proofline_dispatch_stats()
    with torch.autograd.forward_ad.dual_level():
        dual_x = torch.autograd.forward_ad.make_dual(sample.detach().clone(), torch.ones_like(sample))
        dual_ref = ref_model(dual_x)
        dual_cand = cand_model(dual_x)
        torch.testing.assert_close(
            torch.autograd.forward_ad.unpack_dual(dual_cand).tangent,
            torch.autograd.forward_ad.unpack_dual(dual_ref).tangent,
            atol=1e-5,
            rtol=1e-5,
        )
    dual_stats = helper.proofline_dispatch_stats()
    assert not any(
        k.startswith("triton") for row in dual_stats.values() for k in row["counts"]
    ), dual_stats
    assert any(
        "reference:execution_mode" in row["counts"] for row in dual_stats.values()
    ), dual_stats

    # CUDA backend in training mode must omit all forward-only wrappers (zero guard tax!)
    cuda_lowered = lower_regions(
        src,
        "SwiGLUFFN",
        ref_model,
        (sample,),
        target="h100",
        backend="cuda",
        specialize="aot",
        dynamic=True,
        mode="training",
        semantics="numerical",
        profile=None,
        dtype="fp32",
    )
    assert cuda_lowered.source == src
    assert not cuda_lowered.helpers
    assert all(d["status"] == "skipped" for d in cuda_lowered.decisions)


def test_source_optimize_training_triton(tmp_dir: Path):
    proj = tmp_dir / "src_opt_train"
    proj.mkdir()
    layer_path = proj / "layer.py"
    layer_path.write_text(
        "import torch\n"
        "import torch.nn.functional as F\n"
        "class GatedAct(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        return F.silu(x) * y\n",
        encoding="utf-8",
    )
    inputs = {"x": {"shape": [8, 32], "dtype": "fp32"}, "y": {"shape": [8, 32], "dtype": "fp32"}}

    # Default backend="auto" under training=True preserves device_policy == "training"
    auto_report = compile_files(
        layer_path, project_root=proj, stage="optimize", entry="GatedAct",
        inputs=inputs, training=True, semantics="numerical",
    )
    assert auto_report["deployment"]["target"]["device_policy"] == "training"
    assert auto_report["deployment"]["device_regions"] == []

    # Explicit backend="triton" under training=True emits fused Triton autograd region
    out_dir = tmp_dir / "src_opt_run"
    triton_report = compile_files(
        layer_path, project_root=proj, stage="optimize", entry="GatedAct",
        inputs=inputs, training=True, backend="triton", semantics="numerical",
        instrument_dispatch=True, emit_source=out_dir,
    )
    dep = triton_report["deployment"]
    assert dep["target"]["device_policy"] == "portable"
    assert len(dep["device_regions"]) == 1

    spec = importlib.util.spec_from_file_location("src_opt_train_layer", out_dir / "layer.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gpu_helper = getattr(mod, "_proofline_gpu")

    model = mod.GatedAct()
    model.train()
    torch.manual_seed(99)
    x = torch.randn(8, 32, requires_grad=True)
    y = torch.randn(8, 32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    y_ref = y.detach().clone().requires_grad_(True)

    out = model(x, y)
    ref = F.silu(x_ref) * y_ref
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(ref)
    out.backward(g)
    ref.backward(g)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(y.grad, y_ref.grad, atol=1e-5, rtol=1e-5)

    stats = gpu_helper.proofline_dispatch_stats()
    assert len(stats) == 1
    (row,) = stats.values()
    assert "reference:grad" not in row["counts"], row
    assert any(k.startswith("triton_interpreter:autograd:") for k in row["counts"]), row


def test_broadcast_identity_and_shared_grad():
    torch.manual_seed(77)
    # 1. Broadcast VJP: (B, S, 1) * (B, S, D), (1, H, 1, 1), (D,), 0-D scalar
    h = torch.randn(4, 12, 16)
    r0 = torch.randn(4, 12, 1)
    _check_parity(
        "bcast_bs1_mul",
        emission.KernelProgram("pointwise", 2, [("mul", [0, 1], None)], broadcast_inputs=[1]),
        lambda a, b: a * b,
        [h, r0],
        atol=2e-5,
    )
    # Detached broadcast operand -> zero scratch & zero reduction
    _check_parity(
        "bcast_bs1_detached",
        emission.KernelProgram("pointwise", 2, [("mul", [0, 1], None)], broadcast_inputs=[1]),
        lambda a, b: a * b,
        [h, r0],
        req_mask=(True, False),
        atol=2e-5,
    )
    q = torch.randn(2, 4, 8, 12)
    scales = torch.randn(1, 4, 1, 1)
    _check_parity(
        "bcast_1h11",
        emission.KernelProgram("pointwise", 2, [("mul", [0, 1], None)], broadcast_inputs=[1]),
        lambda a, b: a * b,
        [q, scales],
        atol=2e-5,
    )
    bias_d = torch.randn(16)
    _check_parity(
        "bcast_bias_identity",
        emission.KernelProgram("pointwise", 2, [("add", [0, 1], None)], broadcast_inputs=[1]),
        lambda a, b: a + b,
        [h, bias_d],
        atol=2e-5,
    )
    scalar_0d = torch.tensor(0.35)
    _check_parity(
        "bcast_scalar_0d",
        emission.KernelProgram("pointwise", 2, [("mul", [0, 1], None)], broadcast_inputs=[1]),
        lambda a, b: a * b,
        [h, scalar_0d],
        atol=2e-5,
    )
    # Broadcast prefix + RMSNorm
    w_rms = torch.randn(16)
    _check_parity(
        "bcast_prefix_rmsnorm",
        emission.KernelProgram(
            "rmsnorm", 3, [("add", [0, 1], None)], epsilon=1e-5, bias=True, broadcast_inputs=[1]
        ),
        lambda a, b, wt: F.rms_norm(a + b, (a.shape[-1],), wt, 1e-5),
        [h, bias_d, w_rms],
        block=32,
        atol=3e-5,
    )
    # Finite-difference gradcheck on broadcast VJP
    bc_prog = emission.KernelProgram(
        "pointwise", 3, [("sigmoid", [1], None), ("mul", [0, 3], None), ("add", [4, 2], None)],
        broadcast_inputs=[1, 2],
    )
    bc_launch, _ = _exec_launcher(bc_prog, "gc_bcast")
    assert torch.autograd.gradcheck(
        lambda a, s, b: bc_launch((a, s, b), 64, 4),
        (
            torch.randn(2, 4, 6, requires_grad=True),
            torch.randn(2, 4, 1, requires_grad=True),
            torch.randn(6, requires_grad=True),
        ),
        eps=1e-3,
        atol=2e-2,
        rtol=2e-2,
        check_undefined_grad=False,
    )

    # 2. Pure identity pointwise (x + y): zero _bwd_kernel, zero saved tensors, true zero-copy even for expanded grad_out
    add_prog = emission.KernelProgram("pointwise", 2, [("add", [0, 1], None)])
    add_launch, add_src = _exec_launcher(add_prog, "id_add")
    assert "def _bwd_kernel_id_add(" not in add_src
    assert "ctx.save_for_backward(" not in add_src
    assert "grad_out.contiguous()" not in add_src
    _check_parity("id_add", add_prog, lambda a, b: a + b, [h, torch.randn_like(h)])
    _check_parity(
        "id_add_expanded_grad",
        add_prog,
        lambda a, b: a + b,
        [h, torch.randn_like(h)],
        grad_out=torch.tensor(1.0).expand_as(h),
    )

    # P1-5: saved_tensors_hooks re-striding MUST NOT corrupt Broadcast VJP backward!
    bc_mul_prog = emission.KernelProgram("pointwise", 2, [("mul", [0, 1], None)], broadcast_inputs=[1])
    bc_mul_launch, _ = _exec_launcher(bc_mul_prog, "bc_restride")
    xa = torch.randn(2, 3, 4, requires_grad=True)
    xb = torch.randn(3, 4, requires_grad=True)
    xa_ref = xa.detach().clone().requires_grad_(True)
    xb_ref = xb.detach().clone().requires_grad_(True)
    g_rs = torch.randn(2, 3, 4)

    def _restride_pack(t: torch.Tensor) -> torch.Tensor:
        if t.ndim >= 2:
            return t.detach().transpose(-2, -1).contiguous().transpose(-2, -1)
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(_restride_pack, lambda t: t):
        y_rs = bc_mul_launch((xa, xb), 64, 4)
    y_rs.backward(g_rs)
    (xa_ref * xb_ref).backward(g_rs)
    torch.testing.assert_close(xa.grad, xa_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xb.grad, xb_ref.grad, atol=1e-5, rtol=1e-5)

    # 3. Fern-R erasure-combine: x0 + sigmoid(lam)*ht + sigmoid(g)*(a_t + y_ffn)
    er_prog = emission.KernelProgram(
        "pointwise",
        6,
        [
            ("sigmoid", [1], None),
            ("mul", [6, 2], None),
            ("add", [0, 7], None),
            ("sigmoid", [3], None),
            ("add", [4, 5], None),
            ("mul", [9, 10], None),
            ("add", [8, 11], None),
        ],
    )
    _, er_src = _exec_launcher(er_prog, "fernr_er")
    assert "dx0 = dy if need_0 else None" in er_src
    assert "need_grp_4: bool = need_4 or need_5" in er_src
    assert "NEED_0" not in er_src and "NEED_5" not in er_src
    xs = [torch.randn(4, 12, 16) for _ in range(6)]
    _check_parity(
        "fernr_er",
        er_prog,
        lambda x0, lam, ht, g, at, yf: x0 + torch.sigmoid(lam) * ht + torch.sigmoid(g) * (at + yf),
        xs,
        atol=2e-5,
    )
    # Partial grad on shared group: need_4=False, need_5=True
    _check_parity(
        "fernr_er_partial_grp",
        er_prog,
        lambda x0, lam, ht, g, at, yf: x0 + torch.sigmoid(lam) * ht + torch.sigmoid(g) * (at + yf),
        xs,
        req_mask=(True, False, True, True, False, True),
        atol=2e-5,
    )


def test_source_optimize_training_rotary(tmp_dir: Path):
    for dispatch in ("multiversion", "static"):
        proj = tmp_dir / f"rope_{dispatch}"
        proj.mkdir()
        rope_path = proj / "rope.py"
        rope_path.write_text(
            "import torch\n"
            "class RotaryBlock(torch.nn.Module):\n"
            "    def forward(self, q, k, cos, sin):\n"
            "        qr, qi = q.reshape(q.shape[:-1] + (-1, 2)).unbind(-1)\n"
            "        kr, ki = k.reshape(k.shape[:-1] + (-1, 2)).unbind(-1)\n"
            "        qre = qr * cos - qi * sin\n"
            "        qim = qr * sin + qi * cos\n"
            "        kre = kr * cos - ki * sin\n"
            "        kim = kr * sin + ki * cos\n"
            "        qo = torch.stack([qre, qim], dim=-1).flatten(3)\n"
            "        ko = torch.stack([kre, kim], dim=-1).flatten(3)\n"
            "        return qo, ko\n",
            encoding="utf-8",
        )
        shapes = {
            "q": {"shape": [2, 12, 4, 16], "dtype": "fp32"},
            "k": {"shape": [2, 12, 2, 16], "dtype": "fp32"},
            "cos": {"shape": [1, 12, 1, 8], "dtype": "fp32"},
            "sin": {"shape": [1, 12, 1, 8], "dtype": "fp32"},
        }
        out_dir = tmp_dir / f"rope_out_{dispatch}"
        rep = compile_files(
            rope_path,
            project_root=proj,
            stage="optimize",
            entry="RotaryBlock",
            inputs=shapes,
            training=True,
            backend="triton",
            dispatch=dispatch,
            semantics="numerical",
            instrument_dispatch=True,
            emit_source=out_dir,
        )
        cuts = [d for d in rep["deployment"]["decisions"] if d["rule"] == "gpu_rotary"]
        assert [c["selected"] for c in cuts] == ["triton.rotary"] * 2, rep["deployment"]

        spec_ref = importlib.util.spec_from_file_location(f"rope_ref_{dispatch}", rope_path)
        assert spec_ref and spec_ref.loader
        ref_mod = importlib.util.module_from_spec(spec_ref)
        spec_ref.loader.exec_module(ref_mod)

        spec_opt = importlib.util.spec_from_file_location(f"rope_opt_{dispatch}", out_dir / "rope.py")
        assert spec_opt and spec_opt.loader
        opt_mod = importlib.util.module_from_spec(spec_opt)
        spec_opt.loader.exec_module(opt_mod)
        gpu_helper = getattr(opt_mod, "_proofline_gpu")

        ref_m = ref_mod.RotaryBlock().train()
        opt_m = opt_mod.RotaryBlock().train()

        for diff_freq in (False, True):
            torch.manual_seed(303 + int(diff_freq))
            q0 = torch.randn(2, 12, 4, 16)
            k0 = torch.randn(2, 12, 2, 16)
            ang = torch.randn(1, 12, 1, 8)
            c0, s0 = ang.cos(), ang.sin()

            q_r = q0.clone().requires_grad_(True)
            k_r = k0.clone().requires_grad_(True)
            c_r = c0.clone().requires_grad_(diff_freq)
            s_r = s0.clone().requires_grad_(diff_freq)
            q_o = q0.clone().requires_grad_(True)
            k_o = k0.clone().requires_grad_(True)
            c_o = c0.clone().requires_grad_(diff_freq)
            s_o = s0.clone().requires_grad_(diff_freq)

            qo_r, ko_r = ref_m(q_r, k_r, c_r, s_r)
            qo_o, ko_o = opt_m(q_o, k_o, c_o, s_o)
            torch.testing.assert_close(qo_o, qo_r, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ko_o, ko_r, atol=1e-5, rtol=1e-5)

            gq, gk = torch.randn_like(qo_r), torch.randn_like(ko_r)
            (qo_r * gq).sum().add((ko_r * gk).sum()).backward()
            (qo_o * gq).sum().add((ko_o * gk).sum()).backward()
            torch.testing.assert_close(q_o.grad, q_r.grad, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(k_o.grad, k_r.grad, atol=2e-5, rtol=2e-5)
            if diff_freq:
                torch.testing.assert_close(c_o.grad, c_r.grad, atol=5e-5, rtol=5e-5)
                torch.testing.assert_close(s_o.grad, s_r.grad, atol=5e-5, rtol=5e-5)
            else:
                assert c_o.grad is None and s_o.grad is None

        # P1-5: saved_tensors_hooks making unpacked strided qr/qi contiguous must NEVER read OOB!
        q_h = q0.clone().requires_grad_(True)
        k_h = k0.clone().requires_grad_(True)
        c_h = c0.clone().requires_grad_(True)
        s_h = s0.clone().requires_grad_(True)
        q_hr = q0.clone().requires_grad_(True)
        k_hr = k0.clone().requires_grad_(True)
        c_hr = c0.clone().requires_grad_(True)
        s_hr = s0.clone().requires_grad_(True)
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: t.detach().contiguous(), lambda t: t
        ):
            qo_h, ko_h = opt_m(q_h, k_h, c_h, s_h)
        qo_hr, ko_hr = ref_m(q_hr, k_hr, c_hr, s_hr)
        gq_h, gk_h = torch.randn_like(qo_hr), torch.randn_like(ko_hr)
        (qo_h * gq_h).sum().add((ko_h * gk_h).sum()).backward()
        (qo_hr * gq_h).sum().add((ko_hr * gk_h).sum()).backward()
        torch.testing.assert_close(q_h.grad, q_hr.grad, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(k_h.grad, k_hr.grad, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(c_h.grad, c_hr.grad, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(s_h.grad, s_hr.grad, atol=5e-5, rtol=5e-5)

        stats = gpu_helper.proofline_dispatch_stats()
        assert len(stats) == 2
        for row in stats.values():
            assert "reference:grad" not in row["counts"], row
            assert any(k.startswith("triton_interpreter:autograd:") for k in row["counts"]), row


if __name__ == "__main__":
    root = Path(sys.argv[1])
    test_all_pointwise_ops()
    test_row_families()
    test_finite_difference_gradcheck()
    test_lower_regions_training_ffn(root)
    test_source_optimize_training_triton(root)
    test_broadcast_identity_and_shared_grad()
    test_source_optimize_training_rotary(root)
    print("ALL_AUTOGRAD_INTERPRET_TESTS_PASSED")
'''


def test_supports_autograd_native_contract() -> None:
    swiglu = emission.KernelProgram(
        "pointwise", 2, [("silu", [0], None), ("mul", [2, 1], None)]
    )
    rms = emission.KernelProgram("rmsnorm", 2, [], epsilon=1e-5, bias=True)
    ln = emission.KernelProgram(
        "layernorm", 3, [], epsilon=1e-5, weight=True, bias=True
    )
    sm = emission.KernelProgram("softmax", 1, [])
    gemm = emission.KernelProgram("gemm", 2, [])
    approx = emission.KernelProgram(
        "pointwise", 1, [("silu", [0], None)], approx_sfu=True
    )
    bcast = emission.KernelProgram(
        "pointwise", 2, [("add", [0, 1], None)], broadcast_inputs=[1]
    )

    assert emission.supports_autograd(swiglu)
    assert emission.supports_autograd(rms)
    assert emission.supports_autograd(ln)
    assert emission.supports_autograd(sm)
    assert emission.supports_autograd(bcast)
    assert not emission.supports_autograd(gemm)
    assert not emission.supports_autograd(approx)

    src = emission.emit_autograd_launcher(swiglu, "sg")
    assert "class _Autograd_sg(torch.autograd.Function):" in src
    assert "def _fwd_kernel_sg(" in src
    assert "def _bwd_kernel_sg(" in src
    assert "atomic_add" not in src


def test_training_mode_skips_unsupported_cuda_without_guard_tax() -> None:
    source: str = (
        "import torch\n"
        "class M(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.relu(x + 1.0) * x\n"
    )
    lowered: Lowered = lower_regions(
        source,
        "M",
        None,
        (torch.ones(4, 64),),
        target="h100",
        backend="cuda",
        specialize="aot",
        dynamic=True,
        mode="training",
        semantics="exact",
    )
    assert lowered.source == source
    assert not lowered.helpers
    assert lowered.decisions[0]["status"] == "skipped"
    assert "analytic backward" in lowered.decisions[0]["reason"]


def test_source_optimize_training_static_policy_matrix(tmp_path: Path) -> None:
    src: Path = tmp_path / "m.py"
    src.write_text(
        "import torch\n"
        "class M(torch.nn.Module):\n"
        "    def forward(self, x, y):\n"
        "        return torch.relu(x + y)\n",
        encoding="utf-8",
    )
    inputs: dict[str, Any] = {
        "x": {"shape": [16, 64], "dtype": "fp32"},
        "y": {"shape": [16, 64], "dtype": "fp32"},
    }
    auto_rep = compile_files(
        src, project_root=tmp_path, stage="optimize", entry="M", inputs=inputs, training=True
    )
    assert auto_rep["deployment"]["target"]["device_policy"] == "training"
    assert not auto_rep["deployment"]["device_regions"]

    triton_rep = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="M",
        inputs=inputs,
        training=True,
        backend="triton",
    )
    assert triton_rep["deployment"]["target"]["device_policy"] == "portable"
    assert len(triton_rep["deployment"]["device_regions"]) == 1

    static_rep = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="M",
        inputs=inputs,
        training=True,
        backend="triton",
        dispatch="static",
    )
    assert static_rep["deployment"]["target"]["device_policy"] == "direct"
    assert len(static_rep["deployment"]["device_regions"]) == 1

    cpu_rep = compile_files(
        src,
        project_root=tmp_path,
        stage="optimize",
        entry="M",
        inputs={
            "x": {"shape": [16, 64], "dtype": "fp32", "device": "cpu"},
            "y": {"shape": [16, 64], "dtype": "fp32", "device": "cpu"},
        },
        training=True,
        backend="triton",
    )
    assert cpu_rep["deployment"]["target"]["device_policy"] == "non_cuda_placement"
    assert not cpu_rep["deployment"]["device_regions"]


def test_triton_autograd_full_parity_under_interpreter(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    script: Path = tmp_path / "run_autograd_interpret.py"
    script.write_text(_INTERPRET_SCRIPT, encoding="utf-8")
    work: Path = tmp_path / "work"
    work.mkdir()
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-E", "-s", "-X", "utf8", "-B", str(script), str(work)],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_AUTOGRAD_INTERPRET_TESTS_PASSED" in proc.stdout
