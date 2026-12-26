"""End-to-end verification of zero-SFU Estrin offload in PR #19 physical planning."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from proofline._native import emission
from proofline.compiler.specialization.contract import Instruction, Kernel
from proofline.source import compile_files

Record = dict[str, Any]

_SFU_OPS: tuple[str, ...] = ("tanh", "sigmoid", "silu", "gelu", "gelu_tanh")
_BANNED_TRITON_SFU = ("tl.exp(", "tl.sigmoid(", "tl.erf(", "tl.div_rn(", "libdevice.tanh(")
_BANNED_CUDA_SFU = ("expf(", "tanhf(", "erff(")
_PTX_SFU_RE = re.compile(
    r"\b(?:ex2|lg2|rcp|rsqrt|sin|cos|tanh)\.(?:approx|rn)|\bdiv\.(?:rn|full|approx)\."
)


def test_sfu_approx_requires_numerical_semantics(tmp_path: Path) -> None:
    prog = Kernel("pointwise", ("x",), (Instruction("sigmoid", (0,)),), approx_sfu=True).native()
    for strict in ("exact", "algebraic"):
        guard = emission.emit_kernel(prog, emission.Backend.TRITON, "fp32", strict, [1024]).guard
        assert not guard.supported
        assert "numerical" in guard.reason.lower()
    allowed = emission.emit_kernel(prog, emission.Backend.TRITON, "fp32", "numerical", [1024]).guard
    assert allowed.supported

    model: Path = tmp_path / "act.py"
    model.write_text(
        """import torch
from torch import nn

class Act(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)
""",
        encoding="utf-8",
    )
    for strict in ("exact", "algebraic"):
        report: Record = compile_files(
            model,
            stage="optimize",
            entry="Act",
            inputs={"x": {"shape": [64, 128], "dtype": "fp32", "device": "cuda"}},
            semantics=strict,
            profile={"F_fp32": 1e14, "F_sfu": 1e10, "BW": 1e13, "launch_us": 2.0},
        )
        choices = report["optimization"]["functions"][0]["gpu_choices"]
        for choice in choices:
            assert all(arm["name"] != "fuse_sfu_fma" for arm in choice["alternatives"])


def test_sfu_approx_cuda_and_triton_source_zero_sfu_and_live_accuracy(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.3")
    for op in _SFU_OPS:
        prog = Kernel("pointwise", ("x",), (Instruction(op, (0,)),), approx_sfu=True).native()
        cuda_src: str = emission.emit_launcher(prog, emission.Backend.CUDA, f"{op}_approx")
        assert "fmaf(" in cuda_src
        for tok in _BANNED_CUDA_SFU:
            assert tok not in cuda_src, (op, tok)
        triton_src: str = emission.emit_launcher(prog, emission.Backend.TRITON, f"{op}_approx")
        assert "tl.fma(" in triton_src
        for tok in _BANNED_TRITON_SFU:
            assert tok not in triton_src, (op, tok)

    code: str = emission.kernel_preamble(emission.Backend.TRITON) + "\n".join(
        emission.emit_launcher(
            Kernel("pointwise", ("x",), (Instruction(op, (0,)),), approx_sfu=True).native(),
            emission.Backend.TRITON,
            op,
        )
        for op in _SFU_OPS
    )
    replay: Path = tmp_path / "sfu_approx_replay.py"
    replay.write_text(
        code
        + """
import torch
from torch.nn import functional as F

x_fin = torch.cat((
    torch.linspace(-10.0, 10.0, 1025, dtype=torch.float32),
    torch.tensor([-1000.0, -50.0, -0.0, 0.0, 50.0, 1000.0], dtype=torch.float32),
))
refs = {
    "tanh": (_launch_tanh, torch.tanh(x_fin)),
    "sigmoid": (_launch_sigmoid, torch.sigmoid(x_fin)),
    "silu": (_launch_silu, F.silu(x_fin)),
    "gelu": (_launch_gelu, F.gelu(x_fin, approximate="none")),
    "gelu_tanh": (_launch_gelu_tanh, F.gelu(x_fin, approximate="tanh")),
}
for name, (launch, ref) in refs.items():
    out = launch((x_fin,), 64, 4)
    assert torch.isfinite(out).all(), name
    err = float((out - ref).abs().max().item())
    assert err <= 1.05e-3, (name, err)

# Verify NaN propagation and +/-inf asymptotic tails.
edges = torch.tensor([-float("inf"), float("inf"), float("nan")], dtype=torch.float32)
expected_edges = {
    "tanh": (_launch_tanh, [-1.0, 1.0]),
    "sigmoid": (_launch_sigmoid, [0.0, 1.0]),
    "silu": (_launch_silu, [0.0, float("inf")]),
    "gelu": (_launch_gelu, [0.0, float("inf")]),
    "gelu_tanh": (_launch_gelu_tanh, [0.0, float("inf")]),
}
for name, (launch, tails) in expected_edges.items():
    out = launch((edges,), 64, 4)
    assert out[0].item() == tails[0], (name, out[0].item())
    assert out[1].item() == tails[1], (name, out[1].item())
    assert torch.isnan(out[2]).item(), (name, out[2].item())
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(replay)],
        check=True,
        env={**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""},
    )


def test_sfu_approx_offline_ptx_has_zero_sfu_instructions(tmp_path: Path) -> None:
    pytest.importorskip("triton", minversion="3.4")
    approx_code: str = emission.kernel_preamble(emission.Backend.TRITON) + "\n".join(
        emission.emit_launcher(
            Kernel("pointwise", ("x",), (Instruction(op, (0,)),), approx_sfu=True).native(),
            emission.Backend.TRITON,
            f"approx_{op}",
        )
        for op in _SFU_OPS
    )
    exact_code: str = "\n".join(
        emission.emit_launcher(
            Kernel("pointwise", ("x",), (Instruction(op, (0,)),), approx_sfu=False).native(),
            emission.Backend.TRITON,
            f"exact_{op}",
        )
        for op in ("sigmoid", "tanh")
    )
    script: Path = tmp_path / "ptx_sfu_audit.py"
    script.write_text(
        approx_code
        + "\n"
        + exact_code
        + f"""
import re
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sfu_re = re.compile({_PTX_SFU_RE.pattern!r})
target = GPUTarget("cuda", 80, 32)
for key, kernel in list(globals().items()):
    if not key.startswith("_kernel_"):
        continue
    sig = {{
        arg: "*fp32" if arg.startswith("x") or arg == "out" else ("constexpr" if arg == "BLOCK" else "i32")
        for arg in kernel.arg_names
    }}
    compiled = triton.compile(
        ASTSource(kernel, sig, constexprs={{"BLOCK": 64}}),
        target=target,
        options={{"enable_fp_fusion": False}},
    )
    ptx = compiled.asm["ptx"]
    sfu_hits = sfu_re.findall(ptx)
    if key.startswith("_kernel_approx_"):
        assert not sfu_hits, (key, sfu_hits)
        assert "fma.rn.f32" in ptx, key
    else:
        assert sfu_hits, f"expected SFU instruction in exact control {{key}}"
""",
        encoding="utf-8",
    )
    subprocess.run(
        [sys.executable, str(script)],
        check=True,
        env={
            **os.environ,
            "TRITON_INTERPRET": "0",
            "TRITON_CACHE_DIR": str(tmp_path / "triton_cache"),
        },
    )


def test_source_planner_selects_sfu_fma_only_when_sfu_bound(tmp_path: Path) -> None:
    model: Path = tmp_path / "chain.py"
    model.write_text(
        """import torch
from torch import nn

class SfuChain(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)
""",
        encoding="utf-8",
    )
    inputs: Record = {"x": {"shape": [256, 512], "dtype": "fp32", "device": "cuda"}}

    # 1. Untimed numerical planning must not pick approx structurally.
    untimed: Record = compile_files(
        model, stage="optimize", entry="SfuChain", inputs=inputs, semantics="numerical"
    )
    (u_choice,) = untimed["optimization"]["functions"][0]["gpu_choices"]
    assert u_choice["decision"]["selected"] != "fuse_sfu_fma"

    # 2. Memory-bound target: removing SFU work cannot lower HBM wall.
    mem_bound: Record = compile_files(
        model,
        stage="optimize",
        entry="SfuChain",
        inputs=inputs,
        semantics="numerical",
        profile={"F_fp32": 1e14, "F_sfu": 1e15, "BW": 500e9, "launch_us": 2.0, "sm_count": 64},
    )
    (m_choice,) = mem_bound["optimization"]["functions"][0]["gpu_choices"]
    assert m_choice["decision"]["selected"] == "original"

    # 3. SFU-bound target: unified physical planner selects fuse_sfu_fma and emits 0-SFU code.
    out_dir: Path = tmp_path / "exported"
    sfu_bound: Record = compile_files(
        model,
        stage="optimize",
        entry="SfuChain",
        inputs=inputs,
        semantics="numerical",
        backend="triton",
        profile={"F_fp32": 1e14, "F_sfu": 1e10, "BW": 1e13, "launch_us": 2.0, "sm_count": 64},
        emit_source=out_dir,
    )
    (s_choice,) = sfu_bound["optimization"]["functions"][0]["gpu_choices"]
    assert s_choice["decision"]["selected"] == "fuse_sfu_fma"
    helpers = list(out_dir.glob("_proofline_gpu_*.py"))
    assert helpers
    helper_text = helpers[0].read_text(encoding="utf-8")
    assert "tl.fma(" in helper_text
    assert "tl.sigmoid(" not in helper_text
    assert "tl.exp(" not in helper_text


def test_multi_op_chain_and_gemm_epilogue_sfu_fma_end_to_end(tmp_path: Path) -> None:
    model: Path = tmp_path / "chain_and_gemm.py"
    model.write_text(
        """import torch
from torch import nn
from torch.nn import functional as F

class Chain(nn.Module):
    def forward(self, x, y):
        return torch.tanh(torch.sigmoid(x + y))

class LinearSilu(nn.Module):
    def forward(self, x, w):
        return F.silu(x @ w)
""",
        encoding="utf-8",
    )
    sfu_profile: Record = {
        "F_fp32": 1e14,
        "F_sfu": 1e10,
        "BW": 1e13,
        "launch_us": 2.0,
        "sm_count": 64,
    }

    # Multi-op fused pointwise chain: fuse_sfu_fma beats exact fuse under SFU wall.
    chain_dir: Path = tmp_path / "chain_out"
    chain_rep: Record = compile_files(
        model,
        stage="optimize",
        entry="Chain",
        inputs={
            "x": {"shape": [128, 256], "dtype": "fp32", "device": "cuda"},
            "y": {"shape": [128, 256], "dtype": "fp32", "device": "cuda"},
        },
        semantics="numerical",
        backend="triton",
        profile=sfu_profile,
        emit_source=chain_dir,
    )
    (chain_choice,) = chain_rep["optimization"]["functions"][0]["gpu_choices"]
    assert chain_choice["decision"]["selected"] == "fuse_sfu_fma"
    chain_helper = next(chain_dir.glob("_proofline_gpu_*.py")).read_text(encoding="utf-8")
    assert "tl.fma(" in chain_helper
    assert "tl.sigmoid(" not in chain_helper
    assert "libdevice.tanh(" not in chain_helper

    # GEMM + SiLU epilogue: linear_epilogue_sfu_fma enters candidate pool and wins when SFU-bound.
    gemm_dir: Path = tmp_path / "gemm_out"
    gemm_rep: Record = compile_files(
        model,
        stage="optimize",
        entry="LinearSilu",
        inputs={
            "x": {"shape": [64, 64], "dtype": "fp32", "device": "cuda"},
            "w": {"shape": [64, 64], "dtype": "fp32", "device": "cuda"},
        },
        semantics="numerical",
        backend="triton",
        profile={"F": 1e14, "F_fp32": 1e14, "F_sfu": 5e9, "BW": 1e13, "launch_us": 2.0, "sm_count": 64},
        emit_source=gemm_dir,
    )
    (gemm_choice,) = gemm_rep["optimization"]["functions"][0]["gpu_choices"]
    assert gemm_choice["decision"]["selected"] == "fuse_sfu_fma"
    gemm_helper = next(gemm_dir.glob("_proofline_gpu_*.py")).read_text(encoding="utf-8")
    assert "tl.dot(" in gemm_helper
    assert "tl.fma(" in gemm_helper
    assert "tl.sigmoid(" not in gemm_helper

