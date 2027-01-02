"""Exercise both generated entry points, not just the selected PyTorch tree."""

import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from weakref import ref

import pytest
import torch

import proofline as pl


def _operands(equation, sizes):
    generator = torch.Generator().manual_seed(42)
    return [
        torch.randn([sizes[i] for i in term], generator=generator, dtype=torch.float64)
        for term in equation.split("->")[0].split(",")
    ]


@pytest.mark.parametrize(
    ("equation", "scope"),
    [
        ("mk,kn->mn", "full_contraction"),
        ("mk,kn->nm", "template_only"),
        ("ab,ac->bc", "template_only"),
        ("ij,jk->", "template_only"),
        ("ij->ji", "template_only"),
        ("ii->i", "template_only"),
        ("ijk,jr,kr->ir", "template_only"),
    ],
)
def test_generated_runner_and_dominant_step_have_distinct_abis(
    tmp_path: Path, equation: str, scope: str
) -> None:
    sizes = {i: 2 + ord(i) % 5 for i in equation if i.isalpha()}
    result = pl.synthesize_einsum_kernel(equation, sizes, "h100", dtype="bf16")
    source = tmp_path / "einsum.py"
    source.write_text(result["code"], encoding="utf-8")
    module = run_path(str(source))
    assert module["MATRIX_KERNEL_SCOPE"] == result["matrix_kernel_scope"] == scope
    for name, expression in [
        ("run_left_to_right_einsum", equation),
        ("run_optimal_einsum", equation),
        ("launch_hbl_dominant_contraction", result["dominant_contraction"]),
    ]:
        args = _operands(expression, sizes)
        actual = module[name](*args)
        torch.testing.assert_close(actual, torch.einsum(expression, *args))


@pytest.mark.parametrize("entry", ["run_left_to_right_einsum", "run_optimal_einsum"])
def test_generated_tree_drops_consumed_factors(tmp_path, monkeypatch, entry):
    equation = "ab,bc,cd,de,ef,fg->ag"
    sizes = dict(zip("abcdefg", (2, 3, 5, 7, 11, 13, 17), strict=True))
    plan = pl.synthesize_einsum_kernel(equation, sizes, "h100", dtype="fp32")
    source = tmp_path / "chain.py"
    source.write_text(plan["code"], encoding="utf-8")
    run = run_path(str(source))[entry]
    args = _operands(equation, sizes)
    einsum = torch.einsum
    consumed = []
    live = []

    def observe(expr, *factors):
        # The result and its inputs coexist; inputs consumed by an earlier
        # step should no longer be kept alive by the generated Python frame.
        result = einsum(expr, *factors)
        live.append([i for i, item in enumerate(consumed) if item() is not None])
        consumed.extend(ref(x) for x in factors if all(x is not a for a in args))
        return result

    monkeypatch.setattr(torch, "einsum", observe)
    torch.testing.assert_close(run(*args), einsum(equation, *args))
    assert len(consumed) == len(args) - 2
    assert live == [[] for _ in range(len(args) - 1)]


def test_timed_matrix_entry_cannot_measure_the_cpu_fallback(tmp_path: Path) -> None:
    equation = "ab,bc->ac"
    sizes = {"a": 3, "b": 5, "c": 7}
    plan = pl.synthesize_einsum_kernel(equation, sizes, "h100", dtype="fp16")
    assert plan["dominant_inputs"] == ["t0", "t1"]
    source = tmp_path / "matrix.py"
    source.write_text(plan["code"], encoding="utf-8")
    module = run_path(str(source))
    a, b = (operand.half() for operand in _operands(equation, sizes))
    with torch.inference_mode():
        torch.testing.assert_close(
            module["launch_hbl_dominant_contraction"](a, b), a @ b
        )
        with pytest.raises(ValueError, match="Triton matrix domain"):
            module["run_hbl_matrix"](a, b)


def test_tile_hint_follows_matrix_roles_not_alphabetic_order() -> None:
    plan = pl.synthesize_einsum_kernel(
        "zm,ma->za",
        {"z": 2048, "m": 16, "a": 128},
        "h100",
        dtype="bf16",
        atomic_dims=[],
    )
    assert plan["hbl_triton_tiles"] == {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 16}


def test_a_valid_matrix_step_can_still_be_a_partial_implementation() -> None:
    plan = pl.synthesize_einsum_kernel(
        "ab,bc,cd->ad",
        {"a": 1024, "b": 1024, "c": 1, "d": 2048},
        "h100",
        dtype="bf16",
    )
    assert plan["matrix_kernel_scope"] == "dominant_step"
    steps = plan["hardware_optimal_tree"]["steps"]
    assert len(steps) > 1
    assert plan["dominant_inputs"] == list(
        max(steps, key=lambda step: step["flops"])["inputs"]
    )


def test_matrix_body_in_the_triton_cpu_interpreter(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    plan = pl.synthesize_einsum_kernel(
        "zm,ma->za", {"z": 129, "m": 17, "a": 67}, "h100", dtype="fp16"
    )
    source = tmp_path / "matrix.py"
    source.write_text(plan["code"], encoding="utf-8")
    # Bypass the public launcher's CPU fallback so the masks and K loop run.
    check = f"""
import torch
import triton
from proofline.hardware.triton_compat import patch_triton_cpu_interpreter
patch_triton_cpu_interpreter()
from matrix import proofline_hbl_einsum_kernel as kernel

torch.manual_seed(44)
m, k, n = 129, 17, 67
a = torch.randn(m, k).half()
b = torch.randn(k, n).half()
c = torch.full((m, n), float("nan"), dtype=a.dtype)
tiles = {plan["hbl_triton_tiles"]!r}
grid = (triton.cdiv(m, tiles["BLOCK_M"]) * triton.cdiv(n, tiles["BLOCK_N"]),)
kernel[grid](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(), **tiles)
ref = torch.matmul(a.double(), b.double()).half()
torch.testing.assert_close(c, ref, atol=0.01, rtol=0.001)
"""
    subprocess.run(
        [sys.executable, "-c", check],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "TRITON_INTERPRET": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
        check=True,
        timeout=90,
    )
