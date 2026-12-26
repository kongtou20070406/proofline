"""CPU and cost controls for distinguishing fast SFU math from SFU removal."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from typing import Any

import pytest

from proofline.config import use_config
from proofline.discovery import sfu_approx as sfu
from proofline.discovery.accuracy_pareto import analyze_operator_pareto
from proofline.hardware.devices import GPU_PRESETS


def _fp32_controls(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = {row["recipe_id"]: row for row in report["all_recipes"]}
    ieee, fast = rows["fp32_ieee"], rows["fp32_fast_sfu"]
    assert ieee["approx_alg"] == fast["approx_alg"] == "direct"
    assert ieee["fast_math_sfu"] is False and fast["fast_math_sfu"] is True
    return ieee, fast


@pytest.mark.parametrize(("peak", "binding"), [(1e11, "sfu"), (1e15, "memory")])
def test_fast_exp_still_charges_sfu_work(peak: float, binding: str) -> None:
    # Change the bottleneck without changing the workload or precision.
    gpu = replace(GPU_PRESETS["h100"], F_sfu=peak, sfu_approx_multiplier=4.0)
    ieee, fast = _fp32_controls(
        analyze_operator_pareto("softmax", gpu, num_rows=4096, hidden_dim=1024)
    )
    assert ieee["binding"] == fast["binding"] == binding
    assert fast["t_sfu_us"] > 0
    # The public report rounds microseconds to four decimal places.
    assert fast["t_sfu_us"] == pytest.approx(ieee["t_sfu_us"] / 4, abs=0.0001)
    for key in ("w_gflop", "q_mb", "t_compute_us", "t_memory_us"):
        assert fast[key] == ieee[key]
    assert fast["active_error"] > ieee["active_error"]
    if binding == "sfu":
        assert fast["t_total_us"] < ieee["t_total_us"]
    else:
        assert fast["t_total_us"] == ieee["t_total_us"]
        assert not fast["on_pareto_frontier"]


def test_fast_exp_noise_is_isolated_from_ieee_reference() -> None:
    def measure(units: int) -> tuple[dict[str, Any], dict[str, Any]]:
        with use_config(
            {"catalogs": {"precision_probes": {"sampling": {"sfu_error_units": units}}}}
        ):
            return _fp32_controls(
                analyze_operator_pareto(
                    "softmax", "h100", num_rows=8, hidden_dim=37, seed=17,
                    verify_cpu=True, error_mode="empirical_rms",
                )
            )

    # Amplify the simulated perturbation to make a silent direct fallback obvious.
    ieee, fast = measure(0)
    reference, perturbed = measure(2**16)
    assert ieee["empirical_cpu"] == fast["empirical_cpu"] == reference["empirical_cpu"]
    assert reference["active_error"] < 1e-6
    assert perturbed["active_error"] == perturbed["empirical_cpu"]["rms_rel_err"]
    assert perturbed["active_error"] > 1e-4
    assert perturbed["t_total_us"] == fast["t_total_us"]


def test_fma_resolves_binary64_midpoint_double_rounding() -> None:
    # The exact product is halfway between two FP32 numbers. The addend
    # disappears in binary64, but decides which FP32 neighbor wins.
    a, b = 1.0 + 2.0**-23, 1.5
    midpoint = a * b
    assert midpoint + 2.0**-70 == midpoint - 2.0**-70
    assert sfu._fma32(a, b, -(2.0**-70)) == 1.5 + 2.0**-23
    assert sfu._fma32(a, b, 2.0**-70) == 1.5 + 2.0**-22


def test_horner_split_replays_both_sides_without_native_fallback() -> None:
    plan = sfu.synthesize_sfu_approx("exp", (-8, 0), degree=4, segments=2, samples=256)
    knot = plan.knot
    assert knot is not None
    assert plan.instruction_counts == dict(fma=4, add=1, compare=1, select=6, sfu=0)
    for x, piece in [(sfu._neighbor(knot, -1), 0), (knot, 1), (sfu._neighbor(knot, 1), 1)]:
        assert plan.evaluate(x) == plan.pieces[piece].evaluate(x)
        assert abs(plan.evaluate(x) - math.exp(x)) <= plan.max_abs_error
    with pytest.raises(ValueError, match="outside"):
        plan.evaluate(0.01)


@pytest.mark.parametrize("fn, domain", [
    ("log", (0, 2)), ("sqrt", (-1, 1)), ("rsqrt", (0, 2)),
    ("reciprocal", (-1, 2)), ("exp", (0, 100)), ("tanh", (1, 1 + 2**-30)),
    ("tanh", (2, 1)), ("tanh", (0, math.inf)),
])
def test_invalid_or_collapsed_fp32_domain(fn: str, domain: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        sfu.synthesize_scalar_approx(fn, domain=domain)


@pytest.mark.parametrize("options", [
    {"max_degree": 1}, {"cert_grid_n": 0}, {"max_abs_err": math.nan},
    {"max_abs_err": 0}, {"families": []}, {"families": ["native"]},
])
def test_bad_search_request(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        sfu.synthesize_scalar_approx("tanh", **options)


def test_reference_never_probed_beyond_closed_domain() -> None:
    def target(x: float) -> float:
        assert 0 <= x <= 1
        return 2 * x + 1

    with pytest.raises(ValueError, match="explicit domain"):
        sfu.synthesize_scalar_approx(target)
    plan = sfu.synthesize_scalar_approx(
        target, domain=(0, 1), families=["estrin_poly"], cert_grid_n=128
    )["best_gpu"]
    assert plan["meets_eps"]
    with pytest.raises(ValueError, match="outside"):
        sfu.eval_approx_scalar(plan, -(2**-149))

    # Only the certification grid contains the smallest positive subnormal.
    with pytest.raises(ValueError, match="finite FP32"):
        sfu.synthesize_scalar_approx(
            lambda x: math.nan if x == 2**-149 else x,
            domain=(0, 1), families=["estrin_poly"],
        )


def test_endpoints_use_the_fitted_function_and_tails_start_one_ulp_later() -> None:
    plan = sfu.synthesize_scalar_approx(
        "tanh", domain=(-1, 1), families=["estrin_poly"], cert_grid_n=512
    )["best_gpu"]
    assert plan["meets_eps"]
    for sign in (-1, 1):
        assert sfu.eval_approx_scalar(plan, sign) == pytest.approx(math.tanh(sign), abs=1e-3)
        assert sfu.eval_approx_scalar(plan, sfu._neighbor(sign, sign)) == sign


def test_split_estrin_json_and_fp32_seams() -> None:
    report = sfu.synthesize_scalar_approx(
        "gelu", max_degree=4, families=["estrin_poly"], cert_grid_n=512
    )
    plan = json.loads(json.dumps(report, allow_nan=False))["best_gpu"]
    assert plan["knot"] is not None
    assert plan["sfu_ops"] == 0 and plan["meets_eps"]
    grid = sfu._cert_grid(*plan["domain"], 512, plan["knot"])
    for knot in (plan["knot"], -plan["knot"]):
        assert {knot, sfu._neighbor(knot, -1), sfu._neighbor(knot, 1)} <= set(grid)
    errors = {
        x: abs(sfu.eval_approx_scalar(plan, x) - 0.5 * x * math.erfc(-x / math.sqrt(2)))
        for x in grid
    }
    assert len(errors) == plan["cert_grid_n"]
    assert errors[plan["worst_x"]] == max(errors.values()) == plan["max_abs_err"]
    assert plan["rms_err"] == pytest.approx(math.sqrt(sum(e * e for e in errors.values()) / len(grid)))


def test_pade_checks_the_rounded_coordinate_not_just_the_nominal_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The center rounds down to 1, mapping the right endpoint to t=2.
    # Q=1-t/2 has margin 0.5 on [-1,1] but vanishes at that endpoint.
    def misleading_fit(*args: Any) -> tuple[tuple[float, ...], tuple[float, ...], float]:
        return (1.0, 1.0), (1.0, -0.5), 0.5

    monkeypatch.setattr(sfu, "_fit_pade_sk", misleading_fit)
    with pytest.raises(RuntimeError, match="No valid approximation"):
        sfu.synthesize_scalar_approx(
            "log", domain=(1.0, 1.0 + 2**-23), families=["pade_1div"], max_degree=2,
        )


def test_varpro_inner_projection_and_inadmissible_poles() -> None:
    us = [i / 32 for i in range(33)]
    ys = [1.25 - 3 / (u + 0.75) + 0.5 / (u + 3) for u in us]
    fit = sfu._varpro_pf_solve(us, ys, [0.75, 3.0], 0.1)
    assert fit is not None
    error, constant, residues, margin = fit
    assert error < 1e-8 and margin == 0.75
    assert [constant, *residues] == pytest.approx([1.25, -3, 0.5], abs=1e-6)
    for poles in ([0.75, 0.75001], [0.01, 3.0], [0.0], [math.nan]):
        assert sfu._varpro_pf_solve(us, ys, poles, 0.1) is None


def test_varpro_reduction_order_is_observable() -> None:
    plan = sfu.synthesize_scalar_approx(
        "tanh", families=["partial_fraction_varpro"], max_degree=3, cert_grid_n=256
    )["best_gpu"]
    assert plan["num_terms"] == 3
    # At x=1 denominators are 2, 4, 8. The balanced tree produces 0,
    # while the serial sum ((2**26 + 1) - 2**26) + 1 produces 1.
    plan.update(constant=2.0**26, poles=(1, 3, 7), residues=(2, -(2.0**28), 8))
    assert sfu.eval_approx_scalar(plan, 1.0) == 0.0


def test_tanh_actual_families_pass_on_independent_midpoints() -> None:
    result = sfu.synthesize_scalar_approx("tanh", cert_grid_n=512)
    plans = result["best_by_family"]
    assert set(plans) == set(sfu.APPROX_FAMILIES)
    assert result["best_gpu"]["family"] == "estrin_poly"
    assert plans["pade_1div"]["pole_margin"] >= 0.05
    pf = plans["partial_fraction_varpro"]
    assert pf["pole_margin"] == min(pf["poles"]) > 0
    assert len(set(pf["poles"])) == len(pf["residues"]) == pf["num_terms"]
    for p in plans.values():
        assert p["meets_eps"] and p["provenance"] == "CERTIFIED_GRID_LINF_FP32"
        xs = [sfu._f32(-5 + 10 * (i + 0.5) / 1009) for i in range(1009)]
        assert max(abs(sfu.eval_approx_scalar(p, x) - math.tanh(x)) for x in xs) <= 1e-3


def test_tight_budget_returns_real_misses_without_exceeding_degree_cap() -> None:
    result = sfu.synthesize_scalar_approx("tanh", max_degree=2, max_abs_err=1e-12, cert_grid_n=256)
    assert len(result["plans"]) == 3
    for p in result["plans"]:
        assert p["degree_p"] + p["degree_q"] <= 2
        assert not p["meets_eps"] and p["max_abs_err"] > 1e-12
    closest = min(result["plans"], key=lambda p: p["max_abs_err"])
    assert result["best_gpu"] == result["best_npu"] == closest
    assert result["recommended_gpu"] is None and result["recommended_npu"] is None


@pytest.mark.parametrize("fn", ["exp", "exp2", "gelu", "silu", "sigmoid", "tanh", "ln", "atan", "rsqrt"])
def test_all_nine_builtins_pass_1e3_across_all_three_families(fn: str) -> None:
    report = sfu.synthesize_scalar_approx(fn, max_abs_err=1e-3, cert_grid_n=1024)
    assert report["recommended_gpu"] is not None and report["recommended_gpu"]["meets_eps"]
    assert report["recommended_npu"] is not None and report["recommended_npu"]["meets_eps"]
    for fam in sfu.APPROX_FAMILIES:
        plan = report["best_by_family"][fam]
        assert plan["meets_eps"], f"{fn}/{fam} missed 1e-3: {plan['max_abs_err']}"
        assert plan["max_abs_err"] <= 1e-3
        if fam != "estrin_poly":
            assert plan["pole_margin"] >= 0.05


def test_exp_does_not_substitute_another_family_for_a_varpro_miss() -> None:
    report = sfu.synthesize_scalar_approx(
        "exp", families=["partial_fraction_varpro"], max_degree=2, cert_grid_n=256
    )
    plan = report["best_gpu"]
    assert plan["family"] == "partial_fraction_varpro" and not plan["meets_eps"]
    assert plan["sfu_ops"] == 2 and plan["pole_margin"] > 0
    x = plan["worst_x"]
    assert abs(sfu.eval_approx_scalar(plan, x) - math.exp(x)) == plan["max_abs_err"]


@pytest.mark.parametrize("fn", ["tanh", "gelu", "cos", "exp", "sigmoid"])
def test_torch_replay_and_emitted_operations(fn: str) -> None:
    import torch

    plans = sfu.synthesize_scalar_approx(fn, max_degree=3, cert_grid_n=128)["plans"]
    assert len(plans) == 3
    for plan in plans:
        lo, hi = plan["domain"]
        probes = torch.linspace(lo, hi, 97).tolist()
        if plan["tail_clamp"] != "none":
            probes.extend([lo - 1, hi + 1])
        if plan["knot"] is not None:
            k = plan["knot"]
            probes.extend([sfu._neighbor(k, -1), k, sfu._neighbor(k, 1)])
        x = torch.tensor(probes, dtype=torch.float32)
        reference = torch.tensor([sfu.eval_approx_scalar(plan, v) for v in x.tolist()])
        torch.testing.assert_close(sfu.eval_approx_torch(plan, x), reference, atol=2e-6, rtol=1e-6)

        expr = sfu.emit_triton_approx_expr(plan, var="inputs")
        calls = [
            ast.unparse(node.func) for node in ast.walk(ast.parse(expr, mode="eval"))
            if isinstance(node, ast.Call)
        ]
        assert "inputs" in expr
        assert set(calls) <= {"tl.minimum", "tl.maximum", "tl.abs", "tl.where", "tl.fma", "tl.div_rn"}
        expected = {"estrin_poly": 0, "pade_1div": 1, "partial_fraction_varpro": plan["num_terms"]}
        assert calls.count("tl.div_rn") == plan["sfu_ops"] == expected[plan["family"]]
        if plan["family"] == "estrin_poly":
            assert "tl.fma" in calls


@pytest.mark.parametrize("peak, binding", [(1e11, "sfu"), (1e15, "memory")])
def test_roofline_uses_execution_cost_and_keeps_accuracy_separate(peak: float, binding: str) -> None:
    gpu = replace(GPU_PRESETS["h100"], F_sfu=peak, sfu_approx_multiplier=4.0)
    report = sfu.compare_scalar_approx_on_gpu(
        "tanh", gpu, max_degree=2, max_abs_err=1e-12, n_elements=1024
    )
    rows = {row["method"]: row for row in report["rows"]}
    assert rows["fast_exp2_sfu"]["binding"] == binding
    assert rows["fast_exp2_sfu"]["provenance"] == "ASSUMED_BASELINE_ERROR"
    assert not any(row["meets_eps"] for row in rows.values())
    assert report["admissible_methods"] == []
    assert report["recommended_method"] is None
    assert report["recommended_speedup_vs_fast_sfu"] == 1.0
    assert "removes" not in report["regime_note"]
    assert rows["estrin_poly"]["t_sfu_us"] == 0
    assert rows["pade_1div"]["t_sfu_us"] == pytest.approx(1024e6 / peak)
    assert rows["partial_fraction_varpro"]["t_sfu_us"] == pytest.approx(2 * 1024e6 / peak)
    if binding == "memory":
        assert all(row["speedup_vs_fast_sfu"] == 1.0 for row in rows.values())
    else:
        assert rows["estrin_poly"]["speedup_vs_fast_sfu"] > 1.0
