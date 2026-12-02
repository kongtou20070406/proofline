"""Regression tests for Proofline v1.5 ergonomics, safety fixes, and built-in wheel reuse."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from proofline import (
    GPU_PRESETS,
    advise_torch_graph,
    analyze,
    analyze_training_saturation,
    compare_models,
    diagnose,
    print_compare,
)
from proofline.cli import parse_input_spec
from proofline.custom_ops import cast_module_for_meta

ROOT = Path(__file__).resolve().parents[1]


def test_zero_copy_meta_clone_preserves_weight_tying_and_caller() -> None:
    class _TiedLM(nn.Module):
        def __init__(self, vocab: int = 256, d: int = 64) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab, d)
            self.head = nn.Linear(d, vocab, bias=False)
            self.head.weight = self.embed.weight

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.head(self.embed(input_ids))

    mod = _TiedLM()
    w_before = mod.embed.weight.detach().clone()
    m_meta = cast_module_for_meta(mod, torch.bfloat16)

    # 1. All cloned tensors are on meta, weight tying is preserved identically
    assert m_meta.embed.weight.device.type == "meta"
    assert m_meta.embed.weight.dtype == torch.bfloat16
    assert m_meta.head.weight is m_meta.embed.weight
    # 2. Caller module was never mutated
    assert mod.embed.weight.device.type == "cpu"
    assert mod.embed.weight.dtype == torch.float32
    assert torch.equal(mod.embed.weight, w_before)

    # 3. Tracing with `int64` token IDs succeeds cleanly
    ids = torch.empty((2, 32), device="meta", dtype=torch.long)
    rep = analyze(mod, ids, GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    assert rep["ok"] is True
    assert rep["W_GFLOP"] > 0.0


def test_failed_model_sorts_last_prints_error_and_dynamic_col_width(capsys) -> None:
    good = nn.Linear(64, 64)

    class _AlwaysFails(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("intentional_shape_mismatch_marker")

    models = {
        "broken_zero_time_model": _AlwaysFails(),
        "very_long_custom_transformer_block_v2": good,
    }
    rows = print_compare(models, (2, 64), GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    out = capsys.readouterr().out

    # Successful model MUST rank #1 (`1.00x`), broken model MUST rank last (`ERR`) and print error
    assert rows[0]["name"] == "very_long_custom_transformer_block_v2"
    assert rows[0]["ok"] is True and abs(rows[0]["vs_best"] - 1.0) < 1e-6
    assert rows[1]["name"] == "broken_zero_time_model"
    assert rows[1]["ok"] is False
    assert "very_long_custom_transformer_block_v" in out  # Not truncated to 16 chars
    assert "ERR" in out
    assert "intentional_shape_mismatch_marker" in out


def test_parse_input_spec_multi_tensor_typed_and_kwargs() -> None:
    assert parse_input_spec("1,256,512") == (1, 256, 512)

    t_long = parse_input_spec("2,128:long")
    assert torch.is_tensor(t_long) and t_long.shape == (2, 128) and t_long.dtype == torch.int64

    t_pair = parse_input_spec("1,40;1,24,6", default_dtype="bf16")
    assert isinstance(t_pair, tuple) and len(t_pair) == 2
    assert t_pair[0].shape == (1, 40) and t_pair[0].dtype == torch.bfloat16
    assert t_pair[1].shape == (1, 24, 6)

    kw = parse_input_spec("obs=1,40;act=1,24,6;mask=1,24:bool")
    assert isinstance(kw, dict)
    assert kw["obs"].shape == (1, 40)
    assert kw["act"].shape == (1, 24, 6)
    assert kw["mask"].dtype == torch.bool

    mixed = parse_input_spec("1,32:int64;attention_mask=1,32:bool")
    assert isinstance(mixed, tuple) and len(mixed) == 2
    assert mixed[0][0].dtype == torch.int64
    assert mixed[1]["attention_mask"].dtype == torch.bool


def test_cli_parameterized_meta_init_llm_json_and_bundled_profiles() -> None:
    # 1. Bundled `proofline/profiles/*.json` stay byte-identical to root `profiles/*.json`
    for root_prof in (ROOT / "profiles").glob("*.json"):
        pkg_prof = ROOT / "proofline" / "profiles" / root_prof.name
        assert pkg_prof.is_file(), f"Missing bundled profile {pkg_prof}"
        assert pkg_prof.read_text(encoding="utf-8") == root_prof.read_text(encoding="utf-8")

    # 2. Parameterized CLI `--model "torch.nn:Linear(32768, 32768)"` instantiates on meta (0 RAM!) + `--json`
    p_meta = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "--model", "torch.nn:Linear(32768, 32768)",
            "--input", "1,32768",
            "--gpu", "apple-m4-pro",
            "--dtype", "bf16",
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data_meta = json.loads(p_meta.stdout)
    assert data_meta["compare"][0]["ok"] is True
    assert data_meta["compare"][0]["W_GFLOP"] > 2.0

    # 3. CLI `--llm qwen3.8-flash-next --moe-offload --json`
    p_llm = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "--llm", "qwen3.8-flash-next",
            "--gpu", "rtx5090_measured",
            "--moe-offload",
            "--prompt-len", "4096",
            "--gen-len", "64",
            "--json",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data_llm = json.loads(p_llm.stdout)
    assert data_llm["generation"]["backbone_params_B"] > 120.0
    assert data_llm["moe_offload"]["ceiling_cpu_expert_hybrid_tok_per_s"] > 50.0

    # 4. CLI `--train-saturate` defaults to readable summary (NOT raw JSON)
    p_sat = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "--model", "examples/quickstart_models.py:mlp_block",
            "--input", "8,64,512",
            "--gpu", "rtx5090_measured",
            "--dtype", "bf16",
            "--train-saturate",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[Training Saturation]" in p_sat.stdout
    assert "B_sat=" in p_sat.stdout

    # 5. CLI exits non-zero when ALL models fail tracing (genuine shape mismatch 999 != 64)
    p_err = subprocess.run(
        [
            sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli",
            "--model", "torch.nn:Linear(64, 64)",
            "--input", "2,999",
            "--gpu", "rtx5090_measured",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert p_err.returncode == 1
    assert "trace failed" in p_err.stdout


def test_diagnose_one_call_and_cudagraph_thread_local_warning() -> None:
    class _RecurrentBlock(nn.Module):
        def __init__(self, d: int = 2048) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for _ in range(6):
                h = h + torch.relu(self.lin(h))
            return h

    mod = _RecurrentBlock(d=2048)
    diag = diagnose(mod, (1, 8, 2048), gpu="apple-m4-pro", dtype="bf16", quiet=True)
    assert diag["ok"] is True
    assert diag["T_stage_fwd_us"] > 0.0
    assert diag["usable_vram_GiB"] > 0.0

    # Discrete CUDA GPU prescriptions include thread-local capture & pin_memory safety note
    sat = analyze_training_saturation(mod, (1, 8, 2048), GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    cg_presc = [p for p in sat["prescriptions"] if p["action"] == "torch_compile_and_cudagraph"]
    assert cg_presc and "thread_local" in cg_presc[0]["detail"] and "pin_memory" in cg_presc[0]["detail"]

    adv = advise_torch_graph(mod, (1, 8, 2048), GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    l2_presc = [p for p in adv["prescriptions"] if p["category"] == "recurrent_l2_residency_and_cudagraph"]
    assert l2_presc and "thread_local" in l2_presc[0]["action"] and "pin_memory" in l2_presc[0]["action"]


def test_unified_tracer_dedup_lean_utils_and_triton_do_bench() -> None:
    import contextlib
    from types import SimpleNamespace
    from unittest.mock import patch

    from proofline import measure_machine, phase_report
    from proofline.lean_utils import safe_lean_ident

    # 1. Unused legacy prototypes removed
    for legacy in ("critpath.py", "scaling.py", "opzoo.py"):
        assert not (ROOT / "proofline" / legacy).exists()

    # 2. Shared Lean identifier helper works across modules
    assert safe_lean_ident("5090-test block") == "M_5090_test_block"

    # 3. `phase_report` runs through the unified `ComputeDAG` tracer
    lin = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
    pr = phase_report(lin, (1, 64, 128), gpu=GPU_PRESETS["rtx5090_measured"], dtype="bf16")
    assert pr["跟踪路径"] == "unified_dag"
    assert pr["融合阶段数"] == 2

    # 4. `_bench_stats` delegates to `triton.testing.do_bench` on CUDA when Triton is available
    calls: list[dict] = []

    def _fake_do_bench(fn, warmup=25, rep=100, quantiles=None):
        calls.append({"warmup": warmup, "rep": rep, "quantiles": quantiles})
        return [0.40, 0.50, 0.60]  # ms

    fake_triton = SimpleNamespace(testing=SimpleNamespace(do_bench=_fake_do_bench))
    with patch.object(measure_machine, "HAS_TRITON", True), patch.object(
        measure_machine, "triton", fake_triton, create=True
    ), patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()):
        best_s, med_s, spread = measure_machine._bench_stats(
            lambda: None, dev_obj="cuda:0", use_cuda_events=True, min_window_s=0.025
        )
    assert len(calls) == 1
    assert abs(best_s - 0.0004) < 1e-9
    assert abs(med_s - 0.0005) < 1e-9
    assert abs(spread - 40.0) < 1e-6
