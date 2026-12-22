"""
subcommands -- Task-oriented verb CLI subcommands for Proofline (`check`, `fit`, `diff`,
               `gap`, `plan`, `blueprint`, `verify-ptx`, `calibrate`, `lint-triton`, `mcp`).

Dispatched seamlessly from `proofline.cli:main` whenever argv[0] is a known verb while
preserving 100% backwards compatibility with all legacy flat `--flag` invocations.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
from typing import Any


@contextlib.contextmanager
def _suppress_faketensor_logs():
    """Suppress verbose PyTorch FakeTensor stack traces during guarded CLI tracing."""
    logger = logging.getLogger("torch._subclasses.fake_tensor")
    prev_disabled = logger.disabled
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = prev_disabled

KNOWN_SUBCOMMANDS = frozenset(
    {
        "check", "fit", "diff", "gap", "plan", "cluster", "discover", "forge", "autoopt", "pareto", "blueprint", "optimize",
        "schedule", "bench", "autoloop", "locate-error", "verify-ptx", "calibrate", "lint-triton", "mcp",
    }
)


def _parse_gpu_spec(spec: str):
    from .devices import parse_device_spec

    try:
        return parse_device_spec(spec)
    except KeyError as exc:
        raise ValueError(exc.args[0] if exc.args else str(exc)) from exc


def _parse_single_gpu_spec(spec: str, *, command: str):
    gpu, n_gpu = _parse_gpu_spec(spec)
    if n_gpu != 1:
        raise ValueError(
            f"Multi-GPU spec {spec!r} (n_gpu={n_gpu}) is not supported by single-GPU {command}; "
            "pass a single GPU preset or use multi-GPU fit / plan --mode parallel|grpo."
        )
    return gpu


def _fit_quantization_sweep(
    cfg: Any,
    gpu: Any,
    *,
    num_gpus: int,
    prompt_len: int,
    gen_len: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    prefix_cache_hit_rate: float,
) -> tuple[list[dict[str, Any]], str]:
    """Run SLO-aware quantization sweep at the exact hardware scale (1 GPU vs multi-GPU cluster)."""
    from .llm_moe import LLMQuantSpec, analyze_serving_slo

    eff_n_gpu = max(1, int(num_gpus))
    scope = "single_gpu" if eff_n_gpu == 1 else "multi_gpu_cluster"

    specs = [
        LLMQuantSpec("bf16", kv_dtype="bf16"),
        LLMQuantSpec("w8a16", kv_dtype="bf16", group_size=0),
        LLMQuantSpec("w4a16", kv_dtype="bf16", group_size=0),
        LLMQuantSpec("w4a16", kv_dtype="bf16", group_size=128),
        LLMQuantSpec("w4a16", kv_dtype="fp8", group_size=128),
        LLMQuantSpec("fp8", kv_dtype="fp8", group_size=0),
    ]
    rows: list[dict[str, Any]] = []
    for sp in specs:
        sr = analyze_serving_slo(
            cfg,
            gpu,
            num_gpus=eff_n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=sp,
            ttft_slo_ms=ttft_slo_ms,
            tpot_slo_ms=tpot_slo_ms,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
        )
        rows.append(
            {
                "quant_label": sr["quant_label"],
                "weight_fmt": sp.fmt,
                "kv_dtype": sp.effective_kv_dtype,
                "group_size": sp.group_size,
                "num_gpus": eff_n_gpu,
                "sweep_scope": scope,
                "tp_degree": sr["tp_degree"],
                "dp_replicas": sr["dp_replicas"],
                "fits_vram": sr["fits_vram"],
                "meets_slo": sr["meets_slo"],
                "recommended_mode": sr["recommended_mode"],
                "vram_weights_GiB": sr["vram_weights_GiB"],
                "kv_per_seq_MiB": sr["kv_per_seq_MiB"],
                "best_output_tok_per_s": sr["best_output_tok_per_s"],
                "best_usd_per_1m_output_tokens": sr["best_usd_per_1m_output_tokens"],
            }
        )
    return rows, scope


def _is_llm_like(target: str) -> bool:
    low = target.strip().lower()
    if low.endswith((".py", ".onnx", ".gguf", ".ptx")):
        return False
    if low.endswith(".json"):
        return True
    if low in (
        "qwen3.8-flash-next",
        "qwen3.5-122b-a10b",
        "qwen3-235b-a22b",
        "llama3-8b",
        "llama3-70b",
        "deepseek-v3",
        "gemma3-27b",
    ):
        return True
    if os.path.isdir(target) and os.path.isfile(os.path.join(target, "config.json")):
        return True
    if "=" in target and ":" not in target:
        return True
    if "/" in target and ":" not in target:
        return True
    return False


def _evaluate_any_target(
    target: str,
    *,
    gpu_spec: str,
    input_spec: str | None,
    dtype: str,
    prompt_len: int,
    gen_len: int,
    batch_size: int,
    quant: str,
    online: bool = False,
    meta_init: bool = True,
    prebuilt_torch: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Auto-detect target format (ONNX / GGUF / HF config or LLM preset / PyTorch module) and evaluate."""
    from .cli import _instantiate_model, _resolve_llm_config, parse_input_spec
    from .ecosystem import analyze_onnx_file
    from .llm_moe import analyze_gguf_generation, analyze_llm_generation
    from .meter import analyze

    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline check/diff")
    low = target.strip().lower()

    if low.endswith(".onnx"):
        rep = analyze_onnx_file(target, gpu=gpu, dtype=dtype)
        rep.pop("dag", None)
        return rep, "onnx"

    if low.endswith(".gguf"):
        rep = analyze_gguf_generation(
            target, gpu=gpu, prompt_len=prompt_len, gen_len=gen_len, batch_size=batch_size
        )
        return rep, "gguf"

    if _is_llm_like(target):
        cfg = _resolve_llm_config(target, allow_hub=online)
        rep = analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch_size,
            quant=quant,
        )
        return rep, "llm"

    if prebuilt_torch is not None:
        mod, inp = prebuilt_torch
    else:
        if not input_spec:
            raise ValueError(
                f"target {target!r} looks like a PyTorch module; pass --input (e.g. --input 1,256,512)"
            )
        _lbl, mod = _instantiate_model(target, meta_init=meta_init)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
    rep = analyze(mod, inp, gpu, dtype=dtype, quiet=True)
    return rep, "torch"


def _cmd_check(argv: list[str]) -> None:
    from .advisor import advise_gguf_graph, advise_torch_graph, print_graph_advice
    from .cli import _instantiate_model, _print_llm_summary, parse_input_spec
    from .reporting import render_html_report

    p = argparse.ArgumentParser(prog="proofline check", description="One-shot zero-GPU bottleneck check.")
    p.add_argument("target", help="PyTorch spec ('file.py:Model'), HF config.json/repo, LLM preset, .gguf, or .onnx")
    p.add_argument("--input", default=None, help="Input shape/spec for PyTorch models (e.g. '1,256,512')")
    p.add_argument("--gpu", default="rtx5090_measured", help="Single GPU preset (e.g. 'h200', 'rtx5090_measured') or profile .json")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--advise", action="store_true", help="include ranked optimization waterfall")
    p.add_argument("--backward", action="store_true", help="include backward-pass and rematerialization advice with --advise")
    p.add_argument("--formal-z3", action="store_true", help="verify lower bound with Z3 SMT")
    p.add_argument("--online", action="store_true", help="allow fetching config.json from HuggingFace Hub")
    p.add_argument("--html", default=None, help="write standalone interactive HTML report to path")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    low_t = a.target.strip().lower()
    is_non_torch_target = low_t.endswith((".onnx", ".gguf")) or _is_llm_like(a.target)
    if a.backward:
        if not a.advise:
            raise ValueError("--backward on 'proofline check' requires --advise")
        if is_non_torch_target:
            raise ValueError(
                "--backward on 'proofline check --advise' is only supported for PyTorch modules"
            )
    if a.formal_z3 and is_non_torch_target:
        raise ValueError(
            "--formal-z3 on 'proofline check' is only supported for PyTorch modules"
        )
    if a.advise and (low_t.endswith(".onnx") or _is_llm_like(a.target)):
        raise ValueError(
            "--advise on 'proofline check' is only supported for PyTorch modules and .gguf files"
        )

    gpu = _parse_single_gpu_spec(a.gpu, command="proofline check")
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()), _suppress_faketensor_logs():
        # Instantiate PyTorch model and input ONCE so analyze, advise, and Z3 certificate prove the exact same instance!
        shared_torch: tuple[Any, Any] | None = None
        if not is_non_torch_target:
            if not a.input:
                raise ValueError(
                    f"target {a.target!r} looks like a PyTorch module; pass --input (e.g. --input 1,256,512)"
                )
            _lbl, shared_mod = _instantiate_model(a.target, meta_init=True)
            shared_inp = parse_input_spec(a.input, default_dtype=a.dtype)
            shared_torch = (shared_mod, shared_inp)

        rep, kind = _evaluate_any_target(
            a.target,
            gpu_spec=a.gpu,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=a.batch_size,
            quant=a.quant,
            online=a.online,
            prebuilt_torch=shared_torch,
        )
        if a.backward and kind != "torch":
            raise ValueError(f"--backward on 'proofline check --advise' is only supported for PyTorch modules, got {kind}")
        if a.formal_z3 and kind != "torch":
            raise ValueError(f"--formal-z3 on 'proofline check' is only supported for PyTorch modules, got {kind}")
        if a.advise and kind not in ("torch", "gguf"):
            raise ValueError(f"--advise on 'proofline check' is only supported for PyTorch modules and .gguf files, got {kind}")

        advice_rep = None
        if a.advise:
            if kind == "torch":
                assert shared_torch is not None
                advice_rep = advise_torch_graph(
                    shared_torch[0],
                    shared_torch[1],
                    gpu=gpu,
                    dtype=a.dtype,
                    include_backward=bool(a.backward),
                )
            elif kind == "gguf":
                advice_rep = advise_gguf_graph(a.target, gpu=gpu)

        z3_rep = None
        if a.formal_z3 and kind == "torch":
            from .autodiff_bounds import dag_from_torch_module
            from .formal_prover import prove_lower_bound_z3

            assert shared_torch is not None
            dag = dag_from_torch_module(shared_torch[0], shared_torch[1], dtype=a.dtype, gpu=gpu)
            z3_rep = prove_lower_bound_z3(dag, gpu, phase="fwd")

        payload = {k: v for k, v in rep.items() if k not in ("rec",)}
        if advice_rep is not None:
            payload["prescriptions"] = advice_rep.get("prescriptions", [])
            if advice_rep.get("backward_summary") is not None:
                payload["backward_summary"] = advice_rep["backward_summary"]
        if z3_rep is not None:
            payload["z3_certificate"] = z3_rep

        if a.html:
            render_html_report(
                payload,
                out_path=a.html,
                peak_tflops=float(gpu.peak_flops(a.dtype)) / 1e12,
                bw_gbs=float(gpu.BW) / 1e9,
            )

    if a.json:
        out_json = {k: v for k, v in payload.items() if k != "stages"}
        print(json.dumps(out_json, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return

    if kind in ("llm", "gguf"):
        _print_llm_summary(rep)
    elif kind == "onnx":
        print(
            f"[ONNX] {rep['model']} on {rep['device']} ({rep['dtype']}): "
            f"nodes={rep['n_compute_nodes']} (+{rep['n_view_nodes']} views) | params={rep['total_params']/1e6:.2f}M"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_min={rep['Q_min_MB']:.2f} MB | "
            f"T_abs={rep['T_abs_floor_us']:.2f} us | T_uArch={rep['T_microarch_us']:.2f} us | "
            f"WaveEff={rep['wave_efficiency']*100:.1f}% | wall={rep['dominant_wall']}"
        )
    else:
        print(
            f"[Check] {a.target} on {gpu.name} ({a.dtype}): "
            f"T_fwd={rep['T_stage_fwd_us']:.2f} us | T_trn={rep['T_stage_train_us']:.2f} us | "
            f"T_abs={rep['T_abs_floor_fwd_us']:.2f} us | T_eag={rep['T_eager_us']:.2f} us | "
            f"binding={rep['binding']}"
        )
        print(
            f"  W={rep['W_GFLOP']:.3f} GF | Q_fused={rep['Q_fused_MB']:.2f} MB | "
            f"AI={rep['arithmetic_intensity']:.1f} FLOP/B | stages={rep['n_stages']}"
        )
    for note in rep.get("runtime_caveats", []):
        print(f"  Note: {note}")
    if advice_rep is not None:
        print_graph_advice(advice_rep)
    if z3_rep is not None:
        print(f"[Z3] proven={z3_rep['proven']} T_abs={z3_rep['T_abs_floor_us']:.2f} us core={z3_rep['unsat_core']}")
    if a.html:
        print(f"[HTML] wrote interactive report to {a.html}")


def _cmd_fit(argv: list[str]) -> None:
    from .cli import _resolve_llm_config
    from .devices import parse_device_spec
    from .ecosystem import emit_launch_configs
    from .llm_moe import (
        analyze_moe_offload_placement,
        analyze_serving_slo,
        compare_serving_economics,
        llm_quantization_sweep,
    )
    from .reporting import render_html_report

    p = argparse.ArgumentParser(
        prog="proofline fit",
        description="Size GPUs, quantizations, MoE offload, SLO Goodput, $/1M tok, and emit vLLM/SGLang/llama.cpp commands.",
    )
    p.add_argument("target", help="LLM preset, HF config.json/dir, repo ID (with --online), or key=val spec")
    p.add_argument("--gpu", default="rtx5090_measured", help="Single or Nx GPU spec, e.g. 'rtx5090_measured', '8xh200'")
    p.add_argument("--compare-gpus", default=None, help="Comma-separated device/cluster specs to rank by $/1M tok")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=512)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--ttft-slo-ms", type=float, default=1000.0)
    p.add_argument("--tpot-slo-ms", type=float, default=50.0)
    p.add_argument("--prefix-hit", type=float, default=0.0, help="Prefix/Radix cache hit rate 0.0..0.99")
    p.add_argument("--host-ram-gb", type=float, default=128.0)
    p.add_argument("--host-bw-gbs", type=float, default=90.0)
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    cfg = _resolve_llm_config(a.target, allow_hub=a.online)
    gpu, n_gpu = _parse_gpu_spec(a.gpu)
    slo = analyze_serving_slo(
        cfg,
        gpu,
        num_gpus=n_gpu,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        quant=a.quant,
        ttft_slo_ms=a.ttft_slo_ms,
        tpot_slo_ms=a.tpot_slo_ms,
        prefix_cache_hit_rate=a.prefix_hit,
    )
    sweep, sweep_scope = _fit_quantization_sweep(
        cfg,
        gpu,
        num_gpus=n_gpu,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        ttft_slo_ms=a.ttft_slo_ms,
        tpot_slo_ms=a.tpot_slo_ms,
        prefix_cache_hit_rate=a.prefix_hit,
    )
    offload = (
        analyze_moe_offload_placement(
            cfg,
            gpu,
            quant=a.quant,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            host_ram_gb=a.host_ram_gb,
            host_bw_gbs=a.host_bw_gbs,
        )
        if (cfg.is_moe and n_gpu == 1 and not slo["fits_vram"])
        else None
    )
    launch = emit_launch_configs(
        cfg,
        gpu,
        num_gpus=n_gpu,
        quant=a.quant,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        slo_report=slo,
        offload_report=offload,
        model_ref=a.target,
        host_ram_gb=a.host_ram_gb,
        host_bw_gbs=a.host_bw_gbs,
    )
    econ = None
    if a.compare_gpus:
        specs = [s.strip() for s in a.compare_gpus.split(",") if s.strip()]
        econ = compare_serving_economics(
            cfg,
            specs,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            quant=a.quant,
            ttft_slo_ms=a.ttft_slo_ms,
            tpot_slo_ms=a.tpot_slo_ms,
            prefix_cache_hit_rate=a.prefix_hit,
        )

    bundle: dict[str, Any] = {
        **slo,
        "sweep": sweep,
        "sweep_scope": sweep_scope,
        "sweep_num_gpus": n_gpu,
        "moe_offload": offload,
        "launch_configs": launch,
    }
    if econ is not None:
        bundle["economics"] = econ

    if a.html:
        render_html_report(
            bundle,
            out_path=a.html,
            title=f"Proofline Fit — {cfg.name} on {n_gpu}x{gpu.name}",
            peak_tflops=float(gpu.peak_flops("bf16")) * n_gpu / 1e12,
            bw_gbs=float(gpu.BW) * n_gpu / 1e9,
        )

    if a.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return

    print(
        f"[Fit] {cfg.name} on {n_gpu}x{gpu.name} ({slo['quant_label']}, "
        f"L0={a.prompt_len}, gen={a.gen_len}, SLO: TTFT<={a.ttft_slo_ms:.0f}ms, TPOT<={a.tpot_slo_ms:.0f}ms)"
    )
    print(
        f"  VRAM weights={slo['vram_weights_GiB']:.2f} GiB | KV/seq={slo['kv_per_seq_MiB']:.2f} MiB | "
        f"TP={slo['tp_degree']} DP={slo['dp_replicas']} | fits={slo['fits_vram']} | mode={slo['recommended_mode']}"
    )
    if slo["meets_slo"]:
        print(
            f"  Goodput={slo['best_output_tok_per_s']:.1f} out tok/s | "
            f"Cost=${slo['best_usd_per_1m_output_tokens']:.4f}/1M out tok "
            f"(fleet ${slo['fleet_hourly_usd']:.2f}/hr)"
        )
    if slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        print(
            f"  PD Split: {pd['prefill_gpus']}P + {pd['decode_gpus']}D -> "
            f"{pd['output_tok_per_s']:.1f} out tok/s (${pd['usd_per_1m_output_tokens']:.4f}/1M out tok)"
        )
    if offload is not None:
        print(
            f"  MoE Offload: pinned={offload['pinned_backbone_and_kv_GiB']:.1f} GiB | "
            f"experts={offload['routed_expert_pool_GiB']:.1f} GiB | "
            f"DDR5 ceiling={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s"
        )
    if econ is not None:
        print("\n[Serving Economics Ranking]")
        print("%-20s %4s %6s %10s %12s %12s" % ("Device", "GPUs", "SLO?", "Mode", "Out(tok/s)", "$/1M out"))
        print("-" * 70)
        for row in econ:
            print(
                "%-20s %4d %6s %10s %10.1f %12.4f"
                % (
                    row["device"][:20],
                    row["num_gpus"],
                    "yes" if row["meets_slo"] else "NO",
                    row["recommended_mode"][:10],
                    row["best_output_tok_per_s"],
                    row["best_usd_per_1m_output_tokens"],
                )
            )
    print("\n[Ready-to-Run Commands]")
    print(f"  vLLM     : {launch['vllm']}")
    print(f"  SGLang   : {launch['sglang']}")
    print(f"  llama.cpp: {launch['llama_cpp']}")
    if a.html:
        print(f"\n[HTML] wrote interactive report to {a.html}")


def _cmd_diff(argv: list[str]) -> None:
    from .devices import parse_device_spec
    from .reporting import diff_reports, format_diff_markdown, render_html_report

    p = argparse.ArgumentParser(
        prog="proofline diff",
        description="Compare two models or GPUs and optionally fail CI on latency regressions.",
    )
    p.add_argument("target_a", help="Baseline target")
    p.add_argument("target_b", help="Candidate target")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--gpu-b", default=None, help="Optional second GPU to compare hardware A vs B")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--prompt-len", type=int, default=4096)
    p.add_argument("--gen-len", type=int, default=256)
    p.add_argument("--quant", default="w4a16")
    p.add_argument("--fail-on-regression", type=float, default=None, metavar="PCT")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu_b_spec = a.gpu_b or a.gpu
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        rep_a, _ = _evaluate_any_target(
            a.target_a,
            gpu_spec=a.gpu,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=1,
            quant=a.quant,
            online=a.online,
        )
        rep_b, _ = _evaluate_any_target(
            a.target_b,
            gpu_spec=gpu_b_spec,
            input_spec=a.input,
            dtype=a.dtype,
            prompt_len=a.prompt_len,
            gen_len=a.gen_len,
            batch_size=1,
            quant=a.quant,
            online=a.online,
        )
        la = f"{a.target_a}@{a.gpu}" if a.gpu_b else a.target_a
        lb = f"{a.target_b}@{gpu_b_spec}" if a.gpu_b else a.target_b
        d = diff_reports(rep_a, rep_b, label_a=la, label_b=lb, max_regression_pct=a.fail_on_regression)

        if a.html:
            gpu_obj = _parse_single_gpu_spec(gpu_b_spec, command="proofline diff")
            render_html_report(
                {**rep_b, "metrics": d["metrics"], "runtime_caveats": d["runtime_caveats"]},
                out_path=a.html,
                title=f"Proofline Diff — {la} vs {lb}",
                peak_tflops=float(gpu_obj.peak_flops(a.dtype)) / 1e12,
                bw_gbs=float(gpu_obj.BW) / 1e9,
            )

    if a.json:
        print(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False))
    elif a.markdown:
        print(format_diff_markdown(d), end="")
    else:
        print(f"[Diff] {la} vs {lb} | gate={'PASS' if d['gate_passed'] else 'FAIL'}")
        print("%-24s %12s %12s %10s" % ("Metric", "Baseline", "Candidate", "Delta"))
        print("-" * 62)
        for r in d["metrics"]:
            dp_txt = f"{r['delta_pct']:+9.2f}%" if r.get("delta_pct") is not None else "   n/a(0b)"
            print("%-24s %12.3g %12.3g %10s" % (f"{r['metric']} ({r['unit']})", r["baseline"], r["candidate"], dp_txt))
        for note in d["runtime_caveats"]:
            print(f"  Note: {note}")

    if not d["gate_passed"]:
        raise SystemExit(1)


def _cmd_gap(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .ecosystem import analyze_inductor_gap, get_validation_scorecard
    from .recurrent_and_gap import attribute_from_profiler_trace

    p = argparse.ArgumentParser(
        prog="proofline gap",
        description="Measured-vs-Roofline attribution, TorchInductor fusion diff, or calibration scorecard.",
    )
    p.add_argument("target", nargs="?", default=None, help="Optional PyTorch model spec for Inductor/trace diff")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--from-trace", default=None, help="Offline torch.profiler Chrome trace JSON")
    p.add_argument("--inductor-code", default=None, help="Path to TorchInductor output_code.py or debug dir")
    p.add_argument("--ncu-csv", default=None, help="Nsight Compute `ncu --csv` export file for MEASURED counter reconciliation")
    p.add_argument("--sass", default=None, help="`cuobjdump --dump-sass` / `nvdisasm` file for COMPILED SASS audit")
    p.add_argument("--inductor-cache", default=None, help="TorchInductor debug dir or `.triton/cache` tree")
    p.add_argument("--ptxas-log", default=None, help="`ptxas --verbose` log file")
    p.add_argument("--target-kernel", default=None, help="Optional kernel name to bind identity in multi-kernel NCU/SASS dumps")
    p.add_argument("--scorecard", action="store_true", help="Print calibrated Predicted-vs-Measured validation scorecard")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu = _parse_single_gpu_spec(a.gpu, command="proofline gap")
    for flag_nm, raw_val in (
        ("target", a.target),
        ("--input", a.input),
        ("--from-trace", a.from_trace),
        ("--inductor-code", a.inductor_code),
        ("--ncu-csv", a.ncu_csv),
        ("--sass", a.sass),
        ("--inductor-cache", a.inductor_cache),
        ("--ptxas-log", a.ptxas_log),
        ("--target-kernel", a.target_kernel),
    ):
        if raw_val is not None and not str(raw_val).strip():
            raise ValueError(f"proofline gap {flag_nm} must be a non-empty value")

    has_hw_artifacts = any(x is not None for x in (a.ncu_csv, a.sass, a.inductor_cache, a.ptxas_log))
    if a.target_kernel is not None and not has_hw_artifacts:
        raise ValueError(
            "proofline gap --target-kernel requires at least one hardware artifact "
            "(--ncu-csv, --sass, --inductor-cache, or --ptxas-log)"
        )
    active_modes = [
        nm
        for nm, flag in (
            ("--scorecard", bool(a.scorecard)),
            ("--inductor-code", a.inductor_code is not None),
            ("hardware_artifacts(--ncu-csv/--sass/--inductor-cache/--ptxas-log)", has_hw_artifacts),
            ("--from-trace", a.from_trace is not None),
        )
        if flag
    ]
    if len(active_modes) > 1:
        raise ValueError(f"proofline gap modes are mutually exclusive; got: {', '.join(active_modes)}")
    if a.scorecard or not active_modes:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap calibration scorecard does not accept <target> or --input; "
                "pass --inductor-code or hardware artifacts (--ncu-csv/--sass/--inductor-cache/--ptxas-log) to analyze a model."
            )
        sc = get_validation_scorecard()
        if a.json:
            print(json.dumps(sc, indent=2, ensure_ascii=False, allow_nan=False))
            return
        print(
            f"[Calibration Validation Scorecard] n={sc['n_benchmarks']} | "
            f"mean datasheet attainment={sc['mean_datasheet_attainment_pct']:.1f}% "
            f"(datasheet gap={sc['mean_datasheet_gap_pct']:.1f}%, closed by 15s calibrate)"
        )
        print("%-30s %-14s %10s %10s %10s %8s" % ("Workload", "Device", "Spec(us)", "Cal(us)", "Meas(us)", "Attain"))
        print("-" * 88)
        for r in sc["rows"]:
            print(
                "%-30s %-14s %10.1f %10.1f %10.1f %7.1f%%"
                % (
                    r["workload"][:30],
                    r["device"][:14],
                    r["T_spec_floor_us"],
                    r["T_cal_floor_us"],
                    r["T_measured_us"],
                    r["roofline_attainment_pct"],
                )
            )
        return

    if a.inductor_code:
        if not a.target or not a.input:
            raise ValueError("proofline gap --inductor-code requires <target> and --input")
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_inductor_gap(mod, inp, a.inductor_code, gpu=gpu, dtype=a.dtype)
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(
                f"[Inductor Gap] {rep['model']} on {rep['device']}: "
                f"Inductor kernels={rep['inductor_kernels']} vs Canonical G*={rep['canonical_optimal_nodes']} "
                f"(fusion breaks={rep['n_fusion_breaks']}, est gap=+{rep['est_inductor_fusion_gap_us']:.2f} us)"
            )
        return

    if has_hw_artifacts:
        from .hw_evidence import format_reconciliation_report, reconcile_hardware_evidence
        from .optimizer import optimize_module

        if bool(a.target) != bool(a.input):
            raise ValueError("proofline gap hardware reconciliation requires both <target> and --input together (or neither)")
        plan_opt: dict[str, Any] | None = None
        if a.target and a.input:
            with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()), _suppress_faketensor_logs():
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                plan_opt = optimize_module(mod, inp, gpu=gpu, dtype=a.dtype, depth="kernel")
        rep = reconcile_hardware_evidence(
            plan_opt,
            ncu_csv=a.ncu_csv,
            sass_dump=a.sass,
            inductor_cache=a.inductor_cache,
            ptxas_log=a.ptxas_log,
            device=gpu,
            target_kernel_name=a.target_kernel,
        )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_reconciliation_report(rep))
        return

    if a.from_trace is not None:
        if a.target is not None or a.input is not None:
            raise ValueError(
                "proofline gap --from-trace does not accept <target> or --input "
                "(use `proofline optimize <target> --input <spec> --from-trace <path>` for model+trace attribution)"
            )
        rep = attribute_from_profiler_trace(a.from_trace, gpu=gpu)
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))


def _cmd_plan(argv: list[str]) -> None:
    from .cli import _instantiate_model, _print_distributed_summary, _print_train_saturation_summary, _resolve_llm_config, parse_input_spec
    from .distributed import recommend_optimal_parallelism
    from .training_and_concurrency import (
        analyze_diffusion_generation,
        analyze_grpo_step,
        analyze_lora_training,
        analyze_training_saturation,
    )

    p = argparse.ArgumentParser(
        prog="proofline plan",
        description="Plan full training saturation, LoRA/QLoRA, GRPO post-training, Diffusion, or multi-GPU parallelism.",
    )
    p.add_argument("target", help="Model spec or LLM preset / HF config.json")
    p.add_argument("--mode", choices=("lora", "grpo", "train", "diffusion", "parallel", "fuse"), default="lora")
    p.add_argument("--input", default=None)
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--base-quant", default=None, help="Base weight quant for --mode lora (default nf4) or rollout quant for --mode grpo (default dtype)")
    p.add_argument("--lora-rank", type=int, default=None, help="LoRA rank (defaults to 16 for --mode lora, 0 for --mode grpo)")
    p.add_argument("--batch-size", type=int, default=None, help="Batch size / prompts_per_batch (default 4 for --mode lora|grpo)")
    p.add_argument("--seq-len", type=int, default=None, help="Sequence length (default 2048 for --mode lora; splits prompt/gen for --mode grpo)")
    p.add_argument("--prompt-len", type=int, default=None, help="Prompt length for --mode grpo (default 512)")
    p.add_argument("--gen-len", type=int, default=None, help="Generation length for --mode grpo (default 512)")
    p.add_argument("--group-size", type=int, default=None, help="GRPO group size (default 8 for --mode grpo)")
    p.add_argument("--steps", type=int, default=None, help="Denoising steps (default 28 for --mode diffusion)")
    p.add_argument("--world-size", type=int, default=None, help="Cluster GPU count (>= 1) for --mode grpo|parallel")
    p.add_argument("--train", action="store_true", help="plan in training mode for --mode fuse")
    p.add_argument("--backward", action="store_true", help="include joint forward+backward blueprint for --mode fuse")
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --mode fuse --backward",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --mode fuse --backward",
    )
    p.add_argument("--max-regs", type=int, default=None, help="per-thread register ceiling (default 128 for --mode fuse)")
    p.add_argument("--emit-tensorlean", action="store_true", help="emit Lean 4 KernelSpec skeleton for --mode fuse")
    p.add_argument("--online", action="store_true")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    _validate_mem_budget_mb(a.mem_budget_mb)
    if a.target.strip().lower().endswith(".gguf"):
        raise ValueError("GGUF targets are supported by check/fit/advise, not 'proofline plan'")

    # Strict mode-specific option validation (never silently drop incompatible flags!)
    mode_arg_rules: list[tuple[str, bool, tuple[str, ...]]] = [
        ("--base-quant", a.base_quant is not None, ("lora", "grpo")),
        ("--lora-rank", a.lora_rank is not None, ("lora", "grpo")),
        ("--batch-size", a.batch_size is not None, ("lora", "grpo")),
        ("--seq-len", a.seq_len is not None, ("lora", "grpo")),
        ("--prompt-len", a.prompt_len is not None, ("grpo",)),
        ("--gen-len", a.gen_len is not None, ("grpo",)),
        ("--group-size", a.group_size is not None, ("grpo",)),
        ("--steps", a.steps is not None, ("diffusion",)),
        ("--world-size", a.world_size is not None, ("grpo", "parallel")),
        ("--train", bool(a.train), ("fuse",)),
        ("--backward", bool(a.backward), ("fuse",)),
        ("--recompute", a.recompute is not None, ("fuse",)),
        ("--mem-budget-mb", a.mem_budget_mb is not None, ("fuse",)),
        ("--max-regs", a.max_regs is not None, ("fuse",)),
        ("--emit-tensorlean", bool(a.emit_tensorlean), ("fuse",)),
    ]
    for flag_name, was_given, allowed_modes in mode_arg_rules:
        if was_given and a.mode not in allowed_modes:
            raise ValueError(
                f"{flag_name} is only supported with --mode {'|'.join(allowed_modes)}, got --mode {a.mode}"
            )
    if a.world_size is not None and a.world_size < 1:
        raise ValueError(f"--world-size must be >= 1, got {a.world_size}")
    if a.batch_size is not None and a.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {a.batch_size}")
    if a.seq_len is not None and a.seq_len < 1:
        raise ValueError(f"--seq-len must be >= 1, got {a.seq_len}")
    if a.prompt_len is not None and a.prompt_len < 1:
        raise ValueError(f"--prompt-len must be >= 1, got {a.prompt_len}")
    if a.gen_len is not None and a.gen_len < 1:
        raise ValueError(f"--gen-len must be >= 1, got {a.gen_len}")
    if a.group_size is not None and a.group_size < 1:
        raise ValueError(f"--group-size must be >= 1, got {a.group_size}")
    if a.steps is not None and a.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {a.steps}")
    if a.max_regs is not None and a.max_regs < 16:
        raise ValueError(f"--max-regs must be >= 16, got {a.max_regs}")

    if a.mode in ("grpo", "parallel"):
        gpu, n_gpu = _parse_gpu_spec(a.gpu)
    else:
        gpu = _parse_single_gpu_spec(a.gpu, command=f"proofline plan --mode {a.mode}")
        n_gpu = 1
    if a.mode == "fuse":
        if not a.input:
            raise ValueError("--input required for --mode fuse")
        max_regs_val = 128 if a.max_regs is None else a.max_regs
        fwd_args = [
            a.target,
            "--input", a.input,
            "--gpu", a.gpu,
            "--dtype", a.dtype,
            "--max-regs", str(max_regs_val),
        ]
        if a.train:
            fwd_args.append("--train")
        if a.backward:
            fwd_args.append("--backward")
        if a.recompute is not None:
            fwd_args.extend(["--recompute", a.recompute])
        if a.mem_budget_mb is not None:
            fwd_args.append(f"--mem-budget-mb={a.mem_budget_mb}")
        if a.emit_tensorlean:
            fwd_args.append("--emit-tensorlean")
        if a.json:
            fwd_args.append("--json")
        _cmd_blueprint(fwd_args)
        return

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        if a.mode == "lora":
            lora_r = 16 if a.lora_rank is None else a.lora_rank
            if lora_r <= 0:
                raise ValueError(f"--lora-rank must be >= 1 for --mode lora, got {lora_r}")
            lora_bq = "nf4" if a.base_quant is None else a.base_quant
            lora_bs = 4 if a.batch_size is None else a.batch_size
            lora_seq = 2048 if a.seq_len is None else a.seq_len
            if _is_llm_like(a.target):
                cfg = _resolve_llm_config(a.target, allow_hub=a.online)
                rep = analyze_lora_training(
                    cfg, gpu, dtype=a.dtype, base_quant=lora_bq, rank=lora_r, batch_size=lora_bs, seq_len=lora_seq
                )
            else:
                if not a.input:
                    raise ValueError("--input required for PyTorch module LoRA planning")
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                rep = analyze_lora_training(
                    mod, gpu, example_input=inp, dtype=a.dtype, base_quant=lora_bq, rank=lora_r, batch_size=lora_bs, seq_len=lora_seq
                )
        elif a.mode == "grpo":
            grpo_lora_r = 0 if a.lora_rank is None else a.lora_rank
            if grpo_lora_r < 0:
                raise ValueError(f"--lora-rank must be >= 0 for --mode grpo, got {grpo_lora_r}")
            if a.seq_len is not None and (a.prompt_len is not None or a.gen_len is not None):
                raise ValueError("--seq-len cannot be combined with --prompt-len or --gen-len for --mode grpo")
            if a.seq_len is not None:
                if a.seq_len < 2:
                    raise ValueError(f"--seq-len must be >= 2 for --mode grpo (splits prompt+gen), got {a.seq_len}")
                grpo_prompt_len = a.seq_len // 2
                grpo_gen_len = a.seq_len - grpo_prompt_len
            else:
                grpo_prompt_len = 512 if a.prompt_len is None else a.prompt_len
                grpo_gen_len = 512 if a.gen_len is None else a.gen_len
            grpo_quant_rollout = a.base_quant if a.base_quant is not None else a.dtype
            grpo_group_size = 8 if a.group_size is None else a.group_size
            grpo_batch_size = 4 if a.batch_size is None else a.batch_size
            cfg = _resolve_llm_config(a.target, allow_hub=a.online)
            rep = analyze_grpo_step(
                cfg,
                gpu,
                num_gpus=a.world_size if a.world_size is not None else n_gpu,
                prompt_len=grpo_prompt_len,
                gen_len=grpo_gen_len,
                group_size=grpo_group_size,
                prompts_per_batch=grpo_batch_size,
                quant_rollout=grpo_quant_rollout,
                train_dtype=a.dtype,
                lora_rank=grpo_lora_r,
            )
        elif a.mode == "diffusion":
            if not a.input:
                raise ValueError("--input required for --mode diffusion")
            diff_steps = 28 if a.steps is None else a.steps
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_diffusion_generation(mod, inp, gpu=gpu, num_steps=diff_steps, dtype=a.dtype)
        elif a.mode == "parallel":
            ws = a.world_size if a.world_size is not None else (n_gpu if n_gpu > 1 else 4)
            if _is_llm_like(a.target):
                cfg = _resolve_llm_config(a.target, allow_hub=a.online)
                rep = recommend_optimal_parallelism(cfg, gpu=gpu, world_size=ws, dtype=a.dtype, phase="train")
            else:
                if not a.input:
                    raise ValueError("--input required for PyTorch module parallel recommendation")
                _lbl, mod = _instantiate_model(a.target, meta_init=True)
                inp = parse_input_spec(a.input, default_dtype=a.dtype)
                rep = recommend_optimal_parallelism(mod, inp, gpu=gpu, world_size=ws, dtype=a.dtype, phase="train")
        else:
            if not a.input:
                raise ValueError("--input required for --mode train")
            _lbl, mod = _instantiate_model(a.target, meta_init=True)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = analyze_training_saturation(mod, inp, gpu=gpu, dtype=a.dtype)

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return

    if a.mode == "lora":
        print(
            f"[{rep['mode']}] {rep['model']} on {rep['device']} (rank={rep['lora_rank']}, base={rep['base_quant']}): "
            f"trainable={rep['trainable_params_M']:.2f}M ({rep['trainable_ratio_pct']:.3f}%)"
        )
        print(
            f"  VRAM={rep['vram_total_GiB']:.2f} GiB vs Full-FT={rep['vram_full_ft_GiB']:.1f} GiB "
            f"({rep['vram_savings_vs_full_ft_x']:.1f}x smaller) | fits={rep['fits_vram']} | "
            f"step={rep['T_step_ms']:.2f} ms ({rep['tokens_per_sec_ceiling']:.0f} tok/s, {rep['binding']})"
        )
    elif a.mode == "grpo":
        pb = rep["phase_breakdown_ms"]
        print(
            f"[GRPO] {rep['model']} on {rep['num_gpus']}x{rep['device']} (B={rep['prompts_per_batch']}xG={rep['group_size']}): "
            f"step={rep['T_step_total_ms']:.1f} ms | rollout={pb['rollout_gen_ms']:.1f}ms ({rep['rollout_share_pct']:.1f}%) | "
            f"ref={pb['ref_logprob_fwd_ms']:.1f}ms | train={pb['policy_train_ms']:.1f}ms"
        )
        print(f"  Peak VRAM={rep['vram_peak_cluster_GiB']:.1f}/{rep['usable_vram_cluster_GiB']:.1f} GiB | fits={rep['fits_vram']}")
        for tip in rep["advice"]:
            print(f"  -> {tip}")
    elif a.mode == "diffusion":
        print(
            f"[Diffusion] {rep['model']} on {rep['device']} ({rep['num_steps']} steps x CFG={rep['cfg_multiplier']}): "
            f"E2E={rep['T_e2e_stage_ms']:.2f} ms (abs={rep['T_e2e_abs_ms']:.2f} ms) | "
            f"per_step={rep['T_per_step_stage_ms']:.2f} ms | binding={rep['step_binding']}"
        )
    elif a.mode == "parallel":
        _print_distributed_summary(a.target, rep, is_recommend=True)
    else:
        _print_train_saturation_summary(a.target, rep)


def _validate_mem_budget_mb(val: float | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"--mem-budget-mb must be finite and > 0, got {val}")
    return float(val)


def _cmd_blueprint(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .fusion_blueprint import plan_fusion_blueprint

    p = argparse.ArgumentParser(
        prog="proofline blueprint",
        description="Zero-GPU Roofline kernel fusion partitioner (2D SRAM Halo, FlashAttention/Decode, Min-Cut L2, Backward & Remat, Mermaid & D2K prompt).",
    )
    p.add_argument("target", help="PyTorch module spec ('file.py:Class(k=v)' or 'module:factory')")
    p.add_argument("--input", required=True, help="Input shape/spec, e.g. '2,64,128,128' or '1,1024,512'")
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--train", action="store_true", help="plan in training mode (disables eval-only static weight cache)")
    p.add_argument("--eval", dest="force_eval", action="store_true", help="force eval_mode=True even when --backward is set")
    p.add_argument("--backward", action="store_true", help="include joint forward+backward blueprint and activation rematerialization plan")
    p.add_argument(
        "--recompute",
        choices=("auto", "store_all", "recompute_cheap"),
        default=None,
        help="activation rematerialization policy for --backward (default: auto)",
    )
    p.add_argument(
        "--mem-budget-mb",
        type=float,
        default=None,
        help="saved-activation memory budget in MB (> 0) for --backward",
    )
    p.add_argument("--max-regs", type=int, default=128, help="per-thread register ceiling before cutting a fused kernel")
    p.add_argument("--mermaid", action="store_true", help="print only the Mermaid flowchart")
    p.add_argument("--d2k", action="store_true", help="print the D2K-Bench L1/L2/L3 coding-agent kernel prompt")
    p.add_argument("--emit-tensorlean", action="store_true", help="emit Lean 4 TensorLean-style KernelSpec skeleton")
    p.add_argument("--html", default=None, help="write standalone interactive HTML blueprint report to path")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.max_regs < 1 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    mem_budget_mb = _validate_mem_budget_mb(a.mem_budget_mb)
    if not a.backward and (a.recompute is not None or mem_budget_mb is not None):
        raise ValueError("--recompute and --mem-budget-mb require --backward")
    fmt_flags = [nm for nm, flag in (("--json", a.json), ("--mermaid", a.mermaid), ("--d2k", a.d2k)) if flag]
    if len(fmt_flags) > 1:
        raise ValueError(f"conflicting output format flags: {', '.join(fmt_flags)}")
    if a.emit_tensorlean and (a.mermaid or a.d2k):
        which = "--mermaid" if a.mermaid else "--d2k"
        raise ValueError(f"--emit-tensorlean cannot be combined with {which} (use --json or default human-readable output)")

    if a.train and a.force_eval:
        raise ValueError("--train and --eval cannot be combined")
    eff_bp_eval = True if a.force_eval else (not (a.train or a.backward))
    recompute_policy = a.recompute or "auto"
    gpu = _parse_single_gpu_spec(a.gpu, command="proofline blueprint")
    inp = parse_input_spec(a.input, default_dtype=a.dtype)
    with contextlib.redirect_stdout(sys.stderr), _suppress_faketensor_logs():
        _lbl, mod = _instantiate_model(a.target, meta_init=True)
        bp = plan_fusion_blueprint(
            mod,
            inp,
            gpu=gpu,
            dtype=a.dtype,
            eval_mode=eff_bp_eval,
            max_regs_per_thread=a.max_regs,
            include_backward=bool(a.backward),
            recompute_policy=recompute_policy,
            memory_budget_mb=mem_budget_mb,
            emit_tensorlean=bool(a.emit_tensorlean),
        )
    if bp.get("trace_error"):
        print(f"error: fusion blueprint trace failed: {bp['trace_error']}", file=sys.stderr)
        raise SystemExit(2)
    if a.html:
        from .reporting import render_blueprint_html_report

        render_blueprint_html_report(bp, out_path=a.html)
    if a.json:
        print(json.dumps(bp, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if a.mermaid:
        print(bp["mermaid"])
        return
    if a.d2k:
        print(bp["d2k_agent_prompt"], end="")
        return
    print(
        f"[Fusion Blueprint] {bp['model']} on {bp['device']} ({bp['dtype']}, eval={bp['eval_mode']}): "
        f"{bp['n_ops_unfused']} ops -> {bp['n_kernels_fused']} kernels | "
        f"HBM {bp['HBM_unfused_MB']:.2f} -> {bp['HBM_fused_MB']:.2f} MB ({bp['HBM_reduction_x']:.2f}x) | "
        f"est {bp['T_unfused_est_us']:.1f} -> {bp['T_fused_est_us']:.1f} us ({bp['est_speedup_x']:.2f}x)"
    )
    if bp["eval_cached_subgraphs"]:
        ec = bp["eval_cached_subgraphs"][0]
        print(f"  [Eval Cache] hoist {', '.join(ec['op_names'])} (saves {ec['saved_HBM_MB']:.2f} MB/step)")
    for kc in bp["kernels"]:
        inf_tag = " [INFEASIBLE]" if kc.get("infeasible") else ""
        print(
            f"  {kc['kernel_id']:<4} [{kc['backend']:<19}] {kc['title']}{inf_tag} | "
            f"SMEM={kc['est_smem_kb']:.1f}/{kc['smem_limit_kb']:.0f}KB regs~{kc['est_regs_per_thread']} "
            f"occ~{kc['est_occupancy_pct']:.0f}% ({kc['register_spill_risk']}) | {kc['T_fused_us']:.1f} us"
        )
    if a.backward:
        bwd_kernels = bp.get("backward_kernels") or []
        saved_acts = bp.get("saved_activations") or []
        tsum = bp.get("training_step_summary")
        acyclic_flag = tsum.get("all_kernels_acyclic", True) if isinstance(tsum, dict) else True
        print(f"\n[Backward Blueprint] {len(bwd_kernels)} kernels (recompute={recompute_policy}, acyclic={acyclic_flag})")
        for bk in bwd_kernels:
            role = bk.get("bwd_role", "bwd")
            crit = "crit" if bk.get("critical_path", True) else "parallel"
            ov = f" || {bk['overlappable_with']}" if bk.get("overlappable_with") else ""
            inf_tag = " [INFEASIBLE]" if bk.get("infeasible") else ""
            print(
                f"  {bk['kernel_id']:<10} [{bk['backend']:<22}] {bk['title']} ({role}, {crit}{ov}){inf_tag} | "
                f"SMEM={bk['est_smem_kb']:.1f}/{bk['smem_limit_kb']:.0f}KB regs~{bk['est_regs_per_thread']} "
                f"occ~{bk['est_occupancy_pct']:.0f}% ({bk['register_spill_risk']}) | {bk['T_fused_us']:.1f} us"
            )
        if isinstance(tsum, dict):
            budget_str = ""
            b_val = tsum.get("memory_budget_mb")
            if b_val is not None:
                b_fmt = f"{b_val:.2f}" if float(b_val) >= 0.01 else f"{float(b_val):.4g}"
                budget_str = f" | budget={b_fmt} MB (exceeded={tsum.get('memory_budget_exceeded', False)})"
            print(
                f"  [Saved Activations] store_all={tsum['saved_activations_store_all_mb']:.3f} MB -> "
                f"planned={tsum['saved_activations_planned_mb']:.3f} MB "
                f"(saved={tsum['activation_memory_saved_mb']:.3f} MB, extra_recompute={tsum['recompute_extra_gflop']:.4f} GF)"
                f"{budget_str}"
            )
            for sa in saved_acts:
                sh = "x".join(str(d) for d in (sa.get("shape") or ())) or "scalar"
                mb = float(sa.get("bytes", 0.0)) / 1e6
                print(f"    - {sa['tensor_id']} [{sh}] ({mb:.3f} MB): {sa['decision']} ({sa.get('reason', '')})")
            print(
                f"  [Joint Step Summary] HBM {tsum['total_hbm_unfused_mb']:.2f} -> {tsum['total_hbm_fused_mb']:.2f} MB "
                f"({tsum['total_hbm_reduction_x']:.2f}x) | "
                f"dX_crit={tsum['t_bwd_dx_critical_us']:.1f} us | dW_par={tsum['t_bwd_dw_parallel_us']:.1f} us | "
                f"bwd serial(dX+dW)={tsum['t_bwd_fused_serial_us']:.1f} us | "
                f"overlapped(dX||dW)={tsum['t_bwd_fused_overlapped_us']:.1f} us | "
                f"step {tsum['t_step_unfused_us']:.1f} -> {tsum['t_step_fused_us']:.1f} us ({tsum['est_step_speedup_x']:.2f}x)"
            )
    print("\n```mermaid\n" + bp["mermaid"] + "\n```")
    if a.emit_tensorlean:
        tl = bp.get("tensorlean_spec") or bp.get("tensorlean")
        if tl:
            print("\n```lean\n" + str(tl).rstrip() + "\n```")
    if a.html:
        print(f"\n[HTML] wrote interactive blueprint report to {a.html}")


def _cmd_verify_ptx(argv: list[str]) -> None:
    import math
    from pathlib import Path

    from .cli import load_target
    from .devices import GPU_PRESETS
    from .ptx_verify import _normalize_fp_dtype, is_ptx_file_path, verify_ptx_kernel, verify_triton_kernel

    p = argparse.ArgumentParser(
        prog="proofline verify-ptx",
        description="Static/symbolic PTX & Triton kernel verification (HB/sync/race/deadlock, Z3 bounds, FP round-off).",
    )
    p.add_argument("target", help="'.ptx' file path OR 'file.py:triton_kernel' / 'module:kernel'")
    p.add_argument("--arch", default=None, help="Target GPU arch (e.g. 'sm_90a', 'sm_100a', 'sm_120') or preset")
    p.add_argument("--max-dim", type=int, default=131072, help="Symbolic dimension bound for Z3 index/loop checks")
    p.add_argument("--dtype", default=None, help="Element dtype for Triton kernels (bf16|fp16|fp32|fp8|tf32); rejected on raw PTX")
    p.add_argument("--rtol", type=float, default=None, help="Relative numerical specification tolerance")
    p.add_argument("--atol", type=float, default=None, help="Absolute numerical specification tolerance")
    p.add_argument("--tol-mode", choices=("allclose", "scaled", "equal"), default=None, help="Tolerance comparison mode")
    p.add_argument("--input-bound", type=float, default=6.0, help="Bounded input magnitude [-B, B] for FP error bounds")
    p.add_argument("--no-z3", action="store_true", help="Disable Z3 symbolic offset/loop checks")
    p.add_argument("--perf", action="store_true", help="Also run static PTX performance/pipeline/spill audit")
    p.add_argument("--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    p.add_argument("--strict", action="store_true", help="Exit 1 on high-severity findings or fail/parse_error status")
    a = p.parse_args(argv)

    if a.max_dim <= 0:
        raise ValueError(f"--max-dim must be > 0, got {a.max_dim}")
    if a.dtype is not None:
        _normalize_fp_dtype(str(a.dtype), "--dtype")
    if not math.isfinite(a.input_bound) or a.input_bound <= 0.0:
        raise ValueError(f"--input-bound must be finite and > 0, got {a.input_bound}")
    if a.rtol is not None and (not math.isfinite(a.rtol) or a.rtol < 0.0):
        raise ValueError(f"--rtol must be finite and >= 0, got {a.rtol}")
    if a.atol is not None and (not math.isfinite(a.atol) or a.atol < 0.0):
        raise ValueError(f"--atol must be finite and >= 0, got {a.atol}")

    spec_tol: dict[str, Any] | None = None
    if a.rtol is not None or a.atol is not None or a.tol_mode is not None:
        spec_tol = {}
        if a.tol_mode is not None:
            spec_tol["mode"] = a.tol_mode
        if a.rtol is not None:
            spec_tol["rtol"] = float(a.rtol)
        if a.atol is not None:
            spec_tol["atol"] = float(a.atol)

    target_str = str(a.target).strip()
    if not target_str or "\x00" in target_str:
        raise ValueError("target must be a non-empty '.ptx' path or 'file.py:kernel' spec")

    preset_by_low = {k.lower(): k for k in GPU_PRESETS}
    sm_to_preset = {
        "sm_70": "v100",
        "sm70": "v100",
        "sm_75": "t4",
        "sm75": "t4",
        "sm_80": "a100",
        "sm80": "a100",
        "sm_89": "l40s",
        "sm89": "l40s",
        "sm_90": "h100",
        "sm90": "h100",
        "sm_90a": "h100",
        "sm90a": "h100",
        "sm_100": "b200",
        "sm100": "b200",
        "sm_100a": "b200",
        "sm100a": "b200",
        "sm_120": "rtx5090_measured",
        "sm120": "rtx5090_measured",
        "sm_120a": "rtx5090_measured",
        "sm120a": "rtx5090_measured",
    }

    use_z3 = not a.no_z3
    is_ptx_file = is_ptx_file_path(target_str)
    s_ptx = target_str.lstrip()
    while True:
        if s_ptx.startswith("/*"):
            end_c = s_ptx.find("*/", 2)
            if end_c < 0:
                break
            s_ptx = s_ptx[end_c + 2 :].lstrip()
        elif s_ptx.startswith("//"):
            nl_c = s_ptx.find("\n")
            if nl_c < 0:
                s_ptx = ""
                break
            s_ptx = s_ptx[nl_c + 1 :].lstrip()
        else:
            break
    is_raw_ptx = (
        not is_ptx_file
        and (
            "\n" in target_str
            or "\r" in target_str
            or s_ptx.startswith((".version", ".target", ".entry", ".visible", ".func", ".address_size"))
        )
    )
    if is_ptx_file or is_raw_ptx:
        if a.dtype is not None:
            raise ValueError(
                "--dtype is only supported for Triton targets; PTX instructions encode operand types directly"
            )
        if is_ptx_file:
            if not os.path.isfile(target_str):
                raise ValueError(f"PTX file not found: {target_str!r}")
            try:
                ptx_src = Path(target_str).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {target_str!r}: {exc}") from exc
        else:
            ptx_src = target_str
        ptx_arch = a.arch
        if ptx_arch is not None:
            import re as _re

            low_pa = ptx_arch.strip().lower()
            p_key = preset_by_low.get(low_pa)
            if p_key is not None and str(GPU_PRESETS[p_key].arch).startswith("sm"):
                ptx_arch = GPU_PRESETS[p_key].arch
            elif not _re.match(r"^sm_?\d+[a-z]?$", low_pa):
                # Enforce single-GPU spec (rejects multi-GPU strings like '8xh200'!)
                dev_pa = _parse_single_gpu_spec(ptx_arch, command="proofline verify-ptx")
                if str(dev_pa.arch).startswith("sm"):
                    ptx_arch = dev_pa.arch
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            rep = verify_ptx_kernel(
                ptx_src,
                arch=ptx_arch,
                spec_tol=spec_tol,
                max_dim=a.max_dim,
                use_z3=use_z3,
                input_bound=a.input_bound,
            )
            if a.perf or a.ptxas_log:
                from .ptx_perf import audit_ptx_performance

                rep["perf_audit"] = audit_ptx_performance(
                    ptx_src, arch=ptx_arch, ptxas_log=a.ptxas_log
                )
    else:
        if a.perf or a.ptxas_log:
            raise ValueError("--perf and --ptxas-log currently require a '.ptx' file or raw PTX target (not a Python Triton target)")
        triton_gpu = a.arch
        if triton_gpu is not None:
            low_arch = triton_gpu.strip().lower()
            if low_arch in sm_to_preset:
                triton_gpu = sm_to_preset[low_arch]
            elif low_arch in preset_by_low:
                triton_gpu = preset_by_low[low_arch]
            _parse_single_gpu_spec(triton_gpu, command="proofline verify-ptx")
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            fn = load_target(target_str)
            triton_dtype = "bf16" if a.dtype is None else str(a.dtype)
            rep = verify_triton_kernel(
                fn,
                dtype=triton_dtype,
                gpu=triton_gpu,
                max_dim=a.max_dim,
                use_z3=use_z3,
                spec_tol=spec_tol,
                input_bound=a.input_bound,
            )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    else:
        status = rep.get("status", "unknown")
        arch_lbl = rep.get("target_arch") or rep.get("arch") or rep.get("device") or a.arch or "auto"
        findings: list[Any] = []
        seen_f: set[str] = set()
        for item in [*(rep.get("findings") or []), *(rep.get("warnings") or [])]:
            sig = json.dumps(item, sort_keys=True, default=str) if isinstance(item, dict) else repr(item)
            if sig not in seen_f:
                seen_f.add(sig)
                findings.append(item)
        print(
            f"[Verify-PTX] {target_str} (arch={arch_lbl}) | status={status} | "
            f"findings={len(findings)} | z3={'on' if use_z3 else 'off'}"
        )
        for item in findings:
            if isinstance(item, dict):
                sev = str(item.get("severity", "info")).upper()
                code = str(item.get("code", item.get("bug_class", "CHECK")))
                msg = str(item.get("message", item.get("detail", "")))
                print(f"  [{sev} {code}] {msg}")
            else:
                print(f"  - {item}")
        perf_rep = rep.get("perf_audit")
        if isinstance(perf_rep, dict):
            print(
                f"[Perf-Audit] arch={perf_rep.get('target_arch')} | kernels={perf_rep.get('n_kernels')} | "
                f"findings={perf_rep.get('n_findings')} (high={perf_rep.get('high_severity_count')})"
            )
            for pf in perf_rep.get("findings") or []:
                print(f"  [{str(pf.get('severity', 'info')).upper()} {pf.get('code')}] {pf.get('message')}")
                if pf.get("fix"):
                    print(f"    Fix: {pf['fix']}")

    if a.strict:
        perf_rep = rep.get("perf_audit") if isinstance(rep.get("perf_audit"), dict) else {}
        findings = [
            *(rep.get("findings") or []),
            *(rep.get("warnings") or []),
            *(perf_rep.get("findings") or []),
        ]
        has_high = any(
            isinstance(f, dict) and str(f.get("severity", "")).lower() in ("high", "critical", "error")
            for f in findings
        )
        incomplete = (
            (rep.get("analysis_complete") is False)
            or (isinstance(rep.get("ptx_audit"), dict) and rep["ptx_audit"].get("analysis_complete") is False)
            or any(
                isinstance(k, dict) and k.get("analysis_complete") is False for k in (rep.get("kernels") or [])
            )
        )
        if rep.get("status") in ("fail", "parse_error", "inconclusive") or has_high or incomplete:
            raise SystemExit(1)


def _cmd_calibrate(argv: list[str]) -> None:
    from .calibrate import main as cal_main
    from .ecosystem import format_profile_submission

    if any(x == "--submit" or x.startswith("--submit=") for x in argv):
        p = argparse.ArgumentParser(prog="proofline calibrate", description="Format hardware profile for community submission.")
        p.add_argument("--submit", required=True, metavar="PROFILE_JSON")
        p.add_argument("--json", action="store_true")
        a = p.parse_args(argv)
        sub = format_profile_submission(a.submit)
        if a.json:
            print(json.dumps(sub, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(sub["github_markdown"])
            print(f"Submit URL: {sub['submit_url']}")
        return
    cal_main(argv)


def _cmd_lint_triton(argv: list[str]) -> None:
    from .cli import load_target
    from .ecosystem import lint_triton_kernel

    p = argparse.ArgumentParser(prog="proofline lint-triton", description="Static pre-GPU audit for a @triton.jit kernel.")
    p.add_argument("target", help="'file.py:kernel_fn' or 'module:kernel_fn'")
    p.add_argument("--grid", default="128", help="Comma-separated launch grid dims, e.g. '256' or '16,16'")
    p.add_argument("--block", default="", help="Comma-separated BLOCK overrides, e.g. 'BLOCK_M=128,BLOCK_N=128,BLOCK_K=32'")
    p.add_argument("--gpu", default="rtx5090_measured")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    gpu = _parse_single_gpu_spec(a.gpu, command="proofline lint-triton")
    raw_grid_parts = a.grid.split(",")
    if not a.grid.strip() or any(not part.strip() for part in raw_grid_parts):
        raise ValueError(f"--grid must be a comma-separated list of positive integers without empty entries, got {a.grid!r}")
    grid_vals: list[int] = []
    for part in raw_grid_parts:
        try:
            gv = int(part.strip())
        except ValueError as exc:
            raise ValueError(f"--grid dimension must be an integer, got {part!r}") from exc
        if gv <= 0:
            raise ValueError(f"--grid dimensions must be > 0, got {gv}")
        grid_vals.append(gv)
    grid_t = tuple(grid_vals)
    blocks: dict[str, int] = {}
    if a.block.strip():
        for part in a.block.split(","):
            p_str = part.strip()
            if not p_str or "=" not in p_str:
                raise ValueError(f"--block entries must have KEY=INT format without empty items, got {part!r}")
            k, v = p_str.split("=", 1)
            k_s, v_s = k.strip(), v.strip()
            if not k_s or not v_s:
                raise ValueError(f"--block entry has empty key or value: {part!r}")
            if k_s in blocks:
                raise ValueError(f"Duplicate --block key: {k_s!r}")
            try:
                bv = int(v_s)
            except ValueError as exc:
                raise ValueError(f"--block value for {k_s!r} must be an integer, got {v_s!r}") from exc
            if bv <= 0:
                raise ValueError(f"--block value for {k_s!r} must be > 0, got {bv}")
            blocks[k_s] = bv
    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        fn = load_target(a.target)
        rep = lint_triton_kernel(fn, grid=grid_t, block_sizes=blocks or None, dtype=a.dtype, gpu=gpu)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    print(
        f"[Triton Lint] {rep['kernel']} on {rep['device']} ({rep['dtype']}): "
        f"grid={rep['n_programs']} ({rep['waves']} waves, fill={rep['wave_efficiency']*100:.1f}%) | "
        f"SMEM={rep['est_smem_kb']:.1f}/{rep['smem_limit_kb']:.0f} KB | "
        f"AI={rep['arithmetic_intensity']:.1f} vs ridge={rep['device_ridge_ai']:.1f} | "
        f"floor={rep['T_floor_us']:.2f} us ({rep['binding']})"
    )
    for w in rep["warnings"]:
        print(f"  [{w['severity'].upper()} {w['code']}] {w['message']}")


def _cmd_optimize(argv: list[str]) -> None:
    from .cli import _instantiate_model, parse_input_spec
    from .optimizer import VALID_DEPTHS, format_optimization_plan, optimize_module

    p = argparse.ArgumentParser(
        prog="proofline optimize",
        description=(
            "Multi-layer zero-GPU low-level optimization planner: tensor layout/coalescing, "
            "SMEM bank-conflict swizzle, competitive tile/Split-K/Stream-K solver, counterfactual "
            "Pareto plans, optional Z3 schedule certificates, and narrowed Triton autotune configs."
        ),
    )
    p.add_argument("target", help="'file.py:Class(k=v)' or 'module:factory' for a PyTorch nn.Module")
    p.add_argument("--input", required=True, help="Input shape/spec e.g. '1,256,512' or '2,64,128,128'")
    p.add_argument("--gpu", default="rtx5090_measured", help="Target GPU preset or calibrated JSON")
    p.add_argument("--dtype", default="bf16", help="Element dtype (bf16|fp16|fp32|fp8|tf32)")
    p.add_argument("--depth", choices=VALID_DEPTHS, default="warp", help="Analysis depth (graph|kernel|warp|instruction)")
    p.add_argument("--top-k", type=int, default=3, help="Top-K candidate schedules per heavy GEMM/Conv")
    p.add_argument("--train", action="store_true", help="Analyze training forward graph (eval_mode=False)")
    p.add_argument("--backward", action="store_true", help="Include joint forward+backward blueprint & rematerialization")
    p.add_argument("--recompute", choices=("auto", "store_all", "recompute_cheap"), default=None, help="Activation rematerialization policy (requires --backward)")
    p.add_argument("--mem-budget-mb", type=float, default=None, help="Activation memory budget in MB (requires --backward)")
    p.add_argument("--max-regs", type=int, default=128, help="Register pressure guardrail (regs/thread, 1..255)")
    p.add_argument("--emit-triton", action="store_true", help="Emit narrowed @triton.autotune configs & parity/bench harness")
    p.add_argument("--z3", "--formal-z3", dest="z3", action="store_true", help="Run Z3 SMT discrete schedule feasibility certificate")
    p.add_argument("--ptx", default=None, help="Optional .ptx file to run static instruction/pipeline audit")
    p.add_argument("--ptxas-log", default=None, help="Optional ptxas --verbose output file for COMPILED register/spill audit")
    p.add_argument("--inductor-code", default=None, help="Optional TorchInductor output_code.py / debug dir")
    p.add_argument("--from-trace", default=None, help="Optional Chrome trace JSON for baseline profiler trace observations")
    p.add_argument("--ncu-csv", default=None, help="Optional Nsight Compute CSV for MEASURED hardware counter reconciliation")
    p.add_argument("--sass", default=None, help="Optional cuobjdump SASS dump for COMPILED spill/vectorization reconciliation")
    p.add_argument("--inductor-cache", default=None, help="Optional TorchInductor / .triton/cache directory")
    p.add_argument("--target-kernel", default=None, help="Optional kernel name to bind identity in NCU/SASS reconciliation")
    p.add_argument("--html", default=None, help="Write standalone interactive HTML optimization report to path")
    p.add_argument("--json", action="store_true", help="Emit strict JSON report")
    a = p.parse_args(argv)

    if a.top_k <= 0 or a.top_k > 20:
        raise ValueError(f"--top-k must be in [1, 20], got {a.top_k}")
    if a.max_regs <= 0 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be in [1, 255], got {a.max_regs}")
    if a.recompute is not None and not a.backward:
        raise ValueError("--recompute requires --backward")
    if a.mem_budget_mb is not None:
        if not math.isfinite(a.mem_budget_mb) or a.mem_budget_mb <= 0.0:
            raise ValueError(f"--mem-budget-mb must be finite and > 0, got {a.mem_budget_mb!r}")
        if not a.backward:
            raise ValueError("--mem-budget-mb requires --backward")

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        gpu = _parse_single_gpu_spec(a.gpu, command="proofline optimize")
        inp = parse_input_spec(a.input, default_dtype=a.dtype)
        with _suppress_faketensor_logs():
            _lbl, model = _instantiate_model(a.target, meta_init=True)
            rep = optimize_module(
                model,
                inp,
                gpu=gpu,
                dtype=a.dtype,
                depth=a.depth,
                top_k=a.top_k,
                eval_mode=not (a.train or a.backward),
                include_backward=bool(a.backward),
                recompute_policy=a.recompute or "auto",
                memory_budget_mb=a.mem_budget_mb,
                max_regs_per_thread=a.max_regs,
                emit_triton=bool(a.emit_triton),
                use_z3=bool(a.z3),
                ptx_source=a.ptx,
                ptxas_log=a.ptxas_log,
                inductor_code=a.inductor_code,
                trace_json=a.from_trace,
                ncu_csv=a.ncu_csv,
                sass_dump=a.sass,
                inductor_cache=a.inductor_cache,
                target_kernel_name=a.target_kernel,
            )
    if a.html:
        from .reporting import render_optimize_html_report

        render_optimize_html_report(rep, out_path=a.html)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_optimization_plan(rep))
        if a.html:
            print(f"\n[HTML] wrote interactive optimization report to {a.html}")


def _cmd_schedule(argv: list[str]) -> None:
    from .non_gemm_solvers import (
        VALID_REDUCTION_OPS,
        solve_attention_schedule,
        solve_fused_reduction_schedule,
        solve_moe_grouped_gemm_schedule,
    )
    from .schedule_solver import prove_schedule_z3, solve_gemm_schedule

    p = argparse.ArgumentParser(
        prog="proofline schedule",
        description="Direct low-level discrete kernel schedule solver for Attention/MLA, MoE Grouped GEMM, Fused Reductions, or Dense GEMM.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="family", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--gpu", default="rtx5090_measured")
        sp.add_argument("--dtype", default="bf16")
        sp.add_argument("--top-k", type=int, default=3)
        sp.add_argument("--max-regs", type=int, default=255)
        sp.add_argument("--json", action="store_true")

    sp_attn = sub.add_parser("attention", help="FlashAttention / GQA / MLA / FlashDecoding / Paged-KV schedule", allow_abbrev=False)
    _add_common(sp_attn)
    sp_attn.add_argument("--kv-dtype", default=None)
    sp_attn.add_argument("--batch", type=int, default=1)
    sp_attn.add_argument("--heads", type=int, default=32)
    sp_attn.add_argument("--kv-heads", type=int, default=None)
    sp_attn.add_argument("--q-len", type=int, default=1)
    sp_attn.add_argument("--kv-len", type=int, default=4096)
    sp_attn.add_argument("--head-dim", type=int, default=128)
    sp_attn.add_argument("--v-head-dim", type=int, default=None)
    sp_attn.add_argument("--mla-rank", type=int, default=None)
    sp_attn.add_argument("--mla-rope-dim", type=int, default=64)
    sp_attn.add_argument("--paged-kv-block", type=int, default=None)
    sp_attn.add_argument("--no-causal", action="store_true")

    sp_moe = sub.add_parser("moe", help="MoE Grouped GEMM routing skew & persistent schedule", allow_abbrev=False)
    _add_common(sp_moe)
    sp_moe.add_argument("--weight-dtype", default=None)
    sp_moe.add_argument("--experts", type=int, default=64)
    sp_moe.add_argument("--tokens", type=int, default=128)
    sp_moe.add_argument("--top-k-experts", type=int, default=8)
    sp_moe.add_argument("--hidden", type=int, default=4096)
    sp_moe.add_argument("--ffn", type=int, default=14336)
    sp_moe.add_argument("--skew", type=float, default=1.0)
    sp_moe.add_argument("--routing-counts", default=None, help="Comma-separated per-expert token counts")
    sp_moe.add_argument("--ungated", action="store_true")

    sp_red = sub.add_parser("reduction", help="Row-wise fused reduction (RMSNorm/LayerNorm/Softmax/CE) schedule", allow_abbrev=False)
    _add_common(sp_red)
    sp_red.add_argument("--op", choices=VALID_REDUCTION_OPS, default="rmsnorm")
    sp_red.add_argument("--rows", type=int, default=256)
    sp_red.add_argument("--hidden", type=int, default=4096)

    sp_gemm = sub.add_parser("gemm", help="Dense GEMM competitive tile/Split-K/Stream-K schedule", allow_abbrev=False)
    _add_common(sp_gemm)
    sp_gemm.add_argument("--batch", type=int, default=1)
    sp_gemm.add_argument("--m", type=int, default=128)
    sp_gemm.add_argument("--n", type=int, default=4096)
    sp_gemm.add_argument("--k", type=int, default=4096)
    sp_gemm.add_argument("--z3", "--formal-z3", dest="z3", action="store_true")

    a = p.parse_args(argv)
    if a.top_k < 1 or a.top_k > 20:
        raise ValueError(f"--top-k must be between 1 and 20, got {a.top_k}")
    if a.max_regs < 1 or a.max_regs > 255:
        raise ValueError(f"--max-regs must be between 1 and 255, got {a.max_regs}")

    gpu = _parse_single_gpu_spec(a.gpu, command="proofline schedule")
    if a.family == "attention":
        rep = solve_attention_schedule(
            batch=a.batch,
            num_q_heads=a.heads,
            num_kv_heads=a.kv_heads,
            q_len=a.q_len,
            kv_len=a.kv_len,
            head_dim=a.head_dim,
            v_head_dim=a.v_head_dim,
            causal=not a.no_causal,
            dtype=a.dtype,
            kv_dtype=a.kv_dtype,
            device=gpu,
            mla_kv_lora_rank=a.mla_rank,
            mla_rope_dim=a.mla_rope_dim,
            paged_kv_block_size=a.paged_kv_block,
            top_k=a.top_k,
            max_regs_per_thread=a.max_regs,
        )
    elif a.family == "moe":
        rc = None
        if a.routing_counts is not None:
            raw_rc = a.routing_counts.split(",")
            if not a.routing_counts.strip() or any(not x.strip() for x in raw_rc):
                raise ValueError(
                    f"--routing-counts must be a non-empty comma-separated list of non-negative integers without missing slots, got {a.routing_counts!r}"
                )
            rc = [int(x.strip()) for x in raw_rc]
        rep = solve_moe_grouped_gemm_schedule(
            num_experts=a.experts,
            total_tokens=a.tokens,
            top_k_experts=a.top_k_experts,
            hidden_dim=a.hidden,
            ffn_dim=a.ffn,
            routing_counts=rc,
            skew_factor=a.skew,
            gated_mlp=not a.ungated,
            dtype=a.dtype,
            weight_dtype=a.weight_dtype,
            device=gpu,
            top_k=a.top_k,
            max_regs_per_thread=a.max_regs,
        )
    elif a.family == "reduction":
        rep = solve_fused_reduction_schedule(
            num_rows=a.rows,
            hidden_dim=a.hidden,
            op_kind=a.op,
            dtype=a.dtype,
            device=gpu,
            top_k=a.top_k,
            max_regs_per_thread=a.max_regs,
        )
    else:
        rep = solve_gemm_schedule(
            a.m, a.n, a.k,
            batch=a.batch,
            dtype=a.dtype,
            device=gpu,
            top_k=a.top_k,
            max_regs_per_thread=a.max_regs,
        )
        if a.z3:
            rep["z3_certificate"] = prove_schedule_z3(
                a.m, a.n, a.k, gpu, batch=a.batch, dtype=a.dtype, max_regs_per_thread=a.max_regs
            )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        return
    best = rep.get("best_schedule") or {}
    print(f"[Schedule:{a.family}] {rep.get('device')} ({rep.get('arch')}) | feasible={rep.get('n_feasible')}/{rep.get('n_candidates_evaluated')}")
    if best:
        print(f"  Best [{best.get('schedule_kind')}]: est={best.get('est_effective_us')} us ({best.get('binding')}) | occ={best.get('occupancy_pct')}%")
    z3c = rep.get("z3_certificate")
    if isinstance(z3c, dict):
        print(
            f"  [Z3 Certificate] status={z3c.get('status')} | solver={z3c.get('solver')} | "
            f"roofline_floor={z3c.get('abs_roofline_floor_us')} us"
        )
    for c in (rep.get("top_candidates") or []):
        print(f"  - {c}")


def _seed_all_rngs_for_init(seed: int) -> None:
    """Seed Python `random`, NumPy (if available), PyTorch CPU, and initialized CUDA/MPS RNGs identically."""
    import random as _random
    import torch

    _random.seed(seed)
    try:
        import numpy as _np  # type: ignore

        _np.random.seed(int(seed) % (2**32))
    except Exception:
        pass
    torch.default_generator.manual_seed(seed)
    try:
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except Exception:
        pass


def _cmd_bench(argv: list[str]) -> None:
    import torch

    from .bench import _isolated_rng_context, benchmark_pair, format_bench_report
    from .cli import _instantiate_model, parse_input_spec

    p = argparse.ArgumentParser(
        prog="proofline bench",
        description="Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% CI, and FP32 numerical parity gate.",
    )
    p.add_argument("baseline", help="Baseline PyTorch model/callable spec ('file.py:Class(k=v)')")
    p.add_argument("candidate", help="Candidate PyTorch model/callable spec ('file.py:Class(k=v)')")
    p.add_argument("--input", required=True, help="Input shape/spec, e.g. '1,256,512'")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--backend", choices=("cuda", "cpu", "mps"), default=None)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--no-flush-l2", action="store_true")
    p.add_argument("--flush-l2-mb", type=float, default=None)
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument("--no-parity", action="store_true", help="Skip numerical equivalence check (for comparing distinct architectures)")
    p.add_argument("--rtol", type=float, default=None)
    p.add_argument("--atol", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train", action="store_true")
    p.add_argument("--fail-on-regression", type=float, default=None, metavar="PCT")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        with _isolated_rng_context(torch.device("cpu"), 0, seed=None):
            _seed_all_rngs_for_init(a.seed)
            lb, base_mod = _instantiate_model(a.baseline, meta_init=False)
            _seed_all_rngs_for_init(a.seed)
            lc, cand_mod = _instantiate_model(a.candidate, meta_init=False)
            _seed_all_rngs_for_init(a.seed)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            rep = benchmark_pair(
            base_mod,
            cand_mod,
            inp,
            dtype=a.dtype,
            backend=a.backend,
            warmup=a.warmup,
            iters=a.iters,
            flush_l2=not a.no_flush_l2,
            flush_l2_mb=a.flush_l2_mb,
            allow_shared_gpu=a.allow_shared_gpu,
            check_parity=not a.no_parity,
            rtol=a.rtol,
            atol=a.atol,
            seed=a.seed,
            eval_mode=not a.train,
            max_regression_pct=a.fail_on_regression,
            label_baseline=lb,
            label_candidate=lc,
        )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_bench_report(rep))
    if not rep.get("gate_passed"):
        raise SystemExit(1)


def _parse_cli_backend_arg(val: str | None) -> str | None:
    if val is None:
        return None
    bs = str(val).strip().lower()
    if bs in ("cuda", "cpu", "mps"):
        return bs
    if bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
        return f"cuda:{int(bs.split(':', 1)[1])}"
    raise argparse.ArgumentTypeError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {val!r}")


def _parse_cli_seed_arg(val: str) -> int:
    try:
        iv = int(val, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"seed must be an integer, got {val!r}") from exc
    if iv < 0 or iv > (2**63 - 1):
        raise argparse.ArgumentTypeError(f"seed must be in [0, 2**63 - 1], got {iv}")
    return iv


def _parse_cli_nonempty_str(val: str) -> str:
    s = str(val).strip()
    if not s:
        raise argparse.ArgumentTypeError("value must be a non-empty string")
    return s


def _parse_cli_nonempty_raw_str(val: str) -> str:
    s = str(val)
    s_strip = s.strip()
    if not s_strip:
        raise argparse.ArgumentTypeError("value must be a non-empty string")
    if "\n" not in s and "\r" not in s and os.path.isfile(s_strip):
        return s_strip
    return s


def _parse_cli_float_bounds(val: str, *, min_val: float, max_val: float | None = None, exclusive_min: bool = False) -> float:
    try:
        fv = float(val)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected finite float, got {val!r}") from exc
    if not math.isfinite(fv):
        raise argparse.ArgumentTypeError(f"value must be finite, got {val!r}")
    if (fv <= min_val) if exclusive_min else (fv < min_val):
        op = ">" if exclusive_min else ">="
        raise argparse.ArgumentTypeError(f"value must be {op} {min_val}, got {fv!r}")
    if max_val is not None and fv > max_val:
        raise argparse.ArgumentTypeError(f"value must be <= {max_val}, got {fv!r}")
    return fv


def _parse_cli_int_bounds(val: str, *, min_val: int, max_val: int | None = None) -> int:
    try:
        iv = int(val, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {val!r}") from exc
    if iv < min_val or (max_val is not None and iv > max_val):
        raise argparse.ArgumentTypeError(f"integer out of range: {iv}")
    return iv


_parse_cli_pos_float = lambda v: _parse_cli_float_bounds(v, min_val=0.0, exclusive_min=True)
_parse_cli_nonneg_float = lambda v: _parse_cli_float_bounds(v, min_val=0.0, exclusive_min=False)
_parse_cli_unit_float = lambda v: _parse_cli_float_bounds(v, min_val=1e-3, max_val=1.0, exclusive_min=False)
_parse_cli_ge1_float = lambda v: _parse_cli_float_bounds(v, min_val=1.0, exclusive_min=False)
_parse_cli_pos_int = lambda v: _parse_cli_int_bounds(v, min_val=1)
_parse_cli_nonneg_int = lambda v: _parse_cli_int_bounds(v, min_val=0)
_parse_cli_regs_int = lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=255)
_parse_cli_patience_int = lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=100)
_parse_cli_topk_int = lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=200)
def _baseline_spec_source_sha256(spec: str) -> str | None:
    """Hash backing source file when a model spec points to `<path.py>:<symbol>` (including constructor kwargs with `:`)."""
    import hashlib
    from .cli import _split_spec_and_call

    s = str(spec or "").strip()
    if not s:
        return None
    try:
        file_part, _, _, _, _ = _split_spec_and_call(s)
    except Exception:
        if ":" not in s:
            return None
        file_part = s.split("(", 1)[0].rsplit(":", 1)[0].strip()
    if file_part and os.path.isfile(file_part):
        try:
            with open(file_part, "rb") as _fh:
                return hashlib.sha256(_fh.read()).hexdigest()[:24]
        except OSError:
            return None
    return None


def _resolve_autoloop_cli_gpu(spec: str):
    s = str(spec or "").strip()
    if not s:
        raise ValueError("--gpu must be a non-empty single-GPU preset or profile JSON path")
    if s.lower().endswith(".json") and os.path.isfile(s):
        from .calibrate import load_profile

        gpu_obj, _a0, _costs = load_profile(s)
        return gpu_obj
    return _parse_single_gpu_spec(s, command="autoloop")


def _cmd_autoloop(argv: list[str]) -> None:
    from .autoloop import (
        OptimizationSession,
        diagnose_optimization_gap,
        format_autoloop_report,
        prune_and_rank_candidates,
    )
    from .cli import _instantiate_model, parse_input_spec

    p = argparse.ArgumentParser(
        prog="proofline autoloop",
        description="Automated optimization acceleration loop: zero-GPU candidate pruner, gap attribution/stopping oracle, and stateful eval sessions.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="action", required=True)

    sp_init = sub.add_parser("init", help="Initialize a stateful optimization loop session JSON", allow_abbrev=False)
    sp_init.add_argument("--state", type=_parse_cli_nonempty_str, required=True, help="Session JSON file path")
    sp_init.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True, help="Baseline model/callable spec")
    sp_init.add_argument("--input", type=_parse_cli_nonempty_str, required=True, help="Input shape/spec e.g. '4,128,512'")
    sp_init.add_argument("--gpu", type=_parse_cli_nonempty_str, default="rtx5090_measured")
    sp_init.add_argument("--dtype", default="bf16")
    sp_init.add_argument("--train", action="store_true")
    sp_init.add_argument("--mem-budget-mb", type=_parse_cli_pos_float, default=None)
    sp_init.add_argument("--max-regs", type=_parse_cli_regs_int, default=128)
    sp_init.add_argument("--target-efficiency", type=_parse_cli_unit_float, default=0.90)
    sp_init.add_argument("--patience", type=_parse_cli_patience_int, default=2)
    sp_init.add_argument("--min-speedup", type=_parse_cli_pos_float, default=1.0)
    sp_init.add_argument("--min-headroom", type=_parse_cli_ge1_float, default=1.05)
    sp_init.add_argument("--json", action="store_true")

    sp_prune = sub.add_parser("prune", help="Zero-GPU feasibility prune & Pareto rank a batch of model specs or schedule JSON", allow_abbrev=False)
    sp_prune.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True, help="Baseline model spec")
    sp_prune.add_argument("--candidates", nargs="+", type=_parse_cli_nonempty_str, required=True, help="Candidate model specs OR paths to schedule JSON specs")
    sp_prune.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_prune.add_argument("--gpu", type=_parse_cli_nonempty_str, default="rtx5090_measured")
    sp_prune.add_argument("--dtype", default="bf16")
    sp_prune.add_argument("--train", action="store_true")
    sp_prune.add_argument("--top-k", type=_parse_cli_topk_int, default=5)
    sp_prune.add_argument("--min-speedup", type=_parse_cli_pos_float, default=1.0)
    sp_prune.add_argument("--mem-budget-mb", type=_parse_cli_pos_float, default=None)
    sp_prune.add_argument("--max-regs", type=_parse_cli_regs_int, default=128)
    sp_prune.add_argument("--pareto-only", action="store_true")
    sp_prune.add_argument("--json", action="store_true")

    sp_diag = sub.add_parser("diagnose", help="Attribute latency gap vs Roofline floor and evaluate stopping criterion", allow_abbrev=False)
    sp_diag.add_argument("--model", type=_parse_cli_nonempty_str, required=True)
    sp_diag.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_diag.add_argument("--gpu", type=_parse_cli_nonempty_str, default="rtx5090_measured")
    sp_diag.add_argument("--dtype", default="bf16")
    sp_diag.add_argument("--train", action="store_true")
    sp_diag.add_argument("--measured-us", type=_parse_cli_pos_float, default=None)
    sp_diag.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--inductor-cache", type=_parse_cli_nonempty_str, default=None)
    sp_diag.add_argument("--inductor-code", type=_parse_cli_nonempty_raw_str, default=None)
    sp_diag.add_argument("--target-efficiency", type=_parse_cli_unit_float, default=0.90)
    sp_diag.add_argument("--patience", type=_parse_cli_patience_int, default=2)
    sp_diag.add_argument("--min-headroom", type=_parse_cli_ge1_float, default=1.05)
    sp_diag.add_argument("--json", action="store_true")

    sp_eval = sub.add_parser("eval", help="Evaluate one candidate inside an existing session (prune -> optional HW audit -> paired bench -> update state)", allow_abbrev=False)
    sp_eval.add_argument("--state", type=_parse_cli_nonempty_str, required=True, help="Session JSON file path")
    sp_eval.add_argument("--id", type=_parse_cli_nonempty_str, required=True, help="Candidate identifier")
    sp_eval.add_argument("--baseline", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--candidate", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--input", type=_parse_cli_nonempty_str, required=True)
    sp_eval.add_argument("--backend", type=_parse_cli_backend_arg, default=None)
    sp_eval.add_argument("--warmup", type=_parse_cli_nonneg_int, default=4)
    sp_eval.add_argument("--iters", type=_parse_cli_pos_int, default=12)
    sp_eval.add_argument("--no-flush-l2", action="store_true")
    sp_eval.add_argument("--allow-shared-gpu", action="store_true")
    sp_eval.add_argument("--no-parity", action="store_true")
    sp_eval.add_argument("--seed", type=_parse_cli_seed_arg, default=0)
    sp_eval.add_argument("--skip-prune", action="store_true")
    sp_eval.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    sp_eval.add_argument("--inductor-cache", type=_parse_cli_nonempty_str, default=None)
    sp_eval.add_argument("--notes", default="")
    sp_eval.add_argument("--json", action="store_true")

    sp_stat = sub.add_parser("status", help="Inspect persisted OptimizationSession summary", allow_abbrev=False)
    sp_stat.add_argument("--state", type=_parse_cli_nonempty_str, required=True)
    sp_stat.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    if a.action == "init":
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            gpu_obj = _resolve_autoloop_cli_gpu(a.gpu)
            dtype_s = a.dtype
            inp = parse_input_spec(a.input, default_dtype=dtype_s)
            lbl, mod = _instantiate_model(a.baseline, meta_init=True)
            sess = OptimizationSession.create(
                a.state,
                baseline_model=mod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=not a.train,
                memory_budget_mb=a.mem_budget_mb,
                max_regs_per_thread=a.max_regs,
                target_efficiency=a.target_efficiency,
                patience_no_gain=a.patience,
                min_expected_speedup_x=a.min_speedup,
                min_remaining_headroom_x=a.min_headroom,
                baseline_label=lbl,
                baseline_source_sha256=_baseline_spec_source_sha256(a.baseline),
            )
            rep = sess.summary()
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
            if isinstance(rep, dict) and rep.get("trace_error"):
                sys.exit(1)
        else:
            if isinstance(rep, dict) and rep.get("trace_error"):
                print(f"error: autoloop init trace failed: {rep['trace_error']}", file=sys.stderr)
                sys.exit(1)
            print(format_autoloop_report(rep))
        return

    if a.action == "prune":
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            gpu_obj = _resolve_autoloop_cli_gpu(a.gpu)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            _bl, bmod = _instantiate_model(a.baseline, meta_init=True)
            cand_list: list[dict[str, Any]] = []
            for idx, c_spec in enumerate(a.candidates):
                if c_spec.strip().lower().endswith(".json"):
                    if not os.path.isfile(c_spec):
                        raise FileNotFoundError(f"Candidate JSON file not found: {c_spec}")
                    def _reject_nonfinite_json(tok: str) -> Any:
                        raise ValueError(f"Non-finite JSON constant {tok!r} is not allowed in candidate JSON {c_spec!r}")

                    def _parse_finite_json_float(tok: str) -> float:
                        fv = float(tok)
                        if not math.isfinite(fv):
                            raise ValueError(f"Non-finite JSON float literal {tok!r} is not allowed in candidate JSON {c_spec!r}")
                        return fv

                    with open(c_spec, encoding="utf-8") as fh:
                        loaded_c = json.load(fh, parse_constant=_reject_nonfinite_json, parse_float=_parse_finite_json_float)
                    if isinstance(loaded_c, list):
                        if not loaded_c:
                            raise ValueError(f"Candidate JSON list in {c_spec!r} must not be empty")
                        for j, sub_c in enumerate(loaded_c):
                            if not isinstance(sub_c, dict):
                                raise ValueError(
                                    f"Candidate JSON entry {c_spec!r}[{j}] must be a JSON object, got {type(sub_c).__name__}"
                                )
                            entry = dict(sub_c)
                            if "id" in entry:
                                if not isinstance(entry["id"], str) or not entry["id"].strip():
                                    raise ValueError(
                                        f"Candidate JSON entry {c_spec!r}[{j}].id must be a non-empty string, got {entry['id']!r}"
                                    )
                                entry["id"] = entry["id"].strip()
                            else:
                                entry["id"] = f"{idx}:{os.path.basename(c_spec)}#{j}"
                            cand_list.append(entry)
                    elif isinstance(loaded_c, dict):
                        entry = dict(loaded_c)
                        if "id" in entry:
                            if not isinstance(entry["id"], str) or not entry["id"].strip():
                                raise ValueError(
                                    f"Candidate JSON entry {c_spec!r}.id must be a non-empty string, got {entry['id']!r}"
                                )
                            entry["id"] = entry["id"].strip()
                        else:
                            entry["id"] = f"{idx}:{os.path.basename(c_spec)}"
                        cand_list.append(entry)
                    else:
                        raise ValueError(
                            f"Candidate JSON in {c_spec!r} must be a JSON object or non-empty list of objects, "
                            f"got {type(loaded_c).__name__}"
                        )
                else:
                    clbl, cmod = _instantiate_model(c_spec, meta_init=True)
                    cand_list.append({"id": f"{idx}:{clbl}", "model": cmod})
            rep = prune_and_rank_candidates(
                bmod,
                cand_list,
                example_input=inp,
                gpu=gpu_obj,
                dtype=a.dtype,
                eval_mode=not a.train,
                top_k=a.top_k,
                min_expected_speedup_x=a.min_speedup,
                memory_budget_mb=a.mem_budget_mb,
                max_regs_per_thread=a.max_regs,
                prune_pareto_dominated=bool(a.pareto_only),
            )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
            if isinstance(rep, dict) and rep.get("trace_error"):
                sys.exit(1)
        else:
            if isinstance(rep, dict) and rep.get("trace_error"):
                print(f"error: autoloop prune trace failed: {rep['trace_error']}", file=sys.stderr)
                sys.exit(1)
            ps = rep["pruning_summary"]
            print(f"[AutoLoop Pruner] {rep['device']} ({rep['arch']}) | kept={ps['kept_count']}/{ps['total_candidates']} (saved {ps['gpu_trials_saved_pct']}%)")
            for k_it in rep["kept"]:
                print(f"  #{k_it.get('rank')} {k_it['id']}: cal={k_it['calibrated_latency_us']} us | est_sp={k_it.get('est_speedup_vs_baseline_x')}x | pareto={k_it.get('pareto_optimal')}")
            for p_it in rep["pruned"]:
                print(f"  [PRUNED] {p_it['id']}: {p_it['prune_reason']} — {p_it['prune_detail']}")
        return

    if a.action == "diagnose":
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            gpu_obj = _resolve_autoloop_cli_gpu(a.gpu)
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            _lbl, mod = _instantiate_model(a.model, meta_init=True)
            rep = diagnose_optimization_gap(
                model=mod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=a.dtype,
                eval_mode=not a.train,
                measured_latency_us=a.measured_us,
                ptx_source=a.ptx,
                ptxas_log=a.ptxas_log,
                ncu_csv=a.ncu_csv,
                sass_dump=a.sass,
                inductor_cache=a.inductor_cache,
                inductor_code=a.inductor_code,
                target_efficiency=a.target_efficiency,
                patience_no_gain=a.patience,
                min_remaining_headroom_x=a.min_headroom,
            )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
            if isinstance(rep, dict) and rep.get("trace_error"):
                sys.exit(1)
        else:
            if isinstance(rep, dict) and rep.get("trace_error"):
                print(f"error: autoloop diagnose trace failed: {rep['trace_error']}", file=sys.stderr)
                sys.exit(1)
            ls = rep["latency_summary_us"]
            sd = rep["stopping_decision"]
            print(f"[AutoLoop Diagnose] {rep['device']} | floor={ls['modeled_stage_floor_us']} us | ref={ls['reference_latency_us']} us | gap={ls['total_gap_us']} us | eff={ls['achieved_efficiency']}")
            print(f"  Decision: stop={sd['should_stop']} ({sd['stop_reason']}) — {sd['detail']}")
            for act in rep["next_actions"][:5]:
                print(f"  #{act['priority']} [{act['evidence_tier']}] {act['action_type']} (gap~{act['expected_gap_us']} us): {act['guidance']}")
        return

    if a.action == "eval":
        sess = OptimizationSession.load(a.state)
        cfg = sess.state["config"]
        with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
            with _isolated_rng_context_for_autoloop(a.seed):
                inp = parse_input_spec(a.input, default_dtype=str(cfg["dtype"]))
                _seed_all_rngs_for_init(a.seed)
                _lb, bmod = _instantiate_model(a.baseline, meta_init=False)
                sess_base_lbl = str(sess.state["baseline"].get("label") or "")
                if sess_base_lbl and _lb != sess_base_lbl:
                    raise ValueError(
                        f"eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}"
                    )
                _seed_all_rngs_for_init(a.seed)
                _lc, cmod = _instantiate_model(a.candidate, meta_init=False)
                rep = sess.evaluate_candidate(
                    a.id,
                    cmod,
                    baseline_model=bmod,
                    example_input=inp,
                    backend=a.backend,
                    warmup=a.warmup,
                    iters=a.iters,
                    flush_l2=not a.no_flush_l2,
                    allow_shared_gpu=a.allow_shared_gpu,
                    check_parity=not a.no_parity,
                    seed=a.seed,
                    ptx_source=a.ptx,
                    ptxas_log=a.ptxas_log,
                    ncu_csv=a.ncu_csv,
                    sass_dump=a.sass,
                    inductor_cache=a.inductor_cache,
                    notes=a.notes,
                    force_skip_prune=bool(a.skip_prune),
                    baseline_source_sha256=_baseline_spec_source_sha256(a.baseline),
                )
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
            if isinstance(rep, dict) and rep.get("trace_error"):
                sys.exit(1)
        else:
            if isinstance(rep, dict) and rep.get("trace_error"):
                print(f"error: autoloop eval trace failed: {rep['trace_error']}", file=sys.stderr)
                sys.exit(1)
            rec = rep["record"]
            print(f"[AutoLoop Eval] iter={rec['iteration']} id={rec['candidate_id']} status={rec['status']} — {rec['detail']}")
            print(format_autoloop_report(sess.summary()))
        return

    sess = OptimizationSession.load(a.state)
    rep = sess.summary()
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        if isinstance(rep, dict) and rep.get("trace_error"):
            sys.exit(1)
    else:
        print(format_autoloop_report(rep))
        if isinstance(rep, dict) and rep.get("trace_error"):
            print(f"error: autoloop session baseline trace failed: {rep['trace_error']}", file=sys.stderr)
            sys.exit(1)


@contextlib.contextmanager
def _isolated_rng_context_for_autoloop(seed: int):
    import torch
    from .bench import _isolated_rng_context

    with _isolated_rng_context(torch.device("cpu"), 0, seed=None):
        _seed_all_rngs_for_init(seed)
        yield


def _cmd_locate_error(argv: list[str]) -> None:
    from .error_locator import format_error_localization_report, locate_operator_error
    from .cli import _instantiate_model, parse_input_spec

    p = argparse.ArgumentParser(
        prog="proofline locate-error",
        description="Localize which layer/operator and root cause (precision vs formula bug vs race) drives numerical error.",
        allow_abbrev=False,
    )
    p.add_argument("baseline", type=_parse_cli_nonempty_str, help="Baseline PyTorch model/callable spec")
    p.add_argument("candidate", type=_parse_cli_nonempty_str, help="Candidate PyTorch model/callable spec")
    p.add_argument("--input", type=_parse_cli_nonempty_str, required=True, help="Input shape/spec e.g. '4,128,512'")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--backend", type=_parse_cli_backend_arg, default=None)
    p.add_argument("--rtol", type=_parse_cli_nonneg_float, default=None)
    p.add_argument("--atol", type=_parse_cli_nonneg_float, default=None)
    p.add_argument("--seed", type=_parse_cli_seed_arg, default=0)
    p.add_argument("--train", action="store_true")
    p.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None, help="Optional PTX path/source for static ULP cross-check")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    with (contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext()):
        with _isolated_rng_context_for_autoloop(a.seed):
            inp = parse_input_spec(a.input, default_dtype=a.dtype)
            _seed_all_rngs_for_init(a.seed)
            _lb, bmod = _instantiate_model(a.baseline, meta_init=False)
            _seed_all_rngs_for_init(a.seed)
            _lc, cmod = _instantiate_model(a.candidate, meta_init=False)
            rep = locate_operator_error(
                bmod,
                cmod,
                inp,
                dtype=a.dtype,
                backend=a.backend,
                rtol=a.rtol,
                atol=a.atol,
                eval_mode=not a.train,
                seed=a.seed,
                ptx_source=a.ptx,
            )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_error_localization_report(rep))
    if rep.get("trace_error"):
        sys.exit(1)


def _parse_loop_depth_cli(raw: str) -> dict[int, float]:
    s = raw.strip()
    if not s:
        raise argparse.ArgumentTypeError("loop-depth-dist cannot be empty")
    if s.startswith("{"):
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"invalid JSON for --loop-depth-dist: {exc}") from exc
        if not isinstance(obj, dict) or not obj:
            raise argparse.ArgumentTypeError("--loop-depth-dist JSON must be a non-empty object")
        out_j: dict[int, float] = {}
        for k, v in obj.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                raise argparse.ArgumentTypeError(f"invalid probability for depth {k!r}: {v!r}")
            try:
                dk = int(str(k).strip(), 10)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"invalid integer depth key {k!r}") from exc
            if dk < 1:
                raise argparse.ArgumentTypeError(f"loop depth must be >= 1, got {dk}")
            out_j[dk] = float(v)
        return out_j
    out: dict[int, float] = {}
    for seg in s.split(","):
        k, sep, v = seg.partition(":")
        if not sep:
            raise argparse.ArgumentTypeError(f"expected depth:prob entries, got {seg!r}")
        try:
            dk = int(k.strip(), 10)
            pv = float(v.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid depth:prob entry {seg!r}") from exc
        if dk < 1 or not math.isfinite(pv) or pv < 0.0:
            raise argparse.ArgumentTypeError(f"invalid depth:prob entry {seg!r}")
        out[dk] = pv
    return out


def _cmd_cluster(argv: list[str]) -> None:
    from .cli import _resolve_llm_config
    from .cluster_scale import (
        CLUSTER_STORAGE_PRESETS,
        CLUSTER_TOPOLOGY_PRESETS,
        ClusterReliabilitySpec,
        analyze_cluster_inference,
        analyze_cluster_training,
        cluster_latency_numbers,
        format_cluster_report,
        prove_cluster_training_z3,
        recommend_cluster_training,
        reconcile_cluster_evidence,
    )
    from .reporting import render_cluster_html_report

    p = argparse.ArgumentParser(
        prog="proofline cluster",
        description="1k-10k+ GPU production cluster latency hierarchy, training ETTR, disaggregated serving, and trace reconciliation.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="cluster_action", required=True)

    def _add_shared(sp: argparse.ArgumentParser, *, include_storage: bool = True) -> None:
        sp.add_argument("--gpu", default="gb200", help="GPU/TPU preset or profile .json")
        sp.add_argument("--topology", default=None, help=f"4-tier fabric preset: {', '.join(sorted(CLUSTER_TOPOLOGY_PRESETS))}")
        if include_storage:
            sp.add_argument("--storage", default=None, help=f"Storage preset: {', '.join(sorted(CLUSTER_STORAGE_PRESETS))}")
        sp.add_argument("--world-size", type=_parse_cli_pos_int, default=1024, help="Cluster GPU count (e.g. 1024, 8192, 16384)")
        sp.add_argument("--html", type=_parse_cli_nonempty_str, default=None, help="Optional output path for self-contained interactive HTML report")
        sp.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON")

    p_num = sub.add_parser("numbers", help="Jeff-Dean-style AI-cluster latency & bandwidth hierarchy", allow_abbrev=False)
    _add_shared(p_num)
    p_num.add_argument("--model", default="deepseek-v3", help="Reference LLM preset or config.json for KV & checkpoint sizing")
    p_num.add_argument("--prompt-len", type=_parse_cli_pos_int, default=4096)
    p_num.add_argument("--kv-dtype", default="fp8")
    p_num.add_argument("--cross-dc-rtt-ms", type=_parse_cli_pos_float, default=65.0)

    p_tr = sub.add_parser("train", help="1k-10k+ GPU training step, straggler tail, ETTR & ROI levers", allow_abbrev=False)
    _add_shared(p_tr)
    p_tr.add_argument("model", help="LLM preset (e.g. deepseek-v3, llama3-70b), HF config.json, or key=val spec")
    p_tr.add_argument("--dp", type=_parse_cli_pos_int, default=None)
    p_tr.add_argument("--tp", type=_parse_cli_pos_int, default=8)
    p_tr.add_argument("--pp", type=_parse_cli_pos_int, default=8)
    p_tr.add_argument("--cp", type=_parse_cli_pos_int, default=1)
    p_tr.add_argument("--ep", type=_parse_cli_pos_int, default=1)
    p_tr.add_argument("--zero-stage", type=lambda v: _parse_cli_int_bounds(v, min_val=0, max_val=3), default=1)
    p_tr.add_argument("--seq-len", type=_parse_cli_pos_int, default=4096)
    p_tr.add_argument("--global-batch-seqs", type=_parse_cli_pos_int, default=1024)
    p_tr.add_argument("--micro-batch-seqs", type=_parse_cli_pos_int, default=1)
    p_tr.add_argument("--quant", default="bf16")
    p_tr.add_argument("--schedule", choices=("1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe"), default="1f1b")
    p_tr.add_argument("--vpp-chunks", type=_parse_cli_pos_int, default=2)
    p_tr.add_argument("--deepep", action="store_true", help="Enable DeepEP async dispatch/combine overlap")
    p_tr.add_argument("--no-sp", action="store_true", help="Disable sequence parallelism")
    p_tr.add_argument("--act-ckpt", choices=("none", "selective", "full"), default="selective")
    p_tr.add_argument("--moe-skew", type=_parse_cli_ge1_float, default=1.25)
    p_tr.add_argument("--ckpt-mode", choices=("async_local_nvme", "async_parallel_fs", "sync_parallel_fs", "sync_object_store"), default="async_local_nvme")
    p_tr.add_argument("--gpu-afr", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=20.0), default=0.12)
    p_tr.add_argument("--restart-min", type=_parse_cli_nonneg_float, default=12.0)
    p_tr.add_argument("--jitter-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), default=0.015)
    p_tr.add_argument("--z3", action="store_true", help="Run Z3 SMT feasibility / UNSAT conflict-core check")
    p_tr.add_argument("--min-goodput-mfu", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=100.0), default=35.0)
    p_tr.add_argument("--min-ettr", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), default=0.85)

    p_rec = sub.add_parser("recommend-train", help="Search 6D cluster training layouts for peak wall-clock goodput", allow_abbrev=False)
    _add_shared(p_rec)
    p_rec.add_argument("model", help="LLM preset or HF config.json")
    p_rec.add_argument("--seq-len", type=_parse_cli_pos_int, default=4096)
    p_rec.add_argument("--global-batch-seqs", type=_parse_cli_pos_int, default=1024)
    p_rec.add_argument("--quant", default="bf16")
    p_rec.add_argument("--top-k", type=lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=20), default=5)

    p_srv = sub.add_parser("serve", help="64-10k+ GPU production serving (PD disagg, KV fabric, P99 queuing, adaptive depth)", allow_abbrev=False)
    _add_shared(p_srv, include_storage=False)
    p_srv.add_argument("model", help="LLM preset or HF config.json")
    p_srv.add_argument("--quant", default="fp8")
    p_srv.add_argument("--mode", choices=("auto", "colocated", "pd_disaggregated"), default="auto")
    p_srv.add_argument("--prefill-tp", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--prefill-ep", type=_parse_cli_pos_int, default=1)
    p_srv.add_argument("--decode-tp", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--decode-ep", type=_parse_cli_pos_int, default=None)
    p_srv.add_argument("--prompt-len", type=_parse_cli_pos_int, default=4096)
    p_srv.add_argument("--prompt-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=5.0), default=0.8)
    p_srv.add_argument("--gen-len", type=_parse_cli_pos_int, default=512)
    p_srv.add_argument("--gen-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=5.0), default=0.6)
    p_srv.add_argument("--arrival-qps", type=_parse_cli_pos_float, default=None)
    p_srv.add_argument("--ttft-p99-slo-ms", type=_parse_cli_pos_float, default=2000.0)
    p_srv.add_argument("--tpot-p99-slo-ms", type=_parse_cli_pos_float, default=50.0)
    p_srv.add_argument("--prefix-hit", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=0.99), default=0.35)
    p_srv.add_argument("--prefix-router", choices=("kv_aware_hash", "round_robin"), default="kv_aware_hash")
    p_srv.add_argument("--kv-path", choices=("auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl"), default="auto")
    p_srv.add_argument("--no-layerwise-kv", action="store_true")
    p_srv.add_argument("--no-chunked-prefill", action="store_true")
    p_srv.add_argument("--moe-skew", type=_parse_cli_ge1_float, default=1.25)
    p_srv.add_argument("--jitter-cv", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=1.0), default=0.015)
    p_srv.add_argument("--loop-depth-dist", type=_parse_loop_depth_cli, default=None, help="Adaptive-depth dist e.g. '1:0.7,4:0.2,8:0.08,16:0.02'")
    p_srv.add_argument("--depth-mode", choices=("compare", "synchronous", "continuous_depth"), default="compare")

    p_ev = sub.add_parser("reconcile", help="Reconcile cluster model against NCCL trace, Flight Recorder, training/serving logs", allow_abbrev=False)
    p_ev.add_argument("--prediction", type=_parse_cli_nonempty_str, default=None, help="Optional saved Proofline cluster JSON report path")
    p_ev.add_argument("--nccl-trace", type=_parse_cli_nonempty_str, default=None, help="Kineto / NCCL Chrome trace JSON path")
    p_ev.add_argument("--flight-recorder", type=_parse_cli_nonempty_str, default=None, help="PyTorch Flight Recorder JSON dump path")
    p_ev.add_argument("--training-log", type=_parse_cli_nonempty_str, default=None, help="Training step/ETTR JSON/JSONL/CSV log path")
    p_ev.add_argument("--serving-log", type=_parse_cli_nonempty_str, default=None, help="Serving TTFT/TPOT JSON/JSONL/CSV log path")
    p_ev.add_argument("--tolerance-pct", type=lambda v: _parse_cli_float_bounds(v, min_val=0.0, max_val=200.0, exclusive_min=True), default=20.0)
    p_ev.add_argument("--html", type=_parse_cli_nonempty_str, default=None, help="Optional HTML output path")
    p_ev.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    rep: dict[str, Any]
    if a.cluster_action == "numbers":
        cfg = _resolve_llm_config(a.model)
        gpu = _parse_single_gpu_spec(a.gpu, command="cluster numbers")
        rep = cluster_latency_numbers(
            gpu, topology=a.topology, storage=a.storage, world_size=a.world_size,
            llm_config=cfg, prompt_len=a.prompt_len, kv_dtype=a.kv_dtype, cross_dc_rtt_ms=a.cross_dc_rtt_ms,
        )
    elif a.cluster_action == "train":
        cfg = _resolve_llm_config(a.model)
        gpu = _parse_single_gpu_spec(a.gpu, command="cluster train")
        rel = ClusterReliabilitySpec(
            gpu_afr=a.gpu_afr, restart_recovery_min=a.restart_min,
            checkpoint_mode=a.ckpt_mode, rank_jitter_cv=a.jitter_cv,
        )
        rep = analyze_cluster_training(
            cfg, gpu, world_size=a.world_size, dp=a.dp, tp=a.tp, pp=a.pp, cp=a.cp, ep=a.ep,
            zero_stage=a.zero_stage, seq_len=a.seq_len, global_batch_seqs=a.global_batch_seqs,
            micro_batch_seqs=a.micro_batch_seqs, quant=a.quant, topology=a.topology, storage=a.storage,
            reliability=rel, pipeline_schedule=a.schedule, vpp_chunks=a.vpp_chunks,
            deepep_overlap=a.deepep, sequence_parallel=not a.no_sp,
            activation_checkpointing=a.act_ckpt, moe_skew_factor=a.moe_skew,
        )
        if a.z3:
            rep["z3"] = prove_cluster_training_z3(rep, min_goodput_mfu_pct=a.min_goodput_mfu, min_ettr=a.min_ettr)
    elif a.cluster_action == "recommend-train":
        cfg = _resolve_llm_config(a.model)
        gpu = _parse_single_gpu_spec(a.gpu, command="cluster recommend-train")
        rep = recommend_cluster_training(
            cfg, gpu, world_size=a.world_size, seq_len=a.seq_len,
            global_batch_seqs=a.global_batch_seqs, quant=a.quant,
            topology=a.topology, storage=a.storage, top_k=a.top_k,
        )
    elif a.cluster_action == "serve":
        cfg = _resolve_llm_config(a.model)
        gpu = _parse_single_gpu_spec(a.gpu, command="cluster serve")
        rep = analyze_cluster_inference(
            cfg, gpu, world_size=a.world_size, topology=a.topology, quant=a.quant, mode=a.mode,
            prefill_tp=a.prefill_tp, prefill_ep=a.prefill_ep, decode_tp=a.decode_tp, decode_ep=a.decode_ep,
            prompt_len_mean=a.prompt_len, prompt_len_cv=a.prompt_cv, gen_len_mean=a.gen_len, gen_len_cv=a.gen_cv,
            arrival_qps=a.arrival_qps, ttft_p99_slo_ms=a.ttft_p99_slo_ms, tpot_p99_slo_ms=a.tpot_p99_slo_ms,
            base_prefix_hit_rate=a.prefix_hit, prefix_router=a.prefix_router, kv_transfer_path=a.kv_path,
            layerwise_kv_transfer=not a.no_layerwise_kv, chunked_prefill=not a.no_chunked_prefill,
            moe_skew_factor=a.moe_skew, rank_jitter_cv=a.jitter_cv,
            loop_depth_dist=a.loop_depth_dist, depth_batching_mode=a.depth_mode,
        )
    else:  # reconcile
        pred_obj = None
        if a.prediction:
            if not os.path.isfile(a.prediction):
                raise ValueError(f"--prediction file not found: {a.prediction!r}")
            try:
                with open(a.prediction, "r", encoding="utf-8") as fh:
                    pred_obj = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to load --prediction JSON {a.prediction!r}: {exc}") from exc
            if not isinstance(pred_obj, dict):
                raise ValueError("--prediction JSON root must be an object")
        rep = reconcile_cluster_evidence(
            pred_obj,
            nccl_trace=a.nccl_trace,
            flight_recorder=a.flight_recorder,
            training_log=a.training_log,
            serving_log=a.serving_log,
            tolerance_pct=a.tolerance_pct,
        )

    if a.html:
        render_cluster_html_report(rep, out_path=a.html)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_cluster_report(rep))


def _cmd_forge(argv: list[str]) -> None:
    from .kernel_forge import (
        forge_iterate,
        format_forge_report,
        plan_launch_strategy,
        synthesize_kernel_scaffold,
    )

    p = argparse.ArgumentParser(
        prog="proofline forge",
        description="Launch-aware executable kernel synthesizer & closed-loop refinement engine (Triton / CUDA + launch optimization).",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="forge_action", required=True)

    p_l = sub.add_parser("launch", help="Compare 6 launch/dispatch regimes (eager Triton, C++ AOT, CUDA Graph, PDL, grouped, megakernel)", allow_abbrev=False)
    p_l.add_argument("--exec-us", type=_parse_cli_nonneg_float, required=True, help="Per-kernel execution floor in microseconds")
    p_l.add_argument("--gpu", default="rtx5090_measured")
    p_l.add_argument("--kernels", type=_parse_cli_pos_int, default=1, help="Number of kernels in chain/batch")
    p_l.add_argument("--dynamic-shapes", action="store_true")
    p_l.add_argument("--host-sync", action="store_true")
    p_l.add_argument("--grouped", action="store_true", help="Homogeneous batch launches eligible for grouped single-launch")
    p_l.add_argument("--megakernel", action="store_true", help="Eligible for persistent megakernel fusion")
    p_l.add_argument("--smem-kb", type=_parse_cli_nonneg_float, default=None)
    p_l.add_argument("--regs", type=lambda v: _parse_cli_int_bounds(v, min_val=1, max_val=512), default=None)
    p_l.add_argument("--json", action="store_true")

    p_s = sub.add_parser("scaffold", help="Synthesize AST-verified Triton/CUDA kernel scaffold with solved tiles + launch wrapper", allow_abbrev=False)
    p_s.add_argument("family", choices=("gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"))
    p_s.add_argument("--gpu", default="rtx5090_measured")
    p_s.add_argument("--dtype", default="bf16")
    p_s.add_argument("--backend", choices=("triton", "cuda"), default="triton")
    p_s.add_argument("--no-launch-wrapper", action="store_true")
    p_s.add_argument("--dynamic-shapes", action="store_true")
    p_s.add_argument("--max-regs", type=_parse_cli_regs_int, default=255)
    p_s.add_argument("--m", type=_parse_cli_pos_int, default=256)
    p_s.add_argument("--n", type=_parse_cli_pos_int, default=4096)
    p_s.add_argument("--k", type=_parse_cli_pos_int, default=4096)
    p_s.add_argument("--batch", type=_parse_cli_pos_int, default=1)
    p_s.add_argument("--heads", type=_parse_cli_pos_int, default=32)
    p_s.add_argument("--kv-heads", type=_parse_cli_pos_int, default=8)
    p_s.add_argument("--q-len", type=_parse_cli_pos_int, default=1)
    p_s.add_argument("--kv-len", type=_parse_cli_pos_int, default=4096)
    p_s.add_argument("--head-dim", type=_parse_cli_pos_int, default=128)
    p_s.add_argument("--no-causal", action="store_true")
    p_s.add_argument("--op-kind", choices=("rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"), default="rmsnorm_residual_rope")
    p_s.add_argument("--rows", type=_parse_cli_pos_int, default=128)
    p_s.add_argument("--hidden", type=_parse_cli_pos_int, default=4096)
    p_s.add_argument("--steps", type=lambda v: _parse_cli_int_bounds(v, min_val=2, max_val=256), default=8)
    p_s.add_argument("--experts", type=_parse_cli_pos_int, default=64)
    p_s.add_argument("--tokens", type=_parse_cli_pos_int, default=128)
    p_s.add_argument("--top-k-experts", type=_parse_cli_pos_int, default=8)
    p_s.add_argument("--ffn", type=_parse_cli_pos_int, default=14336)
    p_s.add_argument("--skew", type=_parse_cli_ge1_float, default=1.25)
    p_s.add_argument("--out", type=_parse_cli_nonempty_str, default=None, help="Write generated kernel code to file")
    p_s.add_argument("--json", action="store_true")

    p_i = sub.add_parser("iterate", help="Closed-loop mutation step from PTX/ptxas/SASS/NCU/parity/bench + launch overhead", allow_abbrev=False)
    p_i.add_argument("--floor-us", type=_parse_cli_pos_float, required=True)
    p_i.add_argument("--gpu", default="rtx5090_measured")
    p_i.add_argument("--measured-us", type=_parse_cli_pos_float, default=None)
    p_i.add_argument("--launch-mode", choices=("eager_triton_python", "eager_cpp_aot_launcher", "cuda_graph_capture", "pdl_cuda_graph_chain", "grouped_single_launch", "persistent_megakernel"), default="eager_triton_python")
    p_i.add_argument("--kernels", type=_parse_cli_pos_int, default=1)
    p_i.add_argument("--dynamic-shapes", action="store_true")
    p_i.add_argument("--grouped", action="store_true")
    p_i.add_argument("--megakernel", action="store_true")
    p_i.add_argument("--target-eff", type=lambda v: _parse_cli_float_bounds(v, min_val=0.1, max_val=1.0), default=0.88)
    p_i.add_argument("--ptx", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ptxas-log", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--ncu-csv", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--sass", type=_parse_cli_nonempty_raw_str, default=None)
    p_i.add_argument("--error-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--bench-json", type=_parse_cli_nonempty_str, default=None)
    p_i.add_argument("--json", action="store_true")

    p_fx = sub.add_parser("fx-codegen", help="Lower a PyTorch FX module into fused runnable Triton kernels with CPU parity", allow_abbrev=False)
    p_fx.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:Class(k=v)'")
    p_fx.add_argument("--input", required=True, type=_parse_cli_nonempty_str, help="Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'")
    p_fx.add_argument("--gpu", default="h100")
    p_fx.add_argument("--dtype", default="bf16")
    p_fx.add_argument("--max-rel-error", type=_parse_cli_pos_float, default=None, help="Optional relative error budget for automatic mixed-precision planning")
    p_fx.add_argument("--fuse-fp8-epilogue", action="store_true", help="Fuse blockwise FP8 quantization epilogue into GEMM kernels")
    p_fx.add_argument("--no-verify-cpu", action="store_true", help="Skip CPU FP32 semantic parity verification")
    p_fx.add_argument("--out", type=_parse_cli_nonempty_str, default=None, help="Write combined runnable Triton module to file")
    p_fx.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    gpu_o = _parse_single_gpu_spec(a.gpu, command=f"forge {a.forge_action}")
    rep: dict[str, Any]
    if a.forge_action == "launch":
        rep = plan_launch_strategy(
            a.exec_us, gpu_o, num_kernels_in_chain=a.kernels, static_shapes=not a.dynamic_shapes,
            has_host_sync=a.host_sync, homogeneous_batch_launches=a.grouped, can_fuse_megakernel=a.megakernel,
            smem_union_kb=a.smem_kb, regs_union=a.regs,
        )
    elif a.forge_action == "scaffold":
        rep = synthesize_kernel_scaffold(
            a.family, gpu_o, dtype=a.dtype, backend=a.backend,
            include_launch_wrapper=not a.no_launch_wrapper, static_shapes=not a.dynamic_shapes,
            max_regs_per_thread=a.max_regs, m=a.m, n=a.n, k=a.k, batch=a.batch,
            num_q_heads=a.heads, num_kv_heads=a.kv_heads, q_len=a.q_len, kv_len=a.kv_len,
            head_dim=a.head_dim, causal=not a.no_causal, op_kind=a.op_kind, num_rows=a.rows,
            hidden_dim=a.hidden, recurrent_steps=a.steps, num_experts=a.experts,
            total_tokens=a.tokens, top_k_experts=a.top_k_experts, ffn_dim=a.ffn, skew_factor=a.skew,
        )
        if a.out:
            out_p = os.path.abspath(a.out)
            if os.path.isdir(out_p):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
            parent = os.path.dirname(out_p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(str(rep["code"]))
    elif a.forge_action == "fx-codegen":
        from .cli import _instantiate_model
        from .fx_triton_codegen import format_fx_codegen_report, lower_fx_module_to_triton

        out_p_fx: str | None = None
        if a.out:
            out_p_fx = os.path.abspath(a.out)
            if os.path.isdir(out_p_fx):
                raise ValueError(f"--out points to an existing directory: {a.out!r}")
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            _lbl, mod = _instantiate_model(a.target, meta_init=False)
            ex_in = _materialize_fx_cli_inputs(str(a.input))
            rep = lower_fx_module_to_triton(
                mod,
                ex_in,
                gpu_o,
                dtype=a.dtype,
                max_rel_error=a.max_rel_error,
                fuse_fp8_epilogue=bool(a.fuse_fp8_epilogue),
                verify_cpu=not a.no_verify_cpu,
            )
            if out_p_fx is not None:
                parent = os.path.dirname(out_p_fx)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(out_p_fx, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(str(rep.get("combined_code", rep.get("code", ""))))
        if a.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_fx_codegen_report(rep))
        return
    else:  # iterate
        def _load_json_dict(path_s: str | None, flag: str) -> dict[str, Any] | None:
            if not path_s:
                return None
            if not os.path.isfile(path_s):
                raise ValueError(f"{flag} file not found: {path_s!r}")
            try:
                with open(path_s, "r", encoding="utf-8") as fh:
                    obj = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"failed to load {flag} JSON {path_s!r}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{flag} JSON root must be an object")
            return obj

        rep = forge_iterate(
            a.floor_us, gpu_o, measured_us=a.measured_us, current_launch_mode=a.launch_mode,
            num_kernels_in_chain=a.kernels, static_shapes=not a.dynamic_shapes,
            homogeneous_batch_launches=a.grouped, can_fuse_megakernel=a.megakernel,
            target_efficiency=a.target_eff, ptx_source=a.ptx, ptxas_log=a.ptxas_log,
            ncu_csv=a.ncu_csv, sass_dump=a.sass,
            error_report=_load_json_dict(a.error_json, "--error-json"),
            bench_report=_load_json_dict(a.bench_json, "--bench-json"),
        )
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_forge_report(rep))


def _discover_monoid(expression, dims, gpu, *, dtype, max_rel_error, input_scale, verify_z3,
                     verify_cpu, emit_triton, block_r, block_out, split_axis, emit_backward_remat,
                     out_path):
    from .monoid_synth import discover_online_algorithm

    rep = discover_online_algorithm(
        expression, dims, gpu, dtype=dtype, max_rel_error=max_rel_error,
        input_scale=input_scale, verify_z3=verify_z3, verify_cpu=verify_cpu,
    )
    if (emit_triton or out_path is not None) and rep["exact_monoid_found"]:
        from .monoid_triton_emit import emit_monoid_triton_kernel

        rep["triton_emit"] = emit_monoid_triton_kernel(
            rep, gpu, dtype=dtype, block_r=block_r, block_out=block_out,
            split_axis=split_axis, emit_backward_remat=emit_backward_remat, verify_cpu=verify_cpu,
        )
        if out_path is not None:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(rep["triton_emit"]["code"])
    return rep


def _cmd_discover(argv: list[str]) -> None:
    """Algorithmic discovery & multi-level I/O lower bounds (`proofline discover <egraph|einsum|semiring|fx>`)."""
    from .alg_discover import (
        EGRAPH_PRESETS,
        ONLINE_MONOID_OPS,
        SEMIRING_KINDS,
        analyze_semiring_and_recurrence,
        detect_recurrence_semiring_in_module,
        discover_egraph_from_expr,
        discover_egraph_rewrites,
        discover_fx_rewrites,
        format_discover_report,
        solve_einsum_and_hbl_io,
        synthesize_einsum_kernel,
    )

    p = argparse.ArgumentParser(
        prog="proofline discover",
        description=(
            "Theoretical algorithmic discovery & multi-level HBL I/O bounds: "
            "Tensor E-Graph equality saturation ('egraph'), generalized Einsum contraction + Shearer/HBL LP ('einsum'), "
            "semiring recurrence parallelization / online monoids ('semiring'), or live PyTorch FX lowering ('fx')."
        ),
    )
    sub = p.add_subparsers(dest="action", required=True)

    pm = sub.add_parser("monoid", help="Discover an online reduction law and optionally emit Triton")
    pm.add_argument("expr")
    pm.add_argument("--dims", required=True)
    pm.add_argument("--gpu", default="h100")
    pm.add_argument("--dtype", default="bf16")
    pm.add_argument("--max-rel-error", type=float)
    pm.add_argument("--input-scale", type=float, default=1.0)
    pm.add_argument("--no-z3", action="store_true")
    pm.add_argument("--no-verify-cpu", action="store_true")
    pm.add_argument("--emit-triton", action="store_true")
    pm.add_argument("--block-r", type=int, default=64)
    pm.add_argument("--block-out", type=int, default=64)
    pm.add_argument("--no-split-axis", action="store_true")
    pm.add_argument("--no-backward-remat", action="store_true")
    pm.add_argument("--out")
    pm.add_argument("--json", action="store_true")

    pe = sub.add_parser("egraph", help="Tensor E-Graph equality saturation + GPU cost + numerical stability gate")
    pe.add_argument("preset", choices=EGRAPH_PRESETS, help="Algebraic workload preset")
    pe.add_argument("--gpu", default="h100")
    pe.add_argument("--dtype", default="bf16")
    pe.add_argument("--train-mode", action="store_true", help="Disable eval-time constant weight folding")
    pe.add_argument("--no-verify", action="store_true", help="Skip randomized Schwartz-Zippel witness")
    pe.add_argument("--max-rel-err", type=float, default=1e-2)
    pe.add_argument("--batch-tokens", type=int, default=16)
    pe.add_argument("--seq-len", type=int, default=4096)
    pe.add_argument("--hidden", type=int, default=4096)
    pe.add_argument("--latent", type=int, default=512)
    pe.add_argument("--rank", type=int, default=32)
    pe.add_argument("--kernel-size", type=int, default=3)
    pe.add_argument("--mean-to-std", type=float, default=1000.0)
    pe.add_argument("--json", action="store_true")

    pi = sub.add_parser("einsum", help="Optimal Einsum contraction tree + exact rational Shearer/HBL multi-level I/O bound")
    pi.add_argument("equation", help="Explicit einsum string, e.g. 'mk,kn->mn', 'ijk,jr,kr->ir', 'bqd,bkd,bkd->bqd'")
    pi.add_argument("--dims", required=True, help="Comma-separated index sizes, e.g. 'm=4096,n=4096,k=4096'")
    pi.add_argument("--gpu", default="h100")
    pi.add_argument("--dtype", default="bf16")
    pi.add_argument("--atomic-dims", default="", help="Comma-separated barrier-coupled atomic dims, e.g. 'd' for FlashAttention")
    pi.add_argument("--verify-z3", action="store_true", help="Independently cross-check HBL alpha via Z3")
    pi.add_argument("--out", default=None, help="Optional path to emit runnable optimal Einsum + HBL Triton module")
    pi.add_argument("--json", action="store_true")

    px = sub.add_parser("expr", help="Saturate an arbitrary user tensor expression in DAG-aware TensorEGraph")
    px.add_argument("expression", help="Tensor expression, e.g. 'RMSNorm(X, g) @ W1 + RMSNorm(X, g) @ W2'")
    px.add_argument("--tensors", required=True, help="JSON object mapping symbol -> {'shape': [...], 'const': bool}")
    px.add_argument("--gpu", default="h100")
    px.add_argument("--dtype", default="bf16")
    px.add_argument("--train-mode", action="store_true")
    px.add_argument("--no-verify", action="store_true")
    px.add_argument("--json", action="store_true")

    ps = sub.add_parser("semiring", help="Semiring associativity check, Blelloch scan vs Chunkwise SSD Dual, and online monoids")
    ps.add_argument("kind", choices=SEMIRING_KINDS)
    ps.add_argument("--gpu", default="h100")
    ps.add_argument("--dtype", default="bf16")
    ps.add_argument("--batch", type=int, default=1)
    ps.add_argument("--seq-len", type=int, default=4096)
    ps.add_argument("--hidden", type=int, default=2048)
    ps.add_argument("--state-dim", type=int, default=64)
    ps.add_argument("--op-kind", default="softmax", choices=ONLINE_MONOID_OPS)
    ps.add_argument("--out", default=None, help="Optional path to write generated Chunkwise SSD Triton scaffold")
    ps.add_argument("--json", action="store_true")

    pf = sub.add_parser("fx", help="Discover and lower algebraic rewrites on a real PyTorch nn.Module with FP32 parity witness")
    pf.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:fn'")
    pf.add_argument("--input", required=True, help="Input tensor shape(s), e.g. '2,16,128' or '1,4,256;1,512,32'")
    pf.add_argument("--gpu", default="h100")
    pf.add_argument("--dtype", default="bf16")
    pf.add_argument("--no-verify", action="store_true")
    pf.add_argument("--json", action="store_true")

    pr = sub.add_parser("recurrence-fx", help="Trace a PyTorch recurrent nn.Module and auto-classify linear semiring vs nonlinear blocker")
    pr.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:fn'")
    pr.add_argument("--input", required=True, help="Input tensor shape(s)")
    pr.add_argument("--gpu", default="h100")
    pr.add_argument("--dtype", default="bf16")
    pr.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    gpu_o = _parse_single_gpu_spec(a.gpu, command="discover")

    if a.action == "monoid":
        rep = _discover_monoid(
            a.expr, _parse_kv_dims(str(a.dims), "dims"), gpu_o, dtype=a.dtype,
            max_rel_error=a.max_rel_error, input_scale=a.input_scale, verify_z3=not a.no_z3,
            verify_cpu=not a.no_verify_cpu, emit_triton=a.emit_triton, block_r=a.block_r,
            block_out=a.block_out, split_axis=not a.no_split_axis,
            emit_backward_remat=not a.no_backward_remat, out_path=a.out,
        )
        if a.json:
            print(json.dumps(rep, allow_nan=False, indent=2))
        else:
            from .monoid_synth import format_monoid_report
            print(format_monoid_report(rep))
            if "triton_emit" in rep:
                from .monoid_triton_emit import format_monoid_emit_report
                print(format_monoid_emit_report(rep["triton_emit"]))
        return

    if a.action == "egraph":
        rep = discover_egraph_rewrites(
            a.preset,
            gpu_o,
            dtype=a.dtype,
            eval_mode=not a.train_mode,
            verify_numeric=not a.no_verify,
            max_rel_error_budget=a.max_rel_err,
            batch_tokens=a.batch_tokens,
            seq_len=a.seq_len,
            hidden_dim=a.hidden,
            latent_dim=a.latent,
            rank=a.rank,
            kernel_size=a.kernel_size,
            mean_to_std_ratio=a.mean_to_std,
        )
    elif a.action == "einsum":
        dim_map = _parse_kv_dims(str(a.dims), "dims")
        atoms = [x.strip() for x in str(a.atomic_dims).split(",") if x.strip()]
        if a.out:
            rep = synthesize_einsum_kernel(
                a.equation, dim_map, gpu_o, dtype=a.dtype, atomic_dims=atoms, verify_z3=bool(a.verify_z3)
            )
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(str(rep["code"]))
        else:
            rep = solve_einsum_and_hbl_io(
                a.equation, dim_map, gpu_o, dtype=a.dtype, atomic_dims=atoms, verify_z3=bool(a.verify_z3)
            )
    elif a.action == "expr":
        tensors_obj = json.loads(str(a.tensors))
        if not isinstance(tensors_obj, dict):
            raise ValueError("--tensors must decode to a JSON object")
        rep = discover_egraph_from_expr(
            a.expression, tensors_obj, gpu_o, dtype=a.dtype, eval_mode=not a.train_mode, verify_numeric=not a.no_verify
        )
    elif a.action == "semiring":
        rep = analyze_semiring_and_recurrence(
            a.kind,
            gpu_o,
            dtype=a.dtype,
            batch=a.batch,
            seq_len=a.seq_len,
            hidden_dim=a.hidden,
            state_dim=a.state_dim,
            op_kind=a.op_kind,
            emit_scaffold=True,
        )
        if a.out and rep.get("code"):
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(str(rep["code"]))
    else:
        from .cli import _instantiate_model

        _lbl, mod = _instantiate_model(a.target, meta_init=False)
        ex_in = _materialize_fx_cli_inputs(str(a.input))
        if a.action == "recurrence-fx":
            rep = detect_recurrence_semiring_in_module(mod, ex_in, gpu_o, dtype=a.dtype, emit_scaffold=True)
        else:
            _, rep = discover_fx_rewrites(mod, ex_in, gpu_o, dtype=a.dtype, verify_numeric=not a.no_verify)

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_discover_report(rep))


def _cmd_autoopt(argv: list[str]) -> None:
    """Assisted autonomous operator optimization (`proofline autoopt <plan|init|propose|record|harness|status|export>`)."""
    from .op_autoopt import (
        AUTOOPT_MODES,
        OperatorOptSession,
        auto_optimize_operator,
        format_autoopt_report,
    )

    p = argparse.ArgumentParser(
        prog="proofline autoopt",
        description=(
            "Assisted autonomous operator optimization: discover algorithms, generate & pre-GPU prune "
            "candidate portfolios, emit paired benchmark harnesses, calibrate online from measurements, "
            "and mutate kernels from PTX/ptxas/SASS/NCU/parity evidence."
        ),
    )
    sub = p.add_subparsers(dest="action", required=True)

    def _add_spec_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--mode", choices=AUTOOPT_MODES, default="family")
        sp.add_argument("--spec-json", default=None, help="Raw JSON spec dict (overrides individual flags)")
        sp.add_argument("--family", default="gemm")
        sp.add_argument("--equation", default=None)
        sp.add_argument("--dims", default=None, help="Comma-separated k=int dims for einsum mode")
        sp.add_argument("--preset", default="mla_decode")
        sp.add_argument("--kind", default="mamba2")
        sp.add_argument("--gpu", default="h100")
        sp.add_argument("--dtype", default="bf16")
        sp.add_argument("--target-eff", type=float, default=0.85)
        sp.add_argument("--max-rel-error", type=_parse_cli_pos_float, default=None, help="Optional relative error budget for Pareto precision selection")
        sp.add_argument("--min-sqnr-db", type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0), default=None, help="Optional minimum SQNR in dB")
        sp.add_argument("--input-bound", type=_parse_cli_pos_float, default=6.0, help="Peak input magnitude bound for precision analysis")
        sp.add_argument("--outlier-ratio", type=_parse_cli_ge1_float, default=3.5, help="Peak-to-RMS activation outlier ratio")

    pp = sub.add_parser("plan", help="One-shot algorithmic discovery + candidate portfolio + 4-gate pre-GPU pruning")
    _add_spec_args(pp)
    pp.add_argument("--harness-out", default=None, help="Optional path to write runnable benchmark harness script")
    pp.add_argument("--json", action="store_true")

    pi = sub.add_parser("init", help="Create a persistent JSON OperatorOptSession on disk")
    pi.add_argument("--state", required=True, help="Path to session state JSON file")
    _add_spec_args(pi)
    pi.add_argument("--max-rounds", type=int, default=8)
    pi.add_argument("--patience", type=int, default=3)
    pi.add_argument("--json", action="store_true")

    ppr = sub.add_parser("propose", help="Propose next calibrated Top-K candidate batch from an existing session")
    ppr.add_argument("--state", required=True)
    ppr.add_argument("--batch-size", type=int, default=3)
    ppr.add_argument("--json", action="store_true")

    prc = sub.add_parser("record", help="Record measured trial + hardware evidence and spawn mutated next candidate")
    prc.add_argument("--state", required=True)
    prc.add_argument("--candidate-id", required=True)
    prc.add_argument("--measured-us", type=float, required=True)
    prc.add_argument("--parity-failed", action="store_true")
    prc.add_argument("--max-abs-diff", type=float, default=None)
    prc.add_argument("--ptx", default=None)
    prc.add_argument("--ptxas-log", default=None)
    prc.add_argument("--sass", default=None)
    prc.add_argument("--ncu-csv", default=None)
    prc.add_argument("--json", action="store_true")

    ph = sub.add_parser("harness", help="Export the runnable paired benchmark & FP32 parity harness from a session")
    ph.add_argument("--state", required=True)
    ph.add_argument("--out", default=None)

    pst = sub.add_parser("status", help="Inspect current session status, calibration, and stopping oracle")
    pst.add_argument("--state", required=True)
    pst.add_argument("--json", action="store_true")

    pex = sub.add_parser("export", help="Export winning parity-verified kernel source from a session")
    pex.add_argument("--state", required=True)
    pex.add_argument("--out", required=True)
    pex.add_argument("--json", action="store_true")

    a = p.parse_args(argv)

    def _build_spec() -> dict[str, Any]:
        if a.spec_json:
            obj = json.loads(str(a.spec_json))
            if not isinstance(obj, dict):
                raise ValueError("--spec-json must decode to a JSON object")
            return obj
        if a.mode == "family":
            return {"mode": "family", "family": a.family}
        if a.mode == "einsum":
            if not a.equation or not a.dims:
                raise ValueError("einsum mode requires --equation and --dims (or --spec-json)")
            return {"mode": "einsum", "equation": a.equation, "dim_sizes": _parse_kv_dims(str(a.dims), "dims")}
        if a.mode == "egraph":
            return {"mode": "egraph", "preset": a.preset}
        return {"mode": "semiring", "kind": a.kind}

    if a.action == "plan":
        gpu_o = _parse_single_gpu_spec(a.gpu, command="autoopt")
        rep = auto_optimize_operator(
            _build_spec(),
            gpu_o,
            dtype=a.dtype,
            target_efficiency=a.target_eff,
            max_rel_error=a.max_rel_error,
            min_sqnr_db=a.min_sqnr_db,
            input_bound=a.input_bound,
            outlier_ratio=a.outlier_ratio,
        )
        if a.harness_out:
            with open(a.harness_out, "w", encoding="utf-8") as fh:
                fh.write(str(rep["bench_harness_code"]))
    elif a.action == "init":
        gpu_o = _parse_single_gpu_spec(a.gpu, command="autoopt")
        sess = OperatorOptSession.create(
            a.state,
            _build_spec(),
            gpu_o,
            dtype=a.dtype,
            target_efficiency=a.target_eff,
            max_rounds=a.max_rounds,
            patience=a.patience,
            max_rel_error=a.max_rel_error,
            min_sqnr_db=a.min_sqnr_db,
            input_bound=a.input_bound,
            outlier_ratio=a.outlier_ratio,
        )
        rep = sess.status()
    elif a.action == "propose":
        rep = OperatorOptSession.load(a.state).propose_next_batch(batch_size=a.batch_size)
    elif a.action == "record":
        rep = OperatorOptSession.load(a.state).record_trial(
            a.candidate_id,
            a.measured_us,
            parity_passed=not a.parity_failed,
            max_abs_diff=a.max_abs_diff,
            ptx_source=a.ptx,
            ptxas_log=a.ptxas_log,
            sass_dump=a.sass,
            ncu_csv=a.ncu_csv,
        )
    elif a.action == "harness":
        sess = OperatorOptSession.load(a.state)
        code = str(sess.state["bench_harness_code"])
        if a.out:
            with open(a.out, "w", encoding="utf-8") as fh:
                fh.write(code)
            print(f"Wrote paired benchmark harness to {a.out}")
        else:
            print(code)
        return
    elif a.action == "status":
        rep = OperatorOptSession.load(a.state).status()
    else:
        rep = OperatorOptSession.load(a.state).export_winner(a.out)

    if getattr(a, "json", False):
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_autoopt_report(rep))


def _cmd_pareto(argv: list[str]) -> None:
    """Error-bounded precision & approximation Pareto optimizer (`proofline pareto <op|module>`)."""
    from .accuracy_pareto import (
        PARETO_OP_FAMILIES,
        analyze_operator_pareto,
        format_pareto_report,
        solve_mixed_precision_pareto,
    )

    p = argparse.ArgumentParser(
        prog="proofline pareto",
        description=(
            "Zero-GPU Error-Bounded Precision & Approximation Pareto optimizer: "
            "single-operator Pareto frontier with overflow/conditioning cliff gating ('op') "
            "or whole-model per-layer mixed-precision MCKP ('module')."
        ),
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="pareto_action", required=True)

    p_op = sub.add_parser("op", help="Compute Error-Speedup Pareto frontier for a single operator family", allow_abbrev=False)
    p_op.add_argument("family", choices=PARETO_OP_FAMILIES, help="Operator family")
    p_op.add_argument("--gpu", default="h100", help="Single GPU preset or profile .json")
    p_op.add_argument("--m", type=_parse_cli_pos_int, default=None, help="GEMM/MLP rows M (default 256)")
    p_op.add_argument("--n", type=_parse_cli_pos_int, default=None, help="GEMM/MLP output cols N (default 4096)")
    p_op.add_argument("--k", type=_parse_cli_pos_int, default=None, help="GEMM/MLP reduction dim K (default 4096)")
    p_op.add_argument("--batch", type=_parse_cli_pos_int, default=None, help="Batch size (default 1)")
    p_op.add_argument("--heads", type=_parse_cli_pos_int, default=None, help="Attention query heads (default 32)")
    p_op.add_argument("--kv-heads", type=_parse_cli_pos_int, default=None, help="Attention KV heads (default 8)")
    p_op.add_argument("--q-len", type=_parse_cli_pos_int, default=None, help="Attention query length (default 1024)")
    p_op.add_argument("--kv-len", type=_parse_cli_pos_int, default=None, help="Attention KV length (default 4096)")
    p_op.add_argument("--head-dim", type=_parse_cli_pos_int, default=None, help="Attention head dim (default 128)")
    p_op.add_argument("--no-causal", action="store_true", help="Disable causal attention mask")
    p_op.add_argument("--rows", type=_parse_cli_pos_int, default=None, help="Reduction/norm/softmax rows (default 4096)")
    p_op.add_argument("--hidden", type=_parse_cli_pos_int, default=None, help="Reduction/norm/softmax/MoE hidden dim (default 4096)")
    p_op.add_argument("--c-in", type=_parse_cli_pos_int, default=None, help="Conv2d input channels (default 256)")
    p_op.add_argument("--c-out", type=_parse_cli_pos_int, default=None, help="Conv2d output channels (default 256)")
    p_op.add_argument("--h", type=_parse_cli_pos_int, default=None, help="Conv2d height (default 64)")
    p_op.add_argument("--w", type=_parse_cli_pos_int, default=None, help="Conv2d width (default 64)")
    p_op.add_argument("--kernel-size", type=_parse_cli_pos_int, default=None, help="Conv2d kernel size (default 3)")
    p_op.add_argument("--experts", type=_parse_cli_pos_int, default=None, help="MoE total experts (default 64)")
    p_op.add_argument("--tokens", type=_parse_cli_pos_int, default=None, help="MoE total tokens (default 128)")
    p_op.add_argument("--top-k-experts", type=_parse_cli_pos_int, default=None, help="MoE active top-k experts (default 8)")
    p_op.add_argument("--ffn", type=_parse_cli_pos_int, default=None, help="MoE FFN hidden dim (default 14336)")
    p_op.add_argument("--input-bound", type=_parse_cli_pos_float, default=6.0, help="Peak input magnitude bound")
    p_op.add_argument("--outlier-ratio", type=_parse_cli_ge1_float, default=3.5, help="Peak-to-RMS activation outlier ratio")
    p_op.add_argument("--condition-number", type=_parse_cli_ge1_float, default=10.0, help="Operator condition number")
    p_op.add_argument("--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget")
    p_op.add_argument("--min-sqnr-db", type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0), default=None, help="Target minimum SQNR in dB")
    p_op.add_argument("--error-mode", choices=("typical_rms", "worst_case", "empirical_rms"), default="typical_rms")
    p_op.add_argument("--verify-cpu", action="store_true", help="Run CPU reference fake-quantization simulation")
    p_op.add_argument("--sparsity-calibrated", action="store_true", help="Assume 2:4 sparse weights are calibrated")
    p_op.add_argument("--no-sparse", action="store_true", help="Exclude 2:4 sparsity recipes")
    p_op.add_argument("--no-low-rank", action="store_true", help="Exclude low-rank SVD recipes")
    p_op.add_argument("--no-winograd", action="store_true", help="Exclude Winograd Conv2d recipes")
    p_op.add_argument("--seed", type=_parse_cli_seed_arg, default=0)
    p_op.add_argument("--json", action="store_true")

    p_mod = sub.add_parser("module", help="Solve whole-model per-layer mixed-precision MCKP on a PyTorch nn.Module", allow_abbrev=False)
    p_mod.add_argument("target", help="Python model factory spec 'module:fn' or 'file.py:Class(k=v)'")
    p_mod.add_argument("--input", required=True, type=_parse_cli_nonempty_str, help="Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'")
    p_mod.add_argument("--gpu", default="h100", help="Single GPU preset or profile .json")
    p_mod.add_argument("--max-rel-error", type=_parse_cli_pos_float, default=None, help="Target relative error budget")
    p_mod.add_argument("--min-sqnr-db", type=lambda v: _parse_cli_float_bounds(v, min_val=-20.0, max_val=240.0), default=None, help="Target minimum SQNR in dB")
    p_mod.add_argument("--no-verify-cpu", action="store_true", help="Skip end-to-end CPU mixed-precision verification")
    p_mod.add_argument("--no-auto-tighten", action="store_true", help="Disable automatic layer tightening on coupling overshoot")
    p_mod.add_argument("--no-cast-cost", action="store_true", help="Ignore inter-layer cast boundary traffic cost")
    p_mod.add_argument("--seed", type=_parse_cli_seed_arg, default=0)
    p_mod.add_argument("--json", action="store_true")

    a = p.parse_args(argv)
    gpu_o = _parse_single_gpu_spec(a.gpu, command=f"pareto {a.pareto_action}")

    with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
        if a.pareto_action == "op":
            shape_kw: dict[str, Any] = {}
            for attr_name, kw_name in (
                ("m", "m"),
                ("n", "n"),
                ("k", "k"),
                ("batch", "batch"),
                ("heads", "num_q_heads"),
                ("kv_heads", "num_kv_heads"),
                ("q_len", "q_len"),
                ("kv_len", "kv_len"),
                ("head_dim", "head_dim"),
                ("rows", "num_rows"),
                ("hidden", "hidden_dim"),
                ("c_in", "c_in"),
                ("c_out", "c_out"),
                ("h", "h"),
                ("w", "w"),
                ("kernel_size", "kernel_size"),
                ("experts", "num_experts"),
                ("tokens", "total_tokens"),
                ("top_k_experts", "top_k_experts"),
                ("ffn", "ffn_dim"),
            ):
                val = getattr(a, attr_name)
                if val is not None:
                    shape_kw[kw_name] = val
            if a.no_causal:
                shape_kw["causal"] = False
            rep = analyze_operator_pareto(
                a.family,
                gpu_o,
                input_bound=a.input_bound,
                outlier_ratio=a.outlier_ratio,
                condition_number=a.condition_number,
                max_rel_error=a.max_rel_error,
                min_sqnr_db=a.min_sqnr_db,
                error_mode=a.error_mode,
                verify_cpu=bool(a.verify_cpu),
                sparsity_calibrated=bool(a.sparsity_calibrated),
                include_sparse=not a.no_sparse,
                include_low_rank=not a.no_low_rank,
                include_winograd=not a.no_winograd,
                seed=a.seed,
                **shape_kw,
            )
        else:
            from .cli import _instantiate_model

            _lbl, mod = _instantiate_model(a.target, meta_init=False)
            ex_in = _materialize_fx_cli_inputs(str(a.input))
            rep = solve_mixed_precision_pareto(
                mod,
                ex_in,
                gpu_o,
                max_rel_error=a.max_rel_error,
                min_sqnr_db=a.min_sqnr_db,
                verify_end_to_end_cpu=not a.no_verify_cpu,
                auto_tighten=not a.no_auto_tighten,
                include_cast_boundary_cost=not a.no_cast_cost,
                seed=a.seed,
            )

    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_pareto_report(rep))


def _parse_kv_dims(raw: str, flag_name: str = "dims") -> dict[str, int]:
    out: dict[str, int] = {}
    for tok in raw.split(","):
        tok_s = tok.strip()
        if not tok_s:
            continue
        if "=" not in tok_s:
            raise ValueError(f"--{flag_name} entries must be 'k=int', got {tok_s!r}")
        k_s, v_s = tok_s.split("=", 1)
        out[k_s.strip()] = int(v_s.strip())
    return out


def _materialize_fx_cli_inputs(raw_in: str) -> Any:
    import torch
    from .cli import parse_input_spec

    segs = [seg.strip() for seg in raw_in.strip().split(";") if seg.strip()]
    if not segs:
        raise ValueError(f"--input must contain at least one shape spec, got {raw_in!r}")

    def _one(seg_s: str) -> Any:
        sp = parse_input_spec(seg_s)
        return torch.randn(tuple(sp.shape), dtype=torch.float32) if torch.is_tensor(sp) else torch.randn(*sp)

    return tuple(_one(seg) for seg in segs) if len(segs) > 1 else _one(segs[0])


def _cmd_mcp(argv: list[str]) -> None:
    p_mcp = argparse.ArgumentParser(
        prog="proofline mcp",
        description="Run the Proofline pure-stdlib JSON-RPC 2.0 stdio MCP server.",
    )
    p_mcp.parse_args(argv)
    from .mcp_server import serve_mcp_stdio

    serve_mcp_stdio()


_SUBCOMMAND_DISPATCH = {
    "check": _cmd_check,
    "fit": _cmd_fit,
    "diff": _cmd_diff,
    "gap": _cmd_gap,
    "plan": _cmd_plan,
    "cluster": _cmd_cluster,
    "discover": _cmd_discover,
    "forge": _cmd_forge,
    "autoopt": _cmd_autoopt,
    "pareto": _cmd_pareto,
    "blueprint": _cmd_blueprint,
    "optimize": _cmd_optimize,
    "schedule": _cmd_schedule,
    "bench": _cmd_bench,
    "autoloop": _cmd_autoloop,
    "locate-error": _cmd_locate_error,
    "verify-ptx": _cmd_verify_ptx,
    "calibrate": _cmd_calibrate,
    "lint-triton": _cmd_lint_triton,
    "mcp": _cmd_mcp,
}


def run_subcommand(argv: list[str]) -> bool:
    """Dispatch `argv` if `argv[0]` is a known verb subcommand. Returns True if handled."""
    if not argv or argv[0] not in KNOWN_SUBCOMMANDS:
        return False
    handler = _SUBCOMMAND_DISPATCH.get(argv[0])
    if handler is not None:
        handler(argv[1:])
    return True
