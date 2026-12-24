"""Serving and device comparisons, backed by the common fitting orchestration."""

from __future__ import annotations

import argparse
import json

from proofline.host.serving import FitRequest, ServingPlan, fit
from proofline.commands.options import CommandParser


def _cmd_fit(argv: list[str]) -> None:
    p = CommandParser(
        section="fit",
        prog="proofline fit",
        description="Size GPUs, quantizations, MoE offload, SLO Goodput, $/1M tok, and emit vLLM/SGLang/llama.cpp commands.",
    )
    p.add_target(
        "target", help="LLM preset, @recipe, HF config.json/dir, repo ID (with --online), or key=val spec"
    )
    p.add_argument("--gpu", setting="gpu", help="Single or Nx GPU spec, e.g. 'rtx5090_measured', '8xh200'")
    p.add_argument(
        "--compare-gpus", default=None, help="Comma-separated device/cluster specs to rank by $/1M tok"
    )
    p.add_argument("--prompt-len", type=int, setting="prompt_len")
    p.add_argument(
        "--gen-len",
        type=int,
        setting="gen_len",
        help="Output tokens; 0 ranks prefill by input tokens and TTFT",
    )
    p.add_argument("--quant", setting="quant")
    p.add_argument(
        "--kv-dtype",
        default=None,
        help="Explicit KV cache dtype override (e.g. fp16, bf16, fp8, int8)",
    )
    p.add_argument(
        "--lm-head-dtype",
        default=None,
        help="Explicit lm_head weight dtype override (e.g. fp16, bf16, fp32)",
    )
    p.add_argument(
        "--embed-dtype",
        default=None,
        help="Explicit embed_tokens weight dtype override (e.g. fp16, bf16, fp32)",
    )
    p.add_argument("--sweep", setting="sweep", help="Named catalogs.quantization_sweeps search domain")
    p.add_argument("--ttft-slo-ms", type=float, setting="ttft_slo_ms")
    p.add_argument("--tpot-slo-ms", type=float, setting="tpot_slo_ms")
    p.add_argument(
        "--prefix-hit", type=float, setting="prefix_hit", help="Prefix/Radix cache hit rate 0.0..0.99"
    )
    p.add_argument("--host-ram-gb", type=float, setting="host_ram_gb")
    p.add_argument("--host-bw-gbs", type=float, setting="host_bw_gbs")
    p.add_argument("--online", action="store_true")
    p.add_argument("--html", default=None)
    p.add_argument("--json", action="store_true")
    a: argparse.Namespace = p.parse_args(argv)

    specs: list[str] | None = (
        [s.strip() for s in a.compare_gpus.split(",") if s.strip()] if a.compare_gpus else None
    )
    request: FitRequest = FitRequest(
        target=a.target,
        gpu=a.gpu,
        prompt_len=a.prompt_len,
        gen_len=a.gen_len,
        quant=a.quant,
        sweep=a.sweep,
        ttft_slo_ms=a.ttft_slo_ms,
        tpot_slo_ms=a.tpot_slo_ms,
        prefix_cache_hit_rate=a.prefix_hit,
        compare_gpus=specs,
        online=a.online,
        host_ram_gb=a.host_ram_gb,
        host_bw_gbs=a.host_bw_gbs,
        kv_dtype=a.kv_dtype,
        lm_head_dtype=a.lm_head_dtype,
        embed_dtype=a.embed_dtype,
    )
    result: ServingPlan = fit(request)
    gpu, n_gpu, slo = result.gpu, result.count, result.slo
    launch, offload, econ = result.launch, result.offload, result.economics
    bundle = result.cli_payload()
    if a.html:
        from proofline.presentation.reporting import render_html_report
        from proofline.serving.quantization import LLMQuantSpec

        quant: LLMQuantSpec = LLMQuantSpec(
            a.quant,
            kv_dtype=a.kv_dtype,
            lm_head_dtype=a.lm_head_dtype,
            embed_dtype=a.embed_dtype,
        ).for_device(gpu)
        render_html_report(
            bundle,
            out_path=a.html,
            title=f"Proofline Fit — {slo['model']} on {n_gpu}x{gpu.name}",
            peak_tflops=quant.tensor_core_flops(gpu) * n_gpu / 1e12,
            bw_gbs=float(gpu.BW) * n_gpu / 1e9,
        )

    if a.json:
        print(json.dumps(bundle, indent=2, ensure_ascii=False, default=str, allow_nan=False))
        return

    prefill_only: bool = a.gen_len == 0
    rate: str = "best_input_tok_per_s" if prefill_only else "best_output_tok_per_s"
    cost: str = "best_usd_per_1m_input_tokens" if prefill_only else "best_usd_per_1m_output_tokens"
    unit: str = "input" if prefill_only else "out"
    target: str = f"TTFT<={a.ttft_slo_ms:g}ms"
    if not prefill_only:
        target += f", TPOT<={a.tpot_slo_ms:g}ms"
    print(
        f"[Fit] {slo['model']} on {n_gpu}x{gpu.name} ({slo['quant_label']}, "
        f"L0={a.prompt_len}, gen={a.gen_len}, SLO: {target})"
    )
    print(
        f"  VRAM weights={slo['vram_weights_GiB']:.2f} GiB | KV/seq={slo['kv_per_seq_MiB']:.2f} MiB | "
        f"TP={slo['tp_degree']} DP={slo['dp_replicas']} | fits={slo['fits_vram']} | mode={slo['recommended_mode']}"
    )
    if slo["meets_slo"]:
        if prefill_only:
            print(f"  Prefill={slo['best_prefill_ms']:.3f} ms")
        print(
            f"  Goodput={slo[rate]:.1f} {unit} tok/s | "
            f"Cost=${slo[cost]:.4f}/1M {unit} tok "
            f"(fleet ${slo['fleet_hourly_usd']:.2f}/hr)"
        )
    if not prefill_only and slo.get("pd_disaggregated_best"):
        pd = slo["pd_disaggregated_best"]
        print(
            f"  PD Split: {pd['prefill_gpus']}P + {pd['decode_gpus']}D -> "
            f"{pd['output_tok_per_s']:.1f} out tok/s (${pd['usd_per_1m_output_tokens']:.4f}/1M out tok)"
        )
    if offload is not None:
        memory: str = (
            f"  MoE Offload: pinned={offload['pinned_backbone_and_kv_GiB']:.1f} GiB | "
            f"experts={offload['routed_expert_pool_GiB']:.1f} GiB"
        )
        if prefill_only:
            print(
                f"{memory} | host required={offload['host_ram_required_GiB']:.1f} GiB | fits={offload['fits_tiered_vram_plus_host']}"
            )
        else:
            print(f"{memory} | DDR5 ceiling={offload['ceiling_cpu_expert_hybrid_tok_per_s']:.1f} tok/s")
    if econ is not None:
        print("\n[Serving Economics Ranking]")
        line: str = "%-20s %4s %6s %16s %12s %12s"
        print(line % ("Device", "GPUs", "SLO?", "Mode", f"{unit.title()}(tok/s)", f"$/1M {unit}"))
        print("-" * 75)
        for row in econ:
            print(
                line
                % (
                    row["device"][:20],
                    row["num_gpus"],
                    "yes" if row["meets_slo"] else "NO",
                    row["recommended_mode"],
                    f"{row[rate]:.1f}" if row["meets_slo"] else "—",
                    f"{row[cost]:.4f}" if row["meets_slo"] else "—",
                )
            )
    print("\n[Ready-to-Run Commands]")
    print(f"  vLLM     : {launch['vllm']}")
    print(f"  SGLang   : {launch['sglang']}")
    print(f"  llama.cpp: {launch['llama_cpp']}")

    for backend, command in launch.get("commands", {}).items():
        if backend not in ("vllm", "sglang", "llama_cpp"):
            print(f"  {backend:<9}: {command}")
    if a.html:
        print(f"\n[HTML] wrote interactive report to {a.html}")
