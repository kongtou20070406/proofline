"""MCP adapter for the shared fit application."""

from __future__ import annotations

from typing import Any

from proofline.commands.mcp.arguments import (
    _req_nonempty_str,
)
from proofline.commands.mcp.numbers import NumericFields
from proofline.commands.mcp.schema import _s
from proofline.config import effective_settings

_LIMITS: NumericFields = NumericFields(
    "fit",
    "prompt_len",
    "gen_len",
    "host_ram_gb",
    "host_bw_gbs",
    "ttft_slo_ms",
    "tpot_slo_ms",
    prefix_cache_hit_rate="prefix_hit",
)


def description() -> dict[str, Any]:
    policy: dict[str, Any] = effective_settings("fit")
    return {
        "description": (
            "Check if an LLM/MoE (HF config.json, preset, or .gguf) fits target GPU(s), sweep quantizations, "
            "compute SLO Goodput & $/1M tokens, and emit ready-to-run vLLM / SGLang / llama.cpp launch commands. "
            "gen_len=0 ranks prefill by TTFT and input-token economics; output metrics are inapplicable."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("LLM preset (e.g. 'deepseek-v3', 'llama3-70b'), HF config.json, or .gguf"),
                "gpu": _s(
                    "Single or Nx multi-GPU spec like '8xh200' or '2xrtx5090_measured'", default=policy["gpu"]
                ),
                "compare_gpus": {
                    "type": "array",
                    "items": _s(),
                    "description": "Optional list of GPU/cluster specs to rank by $/1M tok",
                },
                **_LIMITS.schema(policy),
                "quant": _s(default=policy["quant"]),
                "kv_dtype": _s("Optional explicit KV cache dtype override (e.g. fp16, bf16, fp8, int8)"),
                "lm_head_dtype": _s("Optional explicit lm_head weight dtype override (e.g. fp16, bf16, fp32)"),
                "embed_dtype": _s("Optional explicit embed_tokens weight dtype override (e.g. fp16, bf16, fp32)"),
                "sweep": _s("Named quantization sweep", default=policy["sweep"]),
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    }


def invoke(args: dict[str, Any]) -> dict[str, Any]:
    from proofline.host.serving import FitRequest, fit

    policy: dict[str, Any] = effective_settings("fit")
    compare: list[str] | None = None
    if "compare_gpus" in args:
        raw: Any = args["compare_gpus"]
        if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
            raise ValueError("'compare_gpus' must be a list of non-empty GPU spec strings")
        compare = [item.strip() for item in raw]
    kv_dtype: str | None = (
        _req_nonempty_str(args, "kv_dtype") if args.get("kv_dtype") is not None else None
    )
    lm_head_dtype: str | None = (
        _req_nonempty_str(args, "lm_head_dtype")
        if args.get("lm_head_dtype") is not None
        else None
    )
    embed_dtype: str | None = (
        _req_nonempty_str(args, "embed_dtype") if args.get("embed_dtype") is not None else None
    )
    request: FitRequest = FitRequest(
        target=_req_nonempty_str(args, "target"),
        gpu=_req_nonempty_str(args, "gpu", policy["gpu"]),
        **_LIMITS.decode(args, policy),
        quant=_req_nonempty_str(args, "quant", policy["quant"]),
        compare_gpus=compare,
        sweep=_req_nonempty_str(args, "sweep", policy["sweep"]),
        kv_dtype=kv_dtype,
        lm_head_dtype=lm_head_dtype,
        embed_dtype=embed_dtype,
    )
    return fit(request).mcp_payload()
