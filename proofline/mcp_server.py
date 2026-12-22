"""
mcp_server -- Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server (`proofline mcp`).

Exposes Proofline's core zero-GPU diagnostics to coding agents (Claude Code, Codex, Cursor,
Antigravity) without shelling out to fragile CLI text parsing:
  - `proofline_check`      : PyTorch module, HF config.json, GGUF, or ONNX unified diagnosis
  - `proofline_fit`        : Hardware fit, quant sweep, MoE offload, SLO Goodput, $/1M tok & launch commands
  - `proofline_diff`       : A/B model or hardware diff + regression gate
  - `proofline_advise`     : Ranked computation-graph optimization waterfall
  - `proofline_plan`       : Training saturation, LoRA/QLoRA, GRPO, and multi-GPU parallelism
  - `proofline_lint_triton`: Pre-GPU static Roofline & SM-wave audit for `@triton.jit` kernels
  - `proofline_blueprint`  : Zero-GPU Roofline kernel fusion partitioner & D2K prompt
  - `proofline_verify_ptx` : Static/symbolic PTX & Triton HB/race/deadlock, Z3, and FP error audit
  - `proofline_optimize`   : Multi-layer low-level GPU optimization planner (+ non-GEMM & hw reconciliation)
  - `proofline_schedule`   : Direct discrete kernel schedule solver (Attention/MLA, MoE Grouped GEMM, Fused Reduction, GEMM)
  - `proofline_reconcile`  : Predicted-vs-Measured/Compiled reconciliation for NCU CSV, SASS, Inductor cache & ptxas logs
  - `proofline_bench`      : Optional interleaved paired benchmark + FP32 numerical parity & 95% CI gate
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from typing import Any

from . import __version__


MCP_PROTOCOL_VERSION = "2024-11-05"


def _s(
    desc: str | None = None, *, default: str | None = None, enum: list[str] | None = None,
    nonempty: bool = False, pattern: str | None = None, min_len: int | None = None, max_len: int | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "string"}
    if nonempty:
        d["minLength"], d["pattern"] = 1, "\\S"
    if min_len is not None:
        d["minLength"] = min_len
    if max_len is not None:
        d["maxLength"] = max_len
    if pattern is not None:
        d["pattern"] = pattern
    if enum is not None:
        d["enum"] = enum
    if default is not None:
        d["default"] = default
    if desc is not None:
        d["description"] = desc
    return d


def _ns(desc: str | None = None, *, default: str | None = None) -> dict[str, Any]:
    return _s(desc, default=default, nonempty=True)


def _b(desc: str | None = None, *, default: bool | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "boolean"}
    if default is not None:
        d["default"] = default
    if desc is not None:
        d["description"] = desc
    return d


def _i(lo: int | None = None, hi: int | None = None, *, default: int | None = None, desc: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "integer"}
    if default is not None:
        d["default"] = default
    if lo is not None:
        d["minimum"] = lo
    if hi is not None:
        d["maximum"] = hi
    if desc is not None:
        d["description"] = desc
    return d


def _n(lo: float | None = None, hi: float | None = None, *, gt: float | None = None, default: float | None = None, desc: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"type": "number"}
    if default is not None:
        d["default"] = default
    if lo is not None:
        d["minimum"] = lo
    if gt is not None:
        d["exclusiveMinimum"] = gt
    if hi is not None:
        d["maximum"] = hi
    if desc is not None:
        d["description"] = desc
    return d


def _strip_meta(prop: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in prop.items() if k not in ("default", "description")}


def _act_branch(
    act: str, props: dict[str, Any], keys: list[str] | tuple[str, ...] | None = None,
    *, req: list[str] | tuple[str, ...] | None = None, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p: dict[str, Any] = {"action": {"const": act}}
    if keys is not None:
        for k in keys:
            p[k] = _strip_meta(props[k])
    else:
        p.update(props)
    then: dict[str, Any] = {}
    if req is not None:
        then["required"] = ["action", *req]
    if extra:
        then.update(extra)
    then["properties"] = p
    then["additionalProperties"] = False
    return {"if": {"properties": {"action": {"const": act}}}, "then": then}


_INT64_MAX = 9223372036854775807
_OBJ: dict[str, Any] = {"type": "object"}
_BACKEND_RE = "^(cuda|cpu|mps|cuda:[0-9]+)$"
_STR_OR_NONEMPTY_OBJ: dict[str, Any] = {"anyOf": [_ns(), {"type": "object", "minProperties": 1}]}
_STR_OBJ_ARR: dict[str, Any] = {"anyOf": [_ns(), _OBJ, {"type": "array"}]}
_RECOMPUTE_ENUM = ["auto", "store_all", "recompute_cheap"]
_RED_OP_ENUM = ["rmsnorm", "layernorm", "softmax", "cross_entropy", "rmsnorm_residual_rope"]
_LAUNCH_MODE_ENUM = [
    "eager_triton_python", "eager_cpp_aot_launcher", "cuda_graph_capture",
    "pdl_cuda_graph_chain", "grouped_single_launch", "persistent_megakernel",
]
_FORGE_FAM_ENUM = ["gemm", "attention", "reduction", "moe", "fused_mlp", "recurrent_megakernel"]
_BWD_GATE: dict[str, Any] = {
    "if": {"properties": {"include_backward": {"const": True}}, "required": ["include_backward"]},
    "else": {"not": {"anyOf": [{"required": ["recompute_policy"]}, {"required": ["memory_budget_mb"]}]}},
}
_SCHED_COMMON: dict[str, Any] = {
    "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
    "top_k": _i(1, 20, default=3), "max_regs_per_thread": _i(1, 255, default=255),
}


def _sched_fam(fam: str, extra_props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"family": {"const": fam}, **_SCHED_COMMON, **extra_props},
        "required": ["family"],
        "additionalProperties": False,
    }


_AUTOLOOP_PROPS: dict[str, Any] = {
    "action": _s(enum=["prune", "diagnose", "session_init", "session_status", "session_eval"]),
    "state_path": _ns("Path to OptimizationSession JSON file"),
    "baseline": _ns("Baseline module/factory spec"),
    "candidate": _ns("Single candidate module/factory spec (for session_eval)"),
    "candidate_id": _ns("Candidate ID (for session_eval)"),
    "candidates": {"type": "array", "minItems": 1, "description": "List of model specs or schedule candidate dicts for zero-GPU pruning", "items": _STR_OR_NONEMPTY_OBJ},
    "input_spec": _ns("Input shape/spec e.g. '4,128,512'"),
    "gpu": _ns("Target GPU preset or profile JSON path (defaults to 'rtx5090_measured' for init/prune/diagnose; optional in session_eval and if supplied must match session GPU)"),
    "dtype": _ns("Target numeric precision (defaults to 'bf16' for init/prune/diagnose; inherits session dtype in session_eval)"),
    "eval_mode": _b("Eval mode flag (defaults to True for init/prune/diagnose; inherits session eval_mode in session_eval)"),
    "top_k": _i(1, 200, default=5), "min_expected_speedup_x": _n(gt=0.0, default=1.0),
    "memory_budget_mb": _n(gt=0.0), "max_regs_per_thread": _i(1, 255, default=128),
    "prune_pareto_dominated": _b(default=False), "measured_latency_us": _n(gt=0.0),
    "target_efficiency": _n(1e-3, 1.0, default=0.9), "patience_no_gain": _i(1, 100, default=2),
    "min_remaining_headroom_x": _n(1.0, default=1.05),
    "ptx_source": _ns(), "ptxas_log": _ns(), "ncu_csv": _STR_OR_NONEMPTY_OBJ,
    "sass_dump": _STR_OR_NONEMPTY_OBJ, "inductor_cache": _STR_OR_NONEMPTY_OBJ, "inductor_code": _ns(),
    "backend": _s(pattern=_BACKEND_RE), "warmup": _i(0, default=4), "iters": _i(1, default=12),
    "flush_l2": _b(default=True), "allow_shared_gpu": _b(default=False), "check_parity": _b(default=True),
    "skip_prune": _b(default=False), "seed": _i(0, _INT64_MAX, default=0), "notes": _s(),
}

_CLUSTER_PROPS: dict[str, Any] = {
    "action": _s(enum=["numbers", "train", "recommend_train", "serve", "reconcile"]),
    "model": _ns(), "gpu": _ns(default="gb200"), "topology": _ns(), "storage": _ns(),
    "world_size": _i(1, default=1024), "quant": _ns(), "prompt_len": _i(1), "kv_dtype": _ns(),
    "cross_dc_rtt_ms": _n(gt=0.0), "dp": _i(1), "tp": _i(1), "pp": _i(1), "cp": _i(1), "ep": _i(1),
    "zero_stage": _i(0, 3), "seq_len": _i(1), "global_batch_seqs": _i(1), "micro_batch_seqs": _i(1),
    "pipeline_schedule": _s(enum=["1f1b", "interleaved_1f1b", "zero_bubble", "dualpipe"]),
    "vpp_chunks": _i(1), "deepep_overlap": _b(), "sequence_parallel": _b(),
    "activation_checkpointing": _s(enum=["none", "selective", "full"]), "moe_skew_factor": _n(1.0),
    "checkpoint_mode": _s(enum=["async_local_nvme", "async_parallel_fs", "sync_parallel_fs", "sync_object_store"]),
    "gpu_afr": _n(0.0, 20.0), "restart_recovery_min": _n(0.0), "rank_jitter_cv": _n(0.0, 1.0),
    "use_z3": _b(), "min_goodput_mfu_pct": _n(0.0, 100.0), "min_ettr": _n(0.0, 1.0),
    "top_k": _i(1, 20), "mode": _s(enum=["auto", "colocated", "pd_disaggregated"]),
    "prefill_tp": _i(1), "prefill_ep": _i(1), "decode_tp": _i(1), "decode_ep": _i(1),
    "prompt_len_cv": _n(0.0, 5.0), "gen_len": _i(1), "gen_len_cv": _n(0.0, 5.0),
    "request_mix": {"type": "array", "minItems": 1, "items": _OBJ},
    "arrival_qps": _n(gt=0.0), "ttft_p99_slo_ms": _n(gt=0.0), "tpot_p99_slo_ms": _n(gt=0.0),
    "base_prefix_hit_rate": _n(0.0, 0.99), "prefix_router": _s(enum=["kv_aware_hash", "round_robin"]),
    "kv_transfer_path": _s(enum=["auto", "scale_up_nvlink", "leaf_rdma_nixl", "spine_rdma_nixl"]),
    "layerwise_kv_transfer": _b(), "chunked_prefill": _b(),
    "loop_depth_dist": {"type": "object", "minProperties": 1},
    "depth_batching_mode": _s(enum=["compare", "synchronous", "continuous_depth"]),
    "prediction": _OBJ, "nccl_trace": _STR_OBJ_ARR, "flight_recorder": _STR_OBJ_ARR,
    "training_log": _STR_OBJ_ARR, "serving_log": _STR_OBJ_ARR, "tolerance_pct": _n(gt=0.0, hi=200.0),
}

_FORGE_PROPS: dict[str, Any] = {
    "action": _s(enum=["launch", "scaffold", "iterate", "fx_codegen"]),
    "gpu": _ns(default="rtx5090_measured"), "kernel_est_us": _n(0.0), "kernel_floor_us": _n(gt=0.0),
    "measured_us": _n(gt=0.0), "num_kernels_in_chain": _i(1, default=1),
    "static_shapes": _b(default=True), "has_host_sync": _b(default=False),
    "homogeneous_batch_launches": _b(default=False), "can_fuse_megakernel": _b(default=False),
    "smem_union_kb": _n(0.0), "regs_union": _i(1, 512), "family": _s(enum=_FORGE_FAM_ENUM),
    "dtype": _ns(default="bf16"), "backend": _s(enum=["triton", "cuda"], default="triton"),
    "include_launch_wrapper": _b(default=True), "max_regs_per_thread": _i(1, 255, default=255),
    "m": _i(1), "n": _i(1), "k": _i(1), "batch": _i(1), "num_q_heads": _i(1), "num_kv_heads": _i(1),
    "q_len": _i(1), "kv_len": _i(1), "head_dim": _i(1), "causal": _b(), "op_kind": _s(enum=_RED_OP_ENUM),
    "num_rows": _i(1), "hidden_dim": _i(1), "recurrent_steps": _i(2, 256),
    "num_experts": _i(1), "total_tokens": _i(1), "top_k_experts": _i(1), "ffn_dim": _i(1),
    "skew_factor": _n(1.0), "current_launch_mode": _s(enum=_LAUNCH_MODE_ENUM),
    "target_efficiency": _n(0.1, 1.0), "ptx_source": _ns(), "ptxas_log": _ns(),
    "ncu_csv": _ns(), "sass_dump": _ns(), "error_report": _OBJ, "bench_report": _OBJ, "schedule_hint": _OBJ,
    "target": _ns("PyTorch module factory spec ('file.py:Class(k=v)' or 'module:fn')"),
    "input_shape": _ns("Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'"),
    "max_rel_error": _n(gt=0.0, desc="Optional relative error budget for automatic mixed-precision planning"),
    "fuse_fp8_epilogue": _b("Fuse blockwise FP8 quantization epilogue into GEMM kernels", default=False),
    "verify_cpu": _b("Verify lowered fused execution sequence against FP32 module on CPU", default=True),
    "out_path": _ns("Optional output file path to write combined runnable Triton Python module"),
}

_MONOID_KEYS = (
    "expression", "dim_sizes", "gpu", "dtype", "verify_z3", "verify_cpu", "emit_triton",
    "max_rel_error", "input_scale", "block_r", "block_out", "split_axis", "emit_backward_remat", "out_path",
)

_DISCOVER_PROPS: dict[str, Any] = {
    "verify_cpu": _b(), "emit_triton": _b(), "max_rel_error": _n(gt=0.0), "input_scale": _n(gt=0.0),
    "block_r": _i(1), "block_out": _i(1), "split_axis": _b(), "emit_backward_remat": _b(),
    "out_path": _ns("Write the generated Triton module for an exact match"),
    "preset": _s(enum=[
        "mla_decode", "mla_output", "lora_linear", "norm_linear_chain", "layernorm_linear",
        "softmax_scale_absorb", "kronecker_layer", "woodbury_solve",
        "conv_winograd_stability", "variance_stability", "strassen_check",
    ]),
    "gpu": _ns(), "dtype": _ns(), "eval_mode": _b(), "verify_numeric": _b(),
    "max_rel_error_budget": _n(gt=0.0), "batch_tokens": _i(1), "seq_len": _i(1),
    "hidden_dim": _i(2), "latent_dim": _i(1), "rank": _i(1), "kernel_size": _i(1),
    "mean_to_std_ratio": _n(0.0), "equation": _s(min_len=3, pattern="->"),
    "dim_sizes": {"type": "object", "additionalProperties": _i(1)},
    "atomic_dims": {"type": "array", "items": _s(min_len=1, max_len=1)},
    "verify_z3": _b(), "emit_code": _b(), "expression": _ns(), "tensors": _OBJ,
    "kind": _s(enum=["linear_recurrence", "ssm", "mamba2", "linear_attention", "gla", "nonlinear_recurrence", "online_monoid"]),
    "batch": _i(1), "state_dim": _i(1),
    "op_kind": _s(enum=["softmax", "attention", "layernorm", "welford_variance", "logsumexp"]),
    "emit_scaffold": _b(), "target": _ns(), "input_shape": _ns(),
}

_AUTOOPT_PROPS: dict[str, Any] = {
    "spec": _OBJ, "state_path": _ns(), "gpu": _ns(), "dtype": _ns(),
    "target_efficiency": _n(0.1, 1.0), "max_candidates": _i(1, 16), "verify_numeric": _b(),
    "max_rounds": _i(1, 200), "patience": _i(1, 50), "batch_size": _i(1, 16),
    "candidate_id": _ns(), "measured_us": _n(gt=0.0), "parity_passed": _b(),
    "max_abs_diff": _n(0.0), "ptx_source": _ns(), "ptxas_log": _ns(), "sass_dump": _ns(),
    "ncu_csv": _ns(), "error_report": _OBJ, "bench_report": _OBJ, "current_config": _OBJ,
    "floor_us": _n(gt=0.0), "schedule_hint": _OBJ,
    "max_rel_error": _n(gt=0.0), "min_sqnr_db": _n(-20.0, 240.0),
    "input_bound": _n(gt=0.0), "outlier_ratio": _n(1.0),
}

_PARETO_FAM_ENUM = [
    "gemm", "attention", "conv2d", "reduction", "rmsnorm", "layernorm", "softmax", "mlp", "moe",
]

_PARETO_PROPS: dict[str, Any] = {
    "action": _s(enum=["operator", "module"]),
    "op_family": _s("Operator family", enum=_PARETO_FAM_ENUM),
    "gpu": _ns("Single GPU preset (e.g. 'h100', 'b200', 'rtx5090_measured') or profile .json", default="h100"),
    "input_bound": _n(gt=0.0, default=6.0, desc="Peak input magnitude bound for overflow/rounding analysis"),
    "outlier_ratio": _n(1.0, default=3.5, desc="Peak-to-RMS activation outlier ratio"),
    "condition_number": _n(1.0, default=10.0, desc="Operator condition number"),
    "error_budgets": {"type": "array", "minItems": 1, "items": _n(gt=0.0), "description": "Optional list of relative error budgets"},
    "max_rel_error": _n(gt=0.0, desc="Optional maximum relative error budget"),
    "min_sqnr_db": _n(-20.0, 240.0, desc="Optional minimum SQNR in dB"),
    "error_mode": _s(enum=["typical_rms", "worst_case", "empirical_rms"], default="typical_rms"),
    "verify_cpu": _b("Run CPU reference fake-quantization simulation", default=False),
    "sparsity_calibrated": _b("Assume 2:4 sparse weights are calibrated", default=False),
    "include_sparse": _b(default=True),
    "include_low_rank": _b(default=True),
    "include_winograd": _b(default=True),
    "seed": _i(0, _INT64_MAX, default=0),
    "m": _i(1), "n": _i(1), "k": _i(1), "batch": _i(1),
    "num_q_heads": _i(1), "num_kv_heads": _i(1), "q_len": _i(1), "kv_len": _i(1), "head_dim": _i(1), "causal": _b(),
    "num_rows": _i(1), "hidden_dim": _i(1),
    "c_in": _i(1), "c_out": _i(1), "h": _i(1), "w": _i(1), "kernel_size": _i(1),
    "num_experts": _i(1), "total_tokens": _i(1), "top_k_experts": _i(1), "ffn_dim": _i(1),
    "target": _ns("PyTorch module factory spec ('file.py:Class(k=v)' or 'module:fn')"),
    "input_shape": _ns("Input tensor shape(s), e.g. '4,128' or '2,16,128;2,16,128'"),
    "verify_end_to_end_cpu": _b("Verify composed mixed-precision module end-to-end on CPU", default=True),
    "auto_tighten": _b("Automatically tighten layers if nonlinear coupling exceeds budget", default=True),
    "include_cast_boundary_cost": _b("Include inter-layer cast boundary traffic cost in MCKP", default=True),
}


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "proofline_check",
        "description": (
            "Zero-GPU latency, VRAM, and bottleneck check for a PyTorch model spec ('file.py:Class(k=v)' or "
            "'torch.nn:Linear(4096,4096)'), local HuggingFace config.json/dir, LLM preset, .gguf, or .onnx file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("Model spec, LLM preset, config.json, .gguf, or .onnx path"),
                "input_spec": _s("PyTorch input spec e.g. '1,256,512' or '1,512:long'"),
                "gpu": _s("Single GPU preset (e.g. 'h200', 'rtx5090_measured') or profile .json", default="rtx5090_measured"),
                "dtype": _s(default="bf16"), "prompt_len": _i(1, default=4096), "gen_len": _i(1, default=256),
                "quant": _s(default="w4a16"), "formal_z3": _b(default=False),
            },
            "required": ["target"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_fit",
        "description": (
            "Check if an LLM/MoE (HF config.json, preset, or .gguf) fits target GPU(s), sweep quantizations, "
            "compute SLO Goodput & $/1M tokens, and emit ready-to-run vLLM / SGLang / llama.cpp launch commands."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("LLM preset (e.g. 'deepseek-v3', 'llama3-70b'), HF config.json, or .gguf"),
                "gpu": _s("Single or Nx multi-GPU spec like '8xh200' or '2xrtx5090_measured'", default="rtx5090_measured"),
                "compare_gpus": {"type": "array", "items": _s(), "description": "Optional list of GPU/cluster specs to rank by $/1M tok"},
                "prompt_len": _i(1, default=4096), "gen_len": _i(1, default=512), "quant": _s(default="w4a16"),
                "ttft_slo_ms": _n(gt=0.0, default=1000.0), "tpot_slo_ms": _n(gt=0.0, default=50.0),
                "prefix_cache_hit_rate": _n(0.0, 1.0, default=0.0),
            },
            "required": ["target"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_diff",
        "description": "Compare two PyTorch models, LLM configs, or two GPUs side by side and optionally check a regression budget.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_a": _s(), "target_b": _s(), "input_spec": _s(),
                "gpu_a": _s(default="rtx5090_measured"), "gpu_b": _s(),
                "dtype": _s(default="bf16"), "max_regression_pct": _n(),
            },
            "required": ["target_a", "target_b"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_advise",
        "description": "Run ranked computation-graph optimization waterfall (saved microseconds & concrete actions) on a PyTorch model or .gguf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _ns(), "input_spec": _ns("Required for PyTorch module targets (e.g. '1,256,512')"),
                "gpu": _ns(default="rtx5090_measured"), "dtype": _ns(default="bf16"), "include_backward": _b(default=False),
            },
            "required": ["target"],
            "if": {"properties": {"target": {"not": {"pattern": "\\.[gG][gG][uU][fF]\\s*$"}}}},
            "then": {"required": ["target", "input_spec"]},
            "else": {"properties": {"include_backward": {"const": False}}},
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_plan",
        "description": "Plan full fine-tuning saturation, LoRA/QLoRA, GRPO post-training, or multi-GPU parallelism.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": _s(enum=["train_saturate", "lora", "grpo", "recommend_parallel"], default="lora"),
                "target": _s(), "input_spec": _s("Required for PyTorch module targets (e.g. '4,128,512')"),
                "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
                "base_quant": _s("Base weight quant for mode='lora' (default 'nf4') or rollout quant for mode='grpo' (default dtype)"),
                "lora_rank": _i(0, desc="LoRA rank (>=1 for mode='lora' default 16; >=0 for mode='grpo' default 0)"),
                "world_size": _i(1, desc="Cluster GPU count (only mode='grpo' or 'recommend_parallel')"),
                "group_size": _i(1, default=8, desc="GRPO group size (only mode='grpo')"),
                "batch_size": _i(1, desc="Batch size / prompts_per_batch (only mode='lora' or 'grpo', default 4)"),
                "seq_len": _i(1, desc="Sequence length (only mode='lora' default 2048, or mode='grpo' >=2 splitting prompt/gen)"),
                "prompt_len": _i(1, desc="Prompt length (only mode='grpo', default 512)"),
                "gen_len": _i(1, desc="Generation length (only mode='grpo', default 512)"),
            },
            "required": ["target"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_lint_triton",
        "description": "Static pre-GPU Roofline, SM-wave fill, SMEM limit, and coalescing linter for a @triton.jit kernel ('file.py:kernel_fn').",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("'file.py:kernel_fn' or 'module:kernel_fn'"),
                "grid": {"type": "array", "minItems": 1, "items": _i(1), "default": [128]},
                "block_sizes": {"type": "object", "additionalProperties": _i(1)},
                "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
            },
            "required": ["target"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_blueprint",
        "description": (
            "Zero-GPU Roofline kernel fusion partitioner: synthesizes multi-kernel Mermaid blueprint, "
            "2D SRAM Halo tiles, FlashAttention/FlashDecoding online-softmax tiling, Min-Cut L2 edges, "
            "eval static caches, joint forward+backward & rematerialization planning, PipeLink SM resource contracts, "
            "and D2K-Bench L1/L2/L3 coding prompt."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("'file.py:Class(k=v)' or 'module:factory'"),
                "input_spec": _s("Input shape/spec e.g. '2,64,128,128' or '1,1024,512'"),
                "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
                "eval_mode": _b("Evaluate in inference mode (defaults to false when include_backward=true, else true)"),
                "include_backward": _b(default=False),
                "recompute_policy": _s("Allowed only when include_backward=true (defaults to 'auto')", enum=_RECOMPUTE_ENUM),
                "memory_budget_mb": _n(gt=0.0), "max_regs_per_thread": _i(1, 255, default=128),
                "max_halo_radius": _i(0), "emit_tensorlean": _b(default=False),
            },
            "required": ["target", "input_spec"], **_BWD_GATE, "additionalProperties": False,
        },
    },
    {
        "name": "proofline_verify_ptx",
        "description": (
            "Static and symbolic PTX / Triton kernel soundness audit: checks happens-before barriers, "
            "SMEM/TMA/wgmma races, warp divergence deadlocks, Z3 int32/loop/TMA counterexamples, "
            "and inductive FP round-off bounds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ptx_source": _s("Raw PTX source text or path to a .ptx file"),
                "target": _s("'file.py:kernel_fn' or 'module:kernel_fn' for a @triton.jit kernel"),
                "arch": _s("Target GPU arch (e.g. 'sm_90a', 'sm_100a', 'sm_120') or preset name"),
                "max_dim": _i(1, default=131072), "dtype": _s(default="bf16"),
                "rtol": _n(0.0), "atol": _n(0.0),
                "tol_mode": _s(enum=["allclose", "scaled", "equal"], default="allclose"),
                "input_bound": _n(gt=0.0, default=6.0), "use_z3": _b(default=True),
            },
            "oneOf": [{"required": ["ptx_source"]}, {"required": ["target"]}],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_optimize",
        "description": (
            "Multi-layer zero-GPU low-level optimization planner: tensor stride/layout/coalescing audit, "
            "SMEM 32-bank conflict & XOR-swizzle analysis, competitive GEMM tile/Split-K/Stream-K solver, "
            "independent counterfactual plan comparison, optional Z3 schedule certificates, PTX/ptxas/Inductor "
            "static audits, per-metric evidence provenance, and narrowed Triton autotune configs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("'file.py:Class(k=v)' or 'module:factory'"),
                "input_spec": _s("Input shape/spec e.g. '1,256,512' or '2,64,128,128'"),
                "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
                "depth": _s(enum=["graph", "kernel", "warp", "instruction"], default="warp"),
                "top_k": _i(1, 20, default=3),
                "eval_mode": _b("Defaults to false when include_backward=true, else true"),
                "include_backward": _b(default=False),
                "recompute_policy": _s("Allowed only when include_backward=true (defaults to 'auto')", enum=_RECOMPUTE_ENUM),
                "memory_budget_mb": _n(gt=0.0), "max_regs_per_thread": _i(1, 255, default=128),
                "emit_triton": _b(default=False), "use_z3": _b(default=False),
                "ptx_source": _s(), "ptxas_log": _s(), "inductor_code": _s(), "trace_json": _s(),
                "ncu_csv": _s("Optional Nsight Compute CSV path or raw text for MEASURED counter reconciliation"),
                "sass_dump": _s("Optional cuobjdump/nvdisasm SASS path or raw text"),
                "inductor_cache": _s("Optional TorchInductor / .triton/cache directory path"),
                "target_kernel_name": _s("Optional kernel name to bind identity in NCU/SASS reconciliation"),
            },
            "required": ["target", "input_spec"], **_BWD_GATE, "additionalProperties": False,
        },
    },
    {
        "name": "proofline_schedule",
        "description": (
            "Direct zero-GPU discrete kernel schedule solver for Attention (FlashAttention/GQA/MLA/Paged-KV/split-KV), "
            "MoE Grouped GEMM (routing skew & persistent vs padded vs looped), Row-wise Fused Reductions "
            "(RMSNorm/LayerNorm/Softmax/CrossEntropy/RoPE crossover), or Dense GEMM."
        ),
        "inputSchema": {
            "type": "object",
            "oneOf": [
                _sched_fam("attention", {
                    "kv_dtype": _s(), "batch": _i(1), "num_q_heads": _i(1), "num_kv_heads": _i(1),
                    "q_len": _i(1), "kv_len": _i(1), "head_dim": _i(1), "v_head_dim": _i(1),
                    "causal": _b(default=True), "mla_kv_lora_rank": _i(1), "mla_rope_dim": _i(1),
                    "paged_kv_block_size": _i(1),
                }),
                _sched_fam("moe", {
                    "weight_dtype": _s(), "num_experts": _i(1), "total_tokens": _i(1), "top_k_experts": _i(1),
                    "hidden_dim": _i(1), "ffn_dim": _i(1), "routing_counts": {"type": "array", "items": _i(0)},
                    "skew_factor": _n(1.0), "gated_mlp": _b(default=True),
                }),
                _sched_fam("reduction", {"op_kind": _s(enum=_RED_OP_ENUM), "num_rows": _i(1), "hidden_dim": _i(1)}),
                _sched_fam("gemm", {"batch": _i(1), "m": _i(1), "n": _i(1), "k": _i(1), "use_z3": _b(default=False)}),
            ],
        },
    },
    {
        "name": "proofline_reconcile",
        "description": (
            "Reconcile Proofline's static/estimated optimization predictions against real Nsight Compute (`ncu --csv`), "
            "SASS disassembly (`cuobjdump --dump-sass`), TorchInductor/Triton cache artifacts, or `ptxas --verbose` logs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": _s("Optional PyTorch module spec to generate predictions for reconciliation"),
                "input_spec": _s("Required when target is provided"),
                "gpu": _s(default="rtx5090_measured"), "dtype": _s(default="bf16"),
                "ncu_csv": _s("Path or raw text of Nsight Compute CSV"),
                "sass_dump": _s("Path or raw text of cuobjdump/nvdisasm SASS"),
                "inductor_cache": _s("Directory path for TorchInductor debug or .triton/cache"),
                "ptxas_log": _s("Path or raw text of ptxas --verbose output"),
                "target_kernel_name": _s("Optional kernel name to bind identity in NCU/SASS dumps"),
            },
            "anyOf": [{"required": [k]} for k in ("ncu_csv", "sass_dump", "inductor_cache", "ptxas_log")],
            "dependentRequired": {"target": ["input_spec"], "input_spec": ["target"]},
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_bench",
        "description": (
            "Optional paired idle-GPU (or CPU) benchmark with L2 flush, interleaved A/B-B/A 95% bootstrap CI, "
            "and FP32 numerical parity gate turning UNMEASURED speedups into MEASURED evidence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": _s("Baseline PyTorch spec ('file.py:Class(k=v)')"),
                "candidate": _s("Candidate PyTorch spec ('file.py:Class(k=v)')"),
                "input_spec": _s("Input shape/spec e.g. '1,256,512'"),
                "dtype": _s(default="bf16"), "backend": _s(enum=["cuda", "cpu", "mps"]),
                "warmup": _i(0, default=8), "iters": _i(1, default=30),
                "flush_l2": _b(default=True), "allow_shared_gpu": _b(default=False), "check_parity": _b(default=True),
                "rtol": _n(0.0), "atol": _n(0.0), "seed": _i(0, _INT64_MAX, default=0), "max_regression_pct": _n(),
            },
            "required": ["baseline", "candidate", "input_spec"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_autoloop",
        "description": (
            "General-purpose closed-loop optimization accelerator: zero-GPU candidate pruning & Pareto ranking, "
            "residual latency gap attribution & stopping oracle, and stateful optimization session management."
        ),
        "inputSchema": {
            "type": "object",
            "properties": _AUTOLOOP_PROPS,
            "required": ["action"],
            "allOf": [
                _act_branch("session_status", _AUTOLOOP_PROPS, ["state_path"], req=["state_path"]),
                _act_branch(
                    "session_init", _AUTOLOOP_PROPS,
                    ["state_path", "baseline", "input_spec", "gpu", "dtype", "eval_mode", "memory_budget_mb",
                     "max_regs_per_thread", "target_efficiency", "patience_no_gain", "min_expected_speedup_x", "min_remaining_headroom_x"],
                    req=["state_path", "baseline", "input_spec"],
                ),
                _act_branch(
                    "session_eval", _AUTOLOOP_PROPS,
                    ["state_path", "candidate_id", "baseline", "candidate", "input_spec", "gpu", "dtype", "eval_mode",
                     "backend", "warmup", "iters", "flush_l2", "allow_shared_gpu", "check_parity", "seed", "skip_prune",
                     "ptx_source", "ptxas_log", "ncu_csv", "sass_dump", "inductor_cache", "notes"],
                    req=["state_path", "candidate_id", "baseline", "candidate", "input_spec"],
                ),
                _act_branch(
                    "prune", _AUTOLOOP_PROPS,
                    ["baseline", "candidates", "input_spec", "gpu", "dtype", "eval_mode", "top_k",
                     "min_expected_speedup_x", "memory_budget_mb", "max_regs_per_thread", "prune_pareto_dominated"],
                    req=["baseline", "candidates", "input_spec"],
                ),
                _act_branch(
                    "diagnose", _AUTOLOOP_PROPS,
                    ["baseline", "input_spec", "gpu", "dtype", "eval_mode", "measured_latency_us",
                     "ptx_source", "ptxas_log", "ncu_csv", "sass_dump", "inductor_cache", "inductor_code",
                     "target_efficiency", "patience_no_gain", "min_remaining_headroom_x"],
                    req=["baseline", "input_spec"],
                ),
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_locate_error",
        "description": (
            "Locate which operator/layer and root cause (precision vs formula bug vs race/TF32) "
            "explains numerical discrepancy between candidate and baseline, with worst-element witness and causal substitution."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": _ns(), "candidate": _ns(), "input_spec": _ns(),
                "dtype": _ns(default="bf16"), "backend": _s(pattern=_BACKEND_RE),
                "rtol": _n(0.0), "atol": _n(0.0), "seed": _i(0, _INT64_MAX, default=0),
                "eval_mode": _b(default=True), "ptx_source": _ns(),
            },
            "required": ["baseline", "candidate", "input_spec"], "additionalProperties": False,
        },
    },
    {
        "name": "proofline_cluster",
        "description": (
            "Production-scale (1k-10k+ GPU) AI cluster analyzer: Jeff-Dean-style AI-cluster latency hierarchy ('numbers'), "
            "4-tier Clos/NVL72 training goodput with DualPipe/DeepEP/straggler/ETTR & Z3 ('train', 'recommend_train'), "
            "PD-disaggregated inference with KV transfer fabric, P99 G/G/c queuing & adaptive-depth batching ('serve'), "
            "and production NCCL/Flight-Recorder/training/serving telemetry reconciliation ('reconcile')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": _CLUSTER_PROPS,
            "required": ["action"],
            "allOf": [
                _act_branch("numbers", _CLUSTER_PROPS, ["model", "gpu", "topology", "storage", "world_size", "prompt_len", "kv_dtype", "cross_dc_rtt_ms"]),
                _act_branch(
                    "train", _CLUSTER_PROPS,
                    ["model", "gpu", "topology", "storage", "world_size", "dp", "tp", "pp", "cp", "ep", "zero_stage",
                     "seq_len", "global_batch_seqs", "micro_batch_seqs", "quant", "pipeline_schedule", "vpp_chunks",
                     "deepep_overlap", "sequence_parallel", "activation_checkpointing", "moe_skew_factor",
                     "checkpoint_mode", "gpu_afr", "restart_recovery_min", "rank_jitter_cv", "use_z3",
                     "min_goodput_mfu_pct", "min_ettr"],
                    req=["model"],
                ),
                _act_branch("recommend_train", _CLUSTER_PROPS, ["model", "gpu", "topology", "storage", "world_size", "seq_len", "global_batch_seqs", "quant", "top_k"], req=["model"]),
                _act_branch(
                    "serve", _CLUSTER_PROPS,
                    ["model", "gpu", "topology", "world_size", "quant", "mode", "prefill_tp", "prefill_ep",
                     "decode_tp", "decode_ep", "prompt_len", "prompt_len_cv", "gen_len", "gen_len_cv", "request_mix",
                     "arrival_qps", "ttft_p99_slo_ms", "tpot_p99_slo_ms", "base_prefix_hit_rate", "prefix_router",
                     "kv_transfer_path", "layerwise_kv_transfer", "chunked_prefill", "moe_skew_factor",
                     "rank_jitter_cv", "loop_depth_dist", "depth_batching_mode"],
                    req=["model"],
                ),
                _act_branch(
                    "reconcile", _CLUSTER_PROPS,
                    ["prediction", "nccl_trace", "flight_recorder", "training_log", "serving_log", "tolerance_pct"],
                    req=[],
                    extra={"anyOf": [{"required": [k]} for k in ("nccl_trace", "flight_recorder", "training_log", "serving_log")]},
                ),
            ],
        },
    },
    {
        "name": "proofline_forge",
        "description": (
            "Launch-aware executable kernel synthesizer & closed-loop refinement engine: "
            "compare 6 dispatch regimes including CUDA Graph/PDL/grouped/megakernel ('launch'), "
            "synthesize AST-verified Triton/CUDA scaffolds with solved tiles + launch wrappers ('scaffold'), "
            "lower PyTorch FX modules into fused runnable Triton kernels with CPU parity ('fx_codegen'), "
            "or run a closed-loop mutation step from PTX/ptxas/SASS/NCU/parity/bench evidence ('iterate')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": _FORGE_PROPS,
            "required": ["action"],
            "allOf": [
                _act_branch("launch", _FORGE_PROPS, ["kernel_est_us", "gpu", "num_kernels_in_chain", "static_shapes", "has_host_sync", "homogeneous_batch_launches", "can_fuse_megakernel", "smem_union_kb", "regs_union"], req=["kernel_est_us"]),
                _act_branch(
                    "scaffold", _FORGE_PROPS,
                    ["family", "gpu", "dtype", "backend", "include_launch_wrapper", "static_shapes", "max_regs_per_thread",
                     "m", "n", "k", "batch", "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim", "causal",
                     "op_kind", "num_rows", "hidden_dim", "recurrent_steps", "num_experts", "total_tokens",
                     "top_k_experts", "ffn_dim", "skew_factor"],
                    req=["family"],
                ),
                _act_branch(
                    "iterate", _FORGE_PROPS,
                    ["kernel_floor_us", "gpu", "measured_us", "current_launch_mode", "num_kernels_in_chain",
                     "static_shapes", "homogeneous_batch_launches", "can_fuse_megakernel", "target_efficiency",
                     "ptx_source", "ptxas_log", "ncu_csv", "sass_dump", "error_report", "bench_report", "schedule_hint"],
                    req=["kernel_floor_us"],
                ),
                _act_branch(
                    "fx_codegen", _FORGE_PROPS,
                    ["target", "input_shape", "gpu", "dtype", "max_rel_error", "fuse_fp8_epilogue", "verify_cpu", "out_path"],
                    req=["target", "input_shape"],
                ),
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "proofline_discover",
        "description": (
            "Theoretical algorithmic discovery & multi-level I/O bounds engine: "
            "discover online reduction laws from indexed expressions and optionally emit Triton ('monoid'), "
            "run Tensor E-Graph equality saturation with GPU cost + FP16/BF16 numerical stability gate ('egraph'), "
            "solve optimal Einsum contraction trees + exact rational Shearer/HBL multi-level Red-Blue Pebble I/O lower bounds & tile ratios ('einsum'), "
            "certify semiring associativity & derive Blelloch O(log T) scan / Chunkwise SSD Dual / online monoid fusion ('semiring'), "
            "or lower algebraic rewrites (MLA absorption, LoRA merge, RMSNorm/LayerNorm affine absorption) on a PyTorch nn.Module with FP32 parity ('fx')."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {"action": _s(enum=["egraph", "expr", "einsum", "semiring", "fx", "recurrence_fx", "monoid"])},
            "allOf": [
                _act_branch("monoid", _DISCOVER_PROPS, _MONOID_KEYS, req=["expression", "dim_sizes"]),
                _act_branch("egraph", _DISCOVER_PROPS, ["preset", "gpu", "dtype", "eval_mode", "verify_numeric", "max_rel_error_budget", "batch_tokens", "seq_len", "hidden_dim", "latent_dim", "rank", "kernel_size", "mean_to_std_ratio"], req=["preset"]),
                _act_branch("einsum", _DISCOVER_PROPS, ["equation", "dim_sizes", "gpu", "dtype", "atomic_dims", "verify_z3", "emit_code"], req=["equation", "dim_sizes"]),
                _act_branch("expr", _DISCOVER_PROPS, ["expression", "tensors", "gpu", "dtype", "eval_mode", "verify_numeric", "max_rel_error_budget"], req=["expression", "tensors"]),
                _act_branch(
                    "semiring",
                    {k: _DISCOVER_PROPS[k] for k in ("kind", "gpu", "dtype", "batch", "hidden_dim", "state_dim", "op_kind", "emit_scaffold")} | {"seq_len": _i(2), "hidden_dim": _i(1)},
                    req=["kind"],
                ),
                _act_branch("fx", _DISCOVER_PROPS, ["target", "input_shape", "gpu", "dtype", "verify_numeric"], req=["target", "input_shape"]),
                _act_branch("recurrence_fx", _DISCOVER_PROPS, ["target", "input_shape", "gpu", "dtype", "emit_scaffold"], req=["target", "input_shape"]),
            ],
        },
    },
    {
        "name": "proofline_autoopt",
        "description": (
            "Assisted autonomous operator optimization engine: run one-shot algorithmic discovery + "
            "4-gate pre-GPU pruned candidate portfolio + paired benchmark harness ('plan'), manage "
            "JSON-persisted multi-round calibrated optimization sessions ('init', 'propose', 'record', 'status'), "
            "or translate PTX/ptxas/SASS/NCU/parity evidence into concrete mutated kernel configs & Triton code ('mutate')."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {"action": _s(enum=["plan", "init", "propose", "record", "mutate", "status"])},
            "allOf": [
                _act_branch("plan", _AUTOOPT_PROPS, ["spec", "gpu", "dtype", "target_efficiency", "max_candidates", "verify_numeric", "max_rel_error", "min_sqnr_db", "input_bound", "outlier_ratio"], req=["spec"]),
                _act_branch("init", _AUTOOPT_PROPS, ["state_path", "spec", "gpu", "dtype", "target_efficiency", "max_rounds", "patience", "max_rel_error", "min_sqnr_db", "input_bound", "outlier_ratio"], req=["state_path", "spec"]),
                _act_branch("propose", _AUTOOPT_PROPS, ["state_path", "batch_size"], req=["state_path"]),
                _act_branch("record", _AUTOOPT_PROPS, ["state_path", "candidate_id", "measured_us", "parity_passed", "max_abs_diff", "ptx_source", "ptxas_log", "sass_dump", "ncu_csv", "error_report", "bench_report"], req=["state_path", "candidate_id", "measured_us"]),
                _act_branch("mutate", _AUTOOPT_PROPS, ["spec", "current_config", "gpu", "dtype", "floor_us", "measured_us", "ptx_source", "ptxas_log", "sass_dump", "ncu_csv", "error_report", "bench_report", "schedule_hint", "target_efficiency"], req=["spec", "current_config"]),
                _act_branch("status", _AUTOOPT_PROPS, ["state_path"], req=["state_path"]),
            ],
        },
    },
    {
        "name": "proofline_pareto",
        "description": (
            "Zero-GPU Error-Bounded Precision & Approximation Pareto optimizer: compute single-operator "
            "accuracy-vs-speedup Pareto frontiers with overflow/conditioning cliff gating across 9 op families "
            "('operator'), or solve whole-model per-layer mixed-precision MCKP with CPU end-to-end verification ('module')."
        ),
        "inputSchema": {
            "type": "object",
            "properties": _PARETO_PROPS,
            "required": ["action"],
            "allOf": [
                _act_branch(
                    "operator",
                    _PARETO_PROPS,
                    [
                        "op_family", "gpu", "input_bound", "outlier_ratio", "condition_number",
                        "error_budgets", "max_rel_error", "min_sqnr_db", "error_mode",
                        "verify_cpu", "sparsity_calibrated", "include_sparse", "include_low_rank",
                        "include_winograd", "seed", "m", "n", "k", "batch",
                        "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim", "causal",
                        "num_rows", "hidden_dim", "c_in", "c_out", "h", "w", "kernel_size",
                        "num_experts", "total_tokens", "top_k_experts", "ffn_dim",
                    ],
                    req=["op_family"],
                ),
                _act_branch(
                    "module",
                    _PARETO_PROPS,
                    [
                        "target", "input_shape", "gpu", "error_budgets", "max_rel_error", "min_sqnr_db",
                        "verify_end_to_end_cpu", "auto_tighten", "include_cast_boundary_cost", "seed",
                    ],
                    req=["target", "input_shape"],
                ),
            ],
            "additionalProperties": False,
        },
    },
]


def _req_nonempty_str(args: dict[str, Any], key: str, default: str | None = None) -> str:
    val = args.get(key, default) if key in args else default
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{key}' must be a non-empty string, got {val!r}")
    return val.strip()


def _req_strict_bool(args: dict[str, Any], key: str, default: bool) -> bool:
    if key not in args:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise ValueError(f"'{key}' must be a boolean, got {type(val).__name__}: {val!r}")
    return val


def _req_strict_int(args: dict[str, Any], key: str, default: int, *, min_val: int | None = None, max_val: int | None = None) -> int:
    val = args[key] if key in args else default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{key}' must be an integer, got {type(val).__name__}: {val!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {val}")
    return val


def _req_strict_float(
    args: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    val = args[key] if key in args else default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"'{key}' must be a finite number, got {type(val).__name__}: {val!r}")
    try:
        fv = float(val)
    except OverflowError as exc:
        raise ValueError(f"'{key}' must be finite, got overflowing integer") from exc
    if not math.isfinite(fv):
        raise ValueError(f"'{key}' must be finite, got {val!r}")
    if min_val is not None and ((fv <= min_val) if exclusive_min else (fv < min_val)):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"'{key}' must be {op} {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"'{key}' must be <= {max_val}, got {fv}")
    return fv


def _is_llm_target(target: str) -> bool:
    from .subcommands import _is_llm_like

    return _is_llm_like(target)


def _opt_nonempty_str(args: dict[str, Any], key: str) -> str | None:
    return _req_nonempty_str(args, key) if key in args else None


def _opt_raw_str(args: dict[str, Any], key: str) -> str | None:
    if key not in args:
        return None
    v = args[key]
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{key} must be a non-empty string if provided")
    v_strip = v.strip()
    return v_strip if ("\n" not in v and "\r" not in v and os.path.isfile(v_strip)) else v


def _opt_str_or_map(args: dict[str, Any], key: str, *, raw_text: bool = False) -> str | dict[str, Any] | None:
    if key not in args:
        return None
    v = args[key]
    if isinstance(v, dict):
        if not v:
            raise ValueError(f"{key} must be a non-empty string or non-empty object if provided")
        return v
    if isinstance(v, str) and v.strip():
        v_strip = v.strip()
        if raw_text and ("\n" in v or "\r" in v or not os.path.isfile(v_strip)):
            return v
        return v_strip
    raise ValueError(f"{key} must be a non-empty string or non-empty object if provided")


def _opt_backend(args: dict[str, Any]) -> str | None:
    if "backend" not in args:
        return None
    bv = args["backend"]
    if isinstance(bv, str):
        bs = bv.strip().lower()
        if bs in ("cuda", "cpu", "mps"):
            return bs
        if bs.startswith("cuda:") and bs.split(":", 1)[1].isdigit():
            return f"cuda:{int(bs.split(':', 1)[1])}"
    raise ValueError(f"backend must be 'cuda', 'cpu', 'mps', or 'cuda:<idx>', got {bv!r}")


def _materialize_fx_inputs(raw_in: str) -> Any:
    import torch
    from .cli import parse_input_spec

    segs = [seg.strip() for seg in raw_in.split(";") if seg.strip()]
    if not segs:
        raise ValueError(f"'input_shape' must contain at least one shape spec, got {raw_in!r}")

    def _one(seg_s: str) -> Any:
        sp = parse_input_spec(seg_s)
        return torch.randn(tuple(sp.shape), dtype=torch.float32) if torch.is_tensor(sp) else torch.randn(*sp)

    return tuple(_one(seg) for seg in segs) if len(segs) > 1 else _one(segs[0])


def _opt_pos_float_list(args: dict[str, Any], key: str) -> list[float] | None:
    if key not in args:
        return None
    raw_l = args[key]
    if not isinstance(raw_l, list) or not raw_l:
        raise ValueError(f"'{key}' must be a non-empty list of finite positive numbers")
    out_l: list[float] = []
    for idx, item in enumerate(raw_l):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"'{key}[{idx}]' must be a finite positive number, got {item!r}")
        try:
            fv = float(item)
        except OverflowError as exc:
            raise ValueError(f"'{key}[{idx}]' must be finite, got overflowing integer") from exc
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"'{key}[{idx}]' must be finite and > 0, got {item!r}")
        out_l.append(fv)
    return out_l


def _reject_unknown_keys(args: dict[str, Any], allowed: set[str] | frozenset[str], tool_name: str) -> None:
    extra = sorted(k for k in args if k not in allowed)
    if extra:
        raise ValueError(f"{tool_name} received unsupported argument(s): {extra}")


def _run_target_check(args: dict[str, Any]) -> dict[str, Any]:
    from .cli import _instantiate_model, _resolve_llm_config, parse_input_spec
    from .ecosystem import analyze_onnx_file
    from .llm_moe import analyze_gguf_generation, analyze_llm_generation
    from .meter import analyze
    from .subcommands import _parse_single_gpu_spec

    _reject_unknown_keys(
        args,
        {"target", "input_spec", "gpu", "dtype", "prompt_len", "gen_len", "quant", "formal_z3"},
        "proofline_check",
    )
    target = _req_nonempty_str(args, "target")
    gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
    gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_check/proofline_diff")
    dtype = _req_nonempty_str(args, "dtype", "bf16")
    prompt_len = _req_strict_int(args, "prompt_len", 4096, min_val=1)
    gen_len = _req_strict_int(args, "gen_len", 256, min_val=1)
    quant = _req_nonempty_str(args, "quant", "w4a16")
    formal_z3 = _req_strict_bool(args, "formal_z3", False)

    if target.lower().endswith(".onnx"):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got .onnx")
        rep = analyze_onnx_file(target, gpu=gpu, dtype=dtype)
        rep.pop("dag", None)
        return rep
    if target.lower().endswith(".gguf"):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got .gguf")
        return analyze_gguf_generation(
            target,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
        )
    if _is_llm_target(target):
        if formal_z3:
            raise ValueError("formal_z3=True on proofline_check is only supported for PyTorch module targets, got LLM config/preset")
        cfg = _resolve_llm_config(target)
        return analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=quant,
        )

    if "input_spec" not in args or args.get("input_spec") is None:
        raise ValueError("input_spec is required for PyTorch module targets (e.g. '1,256,512')")
    input_spec = _req_nonempty_str(args, "input_spec")
    _lbl, model = _instantiate_model(target, meta_init=True)
    inp = parse_input_spec(input_spec, default_dtype=dtype)
    rep = analyze(model, inp, gpu, dtype=dtype, quiet=True)
    out = {k: v for k, v in rep.items() if k not in ("rec", "stages")}
    if formal_z3:
        from .autodiff_bounds import dag_from_torch_module
        from .formal_prover import prove_lower_bound_z3

        dag = dag_from_torch_module(model, inp, dtype=dtype, gpu=gpu)
        out["z3_certificate"] = prove_lower_bound_z3(dag, gpu, phase="fwd")
    return out


def _execute_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "proofline_pareto":
        from .accuracy_pareto import analyze_operator_pareto, solve_mixed_precision_pareto
        from .subcommands import _parse_single_gpu_spec

        act_p = _req_nonempty_str(args, "action")
        if act_p == "operator":
            _int_shape_keys = (
                "m", "n", "k", "batch", "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim",
                "num_rows", "hidden_dim", "c_in", "c_out", "h", "w", "kernel_size",
                "num_experts", "total_tokens", "top_k_experts", "ffn_dim",
            )
            _reject_unknown_keys(
                args,
                {
                    "action", "op_family", "gpu", "input_bound", "outlier_ratio", "condition_number",
                    "error_budgets", "max_rel_error", "min_sqnr_db", "error_mode",
                    "verify_cpu", "sparsity_calibrated", "include_sparse", "include_low_rank",
                    "include_winograd", "seed", "causal", *_int_shape_keys,
                },
                "proofline_pareto(operator)",
            )
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_pareto")
            err_mode = _req_nonempty_str(args, "error_mode", "typical_rms")
            if err_mode not in ("typical_rms", "worst_case", "empirical_rms"):
                raise ValueError(f"'error_mode' must be 'typical_rms', 'worst_case', or 'empirical_rms', got {err_mode!r}")
            shape_kw: dict[str, Any] = {}
            for sk in _int_shape_keys:
                if sk in args:
                    shape_kw[sk] = _req_strict_int(args, sk, 1, min_val=1)
            if "causal" in args:
                shape_kw["causal"] = _req_strict_bool(args, "causal", True)
            return analyze_operator_pareto(
                _req_nonempty_str(args, "op_family"),
                gpu_o,
                input_bound=_req_strict_float(args, "input_bound", 6.0, min_val=0.0, exclusive_min=True),
                outlier_ratio=_req_strict_float(args, "outlier_ratio", 3.5, min_val=1.0),
                condition_number=_req_strict_float(args, "condition_number", 10.0, min_val=1.0),
                error_budgets=_opt_pos_float_list(args, "error_budgets"),
                max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True) if "max_rel_error" in args else None,
                min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0) if "min_sqnr_db" in args else None,
                error_mode=err_mode,
                verify_cpu=_req_strict_bool(args, "verify_cpu", False),
                sparsity_calibrated=_req_strict_bool(args, "sparsity_calibrated", False),
                include_sparse=_req_strict_bool(args, "include_sparse", True),
                include_low_rank=_req_strict_bool(args, "include_low_rank", True),
                include_winograd=_req_strict_bool(args, "include_winograd", True),
                seed=_req_strict_int(args, "seed", 0, min_val=0, max_val=_INT64_MAX),
                **shape_kw,
            )
        if act_p == "module":
            from .cli import _instantiate_model

            _reject_unknown_keys(
                args,
                {
                    "action", "target", "input_shape", "gpu", "error_budgets", "max_rel_error", "min_sqnr_db",
                    "verify_end_to_end_cpu", "auto_tighten", "include_cast_boundary_cost", "seed",
                },
                "proofline_pareto(module)",
            )
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_pareto")
            _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
            ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
            return solve_mixed_precision_pareto(
                mod,
                ex_in,
                gpu_o,
                error_budgets=_opt_pos_float_list(args, "error_budgets"),
                max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True) if "max_rel_error" in args else None,
                min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0) if "min_sqnr_db" in args else None,
                verify_end_to_end_cpu=_req_strict_bool(args, "verify_end_to_end_cpu", True),
                auto_tighten=_req_strict_bool(args, "auto_tighten", True),
                include_cast_boundary_cost=_req_strict_bool(args, "include_cast_boundary_cost", True),
                seed=_req_strict_int(args, "seed", 0, min_val=0, max_val=_INT64_MAX),
            )
        raise ValueError(f"unsupported proofline_pareto action: {act_p!r}")

    from .advisor import advise_gguf_graph, advise_torch_graph
    from .cli import _instantiate_model, _resolve_llm_config, load_target, parse_input_spec
    from .devices import parse_device_spec
    from .distributed import recommend_optimal_parallelism
    from .ecosystem import emit_launch_configs, lint_triton_kernel
    from .llm_moe import analyze_moe_offload_placement, analyze_serving_slo, compare_serving_economics, llm_quantization_sweep
    from .reporting import diff_reports, format_diff_markdown
    from .subcommands import _fit_quantization_sweep, _parse_gpu_spec, _parse_single_gpu_spec
    from .training_and_concurrency import analyze_grpo_step, analyze_lora_training, analyze_training_saturation

    if name == "proofline_check":
        return _run_target_check(args)

    if name == "proofline_fit":
        _reject_unknown_keys(
            args,
            {"target", "gpu", "compare_gpus", "prompt_len", "gen_len", "quant", "ttft_slo_ms", "tpot_slo_ms", "prefix_cache_hit_rate"},
            "proofline_fit",
        )
        target = _req_nonempty_str(args, "target")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        gpu, n_gpu = _parse_gpu_spec(gpu_spec)
        prompt_len = _req_strict_int(args, "prompt_len", 4096, min_val=1)
        gen_len = _req_strict_int(args, "gen_len", 512, min_val=1)
        quant = _req_nonempty_str(args, "quant", "w4a16")
        ttft_slo = _req_strict_float(args, "ttft_slo_ms", 1000.0, min_val=1e-9)
        tpot_slo = _req_strict_float(args, "tpot_slo_ms", 50.0, min_val=1e-9)
        hit = _req_strict_float(args, "prefix_cache_hit_rate", 0.0, min_val=0.0, max_val=1.0)
        if "compare_gpus" in args:
            cmp_raw = args["compare_gpus"]
            if not isinstance(cmp_raw, list) or not all(isinstance(x, str) and x.strip() for x in cmp_raw):
                raise ValueError("'compare_gpus' must be a list of non-empty GPU spec strings")
            cmp_list: list[str] | None = [x.strip() for x in cmp_raw]
        else:
            cmp_list = None

        cfg = _resolve_llm_config(target)
        slo = analyze_serving_slo(
            cfg,
            gpu,
            num_gpus=n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            quant=quant,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
            prefix_cache_hit_rate=hit,
        )
        sweep, sweep_scope = _fit_quantization_sweep(
            cfg,
            gpu,
            num_gpus=n_gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            ttft_slo_ms=ttft_slo,
            tpot_slo_ms=tpot_slo,
            prefix_cache_hit_rate=hit,
        )
        offload = (
            analyze_moe_offload_placement(cfg, gpu, quant=quant, prompt_len=prompt_len, gen_len=gen_len)
            if (cfg.is_moe and n_gpu == 1 and not slo["fits_vram"])
            else None
        )
        launch = emit_launch_configs(
            cfg,
            gpu,
            num_gpus=n_gpu,
            quant=quant,
            prompt_len=prompt_len,
            gen_len=gen_len,
            slo_report=slo,
            offload_report=offload,
            model_ref=target,
        )
        out: dict[str, Any] = {
            "slo": slo,
            "quant_sweep": sweep,
            "quant_sweep_scope": sweep_scope,
            "quant_sweep_num_gpus": n_gpu,
            "moe_offload": offload,
            "launch_configs": launch,
        }
        if cmp_list:
            out["economics_comparison"] = compare_serving_economics(
                cfg,
                cmp_list,
                prompt_len=prompt_len,
                gen_len=gen_len,
                quant=quant,
                ttft_slo_ms=ttft_slo,
                tpot_slo_ms=tpot_slo,
                prefix_cache_hit_rate=hit,
            )
        return out

    if name == "proofline_diff":
        _reject_unknown_keys(
            args,
            {"target_a", "target_b", "input_spec", "gpu_a", "gpu_b", "dtype", "max_regression_pct"},
            "proofline_diff",
        )
        target_a = _req_nonempty_str(args, "target_a")
        target_b = _req_nonempty_str(args, "target_b")
        gpu_a = _req_nonempty_str(args, "gpu_a", "rtx5090_measured")
        gpu_b = _req_nonempty_str(args, "gpu_b") if "gpu_b" in args else gpu_a
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        max_reg = _req_strict_float(args, "max_regression_pct", 0.0) if "max_regression_pct" in args else None
        chk_a: dict[str, Any] = {"target": target_a, "gpu": gpu_a, "dtype": dtype}
        chk_b: dict[str, Any] = {"target": target_b, "gpu": gpu_b, "dtype": dtype}
        if "input_spec" in args:
            inp_s = _req_nonempty_str(args, "input_spec")
            chk_a["input_spec"] = inp_s
            chk_b["input_spec"] = inp_s
        rep_a = _run_target_check(chk_a)
        rep_b = _run_target_check(chk_b)
        d = diff_reports(
            rep_a,
            rep_b,
            label_a=f"{target_a}@{gpu_a}",
            label_b=f"{target_b}@{gpu_b}",
            max_regression_pct=max_reg,
        )
        d["markdown"] = format_diff_markdown(d)
        return d

    if name == "proofline_advise":
        target, input_spec, gpu_spec, dtype, include_backward = _parse_advise_args(args)
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_advise")
        if target.lower().endswith(".gguf"):
            return advise_gguf_graph(target, gpu=gpu)
        assert input_spec is not None
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        return advise_torch_graph(model, inp, gpu=gpu, dtype=dtype, include_backward=include_backward)

    if name == "proofline_plan":
        _reject_unknown_keys(
            args,
            {
                "mode", "target", "input_spec", "gpu", "dtype", "base_quant",
                "lora_rank", "world_size", "group_size", "batch_size", "seq_len", "prompt_len", "gen_len",
            },
            "proofline_plan",
        )
        for ak, av in args.items():
            if av is None:
                raise ValueError(f"'{ak}' must not be null (omit the field to use default)")
        mode = _req_nonempty_str(args, "mode", "lora")
        if mode not in ("train_saturate", "lora", "grpo", "recommend_parallel"):
            raise ValueError(f"'mode' must be one of 'train_saturate', 'lora', 'grpo', 'recommend_parallel', got {mode!r}")
        mode_allowed: dict[str, set[str]] = {
            "lora": {"mode", "target", "input_spec", "gpu", "dtype", "base_quant", "lora_rank", "batch_size", "seq_len"},
            "grpo": {"mode", "target", "gpu", "dtype", "base_quant", "lora_rank", "world_size", "group_size", "batch_size", "seq_len", "prompt_len", "gen_len"},
            "recommend_parallel": {"mode", "target", "input_spec", "gpu", "dtype", "world_size"},
            "train_saturate": {"mode", "target", "input_spec", "gpu", "dtype"},
        }
        disallowed = sorted(set(args.keys()) - mode_allowed[mode])
        if disallowed:
            raise ValueError(
                f"Argument(s) {disallowed} are not supported for proofline_plan mode={mode!r}"
            )
        target = _req_nonempty_str(args, "target")
        if target.strip().lower().endswith(".gguf"):
            raise ValueError("GGUF targets are supported by proofline_check/proofline_fit/proofline_advise, not proofline_plan")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        if mode in ("grpo", "recommend_parallel"):
            gpu, n_gpu = _parse_gpu_spec(gpu_spec)
        else:
            gpu = _parse_single_gpu_spec(gpu_spec, command=f"proofline_plan(mode={mode!r})")
            n_gpu = 1
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        if mode == "lora":
            base_quant = _req_nonempty_str(args, "base_quant", "nf4")
            lora_r = _req_strict_int(args, "lora_rank", 16, min_val=1)
            batch_sz = _req_strict_int(args, "batch_size", 4, min_val=1)
            seq_l = _req_strict_int(args, "seq_len", 2048, min_val=1)
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return analyze_lora_training(
                    cfg,
                    gpu,
                    dtype=dtype,
                    base_quant=base_quant,
                    rank=lora_r,
                    batch_size=batch_sz,
                    seq_len=seq_l,
                )
            if "input_spec" not in args:
                raise ValueError("input_spec is required for PyTorch module LoRA planning")
            inp_s = _req_nonempty_str(args, "input_spec")
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(inp_s, default_dtype=dtype)
            return analyze_lora_training(
                model,
                gpu,
                example_input=inp,
                dtype=dtype,
                base_quant=base_quant,
                rank=lora_r,
                batch_size=batch_sz,
                seq_len=seq_l,
            )
        if mode == "grpo":
            cfg = _resolve_llm_config(target)
            ws_grpo = _req_strict_int(args, "world_size", n_gpu, min_val=1)
            grp_sz = _req_strict_int(args, "group_size", 8, min_val=1)
            grpo_r = _req_strict_int(args, "lora_rank", 0, min_val=0)
            batch_sz = _req_strict_int(args, "batch_size", 4, min_val=1)
            if "seq_len" in args and ("prompt_len" in args or "gen_len" in args):
                raise ValueError("'seq_len' cannot be combined with 'prompt_len' or 'gen_len' for mode='grpo'")
            if "seq_len" in args:
                sl_g = _req_strict_int(args, "seq_len", 1024, min_val=2)
                p_len = sl_g // 2
                g_len = sl_g - p_len
            else:
                p_len = _req_strict_int(args, "prompt_len", 512, min_val=1)
                g_len = _req_strict_int(args, "gen_len", 512, min_val=1)
            q_rollout = _req_nonempty_str(args, "base_quant", dtype)
            return analyze_grpo_step(
                cfg,
                gpu,
                num_gpus=ws_grpo,
                prompt_len=p_len,
                gen_len=g_len,
                group_size=grp_sz,
                prompts_per_batch=batch_sz,
                quant_rollout=q_rollout,
                train_dtype=dtype,
                lora_rank=grpo_r,
            )
        if mode == "recommend_parallel":
            ws = _req_strict_int(args, "world_size", n_gpu if n_gpu > 1 else 4, min_val=1)
            if _is_llm_target(target):
                cfg = _resolve_llm_config(target)
                return recommend_optimal_parallelism(cfg, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
            if "input_spec" not in args:
                raise ValueError("input_spec is required for PyTorch module parallel recommendation")
            inp_s = _req_nonempty_str(args, "input_spec")
            _lbl, model = _instantiate_model(target, meta_init=True)
            inp = parse_input_spec(inp_s, default_dtype=dtype)
            return recommend_optimal_parallelism(model, inp, gpu=gpu, world_size=ws, dtype=dtype, phase="train")
        # mode == "train_saturate"
        if "input_spec" not in args:
            raise ValueError("input_spec is required for PyTorch module train_saturate planning")
        inp_s = _req_nonempty_str(args, "input_spec")
        _lbl, model = _instantiate_model(target, meta_init=True)
        inp = parse_input_spec(inp_s, default_dtype=dtype)
        return analyze_training_saturation(model, inp, gpu=gpu, dtype=dtype)

    if name == "proofline_lint_triton":
        _reject_unknown_keys(args, {"target", "grid", "block_sizes", "gpu", "dtype"}, "proofline_lint_triton")
        target = _req_nonempty_str(args, "target")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        if "grid" in args:
            raw_grid = args["grid"]
            if not isinstance(raw_grid, list) or len(raw_grid) == 0:
                raise ValueError("'grid' must be a non-empty list of positive integers")
            grid_vals: list[int] = []
            for gx in raw_grid:
                if isinstance(gx, bool) or not isinstance(gx, int) or gx <= 0:
                    raise ValueError(f"'grid' entries must be positive integers, got {gx!r}")
                grid_vals.append(gx)
            grid = tuple(grid_vals)
        else:
            grid = (128,)
        if "block_sizes" in args:
            block_sizes = args["block_sizes"]
            if not isinstance(block_sizes, dict):
                raise ValueError("'block_sizes' must be an object mapping block names to positive integers")
            clean_bs: dict[str, int] = {}
            for bk, bv in block_sizes.items():
                if not isinstance(bk, str) or not bk.strip():
                    raise ValueError(f"'block_sizes' keys must be non-empty strings, got {bk!r}")
                bk_s = bk.strip()
                if bk_s in clean_bs:
                    raise ValueError(f"Duplicate 'block_sizes' key after stripping whitespace: {bk_s!r}")
                if isinstance(bv, bool) or not isinstance(bv, int) or bv <= 0:
                    raise ValueError(f"'block_sizes[{bk!r}]' must be a positive integer, got {bv!r}")
                clean_bs[bk_s] = bv
            block_sizes = clean_bs
        else:
            block_sizes = None
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_lint_triton")
        fn = load_target(target)
        return lint_triton_kernel(
            fn,
            grid=grid,
            block_sizes=block_sizes,
            dtype=dtype,
            gpu=gpu,
        )

    if name == "proofline_blueprint":
        from .fusion_blueprint import plan_fusion_blueprint

        (
            target,
            input_spec,
            gpu_spec,
            dtype,
            eval_mode,
            max_regs,
            max_halo_radius,
            emit_tensorlean,
            include_backward,
            recompute_policy,
            memory_budget_mb,
        ) = _parse_blueprint_args(args)
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_blueprint")
        _lbl, model = _instantiate_model(target, meta_init=True)
        return plan_fusion_blueprint(
            model,
            inp,
            gpu=gpu,
            dtype=dtype,
            eval_mode=eval_mode,
            max_regs_per_thread=max_regs,
            max_halo_radius=max_halo_radius,
            include_backward=include_backward,
            recompute_policy=recompute_policy,
            memory_budget_mb=memory_budget_mb,
            emit_tensorlean=emit_tensorlean,
        )

    if name == "proofline_verify_ptx":
        from .devices import GPU_PRESETS
        from .ptx_verify import verify_ptx_kernel, verify_triton_kernel

        parsed = _parse_verify_ptx_args(args)
        arch_val = parsed["arch"]
        preset_by_low = {k.lower(): k for k in GPU_PRESETS}
        if parsed["ptx_source"] is not None:
            if arch_val is not None:
                import re as _re

                low_pa = arch_val.strip().lower()
                p_key = preset_by_low.get(low_pa)
                if p_key is not None and str(GPU_PRESETS[p_key].arch).startswith("sm"):
                    arch_val = GPU_PRESETS[p_key].arch
                elif not _re.match(r"^sm_?\d+[a-z]?$", low_pa):
                    dev_pa = _parse_single_gpu_spec(arch_val, command="proofline_verify_ptx")
                    if str(dev_pa.arch).startswith("sm"):
                        arch_val = dev_pa.arch
            return verify_ptx_kernel(
                parsed["ptx_source"],
                arch=arch_val,
                spec_tol=parsed["spec_tol"],
                max_dim=parsed["max_dim"],
                use_z3=parsed["use_z3"],
                input_bound=parsed["input_bound"],
            )
        if arch_val is not None:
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
            low_arch = arch_val.strip().lower()
            if low_arch in sm_to_preset:
                arch_val = sm_to_preset[low_arch]
            elif low_arch in preset_by_low:
                arch_val = preset_by_low[low_arch]
            _parse_single_gpu_spec(arch_val, command="proofline_verify_ptx")
        fn = load_target(parsed["target"])
        try:
            return verify_triton_kernel(
                fn,
                dtype=parsed["dtype"],
                gpu=arch_val,
                max_dim=parsed["max_dim"],
                use_z3=parsed["use_z3"],
                spec_tol=parsed["spec_tol"],
                input_bound=parsed["input_bound"],
            )
        except KeyError as exc:
            raise ValueError(exc.args[0] if exc.args else str(exc)) from exc

    if name == "proofline_optimize":
        from .meter import _parse_dtype
        from .optimizer import VALID_DEPTHS, optimize_module

        _reject_unknown_keys(
            args,
            {
                "target", "input_spec", "gpu", "dtype", "depth", "top_k", "eval_mode",
                "include_backward", "recompute_policy", "memory_budget_mb",
                "max_regs_per_thread", "emit_triton", "use_z3",
                "ptx_source", "ptxas_log", "inductor_code", "trace_json",
                "ncu_csv", "sass_dump", "inductor_cache", "target_kernel_name",
            },
            "proofline_optimize",
        )
        target = _req_nonempty_str(args, "target")
        input_spec = _req_nonempty_str(args, "input_spec")
        gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
        dtype = _req_nonempty_str(args, "dtype", "bf16")
        _parse_dtype(dtype)
        depth_norm = _req_nonempty_str(args, "depth", "warp").lower()
        if depth_norm not in VALID_DEPTHS:
            raise ValueError(f"depth must be one of {VALID_DEPTHS}")
        top_k = _req_strict_int(args, "top_k", 3, min_val=1, max_val=20)
        include_backward = _req_strict_bool(args, "include_backward", False)
        eval_mode = _req_strict_bool(args, "eval_mode", not include_backward)
        if not include_backward and ("recompute_policy" in args or "memory_budget_mb" in args):
            raise ValueError("recompute_policy and memory_budget_mb require include_backward=true")
        recompute_policy = args.get("recompute_policy")
        if "recompute_policy" in args and (not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap")):
            raise ValueError("recompute_policy must be one of 'auto', 'store_all', 'recompute_cheap'")
        memory_budget_mb = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
        max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
        emit_triton = _req_strict_bool(args, "emit_triton", False)
        use_z3 = _req_strict_bool(args, "use_z3", False)
        opt_strs: dict[str, str | None] = {}
        for k_opt in ("ptx_source", "ptxas_log", "inductor_code", "trace_json", "ncu_csv", "sass_dump", "inductor_cache", "target_kernel_name"):
            if k_opt in args:
                val = args[k_opt]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{k_opt} must be a non-empty string when provided")
                opt_strs[k_opt] = val
            else:
                opt_strs[k_opt] = None
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_optimize")
        inp = parse_input_spec(input_spec, default_dtype=dtype)
        _lbl, model = _instantiate_model(target, meta_init=True)
        return optimize_module(
            model, inp, gpu=gpu, dtype=dtype, depth=depth_norm, top_k=top_k, eval_mode=eval_mode,
            include_backward=include_backward, recompute_policy=recompute_policy or "auto",
            memory_budget_mb=memory_budget_mb, max_regs_per_thread=max_regs, emit_triton=emit_triton,
            use_z3=use_z3, **opt_strs,
        )

    if name == "proofline_schedule":
        from .non_gemm_solvers import (
            solve_attention_schedule,
            solve_fused_reduction_schedule,
            solve_moe_grouped_gemm_schedule,
        )
        from .schedule_solver import prove_schedule_z3, solve_gemm_schedule

        fam = args.get("family")
        if not isinstance(fam, str) or fam not in ("attention", "moe", "reduction", "gemm"):
            raise ValueError("family must be one of 'attention', 'moe', 'reduction', 'gemm'")

        common_keys = {"family", "gpu", "dtype", "top_k", "max_regs_per_thread"}
        family_allowed = {
            "attention": common_keys | {
                "batch", "num_q_heads", "num_kv_heads", "q_len", "kv_len", "head_dim",
                "v_head_dim", "causal", "kv_dtype", "mla_kv_lora_rank", "mla_rope_dim", "paged_kv_block_size",
            },
            "moe": common_keys | {
                "num_experts", "total_tokens", "top_k_experts", "hidden_dim", "ffn_dim",
                "routing_counts", "skew_factor", "gated_mlp", "weight_dtype",
            },
            "reduction": common_keys | {"op_kind", "num_rows", "hidden_dim"},
            "gemm": common_keys | {"batch", "m", "n", "k", "use_z3"},
        }
        unk_s = set(args.keys()) - family_allowed[fam]
        if unk_s:
            raise ValueError(f"unsupported argument(s) for proofline_schedule(family={fam!r}): {', '.join(sorted(unk_s))}")

        gpu_spec = args.get("gpu", "rtx5090_measured")
        dtype = args.get("dtype", "bf16")
        if not isinstance(gpu_spec, str) or not gpu_spec.strip():
            raise ValueError("gpu must be a non-empty string")
        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("dtype must be a non-empty string")
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_schedule")

        top_k = args.get("top_k", 3)
        max_regs = args.get("max_regs_per_thread", 255)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            raise ValueError("top_k must be an integer in [1, 20]")
        if isinstance(max_regs, bool) or not isinstance(max_regs, int) or max_regs < 1 or max_regs > 255:
            raise ValueError("max_regs_per_thread must be an integer in [1, 255]")

        def _mcp_opt_pos_int(key: str, default: int | None = None) -> int | None:
            if key not in args:
                return default
            v = args[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{key} must be a positive integer, got {v!r}")
            return int(v)

        if fam == "attention":
            causal_v = args.get("causal", True)
            if not isinstance(causal_v, bool):
                raise ValueError("causal must be a boolean")
            if "kv_dtype" in args and (not isinstance(args["kv_dtype"], str) or not args["kv_dtype"].strip()):
                raise ValueError("kv_dtype must be a non-empty string")
            return solve_attention_schedule(
                batch=_mcp_opt_pos_int("batch", 1),  # type: ignore[arg-type]
                num_q_heads=_mcp_opt_pos_int("num_q_heads", 32),  # type: ignore[arg-type]
                num_kv_heads=_mcp_opt_pos_int("num_kv_heads", None),
                q_len=_mcp_opt_pos_int("q_len", 1),  # type: ignore[arg-type]
                kv_len=_mcp_opt_pos_int("kv_len", 4096),  # type: ignore[arg-type]
                head_dim=_mcp_opt_pos_int("head_dim", 128),  # type: ignore[arg-type]
                v_head_dim=_mcp_opt_pos_int("v_head_dim", None),
                causal=causal_v,
                dtype=dtype,
                kv_dtype=args.get("kv_dtype"),
                device=gpu,
                mla_kv_lora_rank=_mcp_opt_pos_int("mla_kv_lora_rank", None),
                mla_rope_dim=_mcp_opt_pos_int("mla_rope_dim", 64),  # type: ignore[arg-type]
                paged_kv_block_size=_mcp_opt_pos_int("paged_kv_block_size", None),
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        if fam == "moe":
            skew_v = args.get("skew_factor", 1.0)
            if isinstance(skew_v, bool) or not isinstance(skew_v, (int, float)) or not math.isfinite(float(skew_v)) or float(skew_v) < 1.0:
                raise ValueError("skew_factor must be a finite number >= 1.0")
            gated_v = args.get("gated_mlp", True)
            if not isinstance(gated_v, bool):
                raise ValueError("gated_mlp must be a boolean")
            if "weight_dtype" in args and (not isinstance(args["weight_dtype"], str) or not args["weight_dtype"].strip()):
                raise ValueError("weight_dtype must be a non-empty string")
            rc_arg = args.get("routing_counts") if "routing_counts" in args else None
            if "routing_counts" in args:
                if not isinstance(rc_arg, list) or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in rc_arg):
                    raise ValueError("routing_counts must be a JSON array of non-negative integers")
            return solve_moe_grouped_gemm_schedule(
                num_experts=_mcp_opt_pos_int("num_experts", 64),  # type: ignore[arg-type]
                total_tokens=_mcp_opt_pos_int("total_tokens", 128),  # type: ignore[arg-type]
                top_k_experts=_mcp_opt_pos_int("top_k_experts", 8),  # type: ignore[arg-type]
                hidden_dim=_mcp_opt_pos_int("hidden_dim", 4096),  # type: ignore[arg-type]
                ffn_dim=_mcp_opt_pos_int("ffn_dim", 14336),  # type: ignore[arg-type]
                routing_counts=rc_arg,
                skew_factor=float(skew_v),
                gated_mlp=gated_v,
                dtype=dtype,
                weight_dtype=args.get("weight_dtype"),
                device=gpu,
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        if fam == "reduction":
            op_k = args.get("op_kind", "rmsnorm")
            if not isinstance(op_k, str) or not op_k.strip():
                raise ValueError("op_kind must be a non-empty string")
            return solve_fused_reduction_schedule(
                num_rows=_mcp_opt_pos_int("num_rows", 256),  # type: ignore[arg-type]
                hidden_dim=_mcp_opt_pos_int("hidden_dim", 4096),  # type: ignore[arg-type]
                op_kind=op_k,
                dtype=dtype,
                device=gpu,
                top_k=top_k,
                max_regs_per_thread=max_regs,
            )
        use_z3_v = args.get("use_z3", False)
        if not isinstance(use_z3_v, bool):
            raise ValueError("use_z3 must be a boolean")
        m_g = _mcp_opt_pos_int("m", 128)
        n_g = _mcp_opt_pos_int("n", 4096)
        k_g = _mcp_opt_pos_int("k", 4096)
        b_g = _mcp_opt_pos_int("batch", 1)
        assert m_g is not None and n_g is not None and k_g is not None and b_g is not None
        rep_g = solve_gemm_schedule(
            m_g,
            n_g,
            k_g,
            batch=b_g,
            dtype=dtype,
            device=gpu,
            top_k=top_k,
            max_regs_per_thread=max_regs,
        )
        if use_z3_v:
            rep_g["z3_certificate"] = prove_schedule_z3(
                m_g,
                n_g,
                k_g,
                gpu,
                batch=b_g,
                dtype=dtype,
                max_regs_per_thread=max_regs,
            )
        return rep_g

    if name == "proofline_reconcile":
        from .hw_evidence import reconcile_hardware_evidence
        from .optimizer import optimize_module

        allowed_r = {"target", "input_spec", "gpu", "dtype", "ncu_csv", "sass_dump", "inductor_cache", "ptxas_log", "target_kernel_name"}
        unk_r = set(args.keys()) - allowed_r
        if unk_r:
            raise ValueError(f"unknown argument(s) for proofline_reconcile: {', '.join(sorted(unk_r))}")
        str_args: dict[str, str | None] = {}
        for k in allowed_r:
            if k in args:
                val = args[k]
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"{k} must be a non-empty string when provided")
                str_args[k] = val
            else:
                str_args[k] = None
        if not any(str_args[k] is not None for k in ("ncu_csv", "sass_dump", "inductor_cache", "ptxas_log")):
            raise ValueError("proofline_reconcile requires at least one of ncu_csv, sass_dump, inductor_cache, ptxas_log")
        if (str_args["target"] is None) != (str_args["input_spec"] is None):
            raise ValueError("target and input_spec must be provided together in proofline_reconcile")
        gpu_spec = str_args["gpu"] or "rtx5090_measured"
        dtype = str_args["dtype"] or "bf16"
        gpu = _parse_single_gpu_spec(gpu_spec, command="proofline_reconcile")
        plan_opt: dict[str, Any] | None = None
        if str_args["target"] is not None:
            inp = parse_input_spec(str_args["input_spec"], default_dtype=dtype)
            _lbl, mod = _instantiate_model(str_args["target"], meta_init=True)
            plan_opt = optimize_module(mod, inp, gpu=gpu, dtype=dtype, depth="kernel")
        return reconcile_hardware_evidence(
            plan_opt,
            ncu_csv=str_args["ncu_csv"],
            sass_dump=str_args["sass_dump"],
            inductor_cache=str_args["inductor_cache"],
            ptxas_log=str_args["ptxas_log"],
            device=gpu,
            target_kernel_name=str_args["target_kernel_name"],
        )

    if name == "proofline_bench":
        import torch
        from .bench import _isolated_rng_context, benchmark_pair

        allowed_b = {
            "baseline", "candidate", "input_spec", "dtype", "backend", "warmup", "iters",
            "flush_l2", "allow_shared_gpu", "check_parity", "rtol", "atol", "seed", "max_regression_pct",
        }
        unk_b = set(args.keys()) - allowed_b
        if unk_b:
            raise ValueError(f"unknown argument(s) for proofline_bench: {', '.join(sorted(unk_b))}")
        for req_k in ("baseline", "candidate", "input_spec"):
            if not isinstance(args.get(req_k), str) or not str(args.get(req_k)).strip():
                raise ValueError(f"proofline_bench requires non-empty string '{req_k}'")
        seed_raw = args.get("seed", 0)
        if isinstance(seed_raw, bool) or not isinstance(seed_raw, int) or seed_raw < 0 or seed_raw > (2**63 - 1):
            raise ValueError("seed must be an integer in [0, 2^63-1]")
        dtype = args.get("dtype", "bf16")
        if not isinstance(dtype, str) or not dtype.strip():
            raise ValueError("dtype must be a non-empty string")
        if "backend" in args and (not isinstance(args["backend"], str) or args["backend"] not in ("cuda", "cpu", "mps")):
            raise ValueError("backend must be one of 'cuda', 'cpu', 'mps'")
        for bk in ("flush_l2", "allow_shared_gpu", "check_parity"):
            if bk in args and not isinstance(args[bk], bool):
                raise ValueError(f"{bk} must be a boolean")
        warmup_v = args.get("warmup", 8)
        iters_v = args.get("iters", 30)
        if isinstance(warmup_v, bool) or not isinstance(warmup_v, int) or warmup_v < 0:
            raise ValueError("warmup must be an integer >= 0")
        if isinstance(iters_v, bool) or not isinstance(iters_v, int) or iters_v < 1:
            raise ValueError("iters must be an integer >= 1")
        for fk in ("rtol", "atol", "max_regression_pct"):
            if fk in args:
                fv = args[fk]
                if isinstance(fv, bool) or not isinstance(fv, (int, float)) or not math.isfinite(float(fv)):
                    raise ValueError(f"{fk} must be a finite number")
                if fk in ("rtol", "atol") and float(fv) < 0.0:
                    raise ValueError(f"{fk} must be >= 0")
        # Isolate CPU + ALL initialized CUDA/MPS/Python/NumPy RNG across instantiation, input creation, AND benchmark!
        # Both baseline and candidate receive an IDENTICAL full RNG stream (Python random + NumPy + Torch CPU + CUDA/MPS).
        from .subcommands import _seed_all_rngs_for_init

        cpu_dev = torch.device("cpu")
        with _isolated_rng_context(cpu_dev, 0, seed=None):
            _seed_all_rngs_for_init(seed_raw)
            lb, base_mod = _instantiate_model(args["baseline"], meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            lc, cand_mod = _instantiate_model(args["candidate"], meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            inp = parse_input_spec(args["input_spec"], default_dtype=dtype)
            return benchmark_pair(
                base_mod,
                cand_mod,
                inp,
                dtype=dtype,
                backend=args.get("backend"),
                warmup=warmup_v,
                iters=iters_v,
                flush_l2=args.get("flush_l2", True),
                allow_shared_gpu=args.get("allow_shared_gpu", False),
                check_parity=args.get("check_parity", True),
                rtol=args.get("rtol"),
                atol=args.get("atol"),
                seed=seed_raw,
                max_regression_pct=args.get("max_regression_pct"),
                label_baseline=lb,
                label_candidate=lc,
            )

    if name == "proofline_autoloop":
        from .autoloop import OptimizationSession, diagnose_optimization_gap, prune_and_rank_candidates
        from .subcommands import (
            _baseline_spec_source_sha256,
            _isolated_rng_context_for_autoloop,
            _seed_all_rngs_for_init,
        )

        _opt_str_arg = lambda k: _opt_nonempty_str(args, k)
        _opt_raw_str_arg = lambda k: _opt_raw_str(args, k)
        _opt_str_or_map_arg = lambda k: _opt_str_or_map(args, k, raw_text=False)
        _opt_raw_str_or_map_arg = lambda k: _opt_str_or_map(args, k, raw_text=True)
        _opt_backend_arg = lambda: _opt_backend(args)

        action_allowed = {
            "session_status": {"action", "state_path"},
            "session_init": {
                "action", "state_path", "baseline", "input_spec", "gpu", "dtype", "eval_mode",
                "memory_budget_mb", "max_regs_per_thread", "target_efficiency", "patience_no_gain",
                "min_expected_speedup_x", "min_remaining_headroom_x",
            },
            "prune": {
                "action", "baseline", "candidates", "input_spec", "gpu", "dtype", "eval_mode",
                "top_k", "min_expected_speedup_x", "memory_budget_mb", "max_regs_per_thread",
                "prune_pareto_dominated",
            },
            "diagnose": {
                "action", "baseline", "input_spec", "gpu", "dtype", "eval_mode",
                "measured_latency_us", "ptx_source", "ptxas_log", "ncu_csv", "sass_dump",
                "inductor_cache", "inductor_code", "target_efficiency", "patience_no_gain",
                "min_remaining_headroom_x",
            },
            "session_eval": {
                "action", "state_path", "candidate_id", "baseline", "candidate", "input_spec",
                "gpu", "dtype", "eval_mode", "backend", "warmup", "iters", "flush_l2",
                "allow_shared_gpu", "check_parity", "seed", "skip_prune", "ptx_source",
                "ptxas_log", "ncu_csv", "sass_dump", "inductor_cache", "notes",
            },
        }
        action = _req_nonempty_str(args, "action")
        if action not in action_allowed:
            raise ValueError(f"unsupported proofline_autoloop action={action!r}")
        unk_a = set(args.keys()) - action_allowed[action]
        if unk_a:
            raise ValueError(f"unknown argument(s) for proofline_autoloop action={action!r}: {', '.join(sorted(unk_a))}")

        if action == "session_status":
            sp = _req_nonempty_str(args, "state_path")
            return OptimizationSession.load(sp).summary()

        if action == "session_init":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            sp = _req_nonempty_str(args, "state_path")
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            mem_b = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
            max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
            targ_eff = _req_strict_float(args, "target_efficiency", 0.90, min_val=1e-3, max_val=1.0)
            pat_ng = _req_strict_int(args, "patience_no_gain", 2, min_val=1, max_val=100)
            min_sp = _req_strict_float(args, "min_expected_speedup_x", 1.0, min_val=0.0, exclusive_min=True)
            min_hr = _req_strict_float(args, "min_remaining_headroom_x", 1.05, min_val=1.0)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            lb, bmod = _instantiate_model(base_spec, meta_init=True)
            sess = OptimizationSession.create(
                sp,
                baseline_model=bmod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                memory_budget_mb=mem_b,
                max_regs_per_thread=max_regs,
                target_efficiency=targ_eff,
                patience_no_gain=pat_ng,
                min_expected_speedup_x=min_sp,
                min_remaining_headroom_x=min_hr,
                baseline_label=lb,
                baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
            )
            return sess.summary()

        if action == "prune":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            raw_cands = args.get("candidates")
            if not isinstance(raw_cands, list) or len(raw_cands) == 0:
                raise ValueError("proofline_autoloop action='prune' requires a non-empty 'candidates' list")
            for idx, item in enumerate(raw_cands):
                if not ((isinstance(item, str) and item.strip()) or (isinstance(item, dict) and len(item) > 0)):
                    raise ValueError(f"candidates[{idx}] must be a non-empty module spec string or non-empty schedule dict")
            mem_b = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
            top_k = _req_strict_int(args, "top_k", 5, min_val=1, max_val=200)
            min_sp = _req_strict_float(args, "min_expected_speedup_x", 1.0, min_val=0.0, exclusive_min=True)
            max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
            prune_pareto = _req_strict_bool(args, "prune_pareto_dominated", False)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _lb, bmod = _instantiate_model(base_spec, meta_init=True)
            cand_objs: list[dict[str, Any]] = []
            for idx, item in enumerate(raw_cands):
                if isinstance(item, str):
                    clbl, cmod = _instantiate_model(item.strip(), meta_init=True)
                    cand_objs.append({"id": f"{idx}:{clbl}", "model": cmod})
                else:
                    entry = dict(item)
                    if "id" in entry:
                        if not isinstance(entry["id"], str) or not entry["id"].strip():
                            raise ValueError(f"candidates[{idx}].id must be a non-empty string, got {entry['id']!r}")
                        entry["id"] = entry["id"].strip()
                    else:
                        entry["id"] = f"cand_{idx}"
                    cand_objs.append(entry)
            return prune_and_rank_candidates(
                bmod,
                cand_objs,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                top_k=top_k,
                min_expected_speedup_x=min_sp,
                memory_budget_mb=mem_b,
                max_regs_per_thread=max_regs,
                prune_pareto_dominated=prune_pareto,
            )

        if action == "diagnose":
            gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
            gpu_obj = _parse_single_gpu_spec(gpu_spec, command="proofline_autoloop")
            dtype_s = _req_nonempty_str(args, "dtype", "bf16")
            eval_m = _req_strict_bool(args, "eval_mode", True)
            base_spec = _req_nonempty_str(args, "baseline")
            inp_s = _req_nonempty_str(args, "input_spec")
            meas_us = _req_strict_float(args, "measured_latency_us", 0.0, min_val=0.0, exclusive_min=True) if "measured_latency_us" in args else None
            ptx_s = _opt_raw_str_arg("ptx_source")
            ptxas_s = _opt_raw_str_arg("ptxas_log")
            ncu_v = _opt_raw_str_or_map_arg("ncu_csv")
            sass_v = _opt_raw_str_or_map_arg("sass_dump")
            ind_c = _opt_str_or_map_arg("inductor_cache")
            ind_code = _opt_raw_str_arg("inductor_code")
            targ_eff = _req_strict_float(args, "target_efficiency", 0.90, min_val=1e-3, max_val=1.0)
            pat_ng = _req_strict_int(args, "patience_no_gain", 2, min_val=1, max_val=100)
            min_hr = _req_strict_float(args, "min_remaining_headroom_x", 1.05, min_val=1.0)
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _lb, bmod = _instantiate_model(base_spec, meta_init=True)
            return diagnose_optimization_gap(
                model=bmod,
                example_input=inp,
                gpu=gpu_obj,
                dtype=dtype_s,
                eval_mode=eval_m,
                measured_latency_us=meas_us,
                ptx_source=ptx_s,
                ptxas_log=ptxas_s,
                ncu_csv=ncu_v,
                sass_dump=sass_v,
                inductor_cache=ind_c,
                inductor_code=ind_code,
                target_efficiency=targ_eff,
                patience_no_gain=pat_ng,
                min_remaining_headroom_x=min_hr,
            )

        # session_eval
        sp = _req_nonempty_str(args, "state_path")
        cid = _req_nonempty_str(args, "candidate_id")
        base_spec = _req_nonempty_str(args, "baseline")
        cand_spec = _req_nonempty_str(args, "candidate")
        inp_s = _req_nonempty_str(args, "input_spec")
        seed_raw = _req_strict_int(args, "seed", 0, min_val=0, max_val=(2**63 - 1))
        warmup_v = _req_strict_int(args, "warmup", 4, min_val=0)
        iters_v = _req_strict_int(args, "iters", 12, min_val=1)
        flush_l2_v = _req_strict_bool(args, "flush_l2", True)
        allow_shared_v = _req_strict_bool(args, "allow_shared_gpu", False)
        check_parity_v = _req_strict_bool(args, "check_parity", True)
        skip_prune_v = _req_strict_bool(args, "skip_prune", False)
        backend_v = _opt_backend_arg()
        ptx_s = _opt_raw_str_arg("ptx_source")
        ptxas_s = _opt_raw_str_arg("ptxas_log")
        ncu_v = _opt_raw_str_or_map_arg("ncu_csv")
        sass_v = _opt_raw_str_or_map_arg("sass_dump")
        ind_c = _opt_str_or_map_arg("inductor_cache")
        if "notes" in args:
            if not isinstance(args["notes"], str):
                raise ValueError(f"'notes' must be a string, got {type(args['notes']).__name__}: {args['notes']!r}")
            notes_val = args["notes"]
        else:
            notes_val = ""
        gpu_override_obj = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu"), command="proofline_autoloop") if "gpu" in args else None
        req_dtype = _req_nonempty_str(args, "dtype") if "dtype" in args else None
        req_em = _req_strict_bool(args, "eval_mode", True) if "eval_mode" in args else None
        sess = OptimizationSession.load(sp)
        if gpu_override_obj is not None and gpu_override_obj != sess._gpu(None):
            raise ValueError(
                f"session_eval gpu {gpu_override_obj.name!r} conflicts with session gpu {sess._gpu(None).name!r}"
            )
        sess_dtype = str(sess.state["config"]["dtype"])
        sess_eval_mode = bool(sess.state["config"]["eval_mode"])
        if req_dtype is not None:
            from .bench import _parse_bench_dtype_strict as _p_dt

            if _p_dt(req_dtype)[1] != _p_dt(sess_dtype)[1]:
                raise ValueError(f"session_eval dtype {req_dtype!r} conflicts with session dtype {sess_dtype!r}")
        if req_em is not None and req_em is not sess_eval_mode:
            raise ValueError(f"session_eval eval_mode={req_em!r} conflicts with session eval_mode={sess_eval_mode!r}")
        with _isolated_rng_context_for_autoloop(seed_raw):
            inp = parse_input_spec(inp_s, default_dtype=sess_dtype)
            _seed_all_rngs_for_init(seed_raw)
            _lb, bmod = _instantiate_model(base_spec, meta_init=False)
            sess_base_lbl = str(sess.state["baseline"].get("label") or "")
            if sess_base_lbl and _lb != sess_base_lbl:
                raise ValueError(
                    f"session_eval baseline {_lb!r} conflicts with persisted session baseline {sess_base_lbl!r}"
                )
            _seed_all_rngs_for_init(seed_raw)
            _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
            return sess.evaluate_candidate(
                cid,
                cmod,
                baseline_model=bmod,
                example_input=inp,
                backend=backend_v,
                warmup=warmup_v,
                iters=iters_v,
                flush_l2=flush_l2_v,
                allow_shared_gpu=allow_shared_v,
                check_parity=check_parity_v,
                seed=seed_raw,
                ptx_source=ptx_s,
                ptxas_log=ptxas_s,
                ncu_csv=ncu_v,
                sass_dump=sass_v,
                inductor_cache=ind_c,
                notes=notes_val,
                force_skip_prune=skip_prune_v,
                gpu_override=gpu_override_obj,
                baseline_source_sha256=_baseline_spec_source_sha256(base_spec),
            )

    if name == "proofline_locate_error":
        from .error_locator import locate_operator_error
        from .subcommands import _isolated_rng_context_for_autoloop, _seed_all_rngs_for_init

        allowed_e = {"baseline", "candidate", "input_spec", "dtype", "backend", "rtol", "atol", "seed", "eval_mode", "ptx_source"}
        unk_e = set(args.keys()) - allowed_e
        if unk_e:
            raise ValueError(f"unknown argument(s) for proofline_locate_error: {', '.join(sorted(unk_e))}")
        base_spec = _req_nonempty_str(args, "baseline")
        cand_spec = _req_nonempty_str(args, "candidate")
        inp_s = _req_nonempty_str(args, "input_spec")
        dtype_s = _req_nonempty_str(args, "dtype", "bf16")
        seed_raw = _req_strict_int(args, "seed", 0, min_val=0, max_val=(2**63 - 1))
        eval_m = _req_strict_bool(args, "eval_mode", True)
        rtol_v = _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
        atol_v = _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
        backend_v = _opt_backend(args)
        ptx_e = _opt_raw_str(args, "ptx_source")
        with _isolated_rng_context_for_autoloop(seed_raw):
            inp = parse_input_spec(inp_s, default_dtype=dtype_s)
            _seed_all_rngs_for_init(seed_raw)
            _lb, bmod = _instantiate_model(base_spec, meta_init=False)
            _seed_all_rngs_for_init(seed_raw)
            _lc, cmod = _instantiate_model(cand_spec, meta_init=False)
            return locate_operator_error(
                bmod,
                cmod,
                inp,
                dtype=dtype_s,
                backend=backend_v,
                rtol=rtol_v,
                atol=atol_v,
                eval_mode=eval_m,
                seed=seed_raw,
                ptx_source=ptx_e,
            )

    if name == "proofline_cluster":
        from .cli import _resolve_llm_config
        from .cluster_scale import (
            ClusterReliabilitySpec,
            analyze_cluster_inference,
            analyze_cluster_training,
            cluster_latency_numbers,
            prove_cluster_training_z3,
            recommend_cluster_training,
            reconcile_cluster_evidence,
        )

        act = _req_nonempty_str(args, "action")
        if act == "numbers":
            _reject_unknown_keys(
                args,
                {"action", "model", "gpu", "topology", "storage", "world_size", "prompt_len", "kv_dtype", "cross_dc_rtt_ms"},
                "proofline_cluster(numbers)",
            )
            cfg = _resolve_llm_config(_req_nonempty_str(args, "model", "deepseek-v3"))
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "gb200"), command="proofline_cluster")
            topo_s = _req_nonempty_str(args, "topology") if "topology" in args else None
            stor_s = _req_nonempty_str(args, "storage") if "storage" in args else None
            return cluster_latency_numbers(
                gpu_o,
                topology=topo_s,
                storage=stor_s,
                world_size=_req_strict_int(args, "world_size", 1024, min_val=1),
                llm_config=cfg,
                prompt_len=_req_strict_int(args, "prompt_len", 4096, min_val=1),
                kv_dtype=_req_nonempty_str(args, "kv_dtype", "fp8"),
                cross_dc_rtt_ms=_req_strict_float(args, "cross_dc_rtt_ms", 65.0, min_val=0.0, exclusive_min=True),
            )
        if act == "train":
            _reject_unknown_keys(
                args,
                {
                    "action", "model", "gpu", "topology", "storage", "world_size", "dp", "tp", "pp", "cp", "ep",
                    "zero_stage", "seq_len", "global_batch_seqs", "micro_batch_seqs", "quant", "pipeline_schedule",
                    "vpp_chunks", "deepep_overlap", "sequence_parallel", "activation_checkpointing",
                    "moe_skew_factor", "checkpoint_mode", "gpu_afr", "restart_recovery_min", "rank_jitter_cv",
                    "use_z3", "min_goodput_mfu_pct", "min_ettr",
                },
                "proofline_cluster(train)",
            )
            cfg = _resolve_llm_config(_req_nonempty_str(args, "model"))
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "gb200"), command="proofline_cluster")
            rel = ClusterReliabilitySpec(
                gpu_afr=_req_strict_float(args, "gpu_afr", 0.12, min_val=0.0, max_val=20.0),
                restart_recovery_min=_req_strict_float(args, "restart_recovery_min", 12.0, min_val=0.0),
                checkpoint_mode=_req_nonempty_str(args, "checkpoint_mode", "async_local_nvme"),
                rank_jitter_cv=_req_strict_float(args, "rank_jitter_cv", 0.015, min_val=0.0, max_val=1.0),
            )
            rep = analyze_cluster_training(
                cfg,
                gpu_o,
                world_size=_req_strict_int(args, "world_size", 1024, min_val=1),
                dp=_req_strict_int(args, "dp", 1, min_val=1) if "dp" in args else None,
                tp=_req_strict_int(args, "tp", 8, min_val=1),
                pp=_req_strict_int(args, "pp", 8, min_val=1),
                cp=_req_strict_int(args, "cp", 1, min_val=1),
                ep=_req_strict_int(args, "ep", 1, min_val=1),
                zero_stage=_req_strict_int(args, "zero_stage", 1, min_val=0, max_val=3),
                seq_len=_req_strict_int(args, "seq_len", 4096, min_val=1),
                global_batch_seqs=_req_strict_int(args, "global_batch_seqs", 1024, min_val=1),
                micro_batch_seqs=_req_strict_int(args, "micro_batch_seqs", 1, min_val=1),
                quant=_req_nonempty_str(args, "quant", "bf16"),
                topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
                storage=_req_nonempty_str(args, "storage") if "storage" in args else None,
                reliability=rel,
                pipeline_schedule=_req_nonempty_str(args, "pipeline_schedule", "1f1b"),
                vpp_chunks=_req_strict_int(args, "vpp_chunks", 2, min_val=1),
                deepep_overlap=_req_strict_bool(args, "deepep_overlap", False),
                sequence_parallel=_req_strict_bool(args, "sequence_parallel", True),
                activation_checkpointing=_req_nonempty_str(args, "activation_checkpointing", "selective"),
                moe_skew_factor=_req_strict_float(args, "moe_skew_factor", 1.25, min_val=1.0),
            )
            if _req_strict_bool(args, "use_z3", False):
                rep["z3"] = prove_cluster_training_z3(
                    rep,
                    min_goodput_mfu_pct=_req_strict_float(args, "min_goodput_mfu_pct", 35.0, min_val=0.0, max_val=100.0),
                    min_ettr=_req_strict_float(args, "min_ettr", 0.85, min_val=0.0, max_val=1.0),
                )
            return rep
        if act == "recommend_train":
            _reject_unknown_keys(
                args,
                {"action", "model", "gpu", "topology", "storage", "world_size", "seq_len", "global_batch_seqs", "quant", "top_k"},
                "proofline_cluster(recommend_train)",
            )
            cfg = _resolve_llm_config(_req_nonempty_str(args, "model"))
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "gb200"), command="proofline_cluster")
            return recommend_cluster_training(
                cfg,
                gpu_o,
                world_size=_req_strict_int(args, "world_size", 1024, min_val=1),
                seq_len=_req_strict_int(args, "seq_len", 4096, min_val=1),
                global_batch_seqs=_req_strict_int(args, "global_batch_seqs", 1024, min_val=1),
                quant=_req_nonempty_str(args, "quant", "bf16"),
                topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
                storage=_req_nonempty_str(args, "storage") if "storage" in args else None,
                top_k=_req_strict_int(args, "top_k", 5, min_val=1, max_val=20),
            )
        if act == "serve":
            _reject_unknown_keys(
                args,
                {
                    "action", "model", "gpu", "topology", "world_size", "quant", "mode",
                    "prefill_tp", "prefill_ep", "decode_tp", "decode_ep",
                    "prompt_len", "prompt_len_cv", "gen_len", "gen_len_cv", "request_mix",
                    "arrival_qps", "ttft_p99_slo_ms", "tpot_p99_slo_ms", "base_prefix_hit_rate",
                    "prefix_router", "kv_transfer_path", "layerwise_kv_transfer", "chunked_prefill",
                    "moe_skew_factor", "rank_jitter_cv", "loop_depth_dist", "depth_batching_mode",
                },
                "proofline_cluster(serve)",
            )
            cfg = _resolve_llm_config(_req_nonempty_str(args, "model"))
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "gb200"), command="proofline_cluster")
            req_mix = args.get("request_mix")
            if "request_mix" in args:
                if not isinstance(req_mix, list) or not req_mix:
                    raise ValueError("request_mix must be a non-empty list of request bucket objects")
                for idx_m, item_m in enumerate(req_mix):
                    if not isinstance(item_m, dict):
                        raise ValueError(f"request_mix[{idx_m}] must be an object")
                    _reject_unknown_keys(item_m, {"weight", "prompt_len", "gen_len"}, f"request_mix[{idx_m}]")
                    if "prompt_len" not in item_m or "gen_len" not in item_m:
                        raise ValueError(f"request_mix[{idx_m}] requires 'prompt_len' and 'gen_len'")
                    _req_strict_int(item_m, "prompt_len", 1, min_val=1)
                    _req_strict_int(item_m, "gen_len", 1, min_val=1)
                    if "weight" in item_m:
                        _req_strict_float(item_m, "weight", 1.0, min_val=0.0, exclusive_min=True)
            ld_dist = args.get("loop_depth_dist")
            if "loop_depth_dist" in args:
                if not isinstance(ld_dist, dict) or not ld_dist:
                    raise ValueError("loop_depth_dist must be a non-empty object mapping positive step counts to probabilities")
                for k_d, v_d in ld_dist.items():
                    if isinstance(k_d, bool):
                        raise ValueError("loop_depth_dist keys must be positive integers")
                    try:
                        di_k = int(str(k_d).strip(), 10)
                    except ValueError as exc:
                        raise ValueError(f"invalid loop_depth_dist key {k_d!r}") from exc
                    if di_k < 1:
                        raise ValueError(f"loop_depth_dist depth must be >= 1, got {di_k}")
                    if isinstance(v_d, bool) or not isinstance(v_d, (int, float)) or not math.isfinite(float(v_d)) or float(v_d) < 0.0:
                        raise ValueError(f"loop_depth_dist[{k_d!r}] must be a finite non-negative number")
            return analyze_cluster_inference(
                cfg,
                gpu_o,
                world_size=_req_strict_int(args, "world_size", 1024, min_val=1),
                topology=_req_nonempty_str(args, "topology") if "topology" in args else None,
                quant=_req_nonempty_str(args, "quant", "fp8"),
                mode=_req_nonempty_str(args, "mode", "auto"),
                prefill_tp=_req_strict_int(args, "prefill_tp", 1, min_val=1) if "prefill_tp" in args else None,
                prefill_ep=_req_strict_int(args, "prefill_ep", 1, min_val=1),
                decode_tp=_req_strict_int(args, "decode_tp", 1, min_val=1) if "decode_tp" in args else None,
                decode_ep=_req_strict_int(args, "decode_ep", 1, min_val=1) if "decode_ep" in args else None,
                prompt_len_mean=_req_strict_int(args, "prompt_len", 4096, min_val=1),
                prompt_len_cv=_req_strict_float(args, "prompt_len_cv", 0.8, min_val=0.0, max_val=5.0),
                gen_len_mean=_req_strict_int(args, "gen_len", 512, min_val=1),
                gen_len_cv=_req_strict_float(args, "gen_len_cv", 0.6, min_val=0.0, max_val=5.0),
                request_mix=req_mix,
                arrival_qps=_req_strict_float(args, "arrival_qps", 1.0, min_val=0.0, exclusive_min=True) if "arrival_qps" in args else None,
                ttft_p99_slo_ms=_req_strict_float(args, "ttft_p99_slo_ms", 2000.0, min_val=0.0, exclusive_min=True),
                tpot_p99_slo_ms=_req_strict_float(args, "tpot_p99_slo_ms", 50.0, min_val=0.0, exclusive_min=True),
                base_prefix_hit_rate=_req_strict_float(args, "base_prefix_hit_rate", 0.35, min_val=0.0, max_val=0.99),
                prefix_router=_req_nonempty_str(args, "prefix_router", "kv_aware_hash"),
                kv_transfer_path=_req_nonempty_str(args, "kv_transfer_path", "auto"),
                layerwise_kv_transfer=_req_strict_bool(args, "layerwise_kv_transfer", True),
                chunked_prefill=_req_strict_bool(args, "chunked_prefill", True),
                moe_skew_factor=_req_strict_float(args, "moe_skew_factor", 1.25, min_val=1.0),
                rank_jitter_cv=_req_strict_float(args, "rank_jitter_cv", 0.015, min_val=0.0, max_val=1.0),
                loop_depth_dist=ld_dist,
                depth_batching_mode=_req_nonempty_str(args, "depth_batching_mode", "compare"),
            )
        if act == "reconcile":
            _reject_unknown_keys(
                args,
                {"action", "prediction", "nccl_trace", "flight_recorder", "training_log", "serving_log", "tolerance_pct"},
                "proofline_cluster(reconcile)",
            )
            pred_v = args.get("prediction")
            if "prediction" in args and not isinstance(pred_v, dict):
                raise ValueError("prediction must be an object if provided")
            ev_keys = ("nccl_trace", "flight_recorder", "training_log", "serving_log")
            ev_vals: dict[str, Any] = {}
            for ek in ev_keys:
                if ek in args:
                    ev_raw = args[ek]
                    if isinstance(ev_raw, str):
                        if not ev_raw.strip():
                            raise ValueError(f"{ek} must be a non-empty string, object, or list")
                    elif not isinstance(ev_raw, (dict, list)):
                        raise ValueError(f"{ek} must be a non-empty string, object, or list")
                    ev_vals[ek] = ev_raw
                else:
                    ev_vals[ek] = None
            if all(v is None for v in ev_vals.values()):
                raise ValueError("reconcile requires at least one of nccl_trace, flight_recorder, training_log, serving_log")
            return reconcile_cluster_evidence(
                pred_v,
                nccl_trace=ev_vals["nccl_trace"],
                flight_recorder=ev_vals["flight_recorder"],
                training_log=ev_vals["training_log"],
                serving_log=ev_vals["serving_log"],
                tolerance_pct=_req_strict_float(args, "tolerance_pct", 20.0, min_val=0.0, exclusive_min=True, max_val=200.0),
            )
        raise ValueError(f"unsupported proofline_cluster action: {act!r}")

    if name == "proofline_forge":
        from .kernel_forge import forge_iterate, plan_launch_strategy, synthesize_kernel_scaffold

        act_f = _req_nonempty_str(args, "action")
        if act_f == "launch":
            _reject_unknown_keys(
                args,
                {"action", "kernel_est_us", "gpu", "num_kernels_in_chain", "static_shapes", "has_host_sync", "homogeneous_batch_launches", "can_fuse_megakernel", "smem_union_kb", "regs_union"},
                "proofline_forge(launch)",
            )
            if "kernel_est_us" not in args:
                raise ValueError("proofline_forge(launch) requires 'kernel_est_us'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "rtx5090_measured"), command="proofline_forge")
            return plan_launch_strategy(
                _req_strict_float(args, "kernel_est_us", 0.0, min_val=0.0),
                gpu_o,
                num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", 1, min_val=1),
                static_shapes=_req_strict_bool(args, "static_shapes", True),
                has_host_sync=_req_strict_bool(args, "has_host_sync", False),
                homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
                can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
                smem_union_kb=_req_strict_float(args, "smem_union_kb", 0.0, min_val=0.0) if "smem_union_kb" in args else None,
                regs_union=_req_strict_int(args, "regs_union", 1, min_val=1, max_val=512) if "regs_union" in args else None,
            )
        if act_f == "scaffold":
            _reject_unknown_keys(
                args,
                {
                    "action", "family", "gpu", "dtype", "backend", "include_launch_wrapper", "static_shapes",
                    "max_regs_per_thread", "m", "n", "k", "batch", "num_q_heads", "num_kv_heads", "q_len",
                    "kv_len", "head_dim", "causal", "op_kind", "num_rows", "hidden_dim", "recurrent_steps",
                    "num_experts", "total_tokens", "top_k_experts", "ffn_dim", "skew_factor",
                },
                "proofline_forge(scaffold)",
            )
            fam = _req_nonempty_str(args, "family")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "rtx5090_measured"), command="proofline_forge")
            return synthesize_kernel_scaffold(
                fam,
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                backend=_req_nonempty_str(args, "backend", "triton"),
                include_launch_wrapper=_req_strict_bool(args, "include_launch_wrapper", True),
                static_shapes=_req_strict_bool(args, "static_shapes", True),
                max_regs_per_thread=_req_strict_int(args, "max_regs_per_thread", 255, min_val=1, max_val=255),
                m=_req_strict_int(args, "m", 256, min_val=1),
                n=_req_strict_int(args, "n", 4096, min_val=1),
                k=_req_strict_int(args, "k", 4096, min_val=1),
                batch=_req_strict_int(args, "batch", 1, min_val=1),
                num_q_heads=_req_strict_int(args, "num_q_heads", 32, min_val=1),
                num_kv_heads=_req_strict_int(args, "num_kv_heads", 8, min_val=1),
                q_len=_req_strict_int(args, "q_len", 1, min_val=1),
                kv_len=_req_strict_int(args, "kv_len", 4096, min_val=1),
                head_dim=_req_strict_int(args, "head_dim", 128, min_val=1),
                causal=_req_strict_bool(args, "causal", True),
                op_kind=_req_nonempty_str(args, "op_kind", "rmsnorm_residual_rope"),
                num_rows=_req_strict_int(args, "num_rows", 128, min_val=1),
                hidden_dim=_req_strict_int(args, "hidden_dim", 4096, min_val=1),
                recurrent_steps=_req_strict_int(args, "recurrent_steps", 8, min_val=2, max_val=256),
                num_experts=_req_strict_int(args, "num_experts", 64, min_val=1),
                total_tokens=_req_strict_int(args, "total_tokens", 128, min_val=1),
                top_k_experts=_req_strict_int(args, "top_k_experts", 8, min_val=1),
                ffn_dim=_req_strict_int(args, "ffn_dim", 14336, min_val=1),
                skew_factor=_req_strict_float(args, "skew_factor", 1.25, min_val=1.0),
            )
        if act_f == "iterate":
            _reject_unknown_keys(
                args,
                {
                    "action", "kernel_floor_us", "gpu", "measured_us", "current_launch_mode",
                    "num_kernels_in_chain", "static_shapes", "homogeneous_batch_launches", "can_fuse_megakernel",
                    "target_efficiency", "ptx_source", "ptxas_log", "ncu_csv", "sass_dump",
                    "error_report", "bench_report", "schedule_hint",
                },
                "proofline_forge(iterate)",
            )
            if "kernel_floor_us" not in args:
                raise ValueError("proofline_forge(iterate) requires 'kernel_floor_us'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "rtx5090_measured"), command="proofline_forge")
            for dict_k in ("error_report", "bench_report", "schedule_hint"):
                if dict_k in args and not isinstance(args[dict_k], dict):
                    raise ValueError(f"{dict_k} must be an object if provided")
            for str_k in ("ptx_source", "ptxas_log", "ncu_csv", "sass_dump"):
                if str_k in args and (not isinstance(args[str_k], str) or not args[str_k].strip()):
                    raise ValueError(f"{str_k} must be a non-empty string if provided")
            return forge_iterate(
                _req_strict_float(args, "kernel_floor_us", 1.0, min_val=0.0, exclusive_min=True),
                gpu_o,
                measured_us=_req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True) if "measured_us" in args else None,
                current_launch_mode=_req_nonempty_str(args, "current_launch_mode", "eager_triton_python"),
                num_kernels_in_chain=_req_strict_int(args, "num_kernels_in_chain", 1, min_val=1),
                static_shapes=_req_strict_bool(args, "static_shapes", True),
                homogeneous_batch_launches=_req_strict_bool(args, "homogeneous_batch_launches", False),
                can_fuse_megakernel=_req_strict_bool(args, "can_fuse_megakernel", False),
                target_efficiency=_req_strict_float(args, "target_efficiency", 0.88, min_val=0.1, max_val=1.0),
                ptx_source=args.get("ptx_source"),
                ptxas_log=args.get("ptxas_log"),
                ncu_csv=args.get("ncu_csv"),
                sass_dump=args.get("sass_dump"),
                error_report=args.get("error_report"),
                bench_report=args.get("bench_report"),
                schedule_hint=args.get("schedule_hint"),
            )
        if act_f == "fx_codegen":
            from .fx_triton_codegen import lower_fx_module_to_triton

            _reject_unknown_keys(
                args,
                {"action", "target", "input_shape", "gpu", "dtype", "max_rel_error", "fuse_fp8_epilogue", "verify_cpu", "out_path"},
                "proofline_forge(fx_codegen)",
            )
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_forge")
            out_path = _opt_nonempty_str(args, "out_path")
            out_abs: str | None = None
            if out_path is not None:
                out_abs = os.path.abspath(out_path)
                if os.path.isdir(out_abs):
                    raise ValueError(f"'out_path' points to an existing directory: {out_path!r}")
            _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
            ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
            rep_fx = lower_fx_module_to_triton(
                mod,
                ex_in,
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True) if "max_rel_error" in args else None,
                fuse_fp8_epilogue=_req_strict_bool(args, "fuse_fp8_epilogue", False),
                verify_cpu=_req_strict_bool(args, "verify_cpu", True),
            )
            if out_abs is not None:
                parent = os.path.dirname(out_abs)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(out_abs, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(str(rep_fx.get("combined_code", rep_fx.get("code", ""))))
                rep_fx = {**rep_fx, "out_path": out_abs}
            return rep_fx
        raise ValueError(f"unsupported proofline_forge action: {act_f!r}")

    if name == "proofline_discover":
        from .alg_discover import (
            analyze_semiring_and_recurrence,
            detect_recurrence_semiring_in_module,
            discover_egraph_from_expr,
            discover_egraph_rewrites,
            discover_fx_rewrites,
            solve_einsum_and_hbl_io,
            synthesize_einsum_kernel,
        )

        act_d = _req_nonempty_str(args, "action")
        if act_d == "monoid":
            from .subcommands import _discover_monoid

            _reject_unknown_keys(args, {"action", *_MONOID_KEYS}, "proofline_discover(monoid)")
            if not isinstance(args.get("dim_sizes"), dict):
                raise ValueError("proofline_discover(monoid) requires object 'dim_sizes'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            return _discover_monoid(
                _req_nonempty_str(args, "expression"), args["dim_sizes"], gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                max_rel_error=(_req_strict_float(args, "max_rel_error", 0.05, min_val=0, exclusive_min=True)
                               if "max_rel_error" in args else None),
                input_scale=_req_strict_float(args, "input_scale", 1.0, min_val=0, exclusive_min=True),
                verify_z3=_req_strict_bool(args, "verify_z3", True),
                verify_cpu=_req_strict_bool(args, "verify_cpu", True),
                emit_triton=_req_strict_bool(args, "emit_triton", False),
                block_r=_req_strict_int(args, "block_r", 64, min_val=1),
                block_out=_req_strict_int(args, "block_out", 64, min_val=1),
                split_axis=_req_strict_bool(args, "split_axis", True),
                emit_backward_remat=_req_strict_bool(args, "emit_backward_remat", True),
                out_path=_opt_nonempty_str(args, "out_path"),
            )
        if act_d == "egraph":
            _reject_unknown_keys(
                args,
                {
                    "action", "preset", "gpu", "dtype", "eval_mode", "verify_numeric",
                    "max_rel_error_budget", "batch_tokens", "seq_len", "hidden_dim",
                    "latent_dim", "rank", "kernel_size", "mean_to_std_ratio",
                },
                "proofline_discover(egraph)",
            )
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            return discover_egraph_rewrites(
                _req_nonempty_str(args, "preset"),
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                eval_mode=_req_strict_bool(args, "eval_mode", True),
                verify_numeric=_req_strict_bool(args, "verify_numeric", True),
                max_rel_error_budget=_req_strict_float(args, "max_rel_error_budget", 1e-2, min_val=0.0, exclusive_min=True),
                batch_tokens=_req_strict_int(args, "batch_tokens", 16, min_val=1),
                seq_len=_req_strict_int(args, "seq_len", 4096, min_val=1),
                hidden_dim=_req_strict_int(args, "hidden_dim", 4096, min_val=2),
                latent_dim=_req_strict_int(args, "latent_dim", 512, min_val=1),
                rank=_req_strict_int(args, "rank", 32, min_val=1),
                kernel_size=_req_strict_int(args, "kernel_size", 3, min_val=1),
                mean_to_std_ratio=_req_strict_float(args, "mean_to_std_ratio", 1000.0, min_val=0.0),
            )
        if act_d == "einsum":
            _reject_unknown_keys(
                args,
                {"action", "equation", "dim_sizes", "gpu", "dtype", "atomic_dims", "verify_z3", "emit_code"},
                "proofline_discover(einsum)",
            )
            if "dim_sizes" not in args or not isinstance(args["dim_sizes"], dict):
                raise ValueError("proofline_discover(einsum) requires object 'dim_sizes'")
            atoms_raw = args.get("atomic_dims", [])
            if not isinstance(atoms_raw, list) or not all(isinstance(x, str) for x in atoms_raw):
                raise ValueError("'atomic_dims' must be a list of single-character strings")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            fn_ein = synthesize_einsum_kernel if _req_strict_bool(args, "emit_code", False) else solve_einsum_and_hbl_io
            return fn_ein(
                _req_nonempty_str(args, "equation"),
                args["dim_sizes"],
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                atomic_dims=atoms_raw,
                verify_z3=_req_strict_bool(args, "verify_z3", False),
            )
        if act_d == "expr":
            _reject_unknown_keys(
                args,
                {"action", "expression", "tensors", "gpu", "dtype", "eval_mode", "verify_numeric", "max_rel_error_budget"},
                "proofline_discover(expr)",
            )
            if "tensors" not in args or not isinstance(args["tensors"], dict):
                raise ValueError("proofline_discover(expr) requires object 'tensors'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            return discover_egraph_from_expr(
                _req_nonempty_str(args, "expression"),
                args["tensors"],
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                eval_mode=_req_strict_bool(args, "eval_mode", True),
                verify_numeric=_req_strict_bool(args, "verify_numeric", True),
                max_rel_error_budget=_req_strict_float(args, "max_rel_error_budget", 1e-2, min_val=0.0, exclusive_min=True),
            )
        if act_d == "semiring":
            _reject_unknown_keys(
                args,
                {"action", "kind", "gpu", "dtype", "batch", "seq_len", "hidden_dim", "state_dim", "op_kind", "emit_scaffold"},
                "proofline_discover(semiring)",
            )
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            return analyze_semiring_and_recurrence(
                _req_nonempty_str(args, "kind"),
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                batch=_req_strict_int(args, "batch", 1, min_val=1),
                seq_len=_req_strict_int(args, "seq_len", 4096, min_val=2),
                hidden_dim=_req_strict_int(args, "hidden_dim", 2048, min_val=1),
                state_dim=_req_strict_int(args, "state_dim", 64, min_val=1),
                op_kind=_req_nonempty_str(args, "op_kind", "softmax"),
                emit_scaffold=_req_strict_bool(args, "emit_scaffold", True),
            )
        if act_d in ("fx", "recurrence_fx"):
            flag_k = "verify_numeric" if act_d == "fx" else "emit_scaffold"
            _reject_unknown_keys(args, {"action", "target", "input_shape", "gpu", "dtype", flag_k}, f"proofline_discover({act_d})")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_discover")
            _lbl, mod = _instantiate_model(_req_nonempty_str(args, "target"), meta_init=False)
            ex_in = _materialize_fx_inputs(_req_nonempty_str(args, "input_shape"))
            dt_d = _req_nonempty_str(args, "dtype", "bf16")
            if act_d == "fx":
                _, rep_fx = discover_fx_rewrites(mod, ex_in, gpu_o, dtype=dt_d, verify_numeric=_req_strict_bool(args, "verify_numeric", True))
                return rep_fx
            return detect_recurrence_semiring_in_module(mod, ex_in, gpu_o, dtype=dt_d, emit_scaffold=_req_strict_bool(args, "emit_scaffold", True))
        raise ValueError(f"unsupported proofline_discover action: {act_d!r}")

    if name == "proofline_autoopt":
        from .op_autoopt import OperatorOptSession, auto_optimize_operator, mutate_kernel_from_evidence

        act_a = _req_nonempty_str(args, "action")
        if act_a == "plan":
            _reject_unknown_keys(
                args,
                {
                    "action", "spec", "gpu", "dtype", "target_efficiency", "max_candidates",
                    "verify_numeric", "max_rel_error", "min_sqnr_db", "input_bound", "outlier_ratio",
                },
                "proofline_autoopt(plan)",
            )
            if "spec" not in args or not isinstance(args["spec"], dict):
                raise ValueError("proofline_autoopt(plan) requires object 'spec'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_autoopt")
            return auto_optimize_operator(
                args["spec"],
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                target_efficiency=_req_strict_float(args, "target_efficiency", 0.85, min_val=0.1, max_val=1.0),
                max_candidates=_req_strict_int(args, "max_candidates", 5, min_val=1, max_val=16),
                verify_numeric=_req_strict_bool(args, "verify_numeric", True),
                max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True) if "max_rel_error" in args else None,
                min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0) if "min_sqnr_db" in args else None,
                input_bound=_req_strict_float(args, "input_bound", 6.0, min_val=0.0, exclusive_min=True),
                outlier_ratio=_req_strict_float(args, "outlier_ratio", 3.5, min_val=1.0),
            )
        if act_a == "init":
            _reject_unknown_keys(
                args,
                {
                    "action", "state_path", "spec", "gpu", "dtype", "target_efficiency",
                    "max_rounds", "patience", "max_rel_error", "min_sqnr_db", "input_bound", "outlier_ratio",
                },
                "proofline_autoopt(init)",
            )
            if "spec" not in args or not isinstance(args["spec"], dict):
                raise ValueError("proofline_autoopt(init) requires object 'spec'")
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_autoopt")
            sess = OperatorOptSession.create(
                _req_nonempty_str(args, "state_path"),
                args["spec"],
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                target_efficiency=_req_strict_float(args, "target_efficiency", 0.85, min_val=0.1, max_val=1.0),
                max_rounds=_req_strict_int(args, "max_rounds", 8, min_val=1, max_val=200),
                patience=_req_strict_int(args, "patience", 3, min_val=1, max_val=50),
                max_rel_error=_req_strict_float(args, "max_rel_error", 1e-2, min_val=0.0, exclusive_min=True) if "max_rel_error" in args else None,
                min_sqnr_db=_req_strict_float(args, "min_sqnr_db", 40.0, min_val=-20.0, max_val=240.0) if "min_sqnr_db" in args else None,
                input_bound=_req_strict_float(args, "input_bound", 6.0, min_val=0.0, exclusive_min=True),
                outlier_ratio=_req_strict_float(args, "outlier_ratio", 3.5, min_val=1.0),
            )
            return sess.status()
        if act_a == "propose":
            _reject_unknown_keys(args, {"action", "state_path", "batch_size"}, "proofline_autoopt(propose)")
            return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).propose_next_batch(
                batch_size=_req_strict_int(args, "batch_size", 3, min_val=1, max_val=16)
            )
        if act_a == "record":
            _reject_unknown_keys(
                args,
                {
                    "action", "state_path", "candidate_id", "measured_us", "parity_passed",
                    "max_abs_diff", "ptx_source", "ptxas_log", "sass_dump", "ncu_csv",
                    "error_report", "bench_report",
                },
                "proofline_autoopt(record)",
            )
            if "measured_us" not in args:
                raise ValueError("proofline_autoopt(record) requires 'measured_us'")
            for dk_o in ("error_report", "bench_report"):
                if dk_o in args and not isinstance(args[dk_o], dict):
                    raise ValueError(f"'{dk_o}' must be an object if provided")
            for sk_o in ("ptx_source", "ptxas_log", "sass_dump", "ncu_csv"):
                if sk_o in args:
                    _req_nonempty_str(args, sk_o)
            return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).record_trial(
                _req_nonempty_str(args, "candidate_id"),
                _req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True),
                parity_passed=_req_strict_bool(args, "parity_passed", True),
                max_abs_diff=_req_strict_float(args, "max_abs_diff", 0.0, min_val=0.0) if "max_abs_diff" in args else None,
                ptx_source=args.get("ptx_source"),
                ptxas_log=args.get("ptxas_log"),
                sass_dump=args.get("sass_dump"),
                ncu_csv=args.get("ncu_csv"),
                error_report=args.get("error_report"),
                bench_report=args.get("bench_report"),
            )
        if act_a == "mutate":
            _reject_unknown_keys(
                args,
                {
                    "action", "spec", "current_config", "gpu", "dtype", "floor_us", "measured_us",
                    "ptx_source", "ptxas_log", "sass_dump", "ncu_csv", "error_report",
                    "bench_report", "schedule_hint", "target_efficiency",
                },
                "proofline_autoopt(mutate)",
            )
            for dk_m in ("spec", "current_config"):
                if dk_m not in args or not isinstance(args[dk_m], dict):
                    raise ValueError(f"proofline_autoopt(mutate) requires object '{dk_m}'")
            for dk_opt in ("error_report", "bench_report", "schedule_hint"):
                if dk_opt in args and not isinstance(args[dk_opt], dict):
                    raise ValueError(f"'{dk_opt}' must be an object if provided")
            for sk_opt in ("ptx_source", "ptxas_log", "sass_dump", "ncu_csv"):
                if sk_opt in args:
                    _req_nonempty_str(args, sk_opt)
            gpu_o = _parse_single_gpu_spec(_req_nonempty_str(args, "gpu", "h100"), command="proofline_autoopt")
            return mutate_kernel_from_evidence(
                args["spec"],
                args["current_config"],
                gpu_o,
                dtype=_req_nonempty_str(args, "dtype", "bf16"),
                floor_us=_req_strict_float(args, "floor_us", 5.0, min_val=0.0, exclusive_min=True),
                measured_us=_req_strict_float(args, "measured_us", 1.0, min_val=0.0, exclusive_min=True) if "measured_us" in args else None,
                ptx_source=args.get("ptx_source"),
                ptxas_log=args.get("ptxas_log"),
                sass_dump=args.get("sass_dump"),
                ncu_csv=args.get("ncu_csv"),
                error_report=args.get("error_report"),
                bench_report=args.get("bench_report"),
                schedule_hint=args.get("schedule_hint"),
                target_efficiency=_req_strict_float(args, "target_efficiency", 0.85, min_val=0.1, max_val=1.0),
            )
        if act_a == "status":
            _reject_unknown_keys(args, {"action", "state_path"}, "proofline_autoopt(status)")
            return OperatorOptSession.load(_req_nonempty_str(args, "state_path")).status()
        raise ValueError(f"unsupported proofline_autoopt action: {act_a!r}")

    raise KeyError(f"unknown tool: {name}")


def _parse_advise_args(args: dict[str, Any]) -> tuple[str, str | None, str, str, bool]:
    from .meter import _parse_dtype

    _reject_unknown_keys(args, {"target", "input_spec", "gpu", "dtype", "include_backward"}, "proofline_advise")
    target = _req_nonempty_str(args, "target")
    gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
    dtype = _req_nonempty_str(args, "dtype", "bf16")
    _parse_dtype(dtype)
    include_backward = _req_strict_bool(args, "include_backward", False)
    is_gguf = target.lower().endswith(".gguf")
    if is_gguf and include_backward:
        raise ValueError("'include_backward=True' is not supported for .gguf targets")
    input_spec = _opt_nonempty_str(args, "input_spec")
    if not is_gguf and not input_spec:
        raise ValueError("'input_spec' is required for PyTorch advise targets")
    return target, input_spec, gpu_spec, dtype, include_backward


def _parse_blueprint_args(
    args: dict[str, Any],
) -> tuple[str, str, str, str, bool, int, int | None, bool, bool, str, float | None]:
    from .meter import _parse_dtype

    _reject_unknown_keys(
        args,
        {
            "target", "input_spec", "gpu", "dtype", "eval_mode", "include_backward",
            "recompute_policy", "memory_budget_mb", "max_regs_per_thread", "max_halo_radius", "emit_tensorlean",
        },
        "proofline_blueprint",
    )
    target = _req_nonempty_str(args, "target")
    input_spec = _req_nonempty_str(args, "input_spec")
    gpu_spec = _req_nonempty_str(args, "gpu", "rtx5090_measured")
    dtype = _req_nonempty_str(args, "dtype", "bf16")
    _parse_dtype(dtype)
    include_backward = _req_strict_bool(args, "include_backward", False)
    eval_mode = _req_strict_bool(args, "eval_mode", not include_backward)
    recompute_policy = args.get("recompute_policy", "auto")
    if not isinstance(recompute_policy, str) or recompute_policy not in ("auto", "store_all", "recompute_cheap"):
        raise ValueError(f"'recompute_policy' must be one of 'auto', 'store_all', 'recompute_cheap', got {recompute_policy!r}")
    memory_budget_mb = _req_strict_float(args, "memory_budget_mb", 0.0, min_val=0.0, exclusive_min=True) if "memory_budget_mb" in args else None
    if not include_backward and ("recompute_policy" in args or "memory_budget_mb" in args):
        raise ValueError("'recompute_policy' and 'memory_budget_mb' require 'include_backward=True'")
    max_regs = _req_strict_int(args, "max_regs_per_thread", 128, min_val=1, max_val=255)
    max_halo_radius = _req_strict_int(args, "max_halo_radius", 0, min_val=0) if "max_halo_radius" in args else None
    emit_tensorlean = _req_strict_bool(args, "emit_tensorlean", False)
    return (
        target, input_spec, gpu_spec, dtype, eval_mode, max_regs, max_halo_radius,
        emit_tensorlean, include_backward, recompute_policy, memory_budget_mb,
    )


def _parse_verify_ptx_args(args: dict[str, Any]) -> dict[str, Any]:
    from .ptx_verify import _normalize_fp_dtype, is_ptx_file_path

    _reject_unknown_keys(
        args,
        {"ptx_source", "target", "arch", "max_dim", "dtype", "rtol", "atol", "tol_mode", "input_bound", "use_z3"},
        "proofline_verify_ptx",
    )
    has_ptx, has_target = "ptx_source" in args, "target" in args
    if has_ptx == has_target:
        raise ValueError("pass either 'ptx_source' or 'target', not both" if has_ptx else "one of 'ptx_source' or 'target' is required")
    ptx_text: str | None = None
    target_str: str | None = None
    if has_ptx:
        raw_ptx = args["ptx_source"]
        if not isinstance(raw_ptx, str) or not raw_ptx.strip():
            raise ValueError("'ptx_source' must be a non-empty string")
        s_ptx = raw_ptx.strip()
        if is_ptx_file_path(s_ptx):
            if "\x00" in s_ptx:
                raise ValueError(f"invalid PTX file path: {s_ptx!r}")
            if not os.path.isfile(s_ptx):
                raise ValueError(f"PTX file not found: {s_ptx!r}")
            try:
                with open(s_ptx, "r", encoding="utf-8") as fh:
                    ptx_text = fh.read()
            except (OSError, UnicodeError) as exc:
                raise ValueError(f"cannot read PTX file {s_ptx!r}: {exc}") from exc
        else:
            ptx_text = raw_ptx
    else:
        target_str = _req_nonempty_str(args, "target")
    arch = _opt_nonempty_str(args, "arch")
    max_dim = _req_strict_int(args, "max_dim", 131072, min_val=1)
    if "dtype" in args and ptx_text is not None:
        raise ValueError("'dtype' is only supported for Triton targets; PTX instructions encode operand types directly")
    dtype = _req_nonempty_str(args, "dtype", "bf16")
    _normalize_fp_dtype(dtype, "dtype")
    rtol = _req_strict_float(args, "rtol", 0.0, min_val=0.0) if "rtol" in args else None
    atol = _req_strict_float(args, "atol", 0.0, min_val=0.0) if "atol" in args else None
    tol_mode: str | None = None
    if "tol_mode" in args:
        raw_tm = args["tol_mode"]
        if not isinstance(raw_tm, str) or raw_tm not in ("allclose", "scaled", "equal"):
            raise ValueError(f"'tol_mode' must be one of 'allclose', 'scaled', 'equal', got {raw_tm!r}")
        tol_mode = raw_tm
    spec_tol: dict[str, Any] | None = (
        {k: v for k, v in (("mode", tol_mode), ("rtol", rtol), ("atol", atol)) if v is not None}
        if (rtol is not None or atol is not None or tol_mode is not None) else None
    )
    input_bound_f = _req_strict_float(args, "input_bound", 6.0, min_val=0.0, exclusive_min=True)
    use_z3 = _req_strict_bool(args, "use_z3", True)
    return {
        "ptx_source": ptx_text, "target": target_str, "arch": arch, "max_dim": max_dim,
        "dtype": dtype, "spec_tol": spec_tol, "input_bound": input_bound_f, "use_z3": use_z3,
    }


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _has_lone_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def handle_mcp_message(msg: Any) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP request dict and return the response dict (or None for notifications)."""
    if not isinstance(msg, dict):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
        }

    has_id = "id" in msg
    raw_id = msg.get("id")
    if has_id and raw_id is not None and (
        isinstance(raw_id, bool)
        or not isinstance(raw_id, (str, int))
        or (isinstance(raw_id, str) and _has_lone_surrogate(raw_id))
    ):
        return {
            "jsonrpc": "2.0",
            "id": None,
            "error": {"code": -32600, "message": "Invalid Request: invalid 'id'"},
        }
    req_id = raw_id if has_id else None

    if msg.get("jsonrpc") != "2.0":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'jsonrpc' must be '2.0'"},
        }

    method = msg.get("method")
    if not isinstance(method, str) or not method or _has_lone_surrogate(method):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: 'method' must be a non-empty string"},
        }

    is_notification = not has_id
    if method.startswith("notifications/") and (is_notification or req_id is None):
        return None

    if "params" in msg and not isinstance(msg["params"], dict):
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "Invalid params: expected JSON object"},
        }
    params: dict[str, Any] = msg.get("params") or {}

    if method == "initialize":
        if is_notification:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "proofline", "version": __version__},
            },
        }

    if method == "ping":
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tname = params.get("name")
        if not isinstance(tname, str) or not tname.strip():
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'name' must be a non-empty string"},
            }
        if "arguments" in params and not isinstance(params["arguments"], dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: 'arguments' must be an object"},
            }
        if tname not in {t["name"] for t in MCP_TOOLS}:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unknown tool: {tname}"},
            }
        targs: dict[str, Any] = params.get("arguments") or {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                res = _execute_tool(tname, targs)
            if is_notification:
                return None
            is_err = bool(isinstance(res, dict) and res.get("trace_error"))
            text = json.dumps(res, indent=2, ensure_ascii=False, default=str, allow_nan=False)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}],
                    "isError": is_err,
                },
            }
        except (Exception, SystemExit) as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            }

    if is_notification:
        return None

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_mcp_stdio() -> None:
    """Run the Proofline MCP server over stdin/stdout (supports both NDJSON and Content-Length framing)."""
    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer
    use_content_length = False

    def _send(obj: dict[str, Any]) -> None:
        try:
            raw = json.dumps(obj, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8")
        except UnicodeEncodeError:
            raw = json.dumps(obj, ensure_ascii=True, default=str, allow_nan=False).encode("ascii")
        if use_content_length:
            hdr = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
            stdout_buf.write(hdr + raw)
        else:
            stdout_buf.write(raw + b"\n")
        stdout_buf.flush()

    max_content_length = 32 * 1024 * 1024
    max_header_line_bytes = 64 * 1024

    while True:
        line = stdin_buf.readline(max_content_length + 1)
        if not line:
            break
        if len(line) > max_content_length:
            _send(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": f"Invalid Request: line exceeds maximum ({max_content_length} bytes); closing framing stream",
                    },
                }
            )
            break
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            if len(line) > max_header_line_bytes:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
                break
            try:
                length = int(stripped.split(b":", 1)[1].strip())
            except ValueError as exc:
                hdr_overflow = False
                while True:
                    h = stdin_buf.readline(max_header_line_bytes + 1)
                    if len(h) > max_header_line_bytes:
                        hdr_overflow = True
                        break
                    if not h or h in (b"\r\n", b"\n"):
                        break
                if hdr_overflow:
                    _send(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                            },
                        }
                    )
                    break
                _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
                continue
            # Drain remaining header lines until blank line
            hdr_overflow = False
            while True:
                h = stdin_buf.readline(max_header_line_bytes + 1)
                if len(h) > max_header_line_bytes:
                    hdr_overflow = True
                    break
                if not h or h in (b"\r\n", b"\n"):
                    break
            if hdr_overflow:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: header line exceeds maximum ({max_header_line_bytes} bytes); closing framing stream",
                        },
                    }
                )
                break
            if length < 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": f"Invalid Request: negative Content-Length ({length})"},
                    }
                )
                continue
            if length == 0:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error: empty Content-Length body"},
                    }
                )
                continue
            if length > max_content_length:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": f"Invalid Request: Content-Length ({length}) exceeds maximum ({max_content_length}); closing framing stream",
                        },
                    }
                )
                break
            try:
                body = stdin_buf.read(length)
            except (OverflowError, MemoryError, OSError) as exc:
                _send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": f"Invalid Request: failed reading body ({type(exc).__name__}: {exc})"},
                    }
                )
                continue
            if not body:
                break
        else:
            body = stripped
        def _parse_finite_json_float(tok: str) -> float:
            fv = float(tok)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite JSON float literal {tok!r} is not allowed")
            return fv

        try:
            msg = json.loads(
                body.decode("utf-8"),
                parse_constant=_reject_nonfinite_json,
                parse_float=_parse_finite_json_float,
            )
        except Exception as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}})
            continue
        try:
            resp = handle_mcp_message(msg)
        except (Exception, SystemExit) as exc:
            safe_id = msg.get("id") if isinstance(msg, dict) and isinstance(msg.get("id"), (str, int)) else None
            resp = {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32603, "message": f"Internal error: {type(exc).__name__}: {exc}"},
            }
        if resp is not None:
            _send(resp)
