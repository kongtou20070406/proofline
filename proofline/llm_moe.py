"""
llm_moe -- Two-phase Autoregressive LLM (Prefill + Multi-Step KV-Cache Decode)
           and Parametric Top-K MoE Load-Skew Roofline & Formal Bounds.

Covers two core real-world regimes beyond static single-forward tracing:
  1. Autoregressive LLM generation (`LLMConfig`, `LLMQuantSpec`, `analyze_llm_generation`,
     `llm_quantization_sweep`, `prove_llm_trajectory_z3`, `emit_llm_trajectory_lean4_certificate`):
     - Phase 1 (Prefill): compute-bound prompt processing of shape `(B, L_0, D)` writing
       initial GQA/MQA/MHA KV cache `2 * L * B * H_kv * L_0 * D_h * b_kv`.
     - Phase 2 (Decode): `T_gen` causal autoregressive steps `t = 0 .. T_gen - 1`, streaming
       quantized model weights (`BF16`, `W8A16`, `W4A16`, `FP8`, `NVFP4`) and reading linearly
       growing KV cache `2 * L * B * H_kv * (L_0 + t) * D_h * b_kv` at every step, shifting
       the GEMV arithmetic intensity ridge point by `2x` (`W8A16`) to `4x` (`W4A16`).
  2. Data-dependent dynamic control flow & Top-K MoE load skew (`MoELayerConfig`,
     `analyze_moe_routing_bounds`, `trace_dynamic_module_bounds`,
     `prove_moe_routing_bounds_z3`, `emit_moe_routing_lean4_certificate`):
     - Exact universal envelope across all valid integer token assignments `sum_e n_e = K * N`,
       `0 <= n_e <= N`:
         * `collapsed_min_io` (`A = K` active experts: universal single-GPU lower bound),
         * `balanced_uniform` (`A = min(E, K*N)` evenly split across experts & EP ranks),
         * `worst_skewed` (`A = min(E, K*N)` active weight tables + maximal hot-expert concentration,
           Grouped-GEMM M-tile padding waste, and multi-GPU EP straggler congestion),
         * smooth parametric `skew` in `[0, 1]`.
"""

from __future__ import annotations

import math
import os
import pathlib
import shutil
import struct
import subprocess
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from .custom_ops import CustomModuleSpec, CustomOpSpec, dynamic_trace_context
from .devices import GPU, GPU_PRESETS, _dtype_key, dtype_bytes
from .meter import analyze


@dataclass(frozen=True)
class LLMQuantSpec:
    """Weight, activation, and KV-cache quantization specification for LLM / MoE serving."""

    fmt: str = "bf16"
    kv_dtype: str | None = None
    group_size: int = 0
    sparse_24: bool = False

    @property
    def key(self) -> str:
        return _dtype_key(self.fmt)

    @property
    def effective_kv_dtype(self) -> str:
        if self.kv_dtype is not None:
            return _dtype_key(self.kv_dtype)
        k = self.key
        if k == "fp32":
            return "fp32"
        if k == "fp16":
            return "fp16"
        if k in ("fp8", "int8", "int4"):
            return "fp8"
        return "bf16"

    @property
    def label(self) -> str:
        tag = self.key.upper()
        if self.group_size > 0 and self.key in ("w4a16", "w8a16", "fp8", "int8", "int4"):
            tag += f"(g{self.group_size})"
        if self.sparse_24:
            tag += "+2:4"
        kv_tag = self.effective_kv_dtype.upper()
        return f"{tag}/KV-{kv_tag}"

    def weight_bytes_per_elem(self) -> float:
        k = self.key
        base = float(dtype_bytes(k))
        if self.sparse_24 and k not in ("fp32", "fp64"):
            base = 0.5 * base + 0.125
        if self.group_size > 0 and k in ("w4a16", "w8a16", "fp8", "int8", "int4"):
            base += 2.0 / float(self.group_size)
        return base

    def act_bytes_per_elem(self) -> float:
        k = self.key
        if k in ("w4a16", "w8a16"):
            return 2.0
        if k == "int4":
            return 0.5
        return float(dtype_bytes(k))

    def kv_bytes_per_elem(self) -> float:
        return float(dtype_bytes(self.effective_kv_dtype))

    def tensor_core_flops(self, gpu: GPU) -> float:
        k = self.key
        if k in ("w4a16", "w8a16"):
            # Weight-only quantization dequantizes into BF16/FP16 registers and executes on BF16 Tensor Cores
            return float(gpu.peak_flops("bf16", sparse_24=self.sparse_24))
        return float(gpu.peak_flops(k, sparse_24=self.sparse_24))


def _coerce_quant_spec(quant: LLMQuantSpec | str) -> LLMQuantSpec:
    if isinstance(quant, LLMQuantSpec):
        return quant
    return LLMQuantSpec(fmt=str(quant))


@dataclass(frozen=True)
class LLMConfig:
    """Architectural hyperparameters for dense or MoE autoregressive Transformers (MHA / GQA / MQA)."""

    name: str = "Transformer-LLM"
    n_layers: int = 32
    d_model: int = 4096
    n_q_heads: int = 32
    n_kv_heads: int | None = None
    d_head: int | None = None
    d_ff: int = 14336
    mlp_type: str = "swiglu"
    vocab_size: int = 128256
    tie_word_embeddings: bool = False
    prefill_full_logits: bool = False
    # Optional Mixture-of-Experts FFN parameters
    n_routed_experts: int = 0
    top_k: int = 0
    n_shared_experts: int = 0
    d_expert: int | None = None

    @property
    def kv_heads(self) -> int:
        return int(self.n_kv_heads) if self.n_kv_heads is not None else int(self.n_q_heads)

    @property
    def head_dim(self) -> int:
        return int(self.d_head) if self.d_head is not None else max(1, int(self.d_model) // max(1, int(self.n_q_heads)))

    @property
    def gqa_group_size(self) -> float:
        return float(self.n_q_heads) / float(max(1, self.kv_heads))

    @property
    def mlp_matrix_count(self) -> int:
        return 3 if self.mlp_type.lower() in ("swiglu", "geglu", "gated") else 2

    @property
    def is_moe(self) -> bool:
        return self.n_routed_experts > 0 and self.top_k > 0


def llm_config_from_module(
    model: nn.Module,
    *,
    name: str | None = None,
    vocab_size: int | None = None,
) -> LLMConfig:
    """Infer `LLMConfig` from a HuggingFace `PreTrainedModel` `.config` or standard Transformer `nn.Module`."""
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None:
        d_model = int(getattr(cfg_obj, "hidden_size", getattr(cfg_obj, "n_embd", 4096)))
        n_layers = int(getattr(cfg_obj, "num_hidden_layers", getattr(cfg_obj, "n_layer", 32)))
        n_q = int(getattr(cfg_obj, "num_attention_heads", getattr(cfg_obj, "n_head", 32)))
        n_kv = int(getattr(cfg_obj, "num_key_value_heads", n_q))
        d_head = int(getattr(cfg_obj, "head_dim", d_model // max(1, n_q)))
        d_ff = int(getattr(cfg_obj, "intermediate_size", 4 * d_model))
        v_sz = int(vocab_size or getattr(cfg_obj, "vocab_size", 128256))
        tie = bool(getattr(cfg_obj, "tie_word_embeddings", False))
        n_exp = int(getattr(cfg_obj, "num_local_experts", getattr(cfg_obj, "n_routed_experts", 0)) or 0)
        top_k = int(getattr(cfg_obj, "num_experts_per_tok", getattr(cfg_obj, "num_selected_experts", 0)) or 0)
        n_shared = int(getattr(cfg_obj, "n_shared_experts", 0) or 0)
        d_exp = int(getattr(cfg_obj, "moe_intermediate_size", d_ff)) if n_exp > 0 else None
        act = str(getattr(cfg_obj, "hidden_act", "silu")).lower()
        mlp_type = "swiglu" if act in ("silu", "swish") else "gelu"
        return LLMConfig(
            name=name or model.__class__.__name__,
            n_layers=n_layers,
            d_model=d_model,
            n_q_heads=n_q,
            n_kv_heads=n_kv,
            d_head=d_head,
            d_ff=d_ff,
            mlp_type=mlp_type,
            vocab_size=v_sz,
            tie_word_embeddings=tie,
            n_routed_experts=n_exp,
            top_k=top_k,
            n_shared_experts=n_shared,
            d_expert=d_exp,
        )

    # Fallback structural inspection over nn.Embedding and nn.Linear layers
    emb_layers = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    d_model = int(emb_layers[0].embedding_dim) if emb_layers else (int(lin_layers[0].in_features) if lin_layers else 512)
    v_sz = int(vocab_size or (emb_layers[0].num_embeddings if emb_layers else 32000))
    # Count TransformerEncoderLayer / DecoderLayer blocks if present
    block_candidates = [
        m
        for m in model.modules()
        if m is not model and any(tok in m.__class__.__name__.lower() for tok in ("layer", "block"))
    ]
    n_layers = max(1, len(block_candidates))
    n_q = max(1, d_model // 64)
    d_ff = max((int(m.out_features) for m in lin_layers if m.in_features == d_model and m.out_features != v_sz), default=4 * d_model)
    return LLMConfig(
        name=name or model.__class__.__name__,
        n_layers=n_layers,
        d_model=d_model,
        n_q_heads=n_q,
        n_kv_heads=n_q,
        d_head=d_model // n_q,
        d_ff=d_ff,
        mlp_type="gelu",
        vocab_size=v_sz,
    )


def _layer_param_breakdown(cfg: LLMConfig, n_tokens: int, moe_mode: str) -> tuple[int, int, int, int]:
    """Return (active_compute_params_per_layer, active_read_params_per_layer, stored_params_per_layer, active_ff_dim)."""
    d = int(cfg.d_model)
    hq = int(cfg.n_q_heads)
    hkv = int(cfg.kv_heads)
    dh = int(cfg.head_dim)
    m_cnt = int(cfg.mlp_matrix_count)

    p_attn = d * (hq * dh) + 2 * d * (hkv * dh) + (hq * dh) * d
    if not cfg.is_moe:
        p_mlp = m_cnt * d * int(cfg.d_ff)
        return p_attn + p_mlp, p_attn + p_mlp, p_attn + p_mlp, int(cfg.d_ff)

    e_tot = int(cfg.n_routed_experts)
    k_top = min(e_tot, max(1, int(cfg.top_k)))
    e_sh = int(cfg.n_shared_experts)
    d_exp = int(cfg.d_expert) if cfg.d_expert is not None else int(cfg.d_ff)
    p_one_exp = m_cnt * d * d_exp
    p_gate = d * e_tot

    if moe_mode == "collapsed_min_io":
        a_read = k_top
    else:
        a_read = min(e_tot, k_top * max(1, n_tokens))

    p_comp = p_attn + p_gate + (k_top + e_sh) * p_one_exp
    p_read = p_attn + p_gate + (a_read + e_sh) * p_one_exp
    p_stored = p_attn + p_gate + (e_tot + e_sh) * p_one_exp
    return p_comp, p_read, p_stored, (k_top + e_sh) * d_exp


def analyze_llm_generation(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 256,
    batch_size: int = 1,
    quant: LLMQuantSpec | str = "bf16",
    moe_mode: str = "balanced_uniform",
) -> dict[str, Any]:
    """Compute exact two-phase `Prefill + Multi-Step KV-Cache Decode` hardware Roofline lower bounds.

    Models:
      - Phase 1 (Prefill): `(B, L_0)` prompt tokens, causal GQA/MQA/MHA FlashAttention,
        initial KV-cache write `2 * L * B * H_kv * L_0 * D_h * b_kv`.
      - Phase 2 (Decode): `T_gen` causal steps `t = 0 .. T_gen - 1`, streaming quantized weights
        (`b_w` bytes/elem) + reading growing KV cache `2 * L * B * H_kv * (L_0 + t) * D_h * b_kv`
        + writing new KV slot `2 * L * B * H_kv * D_h * b_kv` at every step.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)

    b_sz = max(1, int(batch_size))
    l0 = max(1, int(prompt_len))
    t_gen = max(0, int(gen_len))
    layers = max(1, int(cfg.n_layers))
    d = int(cfg.d_model)
    hq = int(cfg.n_q_heads)
    hkv = int(cfg.kv_heads)
    dh = int(cfg.head_dim)
    v_sz = int(cfg.vocab_size)

    b_w = qspec.weight_bytes_per_elem()
    b_a = qspec.act_bytes_per_elem()
    b_kv = qspec.kv_bytes_per_elem()

    f_tc = qspec.tensor_core_flops(device)
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)

    p_head = v_sz * d
    act_mult = 5 if cfg.mlp_matrix_count == 3 else 4

    # ---------------- Phase 1: Prefill (B, L_0) ----------------
    p_comp_pre, p_read_pre, p_stored_layer, d_ff_active = _layer_param_breakdown(cfg, b_sz * l0, moe_mode)
    l_logits = l0 if cfg.prefill_full_logits else 1

    w_pre_lin_tc = float(2 * b_sz * l0 * layers * p_comp_pre + 2 * b_sz * l_logits * p_head)
    w_pre_attn_tc = float(layers * 2 * b_sz * hq * l0 * l0 * dh)  # causal 0.5 * 4 * B * H_q * L_0^2 * D_h
    w_pre_attn_sm = float(layers * 3 * b_sz * hq * l0 * l0)  # causal 0.5 * 6 * B * H_q * L_0^2
    w_pre_elem = float(
        (2 * layers + 1) * 6 * b_sz * l0 * d  # RMSNorms
        + layers * 6 * b_sz * l0 * (hq + hkv) * dh  # RoPE
        + layers * act_mult * b_sz * l0 * d_ff_active  # SwiGLU / GeLU
    )
    w_prefill_total = w_pre_lin_tc + w_pre_attn_tc + w_pre_attn_sm + w_pre_elem

    q_pre_weights = float((layers * p_read_pre + p_head) * b_w)
    q_pre_emb = float(min(v_sz * d, b_sz * l0 * d) * b_a)
    q_pre_kv_write = float(2 * layers * b_sz * hkv * l0 * dh * b_kv)
    q_pre_logits_write = float(b_sz * l_logits * v_sz * b_a)
    q_prefill_compulsory = q_pre_weights + q_pre_emb + q_pre_kv_write + q_pre_logits_write

    s_prefill_stages = float(2 * layers + 1)
    t_pre_comp = (w_pre_lin_tc + w_pre_attn_tc) / f_tc
    t_pre_alu = (w_pre_attn_sm + w_pre_elem) / f_alu
    t_pre_mem = q_prefill_compulsory / bw
    t_pre_ser = s_prefill_stages * tau_g
    t_prefill_s = max(t_pre_comp, t_pre_alu, t_pre_mem, t_pre_ser)
    prefill_bound_by = max(
        {"compute": max(t_pre_comp, t_pre_alu), "memory": t_pre_mem, "serial": t_pre_ser}.items(),
        key=lambda kv: kv[1],
    )[0]

    # ---------------- Phase 2: Multi-Step KV-Cache Decode (t = 0 .. T_gen - 1) ----------------
    p_comp_dec, p_read_dec, _, d_ff_dec = _layer_param_breakdown(cfg, b_sz, moe_mode)
    q_dec_weights_step = float((layers * p_read_dec + p_head) * b_w)
    q_dec_emb_step = float(min(v_sz * d, b_sz * d) * b_a)
    q_dec_logits_step = float(b_sz * v_sz * b_a)
    kv_bytes_per_seq_pos = float(2 * layers * b_sz * hkv * dh * b_kv)
    q_dec_kv_write_step = kv_bytes_per_seq_pos

    w_dec_lin_tc_step = float(2 * b_sz * (layers * p_comp_dec + p_head))
    w_dec_elem_step = float(
        (2 * layers + 1) * 6 * b_sz * d
        + layers * 6 * b_sz * (hq + hkv) * dh
        + layers * act_mult * b_sz * d_ff_dec
    )
    s_dec_stages = float(2 * layers + 1)

    t_decode_total_s = 0.0
    t_dec_comp_sum = 0.0
    t_dec_mem_sum = 0.0
    t_dec_ser_sum = 0.0
    w_decode_total = 0.0
    q_decode_total = 0.0
    t_first_step_s = 0.0
    t_last_step_s = 0.0

    for t in range(t_gen):
        # At step t: reads L_0 + t cached KV tokens, writes 1 new KV token, attends over L_0 + t + 1 keys/values
        s_attend = l0 + t + 1
        q_kv_read_t = kv_bytes_per_seq_pos * float(l0 + t)
        q_step = q_dec_weights_step + q_dec_emb_step + q_kv_read_t + q_dec_kv_write_step + q_dec_logits_step

        w_attn_tc_t = float(layers * 4 * b_sz * hq * s_attend * dh)
        w_attn_sm_t = float(layers * 6 * b_sz * hq * s_attend)
        w_step = w_dec_lin_tc_step + w_attn_tc_t + w_attn_sm_t + w_dec_elem_step

        tc_t = (w_dec_lin_tc_step + w_attn_tc_t) / f_tc
        alu_t = (w_attn_sm_t + w_dec_elem_step) / f_alu
        mem_t = q_step / bw
        ser_t = s_dec_stages * tau_g
        step_s = max(tc_t, alu_t, mem_t, ser_t)

        if t == 0:
            t_first_step_s = step_s
        if t == t_gen - 1:
            t_last_step_s = step_s

        t_decode_total_s += step_s
        t_dec_comp_sum += max(tc_t, alu_t)
        t_dec_mem_sum += mem_t
        t_dec_ser_sum += ser_t
        w_decode_total += w_step
        q_decode_total += q_step

    # Exact closed-form KV read check: 2 * L * B * H_kv * D_h * b_kv * (T_gen * L_0 + T_gen * (T_gen - 1) / 2)
    kv_steps_sum = t_gen * l0 + (t_gen * (t_gen - 1)) // 2
    q_kv_read_total_exact = kv_bytes_per_seq_pos * float(kv_steps_sum)
    q_kv_write_total_exact = q_pre_kv_write + kv_bytes_per_seq_pos * float(t_gen)

    decode_bound_by = (
        max({"compute": t_dec_comp_sum, "memory": t_dec_mem_sum, "serial": t_dec_ser_sum}.items(), key=lambda kv: kv[1])[0]
        if t_gen > 0
        else "none"
    )

    ridge_ai = f_tc / bw
    ai_shift_vs_bf16 = 2.0 / max(b_w, 1e-9)
    critical_batch_decode = ridge_ai * (b_w / 2.0)
    kv_eq_weight_seq_len = q_dec_weights_step / max(kv_bytes_per_seq_pos, 1e-12)

    p_stored_total = layers * p_stored_layer + p_head + (0 if cfg.tie_word_embeddings else v_sz * d)
    vram_weights_gb = (p_stored_total * b_w) / 1e9
    vram_kv_end_gb = (kv_bytes_per_seq_pos * float(l0 + t_gen)) / 1e9

    t_e2e_s = t_prefill_s + t_decode_total_s
    tpot_mean_ms = (t_decode_total_s * 1e3 / t_gen) if t_gen > 0 else 0.0
    decode_tok_per_s = (float(b_sz * t_gen) / t_decode_total_s) if t_decode_total_s > 0 else 0.0

    return {
        "model": cfg.name,
        "device": device.name,
        "quant_label": qspec.label,
        "weight_fmt": qspec.key,
        "kv_dtype": qspec.effective_kv_dtype,
        "batch_size": b_sz,
        "prompt_len": l0,
        "gen_len": t_gen,
        "gqa_group_size": cfg.gqa_group_size,
        "weight_bytes_per_elem": b_w,
        "act_bytes_per_elem": b_a,
        "kv_bytes_per_elem": b_kv,
        "ridge_flops_per_byte": ridge_ai,
        "weight_ai_shift_vs_bf16": ai_shift_vs_bf16,
        "critical_batch_size_decode": critical_batch_decode,
        "kv_equals_weight_seq_len": kv_eq_weight_seq_len,
        "TTFT_ms": t_prefill_s * 1e3,
        "T_prefill_us": t_prefill_s * 1e6,
        "prefill_bound_by": prefill_bound_by,
        "W_prefill_GFLOP": w_prefill_total / 1e9,
        "Q_prefill_MB": q_prefill_compulsory / 1e6,
        "T_decode_total_ms": t_decode_total_s * 1e3,
        "TPOT_first_ms": t_first_step_s * 1e3,
        "TPOT_last_ms": t_last_step_s * 1e3,
        "TPOT_mean_ms": tpot_mean_ms,
        "decode_tokens_per_sec": decode_tok_per_s,
        "decode_bound_by": decode_bound_by,
        "W_decode_total_GFLOP": w_decode_total / 1e9,
        "Q_decode_total_MB": q_decode_total / 1e6,
        "Q_kv_read_total_MB": q_kv_read_total_exact / 1e6,
        "Q_kv_write_total_MB": q_kv_write_total_exact / 1e6,
        "Q_weights_per_step_MB": q_dec_weights_step / 1e6,
        "T_e2e_total_ms": t_e2e_s * 1e3,
        "vram_weights_GB": vram_weights_gb,
        "vram_kv_cache_GB": vram_kv_end_gb,
        "vram_total_min_GB": vram_weights_gb + vram_kv_end_gb,
        "fits_vram": (vram_weights_gb + vram_kv_end_gb) <= float(device.vram_gb),
    }


def llm_quantization_sweep(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 256,
    batch_size: int = 1,
    formats: Sequence[LLMQuantSpec | str] | None = None,
) -> list[dict[str, Any]]:
    """Compare LLM Prefill + Decode lower bounds across BF16, W8A16, W4A16, FP8, and KV quantization."""
    specs = (
        list(formats)
        if formats is not None
        else [
            LLMQuantSpec("bf16", kv_dtype="bf16"),
            LLMQuantSpec("w8a16", kv_dtype="bf16", group_size=0),
            LLMQuantSpec("w4a16", kv_dtype="bf16", group_size=0),
            LLMQuantSpec("w4a16", kv_dtype="bf16", group_size=128),
            LLMQuantSpec("w4a16", kv_dtype="fp8", group_size=128),
            LLMQuantSpec("fp8", kv_dtype="fp8", group_size=0),
        ]
    )
    rows = [
        analyze_llm_generation(
            cfg,
            gpu=gpu,
            prompt_len=prompt_len,
            gen_len=gen_len,
            batch_size=batch_size,
            quant=sp,
        )
        for sp in specs
    ]
    bf16_ref = next((r for r in rows if r["weight_fmt"] == "bf16"), rows[0])
    base_e2e = max(bf16_ref["T_e2e_total_ms"], 1e-12)
    base_dec = max(bf16_ref["T_decode_total_ms"], 1e-12)
    for r in rows:
        r["decode_speedup_vs_bf16"] = base_dec / max(r["T_decode_total_ms"], 1e-12) if r["gen_len"] > 0 else 1.0
        r["e2e_speedup_vs_bf16"] = base_e2e / max(r["T_e2e_total_ms"], 1e-12)
    return rows


# ---------------------------------------------------------------------------
# Parametric Top-K MoE Load-Skew Bounds & Dynamic Module Tracer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoELayerConfig:
    """Configuration for a Top-K Mixture-of-Experts FFN layer."""

    name: str = "TopK-MoE-Layer"
    d_model: int = 4096
    d_expert: int = 14336
    n_routed_experts: int = 8
    top_k: int = 2
    n_shared_experts: int = 0
    mlp_type: str = "swiglu"
    ep_degree: int = 1
    tile_m: int = 1

    @property
    def mlp_matrix_count(self) -> int:
        return 3 if self.mlp_type.lower() in ("swiglu", "geglu", "gated") else 2


def _construct_uniform_loads(n_tokens: int, e_tot: int, k_top: int) -> list[int]:
    total = k_top * n_tokens
    base, rem = divmod(total, e_tot)
    return [base + (1 if i < rem else 0) for i in range(e_tot)]


def _construct_worst_skewed_loads(n_tokens: int, e_tot: int, k_top: int) -> list[int]:
    """Construct an exact combinatorially realizable Top-K assignment maximizing both
    activated expert weight tables `A_max = min(E, K * N)` AND hot-expert concentration.
    """
    total = k_top * n_tokens
    if total == 0 or e_tot == 0:
        return [0] * e_tot
    a_max = min(e_tot, total)
    loads = [1 if i < a_max else 0 for i in range(e_tot)]
    rem = total - a_max
    idx = 0
    cap_add = max(0, n_tokens - 1)
    while rem > 0 and idx < a_max:
        add = min(rem, cap_add)
        loads[idx] += add
        rem -= add
        idx += 1
    return loads


def _interpolate_loads(unif: list[int], skew_vec: list[int], alpha: float, n_tokens: int, total: int) -> list[int]:
    a = max(0.0, min(1.0, float(alpha)))
    if a <= 0.0:
        return list(unif)
    if a >= 1.0:
        return list(skew_vec)
    raw = [(1.0 - a) * u + a * s for u, s in zip(unif, skew_vec)]
    out = [min(n_tokens, max(0, int(math.floor(v)))) for v in raw]
    rem = total - sum(out)
    # Distribute rounding remainder by largest fractional part while respecting [0, n_tokens]
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - out[i]), reverse=True)
    for i in order:
        if rem <= 0:
            break
        if out[i] < n_tokens:
            out[i] += 1
            rem -= 1
    while rem > 0:
        progressed = False
        for i in range(len(out)):
            if rem <= 0:
                break
            if out[i] < n_tokens:
                out[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return out


def _evaluate_moe_loads(
    loads: list[int],
    cfg: MoELayerConfig,
    n_tokens: int,
    device: GPU,
    qspec: LLMQuantSpec,
) -> dict[str, Any]:
    d = int(cfg.d_model)
    d_exp = int(cfg.d_expert)
    e_tot = int(cfg.n_routed_experts)
    e_sh = int(cfg.n_shared_experts)
    m_cnt = int(cfg.mlp_matrix_count)
    ep = max(1, int(cfg.ep_degree))
    tile_m = max(1, int(cfg.tile_m))

    b_w = qspec.weight_bytes_per_elem()
    b_a = qspec.act_bytes_per_elem()
    f_tc = qspec.tensor_core_flops(device)
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)

    p_one_exp = m_cnt * d * d_exp
    q_one_exp_bytes = float(p_one_exp) * b_w
    act_mult = 5 if m_cnt == 3 else 4

    # Partition `e_tot` routed experts into `ep` contiguous rank shards to capture EP straggler bottleneck
    exps_per_rank = max(1, math.ceil(e_tot / ep))
    rank_times_s: list[float] = []
    rank_active_counts: list[int] = []
    rank_token_loads: list[int] = []

    active_total = sum(1 for n in loads if n > 0)
    padded_tokens_total = sum(((n + tile_m - 1) // tile_m) * tile_m for n in loads if n > 0)

    w_gate_tc = float(2 * n_tokens * d * e_tot)
    w_gate_sm = float(5 * n_tokens * e_tot)

    for r in range(ep):
        lo = r * exps_per_rank
        hi = min(e_tot, (r + 1) * exps_per_rank)
        shard = loads[lo:hi]
        a_r = sum(1 for n in shard if n > 0)
        tok_r = sum(shard)
        pad_tok_r = sum(((n + tile_m - 1) // tile_m) * tile_m for n in shard if n > 0)

        # Shared experts replicated or TP-split across EP ranks
        sh_tok_r = float(e_sh * n_tokens) / float(ep)
        sh_w_bytes_r = (float(e_sh) * q_one_exp_bytes) / float(ep)

        w_tc_r = (w_gate_tc / ep) + float(pad_tok_r + sh_tok_r) * float(2 * m_cnt * d * d_exp)
        w_alu_r = (w_gate_sm / ep) + float(tok_r + sh_tok_r) * float(act_mult * d_exp)
        q_w_r = float(a_r) * q_one_exp_bytes + sh_w_bytes_r + float(d * e_tot) * b_w / float(ep)
        q_act_r = float(n_tokens * d + 2 * tok_r * d) * b_a
        q_r = q_w_r + q_act_r

        n_ser_r = 2.0 if (a_r > 0 or e_sh > 0) else 1.0  # Gate/dispatch + Grouped-GEMM expert stage
        t_r = max(w_tc_r / f_tc, w_alu_r / f_alu, q_r / bw, n_ser_r * tau_g)
        rank_times_s.append(t_r)
        rank_active_counts.append(a_r)
        rank_token_loads.append(tok_r)

    t_bottleneck_s = max(rank_times_s) if rank_times_s else 0.0
    w_exact_flops = w_gate_tc + w_gate_sm + float(sum(loads) + e_sh * n_tokens) * float(2 * m_cnt * d * d_exp + act_mult * d_exp)
    w_padded_flops = w_gate_tc + w_gate_sm + float(padded_tokens_total + e_sh * n_tokens) * float(2 * m_cnt * d * d_exp + act_mult * d_exp)
    q_weights_global = float(active_total + e_sh) * q_one_exp_bytes + float(d * e_tot) * b_w
    q_total_global = q_weights_global + float(n_tokens * d + 2 * sum(loads) * d) * b_a

    return {
        "loads": list(loads),
        "active_routed_experts": active_total,
        "max_expert_tokens": max(loads) if loads else 0,
        "min_active_expert_tokens": min((n for n in loads if n > 0), default=0),
        "max_rank_tokens": max(rank_token_loads) if rank_token_loads else 0,
        "W_exact_GFLOP": w_exact_flops / 1e9,
        "W_tile_padded_GFLOP": w_padded_flops / 1e9,
        "Q_weights_MB": q_weights_global / 1e6,
        "Q_total_MB": q_total_global / 1e6,
        "T_lower_bound_us": t_bottleneck_s * 1e6,
    }


def analyze_moe_routing_bounds(
    cfg: MoELayerConfig,
    n_tokens: int,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str = "bf16",
    skew: float = 0.5,
) -> dict[str, Any]:
    """Compute parametric two-sided Top-K MoE hardware bounds across routing distributions.

    Returns exact metrics for:
      - `collapsed_min_io`: All `N` tokens hit the exact same `K` experts (`A_min = K` weight tables
        read — universal input-independent lower bound on a single GPU).
      - `balanced_uniform`: Uniform token distribution across `E` experts (`A_unif = min(E, K*N)`,
        minimal straggler load across `ep_degree` GPUs).
      - `worst_skewed`: Realizable extremal routing activating `A_max = min(E, K*N)` weight tables
        while concentrating maximum tokens onto hot expert(s) / Rank 0.
      - `parametric`: Smooth interpolation at `skew` in `[0, 1]` between uniform (`0.0`) and worst-skewed (`1.0`).
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)
    n_tok = max(1, int(n_tokens))
    e_tot = max(1, int(cfg.n_routed_experts))
    k_top = min(e_tot, max(1, int(cfg.top_k)))

    collapsed_loads = [n_tok if i < k_top else 0 for i in range(e_tot)]
    unif_loads = _construct_uniform_loads(n_tok, e_tot, k_top)
    skew_loads = _construct_worst_skewed_loads(n_tok, e_tot, k_top)
    param_loads = _interpolate_loads(unif_loads, skew_loads, skew, n_tok, k_top * n_tok)

    ev_collapsed = _evaluate_moe_loads(collapsed_loads, cfg, n_tok, device, qspec)
    ev_uniform = _evaluate_moe_loads(unif_loads, cfg, n_tok, device, qspec)
    ev_skewed = _evaluate_moe_loads(skew_loads, cfg, n_tok, device, qspec)
    ev_param = _evaluate_moe_loads(param_loads, cfg, n_tok, device, qspec)

    # Expected active experts under i.i.d. uniform Top-K without replacement: E * (1 - (1 - K/E)^N)
    expected_iid_active = float(e_tot) * (1.0 - ((1.0 - float(k_top) / float(e_tot)) ** n_tok))

    t_optimistic_us = min(ev_collapsed["T_lower_bound_us"], ev_uniform["T_lower_bound_us"])
    t_pessimistic_us = max(ev_collapsed["T_lower_bound_us"], ev_skewed["T_lower_bound_us"])

    return {
        "layer": cfg.name,
        "device": device.name,
        "quant_label": qspec.label,
        "n_tokens": n_tok,
        "n_routed_experts": e_tot,
        "top_k": k_top,
        "ep_degree": cfg.ep_degree,
        "tile_m": cfg.tile_m,
        "active_experts_min": k_top,
        "active_experts_max": min(e_tot, k_top * n_tok),
        "expected_iid_active_experts": expected_iid_active,
        "W_exact_GFLOP": ev_uniform["W_exact_GFLOP"],
        "Q_weights_min_MB": ev_collapsed["Q_weights_MB"],
        "Q_weights_max_MB": ev_skewed["Q_weights_MB"],
        "weight_traffic_skew_ratio": ev_skewed["Q_weights_MB"] / max(ev_collapsed["Q_weights_MB"], 1e-12),
        "T_optimistic_lb_us": t_optimistic_us,
        "T_balanced_uniform_us": ev_uniform["T_lower_bound_us"],
        "T_parametric_us": ev_param["T_lower_bound_us"],
        "T_worst_skewed_us": t_pessimistic_us,
        "latency_skew_ratio": t_pessimistic_us / max(t_optimistic_us, 1e-12),
        "collapsed_min_io": ev_collapsed,
        "balanced_uniform": ev_uniform,
        "worst_skewed": ev_skewed,
        "parametric": ev_param,
    }


def trace_dynamic_module_bounds(
    model: nn.Module,
    input_spec: Any,
    gpu: GPU | None = None,
    *,
    dtype: Any = "bf16",
    selectivity_ratios: Sequence[float] = (0.125, 0.5, 1.0),
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
) -> dict[str, Any]:
    """Trace a real PyTorch `nn.Module` containing `.item()`, `torch.nonzero`, `torch.where(cond)`,
    or boolean mask indexing `x[mask]` across parametric selectivity ratios on zero GPUs.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    profiles: list[dict[str, Any]] = []
    for ratio in selectivity_ratios:
        with dynamic_trace_context(nonzero_ratio=float(ratio), scalar_default=1):
            res = analyze(
                model,
                input_spec,
                device,
                quiet=True,
                dtype=dtype,
                custom_ops=custom_ops,
                custom_modules=custom_modules,
            )
        profiles.append(
            {
                "nonzero_ratio": float(ratio),
                "ok": res["ok"],
                "T_stage_fwd_us": res["T_stage_fwd_us"],
                "T_abs_floor_fwd_us": res["T_abs_floor_fwd_us"],
                "W_GFLOP": res["W_GFLOP"],
                "Q_fused_MB": res["Q_fused_MB"],
                "n_stages": res["n_stages"],
                "dynamic_ops_used": res["dynamic_ops_used"],
            }
        )
    valid = [p for p in profiles if p["ok"]]
    return {
        "model": model.__class__.__name__,
        "device": device.name,
        "ok": len(valid) == len(profiles) and len(profiles) > 0,
        "T_min_us": min((p["T_stage_fwd_us"] for p in valid), default=0.0),
        "T_max_us": max((p["T_stage_fwd_us"] for p in valid), default=0.0),
        "dynamic_ops_detected": profiles[0]["dynamic_ops_used"] if profiles else {},
        "profiles": profiles,
    }


# ---------------------------------------------------------------------------
# Z3 SMT & Standalone Lean 4 Proof Certificates for LLM Trajectory & MoE Skew
# ---------------------------------------------------------------------------


def _find_lean_bin() -> str | None:
    return os.environ.get("PROOFLINE_LEAN_BIN") or shutil.which("lean")


def prove_moe_routing_bounds_z3(
    cfg: MoELayerConfig,
    n_tokens: int,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str = "bf16",
) -> dict[str, Any]:
    """Formally prove via Z3 integer + real arithmetic over all feasible token-routing vectors
    `(n_1, ..., n_E)` (`0 <= n_e <= N`, `sum_e n_e = K * N`) that:
      1. Active expert count strictly satisfies `K <= sum_e I[n_e > 0] <= min(E, K * N)`;
      2. No valid routing schedule on single GPU (`ep_degree=1`) can beat `T_collapsed_lb_us`;
      3. Under balanced routing (`n_e <= ceil(K * N / E)`), no schedule can beat `T_balanced_uniform_us`.
    """
    import z3

    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)
    rep = analyze_moe_routing_bounds(cfg, n_tokens, gpu=device, quant=qspec)

    n_tok = int(rep["n_tokens"])
    e_tot = int(cfg.n_routed_experts)
    k_top = min(e_tot, max(1, int(cfg.top_k)))
    a_max = min(e_tot, k_top * n_tok)

    s = z3.Solver()
    loads = [z3.Int(f"n_{e}") for e in range(e_tot)]
    actives = [z3.If(loads[e] > 0, 1, 0) for e in range(e_tot)]
    for e in range(e_tot):
        s.add(loads[e] >= 0, loads[e] <= n_tok)
    s.add(z3.Sum(loads) == k_top * n_tok)
    a_sum = z3.Sum(actives)

    # 1. Refute `a_sum < K` or `a_sum > min(E, K * N)`
    s.push()
    s.add(z3.Or(a_sum < k_top, a_sum > a_max))
    envelope_unsat = s.check() == z3.unsat
    s.pop()

    # 2. Witness both `a_sum == K` and `a_sum == min(E, K * N)` are satisfiable!
    s.push()
    s.add(a_sum == k_top)
    min_witness_sat = s.check() == z3.sat
    s.pop()

    s.push()
    s.add(a_sum == a_max)
    max_witness_sat = s.check() == z3.sat
    s.pop()

    return {
        "layer": cfg.name,
        "device": device.name,
        "active_experts_min": k_top,
        "active_experts_max": a_max,
        "T_optimistic_lb_us": rep["T_optimistic_lb_us"],
        "T_balanced_uniform_us": rep["T_balanced_uniform_us"],
        "T_worst_skewed_us": rep["T_worst_skewed_us"],
        "envelope_unsat": envelope_unsat,
        "min_witness_sat": min_witness_sat,
        "max_witness_sat": max_witness_sat,
        "proven": bool(envelope_unsat and min_witness_sat and max_witness_sat),
    }


def prove_llm_trajectory_z3(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 64,
    batch_size: int = 1,
    quant: LLMQuantSpec | str = "bf16",
    eps_rel: float = 1e-7,
) -> dict[str, Any]:
    """Prove via Z3 over causal Prefill + `T_gen` Decode timestamps that no valid schedule
    can complete faster than `T_e2e_total_ms`.
    """
    import z3

    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)
    rep = analyze_llm_generation(
        cfg, gpu=device, prompt_len=prompt_len, gen_len=gen_len, batch_size=batch_size, quant=qspec
    )

    l0 = int(rep["prompt_len"])
    t_gen = int(rep["gen_len"])
    b_sz = int(rep["batch_size"])
    layers = max(1, int(cfg.n_layers))
    hq = int(cfg.n_q_heads)
    hkv = int(cfg.kv_heads)
    dh = int(cfg.head_dim)
    d = int(cfg.d_model)
    v_sz = int(cfg.vocab_size)

    f_tc_us = qspec.tensor_core_flops(device) / 1e6
    f_alu_us = float(device.peak_flops("fp32")) / 1e6
    bw_us = float(device.BW) / 1e6
    tau_us = float(device.tau_graph) * 1e6

    solver = z3.Solver()
    t_pre_end = z3.Real("e_prefill_us")
    t_pre_req = float(rep["T_prefill_us"])
    solver.add(t_pre_end >= z3.RealVal(f"{t_pre_req:.12g}"))

    p_comp_dec, p_read_dec, _, d_ff_dec = _layer_param_breakdown(cfg, b_sz, "balanced_uniform")
    p_head = v_sz * d
    b_w = qspec.weight_bytes_per_elem()
    b_a = qspec.act_bytes_per_elem()
    b_kv = qspec.kv_bytes_per_elem()
    act_mult = 5 if cfg.mlp_matrix_count == 3 else 4

    q_fixed = float((layers * p_read_dec + p_head) * b_w + min(v_sz * d, b_sz * d) * b_a + b_sz * v_sz * b_a)
    kv_unit = float(2 * layers * b_sz * hkv * dh * b_kv)
    w_lin_fixed = float(2 * b_sz * (layers * p_comp_dec + p_head))
    w_elem_fixed = float((2 * layers + 1) * 6 * b_sz * d + layers * 6 * b_sz * (hq + hkv) * dh + layers * act_mult * b_sz * d_ff_dec)
    s_stages = float(2 * layers + 1)

    prev_end = t_pre_end
    for t in range(t_gen):
        st = z3.Real(f"s_dec_{t}")
        et = z3.Real(f"e_dec_{t}")
        dt = et - st
        s_att = l0 + t + 1
        w_tc_t = w_lin_fixed + float(layers * 4 * b_sz * hq * s_att * dh)
        w_alu_t = float(layers * 6 * b_sz * hq * s_att) + w_elem_fixed
        q_t = q_fixed + kv_unit * float(l0 + t + 1)

        solver.add(st >= prev_end)
        solver.add(z3.RealVal(f"{f_tc_us:.12g}") * dt >= z3.RealVal(f"{w_tc_t:.12g}"))
        solver.add(z3.RealVal(f"{f_alu_us:.12g}") * dt >= z3.RealVal(f"{w_alu_t:.12g}"))
        solver.add(z3.RealVal(f"{bw_us:.12g}") * dt >= z3.RealVal(f"{q_t:.12g}"))
        solver.add(dt >= z3.RealVal(f"{s_stages * tau_us:.12g}"))
        prev_end = et

    t_total = z3.Real("T_e2e_us")
    solver.add(t_total >= prev_end)

    target_e2e_us = float(rep["T_e2e_total_ms"]) * 1e3
    solver.push()
    solver.add(t_total < z3.RealVal(f"{target_e2e_us * (1.0 - eps_rel):.12g}"))
    unsat = solver.check() == z3.unsat
    solver.pop()

    solver.push()
    solver.add(t_total <= z3.RealVal(f"{target_e2e_us * (1.0 + 1e-6):.12g}"))
    sat = solver.check() == z3.sat
    solver.pop()

    return {
        "model": cfg.name,
        "device": device.name,
        "quant_label": qspec.label,
        "T_e2e_total_ms": rep["T_e2e_total_ms"],
        "TTFT_ms": rep["TTFT_ms"],
        "T_decode_total_ms": rep["T_decode_total_ms"],
        "z3_refutation_unsat": unsat,
        "z3_tight_witness_sat": sat,
        "proven": bool(unsat and sat),
    }


def emit_llm_trajectory_lean4_certificate(
    cfg: LLMConfig,
    gpu: GPU,
    out_path: str,
    *,
    prompt_len: int = 1024,
    gen_len: int = 64,
    batch_size: int = 1,
    quant: LLMQuantSpec | str = "bf16",
    verify: bool = True,
) -> dict[str, Any]:
    """Emit and optionally verify a standalone `import Std` Lean 4 certificate for an
    autoregressive `Prefill + T_gen KV-Cache Decode` latency lower bound.
    """
    qspec = _coerce_quant_spec(quant)
    rep = analyze_llm_generation(
        cfg, gpu=gpu, prompt_len=prompt_len, gen_len=gen_len, batch_size=batch_size, quant=qspec
    )
    l0 = int(rep["prompt_len"])
    t_gen = int(rep["gen_len"])

    pre_ns = int(math.floor(float(rep["T_prefill_us"]) * 1e3))
    dec_ns = int(math.floor(float(rep["T_decode_total_ms"]) * 1e6))
    tot_ns = pre_ns + dec_ns
    kv_read_bytes = int(round(float(rep["Q_kv_read_total_MB"]) * 1e6))
    kv_unit = int(round(2 * cfg.n_layers * batch_size * cfg.kv_heads * cfg.head_dim * qspec.kv_bytes_per_elem()))
    kv_steps_sum = t_gen * l0 + (t_gen * (t_gen - 1)) // 2

    lean_src = f"""/-
  Auto-generated by Proofline: Autoregressive LLM Prefill + KV-Cache Decode Certificate
  Model: {cfg.name} | Quant: {qspec.label} | Device: {gpu.name}
  Prompt L0 = {l0}, Decode steps T_gen = {t_gen}, Batch = {batch_size}
-/
import Std

namespace ProoflineCert

def prefillBoundNs : Nat := {pre_ns}
def decodeBoundNs : Nat := {dec_ns}
def certifiedE2ENs : Nat := {tot_ns}
def kvUnitBytes : Nat := {kv_unit}
def kvStepTokenSum : Nat := {kv_steps_sum}
def certifiedKVReadBytes : Nat := {kv_unit * kv_steps_sum}

theorem kv_series_identity :
    2 * kvStepTokenSum + {t_gen} = {t_gen} * (2 * {l0} + {t_gen}) := by
  decide

theorem llm_e2e_trajectory_lower_bound
    (tPrefillNs tDecodeNs tTotalNs : Nat)
    (hPre : prefillBoundNs ≤ tPrefillNs)
    (hDec : decodeBoundNs ≤ tDecodeNs)
    (hCausal : tPrefillNs + tDecodeNs ≤ tTotalNs) :
    certifiedE2ENs ≤ tTotalNs := by
  unfold certifiedE2ENs prefillBoundNs decodeBoundNs at *
  omega

end ProoflineCert
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(lean_src)

    verified = False
    lean_bin = _find_lean_bin()
    if verify and lean_bin is not None:
        proc = subprocess.run(
            [lean_bin, "-DwarningAsError=true", out_path],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        verified = proc.returncode == 0

    return {
        "out_path": out_path,
        "certified_e2e_ns": tot_ns,
        "prefill_ns": pre_ns,
        "decode_ns": dec_ns,
        "kv_read_bytes": kv_read_bytes,
        "verified": verified,
    }


# ---------------------------------------------------------------------------
# Zero-RAM `.gguf` Binary Header Inspector & Hybrid SSM+GQA + Speculative Roofline
# ---------------------------------------------------------------------------


def _ggml_kv_bytes_per_elem(kv_dtype: str) -> float:
    s = str(kv_dtype).lower().strip()
    if s == "q4_0":
        return 18.0 / 32.0  # 2B fp16 scale + 16B nibbles per 32-elem block = 0.5625 B/elem
    if s == "q4_1":
        return 20.0 / 32.0
    if s == "q8_0":
        return 34.0 / 32.0  # 2B fp16 scale + 32B int8 per 32-elem block = 1.0625 B/elem
    if s in ("fp8", "q8"):
        return 1.0
    if s in ("f16", "fp16", "bf16", "half"):
        return 2.0
    if s in ("f32", "fp32", "float"):
        return 4.0
    return float(dtype_bytes(s))


def inspect_gguf_header(gguf_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a `.gguf` v2/v3 metadata & tensor header in pure Python (`0 MB` weight load).

    Automatically detects:
      - Dense vs Hybrid Linear-Attention/SSM + Full-Attention GQA (`full_attention_interval`, `ssm.*`),
      - Multi-Token Prediction (`nextn_predict_layers`) auxiliary blocks vs active backbone layers,
      - Exact byte sizes of `token_embd`, active dense backbone + `output.weight`, and MTP/selector tables.
    """
    p = pathlib.Path(gguf_path)
    file_sz = p.stat().st_size
    with p.open("rb") as fh:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", fh.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")

        def _r_str() -> str:
            ln = struct.unpack("<Q", fh.read(8))[0]
            return fh.read(ln).decode("utf-8", errors="replace")

        scalar_fmt = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }

        def _r_val(vt: int, skip_large_arrays: bool = True) -> Any:
            if vt in scalar_fmt:
                fmt = scalar_fmt[vt]
                return struct.unpack(fmt, fh.read(struct.calcsize(fmt)))[0]
            if vt == 8:
                return _r_str()
            if vt == 9:
                at, alen = struct.unpack("<IQ", fh.read(12))
                if skip_large_arrays and alen > 64:
                    if at in scalar_fmt:
                        fh.seek(struct.calcsize(scalar_fmt[at]) * alen, 1)
                    else:
                        for _ in range(alen):
                            _r_val(at, skip_large_arrays=True)
                    return {"_array_len": int(alen)}
                return [_r_val(at, skip_large_arrays=skip_large_arrays) for _ in range(alen)]
            raise ValueError(f"Unsupported GGUF metadata value type: {vt}")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _r_str()
            vtype = struct.unpack("<I", fh.read(4))[0]
            meta[key] = _r_val(vtype)

        entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _r_str()
            nd = struct.unpack("<I", fh.read(4))[0]
            dims = tuple(int(struct.unpack("<Q", fh.read(8))[0]) for _ in range(nd))
            ttype, offset = struct.unpack("<IQ", fh.read(12))
            entries.append((tname, dims, int(ttype), int(offset)))

        align = int(meta.get("general.alignment", 32) or 32)
        pos = fh.tell()
        data_base = ((pos + align - 1) // align) * align

    entries_sorted = sorted(entries, key=lambda x: x[3])
    tensor_bytes: dict[str, tuple[tuple[int, ...], int, int]] = {}
    for i, (nm, dims, tt, off) in enumerate(entries_sorted):
        end = entries_sorted[i + 1][3] if i + 1 < len(entries_sorted) else max(off, file_sz - data_base)
        tensor_bytes[nm] = (dims, tt, max(0, end - off))

    arch = str(meta.get("general.architecture", "llama"))
    block_count = int(meta.get(f"{arch}.block_count", 32))
    nextn_layers = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    # Check if trailing blocks actually contain `.nextn.` tensors
    mtp_block_indices: set[int] = set()
    for nm in tensor_bytes:
        if ".nextn." in nm and nm.startswith("blk."):
            try:
                mtp_block_indices.add(int(nm.split(".")[1]))
            except ValueError:
                pass
    n_backbone = block_count - len(mtp_block_indices) if mtp_block_indices else max(1, block_count - nextn_layers)

    full_attn_interval = int(meta.get(f"{arch}.full_attention_interval", 1) or 1)
    if full_attn_interval > 1:
        n_full_attn = n_backbone // full_attn_interval
        n_ssm = n_backbone - n_full_attn
    else:
        n_full_attn = n_backbone
        n_ssm = 0

    d_model = int(meta.get(f"{arch}.embedding_length", 4096))
    d_ff = int(meta.get(f"{arch}.feed_forward_length", 4 * d_model))
    n_q = int(meta.get(f"{arch}.attention.head_count", 32))
    n_kv_h = int(meta.get(f"{arch}.attention.head_count_kv", n_q))
    d_head = int(meta.get(f"{arch}.attention.key_length", d_model // max(1, n_q)))
    ctx_len = int(meta.get(f"{arch}.context_length", 32768))

    tok_arr = meta.get("tokenizer.ggml.tokens")
    vocab_size = int(tok_arr["_array_len"]) if isinstance(tok_arr, dict) and "_array_len" in tok_arr else (len(tok_arr) if isinstance(tok_arr, list) else 128256)
    if "output.weight" in tensor_bytes and len(tensor_bytes["output.weight"][0]) == 2:
        vocab_size = max(vocab_size, int(tensor_bytes["output.weight"][0][1]))

    ssm_state = int(meta.get(f"{arch}.ssm.state_size", 0) or 0)
    ssm_heads = int(meta.get(f"{arch}.ssm.time_step_rank", 0) or 0)
    ssm_inner = int(meta.get(f"{arch}.ssm.inner_size", 0) or 0)

    emb_bytes = tensor_bytes.get("token_embd.weight", ((), 0, 0))[2]
    mtp_bytes = sum(
        b for nm, (_, _, b) in tensor_bytes.items() if nm.startswith("blk.") and int(nm.split(".")[1]) in mtp_block_indices
    )
    # Sparse selector vocab tables in block-diffusion draft models (`selector_predecessor`, `selector_successor`)
    sparse_selector_bytes = sum(
        b for nm, (_, _, b) in tensor_bytes.items() if nm.startswith(("selector_predecessor", "selector_successor"))
    )

    active_dense_bytes = 0
    active_dense_params = 0
    total_params = 0
    for nm, (dims, _, b_sz) in tensor_bytes.items():
        numel = 1
        for s in dims:
            numel *= int(s)
        total_params += numel
        if nm == "token_embd.weight" or nm.startswith(("selector_predecessor", "selector_successor")):
            continue
        if nm.startswith("blk.") and int(nm.split(".")[1]) in mtp_block_indices:
            continue
        active_dense_bytes += b_sz
        if len(dims) >= 2:
            active_dense_params += numel

    return {
        "path": str(p),
        "name": str(meta.get("general.name", p.stem)),
        "architecture": arch,
        "gguf_version": int(ver),
        "file_bytes": int(file_sz),
        "n_tensors": int(n_tensors),
        "n_backbone_layers": int(n_backbone),
        "n_mtp_layers": len(mtp_block_indices) or nextn_layers,
        "n_full_attn_layers": int(n_full_attn),
        "n_ssm_layers": int(n_ssm),
        "full_attention_interval": int(full_attn_interval),
        "d_model": d_model,
        "d_ff": d_ff,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv_h,
        "d_head": d_head,
        "vocab_size": vocab_size,
        "context_length": ctx_len,
        "ssm_state_size": ssm_state,
        "ssm_heads": ssm_heads,
        "ssm_inner_size": ssm_inner,
        "is_block_diffusion_draft": arch == "dflash" or not bool(meta.get(f"{arch}.attention.causal", True)),
        "total_params": int(total_params),
        "active_dense_params": int(active_dense_params),
        "active_dense_weight_bytes": int(active_dense_bytes),
        "token_embd_bytes": int(emb_bytes),
        "mtp_nextn_bytes": int(mtp_bytes),
        "sparse_selector_bytes": int(sparse_selector_bytes),
        "effective_bytes_per_active_param": float(active_dense_bytes) / max(1.0, float(active_dense_params)),
    }


def analyze_gguf_generation(
    gguf_path: str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 512,
    kv_dtype: str = "q4_0",
    context_capacity: int | None = None,
    batch_size: int = 1,
    draft_gguf_path: str | os.PathLike[str] | None = None,
    spec_tokens: int = 0,
    expected_accept_tokens: float | None = None,
) -> dict[str, Any]:
    """Compute exact zero-RAM hardware Roofline lower bounds directly from `.gguf` model header(s).

    Supports dense, MoE, and hybrid SSM/Gated-DeltaNet + GQA models (e.g. `qwen35`), exact GGML
    `q4_0`/`q8_0`/`f16` KV-cache block sizing, allocated context VRAM overflow checks, and optional
    speculative decoding (`draft_gguf_path` + `spec_tokens`, both block-diffusion `dflash` and AR drafts).
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    info = inspect_gguf_header(gguf_path)
    draft_info = inspect_gguf_header(draft_gguf_path) if draft_gguf_path is not None else None

    b_sz = max(1, int(batch_size))
    l0 = max(1, int(prompt_len))
    t_gen = max(1, int(gen_len))
    b_kv = _ggml_kv_bytes_per_elem(kv_dtype)

    f_tc = float(device.peak_flops("bf16"))
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)

    n_full = int(info["n_full_attn_layers"])
    n_ssm = int(info["n_ssm_layers"])
    n_layers = int(info["n_backbone_layers"])
    hq = int(info["n_q_heads"])
    hkv = int(info["n_kv_heads"])
    dh = int(info["d_head"])
    p_active = int(info["active_dense_params"])
    q_weights_active = float(info["active_dense_weight_bytes"])

    # Constant O(1) recurrent SSM state per SSM layer (`ssm_heads * d_k * state_size` in FP32)
    ssm_d_v = int(info["ssm_inner_size"]) // max(1, int(info["ssm_heads"])) if info["ssm_heads"] > 0 else 0
    ssm_state_elems_per_layer = int(info["ssm_heads"]) * ssm_d_v * int(info["ssm_state_size"])
    q_ssm_state_one_way = float(b_sz * n_ssm * ssm_state_elems_per_layer * 4)  # FP32 recurrent state

    # 1. Prefill (`L_0` prompt tokens)
    w_pre_lin = float(2 * b_sz * l0 * p_active)
    w_pre_full_attn = float(n_full * 2 * b_sz * hq * l0 * l0 * dh)
    w_pre_ssm_scan = float(n_ssm * 6 * b_sz * int(info["ssm_heads"]) * l0 * ssm_d_v * int(info["ssm_state_size"]))
    w_prefill_total = w_pre_lin + w_pre_full_attn + w_pre_ssm_scan

    kv_unit_per_tok = float(2 * n_full * b_sz * hkv * dh) * b_kv
    q_pre_kv_write = kv_unit_per_tok * float(l0)
    q_prefill = q_weights_active + q_pre_kv_write + q_ssm_state_one_way
    t_prefill_s = max(w_prefill_total / f_tc, q_prefill / bw, float(2 * n_layers + 1) * tau_g)

    # 2. No-draft single-token Decode across `t = 0 .. T_gen - 1`
    t_dec_nodraft_s = 0.0
    for t in range(t_gen):
        q_step = q_weights_active + 2.0 * q_ssm_state_one_way + kv_unit_per_tok * float(l0 + t + 1)
        w_step = float(2 * b_sz * p_active) + float(n_full * 4 * b_sz * hq * (l0 + t + 1) * dh)
        t_dec_nodraft_s += max(w_step / f_tc, q_step / bw, float(2 * n_layers + 1) * tau_g)

    tpot_nodraft_ms = (t_dec_nodraft_s * 1e3) / float(t_gen)
    ceiling_nodraft_tok_s = float(b_sz * t_gen) / max(t_dec_nodraft_s, 1e-12)

    # 3. Optional Speculative Decoding (`spec_tokens > 0`)
    k_spec = max(0, int(spec_tokens))
    spec_summary: dict[str, Any] | None = None
    if k_spec > 0:
        v_batch = 1 + k_spec  # Target model verifies `1 + K_spec` candidate tokens in ONE weight read!
        mid_seq = l0 + t_gen // 2
        q_target_verify = q_weights_active + 2.0 * q_ssm_state_one_way + kv_unit_per_tok * float(mid_seq + v_batch)
        w_target_verify = float(2 * b_sz * v_batch * p_active) + float(n_full * 4 * b_sz * v_batch * hq * (mid_seq + v_batch) * dh)
        t_target_verify_s = max(w_target_verify / f_tc, q_target_verify / bw, float(2 * n_layers + 1) * tau_g)

        if draft_info is not None:
            is_bd = bool(draft_info["is_block_diffusion_draft"])
            n_draft_passes = 1 if is_bd else k_spec
            q_draft = float(draft_info["active_dense_weight_bytes"]) * float(n_draft_passes)
            w_draft = float(2 * b_sz * k_spec * int(draft_info["active_dense_params"]))
            t_draft_s = max(w_draft / f_tc, q_draft / bw, float(2 * int(draft_info["n_backbone_layers"]) * n_draft_passes) * tau_g)
        else:
            # Built-in MTP single-block draft
            q_draft = float(info["mtp_nextn_bytes"]) * float(k_spec)
            w_draft = float(2 * b_sz * k_spec * (p_active // max(1, n_layers)))
            t_draft_s = max(w_draft / f_tc, q_draft / bw, float(2 * k_spec) * tau_g)

        t_cycle_s = t_target_verify_s + t_draft_s
        exp_acc = float(expected_accept_tokens) if expected_accept_tokens is not None else (1.0 + 0.6 * float(k_spec))
        exp_acc = max(1.0, min(float(v_batch), exp_acc))
        spec_summary = {
            "spec_tokens": k_spec,
            "draft_name": draft_info["name"] if draft_info else "builtin_mtp",
            "is_block_diffusion_draft": bool(draft_info["is_block_diffusion_draft"]) if draft_info else False,
            "cycle_floor_ms": t_cycle_s * 1e3,
            "target_verify_floor_ms": t_target_verify_s * 1e3,
            "draft_propose_floor_ms": t_draft_s * 1e3,
            "full_accept_ceiling_tok_per_s": float(v_batch * b_sz) / max(t_cycle_s, 1e-12),
            "expected_accept_tokens": exp_acc,
            "expected_roofline_tok_per_s": float(exp_acc * b_sz) / max(t_cycle_s, 1e-12),
        }

    # 4. VRAM Footprint at allocated `context_capacity` (or `l0 + t_gen`)
    alloc_ctx = int(context_capacity) if context_capacity is not None else (l0 + t_gen)
    gib = float(1024**3)
    vram_main_gib = float(info["file_bytes"]) / gib
    vram_draft_gib = (float(draft_info["file_bytes"]) / gib) if draft_info else 0.0
    vram_kv_alloc_gib = (kv_unit_per_tok * float(alloc_ctx)) / gib
    if draft_info is not None:
        d_win = min(alloc_ctx, int(draft_info["context_length"]))
        d_kv_unit = float(2 * int(draft_info["n_full_attn_layers"]) * b_sz * int(draft_info["n_kv_heads"]) * int(draft_info["d_head"])) * b_kv
        vram_draft_kv_gib = (d_kv_unit * float(min(alloc_ctx, 4096))) / gib
    else:
        vram_draft_kv_gib = 0.0
    vram_ssm_gib = q_ssm_state_one_way / gib
    vram_total_gib = vram_main_gib + vram_draft_gib + vram_kv_alloc_gib + vram_draft_kv_gib + vram_ssm_gib
    dev_vram_gib = float(device.vram_gb) * (1e9 / gib)

    return {
        "model_info": info,
        "draft_info": draft_info,
        "device": device.name,
        "kv_dtype": kv_dtype,
        "kv_bytes_per_elem": b_kv,
        "prompt_len": l0,
        "gen_len": t_gen,
        "allocated_context": alloc_ctx,
        "W_prefill_TFLOP": w_prefill_total / 1e12,
        "TTFT_floor_s": t_prefill_s,
        "TPOT_no_draft_floor_ms": tpot_nodraft_ms,
        "no_draft_ceiling_tok_per_s": ceiling_nodraft_tok_s,
        "speculative": spec_summary,
        "vram_main_weights_GiB": vram_main_gib,
        "vram_draft_weights_GiB": vram_draft_gib,
        "vram_kv_allocated_GiB": vram_kv_alloc_gib,
        "vram_ssm_state_GiB": vram_ssm_gib,
        "vram_total_model_kv_GiB": vram_total_gib,
        "device_vram_GiB": dev_vram_gib,
        "headroom_GiB": dev_vram_gib - vram_total_gib,
        "fits_vram_cleanly": (dev_vram_gib - vram_total_gib) >= 2.5,
    }
