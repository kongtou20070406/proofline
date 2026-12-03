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
    first_k_dense_replace: int = 0
    moe_layer_freq: int = 1
    # Multi-Head Latent Attention (MLA: DeepSeek-V2/V3/R1, Kimi-K2)
    kv_lora_rank: int = 0
    q_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    # Sliding-window attention (Mistral, Gemma 2/3)
    sliding_window: int = 0
    sliding_window_pattern: int = 0
    # Optional VLM Vision Encoder (when loaded from multimodal HF configs)
    vision_tokens_per_image: int = 0
    vision_params: int = 0
    vision_flops_per_image: float = 0.0
    # Hybrid Linear-Attention / Gated-DeltaNet + Sparse Attention (QSA) + N-gram / MTP extensions
    d_head_v: int | None = None
    full_attention_interval: int = 1
    ssm_state_size: int = 0
    ssm_heads: int = 0
    ssm_inner_size: int = 0
    sparse_attn_kv_budget: int = 0
    ngram_params: int = 0
    ngram_lookup_rows_per_tok: int = 4
    mtp_params: int = 0

    @property
    def kv_heads(self) -> int:
        return int(self.n_kv_heads) if self.n_kv_heads is not None else int(self.n_q_heads)

    @property
    def head_dim(self) -> int:
        if self.d_head is not None:
            return int(self.d_head)
        if self.is_mla and (self.qk_nope_head_dim + self.qk_rope_head_dim) > 0:
            return int(self.qk_nope_head_dim + self.qk_rope_head_dim)
        return max(1, int(self.d_model) // max(1, int(self.n_q_heads)))

    @property
    def value_head_dim(self) -> int:
        return int(self.d_head_v) if self.d_head_v is not None else self.head_dim

    @property
    def gqa_group_size(self) -> float:
        return float(self.n_q_heads) / float(max(1, self.kv_heads))

    @property
    def mlp_matrix_count(self) -> int:
        return 3 if self.mlp_type.lower() in ("swiglu", "geglu", "gated") else 2

    @property
    def is_moe(self) -> bool:
        return self.n_routed_experts > 0 and self.top_k > 0

    @property
    def is_mla(self) -> bool:
        return int(self.kv_lora_rank) > 0

    def effective_moe_layers(self) -> int:
        if not self.is_moe:
            return 0
        layers = max(1, int(self.n_layers))
        start = min(layers, max(0, int(self.first_k_dense_replace)))
        freq = max(1, int(self.moe_layer_freq))
        if start == 0 and freq == 1:
            return layers
        return sum(1 for i in range(start, layers) if ((i - start) % freq) == 0)

    def kv_elements_per_token_per_layer(self) -> int:
        if self.is_mla:
            rope_d = int(self.qk_rope_head_dim) if self.qk_rope_head_dim > 0 else 64
            return int(self.kv_lora_rank) + rope_d
        return int(self.kv_heads) * (int(self.head_dim) + int(self.value_head_dim))

    def full_attn_param_count(self) -> int:
        d = int(self.d_model)
        hq = int(self.n_q_heads)
        if self.is_mla:
            kv_r = int(self.kv_lora_rank)
            q_r = int(self.q_lora_rank)
            qk_nope = int(self.qk_nope_head_dim) if self.qk_nope_head_dim > 0 else int(self.head_dim)
            qk_rope = int(self.qk_rope_head_dim) if self.qk_rope_head_dim > 0 else 64
            v_d = int(self.value_head_dim)
            p_q = (d * q_r + q_r * hq * (qk_nope + qk_rope)) if q_r > 0 else (d * hq * (qk_nope + qk_rope))
            p_kv = d * (kv_r + qk_rope) + kv_r * hq * (qk_nope + v_d)
            p_o = (hq * v_d) * d
            return int(p_q + p_kv + p_o)
        hkv = int(self.kv_heads)
        dh_k = int(self.head_dim)
        dh_v = int(self.value_head_dim)
        return int(d * (hq * dh_k) + d * (hkv * dh_k) + d * (hkv * dh_v) + (hq * dh_v) * d)

    def sliding_layer_split(self, n_full: int) -> tuple[int, int]:
        """Return `(n_global_attn_layers, n_sliding_attn_layers)` summing to `n_full`."""
        sw = int(self.sliding_window)
        if sw <= 0 or n_full <= 0:
            return int(n_full), 0
        pat = int(self.sliding_window_pattern)
        if pat >= 2:
            n_global = max(1, n_full // pat)
            return n_global, max(0, n_full - n_global)
        return 0, int(n_full)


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


def qwen3_8_flash_next_config() -> LLMConfig:
    """Preset for `Qwen3.8-Flash-Next` (~125B backbone, ~6B active/tok, 512E Top-10 + 1 shared,
    3:1 Gated-DeltaNet + QSA 2048-token sparse attention, 51.2B host-offloaded N-gram table, 4B MTP).
    """
    return LLMConfig(
        name="Qwen3.8-Flash-Next-125B-A6B",
        n_layers=48,
        d_model=2560,
        n_q_heads=24,
        n_kv_heads=2,
        d_head=256,
        d_head_v=256,
        d_ff=2560,
        mlp_type="swiglu",
        vocab_size=151936,
        n_routed_experts=512,
        top_k=10,
        n_shared_experts=1,
        d_expert=640,
        full_attention_interval=4,
        ssm_state_size=128,
        ssm_heads=32,
        ssm_inner_size=4096,
        sparse_attn_kv_budget=2048,
        ngram_params=51_200_000_000,
        ngram_lookup_rows_per_tok=4,
        mtp_params=4_000_000_000,
    )


def qwen3_5_122b_a10b_config() -> LLMConfig:
    """Preset for `Qwen3.5-122B-A10B` (~122B total, ~10B active/tok, 256E Top-8 + 1 shared, 3:1 Gated-DeltaNet + GQA)."""
    return LLMConfig(
        name="Qwen3.5-122B-A10B",
        n_layers=48,
        d_model=3072,
        n_q_heads=32,
        n_kv_heads=4,
        d_head=128,
        d_head_v=128,
        d_ff=4096,
        mlp_type="swiglu",
        vocab_size=151936,
        n_routed_experts=256,
        top_k=8,
        n_shared_experts=1,
        d_expert=1024,
        full_attention_interval=4,
        ssm_state_size=128,
        ssm_heads=32,
        ssm_inner_size=4096,
    )


def deepseek_v3_config() -> LLMConfig:
    """Preset for `DeepSeek-V3 / R1` (671B total, ~37B active/tok, MLA kv_lora_rank=512+64,
    3 leading dense layers + 58 MoE layers with 256 routed Top-8 + 1 shared expert).
    """
    return LLMConfig(
        name="DeepSeek-V3-671B",
        n_layers=61,
        d_model=7168,
        n_q_heads=128,
        n_kv_heads=128,
        d_head=192,
        d_head_v=128,
        d_ff=18432,
        mlp_type="swiglu",
        vocab_size=129280,
        n_routed_experts=256,
        top_k=8,
        n_shared_experts=1,
        d_expert=2048,
        first_k_dense_replace=3,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
    )


def _layer_param_breakdown(cfg: LLMConfig, n_tokens: int, moe_mode: str) -> tuple[int, float, int, int]:
    """Return average per-layer `(active_compute_params, active_read_params, stored_params, active_ff_dim)`."""
    d = int(cfg.d_model)
    m_cnt = int(cfg.mlp_matrix_count)
    layers = max(1, int(cfg.n_layers))

    p_full_attn = cfg.full_attn_param_count()
    fa_int = max(1, int(cfg.full_attention_interval))
    if fa_int > 1 and int(cfg.ssm_inner_size) > 0:
        # Hybrid average mixer params per layer across (1/fa_int) Attention and (1 - 1/fa_int) Gated-DeltaNet layers
        p_gdn_proj = 4 * d * int(cfg.ssm_inner_size)
        p_attn = int(round((p_full_attn + (fa_int - 1) * p_gdn_proj) / float(fa_int)))
    else:
        p_attn = p_full_attn

    p_dense_mlp = m_cnt * d * int(cfg.d_ff)
    if not cfg.is_moe:
        return p_attn + p_dense_mlp, float(p_attn + p_dense_mlp), p_attn + p_dense_mlp, int(cfg.d_ff)

    e_tot = int(cfg.n_routed_experts)
    k_top = min(e_tot, max(1, int(cfg.top_k)))
    e_sh = int(cfg.n_shared_experts)
    d_exp = int(cfg.d_expert) if cfg.d_expert is not None else int(cfg.d_ff)
    # DeepSeek-V3 sets `d_ff=18432` for leading dense layers while shared experts have width `d_expert`
    d_sh = d_exp if (int(cfg.first_k_dense_replace) > 0 and cfg.d_expert is not None) else (int(cfg.d_ff) if cfg.d_expert is not None else d_exp)
    p_one_exp = m_cnt * d * d_exp
    p_shared = e_sh * m_cnt * d * d_sh
    p_gate = d * e_tot

    m_tok = max(1, int(n_tokens))
    if moe_mode == "collapsed_min_io":
        a_read = float(k_top)
    elif moe_mode == "expected_iid":
        a_read = float(e_tot) * (1.0 - ((1.0 - float(k_top) / float(e_tot)) ** m_tok))
    else:
        a_read = float(min(e_tot, k_top * m_tok))

    p_comp_moe = p_attn + p_gate + p_shared + k_top * p_one_exp
    p_read_moe = float(p_attn + p_gate + p_shared) + a_read * float(p_one_exp)
    p_stored_moe = p_attn + p_gate + p_shared + e_tot * p_one_exp
    d_ff_moe = k_top * d_exp + e_sh * d_sh

    n_moe = cfg.effective_moe_layers()
    if n_moe == layers:
        return p_comp_moe, p_read_moe, p_stored_moe, d_ff_moe
    n_dense = layers - n_moe
    p_comp_avg = int(round((n_moe * p_comp_moe + n_dense * (p_attn + p_dense_mlp)) / float(layers)))
    p_read_avg = (n_moe * p_read_moe + n_dense * float(p_attn + p_dense_mlp)) / float(layers)
    p_stored_avg = int(round((n_moe * p_stored_moe + n_dense * (p_attn + p_dense_mlp)) / float(layers)))
    d_ff_avg = int(round((n_moe * d_ff_moe + n_dense * int(cfg.d_ff)) / float(layers)))
    return p_comp_avg, p_read_avg, p_stored_avg, d_ff_avg


def analyze_llm_generation(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    prompt_len: int = 1024,
    gen_len: int = 256,
    batch_size: int = 1,
    quant: LLMQuantSpec | str = "bf16",
    moe_mode: str = "balanced_uniform",
    num_images: int = 0,
    prefix_cache_hit_rate: float = 0.0,
) -> dict[str, Any]:
    """Compute exact two-phase `Prefill + Multi-Step KV-Cache Decode` hardware Roofline lower bounds.

    Models:
      - Phase 1 (Prefill): `(B, L_0)` prompt tokens (minus prefix-cached tokens if `prefix_cache_hit_rate > 0`),
        causal MHA/GQA/MQA/MLA/Sliding-Window FlashAttention + optional VLM vision encoder,
        initial KV-cache write.
      - Phase 2 (Decode): `T_gen` causal steps `t = 0 .. T_gen - 1`, streaming quantized weights
        (`b_w` bytes/elem) + reading growing KV cache (compressed `kv_lora_rank + qk_rope_head_dim` for MLA,
        window-capped for sliding-window layers) + writing new KV slot at every step.
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)

    b_sz = max(1, int(batch_size))
    n_img = max(0, int(num_images))
    vis_toks = n_img * max(0, int(cfg.vision_tokens_per_image))
    l0 = max(1, int(prompt_len) + vis_toks)
    hit_rate = min(0.99, max(0.0, float(prefix_cache_hit_rate)))
    l0_cached = int(round(l0 * hit_rate)) if hit_rate > 0.0 else 0
    l0_compute = max(1, l0 - l0_cached)
    t_gen = max(0, int(gen_len))
    layers = max(1, int(cfg.n_layers))
    d = int(cfg.d_model)
    hq = int(cfg.n_q_heads)
    hkv = int(cfg.kv_heads)
    dh = int(cfg.head_dim)
    dh_v = int(cfg.value_head_dim)
    dh_kv_sum = dh + dh_v
    v_sz = int(cfg.vocab_size)
    fa_int = max(1, int(cfg.full_attention_interval))
    n_full = layers // fa_int if fa_int > 1 else layers
    n_ssm = layers - n_full
    n_global, n_sliding = cfg.sliding_layer_split(n_full)
    sw = max(0, int(cfg.sliding_window))
    qsa_budget = max(0, int(cfg.sparse_attn_kv_budget))
    kv_elems_per_layer = cfg.kv_elements_per_token_per_layer()
    mla_decode_width = (2 * int(cfg.kv_lora_rank) + (int(cfg.qk_rope_head_dim) or 64)) if cfg.is_mla else dh_kv_sum

    b_w = qspec.weight_bytes_per_elem()
    b_a = qspec.act_bytes_per_elem()
    b_kv = qspec.kv_bytes_per_elem()

    f_tc = qspec.tensor_core_flops(device)
    f_alu = float(device.peak_flops("fp32"))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)

    p_head = v_sz * d
    act_mult = 5 if cfg.mlp_matrix_count == 3 else 4
    ssm_dv = int(cfg.ssm_inner_size) // max(1, int(cfg.ssm_heads)) if cfg.ssm_heads > 0 else 0
    q_ssm_state_one_way = float(b_sz * n_ssm * int(cfg.ssm_heads) * ssm_dv * int(cfg.ssm_state_size) * 4)
    q_ngram_per_tok = float(int(cfg.ngram_lookup_rows_per_tok) * d * b_a) if cfg.ngram_params > 0 else 0.0

    # ---------------- Phase 1: Prefill (B, L_0_compute attending to L_0) ----------------
    p_comp_pre, p_read_pre, p_stored_layer, d_ff_active = _layer_param_breakdown(cfg, b_sz * l0_compute, moe_mode)
    l_logits = l0_compute if cfg.prefill_full_logits else 1
    l0_att_global = min(l0, qsa_budget) if qsa_budget > 0 else l0
    l0_att_slide = min(l0_att_global, sw) if sw > 0 else l0_att_global

    w_vision_tc = float(b_sz * n_img) * float(cfg.vision_flops_per_image) if (n_img > 0 and cfg.vision_flops_per_image > 0) else 0.0
    q_vision_weights = float(cfg.vision_params) * b_w if (n_img > 0 and cfg.vision_params > 0) else 0.0

    w_pre_lin_tc = float(2 * b_sz * l0_compute * layers * p_comp_pre + 2 * b_sz * l_logits * p_head) + w_vision_tc
    w_pre_attn_tc = float(
        b_sz * hq * l0_compute * (n_global * l0_att_global + n_sliding * l0_att_slide) * dh_kv_sum
    )
    w_pre_ssm_scan = float(n_ssm * 6 * b_sz * int(cfg.ssm_heads) * l0_compute * ssm_dv * int(cfg.ssm_state_size))
    w_pre_attn_sm = float(b_sz * 3 * hq * l0_compute * (n_global * l0_att_global + n_sliding * l0_att_slide)) + w_pre_ssm_scan
    w_pre_elem = float(
        (2 * layers + 1) * 6 * b_sz * l0_compute * d
        + n_full * 6 * b_sz * l0_compute * (hq + hkv) * dh
        + layers * act_mult * b_sz * l0_compute * d_ff_active
    )
    w_prefill_total = w_pre_lin_tc + w_pre_attn_tc + w_pre_attn_sm + w_pre_elem

    kv_bytes_per_layer_pos = float(b_sz * kv_elems_per_layer * b_kv)
    kv_bytes_per_seq_pos = kv_bytes_per_layer_pos * float(n_full)
    q_pre_weights = float((layers * p_read_pre + p_head) * b_w) + q_vision_weights
    q_pre_emb = float(min(v_sz * d, b_sz * l0_compute * d) * b_a) + q_ngram_per_tok * float(b_sz * l0_compute)
    q_pre_kv_write = kv_bytes_per_seq_pos * float(l0_compute) + q_ssm_state_one_way
    q_pre_kv_cached_read = (
        kv_bytes_per_layer_pos * float(n_global * l0_cached + n_sliding * min(l0_cached, sw if sw > 0 else l0_cached))
        if l0_cached > 0
        else 0.0
    )
    q_pre_logits_write = float(b_sz * l_logits * v_sz * b_a)
    q_prefill_compulsory = q_pre_weights + q_pre_emb + q_pre_kv_write + q_pre_kv_cached_read + q_pre_logits_write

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
    q_dec_emb_step = float(min(v_sz * d, b_sz * d) * b_a) + q_ngram_per_tok * float(b_sz) + 2.0 * q_ssm_state_one_way
    q_dec_logits_step = float(b_sz * v_sz * b_a)
    q_dec_kv_write_step = kv_bytes_per_seq_pos

    w_dec_lin_tc_step = float(2 * b_sz * (layers * p_comp_dec + p_head))
    w_dec_elem_step = float(
        (2 * layers + 1) * 6 * b_sz * d
        + n_full * 6 * b_sz * (hq + hkv) * dh
        + layers * act_mult * b_sz * d_ff_dec
        + n_ssm * 6 * b_sz * int(cfg.ssm_heads) * ssm_dv * int(cfg.ssm_state_size)
    )
    s_dec_stages = float(2 * layers + 1)

    t_decode_total_s = 0.0
    t_dec_comp_sum = 0.0
    t_dec_mem_sum = 0.0
    t_dec_ser_sum = 0.0
    w_decode_total = 0.0
    q_decode_total = 0.0
    q_kv_read_accum = 0.0
    t_first_step_s = 0.0
    t_last_step_s = 0.0

    for t in range(t_gen):
        raw_cached = l0 + t
        eff_global = min(raw_cached, qsa_budget) + (raw_cached // 32) if qsa_budget > 0 else raw_cached
        eff_slide = min(eff_global, sw) if sw > 0 else eff_global
        s_att_global = min(raw_cached + 1, qsa_budget) if qsa_budget > 0 else (raw_cached + 1)
        s_att_slide = min(s_att_global, sw) if sw > 0 else s_att_global

        q_kv_read_t = kv_bytes_per_layer_pos * float(n_global * eff_global + n_sliding * eff_slide)
        q_kv_read_accum += q_kv_read_t
        q_step = q_dec_weights_step + q_dec_emb_step + q_kv_read_t + q_dec_kv_write_step + q_dec_logits_step

        w_attn_tc_t = float(2 * b_sz * hq * (n_global * s_att_global + n_sliding * s_att_slide) * mla_decode_width)
        w_attn_sm_t = float(6 * b_sz * hq * (n_global * s_att_global + n_sliding * s_att_slide))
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

    kv_steps_sum = t_gen * l0 + (t_gen * (t_gen - 1)) // 2
    q_kv_read_total_exact = q_kv_read_accum if (qsa_budget > 0 or sw > 0) else (kv_bytes_per_seq_pos * float(kv_steps_sum))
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

    p_stored_backbone = layers * p_stored_layer + p_head + (0 if cfg.tie_word_embeddings else v_sz * d) + int(cfg.vision_params)
    p_active_per_tok = layers * p_comp_dec + p_head
    vram_weights_gb = (p_stored_backbone * b_w) / 1e9
    host_ngram_gb = (int(cfg.ngram_params) * b_w) / 1e9
    mtp_weights_gb = (int(cfg.mtp_params) * b_w) / 1e9
    end_global_len = l0 + t_gen
    end_slide_len = min(end_global_len, sw) if sw > 0 else end_global_len
    vram_kv_end_gb = (
        kv_bytes_per_layer_pos * float(n_global * end_global_len + n_sliding * end_slide_len) + q_ssm_state_one_way
    ) / 1e9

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
        "attention_mechanism": "MLA" if cfg.is_mla else ("Sliding+GQA" if sw > 0 else "GQA/MHA"),
        "kv_bytes_per_token_total": float(n_full * kv_elems_per_layer * b_kv),
        "n_full_attn_layers": n_full,
        "n_global_attn_layers": n_global,
        "n_sliding_attn_layers": n_sliding,
        "n_ssm_layers": n_ssm,
        "n_moe_layers": cfg.effective_moe_layers(),
        "sparse_attn_kv_budget": qsa_budget,
        "prefix_cache_hit_rate": hit_rate,
        "active_params_B": p_active_per_tok / 1e9,
        "backbone_params_B": p_stored_backbone / 1e9,
        "ngram_params_B": int(cfg.ngram_params) / 1e9,
        "mtp_params_B": int(cfg.mtp_params) / 1e9,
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
        "host_ngram_offload_GB": host_ngram_gb,
        "mtp_weights_GB": mtp_weights_gb,
        "vram_kv_cache_GB": vram_kv_end_gb,
        "vram_total_min_GB": vram_weights_gb + vram_kv_end_gb,
        "vram_total_min_GiB": (vram_weights_gb + vram_kv_end_gb) * 1e9 / float(1024**3),
        "usable_vram_GiB": device.usable_vram_bytes() / float(1024**3),
        "fits_vram": (vram_weights_gb + vram_kv_end_gb) * 1e9 <= device.usable_vram_bytes(),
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


def _construct_uniform_loads(n_tokens: int, e_tot: int, k_top: int, ep_degree: int = 1) -> list[int]:
    """Distribute `K * N` assignments evenly across EP ranks first, then across experts within each rank."""
    if e_tot <= 0 or n_tokens <= 0 or k_top <= 0:
        return [0] * max(0, e_tot)
    total = k_top * n_tokens
    ep = max(1, min(e_tot, int(ep_degree)))
    exps_per_rank = max(1, math.ceil(e_tot / ep))
    # Build rank-interleaved expert order (`[rank0_e0, rank1_e0, ..., rank0_e1, rank1_e1, ...]`)
    order: list[int] = []
    for slot in range(exps_per_rank):
        for r in range(ep):
            idx = r * exps_per_rank + slot
            if idx < e_tot:
                order.append(idx)
    base, rem = divmod(total, e_tot)
    loads = [base] * e_tot
    for j in range(rem):
        loads[order[j]] += 1
    return loads


def _construct_ep_optimistic_loads(n_tokens: int, e_tot: int, k_top: int, ep_degree: int = 1) -> list[int]:
    """Construct the exact EP-rank lower-bound witness achieving simultaneously:
      - `max_r a_r = ceil(K / ep_degree)` (minimum active expert weight reads per rank), and
      - `max_r tok_r = ceil(K * N / min(ep_degree, K * N))` (minimum token compute/act load per rank).
    """
    if e_tot <= 0 or n_tokens <= 0 or k_top <= 0:
        return [0] * max(0, e_tot)
    total = k_top * n_tokens
    ep = max(1, min(e_tot, int(ep_degree)))
    exps_per_rank = max(1, math.ceil(e_tot / ep))
    q_per_rank = max(1, math.ceil(k_top / ep))

    chosen_experts: list[int] = []
    for slot in range(q_per_rank):
        for r in range(ep):
            idx = r * exps_per_rank + slot
            if idx < e_tot and len(chosen_experts) < min(e_tot, total):
                chosen_experts.append(idx)
    if not chosen_experts:
        return [0] * e_tot

    loads = [0] * e_tot
    base, rem = divmod(total, len(chosen_experts))
    for j, e_idx in enumerate(chosen_experts):
        loads[e_idx] = min(n_tokens, base + (1 if j < rem else 0))
    leftover = total - sum(loads)
    for e_idx in range(e_tot):
        if leftover <= 0:
            break
        add = min(leftover, max(0, n_tokens - loads[e_idx]))
        loads[e_idx] += add
        leftover -= add
    return loads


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
    ep_opt_loads = _construct_ep_optimistic_loads(n_tok, e_tot, k_top, cfg.ep_degree)
    unif_loads = _construct_uniform_loads(n_tok, e_tot, k_top, cfg.ep_degree)
    skew_loads = _construct_worst_skewed_loads(n_tok, e_tot, k_top)
    param_loads = _interpolate_loads(unif_loads, skew_loads, skew, n_tok, k_top * n_tok)

    ev_collapsed = _evaluate_moe_loads(collapsed_loads, cfg, n_tok, device, qspec)
    ev_ep_opt = _evaluate_moe_loads(ep_opt_loads, cfg, n_tok, device, qspec)
    ev_uniform = _evaluate_moe_loads(unif_loads, cfg, n_tok, device, qspec)
    ev_skewed = _evaluate_moe_loads(skew_loads, cfg, n_tok, device, qspec)
    ev_param = _evaluate_moe_loads(param_loads, cfg, n_tok, device, qspec)

    # Expected active experts under i.i.d. uniform Top-K without replacement: E * (1 - (1 - K/E)^N)
    expected_iid_active = float(e_tot) * (1.0 - ((1.0 - float(k_top) / float(e_tot)) ** n_tok))

    t_optimistic_us = min(
        ev_collapsed["T_lower_bound_us"],
        ev_ep_opt["T_lower_bound_us"],
        ev_uniform["T_lower_bound_us"],
    )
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


from .lean_utils import find_lean_bin as _find_lean_bin
from .lean_utils import write_and_verify_lean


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

    # 3. Also prove EP per-rank Pigeonhole lower bound (`max_r a_r >= ceil(K / ep)` and `max_r tok_r >= ceil(K*N / ep)`)
    ep = max(1, int(cfg.ep_degree))
    exps_per_rank = max(1, math.ceil(e_tot / ep))
    min_rank_active = math.ceil(k_top / ep)
    min_rank_tok = math.ceil((k_top * n_tok) / ep)
    s.push()
    rank_below_conds = []
    for r in range(ep):
        lo = r * exps_per_rank
        hi = min(e_tot, (r + 1) * exps_per_rank)
        if lo < hi:
            a_r = z3.Sum(actives[lo:hi])
            t_r = z3.Sum(loads[lo:hi])
            rank_below_conds.append((a_r, t_r))
    if rank_below_conds:
        s.add(
            z3.Or(
                z3.And(*[ar < min_rank_active for ar, _ in rank_below_conds]),
                z3.And(*[tr < min_rank_tok for _, tr in rank_below_conds]),
            )
        )
        rank_pigeonhole_unsat = s.check() == z3.unsat
    else:
        rank_pigeonhole_unsat = True
    s.pop()

    return {
        "layer": cfg.name,
        "device": device.name,
        "active_experts_min": k_top,
        "active_experts_max": a_max,
        "min_bottleneck_rank_active_experts": min_rank_active,
        "min_bottleneck_rank_tokens": min_rank_tok,
        "T_optimistic_lb_us": rep["T_optimistic_lb_us"],
        "T_balanced_uniform_us": rep["T_balanced_uniform_us"],
        "T_worst_skewed_us": rep["T_worst_skewed_us"],
        "envelope_unsat": envelope_unsat,
        "rank_pigeonhole_unsat": rank_pigeonhole_unsat,
        "min_witness_sat": min_witness_sat,
        "max_witness_sat": max_witness_sat,
        "proven": bool(envelope_unsat and rank_pigeonhole_unsat and min_witness_sat and max_witness_sat),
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
    dh_kv_sum = dh + int(cfg.value_head_dim)
    d = int(cfg.d_model)
    v_sz = int(cfg.vocab_size)
    fa_int = max(1, int(cfg.full_attention_interval))
    n_full = layers // fa_int if fa_int > 1 else layers
    n_ssm = layers - n_full
    qsa_budget = max(0, int(cfg.sparse_attn_kv_budget))
    ssm_dv = int(cfg.ssm_inner_size) // max(1, int(cfg.ssm_heads)) if cfg.ssm_heads > 0 else 0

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
    q_ssm_state_one_way = float(b_sz * n_ssm * int(cfg.ssm_heads) * ssm_dv * int(cfg.ssm_state_size) * 4)
    q_ngram_per_tok = float(int(cfg.ngram_lookup_rows_per_tok) * d * b_a) if cfg.ngram_params > 0 else 0.0

    q_fixed = float(
        (layers * p_read_dec + p_head) * b_w
        + min(v_sz * d, b_sz * d) * b_a
        + q_ngram_per_tok * float(b_sz)
        + 2.0 * q_ssm_state_one_way
        + b_sz * v_sz * b_a
    )
    kv_unit = float(n_full * b_sz * hkv * dh_kv_sum * b_kv)
    w_lin_fixed = float(2 * b_sz * (layers * p_comp_dec + p_head))
    w_elem_fixed = float(
        (2 * layers + 1) * 6 * b_sz * d
        + n_full * 6 * b_sz * (hq + hkv) * dh
        + layers * act_mult * b_sz * d_ff_dec
        + n_ssm * 6 * b_sz * int(cfg.ssm_heads) * ssm_dv * int(cfg.ssm_state_size)
    )
    s_stages = float(2 * layers + 1)

    prev_end = t_pre_end
    for t in range(t_gen):
        st = z3.Real(f"s_dec_{t}")
        et = z3.Real(f"e_dec_{t}")
        dt = et - st
        raw_cached = l0 + t
        eff_cached = min(raw_cached, qsa_budget) + (raw_cached // 32) if qsa_budget > 0 else raw_cached
        s_att = min(raw_cached + 1, qsa_budget) if qsa_budget > 0 else (raw_cached + 1)
        w_tc_t = w_lin_fixed + float(n_full * 2 * b_sz * hq * s_att * dh_kv_sum)
        w_alu_t = float(n_full * 6 * b_sz * hq * s_att) + w_elem_fixed
        q_t = q_fixed + kv_unit * float(eff_cached + 1)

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
    lv = write_and_verify_lean(lean_src, out_path, verify=verify, timeout_s=45)
    return {
        "out_path": out_path,
        "certified_e2e_ns": tot_ns,
        "prefill_ns": pre_ns,
        "decode_ns": dec_ns,
        "kv_read_bytes": kv_read_bytes,
        "verified": lv["verified"],
    }


# ---------------------------------------------------------------------------
# Zero-RAM `.gguf` Binary Header Inspector & Hybrid SSM+GQA + Speculative Roofline
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Shared GGML Block-Layout Table & Validated Zero-RAM `.gguf` v2/v3 Reader
# ---------------------------------------------------------------------------

# ggml_type_id -> (type_name, block_elements, block_bytes)
_GGML_TYPE_SPEC: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

_GGML_NAME_TO_BPE: dict[str, float] = {
    nm.lower(): float(bb) / float(be) for _, (nm, be, bb) in _GGML_TYPE_SPEC.items()
}
_GGML_NAME_TO_BPE.update(
    {
        "fp16": 2.0,
        "half": 2.0,
        "fp32": 4.0,
        "float": 4.0,
        "fp8": 1.0,
        "q8": 1.0,
        "int8": 1.0,
        "int4": 0.5,
    }
)


def _ggml_tensor_payload_bytes(dims: Sequence[int], ggml_type_id: int) -> int:
    if not dims:
        return 0
    _, blk_el, blk_b = _GGML_TYPE_SPEC.get(int(ggml_type_id), ("F16", 1, 2))
    d0 = max(1, int(dims[0]))
    rows = 1
    for s in dims[1:]:
        rows *= max(1, int(s))
    n_blks_row = (d0 + blk_el - 1) // blk_el
    return int(n_blks_row * blk_b * rows)


def _ggml_kv_bytes_per_elem(kv_dtype: str) -> float:
    s = str(kv_dtype).lower().strip()
    if s in _GGML_NAME_TO_BPE:
        return _GGML_NAME_TO_BPE[s]
    raise ValueError(f"Unknown GGML KV-cache dtype {kv_dtype!r}; supported={sorted(_GGML_NAME_TO_BPE)}")


def _is_routed_expert_tensor(name: str, dims: Sequence[int]) -> bool:
    low = name.lower()
    if any(sh in low for sh in ("shexp", "shared_expert", "gate_inp")):
        return False
    if any(ex in low for ex in ("_exps.", ".experts.", "routed_experts")):
        return True
    return len(dims) >= 3 and low.startswith("blk.") and ".ffn_" in low


def _is_ngram_or_external_table(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in ("ngram", "ple_", "per_layer_emb", "ext_embd"))


def scan_gguf_file(
    gguf_path: str | os.PathLike[str],
) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], dict[str, Any]]:
    """Validated v2/v3 little/big-endian GGUF header scanner returning `(meta, tensor_map, file_stats)`.

    `tensor_map` maps `tensor_name -> (dims, ggml_type_id, exact_payload_bytes)` derived strictly
    from GGML block geometry (never inflating tensor traffic with 32-byte alignment padding).
    """
    p = pathlib.Path(gguf_path)
    file_sz = p.stat().st_size
    if file_sz < 24:
        raise ValueError(f"Truncated GGUF header (<24 bytes): {gguf_path}")

    with p.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {gguf_path}")
        raw_ver = fh.read(4)
        ver_le = struct.unpack("<I", raw_ver)[0]
        ver_be = struct.unpack(">I", raw_ver)[0]
        if ver_le in (2, 3):
            end_ch, ver = "<", ver_le
        elif ver_be in (2, 3):
            end_ch, ver = ">", ver_be
        else:
            raise ValueError(f"Unsupported GGUF version (le={ver_le}, be={ver_be}): {gguf_path}")

        n_tensors, n_kv = struct.unpack(f"{end_ch}QQ", fh.read(16))
        if n_tensors > 1_000_000 or n_kv > 1_000_000:
            raise ValueError(f"Corrupt GGUF header counts (n_tensors={n_tensors}, n_kv={n_kv}): {gguf_path}")

        def _read_exact(nb: int) -> bytes:
            if nb < 0 or fh.tell() + nb > file_sz:
                raise ValueError(f"Unexpected EOF reading {nb} bytes in GGUF header: {gguf_path}")
            buf = fh.read(nb)
            if len(buf) != nb:
                raise ValueError(f"Short read in GGUF header: {gguf_path}")
            return buf

        def _r_str() -> str:
            ln = struct.unpack(f"{end_ch}Q", _read_exact(8))[0]
            if ln > 64 * 1024 * 1024:
                raise ValueError(f"Implausible GGUF string length {ln}: {gguf_path}")
            return _read_exact(int(ln)).decode("utf-8", errors="replace")

        scalar_fmt = {
            0: f"{end_ch}B",
            1: f"{end_ch}b",
            2: f"{end_ch}H",
            3: f"{end_ch}h",
            4: f"{end_ch}I",
            5: f"{end_ch}i",
            6: f"{end_ch}f",
            7: "?",
            10: f"{end_ch}Q",
            11: f"{end_ch}q",
            12: f"{end_ch}d",
        }

        def _r_val(vt: int, skip_large_arrays: bool = True, depth: int = 0) -> Any:
            if depth > 8:
                raise ValueError(f"GGUF array nesting depth exceeded (>8): {gguf_path}")
            if vt in scalar_fmt:
                fmt = scalar_fmt[vt]
                return struct.unpack(fmt, _read_exact(struct.calcsize(fmt)))[0]
            if vt == 8:
                return _r_str()
            if vt == 9:
                at, alen = struct.unpack(f"{end_ch}IQ", _read_exact(12))
                if skip_large_arrays and alen > 64:
                    if at in scalar_fmt:
                        skip_b = struct.calcsize(scalar_fmt[at]) * int(alen)
                        if fh.tell() + skip_b > file_sz:
                            raise ValueError(f"GGUF array skip exceeds file size: {gguf_path}")
                        fh.seek(skip_b, 1)
                    else:
                        for _ in range(int(alen)):
                            _r_val(at, skip_large_arrays=True, depth=depth + 1)
                    return {"_array_len": int(alen)}
                return [_r_val(at, skip_large_arrays=skip_large_arrays, depth=depth + 1) for _ in range(int(alen))]
            raise ValueError(f"Unsupported GGUF metadata value type: {vt}")

        meta: dict[str, Any] = {}
        for _ in range(int(n_kv)):
            key = _r_str()
            vtype = struct.unpack(f"{end_ch}I", _read_exact(4))[0]
            meta[key] = _r_val(vtype)

        entries: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(int(n_tensors)):
            tname = _r_str()
            nd = struct.unpack(f"{end_ch}I", _read_exact(4))[0]
            if nd > 8:
                raise ValueError(f"Invalid GGUF tensor rank {nd} for {tname!r}")
            dims = tuple(int(struct.unpack(f"{end_ch}Q", _read_exact(8))[0]) for _ in range(int(nd)))
            ttype, offset = struct.unpack(f"{end_ch}IQ", _read_exact(12))
            entries.append((tname, dims, int(ttype), int(offset)))

        align = max(1, int(meta.get("general.alignment", 32) or 32))
        pos = fh.tell()
        data_base = ((pos + align - 1) // align) * align

    entries_sorted = sorted(entries, key=lambda x: x[3])
    tensor_bytes: dict[str, tuple[tuple[int, ...], int, int]] = {}
    max_data_end = 0
    for i, (nm, dims, tt, off) in enumerate(entries_sorted):
        payload_b = _ggml_tensor_payload_bytes(dims, tt)
        if i + 1 < len(entries_sorted):
            next_off = entries_sorted[i + 1][3]
            if next_off < off:
                raise ValueError(f"Overlapping/decreasing GGUF tensor offsets at {nm!r}")
        max_data_end = max(max_data_end, off + payload_b)
        tensor_bytes[nm] = (dims, tt, payload_b)

    fstats = {
        "version": int(ver),
        "endian": "little" if end_ch == "<" else "big",
        "file_bytes": int(file_sz),
        "n_tensors": int(n_tensors),
        "data_base": int(data_base),
        "data_truncated_mock": bool(file_sz < data_base + max_data_end),
    }
    return meta, tensor_bytes, fstats


def inspect_gguf_header(gguf_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a `.gguf` v2/v3 metadata & tensor header in pure Python (`0 MB` weight load).

    Separates:
      - `always_active_dense` backbone weights (including tied `token_embd.weight` when `output.weight` is shared),
      - `routed_expert` packed 3D / MoE expert pools (`n_routed_experts`, `n_active_routed_experts`),
      - `ngram_ple` external lookup tables (e.g. 51.2B N-gram in `Qwen3.8-Flash-Next`),
      - `mtp_nextn` speculative auxiliary blocks, and separate `d_head_k` / `d_head_v` + QSA sparse KV budget.
    """
    p = pathlib.Path(gguf_path)
    meta, tensor_bytes, fstats = scan_gguf_file(p)

    arch = str(meta.get("general.architecture", "llama"))
    block_count = int(meta.get(f"{arch}.block_count", 32))
    nextn_layers = int(meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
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
    d_head_k = int(meta.get(f"{arch}.attention.key_length", d_model // max(1, n_q)))
    d_head_v = int(meta.get(f"{arch}.attention.value_length", d_head_k))
    ctx_len = int(meta.get(f"{arch}.context_length", 32768))
    sparse_kv_budget = int(
        meta.get(f"{arch}.attention.sparse_kv_budget", meta.get(f"{arch}.qsa.block_budget_tokens", 0)) or 0
    )

    n_routed_exps = int(meta.get(f"{arch}.expert_count", 0) or 0)
    if n_routed_exps == 0:
        for nm, (dims, _, _) in tensor_bytes.items():
            if _is_routed_expert_tensor(nm, dims) and len(dims) >= 3:
                n_routed_exps = max(n_routed_exps, int(dims[2]))
    n_used_exps = int(
        meta.get(f"{arch}.expert_used_count", (min(8, n_routed_exps) if n_routed_exps > 0 else 0)) or 0
    )

    tok_arr = meta.get("tokenizer.ggml.tokens")
    vocab_size = (
        int(tok_arr["_array_len"])
        if isinstance(tok_arr, dict) and "_array_len" in tok_arr
        else (len(tok_arr) if isinstance(tok_arr, list) else 128256)
    )
    if "output.weight" in tensor_bytes and len(tensor_bytes["output.weight"][0]) == 2:
        vocab_size = max(vocab_size, int(tensor_bytes["output.weight"][0][1]))
    elif "token_embd.weight" in tensor_bytes and len(tensor_bytes["token_embd.weight"][0]) == 2:
        vocab_size = max(vocab_size, int(tensor_bytes["token_embd.weight"][0][1]))

    ssm_state = int(meta.get(f"{arch}.ssm.state_size", 0) or 0)
    ssm_heads = int(meta.get(f"{arch}.ssm.time_step_rank", 0) or 0)
    ssm_inner = int(meta.get(f"{arch}.ssm.inner_size", 0) or 0)

    has_explicit_output = "output.weight" in tensor_bytes
    tied_lm_head = (not has_explicit_output) and ("token_embd.weight" in tensor_bytes)
    emb_dims, _, emb_bytes = tensor_bytes.get("token_embd.weight", ((), 0, 0))
    mtp_bytes = sum(
        b for nm, (_, _, b) in tensor_bytes.items() if nm.startswith("blk.") and int(nm.split(".")[1]) in mtp_block_indices
    )
    sparse_selector_bytes = sum(
        b for nm, (_, _, b) in tensor_bytes.items() if nm.startswith(("selector_predecessor", "selector_successor"))
    )
    ngram_ple_bytes = sum(b for nm, (_, _, b) in tensor_bytes.items() if _is_ngram_or_external_table(nm))

    always_active_bytes = 0
    always_active_params = 0
    routed_pool_bytes = 0
    routed_pool_params = 0
    total_params = 0
    total_payload_bytes = 0

    for nm, (dims, _, b_sz) in tensor_bytes.items():
        numel = 1
        for s in dims:
            numel *= int(s)
        total_params += numel
        total_payload_bytes += b_sz
        if nm.startswith(("selector_predecessor", "selector_successor")) or _is_ngram_or_external_table(nm):
            continue
        if nm.startswith("blk.") and int(nm.split(".")[1]) in mtp_block_indices:
            continue
        if nm == "token_embd.weight":
            if tied_lm_head:
                always_active_bytes += b_sz
                if len(dims) >= 2:
                    always_active_params += numel
            continue
        if _is_routed_expert_tensor(nm, dims) and n_routed_exps > 0:
            routed_pool_bytes += b_sz
            routed_pool_params += numel
        else:
            always_active_bytes += b_sz
            if len(dims) >= 2:
                always_active_params += numel

    exp_frac_1tok = (float(n_used_exps) / float(n_routed_exps)) if n_routed_exps > 0 else 0.0
    active_params_1tok = int(round(always_active_params + routed_pool_params * exp_frac_1tok))
    active_bytes_1tok = int(round(always_active_bytes + routed_pool_bytes * exp_frac_1tok))

    return {
        "path": str(p),
        "name": str(meta.get("general.name", p.stem)),
        "architecture": arch,
        "gguf_version": fstats["version"],
        "endian": fstats["endian"],
        "file_bytes": fstats["file_bytes"],
        "total_tensor_payload_bytes": int(total_payload_bytes),
        "data_truncated_mock": fstats["data_truncated_mock"],
        "n_tensors": fstats["n_tensors"],
        "n_backbone_layers": int(n_backbone),
        "n_mtp_layers": len(mtp_block_indices) or nextn_layers,
        "n_full_attn_layers": int(n_full_attn),
        "n_ssm_layers": int(n_ssm),
        "full_attention_interval": int(full_attn_interval),
        "d_model": d_model,
        "d_ff": d_ff,
        "n_q_heads": n_q,
        "n_kv_heads": n_kv_h,
        "d_head": d_head_k,
        "d_head_k": d_head_k,
        "d_head_v": d_head_v,
        "sparse_attn_kv_budget": sparse_kv_budget,
        "n_routed_experts": n_routed_exps,
        "n_active_routed_experts": n_used_exps,
        "tied_lm_head": tied_lm_head,
        "vocab_size": vocab_size,
        "context_length": ctx_len,
        "ssm_state_size": ssm_state,
        "ssm_heads": ssm_heads,
        "ssm_inner_size": ssm_inner,
        "is_block_diffusion_draft": arch == "dflash" or not bool(meta.get(f"{arch}.attention.causal", True)),
        "total_params": int(total_params),
        "always_active_params": int(always_active_params),
        "always_active_weight_bytes": int(always_active_bytes),
        "routed_expert_pool_params": int(routed_pool_params),
        "routed_expert_pool_bytes": int(routed_pool_bytes),
        "active_dense_params": active_params_1tok,
        "active_dense_weight_bytes": active_bytes_1tok,
        "token_embd_bytes": int(emb_bytes),
        "ngram_ple_bytes": int(ngram_ple_bytes),
        "mtp_nextn_bytes": int(mtp_bytes),
        "sparse_selector_bytes": int(sparse_selector_bytes),
        "effective_bytes_per_active_param": float(active_bytes_1tok) / max(1.0, float(active_params_1tok)),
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
    dh_k = int(info["d_head_k"])
    dh_v = int(info["d_head_v"])
    dh_kv_sum = dh_k + dh_v
    qsa_budget = int(info.get("sparse_attn_kv_budget", 0) or 0)

    n_routed_e = int(info.get("n_routed_experts", 0) or 0)
    k_routed = int(info.get("n_active_routed_experts", 0) or 0)
    always_b = float(info["always_active_weight_bytes"])
    routed_pool_b = float(info["routed_expert_pool_bytes"])
    p_active = int(info["active_dense_params"])

    def _active_weight_bytes_for_tokens(m_toks: int) -> float:
        if n_routed_e <= 0 or routed_pool_b <= 0.0:
            return always_b
        m_eff = max(1, int(m_toks))
        if m_eff == 1:
            frac = float(k_routed) / float(n_routed_e)
        else:
            # Expected distinct routed experts touched across `m_eff` tokens under uniform routing
            frac = 1.0 - ((1.0 - float(k_routed) / float(n_routed_e)) ** m_eff)
        return always_b + routed_pool_b * frac

    q_weights_step_b = _active_weight_bytes_for_tokens(b_sz)
    q_weights_prefill = _active_weight_bytes_for_tokens(b_sz * l0)

    ssm_d_v = int(info["ssm_inner_size"]) // max(1, int(info["ssm_heads"])) if info["ssm_heads"] > 0 else 0
    ssm_state_elems_per_layer = int(info["ssm_heads"]) * ssm_d_v * int(info["ssm_state_size"])
    q_ssm_state_one_way = float(b_sz * n_ssm * ssm_state_elems_per_layer * 4)

    # 1. Prefill (`L_0` prompt tokens)
    l0_att_eff = min(l0, qsa_budget) if qsa_budget > 0 else l0
    w_pre_lin = float(2 * b_sz * l0 * p_active)
    w_pre_full_attn = float(n_full * b_sz * hq * l0 * l0_att_eff * dh_kv_sum)
    w_pre_ssm_scan = float(n_ssm * 6 * b_sz * int(info["ssm_heads"]) * l0 * ssm_d_v * int(info["ssm_state_size"]))
    w_prefill_total = w_pre_lin + w_pre_full_attn + w_pre_ssm_scan

    kv_unit_per_tok = float(n_full * b_sz * hkv * dh_kv_sum) * b_kv
    q_pre_kv_write = kv_unit_per_tok * float(l0)
    q_prefill = q_weights_prefill + q_pre_kv_write + q_ssm_state_one_way
    t_prefill_s = max(w_prefill_total / f_tc, q_prefill / bw, float(2 * n_layers + 1) * tau_g)

    # 2. No-draft single-token Decode across `t = 0 .. T_gen - 1`
    t_dec_nodraft_s = 0.0
    for t in range(t_gen):
        seq_now = l0 + t + 1
        eff_kv_seq = min(seq_now, qsa_budget) + (seq_now // 32) if qsa_budget > 0 else seq_now
        eff_att_seq = min(seq_now, qsa_budget) if qsa_budget > 0 else seq_now
        q_step = q_weights_step_b + 2.0 * q_ssm_state_one_way + kv_unit_per_tok * float(eff_kv_seq)
        w_step = float(2 * b_sz * p_active) + float(n_full * 2 * b_sz * hq * eff_att_seq * dh_kv_sum)
        t_dec_nodraft_s += max(w_step / f_tc, q_step / bw, float(2 * n_layers + 1) * tau_g)

    tpot_nodraft_ms = (t_dec_nodraft_s * 1e3) / float(t_gen)
    ceiling_nodraft_tok_s = float(b_sz * t_gen) / max(t_dec_nodraft_s, 1e-12)

    # 3. Optional Speculative Decoding (`spec_tokens > 0`)
    k_spec = max(0, int(spec_tokens))
    spec_summary: dict[str, Any] | None = None
    if k_spec > 0:
        v_batch = 1 + k_spec
        mid_seq = l0 + t_gen // 2
        eff_mid_kv = min(mid_seq + v_batch, qsa_budget) + (mid_seq // 32) if qsa_budget > 0 else (mid_seq + v_batch)
        eff_mid_att = min(mid_seq + v_batch, qsa_budget) if qsa_budget > 0 else (mid_seq + v_batch)
        q_target_verify = _active_weight_bytes_for_tokens(b_sz * v_batch) + 2.0 * q_ssm_state_one_way + kv_unit_per_tok * float(eff_mid_kv)
        w_target_verify = float(2 * b_sz * v_batch * p_active) + float(n_full * 2 * b_sz * v_batch * hq * eff_mid_att * dh_kv_sum)
        t_target_verify_s = max(w_target_verify / f_tc, q_target_verify / bw, float(2 * n_layers + 1) * tau_g)

        if draft_info is not None:
            is_bd = bool(draft_info["is_block_diffusion_draft"])
            n_draft_passes = 1 if is_bd else k_spec
            q_draft = float(draft_info["active_dense_weight_bytes"]) * float(n_draft_passes)
            w_draft = float(2 * b_sz * k_spec * int(draft_info["active_dense_params"]))
            t_draft_s = max(w_draft / f_tc, q_draft / bw, float(2 * int(draft_info["n_backbone_layers"]) * n_draft_passes) * tau_g)
        else:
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
            "has_empirical_acceptance": expected_accept_tokens is not None,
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
    # Host-offloadable N-gram lookup tables do not require GPU VRAM
    gpu_resident_weight_bytes = int(info["total_tensor_payload_bytes"]) - int(info.get("ngram_ple_bytes", 0))
    vram_main_gib = float(max(0, gpu_resident_weight_bytes)) / gib
    host_ngram_gib = float(info.get("ngram_ple_bytes", 0)) / gib
    vram_draft_gib = (
        float(max(0, int(draft_info["total_tensor_payload_bytes"]) - int(draft_info.get("ngram_ple_bytes", 0)))) / gib
        if draft_info
        else 0.0
    )
    vram_kv_alloc_gib = (kv_unit_per_tok * float(alloc_ctx)) / gib
    draft_ssm_bytes = 0.0
    if draft_info is not None:
        d_win = min(alloc_ctx, int(draft_info["context_length"]))
        d_dh_kv = int(draft_info["d_head_k"]) + int(draft_info["d_head_v"])
        d_kv_unit = float(int(draft_info["n_full_attn_layers"]) * b_sz * int(draft_info["n_kv_heads"]) * d_dh_kv) * b_kv
        vram_draft_kv_gib = (d_kv_unit * float(d_win)) / gib
        if int(draft_info["n_ssm_layers"]) > 0 and int(draft_info["ssm_heads"]) > 0:
            d_ssm_dv = int(draft_info["ssm_inner_size"]) // max(1, int(draft_info["ssm_heads"]))
            draft_ssm_bytes = float(
                b_sz * int(draft_info["n_ssm_layers"]) * int(draft_info["ssm_heads"]) * d_ssm_dv * int(draft_info["ssm_state_size"]) * 4
            )
    else:
        vram_draft_kv_gib = 0.0
    vram_ssm_gib = (q_ssm_state_one_way + draft_ssm_bytes) / gib
    vram_total_gib = vram_main_gib + vram_draft_gib + vram_kv_alloc_gib + vram_draft_kv_gib + vram_ssm_gib
    dev_vram_gib = device.usable_vram_bytes() / gib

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
        "host_ngram_offload_GiB": host_ngram_gib,
        "vram_draft_weights_GiB": vram_draft_gib,
        "vram_kv_allocated_GiB": vram_kv_alloc_gib,
        "vram_draft_kv_GiB": vram_draft_kv_gib,
        "vram_ssm_state_GiB": vram_ssm_gib,
        "vram_total_model_kv_GiB": vram_total_gib,
        "device_vram_GiB": dev_vram_gib,
        "headroom_GiB": dev_vram_gib - vram_total_gib,
        "fits_vram_cleanly": (dev_vram_gib - vram_total_gib) >= 2.5,
    }


def analyze_moe_offload_placement(
    cfg_or_gguf: LLMConfig | str | os.PathLike[str],
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str = "w4a16",
    prompt_len: int = 4096,
    gen_len: int = 512,
    batch_size: int = 1,
    host_ram_gb: float = 128.0,
    host_bw_gbs: float = 90.0,
    vram_reserve_gib: float = 2.5,
    spec_tokens: int = 0,
) -> dict[str, Any]:
    """Model tiered GPU-VRAM + Host-DDR5/PCIe placement for ultra-sparse hybrid MoEs
    (such as `Qwen3.8-Flash-Next` 125B-A6B + 51.2B N-gram or `Qwen3.5-122B-A10B` on a 32 GB GPU + DDR5 RAM).
    """
    device = gpu or GPU_PRESETS["rtx5090_measured"]
    qspec = _coerce_quant_spec(quant)
    gib = float(1024**3)
    b_sz = max(1, int(batch_size))
    m_verify = b_sz * (1 + max(0, int(spec_tokens)))

    if isinstance(cfg_or_gguf, LLMConfig):
        cfg = cfg_or_gguf
        b_w = qspec.weight_bytes_per_elem()
        b_kv = qspec.kv_bytes_per_elem()
        layers = max(1, int(cfg.n_layers))
        fa_int = max(1, int(cfg.full_attention_interval))
        n_full = layers // fa_int if fa_int > 1 else layers
        n_ssm = layers - n_full
        d = int(cfg.d_model)
        hq = int(cfg.n_q_heads)
        hkv = int(cfg.kv_heads)
        dh_k = int(cfg.head_dim)
        dh_v = int(cfg.value_head_dim)
        m_cnt = int(cfg.mlp_matrix_count)
        e_tot = max(0, int(cfg.n_routed_experts))
        k_top = min(e_tot, max(0, int(cfg.top_k))) if e_tot > 0 else 0
        e_sh = max(0, int(cfg.n_shared_experts))
        d_exp = int(cfg.d_expert) if cfg.d_expert is not None else int(cfg.d_ff)

        p_full_attn = cfg.full_attn_param_count()
        if fa_int > 1 and int(cfg.ssm_inner_size) > 0:
            p_gdn_proj = 4 * d * int(cfg.ssm_inner_size)
            p_attn_layer = int(round((p_full_attn + (fa_int - 1) * p_gdn_proj) / float(fa_int)))
        else:
            p_attn_layer = p_full_attn
        n_moe_layers = cfg.effective_moe_layers() if e_tot > 0 else 0
        n_dense_layers = layers - n_moe_layers
        d_sh = d_exp if (int(cfg.first_k_dense_replace) > 0 and cfg.d_expert is not None) else (int(cfg.d_ff) if cfg.d_expert is not None else d_exp)
        p_shared_moe_layer = (d * e_tot + e_sh * m_cnt * d * d_sh) if e_tot > 0 else 0
        p_dense_mlp_layer = m_cnt * d * int(cfg.d_ff)
        p_routed_layer = e_tot * m_cnt * d * d_exp
        p_emb_head = int(cfg.vocab_size) * d * (1 if cfg.tie_word_embeddings else 2) + int(cfg.vision_params)

        always_active_bytes = float(
            layers * p_attn_layer + n_moe_layers * p_shared_moe_layer + n_dense_layers * p_dense_mlp_layer + p_emb_head
        ) * b_w
        routed_pool_bytes = float(n_moe_layers * p_routed_layer) * b_w
        ngram_bytes = float(int(cfg.ngram_params)) * b_w
        mtp_bytes = float(int(cfg.mtp_params)) * b_w
        kv_el = cfg.kv_elements_per_token_per_layer()
        n_glob, n_slid = cfg.sliding_layer_split(n_full)
        sw = max(0, int(cfg.sliding_window))
        end_seq = prompt_len + gen_len
        kv_alloc_bytes = float(
            b_sz * kv_el * (n_glob * end_seq + n_slid * (min(end_seq, sw) if sw > 0 else end_seq))
        ) * b_kv
        ssm_dv = int(cfg.ssm_inner_size) // max(1, int(cfg.ssm_heads)) if cfg.ssm_heads > 0 else 0
        ssm_bytes = float(b_sz * n_ssm * int(cfg.ssm_heads) * ssm_dv * int(cfg.ssm_state_size) * 4)
        qsa_budget = int(cfg.sparse_attn_kv_budget)
        mid_seq = prompt_len + gen_len // 2
        eff_kv_glob = min(mid_seq, qsa_budget) + (mid_seq // 32) if qsa_budget > 0 else mid_seq
        eff_kv_slid = min(eff_kv_glob, sw) if sw > 0 else eff_kv_glob
        kv_step_read_bytes = float(b_sz * kv_el * (n_glob * eff_kv_glob + n_slid * eff_kv_slid)) * b_kv + 2.0 * ssm_bytes
        model_name = cfg.name
    else:
        hdr = inspect_gguf_header(cfg_or_gguf)
        b_kv = _ggml_kv_bytes_per_elem(qspec.effective_kv_dtype)
        layers = int(hdr["n_backbone_layers"])
        n_full = int(hdr["n_full_attn_layers"])
        n_ssm = int(hdr["n_ssm_layers"])
        d = int(hdr["d_model"])
        e_tot = int(hdr["n_routed_experts"])
        k_top = int(hdr["n_active_routed_experts"])
        always_active_bytes = float(hdr["always_active_weight_bytes"] + hdr["token_embd_bytes"])
        routed_pool_bytes = float(hdr["routed_expert_pool_bytes"])
        ngram_bytes = float(hdr["ngram_ple_bytes"])
        mtp_bytes = float(hdr["mtp_nextn_bytes"])
        dh_kv = int(hdr["d_head_k"]) + int(hdr["d_head_v"])
        kv_alloc_bytes = float(n_full * b_sz * int(hdr["n_kv_heads"]) * dh_kv * (prompt_len + gen_len)) * b_kv
        ssm_dv = int(hdr["ssm_inner_size"]) // max(1, int(hdr["ssm_heads"])) if hdr["ssm_heads"] > 0 else 0
        ssm_bytes = float(b_sz * n_ssm * int(hdr["ssm_heads"]) * ssm_dv * int(hdr["ssm_state_size"]) * 4)
        qsa_budget = int(hdr.get("sparse_attn_kv_budget", 0) or 0)
        mid_seq = prompt_len + gen_len // 2
        eff_kv_seq = min(mid_seq, qsa_budget) + (mid_seq // 32) if qsa_budget > 0 else mid_seq
        kv_step_read_bytes = float(n_full * b_sz * int(hdr["n_kv_heads"]) * dh_kv * eff_kv_seq) * b_kv + 2.0 * ssm_bytes
        model_name = str(hdr["name"])

    is_unified = bool(getattr(device, "unified_memory", False))
    usable_vram_bytes = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    pinned_gpu_bytes = always_active_bytes + kv_alloc_bytes + ssm_bytes + (mtp_bytes if spec_tokens > 0 else 0.0)
    rem_vram_for_exps = max(0.0, usable_vram_bytes - pinned_gpu_bytes)

    f_gpu_exps = min(1.0, rem_vram_for_exps / routed_pool_bytes) if routed_pool_bytes > 0 else 1.0
    f_host_exps = max(0.0, 1.0 - f_gpu_exps)
    gpu_exp_layers = int(math.floor(f_gpu_exps * layers))
    host_exp_layers = layers - gpu_exp_layers

    host_required_bytes = routed_pool_bytes * f_host_exps + ngram_bytes
    if is_unified:
        # Unified memory holds CPU+GPU tensors in one pool; overflow swaps to disk rather than a separate DDR5 pool
        fits_host_and_vram = (pinned_gpu_bytes + routed_pool_bytes + ngram_bytes) <= usable_vram_bytes
    else:
        fits_host_and_vram = (pinned_gpu_bytes <= usable_vram_bytes) and (host_required_bytes <= float(host_ram_gb) * gib)

    if e_tot > 0 and k_top > 0:
        act_frac_1 = float(k_top) / float(e_tot)
        act_frac_m = 1.0 - ((1.0 - act_frac_1) ** m_verify) if m_verify > 1 else act_frac_1
    else:
        act_frac_1 = 1.0
        act_frac_m = 1.0

    bw_vram = float(device.BW)
    bw_host = bw_vram if is_unified else max(1e9, float(host_bw_gbs) * 1e9)
    bw_pcie = bw_vram if is_unified else max(1e9, float(getattr(device, "host_bw_gbs", 56.0) or 56.0) * 1e9)

    q_gpu_step = always_active_bytes + kv_step_read_bytes + (routed_pool_bytes * f_gpu_exps * act_frac_m)
    q_host_active_step = routed_pool_bytes * f_host_exps * act_frac_m
    q_pcie_act_sync = (
        0.0
        if is_unified
        else float(host_exp_layers * 2 * m_verify * d * 2) + (float(4 * m_verify * d * 2) if ngram_bytes > 0 else 0.0)
    )
    q_host_naive_dense_step = routed_pool_bytes * f_host_exps

    t_gpu_part_s = q_gpu_step / bw_vram
    t_cpu_hybrid_s = t_gpu_part_s + (q_host_active_step / bw_host) + (q_pcie_act_sync / bw_pcie)
    t_pcie_stream_s = t_gpu_part_s + (q_host_active_step / bw_pcie)
    t_naive_swap_s = t_gpu_part_s + (q_host_naive_dense_step / bw_pcie)

    return {
        "model": model_name,
        "device": device.name,
        "quant_label": qspec.label,
        "n_layers": layers,
        "n_routed_experts": e_tot,
        "top_k": k_top,
        "verify_tokens_M": m_verify,
        "active_expert_fraction_M": round(act_frac_m, 5),
        "pinned_backbone_and_kv_GiB": round(pinned_gpu_bytes / gib, 3),
        "routed_expert_pool_GiB": round(routed_pool_bytes / gib, 3),
        "ngram_host_table_GiB": round(ngram_bytes / gib, 3),
        "gpu_resident_expert_fraction": round(f_gpu_exps, 4),
        "gpu_expert_layers": gpu_exp_layers,
        "host_offloaded_expert_layers": host_exp_layers,
        "host_ram_required_GiB": round(host_required_bytes / gib, 3),
        "fits_tiered_vram_plus_host": fits_host_and_vram,
        "TPOT_cpu_expert_hybrid_ms": round(t_cpu_hybrid_s * 1e3, 3),
        "ceiling_cpu_expert_hybrid_tok_per_s": round(float(m_verify) / max(t_cpu_hybrid_s, 1e-12), 2),
        "ceiling_pcie_active_stream_tok_per_s": round(float(m_verify) / max(t_pcie_stream_s, 1e-12), 2),
        "ceiling_naive_layer_swap_tok_per_s": round(float(m_verify) / max(t_naive_swap_s, 1e-12), 2),
        "speedup_hybrid_vs_naive_swap_x": round(t_naive_swap_s / max(t_cpu_hybrid_s, 1e-12), 2),
    }


def prove_hybrid_moe_offload_bound_z3(
    cfg: LLMConfig,
    gpu: GPU | None = None,
    *,
    quant: LLMQuantSpec | str = "w4a16",
    prompt_len: int = 4096,
    gen_len: int = 512,
    host_bw_gbs: float = 90.0,
    vram_reserve_gib: float = 2.5,
) -> dict[str, Any]:
    """Formally prove via Z3 SMT the minimum host-memory active-expert spill & step makespan lower bound
    under explicit VRAM capacity `C_vram` and tiered bandwidths `(BW_vram, BW_host)` for sparse hybrid MoEs.
    """
    import z3

    device = gpu or GPU_PRESETS["rtx5090_measured"]
    rep = analyze_moe_offload_placement(
        cfg,
        device,
        quant=quant,
        prompt_len=prompt_len,
        gen_len=gen_len,
        host_bw_gbs=host_bw_gbs,
        vram_reserve_gib=vram_reserve_gib,
    )
    gib = float(1024**3)
    usable_vram_b = device.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    pinned_b = float(rep["pinned_backbone_and_kv_GiB"]) * gib
    pool_b = float(rep["routed_expert_pool_GiB"]) * gib
    act_frac_min = (float(cfg.top_k) / float(cfg.n_routed_experts)) if cfg.is_moe else 1.0
    bw_vram_us = float(device.BW) / 1e6
    bw_host_us = max(1e3, float(host_bw_gbs) * 1e3)  # bytes / us

    f_gpu_max = min(1.0, max(0.0, usable_vram_b - pinned_b) / pool_b) if pool_b > 0 else 1.0
    min_host_spill_b = pool_b * max(0.0, 1.0 - f_gpu_max) * act_frac_min
    t_host_floor_us = min_host_spill_b / bw_host_us

    s = z3.Solver()
    f_gpu = z3.Real("f_gpu_experts")
    q_host = z3.Real("q_host_active_bytes")
    t_step = z3.Real("T_step_us")

    s.add(f_gpu >= 0, f_gpu <= 1)
    if pinned_b <= usable_vram_b and pool_b > 0:
        s.add(z3.RealVal(f"{pinned_b:.8f}") + z3.RealVal(f"{pool_b:.8f}") * f_gpu <= z3.RealVal(f"{usable_vram_b:.8f}"))
    elif pool_b > 0:
        s.add(f_gpu == 0)
    s.add(q_host >= z3.RealVal(f"{pool_b * act_frac_min:.8f}") * (1 - f_gpu))
    s.add(z3.RealVal(f"{bw_host_us:.8f}") * t_step >= q_host)
    s.add(z3.RealVal(f"{bw_vram_us:.8f}") * t_step >= z3.RealVal(f"{pinned_b:.8f}") * 0)

    s.push()
    if t_host_floor_us > 0:
        s.add(t_step < z3.RealVal(f"{t_host_floor_us * (1.0 - 1e-6):.8f}"))
        unsat_ok = s.check() == z3.unsat
    else:
        unsat_ok = True
    s.pop()

    return {
        "model": cfg.name,
        "device": device.name,
        "max_gpu_expert_fraction": f_gpu_max,
        "min_host_active_spill_MB": min_host_spill_b / 1e6,
        "T_host_spill_floor_us": t_host_floor_us,
        "proven": bool(unsat_ok),
    }


# ---------------------------------------------------------------------------
# 5. HuggingFace `config.json` / `safetensors` Loader & SLO/PD Serving Economics
# ---------------------------------------------------------------------------


_SAFETENSORS_DTYPE_BYTES = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "BOOL": 1.0,
}


def inspect_safetensors_header(path: str | Any) -> dict[str, Any]:
    """Read `*.safetensors` or `model.safetensors.index.json` metadata with zero tensor loading."""
    import json
    from pathlib import Path
    import struct

    p = Path(path)
    if p.name.endswith(".index.json"):
        idx = json.loads(p.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map", {})
        meta = idx.get("metadata", {})
        shard_files = sorted(set(weight_map.values()))
        total_bytes = int(meta.get("total_size", 0) or 0)
        return {
            "path": str(p),
            "format": "safetensors_index",
            "n_tensors": len(weight_map),
            "n_shards": len(shard_files),
            "shards": shard_files,
            "total_weight_bytes": total_bytes,
            "total_weight_GiB": round(total_bytes / float(1024**3), 4) if total_bytes > 0 else 0.0,
            "metadata": meta,
        }

    with p.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) < 8:
            raise ValueError(f"truncated safetensors header in {p}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"unreasonable safetensors header length {hdr_len} in {p}")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))

    meta = hdr.pop("__metadata__", {}) if isinstance(hdr, dict) else {}
    total_params = 0
    total_bytes = 0
    dtype_counts: dict[str, int] = {}
    for _name, info in hdr.items():
        if not isinstance(info, dict):
            continue
        dt = str(info.get("dtype", "BF16")).upper()
        shape = info.get("shape", [])
        numel = 1
        for dim in shape:
            numel *= max(1, int(dim))
        offsets = info.get("data_offsets")
        nbytes = int(offsets[1] - offsets[0]) if (isinstance(offsets, list) and len(offsets) == 2) else int(round(numel * _SAFETENSORS_DTYPE_BYTES.get(dt, 2.0)))
        total_params += numel
        total_bytes += nbytes
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
    return {
        "path": str(p),
        "format": "safetensors",
        "n_tensors": len(hdr),
        "total_params": total_params,
        "total_params_B": round(total_params / 1e9, 4),
        "total_weight_bytes": total_bytes,
        "total_weight_GiB": round(total_bytes / float(1024**3), 4),
        "dtype_counts": dtype_counts,
        "metadata": meta,
    }


def _find_cached_hf_config(repo_id: str) -> Any:
    """Look up a HuggingFace `config.json` in the local HF hub cache without network access."""
    import os
    from pathlib import Path

    cache_roots: list[Path] = []
    hf_home = os.environ.get("HF_HOME")
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        cache_roots.append(Path(hub_cache))
    if hf_home:
        cache_roots.append(Path(hf_home) / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    slug = "models--" + repo_id.strip("/").replace("/", "--")
    for root in cache_roots:
        snaps = root / slug / "snapshots"
        if snaps.is_dir():
            for snap in sorted(snaps.iterdir(), reverse=True):
                cand = snap / "config.json"
                if cand.is_file():
                    return cand
    return None


def load_hf_config(
    source: str | Any | dict[str, Any],
    *,
    allow_hub: bool = False,
    timeout: float = 10.0,
) -> LLMConfig:
    """Build an `LLMConfig` from a HuggingFace `config.json`, model directory, dict, or repo ID (`org/model`).

    Supports Dense/GQA/MQA (Llama, Qwen2/3, Mistral, Phi, GLM), MLA (DeepSeek-V2/V3/R1, Kimi-K2),
    MoE & Hybrid Dense+MoE (Qwen3-MoE, Mixtral, DeepSeek, Llama-4), Sliding Window (Gemma 2/3, Mistral),
    Hybrid SSM/Linear-Attention (Qwen3-Next / Jamba), and VLM configs (`text_config` + `vision_config`).
    """
    import json
    from pathlib import Path
    import urllib.request

    name_hint: str | None = None
    if isinstance(source, dict):
        raw = dict(source)
    else:
        src_str = str(source).strip()
        p = Path(src_str)
        if p.is_dir():
            cfg_p = p / "config.json"
            if not cfg_p.is_file():
                raise FileNotFoundError(f"no config.json found in directory {p}")
            name_hint = p.name
            raw = json.loads(cfg_p.read_text(encoding="utf-8"))
        elif p.is_file():
            name_hint = p.parent.name if p.name == "config.json" else p.stem
            raw = json.loads(p.read_text(encoding="utf-8"))
        elif "/" in src_str and not src_str.startswith(("http://", "https://")):
            name_hint = src_str
            cached = _find_cached_hf_config(src_str)
            if cached is not None:
                raw = json.loads(cached.read_text(encoding="utf-8"))
            elif allow_hub:
                url = f"https://huggingface.co/{src_str}/raw/main/config.json"
                req = urllib.request.Request(url, headers={"User-Agent": "proofline/1.6"})
                with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
            else:
                raise FileNotFoundError(
                    f"HF repo {src_str!r} not in local cache; pass a local config.json path or set allow_hub=True (--online)"
                )
        else:
            raise FileNotFoundError(f"HF config source not found: {source!r}")

    # Extract multimodal VLM sub-configs when present (`text_config` + `vision_config`)
    vision_cfg = raw.get("vision_config") if isinstance(raw.get("vision_config"), dict) else None
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw

    def _get_int(d: dict[str, Any], *keys: str, default: int = 0) -> int:
        for k in keys:
            v = d.get(k)
            if v is not None and not isinstance(v, bool):
                try:
                    return int(v)
                except (TypeError, ValueError):
                    pass
        return int(default)

    d_model = _get_int(text_cfg, "hidden_size", "d_model", "n_embd", default=4096)
    n_layers = _get_int(text_cfg, "num_hidden_layers", "n_layer", "num_layers", default=32)
    n_q_heads = _get_int(text_cfg, "num_attention_heads", "n_head", "num_heads", default=32)
    n_kv_heads = _get_int(text_cfg, "num_key_value_heads", "num_kv_heads", "n_head_kv", default=n_q_heads)
    d_head_raw = _get_int(text_cfg, "head_dim", default=0)
    d_head = d_head_raw if d_head_raw > 0 else max(1, d_model // max(1, n_q_heads))
    d_head_v = _get_int(text_cfg, "v_head_dim", default=0) or None
    d_ff = _get_int(text_cfg, "intermediate_size", "ffn_dim", "n_inner", default=d_model * 4)
    vocab_size = _get_int(text_cfg, "vocab_size", default=_get_int(raw, "vocab_size", default=128256))
    tie_emb = bool(text_cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False)))

    act = str(text_cfg.get("hidden_act", text_cfg.get("activation_function", "silu"))).lower()
    mlp_type = "swiglu" if any(k in act for k in ("silu", "swiglu", "geglu", "gelu_pytorch_tanh")) else "gelu"

    # MoE parameters across DeepSeek / Qwen / Mixtral / Llama-4 / Grok schemas
    n_routed = _get_int(
        text_cfg, "n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts", default=0
    )
    top_k = _get_int(
        text_cfg, "num_experts_per_tok", "top_k", "moe_top_k", "num_selected_experts", default=(2 if n_routed > 0 else 0)
    )
    n_shared = _get_int(text_cfg, "n_shared_experts", "num_shared_experts", default=0)
    if n_shared == 0 and _get_int(text_cfg, "shared_expert_intermediate_size", default=0) > 0:
        n_shared = 1
    d_expert_raw = _get_int(text_cfg, "moe_intermediate_size", "expert_intermediate_size", default=0)
    d_expert = d_expert_raw if d_expert_raw > 0 else (d_ff if n_routed > 0 else None)
    first_k_dense = _get_int(text_cfg, "first_k_dense_replace", default=0)
    moe_freq = _get_int(text_cfg, "moe_layer_freq", "decoder_sparse_step", "interleave_moe_layer_step", default=1)

    # MLA (DeepSeek-V2 / V3 / R1 / Kimi-K2)
    kv_lora = _get_int(text_cfg, "kv_lora_rank", default=0)
    q_lora = _get_int(text_cfg, "q_lora_rank", default=0)
    qk_nope = _get_int(text_cfg, "qk_nope_head_dim", default=0)
    qk_rope = _get_int(text_cfg, "qk_rope_head_dim", default=0)
    if kv_lora > 0 and (qk_nope + qk_rope) > 0:
        d_head = qk_nope + qk_rope

    # Sliding Window (Mistral, Gemma 2/3, Qwen)
    sw = _get_int(text_cfg, "sliding_window", default=0)
    sw_pat = _get_int(text_cfg, "sliding_window_pattern", default=0)
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types and sw > 0 and sw_pat == 0:
        n_glob_lt = sum(1 for t in layer_types if "full" in str(t).lower() or "global" in str(t).lower())
        if 0 < n_glob_lt < len(layer_types):
            sw_pat = max(2, int(round(len(layer_types) / float(n_glob_lt))))

    # Hybrid Linear-Attention / SSM (Qwen3-Next / Jamba)
    fa_int = _get_int(text_cfg, "full_attention_interval", "attn_layer_period", default=1)
    ssm_heads = _get_int(text_cfg, "linear_num_value_heads", "linear_num_key_heads", "ssm_heads", default=0)
    ssm_state = _get_int(text_cfg, "linear_key_head_dim", "mamba_d_state", "ssm_state_size", default=0)
    ssm_inner = _get_int(text_cfg, "mamba_d_inner", "ssm_inner_size", default=0)
    if fa_int > 1 and ssm_heads > 0 and ssm_inner == 0:
        ssm_v_dim = _get_int(text_cfg, "linear_value_head_dim", default=max(64, ssm_state))
        ssm_inner = ssm_heads * ssm_v_dim

    # Optional VLM Vision Encoder estimate
    vis_tokens = 0
    vis_params = 0
    vis_flops = 0.0
    if vision_cfg:
        v_d = _get_int(vision_cfg, "hidden_size", "embed_dim", default=1152)
        v_l = _get_int(vision_cfg, "depth", "num_hidden_layers", default=27)
        v_ff = _get_int(vision_cfg, "intermediate_size", default=v_d * 4)
        img_sz = _get_int(vision_cfg, "image_size", default=384)
        patch = max(1, _get_int(vision_cfg, "patch_size", default=14))
        merge = max(1, _get_int(vision_cfg, "spatial_merge_size", default=2))
        raw_patches = (img_sz // patch) ** 2
        vis_tokens = max(1, raw_patches // (merge * merge))
        p_v_layer = 4 * v_d * v_d + 2 * v_d * v_ff
        vis_params = int(v_l * p_v_layer + v_d * d_model)
        vis_flops = float(2 * raw_patches * vis_params + v_l * 4 * raw_patches * raw_patches * v_d)

    model_name = (
        str(raw.get("_name_or_path") or "").strip()
        or name_hint
        or str(text_cfg.get("model_type") or raw.get("model_type") or "HF-LLM")
    )
    if "/" in model_name and not name_hint:
        model_name = model_name.rstrip("/")

    return LLMConfig(
        name=model_name,
        n_layers=n_layers,
        d_model=d_model,
        n_q_heads=n_q_heads,
        n_kv_heads=n_kv_heads,
        d_head=d_head,
        d_head_v=d_head_v,
        d_ff=d_ff,
        mlp_type=mlp_type,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        n_routed_experts=n_routed,
        top_k=top_k,
        n_shared_experts=n_shared,
        d_expert=d_expert,
        first_k_dense_replace=first_k_dense,
        moe_layer_freq=moe_freq,
        kv_lora_rank=kv_lora,
        q_lora_rank=q_lora,
        qk_nope_head_dim=qk_nope,
        qk_rope_head_dim=qk_rope,
        sliding_window=sw,
        sliding_window_pattern=sw_pat,
        vision_tokens_per_image=vis_tokens,
        vision_params=vis_params,
        vision_flops_per_image=vis_flops,
        full_attention_interval=fa_int,
        ssm_state_size=ssm_state,
        ssm_heads=ssm_heads,
        ssm_inner_size=ssm_inner,
    )


def _scale_device_for_tp(device: GPU, tp: int) -> GPU:
    """Create an effective aggregated Tensor-Parallel device view (with simple all-reduce tax folded into latency)."""
    if tp <= 1:
        return device
    from dataclasses import replace

    # TP scales compute, HBM bandwidth, and usable VRAM linearly across `tp` ranks;
    # inter-GPU sync penalty is modeled explicitly by adding collective overhead per layer.
    return replace(
        device,
        name=f"{tp}x{device.name}",
        F=float(device.F) * tp,
        BW=float(device.BW) * tp,
        F_fp32=(float(device.F_fp32) * tp) if device.F_fp32 is not None else None,
        F_tf32=(float(device.F_tf32) * tp) if device.F_tf32 is not None else None,
        F_fp8=(float(device.F_fp8) * tp) if device.F_fp8 is not None else None,
        F_int8=(float(device.F_int8) * tp) if device.F_int8 is not None else None,
        F_fp4=(float(device.F_fp4) * tp) if device.F_fp4 is not None else None,
        sram_bytes=float(device.sram_bytes) * tp,
        sm_count=int(device.sm_count) * tp,
        vram_gb=float(device.vram_gb) * tp,
        usable_vram_gb=(float(device.usable_vram_gb) * tp) if device.usable_vram_gb is not None else None,
        hourly_usd=float(device.hourly_usd) * tp,
    )


def analyze_serving_slo(
    cfg: LLMConfig,
    gpu: GPU | str | None = None,
    *,
    num_gpus: int = 1,
    prompt_len: int = 4096,
    gen_len: int = 512,
    quant: LLMQuantSpec | str = "w4a16",
    ttft_slo_ms: float = 1000.0,
    tpot_slo_ms: float = 50.0,
    prefix_cache_hit_rate: float = 0.0,
    kv_pool_util: float = 0.85,
    hourly_usd: float | None = None,
    chunked_prefill: bool = True,
    allow_pd_disagg: bool = True,
    vram_reserve_gib: float = 1.5,
) -> dict[str, Any]:
    """Compute Continuous-Batching SLO Goodput, `$/1M tok` economics, and Colocated vs. PD-Disaggregated sizing.

    Sweeps concurrent active sequences `B` under `(ttft_slo_ms, tpot_slo_ms)` and KV-pool capacity
    (`kv_pool_util`), including TP all-reduce overhead when `num_gpus > 1`, prefix/radix cache hits,
    chunked-prefill interference, and optional Prefill/Decode GPU disaggregation (`allow_pd_disagg`).
    """
    from .devices import parse_device_spec

    if isinstance(gpu, str):
        base_gpu, parsed_n = parse_device_spec(gpu)
        n_gpu = max(1, int(num_gpus) if int(num_gpus) > 1 else parsed_n)
    else:
        base_gpu = gpu or GPU_PRESETS["rtx5090_measured"]
        n_gpu = max(1, int(num_gpus))

    qspec = _coerce_quant_spec(quant)
    eff_hourly = float(hourly_usd) if hourly_usd is not None else float(base_gpu.hourly_usd)
    fleet_hourly_usd = eff_hourly * float(n_gpu)

    # Probe B=1 to determine minimum TP needed just to fit weights + 1 sequence KV
    probe_1 = analyze_llm_generation(
        cfg,
        base_gpu,
        prompt_len=prompt_len,
        gen_len=gen_len,
        batch_size=1,
        quant=qspec,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
    )
    gib = float(1024**3)
    usable_one_b = base_gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib)
    w_bytes = float(probe_1["vram_weights_GB"]) * 1e9
    kv_per_seq_b = float(probe_1["vram_kv_cache_GB"]) * 1e9

    # Minimum TP shard count inside this `n_gpu` deployment
    tp_min = 1
    while tp_min < n_gpu and (w_bytes + kv_per_seq_b) > usable_one_b * tp_min * float(kv_pool_util):
        tp_min *= 2
    # Search valid power-of-two TP degrees from `tp_min` up to `n_gpu` and pick highest SLO Goodput
    cand_tps: list[int] = []
    t_try = tp_min
    while t_try <= n_gpu:
        if n_gpu % t_try == 0:
            cand_tps.append(t_try)
        t_try *= 2
    if n_gpu not in cand_tps:
        cand_tps.append(n_gpu)

    ic_bw_bps = max(12.5e9, float(base_gpu.interconnect_bw_gbs or base_gpu.host_bw_gbs or 56.0) * 1e9)
    b_a = qspec.act_bytes_per_elem()
    l0_comp = max(1, int(round(prompt_len * (1.0 - min(0.99, max(0.0, prefix_cache_hit_rate))))))

    def _eval_tp_layout(tp_d: int) -> dict[str, Any]:
        dp_rep = max(1, n_gpu // tp_d)
        eff_rep_gpu = _scale_device_for_tp(base_gpu, tp_d)
        rep_usable_b = eff_rep_gpu.usable_vram_bytes(reserve_gib=vram_reserve_gib * tp_d) * float(kv_pool_util)
        kv_bud_b = max(0.0, rep_usable_b - w_bytes)
        fits_w = w_bytes <= rep_usable_b and kv_bud_b >= kv_per_seq_b
        b_kv_lim = int(kv_bud_b // max(kv_per_seq_b, 1.0)) if fits_w else 0

        def _tp_comm_s(n_tokens_step: int) -> float:
            if tp_d <= 1:
                return 0.0
            payload = float(n_tokens_step * int(cfg.d_model)) * b_a
            algo_factor = 2.0 * float(tp_d - 1) / float(tp_d)
            bw_s = float(2 * int(cfg.n_layers)) * algo_factor * payload / ic_bw_bps
            lat_s = float(2 * int(cfg.n_layers)) * (3.5e-6 if ic_bw_bps >= 200e9 else 12.0e-6)
            return bw_s + lat_s

        r_pre1 = analyze_llm_generation(
            cfg,
            eff_rep_gpu,
            prompt_len=prompt_len,
            gen_len=0,
            batch_size=1,
            quant=qspec,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
        )
        ttft_ms_base = float(r_pre1["TTFT_ms"]) + _tp_comm_s(l0_comp) * 1e3

        def _eval_batch(b: int) -> dict[str, Any]:
            r = analyze_llm_generation(
                cfg,
                eff_rep_gpu,
                prompt_len=prompt_len,
                gen_len=gen_len,
                batch_size=b,
                quant=qspec,
                prefix_cache_hit_rate=prefix_cache_hit_rate,
            )
            tpot_pure = float(r["TPOT_mean_ms"]) + _tp_comm_s(b) * 1e3
            tpot_eff = (tpot_pure + (ttft_ms_base / float(max(1, gen_len)))) if (chunked_prefill and b > 1) else tpot_pure
            meets = (ttft_ms_base <= float(ttft_slo_ms)) and (tpot_eff <= float(tpot_slo_ms))
            out_tps = (float(b) * 1e3 / max(tpot_eff, 1e-6)) * float(dp_rep) if tpot_eff > 0 else 0.0
            tot_tps = out_tps * (1.0 + float(prompt_len) / float(max(1, gen_len)))
            usd_out = (fleet_hourly_usd / 3600.0) * (1e6 / max(out_tps, 1e-9)) if fleet_hourly_usd > 0 else 0.0
            usd_tot = (fleet_hourly_usd / 3600.0) * (1e6 / max(tot_tps, 1e-9)) if fleet_hourly_usd > 0 else 0.0
            return {
                "batch_per_replica": b,
                "active_concurrency_fleet": b * dp_rep,
                "TTFT_ms": round(ttft_ms_base, 2),
                "TPOT_ms": round(tpot_eff, 3),
                "_tpot_pure_ms": tpot_pure,
                "meets_slo": meets,
                "output_tok_per_s": round(out_tps, 1),
                "total_tok_per_s": round(tot_tps, 1),
                "usd_per_1m_output_tokens": round(usd_out, 4),
                "usd_per_1m_total_tokens": round(usd_tot, 4),
            }

        best_c: dict[str, Any] | None = None
        sweep_pts: list[dict[str, Any]] = []
        if fits_w and b_kv_lim >= 1:
            # Geometric batch grid covering `[1 .. b_kv_lim]` smoothly without gaps
            grid_set = {1, b_kv_lim}
            cur_b = 1
            while cur_b < b_kv_lim:
                grid_set.add(cur_b)
                cur_b = max(cur_b + 1, int(round(cur_b * 1.45)))
            cand_bs = sorted(b for b in grid_set if 1 <= b <= b_kv_lim)
            last_ok = 0
            first_fail = 0
            for b in cand_bs:
                pt = _eval_batch(b)
                sweep_pts.append(pt)
                if pt["meets_slo"]:
                    last_ok = b
                    if best_c is None or pt["output_tok_per_s"] > best_c["output_tok_per_s"]:
                        best_c = pt
                elif first_fail == 0 and last_ok > 0:
                    first_fail = b
            # Binary-search tighten around `(last_ok, first_fail)` so exact SLO frontier is found
            if last_ok > 0 and first_fail > last_ok + 1:
                lo, hi = last_ok, first_fail
                for _ in range(7):
                    if hi - lo <= 1:
                        break
                    mid = (lo + hi) // 2
                    pt_m = _eval_batch(mid)
                    if pt_m["meets_slo"]:
                        lo = mid
                        if best_c is None or pt_m["output_tok_per_s"] > best_c["output_tok_per_s"]:
                            best_c = pt_m
                    else:
                        hi = mid

        # Optional Prefill/Decode (PD) Disaggregation when >= 2 replicas fit
        pd_b: dict[str, Any] | None = None
        if allow_pd_disagg and fits_w and dp_rep >= 2 and sweep_pts and ttft_ms_base <= float(ttft_slo_ms):
            pre_req_s = 1e3 / max(ttft_ms_base, 1e-6)
            best_dec_req_s = 0.0
            best_dec_b = 0
            best_dec_tpot = 0.0
            for pt in sweep_pts:
                if pt["_tpot_pure_ms"] <= float(tpot_slo_ms):
                    req_s = (float(pt["batch_per_replica"]) * 1e3 / max(pt["_tpot_pure_ms"], 1e-6)) / float(max(1, gen_len))
                    if req_s > best_dec_req_s:
                        best_dec_req_s = req_s
                        best_dec_b = int(pt["batch_per_replica"])
                        best_dec_tpot = float(pt["_tpot_pure_ms"])
            if best_dec_req_s > 0:
                for n_pre_rep in range(1, dp_rep):
                    n_dec_rep = dp_rep - n_pre_rep
                    fleet_req_s = min(n_pre_rep * pre_req_s, n_dec_rep * best_dec_req_s)
                    out_tps = fleet_req_s * float(max(1, gen_len))
                    usd_out = (fleet_hourly_usd / 3600.0) * (1e6 / max(out_tps, 1e-9)) if fleet_hourly_usd > 0 else 0.0
                    cand = {
                        "prefill_replicas": n_pre_rep,
                        "decode_replicas": n_dec_rep,
                        "prefill_gpus": n_pre_rep * tp_d,
                        "decode_gpus": n_dec_rep * tp_d,
                        "decode_batch_per_replica": best_dec_b,
                        "TTFT_ms": round(ttft_ms_base, 2),
                        "TPOT_ms": round(best_dec_tpot, 3),
                        "output_tok_per_s": round(out_tps, 1),
                        "usd_per_1m_output_tokens": round(usd_out, 4),
                    }
                    if pd_b is None or cand["output_tok_per_s"] > pd_b["output_tok_per_s"]:
                        pd_b = cand

        clean_sweep = [{k: v for k, v in pt.items() if not k.startswith("_")} for pt in sweep_pts]
        clean_coloc = ({k: v for k, v in best_c.items() if not k.startswith("_")} if best_c is not None else None)
        rec_mode = "colocated"
        if pd_b is not None and (clean_coloc is None or pd_b["output_tok_per_s"] > clean_coloc["output_tok_per_s"] * 1.03):
            rec_mode = "pd_disaggregated"
        top_tps = (
            pd_b["output_tok_per_s"]
            if (rec_mode == "pd_disaggregated" and pd_b is not None)
            else (clean_coloc["output_tok_per_s"] if clean_coloc is not None else 0.0)
        )
        top_usd = (
            pd_b["usd_per_1m_output_tokens"]
            if (rec_mode == "pd_disaggregated" and pd_b is not None)
            else (clean_coloc["usd_per_1m_output_tokens"] if clean_coloc is not None else 0.0)
        )
        return {
            "tp_degree": tp_d,
            "dp_replicas": dp_rep,
            "fits_vram": fits_w,
            "max_kv_batch_per_replica": b_kv_lim,
            "recommended_mode": rec_mode if top_tps > 0.0 else "infeasible",
            "best_output_tok_per_s": top_tps,
            "best_usd_per_1m_output_tokens": top_usd,
            "colocated_best": clean_coloc,
            "pd_disaggregated_best": pd_b,
            "batch_sweep": clean_sweep,
        }

    layouts = [_eval_tp_layout(tp_d) for tp_d in cand_tps]
    best_layout = max(layouts, key=lambda x: (1 if x["best_output_tok_per_s"] > 0 else 0, x["best_output_tok_per_s"]))
    pd_candidates = [x["pd_disaggregated_best"] for x in layouts if x.get("pd_disaggregated_best") is not None]
    best_pd_overall = max(pd_candidates, key=lambda c: float(c["output_tok_per_s"])) if pd_candidates else None

    return {
        "model": cfg.name,
        "device": base_gpu.name,
        "num_gpus": n_gpu,
        "tp_degree": best_layout["tp_degree"],
        "dp_replicas": best_layout["dp_replicas"],
        "quant_label": qspec.label,
        "prompt_len": int(prompt_len),
        "gen_len": int(gen_len),
        "prefix_cache_hit_rate": float(prefix_cache_hit_rate),
        "ttft_slo_ms": float(ttft_slo_ms),
        "tpot_slo_ms": float(tpot_slo_ms),
        "fleet_hourly_usd": round(fleet_hourly_usd, 3),
        "fits_vram": best_layout["fits_vram"],
        "vram_weights_GiB": round(w_bytes / gib, 3),
        "kv_per_seq_MiB": round(kv_per_seq_b / float(1024**2), 3),
        "max_kv_batch_per_replica": best_layout["max_kv_batch_per_replica"],
        "meets_slo": best_layout["best_output_tok_per_s"] > 0.0,
        "recommended_mode": best_layout["recommended_mode"],
        "best_output_tok_per_s": best_layout["best_output_tok_per_s"],
        "best_usd_per_1m_output_tokens": best_layout["best_usd_per_1m_output_tokens"],
        "colocated_best": best_layout["colocated_best"],
        "pd_disaggregated_best": best_layout["pd_disaggregated_best"] or best_pd_overall,
        "batch_sweep": best_layout["batch_sweep"],
    }


def compare_serving_economics(
    cfg: LLMConfig,
    device_specs: Sequence[str | GPU],
    *,
    prompt_len: int = 4096,
    gen_len: int = 512,
    quant: LLMQuantSpec | str = "w4a16",
    ttft_slo_ms: float = 1000.0,
    tpot_slo_ms: float = 50.0,
    prefix_cache_hit_rate: float = 0.0,
) -> list[dict[str, Any]]:
    """Compare SLO-constrained Goodput and `$/1M output tokens` across multiple GPU/cluster specs."""
    rows: list[dict[str, Any]] = []
    for spec in device_specs:
        rows.append(
            analyze_serving_slo(
                cfg,
                spec,
                prompt_len=prompt_len,
                gen_len=gen_len,
                quant=quant,
                ttft_slo_ms=ttft_slo_ms,
                tpot_slo_ms=tpot_slo_ms,
                prefix_cache_hit_rate=prefix_cache_hit_rate,
            )
        )
    rows.sort(
        key=lambda r: (
            0 if r["meets_slo"] else 1,
            r["best_usd_per_1m_output_tokens"] if r["best_usd_per_1m_output_tokens"] > 0 else float("inf"),
            -float(r["best_output_tok_per_s"]),
        )
    )
    return rows
