"""Tests for Proofline v1.0 Computation-Graph Bottleneck & Rewrite Waterfall Advisor."""

from __future__ import annotations

import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from proofline import GPU_PRESETS, advise_gguf_graph, advise_torch_graph


class _UnoptimizedTransformerBlock(nn.Module):
    def __init__(self, d: int = 256, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.d_head = d // heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.skinny_gate = nn.Linear(d, 16, bias=False)
        self.skinny_up = nn.Linear(16, d, bias=False)
        self.gate_proj = nn.Linear(d, 2 * d, bias=False)
        self.up_proj = nn.Linear(d, 2 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        # Unfused sibling Q, K, V + manual O(N^2) attention + zero-init redundant add
        q = self.q(x).view(b, n, self.heads, self.d_head).transpose(1, 2)
        k = self.k(x).view(b, n, self.heads, self.d_head).transpose(1, 2)
        v = self.v(x).view(b, n, self.heads, self.d_head).transpose(1, 2)
        attn = F.softmax((q @ k.transpose(-2, -1)) * (self.d_head**-0.5), dim=-1) @ v
        h = x + attn.transpose(1, 2).reshape(b, n, d) + torch.zeros_like(x)
        # Skinny bottleneck + unfused SwiGLU sibling projections
        h = h + self.skinny_up(self.skinny_gate(h))
        return h + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


def test_advise_torch_graph_detects_ranked_prescriptions() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]
    mod = _UnoptimizedTransformerBlock(256, 4).eval()
    rep = advise_torch_graph(mod, (2, 256, 256), gpu, dtype="bf16")

    assert rep["optimizable_headroom_us"] > 0.0
    assert rep["potential_speedup_x"] > 1.2
    cats = [p["category"] for p in rep["prescriptions"]]
    assert "epilogue_and_graph_fusion" in cats
    assert "horizontal_sibling_fusion" in cats
    assert "flash_attention_fusion" in cats
    # Ranked strictly non-increasing by `saved_us`
    saved_vals = [p["saved_us"] for p in rep["prescriptions"]]
    assert saved_vals == sorted(saved_vals, reverse=True)


def test_advise_gguf_graph_hybrid_mixed_quant_and_spec_sweep(tmp_path: Path) -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]
    gguf_file = tmp_path / "hybrid_iq4.gguf"
    kv_items = [
        ("general.architecture", 8, "qwen35"),
        ("general.name", 8, "Hybrid-27B-Mock"),
        ("qwen35.block_count", 4, 5),
        ("qwen35.nextn_predict_layers", 4, 1),
        ("qwen35.full_attention_interval", 4, 4),
        ("qwen35.embedding_length", 4, 5120),
        ("qwen35.feed_forward_length", 4, 17408),
        ("qwen35.attention.head_count", 4, 24),
        ("qwen35.attention.head_count_kv", 4, 4),
        ("qwen35.attention.key_length", 4, 256),
        ("qwen35.ssm.state_size", 4, 128),
        ("qwen35.ssm.time_step_rank", 4, 48),
        ("qwen35.ssm.inner_size", 4, 6144),
    ]
    tensors = [
        ("token_embd.weight", (5120, 32000), 23, 0),
        ("blk.0.attn_qkv.weight", (5120, 10240), 13, 4096),  # Q5_K mixed with IQ4_XS below!
        ("blk.0.attn_gate.weight", (5120, 6144), 23, 8192),
        ("blk.0.ssm_alpha.weight", (5120, 48), 23, 12288),
        ("blk.0.ssm_beta.weight", (5120, 48), 23, 14336),
        ("blk.0.ffn_gate.weight", (5120, 17408), 23, 16384),
        ("blk.0.ffn_up.weight", (5120, 17408), 23, 24576),
        ("blk.3.attn_q.weight", (5120, 12288), 23, 32768),
        ("blk.3.attn_k.weight", (5120, 1024), 23, 40960),
        ("blk.3.attn_v.weight", (5120, 1024), 13, 45056),
        ("blk.4.nextn.eh_proj.weight", (10240, 5120), 23, 49152),
        ("output.weight", (5120, 32000), 14, 53248),
    ]
    with gguf_file.open("wb") as fh:
        fh.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_items)))
        for k, vt, val in kv_items:
            kb = k.encode("utf-8")
            fh.write(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt))
            if vt == 8:
                vb = val.encode("utf-8")
                fh.write(struct.pack("<Q", len(vb)) + vb)
            else:
                fh.write(struct.pack("<I", val))
        for nm, dims, tt, off in tensors:
            nb = nm.encode("utf-8")
            fh.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)))
            for d in dims:
                fh.write(struct.pack("<Q", d))
            fh.write(struct.pack("<IQ", tt, off))
        fh.write(b"\x00" * 65536)

    rep = advise_gguf_graph(gguf_file, gpu, draft_gguf_path=gguf_file, spec_tokens=4, mean_accept_len=2.9, measured_cycle_ms=19.0)
    cats = [p["category"] for p in rep["prescriptions"]]
    assert "small_batch_lookup_gemv_specialization" in cats
    assert "horizontal_gguf_tensor_fusion" in cats
    assert "hybrid_ssm_persistent_fusion" in cats
    assert "speculative_draft_schedule_tuning" in cats
    assert "unused_auxiliary_tensor_strip" in cats
