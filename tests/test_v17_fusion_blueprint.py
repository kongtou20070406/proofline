"""Comprehensive tests for Proofline v1.7 Roofline Fusion Blueprint Engine (2D SRAM Halo, Min-Cut L2, FlashAttention/Decode, Eval Cache, Mermaid & D2K)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {tok!r}")


def _strict_json_loads(raw: str) -> object:
    return json.loads(raw, parse_constant=_reject_nonfinite)


def flash_attn_func(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float = 0.0, softmax_scale: float | None = None, causal: bool = False
) -> torch.Tensor:
    raise RuntimeError("Simulated CUDA flash_attn extension requires GPU")


def _read_pyproject_version() -> str:
    txt = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', txt)
    assert m is not None, "Could not parse [project].version from pyproject.toml"
    return m.group(1)


class _ManualCausalAttention(nn.Module):
    def __init__(self, d: int = 512, heads: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        k = self.k(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        v = self.v(x).view(b, n, self.heads, self.dh).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) * (self.dh ** -0.5)
        mask = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), 1)
        s = s.masked_fill(mask, float("-inf"))
        p = s.softmax(-1)
        out = (p @ v).transpose(1, 2).reshape(b, n, c)
        return self.o(out)


class _ManualSoftcapBiasAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, 8, 256, 256))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        s = (q @ k.transpose(-2, -1)) * (64 ** -0.5)
        s = torch.tanh(s * (1.0 / 50.0)) * 50.0 + self.bias
        p = s.softmax(-1)
        return p @ v


class _DecodeGQAAttention(nn.Module):
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # Native GQA (`H_q=32, H_kv=8, N_q=1, N_kv=4096`) when supported, else repeat_interleave
        try:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        except TypeError:
            k_e = k.repeat_interleave(4, dim=1)
            v_e = v.repeat_interleave(4, dim=1)
            return F.scaled_dot_product_attention(q, k_e, v_e)


class _NSIStyleMultiBranchBlock(nn.Module):
    """Isomorphic to the 4-Kernel + Bin/Cout 1x1 spatial + recurrent + 2D-FFT + upsample architecture."""

    def __init__(self, c: int = 64) -> None:
        super().__init__()
        self.bin = nn.Conv2d(c, c, 1, bias=False)
        self.dw7 = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.dw3 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.static_kernel = nn.Parameter(torch.randn(1, c, 32, 32))
        self.w_post = nn.Conv2d(c, c, 1, bias=False)
        self.dw_out = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.cout = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.bin(x)
        h = F.gelu(self.dw7(feat))
        st = h
        for _ in range(4):
            st = st + F.silu(self.dw3(st) + feat * 0.25)
        coarse = F.avg_pool2d(st, 4)
        k_fft = torch.fft.rfft2(self.static_kernel.float())
        c_fft = torch.fft.irfft2(torch.fft.rfft2(coarse.float()) * k_fft, s=coarse.shape[-2:]).to(x.dtype)
        diff_proj = self.w_post(c_fft)
        up = F.interpolate(diff_proj, size=st.shape[-2:], mode="bilinear", align_corners=False)
        merged = self.dw_out(F.silu(up + st))
        return self.cout(merged)


def test_version_and_flash_attention_blueprint() -> None:
    import proofline
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from proofline.mcp_server import handle_mcp_message

    pkg_ver = _read_pyproject_version()
    assert proofline.__version__ == pkg_ver
    r_init = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r_init["result"]["serverInfo"]["version"] == pkg_ver

    bp = plan_fusion_blueprint(_ManualCausalAttention(), (1, 1024, 512), "rtx5090_measured", dtype="bf16")
    assert bp["status"] == "ok"
    assert bp["n_flash_attention_kernels"] == 1
    assert bp["n_kernels_fused"] == 3  # Fused QKV -> FlashAttention -> O-Proj
    assert bp["HBM_reduction_x"] > 8.0
    assert "Fused QKV GEMM" in bp["kernels"][0]["title"]
    fa_k = bp["kernels"][1]
    assert fa_k["backend"] == "flash_attention"
    assert "causal_mask" in fa_k["on_the_fly_recompute"]
    assert fa_k["tile_config"]["B_r"] >= 64 and fa_k["tile_config"]["B_c"] >= 64
    assert fa_k["est_smem_kb"] <= fa_k["smem_limit_kb"]
    assert "flowchart LR" in bp["mermaid"] and "FlashAttention" in bp["mermaid"]
    assert "### L1:" in bp["d2k_agent_prompt"] and "### L2:" in bp["d2k_agent_prompt"]

    # Parallel Q, K, V cut edges from K1 -> K2 must all be preserved (not collapsed into 1 edge)
    qkv_to_fa = [e for e in bp["cut_edges"] if e["src_kernel"] == "K1" and e["dst_kernel"] == "K2"]
    assert len(qkv_to_fa) == 3 and len({e["tensor_id"] for e in qkv_to_fa}) == 3

    # Softcap + additive bias fused inside FlashAttention score loop
    bp_sc = plan_fusion_blueprint(
        _ManualSoftcapBiasAttention(),
        (torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64)),
        "h100",
        dtype="bf16",
    )
    assert bp_sc["n_flash_attention_kernels"] == 1
    fa_sc = next(k for k in bp_sc["kernels"] if k["backend"] == "flash_attention")
    assert "tanh_softcap" in fa_sc["on_the_fly_recompute"]
    assert "attn_bias" in fa_sc["on_the_fly_recompute"]

    # Strict finite JSON round-trip
    assert json.loads(json.dumps(bp, allow_nan=False)) == bp


def test_flash_decoding_split_kv_and_gqa() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint

    bp = plan_fusion_blueprint(
        _DecodeGQAAttention(),
        (torch.empty(1, 32, 1, 128), torch.empty(1, 8, 4096, 128), torch.empty(1, 8, 4096, 128)),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp["n_flash_attention_kernels"] == 1
    assert bp["n_kernels_fused"] == 2
    k = bp["kernels"][0]
    k_red = bp["kernels"][1]
    assert "FlashDecoding" in k["title"]
    assert k["tile_config"]["split_kv"] >= 4
    assert k["tile_config"]["gqa_group"] == 4
    assert k["tile_config"]["wave_efficiency"] >= 0.50
    assert k_red["title"] == "FlashDecoding LSE Reduce"
    assert any(e["src_kernel"] == "K1" and e["dst_kernel"] == "K2" for e in bp["cut_edges"])
    assert "K1 -->" in bp["mermaid"] and "K2" in bp["mermaid"]

    # Explicit repeat_interleave GQA + HF expand+clone+reshape GQA patterns
    class _RepeatInterleaveGQA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            k_e = k.repeat_interleave(4, dim=1)
            v_e = v.repeat_interleave(4, dim=1)
            return F.scaled_dot_product_attention(q, k_e, v_e)

    class _HFExpandGQA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            b, h_kv, n_kv, d = k.shape
            k_e = k[:, :, None, :, :].expand(b, h_kv, 4, n_kv, d).clone().reshape(b, h_kv * 4, n_kv, d)
            v_e = v[:, :, None, :, :].expand(b, h_kv, 4, n_kv, d).clone().reshape(b, h_kv * 4, n_kv, d)
            return F.scaled_dot_product_attention(q, k_e, v_e)

    for gqa_mod in (_RepeatInterleaveGQA(), _HFExpandGQA()):
        bp_g = plan_fusion_blueprint(
            gqa_mod,
            (torch.empty(1, 32, 1, 128), torch.empty(1, 8, 4096, 128), torch.empty(1, 8, 4096, 128)),
            "rtx5090_measured",
            dtype="bf16",
        )
        assert bp_g["n_flash_attention_kernels"] == 1
        assert bp_g["n_kernels_fused"] == 2
        assert bp_g["kernels"][0]["tile_config"]["gqa_group"] == 4


def test_nsi_4kernel_sram_halo_mincut_and_eval_fft_cache() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint

    bp = plan_fusion_blueprint(_NSIStyleMultiBranchBlock(64), (2, 64, 128, 128), "rtx5090_measured", dtype="bf16", eval_mode=True)
    assert bp["trace_error"] is None
    assert bp["n_ops_unfused"] >= 30
    assert bp["n_kernels_fused"] == 6
    assert bp["HBM_reduction_x"] > 3.0

    # Eval-invariant static FFT hoisted to cached static buffer and wired in Mermaid
    assert len(bp["eval_cached_subgraphs"]) == 1
    assert any("fft" in nm for nm in bp["eval_cached_subgraphs"][0]["op_names"])
    assert "CACHE -.->" in bp["mermaid"]

    titles = [k["title"] for k in bp["kernels"]]
    assert any("1x1 (cuBLAS)" in t for t in titles)
    assert any("k=0..3" in t and "r=4" in t for t in titles)
    assert any("Global/FFT" in t and "Cached Static FFT" in t for t in titles)
    assert any("BilinearUp" in t and "DWConv" in t for t in titles)

    coarse_edges = [e for e in bp["cut_edges"] if e["shape"] == [2, 64, 32, 32]]
    assert len(coarse_edges) == 1 and coarse_edges[0]["l2_resident"] is True and coarse_edges[0]["bytes_MB"] < 0.5
    assert "-.->" in bp["mermaid"]

    bp_tr = plan_fusion_blueprint(_NSIStyleMultiBranchBlock(64), (2, 64, 128, 128), "rtx5090_measured", dtype="bf16", eval_mode=False)
    assert bp_tr["eval_cached_subgraphs"] == []


def test_attention_soundness_and_dag_acyclicity() -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint

    # 1. Cyclic manual attention pattern (s feeds both softmax and v2) must be rejected & quotient graph stay acyclic
    class _CyclicAttention(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
            side = s.relu().mean(dim=-1, keepdim=True)
            p = s.softmax(-1)
            return p @ (v + side)

    bp_cyc = plan_fusion_blueprint(
        _CyclicAttention(),
        (torch.empty(1, 4, 16, 8), torch.empty(1, 4, 16, 8), torch.empty(1, 4, 16, 8)),
        "rtx5090_measured",
    )
    assert bp_cyc["status"] == "ok"
    assert bp_cyc["n_flash_attention_kernels"] == 0
    for edge in bp_cyc["cut_edges"]:
        assert int(edge["src_kernel"][1:]) < int(edge["dst_kernel"][1:])

    # 2. softmax(dim=1) (not last dim) must NOT match FlashAttention
    class _WrongAxisSoftmax(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            p = (q @ k.transpose(-2, -1)).softmax(dim=1)
            return p @ v

    bp_sm1 = plan_fusion_blueprint(
        _WrongAxisSoftmax(),
        (torch.empty(1, 4, 8, 8), torch.empty(1, 4, 8, 8), torch.empty(1, 4, 8, 8)),
        "rtx5090_measured",
    )
    assert bp_sm1["n_flash_attention_kernels"] == 0

    # 3. Arbitrary non-triangular masked_fill must NOT be labeled causal
    class _ArbitraryMaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = q @ k.transpose(-2, -1)
            mask = torch.zeros(1, 4, 8, 8, device=q.device, dtype=torch.bool)
            mask[:, :, 0, 1] = True
            p = s.masked_fill(mask, float("-inf")).softmax(-1)
            return p @ v

    bp_arb = plan_fusion_blueprint(
        _ArbitraryMaskAttn(),
        (torch.empty(1, 4, 8, 8), torch.empty(1, 4, 8, 8), torch.empty(1, 4, 8, 8)),
        "rtx5090_measured",
    )
    assert bp_arb["n_flash_attention_kernels"] == 1
    fa_arb = next(k for k in bp_arb["kernels"] if k["backend"] == "flash_attention")
    assert "causal_mask" not in fa_arb["on_the_fly_recompute"]
    assert "attn_mask" in fa_arb["on_the_fly_recompute"]

    # 4. Eval-invariant parent guard: (q + torch.zeros(...)).softmax(-1) @ v must NOT raise ValueError
    class _ZeroAddAttn(nn.Module):
        def forward(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return (q + torch.zeros(1, 4, 4, device=q.device)).softmax(-1) @ v

    bp_z = plan_fusion_blueprint(_ZeroAddAttn(), (torch.empty(1, 4, 4), torch.empty(1, 4, 8)), "rtx5090_measured")
    assert bp_z["status"] == "ok" and bp_z["n_kernels_fused"] >= 1

    # 5. Native SDPA with d_v != d_qk + explicit attn_mask + empty-attention zero-dim guard
    class _NativeSDPAMaskDiffDv(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    bp_dv = plan_fusion_blueprint(
        _NativeSDPAMaskDiffDv(),
        (
            torch.empty(1, 4, 32, 8),
            torch.empty(1, 4, 32, 8),
            torch.empty(1, 4, 32, 16),
            torch.empty(1, 1, 32, 32),
        ),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp_dv["n_flash_attention_kernels"] == 1
    fa_dv = bp_dv["kernels"][0]
    assert fa_dv["tile_config"]["d_qk"] == 8 and fa_dv["tile_config"]["d_v"] == 16
    assert "attn_mask" in fa_dv["on_the_fly_recompute"]

    # Plain SDPA apples-to-apples speedup is 1.0x (not inflated)
    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_plain = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64), torch.empty(1, 8, 256, 64)),
        "h100",
        dtype="bf16",
    )
    assert bp_plain["est_speedup_x"] == 1.0

    # Empty attention zero-length guard
    bp_empty = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 4, 0, 8), torch.empty(1, 4, 4, 8), torch.empty(1, 4, 4, 8)),
        "rtx5090_measured",
    )
    assert bp_empty["status"] == "ok"
    assert bp_empty["kernels"][0]["tile_config"]["B_r"] == 0
    assert bp_empty["kernels"][0]["W_GFLOP"] == 0.0


def test_purity_eval_mode_conv_barriers_io_and_infeasible() -> None:
    from proofline.devices import GPU
    from proofline.fusion_blueprint import plan_fusion_blueprint

    # 1. Impure rand_like must NEVER be hoisted into eval_cached_subgraphs
    class _ImpureRandModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(1, 16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + torch.rand_like(self.w)

    bp_imp = plan_fusion_blueprint(_ImpureRandModel(), (1, 16), "rtx5090_measured", eval_mode=True)
    assert bp_imp["eval_cached_subgraphs"] == []

    # 2. eval_mode=False traces training branch + Dropout (not eval branch)
    class _TrainBranchDropout(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.drop = nn.Dropout(0.5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = x.sin() if self.training else x.cos()
            return self.drop(y)

    bp_tr = plan_fusion_blueprint(_TrainBranchDropout(), (2, 16), "rtx5090_measured", eval_mode=False)
    tr_ops = [op for k in bp_tr["kernels"] for op in k["op_names"]]
    assert "sin" in tr_ops and "cos" not in tr_ops
    assert any("dropout" in op or "bernoulli" in op for op in tr_ops)

    bp_ev = plan_fusion_blueprint(_TrainBranchDropout(), (2, 16), "rtx5090_measured", eval_mode=True)
    ev_ops = [op for k in bp_ev["kernels"] for op in k["op_names"]]
    assert "cos" in ev_ops and "sin" not in ev_ops
    assert not any("bernoulli" in op for op in ev_ops)

    # 3. Conv2d dilation halo + ConvTranspose2d classification
    dil_conv = nn.Conv2d(2, 2, 3, groups=2, dilation=4, padding=4, bias=False)
    bp_dil = plan_fusion_blueprint(dil_conv, (1, 2, 32, 32), "rtx5090_measured", dtype="bf16")
    assert bp_dil["kernels"][0]["tile_config"]["halo_radius"] == 4

    deconv = nn.ConvTranspose2d(16, 16, 4, stride=2, padding=1, groups=16, bias=False)
    bp_dec = plan_fusion_blueprint(deconv, (1, 16, 16, 16), "rtx5090_measured", dtype="bf16")
    assert bp_dec["kernels"][0]["backend"] == "cublas"
    assert bp_dec["n_sram_2d_tile_kernels"] == 0

    # 4. Spatial mean reduction is isolated as global barrier
    class _SpatialMeanBlock(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.relu().mean(dim=(-2, -1)).sin()

    bp_mean = plan_fusion_blueprint(_SpatialMeanBlock(), (1, 16, 32, 32), "rtx5090_measured", dtype="bf16")
    assert any(k["backend"] == "triton_global_barrier" for k in bp_mean["kernels"])

    # 5. Infeasible SMEM sets status="infeasible" and est_occupancy_pct=0.0
    class _LargeHeadSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_inf = plan_fusion_blueprint(
        _LargeHeadSDPA(),
        (torch.empty(1, 1, 64, 2048), torch.empty(1, 1, 64, 2048), torch.empty(1, 1, 64, 2048)),
        "m4_max",
        dtype="bf16",
    )
    assert bp_inf["status"] == "infeasible"
    assert bp_inf["kernels"][0]["infeasible"] is True
    assert bp_inf["kernels"][0]["est_occupancy_pct"] == 0.0
    assert bp_inf["kernels"][0]["est_smem_kb"] > bp_inf["kernels"][0]["smem_limit_kb"]

    # 6. Multi-input `relu(x)+y` & multi-output `(a, sin(a))` HBM accounting + single-op ReLU 1.0x
    class _TwoIn(nn.Module):
        def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return x.relu() + y

    bp_2in = plan_fusion_blueprint(_TwoIn(), (torch.empty(1, 16, 64), torch.empty(1, 16, 64)), "rtx5090_measured", dtype="bf16")
    assert bp_2in["kernels"][0]["hbm_bytes_fused"] == 6144.0  # 2 inputs (2048 each) + 1 output (2048)

    class _TwoOut(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = x.relu()
            return a, a.sin()

    bp_2out = plan_fusion_blueprint(_TwoOut(), (1, 16, 64), "rtx5090_measured", dtype="bf16")
    assert bp_2out["kernels"][0]["hbm_bytes_fused"] == 6144.0  # 1 input (2048) + 2 outputs (2048 each)

    bp_relu = plan_fusion_blueprint(nn.ReLU(), (1, 16, 64), "rtx5090_measured", dtype="bf16")
    assert bp_relu["est_speedup_x"] == 1.0

    # 7. Validation errors on invalid params / unknown GPU / bad device metrics
    with pytest.raises(ValueError):
        plan_fusion_blueprint(nn.ReLU(), (1, 8), "rtx5090_measured", max_regs_per_thread=0)
    with pytest.raises(ValueError):
        plan_fusion_blueprint(nn.ReLU(), (1, 8), "rtx5090_measured", max_halo_radius=-1)
    with pytest.raises(ValueError):
        plan_fusion_blueprint(nn.ReLU(), (1, 8), "nonexistent_gpu_xyz")
    with pytest.raises(ValueError):
        plan_fusion_blueprint(nn.ReLU(), (1, 8), GPU("BadBW", F=1e12, BW=0.0, t=1e-6))
    with pytest.raises(ValueError):
        plan_fusion_blueprint(nn.ReLU(), (1, 8), GPU("InfTau", F=1e12, BW=1e12, t=1e-6, tau_graph=float("inf")))


def test_hostile_mermaid_sanitization_and_trace_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import proofline.fusion_blueprint as fb
    from proofline.autodiff_bounds import ComputeDAG, OpNode

    n1 = OpNode(
        id=1,
        name='end " ]\nBAD[broken | --> # < > ( ) ; graph 🐍',
        kind="pointwise",
        W_fwd=1024.0,
        W_bwd_dx=0.0,
        W_bwd_dw=0.0,
        Q_fwd=2048.0,
        Q_bwd_store=0.0,
        Q_bwd_remat=0.0,
        parents=(),
        attrs={
            "out_shape": (1, 16),
            "out_bytes": 512.0,
            "act_in_bytes": 512.0,
            "input_act_shapes": ((1, 16),),
        },
    )
    n2 = OpNode(
        id=2,
        name="conv_next",
        kind="gemm",
        W_fwd=2048.0,
        W_bwd_dx=0.0,
        W_bwd_dw=0.0,
        Q_fwd=2048.0,
        Q_bwd_store=0.0,
        Q_bwd_remat=0.0,
        parents=(1,),
        attrs={"out_shape": (1, 16), "out_bytes": 512.0, "is_linear": True, "batch": 1, "m": 1, "k": 16},
    )
    fake_dag = ComputeDAG(
        name="HostileModel",
        nodes=[n1, n2],
        dtype="bf16",
        param_bytes=0.0,
        input_bytes=512.0,
        output_bytes=512.0,
        notes={"output_node_ids": [2]},
    )
    monkeypatch.setattr(fb, "dag_from_torch_module", lambda *a, **kw: fake_dag)

    bp = fb.plan_fusion_blueprint(nn.Identity(), (1, 16), "rtx5090_measured", dtype="bf16")
    assert bp["status"] == "ok"
    mmd = bp["mermaid"]
    assert "🐍" in mmd
    for ln in mmd.splitlines()[1:]:
        assert ln.count('"') == 2
        if '["' in ln:
            assert ln.count("[") == 1 and ln.count("]") == 1
            inner = ln.split('["', 1)[1].rsplit('"]', 1)[0]
            assert "-->" not in inner and "-.->" not in inner and "#" not in inner and ";" not in inner
        else:
            assert ln.count("[") == 0 and ln.count("]") == 0
            assert ln.count("|") == 2
    assert json.loads(json.dumps(bp, allow_nan=False)) == bp

    # Trace failure after one op must abort blueprint cleanly with trace_error status
    class _PartialBoom(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = x.relu()
            raise RuntimeError("trace-boom")

    monkeypatch.undo()
    bp_err = fb.plan_fusion_blueprint(_PartialBoom(), (1, 8), "rtx5090_measured", dtype="bf16")
    assert bp_err["status"] == "trace_error"
    assert "trace-boom" in str(bp_err["trace_error"])
    assert bp_err["kernels"] == []
    assert bp_err["n_kernels_fused"] == 0
    assert json.loads(json.dumps(bp_err, allow_nan=False)) == bp_err


def test_register_guard_cli_and_mcp_blueprint(tmp_path: Path) -> None:
    from proofline.fusion_blueprint import plan_fusion_blueprint
    from proofline.mcp_server import handle_mcp_message

    deep_chain = nn.Sequential(
        nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
        nn.SiLU(),
        nn.Conv2d(32, 32, 5, padding=2, groups=32, bias=False),
        nn.GELU(),
        nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False),
        nn.SiLU(),
    )
    bp_loose = plan_fusion_blueprint(deep_chain, (1, 32, 64, 64), "rtx5090_measured", max_regs_per_thread=160, max_halo_overhead_pct=300.0)
    bp_tight = plan_fusion_blueprint(deep_chain, (1, 32, 64, 64), "rtx5090_measured", max_regs_per_thread=48, max_halo_overhead_pct=300.0)
    assert bp_tight["n_kernels_fused"] > bp_loose["n_kernels_fused"]

    qs_target = f"{ROOT / 'examples' / 'quickstart_models.py'}:transformer_block"
    mlp_target = f"{ROOT / 'examples' / 'quickstart_models.py'}:mlp_block"

    r_list = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools_by_name = {t["name"]: t for t in r_list["result"]["tools"]}
    assert "proofline_blueprint" in tools_by_name
    bp_schema = tools_by_name["proofline_blueprint"]["inputSchema"]
    assert bp_schema["additionalProperties"] is False
    assert bp_schema["properties"]["max_regs_per_thread"]["minimum"] == 1
    assert bp_schema["properties"]["max_halo_radius"]["minimum"] == 0
    r_bp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,256,512", "gpu": "rtx5090_measured"},
            },
        }
    )
    assert r_bp["result"]["isError"] is False
    parsed = json.loads(r_bp["result"]["content"][0]["text"])
    assert "flowchart LR" in parsed["mermaid"]

    # Temporary modules for banner stdout, trace failure, and --train forwarding tests
    mod_file = tmp_path / "bp_probes.py"
    mod_file.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n"
        "class BannerModel(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        print('MODEL-BANNER-INIT')\n"
        "        self.conv = nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False)\n"
        "    def forward(self, x):\n"
        "        print('MODEL-BANNER-FWD')\n"
        "        return F.silu(self.conv(x))\n"
        "class BoomModel(nn.Module):\n"
        "    def forward(self, x):\n"
        "        _ = x.relu()\n"
        "        raise RuntimeError('trace-boom')\n"
        "class TrainEvalModel(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.drop = nn.Dropout(0.5)\n"
        "    def forward(self, x):\n"
        "        return self.drop(x.sin() if self.training else x.cos())\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    py = [sys.executable, "-E", "-s", "-X", "utf8", "-B", "-m", "proofline.cli"]

    p1 = subprocess.run(
        py + ["blueprint", qs_target, "--input", "1,256,512", "--d2k"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "### L1:" in p1.stdout and "flowchart LR" in p1.stdout

    p2 = subprocess.run(
        py + ["plan", mlp_target, "--mode", "fuse", "--input", "1,128,512", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(p2.stdout)["n_kernels_fused"] >= 1

    # `plan --mode fuse` forwards --train and --max-regs
    p_fuse_tr = subprocess.run(
        py + ["plan", f"{mod_file}:TrainEvalModel", "--mode", "fuse", "--input", "2,16", "--train", "--max-regs", "64", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    bp_fuse_tr = json.loads(p_fuse_tr.stdout)
    assert bp_fuse_tr["eval_mode"] is False
    assert "<= 64 regs/thread" in bp_fuse_tr["d2k_agent_prompt"]
    assert "sin" in [op for k in bp_fuse_tr["kernels"] for op in k["op_names"]]

    # Target `print()` under `--json` must NOT corrupt stdout
    p_banner = subprocess.run(
        py + ["blueprint", f"{mod_file}:BannerModel", "--input", "1,32,32,32", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    assert "MODEL-BANNER" not in p_banner.stdout
    assert "MODEL-BANNER-INIT" in p_banner.stderr
    assert json.loads(p_banner.stdout)["n_kernels_fused"] >= 1

    # CLI trace_error exits non-zero with empty stdout and diagnostic on stderr
    p_boom = subprocess.run(
        py + ["blueprint", f"{mod_file}:BoomModel", "--input", "1,8", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    assert p_boom.returncode != 0
    assert p_boom.stdout.strip() == ""
    assert "trace-boom" in p_boom.stderr

    # Legacy multi-model `--json` keeps both rows with `vs_best: null` on failed model
    p_multi = subprocess.run(
        py + ["--model", "torch.nn:ReLU", "torch.nn:Linear(8,8)", "--input", "1,4", "--json"],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
    )
    multi_data = _strict_json_loads(p_multi.stdout)
    assert len(multi_data["compare"]) == 2
    assert multi_data["compare"][0]["ok"] is True and multi_data["compare"][0]["vs_best"] == 1.0
    assert multi_data["compare"][1]["ok"] is False and multi_data["compare"][1]["vs_best"] is None

    # `.py` file with broken import fails cleanly with rc=2 (no traceback)
    broken_import_py = tmp_path / "broken_import.py"
    broken_import_py.write_text("import non_existent_dep_xyz_123\n", encoding="utf-8")

    # Unknown GPU, invalid --max-regs, missing module/symbol, negative --input, & unknown --llm field exit cleanly
    for bad_args in (
        ["blueprint", mlp_target, "--input", "1,128,512", "--gpu", "nonexistent_gpu_xyz"],
        ["blueprint", mlp_target, "--input", "1,128,512", "--max-regs", "0"],
        ["blueprint", mlp_target, "--input", "1,128,512", "--max-regs", "-1"],
        ["plan", mlp_target, "--mode", "fuse", "--input", "1,128,512", "--max-regs", "0"],
        ["blueprint", "no_such_pkg_xyz:M", "--input", "1,4"],
        ["blueprint", f"{broken_import_py}:M", "--input", "1,4"],
        ["blueprint", f"{ROOT / 'examples' / 'quickstart_models.py'}:NoSuchAttr", "--input", "1,4"],
        ["blueprint", mlp_target, "--input=-1,8:bf16"],
        ["--llm", "badfield=1"],
    ):
        p_bad = subprocess.run(py + bad_args, cwd=str(ROOT), env=env, capture_output=True, text=True)
        assert p_bad.returncode == 2
        assert p_bad.stdout.strip() == ""
        assert "Traceback" not in p_bad.stderr
        assert "error:" in p_bad.stderr

    # `proofline --help` lists `blueprint` in Subcommands
    p_help = subprocess.run(py + ["--help"], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    assert "blueprint" in p_help.stdout

    # Real stdio MCP session resilience test (`proofline mcp`)
    pkg_ver = _read_pyproject_version()
    mcp_requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "ping"},  # id-less notification -> no response
        42,  # non-dict JSON -> -32600
        {"jsonrpc": "1.0", "id": 2, "method": "ping"},  # bad jsonrpc version -> -32600
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": [1]},  # non-dict params -> -32602
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "proofline_blueprint", "arguments": {"target": qs_target, "input_spec": "oops"}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,256,512", "eval_mode": "false"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,256,512", "max_regs_per_thread": 1.9},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,256,512", "max_halo_radius": 1.9},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": qs_target, "input_spec": "1,256,512", "eval_mod": False},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": f"{mod_file}:BoomModel", "input_spec": "1,8"},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "proofline_blueprint",
                "arguments": {"target": f"{mod_file}:BannerModel", "input_spec": "1,32,32,32"},
            },
        },
        {"jsonrpc": "2.0", "id": 11, "method": "ping"},
        {"jsonrpc": "2.0", "id": 12, "method": "ping", "params": None},  # explicit null params -> -32602
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {"name": "proofline_blueprint", "arguments": None},  # explicit null arguments -> -32602
        },
    ]
    ndjson_in = "\n".join(json.dumps(m) for m in mcp_requests) + "\n"
    p_mcp = subprocess.run(
        py + ["mcp"],
        input=ndjson_in,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "MODEL-BANNER" not in p_mcp.stdout
    assert "MODEL-BANNER-INIT" in p_mcp.stderr
    lines = [ln for ln in p_mcp.stdout.splitlines() if ln.strip()]
    assert len(lines) == 14  # 16 requests minus 2 notifications
    resps = [json.loads(ln) for ln in lines]
    assert resps[0]["id"] == 1 and resps[0]["result"]["serverInfo"]["version"] == pkg_ver
    assert resps[1]["id"] is None and resps[1]["error"]["code"] == -32600
    assert resps[2]["id"] == 2 and resps[2]["error"]["code"] == -32600
    assert resps[3]["id"] == 3 and resps[3]["error"]["code"] == -32602
    for idx, req_id in enumerate((4, 5, 6, 7, 8, 9), start=4):
        assert resps[idx]["id"] == req_id
        assert resps[idx]["result"]["isError"] is True
    assert "trace-boom" in resps[9]["result"]["content"][0]["text"]
    assert resps[10]["id"] == 10 and resps[10]["result"]["isError"] is False
    assert json.loads(resps[10]["result"]["content"][0]["text"])["n_kernels_fused"] >= 1
    assert resps[11]["id"] == 11 and resps[11]["result"] == {}
    assert resps[12]["id"] == 12 and resps[12]["error"]["code"] == -32602
    assert resps[13]["id"] == 13 and resps[13]["error"]["code"] == -32602

    # Content-Length framing: negative Content-Length must return -32600 without swallowing the next frame
    ok_ping = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
    cl_in = b"Content-Length: -1\r\n\r\n" + f"Content-Length: {len(ok_ping)}\r\n\r\n".encode("ascii") + ok_ping
    p_cl = subprocess.run(
        py + ["mcp"],
        input=cl_in,
        cwd=str(ROOT),
        env=env,
        capture_output=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    cl_frames = [
        json.loads(part.split(b"\r\n\r\n", 1)[1].decode("utf-8"))
        for part in p_cl.stdout.split(b"Content-Length:")
        if b"\r\n\r\n" in part
    ]
    assert len(cl_frames) == 2
    assert cl_frames[0]["error"]["code"] == -32600
    assert cl_frames[1]["id"] == 99 and cl_frames[1]["result"] == {}


def test_round2_core_soundness_regressions() -> None:
    from proofline.autodiff_bounds import _hong_kung_gemm_io, dag_from_torch_module
    from proofline.devices import GPU, GPU_PRESETS
    from proofline.formal_prover import derive_symbolic_bounds
    from proofline.fusion_blueprint import plan_fusion_blueprint

    # 1. Hong-Kung GEMM symbolic vs numerical consistency at M=N=K=960, FP32, 16 KiB
    sym = derive_symbolic_bounds("gemm")
    assert "sqrt(2)" in sym["Q_hk_fwd"]
    q_num = _hong_kung_gemm_io(960, 960, 960, 1, 4, 3 * 960 * 960 * 4, 16 * 1024.0)
    assert abs(q_num - 78_200_353.1) < 10.0 and q_num <= 121_651_200.0

    # 2. Manual attention: tril(-inf) stays attn_mask (NOT causal), and scalar scale is preserved
    class _TrilMaskAttn(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = (q @ k.transpose(-2, -1)) * self.scale
            mask = torch.tril(torch.ones(4, 4, device=q.device, dtype=torch.bool), 0)
            return s.masked_fill(mask, float("-inf")).softmax(-1) @ v

    bp_s1 = plan_fusion_blueprint(
        _TrilMaskAttn(0.125),
        (torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8)),
        "rtx5090_measured",
    )
    bp_s2 = plan_fusion_blueprint(
        _TrilMaskAttn(8.0),
        (torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8)),
        "rtx5090_measured",
    )
    fa1, fa2 = bp_s1["kernels"][0], bp_s2["kernels"][0]
    assert "causal_mask" not in fa1["on_the_fly_recompute"]
    assert "attn_mask" in fa1["on_the_fly_recompute"]
    assert fa1["tile_config"].get("scale") == 0.125 and fa2["tile_config"].get("scale") == 8.0

    # 3. Non-contiguous index_select GQA ([1,0,1,0]) must NOT be folded into contiguous GQA
    class _ArbitraryHeadGather(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            idx = torch.tensor([1, 0, 1, 0], device=q.device, dtype=torch.long)
            return F.scaled_dot_product_attention(q, k.index_select(1, idx), v.index_select(1, idx))

    bp_idx = plan_fusion_blueprint(
        _ArbitraryHeadGather(),
        (torch.empty(1, 4, 1, 8), torch.empty(1, 2, 16, 8), torch.empty(1, 2, 16, 8)),
        "rtx5090_measured",
    )
    assert bp_idx["kernels"][-1]["tile_config"].get("gqa_group", 1) == 1
    assert any("index_select" in op for k in bp_idx["kernels"] for op in k["op_names"])

    # 4. Native SDPA invalid head shape rejection + broadcast output shape
    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_bad_sdpa = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 2, 4, 8), torch.empty(1, 3, 4, 8), torch.empty(1, 3, 4, 8)),
        "rtx5090_measured",
    )
    assert bp_bad_sdpa["status"] == "trace_error"

    bp_bcast = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 4, 8), torch.empty(3, 2, 4, 8), torch.empty(3, 2, 4, 8)),
        "rtx5090_measured",
    )
    assert bp_bcast["status"] == "ok"
    assert any("[3,2,4,8]" in out for out in bp_bcast["kernels"][0]["outputs"])

    # 5. Non-square causal pairs (n_q=2, n_kv=8 -> 3 pairs) & empty KV HBM traffic
    class _CausalSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    bp_nsq = plan_fusion_blueprint(
        _CausalSDPA(),
        (torch.empty(1, 1, 2, 4), torch.empty(1, 1, 8, 4), torch.empty(1, 1, 8, 4)),
        "rtx5090_measured",
    )
    # 3 valid pairs * (2*(4+4) + 6) = 66 FLOPs (total < 150 FLOPs, whereas 8 pairs would be >= 176 FLOPs)
    dag_nsq = dag_from_torch_module(
        _CausalSDPA(),
        (torch.empty(1, 1, 2, 4), torch.empty(1, 1, 8, 4), torch.empty(1, 1, 8, 4)),
        dtype="fp32",
    )
    assert dag_nsq.nodes[0].W_fwd < 100.0
    assert bp_nsq["status"] == "ok"

    bp_empty_kv = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 4, 8), torch.empty(1, 1, 0, 8), torch.empty(1, 1, 0, 8)),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp_empty_kv["kernels"][0]["hbm_bytes_fused"] > 0.0

    # 6. Stride-2 DWConv fuses with ReLU & does not inflate Conv FLOPs
    dw_s2 = nn.Sequential(nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=False), nn.ReLU())
    bp_s2 = plan_fusion_blueprint(dw_s2, (1, 16, 64, 64), "rtx5090_measured", dtype="bf16")
    assert bp_s2["n_kernels_fused"] == 1
    assert bp_s2["kernels"][0]["tile_config"]["halo_overhead_pct"] < 20.0

    dw_d2 = nn.Conv2d(16, 16, 3, stride=2, dilation=2, padding=2, groups=16, bias=False)
    comp_gpu = GPU("ComputeOnly", F=1e12, F_fp32=1e9, BW=1e15, t=0.0, tau_graph=0.0, sm_count=1)
    bp_d2 = plan_fusion_blueprint(dw_d2, (1, 16, 64, 64), comp_gpu, dtype="fp32")
    expected_flops = float(16 * 32 * 32 * 9 * 2)  # 294,912 FLOPs
    assert abs(bp_d2["T_fused_est_us"] - (expected_flops / 1e9) * 1e6) < 1e-2

    # 7. Boundary observable writes: `(a, a.clone())` & `x.add_(1.0).sin()`
    class _SdpaClonePair(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a = F.scaled_dot_product_attention(q, k, v)
            return a, a.clone()

    bp_clone = plan_fusion_blueprint(
        _SdpaClonePair(),
        (torch.empty(1, 1, 8, 16), torch.empty(1, 1, 8, 16), torch.empty(1, 1, 8, 16)),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert sum(k["hbm_bytes_fused"] for k in bp_clone["kernels"]) >= 1280.0

    class _MutateInput(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x.add_(1.0)
            return x.sin()

    bp_mut = plan_fusion_blueprint(_MutateInput(), (1, 1024), "rtx5090_measured", dtype="bf16")
    assert bp_mut["kernels"][0]["hbm_bytes_fused"] == 6144.0  # read x + write mutated x + write sin(x)

    # 8. Grad-enabled branch, scalar cache invalidation, H100 occupancy, and infeasible speedup=0.0
    class _GradEnabledBranch(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.sin() if torch.is_grad_enabled() else x.cos()

    bp_grad_tr = plan_fusion_blueprint(_GradEnabledBranch(), (1, 16), "rtx5090_measured", eval_mode=False)
    assert "sin" in [op for k in bp_grad_tr["kernels"] for op in k["op_names"]]

    class _ScalarCacheMod(nn.Module):
        def __init__(self, alpha: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(1, 16))
            self.alpha = alpha

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + (self.w * self.alpha)

    bp_c1 = plan_fusion_blueprint(_ScalarCacheMod(1.0), (1, 16), "rtx5090_measured", eval_mode=True)
    bp_c2 = plan_fusion_blueprint(_ScalarCacheMod(2.0), (1, 16), "rtx5090_measured", eval_mode=True)
    assert bp_c1["eval_cached_subgraphs"][0]["invalidation_key"] != bp_c2["eval_cached_subgraphs"][0]["invalidation_key"]

    bp_h100 = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 64, 128), torch.empty(1, 1, 64, 128), torch.empty(1, 1, 64, 128)),
        "h100",
        dtype="bf16",
    )
    assert bp_h100["kernels"][0]["est_occupancy_pct"] <= 50.0
    assert GPU_PRESETS["h100"].arch == "sm90"

    bp_inf = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 64, 2048), torch.empty(1, 1, 64, 2048), torch.empty(1, 1, 64, 2048)),
        "m4_max",
        dtype="bf16",
    )
    assert bp_inf["status"] == "infeasible" and bp_inf["est_speedup_x"] == 0.0


def test_round3_adversarial_edge_cases() -> None:
    from proofline.autodiff_bounds import dag_from_torch_module
    from proofline.fusion_blueprint import plan_fusion_blueprint

    # 1. Mask view transpose & finite fill (-10000) must stay `attn_mask`, while zero-start slice+unsqueeze `-inf` stays `causal_mask`
    class _TransposedMaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(4, 4, device=q.device, dtype=torch.bool), 1).T
            return (q @ k.transpose(-2, -1)).masked_fill(m, float("-inf")).softmax(-1) @ v

    class _FiniteFillMaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(4, 4, device=q.device, dtype=torch.bool), 1)
            return (q @ k.transpose(-2, -1)).masked_fill(m, -10000.0).softmax(-1) @ v

    class _SlicedCausalAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(8, 8, device=q.device, dtype=torch.bool), 1)[:4, :4].unsqueeze(0).unsqueeze(0)
            return (q @ k.transpose(-2, -1)).masked_fill(m, float("-inf")).softmax(-1) @ v

    qkv4 = (torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8))
    bp_t = plan_fusion_blueprint(_TransposedMaskAttn(), qkv4, "rtx5090_measured")
    bp_f = plan_fusion_blueprint(_FiniteFillMaskAttn(), qkv4, "rtx5090_measured")
    bp_sl = plan_fusion_blueprint(_SlicedCausalAttn(), qkv4, "rtx5090_measured")
    assert "causal_mask" not in bp_t["kernels"][0]["on_the_fly_recompute"]
    assert "attn_mask" in bp_t["kernels"][0]["on_the_fly_recompute"]
    assert "causal_mask" not in bp_f["kernels"][0]["on_the_fly_recompute"]
    assert "attn_mask" in bp_f["kernels"][0]["on_the_fly_recompute"]
    assert "causal_mask" in bp_sl["kernels"][0]["on_the_fly_recompute"]

    # 2. Dynamic tensor scale rejects manual FA (keeps tensor input tracked); softcap preserves pre-scale 0.125
    class _DynTensorScaleAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s_dyn: torch.Tensor) -> torch.Tensor:
            return ((q @ k.transpose(-2, -1)) * s_dyn).softmax(-1) @ v

    bp_dyn = plan_fusion_blueprint(
        _DynTensorScaleAttn(),
        (torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 4)),
        "rtx5090_measured",
    )
    assert bp_dyn["n_flash_attention_kernels"] == 0

    class _PreScaleSoftcapAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            s = ((q * 0.125) @ k.transpose(-2, -1)) / 50.0
            return (torch.tanh(s) * 50.0).softmax(-1) @ v

    bp_sc = plan_fusion_blueprint(_PreScaleSoftcapAttn(), qkv4, "rtx5090_measured")
    assert bp_sc["n_flash_attention_kernels"] == 1
    fa_sc = next(k for k in bp_sc["kernels"] if k["backend"] == "flash_attention")
    assert fa_sc["tile_config"].get("scale") == 0.125
    assert "tanh_softcap" in fa_sc["on_the_fly_recompute"]

    # 3. P.T @ V must NOT fuse as FlashAttention
    class _TransposedProbAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            p = (q @ k.transpose(-2, -1)).softmax(-1)
            return p.transpose(-1, -2) @ v

    bp_pt = plan_fusion_blueprint(_TransposedProbAttn(), qkv4, "rtx5090_measured")
    assert bp_pt["n_flash_attention_kernels"] == 0

    # 4. SDPA mask dtype/broadcast validation & independent K/V heads (4/1/4)
    class _MaskSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    bp_int_mask = plan_fusion_blueprint(
        _MaskSDPA(),
        (torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 8), torch.empty(1, 2, 4, 4, dtype=torch.int64)),
        "rtx5090_measured",
    )
    assert bp_int_mask["status"] == "trace_error"

    bp_bcast_mask = plan_fusion_blueprint(
        _MaskSDPA(),
        (torch.empty(1, 1, 4, 8), torch.empty(1, 1, 4, 8), torch.empty(1, 1, 4, 8), torch.empty(3, 2, 4, 4)),
        "rtx5090_measured",
    )
    assert bp_bcast_mask["status"] == "trace_error"

    class _PlainSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v)

    bp_asym = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 4, 4, 8), torch.empty(1, 1, 4, 8), torch.empty(1, 4, 4, 8)),
        "rtx5090_measured",
    )
    assert bp_asym["status"] == "ok"
    tc_asym = bp_asym["kernels"][0]["tile_config"]
    assert tc_asym["gqa_group"] == 1 and tc_asym["h_k"] == 1 and tc_asym["h_v"] == 4

    # 5. flash_attn_func bottom-right vs PyTorch SDPA top-left causal alignment
    class _FAMod(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return flash_attn_func(q, k, v, causal=True)

    bp_fa28 = plan_fusion_blueprint(
        _FAMod(),
        (torch.empty(1, 2, 1, 4), torch.empty(1, 8, 1, 4), torch.empty(1, 8, 1, 4)),
        "rtx5090_measured",
    )
    assert bp_fa28["kernels"][0]["tile_config"]["causal_alignment"] == "bottom_right"
    dag_fa28 = dag_from_torch_module(
        _FAMod(),
        (torch.empty(1, 2, 1, 4), torch.empty(1, 8, 1, 4), torch.empty(1, 8, 1, 4)),
        dtype="fp32",
    )
    assert dag_fa28.nodes[0].W_fwd == 330.0

    class _CausalSDPA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    bp_sdpa_tl = plan_fusion_blueprint(
        _CausalSDPA(),
        (torch.empty(1, 1, 2, 4), torch.empty(1, 1, 8, 4), torch.empty(1, 1, 8, 4)),
        "rtx5090_measured",
    )
    assert bp_sdpa_tl["kernels"][0]["tile_config"]["causal_alignment"] == "top_left"

    # 6. d_qk == 0 with n_kv > 0 runs softmax + P@V (not empty no-op)
    bp_dqk0 = plan_fusion_blueprint(
        _PlainSDPA(),
        (torch.empty(1, 1, 2, 0), torch.empty(1, 1, 3, 0), torch.empty(1, 1, 3, 2)),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp_dqk0["kernels"][0]["tile_config"]["B_r"] > 0
    assert bp_dqk0["kernels"][0]["hbm_bytes_fused"] > 0.0

    # 7. Frozen biased Linear(8,4) on [3,8]: addmm W_bwd_dx excludes bias add (192, not 204)
    lin = nn.Linear(8, 4, bias=True)
    for p in lin.parameters():
        p.requires_grad_(False)
    dag_lin = dag_from_torch_module(lin, (3, 8), dtype="fp32", input_requires_grad=True, eval_mode=False)
    assert dag_lin.nodes[0].W_fwd == 204.0
    assert dag_lin.nodes[0].W_bwd_dx == 192.0
    assert dag_lin.nodes[0].W_bwd_dw == 0.0

    # 8. Lossless scalar cache invalidation distinguishes close floats and >8 scalars
    class _ManyScalars(nn.Module):
        def __init__(self, s0: float, s8: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(1, 8))
            self.scalars = [s0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, s8]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.w
            for c in self.scalars:
                y = y + c
            return x + y

    bp_sc_a = plan_fusion_blueprint(_ManyScalars(1.0, 1.0), (1, 8), "rtx5090_measured", eval_mode=True)
    bp_sc_b = plan_fusion_blueprint(_ManyScalars(1.000001, 1.0), (1, 8), "rtx5090_measured", eval_mode=True)
    bp_sc_c = plan_fusion_blueprint(_ManyScalars(1.0, 2.0), (1, 8), "rtx5090_measured", eval_mode=True)
    k_a = bp_sc_a["eval_cached_subgraphs"][0]["invalidation_key"]
    k_b = bp_sc_b["eval_cached_subgraphs"][0]["invalidation_key"]
    k_c = bp_sc_c["eval_cached_subgraphs"][0]["invalidation_key"]
    assert len({k_a, k_b, k_c}) == 3

    # 9. Absorbed repeat_interleave GQA reconstructs pre-expand K/V HBM (3072.0 B, not 4096.0 B)
    class _AbsorbRepeatGQA(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1))

    bp_rep = plan_fusion_blueprint(
        _AbsorbRepeatGQA(),
        (torch.empty(1, 4, 8, 16), torch.empty(1, 2, 8, 16), torch.empty(1, 2, 8, 16)),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp_rep["kernels"][0]["hbm_bytes_fused"] == 3072.0
    assert any("[1,2,8,16]" in inp for inp in bp_rep["kernels"][0]["inputs"])

    # 10. Round-4 surgical mask/SDPA checks: `== 2`, `[1,4]` broadcast, `arange(1,5)`, `masked_fill` fill val, `float64` mask
    class _Eq2MaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(4, 4, device=q.device, dtype=torch.bool), 1) == 2
            return (q @ k.transpose(-2, -1)).masked_fill(m, float("-inf")).softmax(-1) @ v

    class _Bcast14MaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(1, 4, device=q.device, dtype=torch.bool), 1)
            return (q @ k.transpose(-2, -1)).masked_fill(m, float("-inf")).softmax(-1) @ v

    class _Arange15MaskAttn(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            i = torch.arange(1, 5, device=q.device)[:, None]
            j = torch.arange(4, device=q.device)[None, :]
            return (q @ k.transpose(-2, -1)).masked_fill(i < j, float("-inf")).softmax(-1) @ v

    for non_causal_mod in (_Eq2MaskAttn(), _Bcast14MaskAttn(), _Arange15MaskAttn()):
        bp_nc = plan_fusion_blueprint(non_causal_mod, qkv4, "rtx5090_measured")
        fa_nc = next(k for k in bp_nc["kernels"] if k["backend"] == "flash_attention")
        assert "causal_mask" not in fa_nc["on_the_fly_recompute"]
        assert "attn_mask" in fa_nc["on_the_fly_recompute"]

    class _FillValAttn(nn.Module):
        def __init__(self, fill_v: float) -> None:
            super().__init__()
            self.fill_v = fill_v

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.triu(torch.ones(4, 4, device=q.device, dtype=torch.bool), 1)
            return (q @ k.transpose(-2, -1)).masked_fill(m, self.fill_v).softmax(-1) @ v

    bp_fv0 = plan_fusion_blueprint(_FillValAttn(0.0), qkv4, "rtx5090_measured")
    bp_fv10k = plan_fusion_blueprint(_FillValAttn(-10000.0), qkv4, "rtx5090_measured")
    assert bp_fv0["kernels"] != bp_fv10k["kernels"]
    assert bp_fv0["kernels"][0]["tile_config"]["score_ops"] != bp_fv10k["kernels"][0]["tile_config"]["score_ops"]

    class _DtypeMaskSDPA(nn.Module):
        def __init__(self, mask_dtype: torch.dtype) -> None:
            super().__init__()
            self.mask_dtype = mask_dtype

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            m = torch.zeros(1, 2, 4, 4, device=q.device, dtype=self.mask_dtype)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m)

    bp_f32_on_bf16 = plan_fusion_blueprint(
        _DtypeMaskSDPA(torch.float32),
        (
            torch.empty(1, 2, 4, 8, dtype=torch.bfloat16),
            torch.empty(1, 2, 4, 8, dtype=torch.bfloat16),
            torch.empty(1, 2, 4, 8, dtype=torch.bfloat16),
        ),
        "rtx5090_measured",
        dtype="bf16",
    )
    assert bp_f32_on_bf16["status"] == "ok"

    bp_f64_mask = plan_fusion_blueprint(
        _DtypeMaskSDPA(torch.float64),
        (
            torch.empty(1, 2, 4, 8, dtype=torch.float32),
            torch.empty(1, 2, 4, 8, dtype=torch.float32),
            torch.empty(1, 2, 4, 8, dtype=torch.float32),
        ),
        "rtx5090_measured",
        dtype="fp32",
    )
    assert bp_f64_mask["status"] == "trace_error"
