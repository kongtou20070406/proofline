"""Tests for v0.6 complex/spectral tracing, meta guards, and custom CUDA/Triton op registry."""

from __future__ import annotations

import functools
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from proofline import (
    GPU_PRESETS,
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    analyze,
    dag_from_torch_module,
    list_custom_ops,
    microarch_report,
    phase_report,
    precision_sweep,
    prove_lower_bound_z3,
    register_custom_op,
    unregister_custom_op,
)


class _AutocastAndCudaGuardBlock(nn.Module):
    def __init__(self, c: int = 32) -> None:
        super().__init__()
        self.proj = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        with torch.autocast(y.device.type, enabled=False):
            y32 = y.float()
            y_norm = y32 * torch.rsqrt(y32.square().mean(dim=1, keepdim=True) + 1e-5)
        with torch.cuda.device(x.device):
            out = y_norm.to(x.dtype)
        return out


class _ComplexViewOnly(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        z = torch.view_as_complex(x.view(b, c // 2, h, w, 2))
        zc = z.conj()
        return torch.view_as_real(zc).reshape(b, c, h, w)


class _ComplexSpectralBlock(nn.Module):
    def __init__(self, c: int = 16) -> None:
        super().__init__()
        self.c = c
        self.mix = nn.Parameter(torch.randn(c // 2, c // 2, dtype=torch.complex64) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # 1. Complex view + complex GEMM under bf16/fp16/fp32
        z = torch.view_as_complex(x.permute(0, 2, 3, 1).contiguous().view(b * h * w, c // 2, 2))
        z_lin = z @ self.mix
        z_mod = z_lin * z  # complex mul (6 FLOPs/elem) + complex add below
        z_img = (z_mod + z_lin).reshape(b, h, w, c // 2).permute(0, 3, 1, 2)
        mag = z_img.abs()
        # 2. 2D RFFT / IRFFT spectral path
        spec = torch.fft.rfft2(mag)
        filt = torch.fft.irfft2(spec, s=(h, w))
        return torch.cat([filt, mag], dim=1)


# Simulated black-box CUDA/Triton extensions that would fail without interception
def selective_scan_fn(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = True,
    return_last_state: bool = False,
) -> torch.Tensor:
    raise RuntimeError("Simulated compiled CUDA selective_scan_cuda extension requires GPU")


def cross_scan_fn(x: torch.Tensor, in_channel_first: bool = True, out_channel_first: bool = True) -> torch.Tensor:
    raise RuntimeError("Simulated Triton cross_scan kernel requires CUDA")


def cross_merge_fn(y: torch.Tensor, in_channel_first: bool = True, out_channel_first: bool = True) -> torch.Tensor:
    raise RuntimeError("Simulated Triton cross_merge kernel requires CUDA")


def flash_attn_func(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    raise RuntimeError("Simulated CUDA flash_attn extension requires GPU")


class _MockSS2DBlock(nn.Module):
    def __init__(self, d_model: int = 32, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.in_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.dwconv = nn.Conv2d(d_model, d_model, 3, padding=1, groups=d_model, bias=True)
        self.x_proj = nn.Conv1d(4 * d_model, 4 * (4 + 2 * d_state), 1, groups=4, bias=False)
        self.dt_proj = nn.Conv1d(16, 4 * d_model, 1, groups=4, bias=True)
        self.A_logs = nn.Parameter(torch.zeros(4 * d_model, d_state))
        self.Ds = nn.Parameter(torch.ones(4 * d_model))
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.scan_partial = functools.partial(selective_scan_fn, delta_softplus=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        l_seq = h * w
        xz = self.in_proj(x.permute(0, 2, 3, 1))
        x_br, z_br = xz.chunk(2, dim=-1)
        x_sp = torch.nn.functional.silu(self.dwconv(x_br.permute(0, 3, 1, 2)))
        xs = cross_scan_fn(x_sp).reshape(b, 4 * c, l_seq)
        proj = self.x_proj(xs)
        dts_r, bs_raw, cs_raw = torch.split(proj, [16, 4 * self.d_state, 4 * self.d_state], dim=1)
        dts = self.dt_proj(dts_r)
        bs = bs_raw.view(b, 4, self.d_state, l_seq)
        cs = cs_raw.view(b, 4, self.d_state, l_seq)
        ys = self.scan_partial(
            xs.float(),
            dts.float(),
            -torch.exp(self.A_logs.float()),
            bs.float(),
            cs.float(),
            self.Ds.float(),
        ).view(b, 4, c, h, w)
        merged = cross_merge_fn(ys).transpose(1, 2)
        gated = self.out_norm(merged) * torch.nn.functional.silu(z_br.reshape(b, l_seq, c))
        return self.out_proj(gated).transpose(1, 2).reshape(b, c, h, w)


class _MockFlashAttnBlock(nn.Module):
    def __init__(self, d_model: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.d_head = d_model // heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, self.d_head)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        out = flash_attn_func(q, k, v, causal=True)
        return self.proj(out.reshape(b, n, d))


def test_meta_autocast_and_cuda_device_guards() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]
    mod = _AutocastAndCudaGuardBlock(32)
    for dt in ("fp32", "bf16"):
        res = analyze(mod, (1, 32, 64, 64), gpu, dtype=dt)
        assert res["ok"] is True, res["error"]
        assert res["W_GFLOP"] > 0.0
        rep = phase_report(mod, (1, 32, 64, 64), gpu=gpu, dtype=dt)
        assert rep["理论最短_前向_秒"] > 0.0

    # Mixed-precision model that leaves residual stream in fp32 before a biased Conv2d (requires AMP fallback)
    class _ExplicitFp32SubgraphNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(16, 16, 3, padding=1, bias=True)
            self.c2 = nn.Conv2d(16, 16, 3, padding=1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.c1(x).float()
            return self.c2(h)

    amp_mod = _ExplicitFp32SubgraphNet()
    r_amp = analyze(amp_mod, (1, 16, 32, 32), gpu, dtype="bf16")
    assert r_amp["ok"] is True, r_amp["error"]
    dag_amp = dag_from_torch_module(amp_mod, (1, 16, 32, 32), dtype="bf16", gpu=gpu)
    assert dag_amp.notes["trace_error"] is None


def test_complex_views_arithmetic_gemm_and_fft() -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    # 1. Pure complex views incur zero kernels and zero HBM traffic
    rv = analyze(_ComplexViewOnly(), (1, 16, 32, 32), gpu, dtype="bf16")
    assert rv["ok"] is True, rv["error"]
    assert rv["n_kernels"] == 0
    assert rv["W_GFLOP"] == 0.0
    assert rv["Q_fused_MB"] == 0.0

    # 2. Complex GEMM = 4x real GEMM FLOPs; complex parameter immutability preserved across fp32/bf16/fp16
    mod = _ComplexSpectralBlock(16)
    mix_before = mod.mix.detach().clone()
    for dt in ("fp32", "bf16", "fp16"):
        r = analyze(mod, (1, 16, 32, 32), gpu, dtype=dt)
        assert r["ok"] is True, r["error"]
        assert r["W_GFLOP"] > 0.0
    assert mod.mix.device.type == "cpu"
    assert mod.mix.dtype == torch.complex64
    assert torch.equal(mod.mix, mix_before)

    # Direct check: complex mm (64, 8) @ (8, 8) = 8 * 64 * 8 * 8 = 32768 FLOPs (4x real 8192)
    class _CplxMM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8, dtype=torch.complex64))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = torch.view_as_complex(x.view(-1, 8, 2))
            return torch.view_as_real(z @ self.w)

    rc = analyze(_CplxMM(), (64, 16), gpu, dtype="fp32")
    assert rc["ok"] is True
    assert round(rc["W_GFLOP"] * 1e9) == 8 * 64 * 8 * 8

    u_rep = microarch_report(mod, (1, 16, 32, 32), gpu=gpu, dtype="bf16")
    assert u_rep["T_alu_us"] > 0.0


def test_builtin_ssm_and_flash_attn_interception_and_z3() -> None:
    pytest.importorskip("z3")
    gpu = GPU_PRESETS["rtx5090_measured"]
    assert "selective_scan_fn" in list_custom_ops()

    ssm = _MockSS2DBlock(d_model=32, d_state=16)
    for dt in ("fp32", "bf16"):
        r = analyze(ssm, (1, 32, 64, 64), gpu, dtype=dt)
        assert r["ok"] is True, r["error"]
        assert r["custom_ops_used"].get("selective_scan_fn") == 1
        assert r["custom_ops_used"].get("cross_scan_fn") == 1
        assert r["custom_ops_used"].get("cross_merge_fn") == 1
        # S6 scan alone contributes >= 9 * 1 * 128 * 4096 * 16 = 75.497M FLOPs
        assert r["W_GFLOP"] * 1e9 > 75.0e6

    # Verify original Python function was restored cleanly after tracing
    with pytest.raises(RuntimeError, match="Simulated compiled CUDA"):
        selective_scan_fn(torch.zeros(1, 4, 8), torch.zeros(1, 4, 8), torch.zeros(4, 2), torch.zeros(1, 1, 2, 8), torch.zeros(1, 1, 2, 8))

    # Full Z3, microarch, and precision sweep compatibility on intercepted DAG
    dag = dag_from_torch_module(ssm, (1, 32, 64, 64), dtype="bf16", gpu=gpu)
    assert dag.notes["trace_error"] is None
    assert dag.notes["custom_ops_used"]["selective_scan_fn"] == 1
    z3_cert = prove_lower_bound_z3(dag, gpu, phase="forward")
    assert z3_cert["proven"] is True
    sw = precision_sweep(ssm, (1, 32, 64, 64), gpu)
    assert len(sw) >= 3

    fa = _MockFlashAttnBlock(128, 4)
    r_fa = analyze(fa, (2, 256, 128), gpu, dtype="bf16")
    assert r_fa["ok"] is True
    assert r_fa["custom_ops_used"].get("flash_attn_func") == 1


def test_user_custom_op_module_and_cli_hook(tmp_path: Path) -> None:
    gpu = GPU_PRESETS["rtx5090_measured"]

    def my_cuda_stencil(x: torch.Tensor, steps: int = 5) -> torch.Tensor:
        raise RuntimeError("Custom CUDA stencil binary not loaded")

    class _StencilNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(16, 16, 1, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return my_cuda_stencil(self.conv(x), steps=5)

    spec = CustomOpSpec(
        name="my_cuda_stencil",
        meta_fn=lambda x, steps=5: torch.empty_like(x),
        cost_fn=lambda x, steps=5, out=None: CustomOpCost(
            name="my_cuda_stencil",
            kind="conv",
            flops_fwd=float(36 * steps * x.numel()),
            bytes_read=int(x.numel() * x.element_size()),
            bytes_write=int(x.numel() * x.element_size()),
            kernels=1,
            serial_steps=1.0,
        ),
        match_names=("my_cuda_stencil",),
    )

    net = _StencilNet()
    res = analyze(net, (1, 16, 64, 64), gpu, dtype="fp32", custom_ops={my_cuda_stencil: spec})
    assert res["ok"] is True
    assert res["custom_ops_used"] == {"my_cuda_stencil": 1}

    # Opaque nn.Module interception
    class _OpaqueCudaLayer(nn.Module):
        def __init__(self, c: int = 16) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(c, c))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("Opaque C++ pybind module")

    mspec = CustomModuleSpec(
        name="OpaqueCudaLayer",
        meta_fn=lambda mod, args, kw: torch.empty_like(args[0]),
        cost_fn=lambda mod, args, kw, out: CustomOpCost(
            name="OpaqueCudaLayer",
            kind="gemm",
            flops_fwd=float(2 * args[0].numel() * mod.weight.shape[0]),
            kernels=1,
        ),
    )
    seq = nn.Sequential(nn.Linear(16, 16, bias=False), _OpaqueCudaLayer(16))
    res_m = analyze(seq, (4, 64, 16), gpu, dtype="bf16", custom_modules={_OpaqueCudaLayer: mspec})
    assert res_m["ok"] is True
    assert res_m["custom_ops_used"] == {"OpaqueCudaLayer": 1}

    # Global register + unregister round-trip + CLI --custom-ops hook
    register_custom_op(spec)
    try:
        assert "my_cuda_stencil" in list_custom_ops()
    finally:
        unregister_custom_op("my_cuda_stencil")
    assert "my_cuda_stencil" not in list_custom_ops()

    hook_py = tmp_path / "custom_hook.py"
    hook_py.write_text(
        "import torch, torch.nn as nn\n"
        "from proofline import CustomOpCost, register_custom_op\n"
        "def ext_kernel(x):\n"
        "    raise RuntimeError('needs cuda')\n"
        "class HookModel(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(32, 32, bias=False)\n"
        "    def forward(self, x):\n"
        "        return ext_kernel(self.fc(x))\n"
        "def build():\n"
        "    return HookModel()\n"
        "def setup():\n"
        "    register_custom_op('ext_kernel',\n"
        "        meta_fn=lambda x: torch.empty_like(x),\n"
        "        cost_fn=lambda x, out=None: CustomOpCost(name='ext_kernel', flops_fwd=float(10 * x.numel())))\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-E",
            "-s",
            "-X",
            "utf8",
            "-B",
            "-m",
            "proofline.cli",
            "--custom-ops",
            f"{hook_py}:setup",
            "--model",
            f"{hook_py}:build",
            "--input",
            "1,64,32",
            "--dtype",
            "bf16",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "build" in proc.stdout
    assert "*" not in proc.stdout
