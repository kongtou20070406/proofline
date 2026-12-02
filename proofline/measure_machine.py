"""Calibrate (F_bf16, F_fp32, F_sfu, BW, host_bw_gbs, tau_eager, tau_graph) on CUDA / ROCm / MPS / CPU."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import subprocess
import sys
import time

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _sfu_register_chain_kernel(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        v = tl.load(in_ptr + offs, mask=mask, other=0.5)
        # 64 bounded non-cancelling iterations in registers: v <- rsqrt(exp2(v)) in (0.73, 0.97)
        # Each iteration issues 1 `mufu.ex2` + 1 `mufu.rsq` = 2 pure hardware SFU ops (128 SFU ops / elem).
        for _ in tl.static_range(64):
            v = tl.rsqrt(tl.math.exp2(v))
        tl.store(out_ptr + offs, v, mask=mask)


def _detect_host_ram_gb() -> float:
    """Detect physical host / unified RAM in decimal GB across macOS, Linux, and Windows."""
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return float(int(out)) / 1e9
        if sys.platform.startswith("linux") and hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return float(pages * page_sz) / 1e9
        if sys.platform == "win32":

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / 1e9
    except Exception:
        pass
    return 0.0


def _detect_mps_device_and_unified() -> tuple[str, bool]:
    """Return `(device_name, is_unified_memory)` for macOS Metal/MPS devices."""
    arch_m = platform.machine().lower()
    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL, timeout=3
            ).strip()
            if brand:
                if brand.lower().startswith("apple"):
                    return brand, True
                # Intel Mac: query discrete Metal GPU instead of CPU brand
                try:
                    sp_disp = subprocess.check_output(
                        ["system_profiler", "SPDisplaysDataType"], text=True, stderr=subprocess.DEVNULL, timeout=5
                    )
                    m_gpu = re.search(r"Chipset Model:\s*(.+)", sp_disp)
                    if m_gpu:
                        return m_gpu.group(1).strip(), False
                except Exception:
                    pass
                return f"Mac-MPS-Discrete ({brand})", False
        except Exception:
            pass
        try:
            sp = subprocess.check_output(
                ["system_profiler", "SPHardwareDataType"], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
            m = re.search(r"Chip:\s*(.+)", sp)
            if m:
                chip = m.group(1).strip()
                return chip, chip.lower().startswith("apple")
        except Exception:
            pass
    is_arm = arch_m in ("arm64", "aarch64")
    return f"Apple-MPS ({arch_m})", is_arm


def _detect_apple_silicon_chip() -> str:
    """Detect Apple Silicon SoC brand string (or discrete Mac Metal GPU) on macOS."""
    return _detect_mps_device_and_unified()[0]


def _sfu_chain_64(v: torch.Tensor) -> torch.Tensor:
    for _ in range(64):
        v = torch.rsqrt(torch.exp2(v))
    return v


def _measure_sfu_peak(dev_or_str: torch.device | str, it_bw: int) -> tuple[float, str]:
    """Measure SFU throughput; returns `(flops_per_s, method_name)`."""
    dev_obj = torch.device(dev_or_str) if isinstance(dev_or_str, str) else dev_or_str
    dev_type = dev_obj.type
    if dev_type == "cuda" and HAS_TRITON:
        try:
            sfu_n = 2 * 1024 * 1024
            with torch.cuda.device(dev_obj):
                s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
                s_out = torch.empty_like(s_in)
                grid = (sfu_n // 256,)
                t_sfu = _best(
                    lambda: _sfu_register_chain_kernel[grid](s_in, s_out, sfu_n, BLOCK_SIZE=256),
                    dev_obj=dev_obj,
                    it=max(16, it_bw * 2),
                    rep=5,
                )
            return (128.0 * sfu_n) / t_sfu, "triton_register_chain_128op"
        except Exception:
            pass

    if dev_type != "cpu" and hasattr(torch, "compile"):
        try:
            sfu_n = 2 * 1024 * 1024
            s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
            compiled_fn = torch.compile(_sfu_chain_64)
            _ = compiled_fn(s_in)
            _sync(dev_obj)
            t_sfu = _best(lambda: compiled_fn(s_in), dev_obj=dev_obj, it=max(16, it_bw * 2), rep=5)
            return (128.0 * sfu_n) / t_sfu, "torch_compile_register_chain_128op"
        except Exception:
            pass

    sfu_n = 262144 if dev_type != "cpu" else 16384
    s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
    if dev_type == "cuda":
        with torch.cuda.device(dev_obj):
            g_sfu = torch.cuda.CUDAGraph()
            s_out = torch.empty_like(s_in)
            with torch.cuda.graph(g_sfu):
                v = s_in
                for _ in range(16):
                    v = torch.rsqrt(torch.exp2(v))
                s_out.copy_(v)
            t_sfu = _best(lambda: g_sfu.replay(), dev_obj=dev_obj, it=max(10, it_bw * 2), rep=3)
        return (32.0 * sfu_n) / t_sfu, "cudagraph_l2_unfused_chain_32op"

    t_sfu = _best(lambda: _sfu_chain_64(s_in), dev_obj=dev_obj, it=max(3, it_bw), rep=3)
    return (128.0 * sfu_n) / t_sfu, "eager_l2_unfused_chain_128op"


def detect_backend() -> str:
    """Auto-detect compute backend: 'cuda' (NVIDIA/AMD ROCm), 'mps' (Apple Silicon), or 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sync(dev_obj: torch.device | str) -> None:
    d = torch.device(dev_obj) if isinstance(dev_obj, str) else dev_obj
    if d.type == "cuda":
        torch.cuda.synchronize(d)
    elif d.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _best(fn, dev_obj: torch.device | str = "cpu", it: int = 20, rep: int = 3) -> float:
    for _ in range(3):
        fn()
    _sync(dev_obj)
    best = 1e9
    for _ in range(rep):
        t0 = time.perf_counter()
        for _ in range(it):
            fn()
        _sync(dev_obj)
        best = min(best, (time.perf_counter() - t0) / max(1, it))
    return max(best, 1e-12)


def measure(dev: str | None = None, n: int | None = None) -> dict:
    """Run a fast hardware calibration microbenchmark on CUDA (including indexed `cuda:k`), MPS, or CPU."""
    backend_raw = dev if dev is not None else detect_backend()
    dev_obj = torch.device(backend_raw)
    dev_type = dev_obj.type
    is_unified_mem = True

    if dev_type == "cpu":
        n_gemm = int(n) if n is not None else 512
        n_vec = 32 * 1024 * 1024 if n is None else max(1024 * 1024, int(n) * 4096)
        it_fast, it_gemm, it_bw = 200, 5, 4
        device_name = platform.processor() or "CPU"
        vram_gb = _detect_host_ram_gb()
    elif dev_type == "mps":
        n_gemm = int(n) if n is not None else 4096
        n_vec = 64 * 1024 * 1024
        it_fast, it_gemm, it_bw = 500, 12, 16
        device_name, is_unified_mem = _detect_mps_device_and_unified()
        vram_gb = _detect_host_ram_gb() if is_unified_mem else 0.0
        if vram_gb <= 0.0 and hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
            try:
                vram_gb = float(torch.mps.recommended_max_memory()) / 1e9
            except Exception:
                vram_gb = 0.0
    else:
        dev_idx = int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        dev_obj = torch.device("cuda", dev_idx)
        is_unified_mem = False
        n_gemm = int(n) if n is not None else 8192
        n_vec = 128 * 1024 * 1024
        it_fast, it_gemm, it_bw = 5000, 10, 10
        device_name = torch.cuda.get_device_name(dev_idx)
        props = torch.cuda.get_device_properties(dev_idx)
        vram_gb = float(props.total_memory) / 1e9

    x = torch.randn(1024, device=dev_obj, dtype=torch.float32)

    tau_eager = _best(lambda: x + 1.0, dev_obj=dev_obj, it=it_fast, rep=3)

    if dev_type == "cuda":
        with torch.cuda.device(dev_obj):
            g = torch.cuda.CUDAGraph()
            static_x = torch.ones(1024, device=dev_obj, dtype=torch.float32)
            static_y = torch.empty_like(static_x)
            chain_len = 64
            with torch.cuda.graph(g):
                cur = static_x
                for _ in range(chain_len):
                    cur = cur + 1.0
                static_y.copy_(cur)
            tau_graph = _best(lambda: g.replay(), dev_obj=dev_obj, it=500, rep=3) / float(chain_len)
            del static_x, static_y, g
        tau_graph_measured = True
        tau_graph_method = "cudagraph_replay_64op"
    else:
        tau_graph = tau_eager * 0.25
        tau_graph_measured = False
        tau_graph_method = "heuristic_0.25x_tau_eager"

    bf16_ok = (dev_type != "cuda") or bool(torch.cuda.is_bf16_supported())
    dt_low = torch.bfloat16 if bf16_ok else torch.float16
    try:
        a16 = torch.randn(n_gemm, n_gemm, device=dev_obj, dtype=dt_low)
        b16 = torch.randn(n_gemm, n_gemm, device=dev_obj, dtype=dt_low)
        _ = a16 @ b16
    except Exception:
        if dt_low == torch.bfloat16:
            dt_low = torch.float16
            a16 = torch.randn(n_gemm, n_gemm, device=dev_obj, dtype=dt_low)
            b16 = torch.randn(n_gemm, n_gemm, device=dev_obj, dtype=dt_low)
        else:
            raise
    f_low16 = (2.0 * (n_gemm**3)) / _best(lambda: a16 @ b16, dev_obj=dev_obj, it=it_gemm, rep=3)
    low16_dtype_name = "bf16" if dt_low == torch.bfloat16 else "fp16"
    del a16, b16

    n32 = max(128, n_gemm // 2)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev_type == "cuda" else None
    if dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        a32 = torch.randn(n32, n32, device=dev_obj, dtype=torch.float32)
        b32 = torch.randn(n32, n32, device=dev_obj, dtype=torch.float32)
        f_fp32 = (2.0 * (n32**3)) / _best(lambda: a32 @ b32, dev_obj=dev_obj, it=it_gemm, rep=3)
        del a32, b32
    finally:
        if dev_type == "cuda" and prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    f_sfu_val, sfu_method = _measure_sfu_peak(dev_obj, it_bw)
    sfu_fused = "unfused" not in sfu_method

    buf_src = torch.randn(n_vec, device=dev_obj, dtype=torch.float16)
    buf_dst = torch.empty_like(buf_src)
    bw_working_set_mb = (buf_src.numel() * buf_src.element_size() * 2) / 1e6
    bw = (buf_src.numel() * buf_src.element_size() * 2) / _best(
        lambda: buf_dst.copy_(buf_src), dev_obj=dev_obj, it=it_bw, rep=(5 if dev_type != "cpu" else 3)
    )
    del buf_src, buf_dst, x

    if dev_type == "cuda":
        xfer_elems = 32 * 1024 * 1024
        h_buf = torch.empty(xfer_elems, dtype=torch.float16, pin_memory=True)
        d_buf = torch.empty(xfer_elems, dtype=torch.float16, device=dev_obj)
        t_h2d = _best(lambda: d_buf.copy_(h_buf, non_blocking=False), dev_obj=dev_obj, it=5, rep=3)
        host_bw_gbs = (h_buf.numel() * h_buf.element_size() / t_h2d) / 1e9
        del h_buf, d_buf
        torch.cuda.empty_cache()
    elif is_unified_mem:
        host_bw_gbs = bw / 1e9
    else:
        xfer_elems = 16 * 1024 * 1024
        h_buf = torch.empty(xfer_elems, dtype=torch.float16)
        d_buf = torch.empty(xfer_elems, dtype=torch.float16, device=dev_obj)
        t_h2d = _best(lambda: d_buf.copy_(h_buf), dev_obj=dev_obj, it=4, rep=3)
        host_bw_gbs = (h_buf.numel() * h_buf.element_size() / t_h2d) / 1e9
        del h_buf, d_buf

    return {
        "device_name": device_name,
        "device": device_name,
        "backend": str(dev_obj),
        "unified_memory": is_unified_mem,
        "vram_detected": vram_gb > 0.0,
        "vram_gb": round(vram_gb, 2) if vram_gb > 0.0 else None,
        "tensor_gemm_dtype": low16_dtype_name,
        "F": f_low16,
        "F_bf16": f_low16 if low16_dtype_name == "bf16" else None,
        "F_fp16": f_low16 if low16_dtype_name == "fp16" else None,
        "F_fp32": f_fp32,
        "F_sfu": f_sfu_val if (sfu_fused or dev_type == "cpu") else None,
        "F_sfu_unfused_fallback": None if (sfu_fused or dev_type == "cpu") else f_sfu_val,
        "sfu_is_register_fused": sfu_fused,
        "sfu_method": sfu_method,
        "BW": bw,
        "bw_working_set_MB": round(bw_working_set_mb, 2),
        "host_bw_gbs": host_bw_gbs,
        "t": tau_eager,
        "tau_eager": tau_eager,
        "tau_graph": tau_graph,
        "tau_graph_measured": tau_graph_measured,
        "tau_graph_method": tau_graph_method,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibrate Proofline hardware constants.")
    p.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    p.add_argument("--n", type=int, default=None, help="GEMM matrix dimension")
    p.add_argument("--json", action="store_true", help="print clean JSON output only")
    args = p.parse_args(argv)

    r = measure(dev=args.device, n=args.n)
    print(json.dumps(r, indent=2))
    if not args.json:
        print()
        clean_tag = re.sub(r"\s+", "-", r["device_name"].strip()) or str(r["backend"])
        f_sfu_disp = r["F_sfu"] if r["F_sfu"] is not None else (r["F_sfu_unfused_fallback"] or 0.0)
        vram_disp = r["vram_gb"] if r["vram_gb"] is not None else 0.0
        print(
            '    GPU("%s", %.3e, %.3e, %.3e, F_fp32=%.3e, F_sfu=%.3e, tau_graph=%.3e, tau_eager=%.3e, vram_gb=%.2f, host_bw_gbs=%.2f),'
            % (
                clean_tag,
                r["F"],
                r["BW"],
                r["tau_eager"],
                r["F_fp32"],
                f_sfu_disp,
                r["tau_graph"],
                r["tau_eager"],
                vram_disp,
                r["host_bw_gbs"],
            )
        )


if __name__ == "__main__":
    main()
