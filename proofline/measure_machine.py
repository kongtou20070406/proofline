"""Calibrate (F_bf16, F_fp16, F_fp32, F_sfu, BW, host_bw_gbs, tau_eager, tau_graph) on CUDA / ROCm / MPS / CPU."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import warnings

# Suppress PyTorch's C++/Python initialization warning when optional `numpy` is absent
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch  # noqa: E402

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_GIB = float(1024**3)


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


def _detect_host_ram_bytes() -> int:
    """Detect physical host / unified RAM in exact bytes across macOS, Linux, and Windows."""
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            return int(out)
        if sys.platform.startswith("linux") and hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                return int(pages * page_sz)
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
                return int(stat.ullTotalPhys)
    except Exception:
        pass
    return 0


def _detect_host_ram_gb() -> float:
    """Detect physical host / unified RAM in binary GiB (`2^30` bytes)."""
    raw = _detect_host_ram_bytes()
    return float(raw) / _GIB if raw > 0 else 0.0


def _detect_darwin_gpu_cores() -> int:
    """Query Apple Silicon GPU core count via fast `ioreg` with `system_profiler` fallback."""
    if sys.platform != "darwin":
        return 0
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    try:
        sp_disp = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        m = re.search(r"Total Number of Cores:\s*(\d+)", sp_disp)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


def _detect_mps_wired_limit_bytes() -> int:
    """Detect macOS Metal / MPS maximum recommended wired GPU allocation in bytes."""
    limit_b = 0
    if hasattr(torch, "mps") and hasattr(torch.mps, "recommended_max_memory"):
        try:
            limit_b = int(torch.mps.recommended_max_memory())
        except Exception:
            limit_b = 0
    if sys.platform == "darwin":
        try:
            wired_mb = int(
                subprocess.check_output(
                    ["sysctl", "-n", "iogpu.wired_limit_mb"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
            )
            if wired_mb > 0:
                limit_b = wired_mb * 1024 * 1024
        except Exception:
            pass
    return max(0, limit_b)


def _detect_mps_device_and_unified() -> tuple[str, bool, int]:
    """Return `(device_name, is_unified_memory, gpu_cores)` for macOS Metal/MPS devices."""
    arch_m = platform.machine().lower()
    gpu_cores = _detect_darwin_gpu_cores()
    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL, timeout=3
            ).strip()
            if brand:
                if brand.lower().startswith("apple"):
                    label = f"{brand} ({gpu_cores}-core GPU)" if gpu_cores > 0 and "core" not in brand.lower() else brand
                    return label, True, gpu_cores
                try:
                    sp_disp = subprocess.check_output(
                        ["system_profiler", "SPDisplaysDataType"], text=True, stderr=subprocess.DEVNULL, timeout=5
                    )
                    m_gpu = re.search(r"Chipset Model:\s*(.+)", sp_disp)
                    if m_gpu:
                        return m_gpu.group(1).strip(), False, gpu_cores
                except Exception:
                    pass
                return f"Mac-MPS-Discrete ({brand})", False, gpu_cores
        except Exception:
            pass
        try:
            sp = subprocess.check_output(
                ["system_profiler", "SPHardwareDataType"], text=True, stderr=subprocess.DEVNULL, timeout=5
            )
            m = re.search(r"Chip:\s*(.+)", sp)
            if m:
                chip = m.group(1).strip()
                is_ap = chip.lower().startswith("apple")
                label = f"{chip} ({gpu_cores}-core GPU)" if (is_ap and gpu_cores > 0 and "core" not in chip.lower()) else chip
                return label, is_ap, gpu_cores
        except Exception:
            pass
    is_arm = arch_m in ("arm64", "aarch64")
    return f"Apple-MPS ({arch_m})", is_arm, gpu_cores


def _detect_apple_silicon_chip() -> str:
    """Detect Apple Silicon SoC brand string (or discrete Mac Metal GPU) on macOS."""
    return _detect_mps_device_and_unified()[0]


def _apple_slc_bytes_estimate(name: str, gpu_cores: int) -> float:
    low = name.lower()
    if "ultra" in low or gpu_cores >= 60:
        return 96e6
    if "max" in low or gpu_cores >= 30:
        return 48e6
    if "pro" in low or gpu_cores >= 14:
        return 24e6
    return 8e6


def _sfu_chain_64(v: torch.Tensor) -> torch.Tensor:
    for _ in range(64):
        v = torch.rsqrt(torch.exp2(v))
    return v


_sfu_chain_32 = _sfu_chain_64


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


def _capture_cuda_graph_safe(dev_obj: torch.device, body_fn) -> torch.cuda.CUDAGraph:
    """Capture a CUDA Graph on a dedicated non-default stream with warmup & thread-local error mode."""
    with torch.cuda.device(dev_obj):
        cap_stream = torch.cuda.Stream(device=dev_obj)
        cap_stream.wait_stream(torch.cuda.current_stream(dev_obj))
        with torch.cuda.stream(cap_stream):
            for _ in range(3):
                body_fn()
        torch.cuda.current_stream(dev_obj).wait_stream(cap_stream)
        torch.cuda.synchronize(dev_obj)

        g = torch.cuda.CUDAGraph()
        try:
            ctx = torch.cuda.graph(g, stream=cap_stream, capture_error_mode="thread_local")
        except TypeError:
            ctx = torch.cuda.graph(g, stream=cap_stream)
        with ctx:
            body_fn()
        torch.cuda.synchronize(dev_obj)
        return g


def _bench_stats(
    fn,
    dev_obj: torch.device | str = "cpu",
    it: int = 20,
    rep: int = 3,
    min_window_s: float = 0.0,
    max_it: int = 2000,
    use_cuda_events: bool = False,
    use_triton_do_bench: bool = True,
) -> tuple[float, float, float]:
    """Return `(best_per_call_s, median_per_call_s, spread_pct)` using `triton.testing.do_bench`
    (with automatic CUDA L2 cache flushing) when available, falling back to CUDA Events or host timing."""
    d_obj = torch.device(dev_obj) if isinstance(dev_obj, str) else dev_obj
    if (
        use_cuda_events
        and use_triton_do_bench
        and d_obj.type == "cuda"
        and HAS_TRITON
        and hasattr(triton, "testing")
        and hasattr(triton.testing, "do_bench")
    ):
        try:
            rep_ms = max(50, int(round(max(min_window_s, 0.025) * 2000.0)))
            with torch.cuda.device(d_obj):
                res = triton.testing.do_bench(fn, warmup=25, rep=rep_ms, quantiles=(0.2, 0.5, 0.8))
            if isinstance(res, (tuple, list)) and len(res) >= 3:
                q20, q50, q80 = float(res[0]), float(res[1]), float(res[2])
                best_s = max(q20 * 1e-3, 1e-12)
                med_s = max(q50 * 1e-3, 1e-12)
                spread_pct = 100.0 * max(0.0, q80 - q20) / max(q50, 1e-12)
                return best_s, med_s, spread_pct
        except Exception:
            pass

    for _ in range(3):
        fn()
    _sync(d_obj)

    eff_it = max(1, int(it))
    if min_window_s > 0.0:
        probe_it = min(eff_it, 4)
        t_p0 = time.perf_counter()
        for _ in range(probe_it):
            fn()
        _sync(d_obj)
        per_call = max((time.perf_counter() - t_p0) / float(probe_it), 1e-7)
        if per_call * eff_it < min_window_s:
            eff_it = min(max_it, max(eff_it, int(math.ceil(min_window_s / per_call))))

    samples: list[float] = []
    use_ev = bool(use_cuda_events and d_obj.type == "cuda")
    for _ in range(max(1, int(rep))):
        if use_ev:
            with torch.cuda.device(d_obj):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                for _ in range(eff_it):
                    fn()
                ev_e.record()
                torch.cuda.synchronize(d_obj)
                elapsed_s = float(ev_s.elapsed_time(ev_e)) * 1e-3
        else:
            t0 = time.perf_counter()
            for _ in range(eff_it):
                fn()
            _sync(d_obj)
            elapsed_s = time.perf_counter() - t0
        samples.append(max(elapsed_s / float(eff_it), 1e-12))

    best = min(samples)
    med = statistics.median(samples)
    spread_pct = 100.0 * (max(samples) - best) / max(med, 1e-12) if len(samples) > 1 else 0.0
    return best, med, spread_pct


def _best(fn, dev_obj: torch.device | str = "cpu", it: int = 20, rep: int = 3) -> float:
    return _bench_stats(fn, dev_obj=dev_obj, it=it, rep=rep)[0]


def _measure_sfu_peak_stats(dev_or_str: torch.device | str, it_bw: int, min_window_s: float = 0.0) -> tuple[float, str, float]:
    """Measure SFU throughput; returns `(flops_per_s, method_name, spread_pct)`."""
    dev_obj = torch.device(dev_or_str) if isinstance(dev_or_str, str) else dev_or_str
    dev_type = dev_obj.type
    if dev_type == "cuda" and HAS_TRITON:
        try:
            sfu_n = 2 * 1024 * 1024
            with torch.cuda.device(dev_obj):
                s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
                s_out = torch.empty_like(s_in)
                grid = (sfu_n // 256,)
                t_sfu, _, sp_pct = _bench_stats(
                    lambda: _sfu_register_chain_kernel[grid](s_in, s_out, sfu_n, BLOCK_SIZE=256),
                    dev_obj=dev_obj,
                    it=max(16, it_bw * 2),
                    rep=5,
                    min_window_s=min_window_s,
                    use_cuda_events=True,
                )
            return (128.0 * sfu_n) / t_sfu, "triton_register_chain_128op", sp_pct
        except Exception:
            pass

    if dev_type != "cpu" and hasattr(torch, "compile"):
        try:
            sfu_n = 2 * 1024 * 1024
            s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
            compiled_fn = torch.compile(_sfu_chain_64)
            _ = compiled_fn(s_in)
            _sync(dev_obj)
            t_sfu, _, sp_pct = _bench_stats(
                lambda: compiled_fn(s_in),
                dev_obj=dev_obj,
                it=max(16, it_bw * 2),
                rep=5,
                min_window_s=min_window_s,
            )
            return (128.0 * sfu_n) / t_sfu, "torch_compile_register_chain_128op", sp_pct
        except Exception:
            pass

    sfu_n = 262144 if dev_type != "cpu" else 16384
    s_in = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
    if dev_type == "cuda":
        with torch.cuda.device(dev_obj):
            s_out = torch.empty_like(s_in)

            def _sfu_body() -> None:
                v = s_in
                for _ in range(16):
                    v = torch.rsqrt(torch.exp2(v))
                s_out.copy_(v)

            g_sfu = _capture_cuda_graph_safe(dev_obj, _sfu_body)
            t_sfu, _, sp_pct = _bench_stats(
                lambda: g_sfu.replay(),
                dev_obj=dev_obj,
                it=max(10, it_bw * 2),
                rep=3,
                min_window_s=min_window_s,
                use_cuda_events=True,
            )
        return (32.0 * sfu_n) / t_sfu, "cudagraph_l2_unfused_chain_32op", sp_pct

    t_sfu, _, sp_pct = _bench_stats(lambda: _sfu_chain_64(s_in), dev_obj=dev_obj, it=max(3, it_bw), rep=3)
    return (128.0 * sfu_n) / t_sfu, "eager_l2_unfused_chain_128op", sp_pct


def _measure_sfu_peak(dev_or_str: torch.device | str, it_bw: int) -> tuple[float, str]:
    """Measure SFU throughput; returns `(flops_per_s, method_name)`."""
    val, method, _ = _measure_sfu_peak_stats(dev_or_str, it_bw=it_bw)
    return val, method


def _measure_gemm_dtype(dev_obj: torch.device, n_dim: int, dt: torch.dtype, it_gemm: int, min_window_s: float) -> tuple[float | None, float]:
    try:
        a = torch.randn(n_dim, n_dim, device=dev_obj, dtype=dt)
        b = torch.randn(n_dim, n_dim, device=dev_obj, dtype=dt)
        _ = a @ b
        _sync(dev_obj)
        t_best, _, sp_pct = _bench_stats(
            lambda: a @ b, dev_obj=dev_obj, it=it_gemm, rep=3, min_window_s=min_window_s, max_it=256, use_cuda_events=True
        )
        del a, b
        return (2.0 * (n_dim**3)) / t_best, sp_pct
    except Exception:
        return None, 0.0


def measure(dev: str | None = None, n: int | None = None) -> dict:
    """Run a hardware calibration microbenchmark on CUDA (including indexed `cuda:k`), MPS, or CPU."""
    backend_raw = dev if dev is not None else detect_backend()
    dev_obj = torch.device(backend_raw)
    dev_type = dev_obj.type
    is_unified_mem = True
    min_win_s = 0.025 if (dev_type != "cpu" and n is None) else 0.0

    vendor = "cpu"
    arch = "generic"
    sm_count = max(1, os.cpu_count() or 1)
    sram_bytes = 0.0
    smem_per_sm_kb = 64.0
    mps_rec_bytes = 0

    if dev_type == "cpu":
        n_gemm = int(n) if n is not None else 512
        n_vec = 32 * 1024 * 1024 if n is None else max(1024 * 1024, int(n) * 4096)
        it_fast, it_gemm, it_bw = 200, 5, 4
        device_name = platform.processor() or "CPU"
        vram_bytes = _detect_host_ram_bytes()
    elif dev_type == "mps":
        n_gemm = int(n) if n is not None else 4096
        n_vec = 64 * 1024 * 1024
        it_fast, it_gemm, it_bw = 500, 12, 16
        device_name, is_unified_mem, gpu_cores = _detect_mps_device_and_unified()
        vendor = "apple" if is_unified_mem else "amd"
        low_dn = device_name.lower()
        for tag in ("m4", "m3", "m2", "m1"):
            if tag in low_dn:
                arch = f"apple_{tag}"
                break
        else:
            arch = "apple_mps"
        sm_count = gpu_cores if gpu_cores > 0 else 10
        smem_per_sm_kb = 32.0
        sram_bytes = _apple_slc_bytes_estimate(device_name, sm_count) if is_unified_mem else 0.0
        mps_rec_bytes = _detect_mps_wired_limit_bytes()
        vram_bytes = _detect_host_ram_bytes() if is_unified_mem else mps_rec_bytes
        if vram_bytes <= 0:
            vram_bytes = mps_rec_bytes
    else:
        dev_idx = int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        dev_obj = torch.device("cuda", dev_idx)
        is_unified_mem = False
        n_gemm = int(n) if n is not None else 8192
        n_vec = 128 * 1024 * 1024
        it_fast, it_gemm, it_bw = 5000, 10, 10
        device_name = torch.cuda.get_device_name(dev_idx)
        props = torch.cuda.get_device_properties(dev_idx)
        vram_bytes = int(props.total_memory)
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        arch = f"sm{props.major}{props.minor}" if vendor == "nvidia" else str(getattr(props, "gcnArchName", "rocm"))
        sm_count = int(getattr(props, "multi_processor_count", 1) or 1)
        sram_bytes = float(getattr(props, "L2_cache_size", 0) or 0)
        smem_b = float(getattr(props, "shared_memory_per_multiprocessor", 0) or 0)
        smem_per_sm_kb = smem_b / 1024.0 if smem_b > 0 else 128.0

    vram_gib = float(vram_bytes) / _GIB if vram_bytes > 0 else 0.0
    vram_dec_gb = float(vram_bytes) / 1e9 if vram_bytes > 0 else 0.0
    mps_rec_gib = float(mps_rec_bytes) / _GIB if mps_rec_bytes > 0 else None

    x = torch.randn(1024, device=dev_obj, dtype=torch.float32)
    tau_eager, _, tau_spread = _bench_stats(lambda: x + 1.0, dev_obj=dev_obj, it=it_fast, rep=3)

    if dev_type == "cuda":
        with torch.cuda.device(dev_obj):
            static_x = torch.ones(1024, device=dev_obj, dtype=torch.float32)
            static_y = torch.empty_like(static_x)
            chain_len = 64

            def _graph_chain_body() -> None:
                cur = static_x
                for _ in range(chain_len):
                    cur = cur + 1.0
                static_y.copy_(cur)

            g = _capture_cuda_graph_safe(dev_obj, _graph_chain_body)
            tau_graph = (
                _bench_stats(
                    lambda: g.replay(),
                    dev_obj=dev_obj,
                    it=500,
                    rep=3,
                    use_cuda_events=True,
                    use_triton_do_bench=False,
                )[0]
                / float(chain_len)
            )
            del static_x, static_y, g
        tau_graph_measured = True
        tau_graph_method = "cudagraph_replay_64op"
    elif dev_type == "mps":
        chain_len = 64

        def _mps_chain() -> torch.Tensor:
            cur = x
            for _ in range(chain_len):
                cur = cur + 1.0
            return cur

        t_cb = _best(_mps_chain, dev_obj=dev_obj, it=max(20, it_fast // 16), rep=5) / float(chain_len)
        if 0.0 < t_cb < tau_eager:
            tau_graph = t_cb
            tau_graph_measured = True
            tau_graph_method = "mps_command_buffer_64op"
        else:
            tau_graph = tau_eager * 0.25
            tau_graph_measured = False
            tau_graph_method = "heuristic_0.25x_tau_eager"
    else:
        tau_graph = tau_eager * 0.25
        tau_graph_measured = False
        tau_graph_method = "heuristic_0.25x_tau_eager"

    bf16_ok = (dev_type != "cuda") or bool(torch.cuda.is_bf16_supported())
    f_bf16, bf16_spread = _measure_gemm_dtype(dev_obj, n_gemm, torch.bfloat16, it_gemm, min_win_s) if bf16_ok else (None, 0.0)
    f_fp16, fp16_spread = _measure_gemm_dtype(dev_obj, n_gemm, torch.float16, it_gemm, min_win_s)

    f_fp16_accum = None
    if dev_type == "cuda" and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        prev_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
        try:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            f_fp16_accum, _ = _measure_gemm_dtype(dev_obj, n_gemm, torch.float16, it_gemm, min_win_s)
        finally:
            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_acc

    if f_bf16 is not None:
        f_primary = f_bf16
        low16_dtype_name = "bf16"
        gemm_spread = bf16_spread
    elif f_fp16 is not None:
        f_primary = f_fp16
        low16_dtype_name = "fp16"
        gemm_spread = fp16_spread
    else:
        raise RuntimeError(f"Both bf16 and fp16 matmul failed on {dev_obj}")

    # Apple Silicon executes FP32 at 1:1 with BF16, so keep full `n_gemm` on MPS to sustain boost clocks
    n32 = n_gemm if (dev_type == "mps" and n is None) else max(128, n_gemm // 2)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev_type == "cuda" else None
    if dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        f_fp32_opt, fp32_spread = _measure_gemm_dtype(dev_obj, n32, torch.float32, it_gemm, min_win_s)
        if f_fp32_opt is None:
            raise RuntimeError(f"fp32 matmul failed on {dev_obj}")
        f_fp32 = f_fp32_opt
    finally:
        if dev_type == "cuda" and prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    f_sfu_val, sfu_method, sfu_spread = _measure_sfu_peak_stats(dev_obj, it_bw, min_window_s=min_win_s)
    sfu_fused = "unfused" not in sfu_method

    buf_src = torch.randn(n_vec, device=dev_obj, dtype=torch.float16)
    buf_dst = torch.empty_like(buf_src)
    copy_bytes = float(buf_src.numel() * buf_src.element_size() * 2)
    t_copy, _, copy_spread = _bench_stats(
        lambda: buf_dst.copy_(buf_src),
        dev_obj=dev_obj,
        it=it_bw,
        rep=(5 if dev_type != "cpu" else 3),
        min_window_s=min_win_s,
        use_cuda_events=True,
    )
    bw_copy = copy_bytes / t_copy

    bw = bw_copy
    bw_method = "copy_2stream"
    bw_spread = copy_spread
    bw_working_set_mb = copy_bytes / 1e6
    if dev_type != "cpu":
        try:
            buf_src2 = torch.randn(n_vec, device=dev_obj, dtype=torch.float16)
            triad_bytes = float(buf_src.numel() * buf_src.element_size() * 3)
            t_add, _, add_spread = _bench_stats(
                lambda: torch.add(buf_src, buf_src2, out=buf_dst),
                dev_obj=dev_obj,
                it=it_bw,
                rep=5,
                min_window_s=min_win_s,
                use_cuda_events=True,
            )
            bw_add = triad_bytes / t_add
            if bw_add > bw_copy:
                bw = bw_add
                bw_method = "add_3stream"
                bw_spread = add_spread
                bw_working_set_mb = triad_bytes / 1e6
            del buf_src2
        except Exception:
            pass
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

    timing_backend = (
        "triton_do_bench_l2_flush"
        if (dev_type == "cuda" and HAS_TRITON and hasattr(triton, "testing") and hasattr(triton.testing, "do_bench"))
        else ("cuda_events" if dev_type == "cuda" else "host_perf_counter")
    )

    return {
        "device_name": device_name,
        "device": device_name,
        "name": device_name,
        "backend": str(dev_obj),
        "timing_backend": timing_backend,
        "vendor": vendor,
        "arch": arch,
        "sm_count": sm_count,
        "sram_bytes": sram_bytes,
        "smem_per_sm_kb": round(smem_per_sm_kb, 2),
        "unified_memory": is_unified_mem,
        "vram_detected": vram_gib > 0.0,
        "vram_unit": "GiB",
        "vram_gb": round(vram_gib, 2) if vram_gib > 0.0 else None,
        "vram_decimal_gb": round(vram_dec_gb, 2) if vram_dec_gb > 0.0 else None,
        "mps_recommended_max_gb": round(mps_rec_gib, 2) if mps_rec_gib is not None else None,
        "usable_vram_gb": round(mps_rec_gib, 2) if mps_rec_gib is not None else None,
        "tensor_gemm_dtype": low16_dtype_name,
        "F": f_primary,
        "F_bf16": f_bf16,
        "F_fp16": f_fp16,
        "F_fp16_accum": f_fp16_accum,
        "F_fp32": f_fp32,
        "F_sfu": f_sfu_val if (sfu_fused or dev_type == "cpu") else None,
        "F_sfu_unfused_fallback": None if (sfu_fused or dev_type == "cpu") else f_sfu_val,
        "sfu_is_register_fused": sfu_fused,
        "sfu_method": sfu_method,
        "BW": bw,
        "bw_method": bw_method,
        "bw_working_set_MB": round(bw_working_set_mb, 2),
        "host_bw_gbs": host_bw_gbs,
        "t": tau_eager,
        "tau_eager": tau_eager,
        "tau_graph": tau_graph,
        "tau_graph_measured": tau_graph_measured,
        "tau_graph_method": tau_graph_method,
        "spread_pct": {
            "F_low16": round(gemm_spread, 2),
            "F_fp32": round(fp32_spread, 2),
            "F_sfu": round(sfu_spread, 2),
            "BW": round(bw_spread, 2),
            "tau_eager": round(tau_spread, 2),
        },
        "a0": 0.0,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Calibrate Proofline hardware constants and export JSON profile.")
    p.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    p.add_argument("--n", type=int, default=None, help="GEMM matrix dimension")
    p.add_argument("--json", action="store_true", help="print clean JSON output only")
    p.add_argument("--out", "-o", default=None, help="optional file path to save the measured profile JSON")
    args = p.parse_args(argv)

    def _sanitize_json_val(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _sanitize_json_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_sanitize_json_val(val) for val in v]
        return v

    r = measure(dev=args.device, n=args.n)
    for req_k in ("F", "BW", "t", "tau_eager", "tau_graph"):
        rv = r.get(req_k)
        if rv is None or isinstance(rv, bool) or not math.isfinite(float(rv)):
            raise ValueError(f"measured hardware parameter {req_k!r} must be finite, got {rv!r}")
    text = json.dumps(_sanitize_json_val(r), indent=2, allow_nan=False)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    print(text)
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
