"""Measure GEMM throughput, bandwidth and launch latency."""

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
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any, NamedTuple, cast

from proofline.hardware.calibrate import (
    fit_hockney_saturation,
    fit_ktier_bandwidth_curve,
)
from proofline.hardware.memory_tier import (
    MemoryTier,
    default_unified_l1_smem_bytes,
)
from proofline.hardware.profiles import (
    CALIBRATION,
    Calibration,
    apple_architecture,
    apple_topology,
    encode_memory_tiers,
)

# Suppress PyTorch's C++/Python initialization warning when optional `numpy` is absent
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import torch  # noqa: E402

_GIB = float(1024**3)

try:
    import triton
    import triton.language as tl

except Exception:
    triton = None
    HAS_TRITON = False
else:
    HAS_TRITON = True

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

    def _measure_triton_sfu(
        device: torch.device, policy: Calibration, iterations: int, min_window_s: float
    ) -> tuple[float, str, float]:
        count: int = policy.register_elements
        with torch.cuda.device(device):
            source: torch.Tensor = torch.rand(count, device=device, dtype=torch.float32) * 0.8 + 0.1
            destination: torch.Tensor = torch.empty_like(source)
            grid: tuple[int] = ((count + 255) // 256,)
            # Triton's JIT uses constexpr as a specialization marker in the kernel
            # signature. Its generated host launcher accepts a plain integer.
            block: tl.constexpr = cast(tl.constexpr, 256)
            seconds: float
            spread: float
            seconds, _, spread = _bench_stats(
                lambda: _sfu_register_chain_kernel[grid](
                    source, destination, count, BLOCK_SIZE=block
                ),
                dev_obj=device,
                it=iterations,
                rep=policy.register_repetitions,
                min_window_s=min_window_s,
                use_cuda_events=True,
            )
        return (128.0 * count) / seconds, "triton_register_chain_128op", spread


def _detect_host_ram_bytes() -> int:
    """Detect physical host / unified RAM in exact bytes across macOS, Linux, and Windows."""
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"], text=True, timeout=3
            ).strip()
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
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=3,
            ).strip()
            if brand:
                if brand.lower().startswith("apple"):
                    label = (
                        f"{brand} ({gpu_cores}-core GPU)"
                        if gpu_cores > 0 and "core" not in brand.lower()
                        else brand
                    )
                    return label, True, gpu_cores
                try:
                    sp_disp = subprocess.check_output(
                        ["system_profiler", "SPDisplaysDataType"],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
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
                ["system_profiler", "SPHardwareDataType"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            m = re.search(r"Chip:\s*(.+)", sp)
            if m:
                chip = m.group(1).strip()
                is_ap = chip.lower().startswith("apple")
                label = (
                    f"{chip} ({gpu_cores}-core GPU)"
                    if (is_ap and gpu_cores > 0 and "core" not in chip.lower())
                    else chip
                )
                return label, is_ap, gpu_cores
        except Exception:
            pass
    is_arm = arch_m in ("arm64", "aarch64")
    return f"Apple-MPS ({arch_m})", is_arm, gpu_cores


def _detect_apple_silicon_chip() -> str:
    """Detect Apple Silicon SoC brand string (or discrete Mac Metal GPU) on macOS."""
    return _detect_mps_device_and_unified()[0]


def _apple_slc_bytes_estimate(name: str, gpu_cores: int) -> float:
    return apple_topology(name, gpu_cores).sram_bytes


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


def _capture_cuda_graph_safe(
    dev_obj: torch.device, body_fn: Callable[[], None]
) -> torch.cuda.CUDAGraph:
    """Capture a CUDA Graph on a dedicated non-default stream with warmup & thread-local error mode."""
    with torch.cuda.device(dev_obj):
        cap_stream = torch.cuda.Stream(device=dev_obj)
        cap_stream.wait_stream(torch.cuda.current_stream(dev_obj))
        with torch.cuda.stream(cap_stream):
            for _ in range(CALIBRATION[dev_obj.type].warmup_iterations):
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
    fn: Callable[[], Any],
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
    d_obj: torch.device = torch.device(dev_obj) if isinstance(dev_obj, str) else dev_obj
    policy: Calibration = CALIBRATION[d_obj.type]
    if (
        use_cuda_events
        and use_triton_do_bench
        and d_obj.type == "cuda"
        and HAS_TRITON
        and hasattr(triton, "testing")
        and hasattr(triton.testing, "do_bench")
    ):
        try:
            rep_ms: int = max(policy.triton_min_repeat_ms, round(min_window_s * 2000.0))
            with torch.cuda.device(d_obj):
                res = triton.testing.do_bench(
                    fn, warmup=policy.triton_warmup_ms, rep=rep_ms, quantiles=(0.2, 0.5, 0.8)
                )
            if isinstance(res, (tuple, list)) and len(res) >= 3:
                q20, q50, q80 = float(res[0]), float(res[1]), float(res[2])
                best_s = max(q20 * 1e-3, 1e-12)
                med_s = max(q50 * 1e-3, 1e-12)
                spread_pct = 100.0 * max(0.0, q80 - q20) / max(q50, 1e-12)
                return best_s, med_s, spread_pct
        except Exception:
            pass

    for _ in range(policy.warmup_iterations):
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


def _best(
    fn: Callable[[], Any], dev_obj: torch.device | str = "cpu", it: int = 20, rep: int = 3
) -> float:
    return _bench_stats(fn, dev_obj=dev_obj, it=it, rep=rep)[0]


def _measure_compiled_sfu(
    device: torch.device, policy: Calibration, iterations: int, min_window_s: float
) -> tuple[float, str, float]:
    count: int = policy.register_elements
    source: torch.Tensor = torch.rand(count, device=device, dtype=torch.float32) * 0.8 + 0.1
    compiled: Callable[[torch.Tensor], torch.Tensor] = torch.compile(_sfu_chain_64)
    compiled(source)
    _sync(device)
    seconds: float
    spread: float
    seconds, _, spread = _bench_stats(
        lambda: compiled(source),
        dev_obj=device,
        it=iterations,
        rep=policy.register_repetitions,
        min_window_s=min_window_s,
    )
    return (128.0 * count) / seconds, "torch_compile_register_chain_128op", spread


def _measure_sfu_peak_stats(
    dev_or_str: torch.device | str, it_bw: int, min_window_s: float = 0.0
) -> tuple[float, str, float]:
    """Measure SFU throughput; returns `(flops_per_s, method_name, spread_pct)`."""
    dev_obj: torch.device = torch.device(dev_or_str) if isinstance(dev_or_str, str) else dev_or_str
    dev_type: str = dev_obj.type
    policy: Calibration = CALIBRATION[dev_type]
    if dev_type == "cuda" and HAS_TRITON and triton is not None:
        try:
            return _measure_triton_sfu(dev_obj, policy, max(16, it_bw * 2), min_window_s)
        except Exception:
            pass

    if dev_type != "cpu" and hasattr(torch, "compile"):
        try:
            return _measure_compiled_sfu(dev_obj, policy, max(16, it_bw * 2), min_window_s)
        except Exception:
            pass

    sfu_n: int = policy.sfu_elements
    s_in: torch.Tensor = torch.rand(sfu_n, device=dev_obj, dtype=torch.float32) * 0.8 + 0.1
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
                rep=policy.repetitions,
                min_window_s=min_window_s,
                use_cuda_events=True,
            )
        return (32.0 * sfu_n) / t_sfu, "cudagraph_l2_unfused_chain_32op", sp_pct

    t_sfu, _, sp_pct = _bench_stats(
        lambda: _sfu_chain_64(s_in), dev_obj=dev_obj, it=max(3, it_bw), rep=policy.repetitions
    )
    return (128.0 * sfu_n) / t_sfu, "eager_l2_unfused_chain_128op", sp_pct


def _measure_sfu_peak(dev_or_str: torch.device | str, it_bw: int) -> tuple[float, str]:
    """Measure SFU throughput; returns `(flops_per_s, method_name)`."""
    val, method, _ = _measure_sfu_peak_stats(dev_or_str, it_bw=it_bw)
    return val, method


@contextmanager
def _matmul_precision(device: torch.device, *, tf32: bool) -> Iterator[None]:
    if device.type != "cuda":
        yield
        return
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        previous = matmul.fp32_precision
        try:
            matmul.fp32_precision = "tf32" if tf32 else "ieee"
            yield
        finally:
            matmul.fp32_precision = previous
    else:
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high" if tf32 else "highest")
            yield
        finally:
            torch.set_float32_matmul_precision(previous)


def _bench_gemm(
    fn: Callable[[], torch.Tensor], device: torch.device, n: int, min_window_s: float
) -> tuple[float, float]:
    policy = CALIBRATION[device.type]
    fn()
    _sync(device)
    best, _, spread = _bench_stats(
        fn,
        dev_obj=device,
        it=policy.gemm_iterations,
        rep=policy.repetitions,
        min_window_s=min_window_s,
        max_it=policy.max_gemm_iterations,
        use_cuda_events=True,
    )
    return 2.0 * n**3 / best, spread


def _measure_gemm_dtype(
    dev_obj: torch.device, n_dim: int, dt: torch.dtype, min_window_s: float
) -> tuple[float | None, float]:
    try:
        a: torch.Tensor = torch.randn(n_dim, n_dim, device=dev_obj, dtype=dt)
        b: torch.Tensor = torch.randn(n_dim, n_dim, device=dev_obj, dtype=dt)
        return _bench_gemm(lambda: a @ b, dev_obj, n_dim, min_window_s)
    except Exception:
        return None, 0.0


def _prepare_cuda_gemm(device: torch.device, n: int, fmt: str) -> Callable[[], torch.Tensor] | None:
    if fmt == "int8":
        int_mm = getattr(torch, "_int_mm", None)
        if int_mm is None or n <= 16 or n % 8:
            return None
        a, b = torch.randint(-128, 128, (2, n, n), dtype=torch.int8, device=device).unbind()
        out = torch.empty((n, n), dtype=torch.int32, device=device)
        return partial(int_mm, a, b.T, out=out)
    if fmt in ("tf32", "fp64"):
        dtype = torch.float32 if fmt == "tf32" else torch.float64
        a, b = torch.randn(2, n, n, dtype=dtype, device=device).unbind()
        return partial(torch.mm, a, b, out=torch.empty_like(a))

    from proofline.hardware._scaled_gemm import prepare_scaled_mm

    return prepare_scaled_mm(device, n, fmt)


_UNSUPPORTED_GEMM = re.compile(
    r"unsupported|not[_ ]supported|only supported|not implemented|"
    r"CUBLAS_STATUS_ARCH_MISMATCH|no kernel image|invalid scaling configuration",
    re.IGNORECASE,
)


def _measure_extended_gemms(
    device: torch.device, n: int, capability: tuple[int, int], min_window_s: float
) -> tuple[dict[str, float], dict[str, float]]:
    rates: dict[str, float] = {}
    spreads: dict[str, float] = {}

    def sample(fmt: str, size: int = n) -> None:
        try:
            fn = _prepare_cuda_gemm(device, size, fmt)
            if fn is None:
                return
            rate, spread = _bench_gemm(fn, device, size, min_window_s)
        except (NotImplementedError, torch.cuda.OutOfMemoryError):
            return
        except (RuntimeError, ValueError) as exc:
            if not _UNSUPPORTED_GEMM.search(str(exc)):
                raise
            return
        if 0 < rate < math.inf and 0 <= spread < math.inf:
            rates[fmt] = rate
            spreads[fmt] = round(spread, 2)

    with torch.cuda.device(device):
        if capability >= (8, 0) and n % 8 == 0 and os.getenv("NVIDIA_TF32_OVERRIDE") != "0":
            with _matmul_precision(device, tf32=True):
                sample("tf32")
        sample("fp64", min(n, 2048))
        if capability >= (7, 5):
            sample("int8")
        if capability >= (10, 0):
            for fmt in ("mxfp8", "mxfp4", "nvfp4"):
                sample(fmt)
    return rates, spreads


class _Launch(NamedTuple):
    eager: float
    graph: float
    spread: float
    measured: bool
    method: str


def _measure_launch(device: torch.device, policy: Calibration) -> _Launch:
    """Keep replay inputs and outputs alive for the lifetime of the graph."""
    x: torch.Tensor = torch.randn(policy.launch_elements, device=device, dtype=torch.float32)
    eager: float
    spread: float
    eager, _, spread = _bench_stats(
        lambda: x + 1.0, dev_obj=device, it=policy.launch_iterations, rep=policy.repetitions
    )
    count: int = policy.chain_length
    if device.type == "cuda":
        with torch.cuda.device(device):
            source: torch.Tensor = torch.ones_like(x)
            output: torch.Tensor = torch.empty_like(source)

            def capture() -> None:
                current: torch.Tensor = source
                for _ in range(count):
                    current = current + 1.0
                output.copy_(current)

            graph: torch.cuda.CUDAGraph = _capture_cuda_graph_safe(device, capture)
            elapsed: float = _bench_stats(
                graph.replay,
                dev_obj=device,
                it=policy.graph_iterations,
                rep=policy.graph_repetitions,
                use_cuda_events=True,
                use_triton_do_bench=False,
            )[0]
        return _Launch(eager, elapsed / count, spread, True, f"cudagraph_replay_{count}op")

    if device.type == "mps":

        def chain() -> torch.Tensor:
            current: torch.Tensor = x
            for _ in range(count):
                current = current + 1.0
            return current

        step: float = (
            _best(chain, dev_obj=device, it=policy.graph_iterations, rep=policy.graph_repetitions)
            / count
        )
        if 0.0 < step < eager:
            return _Launch(eager, step, spread, True, f"mps_command_buffer_{count}op")
    return _Launch(
        eager,
        eager * policy.eager_ratio,
        spread,
        False,
        f"heuristic_{policy.eager_ratio:g}x_tau_eager",
    )


class _Bandwidth(NamedTuple):
    bytes_per_second: float
    method: str
    spread: float
    working_set_mb: float


def _measure_bandwidth(
    device: torch.device, policy: Calibration, elements: int, min_window_s: float
) -> _Bandwidth:
    """Compare two- and three-stream traffic on the same buffers."""
    source: torch.Tensor = torch.randn(elements, device=device, dtype=torch.float16)
    destination: torch.Tensor = torch.empty_like(source)
    payload: int = source.numel() * source.element_size()

    def sample(fn: Callable[[], torch.Tensor], streams: int, method: str) -> _Bandwidth:
        elapsed: float
        spread: float
        elapsed, _, spread = _bench_stats(
            fn,
            dev_obj=device,
            it=policy.bandwidth_iterations,
            rep=policy.bandwidth_repetitions,
            min_window_s=min_window_s,
            use_cuda_events=True,
        )
        transferred: int = payload * streams
        return _Bandwidth(transferred / elapsed, method, spread, transferred / 1e6)

    copy: _Bandwidth = sample(lambda: destination.copy_(source), 2, "copy_2stream")
    if device.type == "cpu":
        return copy
    try:
        # A low-memory device may fit the copy but lack space for a third stream.
        other: torch.Tensor = torch.randn(elements, device=device, dtype=torch.float16)
        add: _Bandwidth = sample(
            lambda: torch.add(source, other, out=destination), 3, "add_3stream"
        )
    except (MemoryError, RuntimeError, NotImplementedError):
        return copy
    return add if add.bytes_per_second > copy.bytes_per_second else copy


def _measure_transfer(device: torch.device, policy: Calibration) -> float:
    """Measure blocking host-to-device bandwidth in decimal GB/s."""
    host: torch.Tensor = torch.empty(
        policy.transfer_elements, dtype=torch.float16, pin_memory=device.type == "cuda"
    )
    target: torch.Tensor = torch.empty(policy.transfer_elements, dtype=torch.float16, device=device)
    elapsed: float = _best(
        lambda: target.copy_(host, non_blocking=False),
        dev_obj=device,
        it=policy.transfer_iterations,
        rep=policy.transfer_repetitions,
    )
    return host.numel() * host.element_size() / elapsed / 1e9


def measure_fp32_ieee_vs_tf32(
    dev: str | None = None, n: int | None = None
) -> dict[str, float | None]:
    """Measure strict IEEE FP32 GEMM throughput vs. TF32 Tensor-Core GEMM throughput."""
    backend_raw = dev if dev is not None else detect_backend()
    dev_obj = torch.device(backend_raw)
    dev_type = dev_obj.type
    if dev_type == "cuda":
        dev_idx = (
            int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        )
        dev_obj = torch.device("cuda", dev_idx)
    policy: Calibration = CALIBRATION[dev_type]
    n_dim = int(n) if n is not None else max(128, policy.gemm_size // 2)
    min_win_s = policy.min_window_s if n is None else 0.0

    f_tf32: float | None = None
    with _matmul_precision(dev_obj, tf32=False):
        f_ieee, _ = _measure_gemm_dtype(dev_obj, n_dim, torch.float32, min_win_s)
    if dev_type == "cuda":
        with _matmul_precision(dev_obj, tf32=True):
            f_tf32, _ = _measure_gemm_dtype(dev_obj, n_dim, torch.float32, min_win_s)
    speedup = (
        f_tf32 / f_ieee
        if (f_ieee is not None and f_ieee > 0.0 and f_tf32 is not None and f_tf32 > 0.0)
        else None
    )
    return {
        "F_fp32_ieee": f_ieee,
        "F_tf32": f_tf32,
        "tf32_speedup": round(speedup, 3) if speedup is not None else None,
    }


def measure_triton_wrapper_overhead(
    dev: str | None = None, *, iters: int = 100, reps: int = 3
) -> float | None:
    """Measure eager Triton Python wrapper + grid dispatch overhead `tau_triton_py` [s]."""
    if not HAS_TRITON or triton is None:
        return None
    backend_raw = dev if dev is not None else detect_backend()
    dev_obj = torch.device(backend_raw)
    if dev_obj.type != "cuda":
        return None
    dev_idx = (
        int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
    )
    dev_obj = torch.device("cuda", dev_idx)
    try:
        @triton.jit
        def _noop_triton_kernel(x_ptr, out_ptr):
            v = tl.load(x_ptr)
            tl.store(out_ptr, v)

        with torch.cuda.device(dev_obj):
            x = torch.ones(1, device=dev_obj, dtype=torch.float32)
            out = torch.empty_like(x)
            _noop_triton_kernel[(1,)](x, out)
            torch.cuda.synchronize(dev_obj)
            t_eager, _, _ = _bench_stats(
                lambda: _noop_triton_kernel[(1,)](x, out),
                dev_obj=dev_obj,
                it=max(10, int(iters)),
                rep=max(1, int(reps)),
                use_cuda_events=False,
                use_triton_do_bench=False,
            )
            return max(0.0, float(t_eager))
    except Exception:
        return None


def measure_bandwidth_hierarchy(
    dev: str | None = None,
    *,
    device: str | None = None,
    sizes_kib: tuple[int, ...] = (16, 64, 256, 1024, 4096, 16384, 65536, 131072),
    include_cold: bool = True,
    iters: int = 12,
    reps: int = 3,
    cache_capacity_bytes: float | None = None,
) -> dict[str, Any]:
    """Sweep 2-stream copy sizes to calibrate Hockney `q_half_bytes` and K-tier bandwidths."""
    if dev is not None and device is not None and str(dev) != str(device):
        raise ValueError(f"Conflicting dev={dev!r} and device={device!r}; pass only one")
    backend_raw = dev if dev is not None else (device if device is not None else detect_backend())
    dev_obj = torch.device(backend_raw)
    dev_type = dev_obj.type
    sram_bytes = 0.0
    sm_count = max(1, os.cpu_count() or 1)
    arch = "generic"
    smem_per_sm_kb = CALIBRATION[dev_type].smem_per_sm_kb
    vram_bytes = 0.0
    if dev_type == "cuda":
        dev_idx = (
            int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        )
        dev_obj = torch.device("cuda", dev_idx)
        props = torch.cuda.get_device_properties(dev_idx)
        sram_bytes = float(getattr(props, "L2_cache_size", 0) or 0)
        sm_count = int(getattr(props, "multi_processor_count", 1) or 1)
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        arch = f"sm{props.major}{props.minor}" if vendor == "nvidia" else "rocm"
        smem_b = float(getattr(props, "shared_memory_per_multiprocessor", 0) or 0)
        if smem_b > 0:
            smem_per_sm_kb = smem_b / 1024.0
        vram_bytes = float(getattr(props, "total_memory", 0) or 0)
    elif dev_type == "mps":
        device_name, is_unified, gpu_cores = _detect_mps_device_and_unified()
        arch = apple_architecture(device_name)
        sm_count = gpu_cores if gpu_cores > 0 else apple_topology(device_name).cores
        sram_bytes = _apple_slc_bytes_estimate(device_name, sm_count) if is_unified else 0.0
        vram_bytes = float(_detect_host_ram_bytes())
    else:
        vram_bytes = float(_detect_host_ram_bytes())

    eff_cache_bytes = (
        float(cache_capacity_bytes)
        if (cache_capacity_bytes is not None and cache_capacity_bytes > 0.0)
        else sram_bytes
    )
    max_buf_bytes = int(min(256 * 1024 * 1024, vram_bytes * 0.15)) if vram_bytes > 0 else 64 * 1024 * 1024
    if dev_type == "cpu":
        max_buf_bytes = min(max_buf_bytes, 32 * 1024 * 1024)

    sizes_b: list[int] = []
    transfers_b: list[int] = []
    warm_s: list[float] = []
    cold_s: list[float] = []

    flush_buf: torch.Tensor | None = None
    if include_cold and dev_type != "cuda":
        # Flush CPU caches (~16 MiB) between cold repetitions when Triton L2 flush is unavailable.
        flush_elems = max(1024 * 1024, min(4 * 1024 * 1024, max_buf_bytes // 4))
        flush_buf = torch.empty(flush_elems, dtype=torch.int32, device=dev_obj)

    for kib in sizes_kib:
        buf_b = int(kib) * 1024
        if buf_b < 4096 or buf_b > max_buf_bytes:
            continue
        elems = max(1024, buf_b // 2)
        try:
            src = torch.randn(elems, device=dev_obj, dtype=torch.float16)
            dst = torch.empty_like(src)
        except (MemoryError, RuntimeError):
            break
        payload = src.numel() * src.element_size()
        xfer = 2 * payload
        t_warm, _, _ = _bench_stats(
            lambda: dst.copy_(src),
            dev_obj=dev_obj,
            it=max(2, int(iters)),
            rep=max(1, int(reps)),
            use_cuda_events=dev_type == "cuda",
            use_triton_do_bench=False,
        )
        sizes_b.append(payload)
        transfers_b.append(xfer)
        warm_s.append(t_warm)

        if include_cold:
            if dev_type == "cuda" and HAS_TRITON and hasattr(triton, "testing"):
                t_cold, _, _ = _bench_stats(
                    lambda: dst.copy_(src),
                    dev_obj=dev_obj,
                    it=max(2, int(iters)),
                    rep=max(1, int(reps)),
                    use_cuda_events=True,
                    use_triton_do_bench=True,
                )
            elif flush_buf is not None:
                c_samples: list[float] = []
                for _ in range(max(1, int(reps))):
                    flush_buf.zero_()
                    _sync(dev_obj)
                    t0 = time.perf_counter()
                    dst.copy_(src)
                    _sync(dev_obj)
                    c_samples.append(max(time.perf_counter() - t0, 1e-12))
                t_cold = min(c_samples)
            else:
                t_cold = t_warm
            cold_s.append(t_cold)

    b_inf = 0.0
    q_half = 0.0
    if len(transfers_b) >= 2:
        fit_t = cold_s if len(cold_s) == len(transfers_b) else warm_s
        b_inf, q_half = fit_hockney_saturation(transfers_b, fit_t)
    elif transfers_b:
        b_inf = transfers_b[-1] / warm_s[-1]

    b_cache: float | None = None
    b_outer: float | None = None
    tau0_s: float | None = None
    if len(transfers_b) >= 3 and eff_cache_bytes > 0.0:
        try:
            b_cache, b_outer, tau0_s = fit_ktier_bandwidth_curve(
                transfers_b, warm_s, eff_cache_bytes, working_sets_bytes=sizes_b
            )
        except ValueError:
            b_cache = b_outer = tau0_s = None

    tiers: list[MemoryTier] = []
    if dev_type in ("cuda", "mps"):
        l1_smem = default_unified_l1_smem_bytes(arch, smem_per_sm_kb * 1024.0, smem_per_sm_kb * 1024.0)
        if l1_smem > 0.0:
            tiers.append(
                MemoryTier(
                    level_name="sm_onchip",
                    capacity_per_domain_bytes=l1_smem,
                    bandwidth_bps=0.0,
                    num_domains=sm_count,
                    inclusive_with_inner=False,
                    persists_across_launches=False,
                    non_inclusive_storage=True,
                    tier_class="on_chip_local",
                    latency_s=25e-9,
                )
            )
        if eff_cache_bytes > 0.0:
            tiers.append(
                MemoryTier(
                    level_name="l2" if dev_type == "cuda" else "slc",
                    capacity_per_domain_bytes=eff_cache_bytes,
                    bandwidth_bps=float(b_cache if b_cache is not None else b_inf * 2.5),
                    num_domains=1,
                    inclusive_with_inner=False,
                    persists_across_launches=True,
                    tier_class="shared_cache",
                    latency_s=120e-9,
                    sub_ports_per_domain=sm_count,
                )
            )
    tiers.append(
        MemoryTier(
            level_name="hbm" if dev_type == "cuda" else "dram",
            capacity_per_domain_bytes=vram_bytes if vram_bytes > 0.0 else math.inf,
            bandwidth_bps=float(b_outer if b_outer is not None else b_inf),
            num_domains=1,
            inclusive_with_inner=False,
            persists_across_launches=True,
            tier_class="main_memory",
            latency_s=300e-9 if dev_type == "cuda" else 80e-9,
            q_half_bytes=float(q_half),
        )
    )

    return {
        "sizes_bytes": sizes_b,
        "transfer_bytes": transfers_b,
        "warm_times_s": warm_s,
        "warm_bw_gbs": [round(q / t / 1e9, 2) for q, t in zip(transfers_b, warm_s)],
        "cold_times_s": cold_s,
        "cold_bw_gbs": [round(q / t / 1e9, 2) for q, t in zip(transfers_b, cold_s)],
        "B_inf_bps": b_inf,
        "q_half_bytes": q_half,
        "B_cache_bps": b_cache,
        "B_outer_bps": b_outer,
        "tau0_s": tau0_s,
        "memory_tiers": encode_memory_tiers(tiers),
    }


def measure(
    dev: str | None = None,
    n: int | None = None,
    *,
    device: str | None = None,
    dtype: str | None = None,
    extended: bool = False,
    include_hierarchy: bool = False,
) -> dict[str, Any]:
    """Run a hardware calibration microbenchmark on CUDA (including indexed `cuda:k`), MPS, or CPU."""
    if dev is not None and device is not None and str(dev) != str(device):
        raise ValueError(f"Conflicting dev={dev!r} and device={device!r}; pass only one")
    backend_raw = dev if dev is not None else (device if device is not None else detect_backend())
    if dtype is not None:
        dt_norm = str(dtype).lower().removeprefix("torch.")
        if dt_norm not in ("fp16", "float16", "bf16", "bfloat16", "fp32", "float32"):
            extended = True
    dev_obj = torch.device(backend_raw)
    dev_type = dev_obj.type
    is_unified_mem = True
    policy: Calibration = CALIBRATION[dev_type]
    min_win_s: float = policy.min_window_s if n is None else 0.0
    n_gemm: int = int(n) if n is not None else policy.gemm_size
    n_vec: int = policy.vector_elements
    it_bw: int = policy.bandwidth_iterations
    extended_capability: tuple[int, int] | None = None

    vendor = "cpu"
    arch = "generic"
    sm_count = max(1, os.cpu_count() or 1)
    sram_bytes = 0.0
    smem_per_sm_kb: float = policy.smem_per_sm_kb
    mps_rec_bytes = 0

    if dev_type == "cpu":
        if n is not None:
            n_vec = max(1024 * 1024, int(n) * 4096)
        device_name = platform.processor() or "CPU"
        vram_bytes = _detect_host_ram_bytes()
    elif dev_type == "mps":
        device_name, is_unified_mem, gpu_cores = _detect_mps_device_and_unified()
        vendor = "apple" if is_unified_mem else "amd"
        arch = apple_architecture(device_name)
        sm_count = gpu_cores if gpu_cores > 0 else apple_topology(device_name).cores
        sram_bytes = _apple_slc_bytes_estimate(device_name, sm_count) if is_unified_mem else 0.0
        mps_rec_bytes = _detect_mps_wired_limit_bytes()
        vram_bytes = _detect_host_ram_bytes() if is_unified_mem else mps_rec_bytes
        if vram_bytes <= 0:
            vram_bytes = mps_rec_bytes
    else:
        dev_idx = (
            int(dev_obj.index) if dev_obj.index is not None else int(torch.cuda.current_device())
        )
        dev_obj = torch.device("cuda", dev_idx)
        is_unified_mem = False
        device_name = torch.cuda.get_device_name(dev_idx)
        props = torch.cuda.get_device_properties(dev_idx)
        vram_bytes = int(props.total_memory)
        vendor = "amd" if getattr(torch.version, "hip", None) else "nvidia"
        if extended and vendor == "nvidia":
            extended_capability = (props.major, props.minor)
        arch = (
            f"sm{props.major}{props.minor}"
            if vendor == "nvidia"
            else str(getattr(props, "gcnArchName", "rocm"))
        )
        sm_count = int(getattr(props, "multi_processor_count", 1) or 1)
        sram_bytes = float(getattr(props, "L2_cache_size", 0) or 0)
        smem_b = float(getattr(props, "shared_memory_per_multiprocessor", 0) or 0)
        smem_per_sm_kb = smem_b / 1024.0 if smem_b > 0 else policy.smem_per_sm_kb

    vram_gib = float(vram_bytes) / _GIB if vram_bytes > 0 else 0.0
    vram_dec_gb = float(vram_bytes) / 1e9 if vram_bytes > 0 else 0.0
    mps_rec_gib = float(mps_rec_bytes) / _GIB if mps_rec_bytes > 0 else None

    launch: _Launch = _measure_launch(dev_obj, policy)

    bf16_ok = (dev_type != "cuda") or bool(torch.cuda.is_bf16_supported())
    f_bf16, bf16_spread = (
        _measure_gemm_dtype(dev_obj, n_gemm, torch.bfloat16, min_win_s) if bf16_ok else (None, 0.0)
    )
    f_fp16, fp16_spread = _measure_gemm_dtype(dev_obj, n_gemm, torch.float16, min_win_s)

    f_fp16_accum = None
    if dev_type == "cuda" and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        prev_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
        try:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
            f_fp16_accum, _ = _measure_gemm_dtype(dev_obj, n_gemm, torch.float16, min_win_s)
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
    with _matmul_precision(dev_obj, tf32=False):
        f_fp32, fp32_spread = _measure_gemm_dtype(dev_obj, n32, torch.float32, min_win_s)
        if f_fp32 is None:
            raise RuntimeError(f"fp32 matmul failed on {dev_obj}")

    f_sfu_val, sfu_method, sfu_spread = _measure_sfu_peak_stats(
        dev_obj, it_bw, min_window_s=min_win_s
    )
    sfu_fused = "unfused" not in sfu_method

    bandwidth: _Bandwidth = _measure_bandwidth(dev_obj, policy, n_vec, min_win_s)
    host_bw_gbs: float = (
        bandwidth.bytes_per_second / 1e9 if is_unified_mem else _measure_transfer(dev_obj, policy)
    )
    timing_backend = (
        "triton_do_bench_l2_flush"
        if (
            dev_type == "cuda"
            and HAS_TRITON
            and hasattr(triton, "testing")
            and hasattr(triton.testing, "do_bench")
        )
        else ("cuda_events" if dev_type == "cuda" else "host_perf_counter")
    )

    profile: dict[str, Any] = {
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
        "F_fp32_ieee": f_fp32,
        "F_sfu": f_sfu_val if (sfu_fused or dev_type == "cpu") else None,
        "F_sfu_unfused_fallback": None if (sfu_fused or dev_type == "cpu") else f_sfu_val,
        "sfu_is_register_fused": sfu_fused,
        "sfu_method": sfu_method,
        "BW": bandwidth.bytes_per_second,
        "bw_method": bandwidth.method,
        "bw_working_set_MB": round(bandwidth.working_set_mb, 2),
        "host_bw_gbs": host_bw_gbs,
        "t": launch.eager,
        "tau_eager": launch.eager,
        "tau_graph": launch.graph,
        "tau_graph_measured": launch.measured,
        "tau_graph_method": launch.method,
        "spread_pct": {
            "F_low16": round(gemm_spread, 2),
            "F_fp32": round(fp32_spread, 2),
            "F_sfu": round(sfu_spread, 2),
            "BW": round(bandwidth.spread, 2),
            "tau_eager": round(launch.spread, 2),
        },
        "a0": 0.0,
    }
    if extended_capability is not None:
        rates, spreads = _measure_extended_gemms(dev_obj, n_gemm, extended_capability, min_win_s)
        profile["format_rates"] = rates
        profile["spread_pct"].update(spreads)
    if dev_type == "cuda":
        torch.cuda.empty_cache()

    if include_hierarchy:
        hier = measure_bandwidth_hierarchy(
            dev=str(dev_obj),
            cache_capacity_bytes=sram_bytes if sram_bytes > 0.0 else None,
        )
        profile["bandwidth_hierarchy"] = hier
        profile["q_half_bytes"] = float(hier["q_half_bytes"])
        profile["memory_tiers"] = hier["memory_tiers"]
        if hier.get("B_cache_bps"):
            profile["l2_bw_gbs"] = round(float(hier["B_cache_bps"]) / 1e9, 2)
        if dev_type == "cuda":
            fp32_cmp = measure_fp32_ieee_vs_tf32(dev=str(dev_obj), n=n32)
            profile["F_tf32"] = fp32_cmp["F_tf32"]
            profile["tau_triton_py"] = measure_triton_wrapper_overhead(dev=str(dev_obj))
        else:
            profile["F_tf32"] = None
            profile["tau_triton_py"] = None

    return profile


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Calibrate Proofline hardware constants and export JSON profile."
    )
    p.add_argument("--device", default=None, help="cuda | mps | cpu (auto-detected if omitted)")
    p.add_argument("--n", type=int, default=None, help="GEMM matrix dimension")
    p.add_argument(
        "--extended", action="store_true", help="probe additional NVIDIA CUDA GEMM formats"
    )
    p.add_argument("--json", action="store_true", help="print clean JSON output only")
    p.add_argument(
        "--out",
        "-o",
        default=None,
        help="optional file path to save the measured profile JSON",
    )
    p.add_argument(
        "--hierarchy",
        action="store_true",
        help="also sweep K-tier bandwidth hierarchy, Hockney Q_half, TF32, and Triton wrapper overhead",
    )
    args = p.parse_args(argv)
    _run_measurement(
        args.device,
        args.n,
        args.out,
        extended=args.extended,
        include_hierarchy=args.hierarchy,
        json_only=args.json,
    )


def _run_measurement(
    device: str | None,
    n: int | None,
    out: str | None,
    *,
    extended: bool,
    include_hierarchy: bool = False,
    json_only: bool = False,
) -> None:
    def _sanitize_json_val(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: _sanitize_json_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_sanitize_json_val(val) for val in v]
        return v

    r = measure(device, n, extended=extended, include_hierarchy=include_hierarchy)
    for req_k in ("F", "BW", "t", "tau_eager", "tau_graph"):
        rv = r.get(req_k)
        if rv is None or isinstance(rv, bool) or not math.isfinite(float(rv)):
            raise ValueError(f"measured hardware parameter {req_k!r} must be finite, got {rv!r}")
    text = json.dumps(_sanitize_json_val(r), indent=2, allow_nan=False)
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    print(text)
    if not json_only:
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
