"""Runtime copied once into an exported CUDA artifact; the driver owns device code."""

import ctypes as _cuda_ct
import threading as _cuda_threading
from functools import cache as _cuda_cache
from importlib import import_module as _cuda_import
from types import ModuleType as _CudaModule
from typing import Any as _CudaAny

import torch

_cuda_lock = _cuda_threading.Lock()
_cuda_functions: dict[tuple[int, str, torch.dtype, int], tuple[_CudaAny, _CudaAny]] = {}


@_cuda_cache
def _cuda_driver() -> _CudaModule:
    # Offline image compilation requires only NVRTC. Resolve the driver
    # independently, once, on the first device launch.
    return _cuda_import("cuda.bindings.driver")


def _cuda_value(result: tuple[_CudaAny, ...], step: str) -> _CudaAny:
    if result[0] != 0:
        raise RuntimeError(f"CUDA {step}: {result[0]}")
    return result[1] if len(result) > 1 else None


def _cuda_image(source: str, sm: int, dtype: torch.dtype, tile: int) -> bytearray:
    """Build the image with the actual SM and storage precision, independent of input sizes."""
    nvrtc: _CudaModule = _cuda_import("cuda.bindings.nvrtc")

    precision: int = {torch.float32: 32, torch.float16: 16, torch.bfloat16: 17}[dtype]
    options: list[bytes] = [
        f"--gpu-architecture=sm_{sm}".encode(),
        f"-DPRECISION={precision}".encode(),
        f"-DTILE={tile}".encode(),
        b"--fmad=false",
    ]
    program: _CudaAny = _cuda_value(
        nvrtc.nvrtcCreateProgram(source.encode(), b"region.cu", 0, [], []), "create"
    )
    try:
        status: _CudaAny = nvrtc.nvrtcCompileProgram(program, len(options), options)[0]
        if status != 0:
            log: bytearray = bytearray(
                _cuda_value(nvrtc.nvrtcGetProgramLogSize(program), "log size")
            )
            _cuda_value(nvrtc.nvrtcGetProgramLog(program, log), "compiler log")
            raise RuntimeError(
                f"CUDA compile: {status}: {log.decode(errors='replace')}"
            )
        image: bytearray = bytearray(
            _cuda_value(nvrtc.nvrtcGetCUBINSize(program), "image size")
        )
        _cuda_value(nvrtc.nvrtcGetCUBIN(program, image), "image")
        return image
    finally:
        nvrtc.nvrtcDestroyProgram(program)


def _cuda_run(
    source: str,
    args: tuple[torch.Tensor, ...],
    shape: tuple[int, ...],
    dims: tuple[int, ...],
    grid: int,
    threads: int,
    tile: int = 0,
    shared_bytes: int = 0,
    *,
    scalar: float | None = None,
) -> torch.Tensor:
    driver: _CudaModule = _cuda_driver()

    x: torch.Tensor = args[0]
    with torch.cuda.device(x.device):
        out: torch.Tensor = x.new_empty(shape)
        context: int = int(_cuda_value(driver.cuCtxGetCurrent(), "current context"))
        # A device module belongs to its loading context. The source and tile are
        # compile-time facts; tensor extents and addresses vary between invocations.
        key: tuple[int, str, torch.dtype, int] = (context, source, x.dtype, tile)
        if key not in _cuda_functions:
            with _cuda_lock:
                if key not in _cuda_functions:
                    major, minor = torch.cuda.get_device_capability(x.device)
                    image: bytearray = _cuda_image(
                        source, 10 * major + minor, x.dtype, tile
                    )
                    module: _CudaAny = _cuda_value(
                        driver.cuModuleLoadData(image), "load module"
                    )
                    function: _CudaAny = _cuda_value(
                        driver.cuModuleGetFunction(module, b"region"), "resolve region"
                    )
                    _cuda_functions[key] = (module, function)
        stream: int = torch.cuda.current_stream(x.device).cuda_stream
        pointers: tuple[int, ...] = tuple(t.data_ptr() for t in (*args, out))
        types: tuple[type, ...] = (_cuda_ct.c_void_p,) * len(pointers) + (
            _cuda_ct.c_int,
        ) * len(dims)
        params: tuple[int | float, ...] = (*pointers, *dims)
        # A live scalar is a launch argument, not a specialization key.
        if scalar is not None:
            params += (scalar,)
            types += (_cuda_ct.c_float,)
        launch: tuple[_CudaAny, ...] = driver.cuLaunchKernel(
            _cuda_functions[key][1],
            grid,
            1,
            1,
            threads,
            1,
            1,
            shared_bytes,
            driver.CUstream(stream),
            (params, types),
            0,
        )
        _cuda_value(launch, "launch region")
        return out
