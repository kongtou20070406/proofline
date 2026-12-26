"""Portable dispatch for the kernel variants declared at the end of this file.

The compiler embeds this module beside the model. Each region owns its own
shape observations. Shape is a key only after checking types, storage, state
and device. A branch predicate is evaluated by the original Python program.
"""

import os
import threading
from collections import Counter, OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from functools import lru_cache
from importlib import import_module
from math import prod
from types import ModuleType
from typing import Any

import torch

_pl_torch = torch
_pl_Any = Any


def _pl_execution_mode() -> bool:
    # Metadata reads themselves can call user overrides: test the stacks
    # before even reading dtype or layout. Forward AD is active in no_grad.
    if (
        getattr(_pl_torch._C, "_len_torch_dispatch_stack", lambda: 0)()
        or getattr(
            _pl_torch.overrides, "_is_torch_function_mode_enabled", lambda: False
        )()
        or getattr(_pl_torch.autograd.forward_ad, "_current_level", -1) >= 0
        or _pl_torch.is_autocast_enabled()
    ):
        return True
    try:
        return bool(_pl_torch.is_autocast_enabled("cpu"))
    except TypeError:
        # PyTorch 2.2 uses separate host/device queries.
        return bool(_pl_torch.is_autocast_cpu_enabled())


def _pl_member(owner: _pl_Any, name: str) -> object:
    # Read the module registries, bypassing descriptors and custom lookup on
    # paths which will fall back. The original code performs its own lookup.
    cls: _pl_Any = type(owner)
    if (
        not issubclass(cls, _pl_torch.nn.Module)
        or cls.__getattribute__ is not object.__getattribute__
        or cls.__getattr__ is not _pl_torch.nn.Module.__getattr__
        or any(name in vars(base) for base in cls.__mro__)
        or name in vars(owner)
    ):
        return None
    for table in (owner._parameters, owner._buffers, owner._modules):
        if name in table:
            return table[name]
    return None


def _pl_plain(module: _pl_Any, expected: type) -> bool:
    if type(module) is not expected or "forward" in vars(module):
        return False
    # Fused calls bypass Module.__call__; honor hooks installed after export
    # as well as hooks that were present when the model was captured.
    registry: _pl_Any = _pl_torch.nn.modules.module
    return not any(
        getattr(module, "_" + name, None) or getattr(registry, "_global_" + name, None)
        for name in (
            "forward_hooks",
            "forward_pre_hooks",
            "backward_hooks",
            "backward_pre_hooks",
        )
    )


_Shape = tuple[int, ...]
_Bucket = tuple[int, int, int]
_Tile = tuple[int, int]
_Launcher = Callable[[tuple[torch.Tensor, ...], int, int], torch.Tensor]
_PLAIN = (torch.Tensor, torch.nn.Parameter)
_SITES: dict[str, "_Dispatch"] = {}


def _plain_inputs(*values: Any) -> bool:
    """Source guards can inspect metadata only on ordinary, unobserved values."""
    return not _pl_execution_mode() and all(type(value) in _PLAIN for value in values)


def _scalar_member(owner: torch.nn.Module, name: str, expected: float) -> bool:
    cls: type = type(owner)
    lookup: object = cls.__getattribute__
    if lookup is not object.__getattribute__ or any(
        name in vars(base) for base in cls.__mro__
    ):
        return False
    value: object = vars(owner).get(name)
    return type(value) in (float, int) and value == expected


def proofline_dispatch_stats() -> dict[str, dict[str, Any]]:
    """Snapshot selected variants and reference calls, without synchronizing a GPU."""
    return {key: site.stats() for key, site in _SITES.items()}


def reset_proofline_dispatch_stats() -> None:
    """Preserve warm launchers and hotness while starting a new observation interval."""
    for site in _SITES.values():
        with site.lock:
            site.counts.clear()
            site.last = None


_INTERPRET: bool = os.environ.get("TRITON_INTERPRET") == "1"


@lru_cache(maxsize=32)
def _available(backend: str, sm: int) -> bool:
    if backend == "triton":
        # Legacy explicit launchers provide the symbol at module import.
        # Complete products share a deferred loader with graph regions.
        load: Callable[[], bool] | None = globals().get("_load_triton")
        return load() if load is not None else globals().get("triton") is not None
    try:
        # A driver import alone does not establish that the local compiler
        # can build for this architecture. The query also returns a status.
        import_module("cuda.bindings.driver")
        nvrtc: ModuleType = import_module("cuda.bindings.nvrtc")
        status, targets = nvrtc.nvrtcGetSupportedArchs()
        return status == 0 and sm in targets
    except (ImportError, OSError, RuntimeError):
        return False


def _span(x: torch.Tensor, value: torch.Tensor) -> int:
    """Map a dense repeated block to floor(offset / span) % count.

    Non-singleton axes must form one contiguous run. For an NCHW activation
    and a [1,C,1,1] scale this returns H*W; disjoint varying axes return 0.
    """
    if value.ndim > x.ndim:
        return 0
    span: int = 1
    varying: bool = False
    closed: bool = False
    for inner, extent in zip(reversed(value.shape), reversed(x.shape), strict=False):
        if inner == 1:
            if not varying:
                span *= extent
            elif extent != 1:
                closed = True
        elif closed or inner != extent:
            return 0
        else:
            varying = True
    return span


class _Dispatch:
    """A fixed launch table and an optional bounded admission cache per region."""

    def __init__(
        self,
        key: str,
        launcher: _Launcher,
        *,
        backend: str,
        mode: str,
        family: str,
        input_count: int,
        broadcast: tuple[int, ...],
        transpose_b: bool,
        bias: bool,
        dtype: torch.dtype,
        min_sm: int,
        max_width: int,
        max_elements: int,
        static: dict[_Shape, _Tile],
        buckets: tuple[_Bucket, ...],
        excluded: tuple[_Shape, ...],
        hot_threshold: int,
        capacity: int,
        normalized_shape: _Shape = (),
        weight: bool = False,
        autograd: bool = False,
    ) -> None:
        self.launcher: _Launcher = launcher
        self.backend: str = backend
        self.mode: str = mode
        self.family: str = family
        self.input_count: int = input_count
        self.broadcast: tuple[int, ...] = broadcast
        self.transpose_b: bool = transpose_b
        self.bias: bool = bias
        self.autograd: bool = autograd
        self.affine_inputs: int = int(weight) + int(bias)
        self.normalized_shape: _Shape = normalized_shape
        self.width: int = prod(normalized_shape) if normalized_shape else 0
        self.dtype: torch.dtype = dtype
        self.min_sm: int = min_sm
        self.max_width: int = max_width
        self.max_elements: int = max_elements
        self.static: dict[_Shape, _Tile] = static
        self.buckets: tuple[_Bucket, ...] = buckets
        self.excluded: frozenset[_Shape] = frozenset(excluded)
        self.hot_threshold: int = hot_threshold
        self.capacity: int = capacity
        self.lock: threading.Lock = threading.Lock()
        self.pending: OrderedDict[_Shape, int] = OrderedDict()
        self.admitted: dict[_Shape, _Tile] = {}
        self.counts: Counter[str] = Counter()
        self.last: str | None = None
        _SITES[key] = self

    def stats(self) -> dict[str, Any]:
        with self.lock:
            return {
                "backend": self.backend,
                "mode": self.mode,
                "last": self.last,
                "counts": dict(self.counts),
                "hot_shapes": list(self.admitted),
            }

    def _record(self, path: str) -> None:
        with self.lock:
            self.last = path
            self.counts[path] += 1

    def _guard(self, args: tuple[torch.Tensor, ...]) -> str | None:
        if _pl_execution_mode():
            return "execution_mode"
        if len(args) != self.input_count:
            return "arity"
        x: torch.Tensor = args[0]
        if type(x) not in _PLAIN:
            return "tensor"
        if _INTERPRET and self.backend == "triton":
            # The interpreter is a deliberate CPU replay, never a GPU timing.
            if x.device.type != "cpu" or x.dtype != torch.float32:
                return "interpreter_domain"
            if not _available(self.backend, 0):
                return "backend_unavailable"
        elif not x.is_cuda or torch.version.hip:
            return "device"
        else:
            major: int
            minor: int
            major, minor = torch.cuda.get_device_capability(x.device)
            sm: int = major * 10 + minor
            if sm < self.min_sm:
                return "architecture"
            if not _available(self.backend, sm):
                return "backend_unavailable"
        for value in args:
            if type(value) not in _PLAIN or value.device != x.device:
                return "tensor"
            if value.dtype != self.dtype:
                return "dtype"
            if not self.autograd and torch.is_grad_enabled() and value.requires_grad:
                return "grad"
            if (
                value.layout != torch.strided
                or value.is_neg()
                or not value.is_contiguous()
            ):
                return "layout"
            if value.numel() == 0:
                return "empty"
            # Leave room for rounded-up grid tails in 32-bit pointer arithmetic.
            if value.numel() > self.max_elements:
                return "index_width"
        if self.family == "gemm":
            b: torch.Tensor = args[1]
            if x.ndim == 0 or b.ndim != 2:
                return "rank"
            k: int
            n: int
            k, n = (b.shape[1], b.shape[0]) if self.transpose_b else b.shape
            if x.shape[-1] != k or (self.bias and args[2].shape != (n,)):
                return "shape"
            if x.numel() // k * n > self.max_elements:
                return "index_width"
        else:
            if self.family != "pointwise":
                shape: _Shape = self.normalized_shape or tuple(x.shape[-1:])
                if not shape or x.shape[-len(shape) :] != shape:
                    return "width"
                if (self.width or x.shape[-1]) > self.max_width:
                    return "width"
                if self.affine_inputs and any(
                    param.shape != shape for param in args[-self.affine_inputs :]
                ):
                    return "weight"
            peers: tuple[torch.Tensor, ...] = args[1 : len(args) - self.affine_inputs]
            for index, peer in enumerate(peers, 1):
                if peer.shape != x.shape and (
                    index not in self.broadcast or not _span(x, peer)
                ):
                    return "broadcast"
        return None

    def _choose(self, shape: _Shape, size: int) -> tuple[str, _Tile | None]:
        """Apply the native plan's ordered domains; no speculative launches."""
        tile: _Tile | None = self.static.get(shape)
        if tile is not None and self.mode != "jit":
            return "static", tile
        if shape in self.excluded:
            return "excluded", None
        if tile is None:
            if not self.buckets:
                return "shape", None
            extent: int = (
                size
                if self.family == "pointwise"
                else size // shape[-1]
                if self.family == "gemm"
                else self.width or shape[-1]
            )
            for maximum, block, warps in self.buckets:
                if extent <= maximum:
                    tile = (block, warps)
                    break
            if tile is None:
                return "extent", None
        if self.mode == "aot":
            return "bucket", tile

        # The cache stores portable tile choices. Triton and CUDA separately
        # specialize native code per source, device, argument types and tile.
        with self.lock:
            if shape in self.admitted:
                return "hot", self.admitted[shape]
            if len(self.admitted) >= self.capacity:
                return "capacity", None
            calls: int = self.pending.pop(shape, 0) + 1
            if calls < self.hot_threshold:
                self.pending[shape] = calls
                if len(self.pending) > self.capacity * 4:
                    self.pending.popitem(last=False)
                return "cold", None
            self.admitted[shape] = tile
            return "admit", tile

    def __call__(
        self,
        reference: Callable[[], torch.Tensor],
        *args: torch.Tensor,
    ) -> torch.Tensor:
        miss: str | None = self._guard(args)
        if miss is None:
            x: torch.Tensor = args[0]
            path: str
            tile: _Tile | None
            path, tile = self._choose(tuple(x.shape), x.numel())
            if tile is not None:
                # A failed launch is an error, not permission to execute a second path.
                with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
                    # CUDA capture state belongs to this input's stream, which
                    # can differ from the host thread's original CUDA device.
                    if x.is_cuda and torch.cuda.is_current_stream_capturing():
                        self._record("reference:capture")
                        return reference()
                    result: torch.Tensor = self.launcher(args, *tile)
                execution: str = self.backend if x.is_cuda else "triton_interpreter"
                grad_tag: str = (
                    ":autograd"
                    if (
                        self.autograd
                        and torch.is_grad_enabled()
                        and any(v.requires_grad for v in args)
                    )
                    else ""
                )
                self._record(f"{execution}{grad_tag}:{path}:{tile[0]}x{tile[1]}")
                return result
            miss = path
        self._record("reference:" + miss)
        return reference()
