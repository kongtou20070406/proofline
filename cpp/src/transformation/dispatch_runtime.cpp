#include "../kernels/emission_internal.hpp"
#include "dispatch_codegen.hpp"
#include "torch_runtime.hpp"

namespace proofline::transformation::deploy::detail {
namespace {

// These are independently linkable Python definitions. A serving product
// without instrumentation does not import, allocate, or call a recorder.
constexpr std::string_view observations = R"PY(
from threading import Lock

_stats_lock = Lock()
_stats: dict[str, dict[str, Any]] = {}


def _record(key: str, path: str, shape: tuple[int, ...] | None = None) -> None:
    with _stats_lock:
        row = _stats[key]
        row["last"] = path
        counts = row["counts"]
        counts[path] = counts.get(path, 0) + 1
        if shape is not None:
            seen = row["hot_shapes"]
            seen[tuple(shape)] = None
            if len(seen) > 64:
                del seen[next(iter(seen))]


def proofline_dispatch_stats() -> dict[str, dict[str, Any]]:
    with _stats_lock:
        return {key: {**row, "counts": row["counts"].copy(), "hot_shapes": list(row["hot_shapes"])}
                for key, row in _stats.items()}


def reset_proofline_dispatch_stats() -> None:
    with _stats_lock:
        for row in _stats.values():
            row["counts"].clear()
            row["last"] = None
)PY";

constexpr std::string_view cuda_check = R"PY(
from functools import lru_cache


@lru_cache(maxsize=32)
def _available(sm: int) -> bool:
    try:
        _cuda_driver()
        status, targets = _cuda_import("cuda.bindings.nvrtc").nvrtcGetSupportedArchs()
        return status == 0 and sm in targets
    except (ImportError, OSError, RuntimeError):
        return False
)PY";

constexpr std::string_view static_bindings = R"PY(
def _retain(bindings: dict, signature: tuple, launch: Callable) -> None:
    # Keep the prefill and decode grids of a shared kernel independently.
    bindings[signature] = launch
    if len(bindings) > 8:
        bindings.pop(next(iter(bindings)), None)
)PY";

// Whether the installed torch can ever create a CUDA tensor is fixed
// for the lifetime of this module. A CUDA build may still start on CPU
// and receive its first GPU tensor later, so never probe the host here.
constexpr std::string_view bind_region = R"PY(
def _reference(*args: object) -> None:
    return None


def _device_region(implementation: Callable) -> Callable:
    return implementation if _device_runtime else _reference
)PY";

constexpr std::string_view modes = R"PY(
_PLAIN = (torch.Tensor, torch.nn.Parameter)
_dispatch_depth = getattr(torch._C, "_len_torch_dispatch_stack", lambda: 0)
_override = getattr(torch.overrides, "_is_torch_function_mode_enabled", lambda: False)


def _pl_execution_mode() -> bool:
    if (_dispatch_depth() or _override() or torch.autograd.forward_ad._current_level >= 0
            or torch.is_autocast_enabled()):
        return True
    try:
        return torch.is_autocast_enabled("cpu")
    except TypeError:
        return torch.is_autocast_cpu_enabled()
)PY";

// A prepared schedule owns code, dimensions and allocator geometry. The
// native guard is built over the deduplicated **region inputs**, never the
// intermediate activations. Compiled runners always receive fresh pointers.
std::string
plans(bool triton, bool adaptive, bool autograd) {
    std::string source = R"PY(
_TensorGuards = getattr(getattr(getattr(torch._C, "_dynamo", None), "guards", None),
                        "TensorGuards", None)
_current_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)


def _remember(cache: dict, args: tuple[torch.Tensor, ...], calls: tuple) -> None:
    if _TensorGuards is None or not args[0].is_cuda:
        return
    try:
        check = _TensorGuards(*args, dynamic_dims_sizes=None, dynamic_dims_strides=None).check
    except (TypeError, AttributeError):
        return
    device = args[0].get_device()
    grad = any(t.requires_grad for t in args)
)PY";
    if (triton)
        source += "    alignment = tuple(i for i, t in enumerate(args) if not t.data_ptr() & 15)\n"
                  "    plan = check, device, grad, alignment, calls\n";
    else
        source += "    plan = check, device, grad, _cuda_context(), calls\n";
    source += "    shape = args[0].shape\n";
    if (adaptive)
        source += "    cache[shape] = (plan, *cache.get(shape, ())[:3])\n";
    else
        source += "    cache[shape] = plan\n";
    source += std::string("    if len(cache) > ")
              + (adaptive ? "64" : "8")
              + ":\n        cache.pop(next(iter(cache)), None)\n\n\n"
                "def _lookup(cache: dict, args: tuple[torch.Tensor, ...]) -> tuple | None:\n";
    const std::string tail = triton ? "alignment" : "context";
    const std::string fields = "check, device, grad, " + tail + ", calls";
    if (adaptive)
        source += "    for " + fields + " in cache.get(args[0].shape, ()):\n";
    else
        source += "    plan = cache.get(args[0].shape)\n"
                  "    if plan is not None:\n        "
                  + fields
                  + " = plan\n";
    source += autograd ? "        if (check(*args)\n"
                         "                and device == _current_device()"
                       : "        if (not (grad and torch.is_grad_enabled()) and check(*args)\n"
                         "                and device == _current_device()";
    if (triton)
        source += R"PY():
            for i in alignment:
                if args[i].data_ptr() & 15:
                    break
            else:
                return calls
)PY";
    else
        source += " and context == _cuda_context()):\n            return calls\n";
    return source + "    return None\n";
}

constexpr std::string_view dense_span = R"PY(
def _span(x: torch.Tensor, t: torch.Tensor) -> int:
    return _span_of(x.shape, t.shape)


def _span_of(x: tuple[int, ...], t: tuple[int, ...]) -> int:
    if len(t) > len(x):
        return 0
    span = 1
    varying = closed = False
    for inner, extent in zip(reversed(t), reversed(x), strict=False):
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
)PY";

constexpr std::string_view layout_map = R"PY(
from functools import lru_cache

_Layout = tuple[int, int, int, int, int]


@lru_cache(maxsize=128)
def _mapping(shape: tuple[int, ...], sizes: tuple[int, ...],
             strides: tuple[int, ...]) -> _Layout | None:
    # Logical index i addresses (i // period % wrap) * rowstep + (i % run) * step.
    # A missing wrap is an unbounded row table. Only integer geometry is cached.
    missing = len(shape) - len(sizes)
    if missing < 0:
        return None
    sizes = (1,) * missing + sizes
    strides = (0,) * missing + strides
    step = rowstep = None
    run = period = rows = 1
    wrap = 0
    for axis in reversed(range(len(shape))):
        size = shape[axis]
        if sizes[axis] not in (1, size):
            return None
        if size == 1:
            continue
        stride = 0 if sizes[axis] == 1 else strides[axis]
        if step is None:
            step = stride
        if rowstep is None:
            if period == run and stride == run * step:
                run *= size
                period = run
                continue
            if stride == 0:
                period *= size
                continue
            rowstep = stride
        if stride == 0:
            wrap = rows
            continue
        if wrap or stride != rows * rowstep:
            return None
        rows *= size
    return step or 0, run, period, rowstep or 0, wrap


def _layout(args: tuple[torch.Tensor, ...]) -> tuple[_Layout | None, ...]:
    shape = args[0].shape
    return tuple(_mapping(shape, t.shape, t.stride()) for t in args)
)PY";

// Specialize output allocation as well as input reads. TensorIterator
// resolves an ambiguous axis pair using the next operand in source order.
// The static counterpart lives in semantics/refinement_strides.cpp.
constexpr std::string_view output_order = R"PY(
_Geometry = tuple[tuple[int, ...], tuple[int, ...]]


def _elementwise(*ports: _Geometry) -> _Geometry:
    rank = max(len(dims) for dims, _ in ports)
    sizes = [(1,) * (rank - len(dims)) + dims for dims, _ in ports]
    shape = tuple(map(max, zip(*sizes)))
    strides = [tuple(s if d == n else 0 for s, d, n in zip(
        (0,) * (rank - len(step)) + step, dims, shape))
        for dims, (_, step) in zip(sizes, ports)]
    axes = list(reversed(range(rank)))
    for i in range(1, rank):
        j = i
        for k in reversed(range(i)):
            a, b = axes[k], axes[j]
            for step in strides:
                if step[a] and step[b]:
                    if step[a] < step[b]:
                        break
                    if step[a] > step[b] or shape[a] > shape[b]:
                        axes[j], axes[k] = a, b
                        j = k
                        break
            else:
                continue
            if j != k:
                break
    step = [0] * rank
    span = 1
    for axis in axes:
        step[axis] = span
        span *= shape[axis]
    return shape, tuple(step)
)PY";
} // namespace

void
Runtime::emit(const graph_fusion::DeviceSite& site, std::vector<Helper>& helpers) const {
    using namespace kernels::emission;
    const auto file = site.span.file;
    helpers.push_back({file, "gpu.import", graph_fusion::loader(site), {}});
    const auto add = [&](std::string key, std::string_view source) {
        helpers.push_back({file, "gpu.0." + key, std::string(source), site.sidecar});
    };
    if (triton || !generated)
        add("00", "import torch\n");
    if (library)
        add("00l",
            "_addmm_activation = getattr(torch, '_addmm_activation', None) if torch.version.cuda "
            "is not None else None\n");
    if (generated && triton)
        add("00t", triton_graph_imports(direct));
    else if (generated) {
        add("00c", cuda_graph_preamble());
        if (reductions)
            add("01", cuda_graph_reduction());
    }
    if (!direct || instrument || (generated && triton))
        add("02", "from typing import Any\n");
    if (layout)
        add("03", layout_map);
    if (live_order)
        add("03a", output_order);
    if (broadcast)
        add("04", dense_span);
    if (!direct || (generated && triton))
        add("05", "from collections.abc import Callable\n");
    if (direct && generated && triton) {
        add("07", triton_graph_runtime());
        add("08", static_bindings);
    }
    if (!direct) {
        if (generated && !triton)
            add("06", cuda_check);
        if (interpreter_context)
            add("06b", "from contextlib import nullcontext\n");
        if (instrument)
            add("06c", "_device_runtime = True\n"); // Observe each reference decision.
        else {
            add("06c", "_device_runtime = bool(torch.version.cuda)\n");
            if (generated && triton)
                add("06ct", "_device_runtime = _device_runtime or _INTERPRET\n");
            add("06d", bind_region);
        }
        if (generated) {
            add("07", triton ? triton_graph_runtime() : cuda_graph_runtime());
            add("09", plans(triton, adaptive, autograd));
        }
        add("07a", compiler_binding("_compiling"));
        add("08", modes);
    }
    if (instrument)
        add("10", observations);
}
} // namespace proofline::transformation::deploy::detail
