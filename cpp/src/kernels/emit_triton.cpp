#include "emission_internal.hpp"
#include "scalar_expression.hpp"
#include "sfu_approx_emit.hpp"

#include <algorithm>

namespace proofline::kernels::emission {

// A raw launcher exposes its JIT symbol immediately for direct callers and
// offline compilation. Both dispatch APIs bind on the first eligible call.
static constexpr std::string_view legacy_imports = R"(try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

)";

// Keep simulation functions out of the JIT dependency graph. In particular
// the Triton interpreter maps BF16 to uint16 in NumPy. Its ordinary floating
// conversion can truncate halfway cases or renormalize subnormals. Expand
// the exact bits and round on the high 16 bits, with ties to even.
static constexpr std::string_view precision = R"PY(    import os
    _runtime_knobs = getattr(getattr(triton, "knobs", None), "runtime", None)
    _triton_interpret = tl.constexpr(
        getattr(_runtime_knobs, "interpret", os.getenv("TRITON_INTERPRET") == "1")
    )
    if _triton_interpret:
        # The interpreter temporarily replaces operations in triton.language
        # and shares one grid cursor across threads, including other exports.
        from threading import RLock
        _simulation_lock = vars(triton).setdefault("_proofline_simulation_lock", RLock())

        # Before 3.6 __getitem__ builds the executor directly. Newer
        # versions delegate to run. Lock the common grid call in both.
        class _SimulatedGrid:
            def __init__(self, kernel):
                self.kernel = kernel

            def __getattr__(self, name):
                return getattr(self.kernel, name)

            def __getitem__(self, grid):
                def invoke(*args, **kwargs):
                    with _simulation_lock:
                        return self.kernel[grid](*args, **kwargs)
                return invoke

        def _bf16_read(value):
            bits = value.to(tl.uint16, bitcast=True).to(tl.uint32)
            return (bits << 16).to(tl.float32, bitcast=True)

        def _bf16_write(value):
            bits = value.to(tl.uint32, bitcast=True)
            high = (bits + 32767 + ((bits >> 16) & 1)) >> 16
            high = tl.where(value != value, 0x7fc0, high)
            return high.to(tl.uint16).to(tl.bfloat16, bitcast=True)

        def _bf16_round(value):
            return _bf16_read(_bf16_write(value))

)PY";

std::string
triton_cast(const std::string& value, TritonCast cast, std::string_view output) {
    const std::string suffix = ") if simulate_bf16 else " + value;
    switch (cast) {
    case TritonCast::Load:
        return "_bf16_read(" + value + suffix + ".to(tl.float32)";
    case TritonCast::Round:
        return "_bf16_round("
               + value
               + suffix
               + ".to("
               + std::string(output)
               + ".dtype.element_ty).to(tl.float32)";
    case TritonCast::Store:
        return "_bf16_write(" + value + suffix;
    }
    throw std::invalid_argument("Unknown Triton conversion");
}

static std::string
top_level(std::string_view lines) {
    std::string result;
    result.reserve(lines.size());
    while (!lines.empty()) {
        if (lines.starts_with("    "))
            lines.remove_prefix(4);
        const auto end = lines.find('\n');
        if (end == lines.npos) {
            result += lines;
            break;
        }
        result += lines.substr(0, end + 1);
        lines.remove_prefix(end + 1);
    }
    return result;
}

std::string
triton_graph_imports(bool direct) {
    if (direct)
        return "import triton\nimport triton.language as tl\n" + top_level(precision);
    return R"PY(import os
from threading import Lock as _Lock

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_triton_definitions: list = []
_triton_lock = _Lock()
_triton_ready: bool | None = None


def _load_triton() -> bool:
    global triton, tl, _triton_ready
    if _triton_ready is not None:
        return _triton_ready
    with _triton_lock:
        if _triton_ready is None:
            try:
                import triton
                import triton.language as tl
            except (ImportError, OSError, RuntimeError):
                _triton_ready = False
            else:
                for define in _triton_definitions:
                    define()
                _triton_ready = True
            _triton_definitions.clear()
        return _triton_ready


@_triton_definitions.append
def _triton_precision() -> None:
    global _triton_interpret, _bf16_read, _bf16_write, _bf16_round, _SimulatedGrid
)PY" + std::string(precision);
}

std::string
triton_definition(std::string code, LaunchMode mode, const std::string& key) {
    code += "\n    if _triton_interpret:\n        _kernel_"
            + key
            + " = _SimulatedGrid(_kernel_"
            + key
            + ")\n";
    if (mode == LaunchMode::Legacy)
        return "if triton is not None:\n" + std::string(precision) + code;
    if (mode == LaunchMode::Prepared || mode == LaunchMode::Dispatched) {
        // Keep real, inspectable @jit source in the companion. A CPU import
        // only registers the declarations; first device use binds all global
        // launch names once, before entering any kernel in the region.
        return "@_triton_definitions.append\ndef _define_"
               + key
               + "() -> None:\n    global _kernel_"
               + key
               + "\n"
               + code;
    }
    return top_level(code);
}

std::string
triton_direct_lookup(const std::string& key, std::size_t inputs, const std::string& geometry) {
    // Keep only facts used by code generation or a captured grid. In
    // particular, a contiguous storage-offset view can change alignment
    // without changing any of its dimensions.
    std::string result = "    signature = (args[0].get_device(), args[0].shape" + geometry;
    for (std::size_t i = 0; i < inputs; ++i) {
        const auto tensor = "args[" + std::to_string(i) + "]";
        result += ",\n                 " + tensor + ".dtype, " + tensor + ".data_ptr() & 15";
    }
    return result
           + ")\n    hit = _bound_"
           + key
           + ".get(signature)\n"
             "    if hit is not None:\n        return hit(args)\n";
}

std::string
triton_offset(const std::string& index, const std::string& indent) {
    const std::string layout = "LAYOUT[" + index + "]";
    const std::string row = "row_" + index;
    return indent
           + row
           + " = offsets // "
           + layout
           + "[2]\n"
           + indent
           + "if "
           + layout
           + "[4] > 0:\n"
           + indent
           + "    "
           + row
           + " = "
           + row
           + " % "
           + layout
           + "[4]\n"
           + indent
           + "offset_"
           + index
           + " = "
           + row
           + " * "
           + layout
           + "[3] + (offsets % "
           + layout
           + "[1]) * "
           + layout
           + "[0]\n";
}

namespace {

struct Launch {
    std::string parameters;
    std::string body;
    std::string setup;
    std::string allocation;
    std::string geometry;
};

std::string
compute(const KernelProgram& kernel, Launch& launch, std::string_view indent = "        ") {
    const auto line = [&](std::string_view text) {
        launch.body.append(indent).append(text).push_back('\n');
    };
    const auto tanh = [&](const std::string& argument) -> std::string {
        // The interpreter cannot call libdevice. A small-argument Padé
        // approximation avoids cancellation; exp(-2|x|) stays finite in
        // the tails. Keep this value in FP32 until its instruction ends.
        line("if _triton_interpret:");
        line("    arg = " + argument);
        line("    small = tl.abs(arg) < 0.25");
        line("    z = tl.where(small, arg, 0.0)");
        line("    s = z * z");
        line("    near_zero = z * (105.0 + 10.0 * s) / (105.0 + (45.0 + s) * s)");
        line("    e = tl.exp(-2.0 * tl.abs(arg))");
        line("    tail = (1.0 - e) / (1.0 + e)");
        line("    t = tl.where(small, near_zero, tl.where(arg < 0.0, -tail, tail))");
        line("else:");
        line("    t = " + native_tanh<Backend::Triton>(argument));
        return "t";
    };
    std::size_t next = kernel.input_count;
    std::string result = "v0";
    for (const Instruction& instruction : kernel.program) {
        const std::size_t idx = next++;
        result = slot(idx);
        const sfu_approx::Plan* approx =
            kernel.approx_sfu ? sfu_approx::lookup(instruction.op) : nullptr;
        const std::string code =
            approx ? sfu_approx::emit_triton(
                         *approx, slot(instruction.inputs.at(0)), "_a" + std::to_string(idx) + "_", line
                     )
                   : scalar_expression<Backend::Triton>(instruction, tanh);
        if (comparison(instruction.op))
            line(result + " = " + code);
        else {
            // Preserve eager rounding points between fused FP16/BF16 operations.
            line(result + " = (" + code + ")");
            line(result + " = " + triton_cast(result, TritonCast::Round));
        }
    }
    return result;
}

Launch
elementwise(
    const KernelProgram& kernel,
    const std::string& live_epsilon,
    bool layout,
    std::optional<std::size_t> fixed_width,
    const Addressing& addressing,
    bool preserve_output
) {
    const std::size_t inputs = kernel.input_count - kernel.affine_inputs();
    Launch launch;
    const bool mapped = !addressing.shape.empty();
    fixed_width = addressing.row_width(kernel, fixed_width);
    const std::string width = fixed_width ? std::to_string(*fixed_width) : "width";
    if (kernel.family == KernelFamily::Pointwise) {
        const std::string size = mapped ? std::to_string(addressing.elements) : "size";
        if (!mapped) {
            launch.parameters = ", size";
            launch.setup = "    size: int = args[0].numel()\n";
        }
        launch.body =
            "        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)\n"
            "        mask = offsets < "
            + size
            + "\n";
        launch.setup += "    grid: tuple[int] = (triton.cdiv(" + size + ", block),)\n";
    } else {
        // BLOCK covers the padded row. Addressing, masking and normalization
        // all use its logical width, even when it is a compile-time literal.
        if (!fixed_width) {
            launch.parameters = ", width";
            launch.setup = "    width: int = args[0].shape[-1]\n";
        }
        launch.body = "        col = tl.arange(0, BLOCK)\n"
                      "        offsets = tl.program_id(0).to(tl.int64) * "
                      + width
                      + " + col\n"
                        "        mask = col < "
                      + width
                      + "\n";
        const std::string rows = mapped ? std::to_string(addressing.elements / *fixed_width)
                                        : "args[0].numel() // " + width;
        launch.setup += "    grid: tuple[int] = (" + rows + ",)\n";
    }
    if (!addressing.strides.empty())
        launch.allocation =
            "args[0].new_empty_strided(" + addressing.shape + ", " + addressing.strides + ")";
    else if (mapped)
        launch.allocation = "args[0].new_empty(" + addressing.shape + ")";
    else if (layout) {
        launch.allocation = "torch.empty_like(args[0], memory_format=torch.contiguous_format)";
        if (preserve_output)
            launch.allocation = "args[0].new_empty_strided(args[0].shape, out_strides) if "
                                "out_strides is not None else "
                                + launch.allocation;
    } else {
        launch.allocation = "torch.empty_like(args[0])";
    }
    launch.setup += "    out: torch.Tensor = " + launch.allocation + "\n";
    for (std::size_t i = 0; i < inputs; ++i) {
        const std::string index = std::to_string(i);
        std::string address = "offsets";
        // Broadcast axes surround one contiguous run of varying dimensions.
        // Divide out repetitions of each scalar, then wrap at the operand size.
        if (addressing.mapped(i))
            address = addressing.offset(i, Backend::Triton, "offsets");
        else if (std::ranges::find(kernel.broadcast_inputs, i) != kernel.broadcast_inputs.end())
            address = "((offsets // span_" + index + ") % n_" + index + ")";
        if (layout) {
            // A logical row can repeat (rotary frequencies) or have gaps
            // between adjacent rows (interleaved Q/K heads). Each quotient
            // and remainder has a compile-time constant divisor.
            launch.body += "        if LAYOUT is not None:\n";
            launch.body += triton_offset(index, "            ");
            launch.body += "        else:\n            offset_" + index + " = " + address + "\n";
            address = "offset_" + index;
        }
        launch.body += "        "
                       + slot(i)
                       + " = tl.load(x"
                       + index
                       + " + "
                       + address
                       + ", mask=mask, other=0.0)\n";
        launch.body += "        " + slot(i) + " = " + triton_cast(slot(i), TritonCast::Load) + "\n";
    }
    std::string result = compute(kernel, launch);
    // Re-mask after the prefix: at padded indices f(0) can be nonzero or NaN.
    if (kernel.family == KernelFamily::Softmax) {
        launch.body += "        row = tl.where(mask, " + result + ", -float('inf'))\n";
        launch.body += R"(        numerator = tl.exp(row - tl.max(row, axis=0))
        normalized = numerator / tl.sum(numerator, axis=0)
)";
        result = "normalized";
    } else if (kernel.family == KernelFamily::RmsNorm || kernel.family == KernelFamily::LayerNorm) {
        const bool centered = kernel.family == KernelFamily::LayerNorm;
        launch.parameters += ", epsilon";
        const std::string epsilon = !live_epsilon.empty() ? live_epsilon
                                    : kernel.epsilon      ? scalar(*kernel.epsilon)
                                    : centered            ? "1e-5"
                                                          : "torch.finfo(args[0].dtype).eps";
        launch.setup += "    epsilon: float = " + epsilon + "\n";
        // Translate before accumulating the mean: a large common offset
        // should never turn a constant row into a nonzero result. Reuse
        // lane zero if the input is itself an already computed expression.
        std::string value = result;
        if (centered) {
            std::string anchor;
            if (kernel.program.empty()) {
                std::string start = "tl.program_id(0).to(tl.int64) * " + width;
                if (addressing.mapped(0))
                    start = addressing.offset(0, Backend::Triton, "(" + start + ")");
                launch.body += "        first = tl.load(x0 + " + start + ")\n";
                anchor = triton_cast("first", TritonCast::Load);
            } else {
                anchor = "tl.sum(tl.where(col == 0, " + result + ", 0.0), axis=0)";
            }
            launch.body += "        anchor = " + anchor + "\n";
            value += " - anchor";
        }
        launch.body += "        row = tl.where(mask, " + value + ", 0.0)\n";
        // Re-mask the padding: zeros become -mean on the second pass.
        if (centered) {
            launch.body += "        mean = tl.sum(row, axis=0) / " + width + "\n";
            launch.body += "        row = tl.where(mask, row - mean, 0.0)\n";
        }
        launch.body += "        variance = tl.sum(row * row, axis=0) / "
                       + width
                       + "\n"
                         "        normalized = row * tl.rsqrt(variance + epsilon)\n";
        result = "normalized";
        const auto affine = [&](std::size_t port, const std::string& name) {
            const std::string address = addressing.mapped(port)
                                            ? addressing.offset(port, Backend::Triton, "offsets")
                                            : "col";
            launch.body += "        "
                           + name
                           + " = tl.load(x"
                           + std::to_string(port)
                           + " + "
                           + address
                           + ", mask=mask, other=0.0)\n";
            launch.body += "        " + name + " = " + triton_cast(name, TritonCast::Load) + "\n";
        };
        if (kernel.weighted()) {
            affine(inputs, "weight");
            result += " * weight";
        }
        if (kernel.shifted()) {
            affine(kernel.input_count - 1, "shift");
            result += " + shift";
        }
    }
    for (const std::size_t i : kernel.broadcast_inputs) {
        if (addressing.mapped(i))
            continue;
        const std::string index = std::to_string(i);
        launch.parameters += ", span_" + index + ", n_" + index;
        launch.geometry += ", args[" + index + "].shape";
        launch.setup += "    span_"
                        + index
                        + ": int = "
                        + (layout ? "1 if layout is not None else " : "")
                        + "_span(args[0], args["
                        + index
                        + "])\n";
        launch.setup += "    n_" + index + ": int = args[" + index + "].numel()\n";
    }
    std::string destination = addressing.store_offset(Backend::Triton, "offsets");
    if (preserve_output) {
        const std::string index = std::to_string(inputs);
        destination = "offset_" + index;
        launch.body += "        if LAYOUT is not None:\n";
        launch.body += triton_offset(index, "            ");
        launch.body += "        else:\n            " + destination + " = offsets\n";
    }
    launch.body += "        tl.store(out + "
                   + destination
                   + ", "
                   + triton_cast(result, TritonCast::Store)
                   + ", mask=mask)\n";
    return launch;
}

void
left_tile(
    Launch& launch,
    const KernelProgram* prefix,
    bool packed,
    const Addressing& addressing,
    FixedProduct product,
    const std::string& pitch
) {
    std::string& body = launch.body;
    if (!prefix) {
        const std::string index =
            addressing.mapped(0)
                ? addressing
                      .matrix(0, Backend::Triton, "row[:, None]", "inner[None, :].to(tl.int64)")
                : "row[:, None] * k + inner[None, :]";
        body += "            a = tl.load(x0 + " + index + R"(,
                        mask=(row[:, None] < m) & (inner[None, :] < k), other=0.0)
)";
        return;
    }

    // Adjacent output-column tiles revisit these inputs instead of writing
    // and reading a full [M,K] intermediate through global memory.
    // Consecutive projections can be adjacent slices of one packed row.
    // Offset their reads directly, avoiding a split followed by P clones.
    body += "            valid = (row[:, None] < m) & (inner[None, :] < k)\n";
    bool dense = false;
    for (std::size_t i = 0; i < prefix->input_count; ++i) {
        const std::size_t port = packed ? 0 : i;
        std::string slice;
        if (packed && product.k && i)
            slice = std::to_string(i * *product.k) + " + ";
        else if (packed && !product.k)
            slice = std::to_string(i) + " * k + ";
        std::string index;
        if (addressing.mapped(port)) {
            index = addressing.matrix(
                port,
                Backend::Triton,
                "row[:, None]",
                "(" + slice + "inner[None, :].to(tl.int64))"
            );
        } else {
            if (!dense)
                body += "            offsets = row[:, None] * " + pitch + " + inner[None, :]\n";
            dense = true;
            index = slice + "offsets";
        }
        body += "            "
                + slot(i)
                + " = tl.load(x"
                + std::to_string(port)
                + " + "
                + index
                + ", mask=valid, other=0.0)\n";
        body += "            " + slot(i) + " = " + triton_cast(slot(i), TritonCast::Load) + "\n";
    }
    const std::string result = compute(*prefix, launch, "            ");
    // A masked load alone is insufficient: e.g. log(0) * 0 poisons the dot.
    body += "            a = tl.where(valid, "
            + result
            + ", 0.0)\n"
              "            a = _bf16_write(a) if simulate_bf16 else a.to(x0.dtype.element_ty)\n";
}

Launch
gemm(
    const KernelProgram& kernel,
    const KernelProgram* prefix,
    bool packed,
    const Addressing& addressing,
    FixedProduct product,
    std::span<const LaunchBucket> tiles
) {
    // A one-dimensional launch avoids the 65535 limit on the grid's y axis.
    const std::size_t weight = prefix && !packed ? prefix->input_count : 1;
    std::string rhs = kernel.transpose_b ? "col[None, :] * k + inner[:, None]"
                                         : "inner[:, None] * n + col[None, :]";
    if (addressing.mapped(weight)) {
        constexpr std::string_view col = "col[None, :]";
        constexpr std::string_view inner = "inner[:, None].to(tl.int64)";
        rhs = addressing.matrix(
            weight,
            Backend::Triton,
            kernel.transpose_b ? col : inner,
            kernel.transpose_b ? inner : col
        );
    }
    const std::size_t panels = packed ? prefix->input_count : 1;
    const std::string pitch = product.k ? std::to_string(*product.k * panels)
                              : packed  ? std::to_string(panels) + " * k"
                                        : "k";
    const std::string n = product.n ? std::to_string(*product.n) : "n";
    Launch launch;
    launch.parameters = ", m";
    if (product.n)
        launch.body += "        n: tl.constexpr = " + n + "\n";
    else
        launch.parameters += ", n";
    if (product.k)
        launch.body += "        k: tl.constexpr = " + std::to_string(*product.k) + "\n";
    else
        launch.parameters += ", k";
    const std::string columns =
        kernel.matrix.columns ? std::to_string(kernel.matrix.columns) : "BLOCK";
    // The standalone ABI supplies a single output block and no dtype.
    // Use the FP32 pressure bound for that polymorphic launch.
    const std::size_t depth =
        kernel.matrix.depth
            ? kernel.matrix.depth
            : MatrixSchedule::triton_panel(0, "fp32", kernel.transpose_b, prefix != nullptr);
    const std::string panel = std::to_string(depth);
    // Contiguous, scheduled kernels use the admitted 32-bit element
    // domain. A mapped view may have a much larger physical address
    // span than its logical volume, so widen before multiplying strides.
    const bool wide_offsets = kernel.matrix.buckets.empty()
                              || std::ranges::any_of(addressing.ports, [](const InputMap& port) {
                                     return !port.shape.empty();
                                 });
    launch.body += wide_offsets ? "        pid = tl.program_id(0).to(tl.int64)\n"
                                : "        pid = tl.program_id(0)\n";
    launch.body += "        tiles = tl.cdiv(n, "
                   + columns
                   + ")\n"
                     "        row = (pid // tiles) * BLOCK + tl.arange(0, BLOCK)\n"
                     "        col = (pid % tiles) * "
                   + columns
                   + " + tl.arange(0, "
                   + columns
                   + ")\n"
                     "        acc = tl.full((BLOCK, "
                   + columns
                   + "), 0.0, tl.float32)\n"
                     "        for step in range(tl.cdiv(k, "
                   + panel
                   + ")):\n"
                     "            inner = step * "
                   + panel
                   + " + tl.arange(0, "
                   + panel
                   + ")\n";
    left_tile(launch, prefix, packed, addressing, product, pitch);
    launch.body += "            b = tl.load(x" + std::to_string(weight) + " + " + rhs + ",\n";
    // Triton 3.6's interpreter stores BF16 as uint16; its NumPy dot
    // consumes those raw bits. Decode to FP32 for the simulated dot only.
    // The JIT folds this constexpr branch before choosing tensor cores.
    launch.body +=
        R"(                        mask=(inner[:, None] < k) & (col[None, :] < n), other=0.0)
            if simulate_bf16:
                a = _bf16_read(a)
                b = _bf16_read(b)
            acc = tl.dot(a, b, acc, input_precision='ieee')
)";
    if (kernel.bias) {
        const std::string index = addressing.mapped(weight + 1)
                                      ? addressing.offset(weight + 1, Backend::Triton, "col")
                                      : "col";
        launch.body += "        bias = tl.load(x"
                       + std::to_string(weight + 1)
                       + " + "
                       + index
                       + ", mask=col < n, other=0.0)[None, :]\n";
        launch.body += "        acc = acc + (" + triton_cast("bias", TritonCast::Load) + ")\n";
    }
    launch.body += "        v0 = " + triton_cast("acc", TritonCast::Round) + "\n";
    const std::string result = compute(kernel, launch);
    launch.body += "        tl.store(out + row[:, None] * n + col[None, :], "
                   + triton_cast(result, TritonCast::Store)
                   + ",\n                 mask=(row[:, None] < m) & (col[None, :] < n))\n";
    // All leading dimensions form M. A vector has one row and no leading
    // output axes; packed inputs still use the full row pitch to count M.
    launch.setup =
        "    m: int = args[0].numel() // " + (product.k ? pitch : "args[0].shape[-1]") + "\n";
    if (!product.k) {
        launch.setup += "    k: int = args[0].shape[-1]";
        if (packed)
            launch.setup += " // " + std::to_string(panels);
        launch.setup += "\n";
    }
    if (!product.n) {
        launch.geometry += ", args[" + std::to_string(weight) + "].shape";
        launch.setup += "    n: int = args["
                        + std::to_string(weight)
                        + "].shape["
                        + std::to_string(kernel.transpose_b ? 0 : 1)
                        + "]\n";
    }
    if (!tiles.empty())
        launch.setup += "    block, warps = " + product_tile(tiles, "m") + "\n";
    launch.setup += "    grid: tuple[int] = (triton.cdiv(m, block) * triton.cdiv("
                    + n
                    + ", "
                    + (kernel.matrix.columns ? columns : "block")
                    + "),)\n";
    launch.setup += "    shape: tuple[int, ...] = (*args[0].shape[:-1], " + n + ")\n";
    launch.allocation = "args[0].new_empty(shape)";
    launch.setup += "    out: torch.Tensor = " + launch.allocation + "\n";
    return launch;
}

std::string
generate(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix,
    LaunchMode mode,
    bool strided,
    std::optional<std::size_t> fixed_width,
    const Addressing& addressing,
    bool preserve_output,
    FixedProduct product,
    std::span<const LaunchBucket> tiles
) {
    const bool direct = mode == LaunchMode::Direct;
    const bool dynamic_epsilon = form == TritonForm::DynamicNorm;
    // Keep the live scalar ABI stable when a caller changes an integer
    // zero to a fractional epsilon. Region entries already normalize it.
    const std::string live_epsilon = !dynamic_epsilon ? ""
                                     : direct         ? "float(args[-1])"
                                                      : "args[-1]";
    const bool packed = form == TritonForm::PackedGemm;
    const bool layout =
        strided && addressing.shape.empty() && kernel.family == KernelFamily::Pointwise;
    preserve_output &= layout;
    const Launch launch =
        kernel.family == KernelFamily::Gemm
            ? gemm(kernel, prefix, packed, addressing, product, tiles)
            : elementwise(kernel, live_epsilon, layout, fixed_width, addressing, preserve_output);
    const std::size_t inputs =
        kernel.input_count + (prefix && !packed ? prefix->input_count - 1 : 0);
    std::string source;
    const bool dynamic_k = kernel.family == KernelFamily::Gemm
                           && !product.k
                           && form != TritonForm::TiledGemm
                           && !packed;
    source += "    @triton.jit\n    def _kernel_";
    source += key + "(";
    for (std::size_t i = 0; i < inputs; ++i)
        source += "x" + std::to_string(i) + ", ";
    // Specialize the tiled product on the reduction dimension of the weight.
    // Its tile count stays a Python integer in the Triton interpreter, too.
    source += "out"
              + launch.parameters
              + (!product.k && (form == TritonForm::TiledGemm || packed) ? ": tl.constexpr" : "")
              + (layout ? ", LAYOUT: tl.constexpr" : "")
              + ", BLOCK: tl.constexpr):\n"
                "        simulate_bf16: tl.constexpr = _triton_interpret and out.dtype.element_ty "
                "== tl.bfloat16\n"
              + launch.body;
    source = triton_definition(std::move(source), mode, key);
    if (mode == LaunchMode::Legacy)
        source.insert(0, legacy_imports);
    const std::string args = launch_arguments(inputs, dynamic_epsilon);
    const auto signature = "(args: "
                           + args
                           + (tiles.empty() ? ", block: int, warps: int" : "")
                           + (layout ? ", layout: tuple[_Layout, ...] | None = None" : "")
                           + (preserve_output ? ", out_strides: tuple[int, ...] | None = None" : "")
                           + ")";
    const std::string stages =
        kernel.family == KernelFamily::Gemm
            ? ", num_stages=" + std::to_string(kernel.matrix.pipeline_stages(prefix != nullptr))
            : "";
    const auto invoke = "_kernel_"
                        + key
                        + (dynamic_epsilon ? "[grid](*args[:-1], out" : "[grid](*args, out")
                        + launch.parameters
                        + (layout ? ", layout" : "")
                        + ", BLOCK=block, num_warps=warps"
                        + stages
                        + ", enable_fp_fusion=False)\n";
    if (direct)
        source += "\n_bound_" + key + ": dict = {}\n";
    source += "\n\ndef _launch_" + key + signature + " -> ";
    // Triton 3.6's interpreter converts a dynamic integer into a length-one
    // NumPy array. NumPy 2.4+ requires a scalar for range(). Keep k dynamic
    // in the actual GPU kernel, including its offline compilation signature.
    const std::string setup =
        launch.setup
        + (dynamic_k ? "    if _triton_interpret:\n        k = tl.constexpr(k)\n" : "");
    if (mode == LaunchMode::Legacy || mode == LaunchMode::Dispatched)
        return source + "torch.Tensor:\n" + setup + "    " + invoke + "    return out\n";

    // Capture only dimensions, allocation geometry and the executable. The
    // next call supplies every pointer and any live normalization epsilon.
    if (direct) {
        const auto geometry = launch.geometry
                              + (tiles.empty() ? ", block, warps" : "")
                              + (layout ? ", layout" : "")
                              + (preserve_output ? ", out_strides" : "");
        source += "torch.Tensor:\n" + triton_direct_lookup(key, inputs, geometry);
    } else {
        source += "tuple[torch.Tensor, Callable[[" + args + "], torch.Tensor]]:\n";
    }
    source += setup + "    compiled = " + invoke;
    source += "    run = _triton_runner(compiled, grid[0], args[0].device.index)\n";
    if (direct)
        source += "    if run is None:\n        return out\n";
    else
        source += "    if run is None:\n        return out, lambda values: _launch_"
                  + key
                  + "(values, block, warps"
                  + (layout ? ", layout" : "")
                  + (preserve_output ? ", out_strides" : "")
                  + ")[0]\n";
    source += "\n    def warmed(args: " + args + ") -> torch.Tensor:\n";
    if (dynamic_epsilon)
        source += "        epsilon: float = " + live_epsilon + "\n";
    source += "        out: torch.Tensor = " + launch.allocation + "\n        run(";
    for (std::size_t i = 0; i < inputs; ++i)
        source += "args[" + std::to_string(i) + "], ";
    source +=
        "out" + launch.parameters + (layout ? ", layout" : "") + ", block)\n        return out\n\n";
    if (direct)
        return source + "    _retain(_bound_" + key + ", signature, warmed)\n    return out\n";
    source += "    return out, warmed\n";
    return source;
}
} // namespace

std::string
triton(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix,
    LaunchMode mode
) {
    return generate(kernel, key, form, prefix, mode, false, {}, Addressing({}), false, {}, {});
}

std::string
triton_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form,
    const KernelProgram* prefix,
    bool direct,
    bool strided,
    std::optional<std::size_t> fixed_width,
    std::span<const InputMap> addressing,
    const InputMap& output,
    bool preserve_output,
    FixedProduct product,
    std::span<const LaunchBucket> tiles
) {
    return generate(
        kernel,
        key,
        form,
        prefix,
        direct ? LaunchMode::Direct : LaunchMode::Prepared,
        strided,
        fixed_width,
        Addressing(addressing, output),
        preserve_output,
        product,
        tiles
    );
}

std::string
triton_graph_runtime() {
    return R"PY(
def _triton_runner(compiled: Any, blocks: int, device: int | None) -> Callable[..., None] | None:
    # From Triton 3.3 the compiled launcher receives all arguments, including
    # constexpr slots. Earlier releases pass only non-constexpr arguments.
    if compiled is None or device is None:
        return None
    import triton
    version: list[str] = triton.__version__.split(".")
    if version[0] != "3" or len(version) < 2 or not version[1].isdigit() or int(version[1]) < 3:
        return None
    runner = compiled[blocks, 1, 1]
    if version[:3] != ["3", "6", "0"]:
        return runner

    # Bind the 3.6 NVIDIA launch ABI once. The general runner retains
    # ownership of scratch allocation, profiler metadata and launch hooks.
    launcher = compiled.run
    if (type(launcher).__module__ != "triton.backends.nvidia.driver"
            or type(launcher).__name__ != "CudaLauncher"
            or launcher.global_scratch_size or launcher.profile_scratch_size):
        return runner
    from triton.runtime import driver
    current_stream = driver.active.get_current_stream
    runtime = triton.knobs.runtime
    native = launcher.launch
    function = compiled.function
    metadata = compiled.packed_metadata
    cooperative: bool = launcher.launch_cooperative_grid
    pdl: bool = launcher.launch_pdl

    def launch(*args: Any) -> None:
        # A profiler may attach after warmup. Keep runner alive: it owns
        # the compiled module, while function alone is just a device handle.
        enter = runtime.launch_enter_hook
        leave = runtime.launch_exit_hook
        if ((enter is not None and getattr(enter, "calls", True))
                or (leave is not None and getattr(leave, "calls", True))):
            runner(*args)
            return
        native(blocks, 1, 1, current_stream(device), function, cooperative, pdl,
               None, None, metadata, None, None, None, *args)

    return launch
)PY";
}
} // namespace proofline::kernels::emission
