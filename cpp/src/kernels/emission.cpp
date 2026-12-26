#include "emission_internal.hpp"
#include "kernel_runtime.inc"
#include "opcodes.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace proofline::kernels {
namespace {
enum class Slot { Tensor, Predicate, Scalar, Reserved };

template <class T, std::size_t N>
T
parse_name(std::string_view name, const std::array<std::string_view, N>& names) {
    auto entry = std::ranges::find(names, name);
    if (entry == names.end())
        throw std::invalid_argument("Unsupported kernel expression: " + std::string(name));
    return static_cast<T>(entry - names.begin());
}
} // namespace

// Well-formed regions use straight-line SSA. Restrict slots so an epilogue
// cannot accidentally consume a pointer, a bias or a reduction scale as data.
void
check_program(const KernelProgram& kernel) {
    using enum KernelFamily;
    const auto kind = kernel.family;
    if (!kernel.input_count || (kind == Pointwise && kernel.program.empty()))
        throw std::invalid_argument("A tensor kernel needs inputs and a result");
    if (kind == Gemm && kernel.input_count != 2u + kernel.bias)
        throw std::invalid_argument("GEMM requires two factors and its declared bias");
    if (kind != Gemm && kernel.transpose_b)
        throw std::invalid_argument("Only GEMM can transpose the right factor");
    const bool normalized = kind == RmsNorm || kind == LayerNorm;
    if ((kernel.bias && kind != Gemm && !normalized)
        || (kernel.weight && kind != LayerNorm)
        || kernel.affine_inputs() >= kernel.input_count)
        throw std::invalid_argument("Expected one data input before the affine parameters");
    if (!normalized && !kernel.normalized_shape.empty())
        throw std::invalid_argument("A normalized shape belongs to a normalization kernel");
    if (kernel.width() == 0)
        throw std::invalid_argument("A normalization row requires a positive indexable width");
    if (kernel.epsilon
        && (!normalized
            || !std::isfinite(*kernel.epsilon)
            || *kernel.epsilon < 0
            || *kernel.epsilon > std::numeric_limits<float>::max()))
        throw std::invalid_argument("Expected nonnegative finite normalization epsilon");
    std::vector<Slot> slots(kernel.input_count, Slot::Tensor);
    if (kind == Gemm)
        std::fill(slots.begin() + 1, slots.end(), Slot::Reserved);
    else if (normalized)
        std::fill(slots.end() - kernel.affine_inputs(), slots.end(), Slot::Reserved);

    std::vector<bool> broadcast(kernel.input_count);
    for (const auto index : kernel.broadcast_inputs) {
        if (!index || index >= slots.size() || slots[index] == Slot::Reserved || broadcast[index])
            throw std::invalid_argument("Invalid broadcast operand in tensor kernel");
        broadcast[index] = true;
    }
    for (const Instruction& step : kernel.program) {
        if (step.inputs.size() != operations::signature(step.op).arity)
            throw std::invalid_argument(
                "Wrong operand count at kernel slot " + std::to_string(slots.size())
            );
        if (step.op == Op::Constant) {
            if (!step.literal
                || !std::isfinite(*step.literal)
                || std::abs(*step.literal) > std::numeric_limits<float>::max())
                throw std::invalid_argument("Expected a finite scalar literal");
            slots.push_back(Slot::Scalar);
            continue;
        }
        if (step.literal)
            throw std::invalid_argument("Only a constant can carry a literal");
        bool tensor = false;
        for (std::size_t i = 0; i < step.inputs.size(); ++i) {
            const std::size_t index = step.inputs[i];
            if (index >= slots.size() || slots[index] == Slot::Reserved)
                throw std::invalid_argument(
                    "Invalid operand at kernel slot " + std::to_string(slots.size())
                );
            const bool predicate = step.op == Op::Where && !i;
            if (predicate != (slots[index] == Slot::Predicate))
                throw std::invalid_argument("A comparison is valid only as a where condition");
            tensor |= slots[index] == Slot::Tensor;
        }
        if (!tensor)
            throw std::invalid_argument("Scalar expressions belong to the caller");
        slots.push_back(emission::comparison(step.op) ? Slot::Predicate : Slot::Tensor);
    }
    if (!kernel.program.empty() && slots.back() != Slot::Tensor)
        throw std::invalid_argument("A fused kernel must return a tensor");
}

namespace emission {
namespace {
std::string
tuple_literal(const std::vector<std::int64_t>& values) {
    std::string result = "(";
    for (const auto value : values)
        result += std::to_string(value) + ",";
    return result + ")";
}

std::string
scaled(std::string index, std::int64_t stride, Backend backend) {
    if (stride == 1)
        return index;
    return index + " * " + std::to_string(stride) + (backend == Backend::Cuda ? "LL" : "");
}

std::string
linear_offset(const InputMap& map, std::size_t rank, Backend backend, std::string_view linear) {
    // Consecutive axes whose strides follow the logical radix form one
    // coordinate, even across arbitrary strides on singleton dimensions.
    struct Run {
        std::int64_t extent;
        std::int64_t stride;
    };

    std::vector<Run> runs;
    std::int64_t elements = 1;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto extent = map.shape[i];
        const auto stride = map.strides[i];
        if (extent == 1)
            continue;
        elements *= extent;
        if (!runs.empty() && runs.back().stride == extent * stride) {
            runs.back().extent *= extent;
            runs.back().stride = stride;
        } else {
            runs.push_back({extent, stride});
        }
    }
    const bool cuda = backend == Backend::Cuda;
    std::int64_t inner = elements;
    std::string sum;
    for (const Run& run : runs) {
        inner /= run.extent;
        if (!run.stride)
            continue;
        std::string index(linear);
        if (inner > 1)
            index = "(" + index + (cuda ? " / " : " // ") + std::to_string(inner) + ")";
        if (inner * run.extent < elements)
            index = "(" + index + " % " + std::to_string(run.extent) + ")";
        if (!sum.empty())
            sum += " + ";
        sum += scaled(std::move(index), run.stride, backend);
    }
    // Even a scalar broadcast must produce a vector pointer for Triton's mask.
    return sum.empty() ? (cuda ? "0" : std::string(linear) + " * 0") : sum;
}
} // namespace

Addressing::Addressing(std::span<const InputMap> inputs, const InputMap& result)
    : ports(inputs),
      output(result) {
    // Pointwise operations and row reductions share one output domain.
    // Matrix launch geometry is determined by the two factors instead.
    const InputMap* domain = &output;
    if (output.shape.empty()) {
        const auto mapped =
            std::ranges::find_if(ports, [](const InputMap& port) { return !port.shape.empty(); });
        if (mapped == ports.end())
            return;
        domain = &*mapped;
    } else {
        strides = tuple_literal(output.strides);
    }
    shape = tuple_literal(domain->shape);
    elements = 1;
    for (const auto extent : domain->shape)
        elements *= static_cast<std::size_t>(extent);
    width = static_cast<std::size_t>(domain->shape.back());
}

std::string
Addressing::offset(std::size_t port, Backend backend, std::string_view linear) const {
    const InputMap& map = ports[port];
    return linear_offset(map, map.shape.size(), backend, linear);
}

std::string
Addressing::store_offset(Backend backend, std::string_view linear) const {
    return output.shape.empty() ? std::string(linear)
                                : linear_offset(output, output.shape.size(), backend, linear);
}

std::string
Addressing::matrix(
    std::size_t port,
    Backend backend,
    std::string_view row,
    std::string_view column
) const {
    // The tile already owns both coordinates. Only the leading axes of
    // a batched factor need to be recovered from its flattened row.
    const InputMap& map = ports[port];
    return linear_offset(map, map.shape.size() - 1, backend, row)
           + " + "
           + scaled(std::string(column), map.shape.back() == 1 ? 0 : map.strides.back(), backend);
}

std::string
product_tile(std::span<const LaunchBucket> tiles, const std::string& rows) {
    // Keep the final bucket unconditional: a masked product can cover any
    // remaining row count without looking up an upper sentinel at runtime.
    std::string expression;
    for (std::size_t i = 0; i < tiles.size(); ++i) {
        const auto& [limit, block, warps] = tiles[i];
        expression += "(" + std::to_string(block) + ", " + std::to_string(warps) + ")";
        if (i + 1 < tiles.size())
            expression += " if " + rows + " <= " + std::to_string(limit) + " else ";
    }
    return expression;
}

std::string
cuda_graph_preamble(bool reductions) {
    return std::string(cuda_runtime_source) + cuda_prelude(reductions);
}

std::string
scalar(double value) {
    char text[64];
    const auto converted = std::to_chars(text, text + sizeof(text), value);
    if (converted.ec != std::errc{})
        throw std::invalid_argument("Unrepresentable kernel literal");
    std::string result(text, converted.ptr);
    if (result.find_first_of(".eE") == std::string::npos)
        result += ".0";
    return result;
}

bool
comparison(Op op) {
    return operations::signature(op).predicate;
}
} // namespace emission

Backend
parse_backend(std::string_view name) {
    const auto entry = std::ranges::find(operations::backends, name);
    if (entry != operations::backends.end())
        return static_cast<Backend>(entry - operations::backends.begin());
    throw std::invalid_argument("Unknown target backend: " + std::string(name));
}

Op
parse_opcode(std::string_view name) {
    if (const operations::Signature* item = operations::find(name))
        return item->op;
    throw std::invalid_argument("Unsupported kernel operation: " + std::string(name));
}

std::optional<Op>
scalar_opcode(std::string_view name, std::size_t arity) {
    const operations::Signature* item = operations::find(name);
    if (item && item->arity == arity)
        return item->op;
    return {};
}

KernelFamily
parse_family(std::string_view name) {
    return parse_name<KernelFamily>(name, operations::families);
}

KernelSpec
kernel_spec(
    const KernelProgram& kernel,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics
) {
    check_program(kernel);
    KernelSpec spec{
        std::string(operations::families.at(static_cast<std::size_t>(kernel.family))),
        std::string(operations::backends.at(static_cast<std::size_t>(backend))),
        std::string(dtype),
        std::string(semantics),
        {},
        {},
        kernel.normalized_shape,
        kernel.matrix
    };
    for (const Instruction& step : kernel.program) {
        spec.ops.emplace_back(operations::signature(step.op).name);
        if (step.literal)
            spec.constants.push_back(*step.literal);
    }
    return spec;
}

std::string
kernel_preamble(Backend backend) {
    std::string source(dispatch_runtime_source);
    if (backend == Backend::Cuda)
        source += emission::cuda_graph_preamble(true);
    else
        source += "\n" + emission::triton_graph_imports();
    return source;
}

namespace {

void
validate_key(const std::string& key) {
    constexpr std::string_view identifier =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";
    if (key.empty() || key.find_first_not_of(identifier) != std::string::npos)
        throw std::invalid_argument(
            "Kernel launcher key must contain only ASCII letters, digits or '_'"
        );
}

} // namespace

std::string
emit_launcher(const KernelProgram& program, Backend backend, const std::string& key) {
    check_program(program);
    validate_key(key);
    return backend == Backend::Triton ? emission::triton(program, key)
                                      : emission::cuda(program, key);
}

std::string
emit_tiled_gemm(const KernelProgram& product, const std::string& key, const KernelProgram* prefix) {
    return emit_tiled_gemm(product, key, prefix, false);
}

std::string
emit_tiled_gemm(
    const KernelProgram& product,
    const std::string& key,
    const KernelProgram* prefix,
    bool packed
) {
    check_program(product);
    validate_key(key);
    if (product.family != KernelFamily::Gemm)
        throw std::invalid_argument("Expected a GEMM program");
    if (prefix) {
        check_program(*prefix);
        if (prefix->family != KernelFamily::Pointwise || !prefix->broadcast_inputs.empty())
            throw std::invalid_argument("A GEMM prelude requires an equal-shape pointwise program");
    }
    if (packed && (!prefix || prefix->input_count < 2))
        throw std::invalid_argument("A packed GEMM requires multiple prelude inputs");
    const auto form = packed ? emission::TritonForm::PackedGemm : emission::TritonForm::TiledGemm;
    return emission::triton(product, key, form, prefix);
}

std::string
emit_autograd_launcher(const KernelProgram& program, const std::string& key, bool dynamic_epsilon) {
    check_program(program);
    validate_key(key);
    if (!supports_autograd(program))
        throw std::invalid_argument("Kernel program does not support fused Triton autograd");
    return emission::triton_autograd(program, key, dynamic_epsilon, emission::LaunchMode::Legacy);
}

std::string
emit_dynamic_norm(const KernelProgram& kernel, const std::string& key) {
    check_program(kernel);
    validate_key(key);
    if ((kernel.family != KernelFamily::RmsNorm && kernel.family != KernelFamily::LayerNorm)
        || kernel.epsilon)
        throw std::invalid_argument("Dynamic normalization expects a runtime epsilon");
    return emission::triton(kernel, key, emission::TritonForm::DynamicNorm);
}

KernelArtifact
emit_binding(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key,
    const std::string& launcher_key
) {
    check_program(program);
    Guard guard = plan_kernel(program, backend, dtype, semantics, {});
    if (!guard.supported)
        return {std::move(guard), {}};
    if (!domain.masked_tails && domain.shapes.empty())
        throw std::invalid_argument("A launch domain requires shapes or a dynamic template");
    validate_key(key);
    validate_key(launcher_key);
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    const auto write_shape = [&](const LaunchShape& shape) {
        stream << "(";
        for (auto extent : shape)
            stream << extent << ",";
        stream << ")";
    };
    stream
        << "dispatch_"
        << key
        << " = _Dispatch(\n    '"
        << key
        << "', _launch_"
        << launcher_key
        << ", backend='"
        << operations::backends.at(static_cast<std::size_t>(backend))
        << "', mode='"
        << (domain.admission == Admission::OnDemand ? "jit"
            : domain.admission == Admission::Fixed  ? "aot"
                                                    : "hybrid")
        << "', family='"
        << operations::families.at(static_cast<std::size_t>(program.family))
        << "',\n"
        << "    input_count="
        << program.input_count
        << ", broadcast=(";
    for (const auto input : program.broadcast_inputs)
        stream << input << ",";
    stream << "),\n";
    if (program.weight)
        stream << "    weight=True,\n";
    if (!program.normalized_shape.empty()) {
        stream << "    normalized_shape=(";
        for (const std::size_t axis : program.normalized_shape)
            stream << axis << ",";
        stream << "),\n";
    }
    stream
        << "    transpose_b="
        << (program.transpose_b ? "True" : "False")
        << ", bias="
        << (program.bias ? "True" : "False")
        << ", dtype=torch."
        << (dtype == "bf16"   ? "bfloat16"
            : dtype == "fp16" ? "float16"
                              : "float32")
        << ", min_sm="
        << guard.min_sm
        << ",\n"
        << "    max_width="
        << guard.max_width
        << ", max_elements="
        << Guard::max_elements
        << ",\n    static={";
    bool first = true;
    for (const auto& shape : domain.shapes) {
        Guard exact = plan_kernel(program, backend, dtype, semantics, shape);
        if (!exact.supported)
            return {std::move(exact), {}};
        if (!first)
            stream << ", ";
        else
            guard = exact;
        first = false;
        write_shape(shape);
        stream << ": (" << exact.block << ", " << exact.warps << ")";
    }
    stream << "},\n    buckets=(";
    if (domain.masked_tails) {
        for (const auto& [limit, block, warps] : guard.buckets)
            stream << "(" << limit << "," << block << "," << warps << "),";
    }
    stream << "), excluded=(";
    for (const auto& shape : domain.excluded) {
        write_shape(shape);
        stream << ",";
    }
    stream
        << "), hot_threshold="
        << domain.hot_threshold
        << ", capacity="
        << domain.capacity;
    if (domain.autograd)
        stream << ", autograd=True";
    stream << ",\n)\n";
    return {std::move(guard), stream.str()};
}

KernelArtifact
emit_site(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const LaunchDomain& domain,
    const std::string& key
) {
    if (domain.autograd && (backend != Backend::Triton || !supports_autograd(program))) {
        Guard declined{};
        declined.reason = "training mode requires a differentiable Triton kernel";
        return {std::move(declined), {}};
    }
    KernelArtifact site = emit_binding(program, backend, dtype, semantics, domain, key, key);
    if (site.guard.supported) {
        const std::string launcher =
            domain.autograd
                ? emission::triton_autograd(
                      program,
                      key,
                      false,
                      emission::LaunchMode::Dispatched
                  )
            : backend == Backend::Triton
                ? emission::triton(
                      program,
                      key,
                      emission::TritonForm::Standard,
                      nullptr,
                      emission::LaunchMode::Dispatched
                  )
                : emission::cuda(program, key);
        site.source = launcher + "\n\n" + site.source;
    }
    return site;
}

KernelArtifact
emit_kernel(
    const KernelProgram& program,
    Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    std::span<const std::int64_t> shape
) {
    LaunchDomain domain;
    domain.masked_tails = shape.empty();
    if (!shape.empty())
        domain.shapes.emplace_back(shape.begin(), shape.end());
    KernelArtifact site = emit_site(program, backend, dtype, semantics, domain, "region");
    if (site.guard.supported)
        site.source = kernel_preamble(backend) + "\n\n" + site.source + "\nrun = dispatch_region\n";
    return site;
}
} // namespace proofline::kernels
