#pragma once

#include <proofline/kernels/emission.hpp>

namespace proofline::kernels::emission {
enum class TritonForm { Standard, TiledGemm, PackedGemm, DynamicNorm };
enum class LaunchMode { Legacy, Dispatched, Direct, Prepared };

// K is the logical reduction width of one panel, not the packed row pitch.
struct FixedProduct {
    std::optional<std::size_t> k, n;
};

// Logical output axes, with each input's element strides aligned to them.
// GEMM uses each operand's own axes, before any transpose in the product.
// The live pointer includes the storage offset. A zero stride broadcasts
// that axis; an empty shape retains the port's ordinary indexing rule.
struct InputMap {
    std::vector<std::int64_t> shape, strides;
};

struct Addressing {
    std::span<const InputMap> ports;
    InputMap output;
    std::string shape;
    std::string strides;
    std::size_t elements{};
    std::size_t width{};

    explicit Addressing(std::span<const InputMap> inputs, const InputMap& result = {});

    [[nodiscard]] bool
    mapped(std::size_t port) const {
        return port < ports.size() && !ports[port].shape.empty();
    }

    // A row can span several trailing axes. The map's innermost axis
    // supplies a default only when neither the op nor a site fixes the row.
    [[nodiscard]] std::optional<std::size_t>
    row_width(const KernelProgram& kernel, std::optional<std::size_t> specialized) const {
        if (const std::optional<std::size_t> suffix = kernel.width())
            return suffix;
        if (specialized || !width)
            return specialized;
        return width;
    }

    [[nodiscard]] std::string
    offset(std::size_t port, Backend backend, std::string_view linear) const;
    [[nodiscard]] std::string store_offset(Backend backend, std::string_view linear) const;
    [[nodiscard]] std::string
    matrix(std::size_t port, Backend backend, std::string_view row, std::string_view column) const;
};

[[nodiscard]] std::string scalar(double value);
[[nodiscard]] bool comparison(Op op);

// A row launch can carry one live scalar after its tensor slots. Keep
// the cold launcher and the cached callable on the same portable ABI.
[[nodiscard]] inline std::string
launch_arguments(std::size_t tensors, bool scalar) {
    if (!scalar)
        return "tuple[torch.Tensor, ...]";
    std::string result = "tuple[";
    for (std::size_t i = 0; i < tensors; ++i)
        result += "torch.Tensor, ";
    return result + "float]";
}

[[nodiscard]] std::string triton(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr,
    LaunchMode mode = LaunchMode::Legacy
);
[[nodiscard]] std::string triton_autograd(
    const KernelProgram& kernel,
    const std::string& key,
    bool dynamic_epsilon = false,
    LaunchMode mode = LaunchMode::Legacy,
    std::optional<std::size_t> fixed_width = {}
);
[[nodiscard]] std::string cuda(const KernelProgram& kernel, const std::string& key);
[[nodiscard]] std::string cuda_prelude(bool reductions = true);
// Direct graph sites return the result. A specializing region uses the
// first result and retains the bound executable for subsequent inputs.
// A fixed output map describes a compact permutation of the logical domain.
// For dynamic Triton pointwise output order, preserve_output adds a final
// layout entry for the store and an out_strides tuple for host allocation.
[[nodiscard]] std::string triton_graph_imports(bool direct = false);
// The interpreter stores BF16 in uint16 arrays and truncates ordinary
// casts. Keep conversion points explicit, including in multi-output code.
enum class TritonCast { Load, Round, Store };
[[nodiscard]] std::string
triton_cast(const std::string& value, TritonCast cast, std::string_view output = "out");
[[nodiscard]] std::string
product_tile(std::span<const LaunchBucket> tiles, const std::string& rows);
[[nodiscard]] std::string
triton_definition(std::string code, LaunchMode mode, const std::string& key);
[[nodiscard]] std::string triton_graph_runtime();
// A direct site has one implementation. Its grid still depends on the
// live shape, and Triton specializes pointer types and alignment.
[[nodiscard]] std::string
triton_direct_lookup(const std::string& key, std::size_t inputs, const std::string& geometry);
[[nodiscard]] std::string triton_offset(const std::string& index, const std::string& indent);
[[nodiscard]] std::string triton_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    TritonForm form = TritonForm::Standard,
    const KernelProgram* prefix = nullptr,
    bool direct = false,
    bool strided = true,
    std::optional<std::size_t> fixed_width = {},
    std::span<const InputMap> addressing = {},
    const InputMap& output = {},
    bool preserve_output = false,
    FixedProduct product = {},
    std::span<const LaunchBucket> tiles = {}
);
[[nodiscard]] std::string cuda_graph_preamble(bool reductions = false);
[[nodiscard]] std::string cuda_graph_reduction();
[[nodiscard]] std::string cuda_graph_runtime();
[[nodiscard]] std::string cuda_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    bool direct = false,
    std::optional<std::size_t> fixed_width = {},
    std::span<const InputMap> addressing = {},
    const InputMap& output = {},
    FixedProduct product = {},
    bool dynamic_epsilon = false
);
} // namespace proofline::kernels::emission
