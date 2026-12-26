#pragma once

#include "../kernels/emission_internal.hpp"
#include "../kernels/emit_rotary.hpp"
#include "dispatch_codegen.hpp"

namespace proofline::transformation::deploy::detail {

// Facts about a specific linked workload are sufficient for tile preference,
// but only the invariant projection can erase code for an open input domain.
struct Evidence {
    semantics::RefinedType invariant, workload;
    std::optional<std::int64_t> packed_rows;
};

// Lexical facts come from the logical call, whereas synthetic ports and
// the values between ordered module calls belong to the physical program.
struct PortFacts {
    const semantics::FunctionFacts* summary{};
    const semantics::Computation* computation{};

    PortFacts(const Analysis&, std::string_view symbol);
    [[nodiscard]] Evidence inspect(const graph_fusion::Kernel&, std::size_t port) const;
    [[nodiscard]] Evidence inspect(const graph_fusion::DeviceSite&, std::size_t port) const;
};

struct Tile {
    int block{}, warps{};
    bool dynamic{};

    [[nodiscard]] std::string
    literal() const {
        return std::to_string(block) + ", " + std::to_string(warps);
    }

    [[nodiscard]] std::string
    direct_arguments() const {
        return dynamic ? "" : ", " + literal();
    }
};

// All choices that change the generated kernel ABI live here. A folded
// index map, a live stride descriptor and a contiguous port are distinct.
struct KernelCall {
    const RegionLaunch& launch;
    kernels::KernelProgram program;
    std::vector<Evidence> facts;
    Tile tile;
    std::optional<std::size_t> fixed_width;
    kernels::emission::FixedProduct product;
    std::vector<kernels::emission::InputMap> maps;
    kernels::emission::InputMap output;
    std::optional<kernels::emission::RotaryAxes> rotary;
    std::vector<std::size_t> materialize;
    bool strided{};
    std::string name;
    std::string prepared_rhs;

    KernelCall(const RegionLaunch&, const PortFacts&, const Runtime&);

    [[nodiscard]] const graph_fusion::DeviceSite&
    site() const {
        return *launch.site;
    }

    [[nodiscard]] const std::string&
    x() const {
        return launch.operands.front();
    }

    [[nodiscard]] std::size_t
    count() const {
        return launch.operands.size() - site().kernel.dynamic_epsilon();
    }

    [[nodiscard]] std::size_t
    right() const {
        return count() - 1 - program.bias;
    }

    [[nodiscard]] bool
    raw_transpose() const {
        return program.transpose_b || site().kernel.prepared_weight.has_value();
    }

    [[nodiscard]] bool
    prepares(std::size_t port) const {
        return site().kernel.prepared_weight && port == right();
    }

    [[nodiscard]] bool
    library() const {
        return site().kernel.implementation == graph_fusion::Implementation::LibraryEpilogue;
    }

    [[nodiscard]] std::string
    direct_arguments() const {
        return library() ? "" : tile.direct_arguments();
    }

    [[nodiscard]] bool broadcast() const;
    [[nodiscard]] std::string
    launcher(kernels::Backend, const std::string& key, const Runtime&) const;

    [[nodiscard]] bool
    live_order() const {
        return strided && !site().rotary;
    }
};

[[nodiscard]] std::optional<std::int64_t> width(const semantics::RefinedType&);
// A row can span several trailing axes. The activation has arbitrary
// leading axes; scale and shift have exactly the declared row shape.
enum class ShapeMatch { Proven, Unknown, Incompatible };
[[nodiscard]] ShapeMatch
row_shape(const semantics::RefinedType&, std::span<const std::size_t> normalized, bool affine);
[[nodiscard]] std::optional<std::int64_t>
elements(const semantics::RefinedType&, bool rows = false);

} // namespace proofline::transformation::deploy::detail
