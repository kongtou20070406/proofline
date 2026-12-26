#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <proofline/resources/profile.hpp>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace proofline::kernels {

// Inclusive extent, elements per block (M tile for GEMM), warps.
// Extent is numel for pointwise, row width for reductions and M for GEMM.
using LaunchBucket = std::tuple<std::int64_t, int, int>;

// Each transposed FP32 tile adds one full bank cycle spread across its
// rows. Pricing uses the dense orientation before physical maps are bound.
inline constexpr std::size_t cuda_gemm_bank_words = 32;

[[nodiscard]] constexpr std::size_t
cuda_gemm_shared_bytes(std::size_t block, bool transpose_b, bool transpose_a = false) {
    return sizeof(float) * (2 * block * block + cuda_gemm_bank_words * (transpose_a + transpose_b));
}

// For generated matrix schedules the reduction panel and register tile
// serve different resources. Standalone launches keep a square output
// tile and a bounded reduction panel, even with no known weight shape.
struct MatrixSchedule {
    std::size_t columns{}, depth{}, stages{};
    std::vector<LaunchBucket> buckets{};

    [[nodiscard]] static MatrixSchedule triton(
        std::size_t rows,
        std::size_t columns,
        std::string_view dtype,
        bool transpose_b,
        bool prelude
    );

    [[nodiscard]] static constexpr std::size_t
    triton_panel(std::size_t rows, std::string_view dtype, bool transpose_b, bool prelude) {
        return (rows && rows <= 16) || (dtype == "fp32" && (transpose_b || prelude)) ? 16 : 32;
    }

    // A producer can read several panels per dot. Without pipelining
    // these feed the dot directly instead of occupying additional stages.
    [[nodiscard]] constexpr std::size_t
    pipeline_stages(bool prelude) const {
        return stages ? stages : (prelude ? 1 : 3);
    }

    [[nodiscard]] std::size_t
    tile_n(std::size_t rows) const {
        return columns ? columns : rows;
    }

    [[nodiscard]] std::size_t
    tile_k(std::size_t rows) const {
        return depth ? depth : rows;
    }
};

// A projection of the expression IR: the frontend establishes operand typing,
// aliases and effects. The target checks opcode coverage and numerical policy.
struct KernelSpec {
    std::string family, backend, dtype, semantics;
    std::vector<std::string> ops;
    std::vector<double> constants{};
    std::vector<std::size_t> normalized_shape{};
    MatrixSchedule matrix{};
};

// Empty means the last dimension of the live input. A specified suffix
// is one logical row even when it spans several trailing tensor axes.
[[nodiscard]] std::optional<std::size_t>
normalized_width(std::span<const std::size_t> normalized_shape);

struct Guard {
    bool supported{};
    std::string reason;
    int max_width{}; // zero denotes no row-width constraint
    int block{}, warps{};
    int min_sm{};
    // Reserve room for masked tails up to the widest tile before the
    // signed 32-bit pointer offset limit.
    static constexpr std::int64_t max_elements = (std::int64_t{1} << 31) - 8192;
    std::vector<LaunchBucket> buckets;
};

// Empty shape requests a dispatch table. For a known nonempty shape the
// selected launch and the bucket lookup for that shape always agree.
[[nodiscard]] Guard plan_kernel(const KernelSpec& spec, std::span<const std::int64_t> shape);

// The FX backend uses a two-pass reduction when a row exceeds its tile.
// Unlike the specialized one-pass backend it supports rows wider than 8192.
[[nodiscard]] std::pair<int, int> fx_pointwise_launch(std::int64_t elements);
[[nodiscard]] std::pair<int, int> fx_reduction_launch(std::int64_t width);

// Only known target limitations exclude a version. Unknown ISA details
// stay in the generated device guard and are checked at execution time.
[[nodiscard]] std::string target_restriction(const resources::ResourceProfile&, const Guard&);

class GemmPlanner;

struct FxGemmLaunch {
    std::int64_t m, n, k, warps, stages;
};

// The FX emitter flattens leading axes into M and owns the grid layout.
// A missing planner represents an unavailable schedule for this target.
[[nodiscard]] FxGemmLaunch fx_gemm_launch(
    const GemmPlanner* planner,
    std::int64_t m,
    std::int64_t n,
    std::int64_t k,
    std::int64_t max_registers,
    FxGemmLaunch defaults,
    bool fp8_epilogue
);

} // namespace proofline::kernels
