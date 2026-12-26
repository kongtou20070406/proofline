#pragma once

#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::machine {

// Keep target-specific tile eligibility and allocation outside the cubic
// matrix-chain search. The symbolic source dispatcher consumes the same rows.
struct Tile {
    double m, n, k, efficiency, scratch, resident, occupancy, stages;
};

struct Tiles {
    std::vector<Tile> short_k, long_k;
    double depth{}, cache_capacity{}, cache_rate{}, bandwidth_floor{};
    std::vector<std::size_t> splits;
    double split_depth{}, split_output{}, panel_rows{}, max_split_waves{}, workspace_limit{};
};

[[nodiscard]] Tiles tiles(const Target& target);

[[nodiscard]] Cost gemm(
    const Target& target,
    const Tiles& candidates,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch = 1
);

// Price the single emitted kernel, including its fixed K panel and warp
// count. A library may choose a second reduction kernel; this variant cannot.
[[nodiscard]] Cost tiled_gemm(
    const Target& target,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t block,
    std::size_t warps,
    std::size_t max_stages,
    bool scalar_alu,
    std::size_t columns = 0,
    std::size_t depth = 0,
    std::size_t shared_bytes = 0
);

} // namespace proofline::transformation::machine
