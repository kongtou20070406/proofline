#pragma once

#include "proofline/semantics/semantic_program.hpp"
#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::deploy {
struct Analysis;
}

namespace proofline::transformation::deploy::tail {

struct BoundCall;

struct AttentionCost {
    machine::Cost cost;    // Workspace excludes the Q/K/V boundary and the output edge.
    double output_bytes{}; // Backing allocation, even for a slice of the full result.
    bool approximate{};    // A dimension or option was estimated across an opaque operation.
    std::size_t query_length{}, value_width{};
    double heads{}; // Includes all broadcast batch axes.
};

// Shared by source demand, native attention alternatives and library
// contractions. The query domain can shrink while all K/V rows remain live.
[[nodiscard]] std::optional<AttentionCost> price_sdpa(
    const machine::Target&,
    const semantics::ValueType& query,
    const semantics::ValueType& key,
    const semantics::ValueType& value,
    const semantics::ValueType& output,
    const semantics::ValueType* mask = nullptr,
    std::optional<bool> causal = false,
    std::optional<bool> dropout = false,
    std::size_t rows = 0,
    std::optional<bool> grouped = false
);

[[nodiscard]] std::optional<AttentionCost>
price_sdpa(const Analysis&, const BoundCall&, const semantics::Term& call, std::size_t rows);

// Internal Q/K/V allocations from full-prefix layers that must run even
// if the final attention call only consumes a suffix.
[[nodiscard]] double prefix_workspace(const Analysis&);

} // namespace proofline::transformation::deploy::tail
