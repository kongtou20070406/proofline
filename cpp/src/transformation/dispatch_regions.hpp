#pragma once

#include "graph_fusion_runtime.hpp"

namespace proofline::transformation::deploy::detail {
// A domain excluded by source predicates cannot compete for an interval
// or suppress an otherwise useful library implementation.
void specialize(const Context&, Families&);
// An uninterrupted run inside a container has one observed output. The
// caller keeps its original invocation and intervening host work in scope.
using SequenceSites = std::span<const std::shared_ptr<const graph_fusion::DeviceSite>>;
[[nodiscard]] std::string sequence_expression(SequenceSites);
[[nodiscard]] std::string sequence_call(
    const Context&,
    const std::string& symbol,
    SequenceSites sites,
    Alternative& owner,
    Plan&
);
// Link only installed calls, after scheduling and source reachability.
void route(const Context&, Families&, Plan&);
} // namespace proofline::transformation::deploy::detail
