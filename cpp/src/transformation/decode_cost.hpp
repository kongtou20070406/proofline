#pragma once

#include "proofline/transformation/decode.hpp"

namespace proofline::transformation::deploy::decoding {

// Both arms cover the same generate request, including the initial prompt.
// The key and value lanes address [B,T,G,D] before any head replication.
struct CostPair {
    machine::Cost original, cached;
    std::optional<machine::Cost> graph;
    bool calibrated_graph{};
};

[[nodiscard]] std::optional<CostPair> price(const Analysis&, const Request&);

} // namespace proofline::transformation::deploy::decoding
