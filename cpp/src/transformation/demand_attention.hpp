#pragma once

#include "demand_rows.hpp"

namespace proofline::transformation::deploy::tail {

// Narrow a suffix demand on the penultimate output axis of a self-attention
// graph. A zero rank indexes relative to the end of the shape. Pass an
// optional Flow to record the uses that implement this particular demand.
[[nodiscard]] std::optional<Id> attention(
    const Analysis& context,
    const semantics::Function& function,
    const Uses& uses,
    const semantics::Term& root,
    std::size_t rank,
    Flow* flow = nullptr
);

} // namespace proofline::transformation::deploy::tail
