#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::detail {

// An independently proven private singleton can use an allocation-free
// view. All other gathers preserve advanced-index layout and ownership.
[[nodiscard]] bool bind_indices(
    const Context&,
    const semantics::Function&,
    const semantics::Term& item,
    Alternative&,
    std::optional<int> private_axis = {}
);

} // namespace proofline::transformation::deploy::detail
