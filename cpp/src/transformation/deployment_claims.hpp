#pragma once

#include "deployment_portfolio.hpp"

namespace proofline::transformation::deploy::detail {

// Indices address whole families. Several physical implementations of
// one family own the same semantic boundary, even with different edits.
using Exclusions = std::vector<std::pair<Index, Index>>;

[[nodiscard]] Exclusions semantic_exclusions(
    const Analysis&,
    const Families&,
    const CoverageIndex&,
    std::vector<Selection>&,
    std::vector<Offer>&
);

} // namespace proofline::transformation::deploy::detail
