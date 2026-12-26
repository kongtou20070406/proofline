#pragma once

#include "proofline/transformation/deployment_choices.hpp"

namespace proofline::transformation::deploy::detail {

using Index = std::size_t;
using Indices = std::vector<Index>;

// For each cut, the original computations it fully implements (including
// itself). Selection and workspace accounting must agree on containment.
class CoverageIndex {
public:
    explicit CoverageIndex(const Families&);

    [[nodiscard]] const Indices&
    covered(Index family) const {
        return covered_[family];
    }

    [[nodiscard]] bool covers(Index outer, Index inner) const;

private:
    std::vector<Indices> covered_;
};

struct Offer {
    Index family;
    Index variant;
    double gain;
    Indices conflicts;
    bool interval{};
    const SlotRange* slots{}; // Borrowed from the immutable alternative being ranked.
};

struct Portfolio {
    Indices members;
    Storage storage;
};

// A region may rewrite many nonadjacent intervals. A conflict excludes the
// entire implementation, not just the individual edit that discovered it.
[[nodiscard]] Portfolio portfolio(
    const Analysis&,
    const Families&,
    const CoverageIndex&,
    const std::vector<Offer>&,
    std::vector<Selection>&
);

} // namespace proofline::transformation::deploy::detail
