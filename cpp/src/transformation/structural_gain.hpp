#pragma once

#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::machine {

// Joint comparisons use the same units across library calls, generated
// kernels, and their compositions. A known physical quote includes copies
// and library prefixes which may not appear in the logical operation count.
[[nodiscard]] inline double
structural_gain(
    double reference_launches,
    double candidate_launches,
    const std::optional<Cost>& reference = {},
    const std::optional<Cost>& candidate = {}
) {
    if (reference && reference->launches)
        reference_launches = static_cast<double>(reference->launches);
    if (candidate && candidate->launches)
        candidate_launches = static_cast<double>(candidate->launches);
    const double launches = reference_launches - candidate_launches;
    if (!reference || !candidate || !(reference->bytes > 0.) || !(candidate->bytes > 0.))
        return launches;
    // At most half a launch either way, so traffic breaks structural
    // ties while preserving the order of different launch counts.
    const double before = reference->bytes;
    const double after = candidate->bytes;
    return launches + 0.5 * (before - after) / (before + after);
}

} // namespace proofline::transformation::machine
