#pragma once

#include "proofline/transformation/deployment.hpp"
#include "proofline/transformation/train_memory.hpp"

#include <functional>

namespace proofline::transformation::train_memory {

// Keep source ownership separate from the activation lifetime problem.
// Both a symbolic loop and an explicit graph can realize the same schedule.
struct Region {
    semantics::SourceSpan anchor;
    std::function<bool(const Schedule&, deploy::Alternative&)> render;
};

[[nodiscard]] std::optional<Region>
explicit_region(const deploy::Context&, const semantics::Function&, const Cut&);

} // namespace proofline::transformation::train_memory
