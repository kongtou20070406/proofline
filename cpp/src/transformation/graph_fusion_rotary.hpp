#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::graph_fusion {

class Source;

[[nodiscard]] std::optional<deploy::Family> bind_rotary(
    const deploy::Context&,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    const Choice& choice,
    const Source& source
);

} // namespace proofline::transformation::graph_fusion
