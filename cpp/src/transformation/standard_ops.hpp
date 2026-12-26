#pragma once

#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::graph_fusion {
struct Binding;
}

namespace proofline::transformation::deploy {

[[nodiscard]] std::optional<Family> bind_standard(
    const graph_fusion::Binding&,
    const graph_fusion::Choice&,
    bool include_library,
    bool emit_device
);

[[nodiscard]] bool bind_linear(
    const graph_fusion::Binding&,
    const graph_fusion::Candidate&,
    semantics::SourceSpan anchor,
    const std::optional<Product>& product,
    Alternative& result
);

} // namespace proofline::transformation::deploy
