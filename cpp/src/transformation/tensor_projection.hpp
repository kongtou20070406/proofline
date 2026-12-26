#pragma once

#include "proofline/transformation/tensor_ir.hpp"

namespace proofline::transformation::tensor_ir::detail {

[[nodiscard]] bool product_types(
    const semantics::ValueType& left,
    const semantics::ValueType& right,
    const semantics::ValueType& output
);
[[nodiscard]] bool leaf(const semantics::Function& function);
[[nodiscard]] bool direct(const semantics::Term& call);

// Inlining needs both logical effects and computational launches before
// choosing a body. Multi-function pattern matching sees the chosen bodies.
[[nodiscard]] Function lower(
    const semantics::Function& function,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
);
void project(const semantics::Modules&, const semantics::Function&, Function&);

} // namespace proofline::transformation::tensor_ir::detail
