#pragma once

#include "proofline/transformation/products.hpp"
#include "proofline/transformation/tensor_ir.hpp"

namespace proofline::transformation::products {

[[nodiscard]] bool always_alternate(const Predicate&);

// Quote a tree that tensor SSA has already studied. The deployment
// portfolio can select another point on the same memory frontier.
[[nodiscard]] Quote
quote(const tensor_ir::Function&, const tensor_ir::Edit&, const machine::Target*);
[[nodiscard]] Quote quote(const machine::Decision&, std::size_t variant, const machine::Target*);

} // namespace proofline::transformation::products
