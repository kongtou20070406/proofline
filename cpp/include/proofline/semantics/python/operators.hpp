#pragma once

#include "proofline/semantics/operators.hpp"

#include <string_view>

namespace proofline::semantics::python {

using Operator = OperatorInfo;

// Only resolved torch functions or methods of a potential tensor qualify.
// Other Python calls retain their own symbolic target and an effect boundary.
[[nodiscard]] std::optional<Operator> torch_operator(std::string_view target, bool method);

} // namespace proofline::semantics::python
