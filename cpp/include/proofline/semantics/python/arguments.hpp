#pragma once

#include "proofline/semantics/operators.hpp"

#include <algorithm>
#include <string_view>
#include <vector>

namespace proofline::semantics::python {

// Evaluation order is already fixed. Apply the same formal-slot permutation
// to semantic IDs on the way in and AST use sites on the way out. Remaining
// keyword options stay at the tail in their original order.
template <typename Operand, typename Name>
[[nodiscard]] bool
bind_tensor_inputs(std::string_view op, std::vector<Operand>& inputs, std::vector<Name>& names) {
    if (names.empty())
        return true;
    if (names.size() > inputs.size())
        return false;
    const std::size_t required = input_prefix(op);
    std::size_t position = inputs.size() - names.size();
    if (position >= required)
        return true;
    const ParameterNames fields = parameter_names(op);
    // Only the required value prefix changes order. Optional and overloaded
    // arguments retain their original occurrence names and evaluation order.
    for (; position < required; ++position) {
        auto it = std::ranges::find(names, fields[position]);
        if (it == names.end() && op == "matmul" && position == 1)
            it = std::ranges::find(names, "mat2");
        if (it == names.end())
            return false;
        const auto start = inputs.begin() + position;
        const auto found = start + (it - names.begin());
        std::rotate(start, found, found + 1);
        names.erase(it);
    }
    return true;
}

} // namespace proofline::semantics::python
