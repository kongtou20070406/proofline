#pragma once

#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"

namespace proofline::semantics {

// A bound method already has its receiver. Static methods and free
// functions instead receive every declared argument from the call.
[[nodiscard]] inline std::span<const std::string>
parameters(const Function& function) {
    std::span<const std::string> names(function.parameters);
    const bool is_static =
        !function.terms.empty() && function.terms.front().attributes.contains("static");
    if (!is_static && !function.owner.empty() && !names.empty())
        return names.subspan(1);
    return names;
}

// Keep operands in evaluation order. Both linked tensor facts and
// storage identities use the same formal-to-occurrence projection.
// User-declared names are exact: e.g. axis and dim can be different
// parameters of a helper even though operators accept them as aliases.
[[nodiscard]] std::optional<std::size_t>
argument_slot(const Term& call, std::size_t position, std::string_view formal);

// Both generation and replay may call a method with just its first data
// argument. Exclude only arms that require an omitted None-default operand.
[[nodiscard]] inline bool
requires_extra_argument(const Function& fn, const Term& op) {
    const auto names = parameters(fn);
    if (names.size() < 2)
        return false;
    for (Id id = op.block; id; id = fn.blocks.at(id).parent) {
        const auto& block = fn.blocks.at(id);
        if (!block.condition)
            continue;
        const Term* test = selection::find(fn, *block.condition);
        if (!test
            || test->inputs.size() != 2
            || !(
                (block.kind == "then" && test->op == "is_not")
                || (block.kind == "else" && test->op == "is")
            ))
            continue;
        const Term* arg = selection::find(fn, test->inputs.front());
        const Term* sentinel = selection::find(fn, test->inputs.back());
        if (!arg || !sentinel)
            continue;
        if (sentinel->op == "argument")
            std::swap(sentinel, arg);
        if (arg->op == "argument"
            && option(*arg, "default") == "None"
            && std::ranges::contains(names.subspan(1), option(*arg, "name"))
            && none(*sentinel))
            return true;
    }
    return false;
}

} // namespace proofline::semantics
