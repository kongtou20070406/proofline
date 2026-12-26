#pragma once

#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics::detail {

[[nodiscard]] inline std::string
join(std::string_view prefix, std::string_view name) {
    if (prefix.empty())
        return std::string(name);
    if (name.empty())
        return std::string(prefix);
    return std::string(prefix) + (name.front() == '[' ? "" : ".") + std::string(name);
}

// Both a single signature query and the full module index follow the
// method resolution order recorded by the frontend.
template <class Symbols>
[[nodiscard]] const Function*
lookup_method(const Symbols& symbols, std::string_view owner, std::string_view name) {
    if (const Function* own = symbols.function(join(owner, name)))
        return own;
    if (const Model* definition = symbols.model(owner))
        for (const std::string& base : definition->mro)
            if (const Function* inherited = symbols.function(join(base, name)))
                return inherited;
    return nullptr;
}

} // namespace proofline::semantics::detail
