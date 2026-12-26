#pragma once

#include "proofline/semantics/placement.hpp"
#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics {

namespace detail {
inline bool
type_identifier(std::string_view value) {
    constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_";
    if (value.empty() || !letters.contains(value.front()))
        return false;
    for (const char c : value)
        if (!letters.contains(c) && (c < '0' || c > '9'))
            return false;
    return true;
}
} // namespace detail

// A literal can name a device or dtype introduced by another installation.
// Bare identifiers in an old image can also be symbolic constructor inputs;
// only recognize concrete bindings there. Return views into stable input.
[[nodiscard]] inline std::string_view
literal_device(std::string_view device, bool resolved = true) {
    const std::size_t colon = device.find(':');
    if (!detail::type_identifier(device.substr(0, colon))
        || device == "None"
        || placement(device) == Placement::Unspecified)
        return {};
    if (colon != device.npos) {
        const std::string_view ordinal = device.substr(colon + 1);
        if (ordinal.empty() || ordinal.find_first_not_of("0123456789") != ordinal.npos)
            return {};
    }
    return resolved || device_hint(device) != Placement::Unspecified ? device : std::string_view{};
}

[[nodiscard]] inline std::string_view
literal_dtype(std::string_view dtype, bool resolved = true) {
    const std::string_view canonical = element_name(dtype);
    if (!detail::type_identifier(canonical) || canonical == "None")
        return {};
    if (resolved || dtype != canonical || canonical == "bool")
        return canonical;
    // Workload bindings can carry normalized labels such as bf16 or
    // int64. A symbolic name like fp32_override remains an expression.
    const std::size_t width = canonical.find_first_of("0123456789");
    if (width == canonical.npos
        || canonical.find_first_not_of("0123456789", width) != canonical.npos)
        return {};
    for (const std::string_view prefix :
         {"fp", "bf", "int", "uint", "complex", "float", "qint", "quint"})
        if (canonical.substr(0, width) == prefix)
            return canonical;
    return {};
}

} // namespace proofline::semantics
