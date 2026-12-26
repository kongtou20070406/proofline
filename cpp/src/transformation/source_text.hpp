#pragma once

#include <span>
#include <string>
#include <string_view>

namespace proofline::transformation::deploy::syntax {

// Expand only the holes in the template. Appending slices in order avoids
// shifting the remaining module for every reference to a helper.
template <std::size_t N>
[[nodiscard]] std::string
expand(std::string_view code, const char (&token)[N], std::string_view value) {
    static_assert(N > 1);
    const std::string_view marker(token, N - 1);
    std::string result;
    result.reserve(code.size());
    while (true) {
        const auto at = code.find(marker);
        result += code.substr(0, at);
        if (at == code.npos)
            return result;
        result += value;
        code.remove_prefix(at + marker.size());
    }
}

[[nodiscard]] inline std::string
prefixed(std::string_view code, std::string_view prefix) {
    return expand(code, "@P@", prefix);
}

[[nodiscard]] inline std::string
join(std::span<const std::string> expressions, std::string_view separator = ", ") {
    std::string result;
    for (const auto& expression : expressions) {
        if (!result.empty())
            result += separator;
        result += expression;
    }
    return result;
}

} // namespace proofline::transformation::deploy::syntax
