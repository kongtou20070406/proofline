#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace proofline::transformation::machine {

// Zero means the shape is symbolic, empty or otherwise unsuitable for
// estimating positive work. It does not prevent a shape-polymorphic edit.
[[nodiscard]] inline std::size_t
extent(std::string_view value) {
    if (value.empty())
        return 0;
    std::size_t dim{};
    const auto end = value.data() + value.size();
    const auto [next, ec] = std::from_chars(value.data(), end, dim);
    return next == end && ec == std::errc{} ? dim : 0;
}

// Device launch axes have signed 64-bit extents. A symbolic axis still
// admits a dynamic schedule, never a concrete grid with that extent.
[[nodiscard]] inline std::optional<std::int64_t>
axis_extent(std::string_view value) {
    const std::size_t n = extent(value);
    if (!n || n > std::numeric_limits<std::int64_t>::max())
        return {};
    return static_cast<std::int64_t>(n);
}

} // namespace proofline::transformation::machine
