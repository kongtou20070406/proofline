#pragma once

#include <cstddef>
#include <limits>

namespace proofline::semantics {

// Half-open byte offsets in the UTF-8 snapshot, never visual columns. A
// synthetic operation can have no source (e.g. a model specification).
struct SourceSpan {
    std::size_t file = std::numeric_limits<std::size_t>::max();
    std::size_t begin{}, end{};

    [[nodiscard]] bool
    known() const noexcept {
        return file != std::numeric_limits<std::size_t>::max();
    }

    bool operator==(const SourceSpan&) const = default;
};

struct SourceSpanHash {
    std::size_t
    operator()(SourceSpan key) const noexcept {
        return (key.file * 65537 + key.begin) * 131 + key.end;
    }
};

} // namespace proofline::semantics
