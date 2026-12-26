#pragma once

#include "proofline/semantics/source_map.hpp"

#include <pybind11/pybind11.h>

#include <unordered_map>

namespace proofline::bindings::source {
namespace py = pybind11;

// Indices, source SSA, expanded operations and placements can all refer
// to one original range. Resolve the file coordinates once per document.
class Locations {
public:
    explicit Locations(const std::vector<semantics::SourceMap>& files)
        : files_(files) {}

    [[nodiscard]] py::object operator()(semantics::SourceSpan) const;

private:
    const std::vector<semantics::SourceMap>& files_;
    mutable std::unordered_map<semantics::SourceSpan, py::dict, semantics::SourceSpanHash> rows_;
};
} // namespace proofline::bindings::source
