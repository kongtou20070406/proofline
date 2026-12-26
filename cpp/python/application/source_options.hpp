#pragma once

#include "application/source_report.hpp"

namespace proofline::bindings::source {

// Keep Python objects at the adapter. The whole request, including the
// measurement table, can cross the GIL release as ordinary native values.
struct Options {
    app::Request request;
    std::string stage;
    bool text{}, diagnostics{}, library{};
    std::filesystem::path emit_source, emit_patch, project_root, root, output;

    explicit Options(const py::dict& args, const app::Image* image = nullptr);
};

} // namespace proofline::bindings::source
