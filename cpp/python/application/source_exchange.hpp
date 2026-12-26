#pragma once

#include "application/source_locations.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <unordered_map>

namespace proofline::bindings::source {

namespace py = pybind11;

// The keys of a report are literals, repeated across thousands of rows.
// Share only these immutable strings. Their owning dictionary lasts for
// one conversion, including nested conversions on the same thread.
class ReportKeys {
public:
    ReportKeys()
        : previous_(current_) {
        current_ = this;
    }

    ~ReportKeys() {
        current_ = previous_;
    }

    ReportKeys(const ReportKeys&) = delete;
    ReportKeys& operator=(const ReportKeys&) = delete;

    [[nodiscard]] static int
    insert(py::dict& row, const py::arg_v& field) {
        if (!current_)
            return PyDict_SetItemString(row.ptr(), field.name, field.value.ptr());
        const auto key = current_->keys_.try_emplace(field.name, field.name).first;
        return PyDict_SetItem(row.ptr(), key->second.ptr(), field.value.ptr());
    }

private:
    inline static thread_local ReportKeys* current_{};
    ReportKeys* previous_;
    std::unordered_map<const char*, py::str> keys_;
};

template <class... Fields>
[[nodiscard]] py::dict
record(const Fields&... fields) {
    py::dict result;
    const auto put = [&](const py::arg_v& field) {
        if (!field.value)
            throw py::cast_error(field.name);
        if (ReportKeys::insert(result, field) < 0)
            throw py::error_already_set();
    };
    (put(fields), ...);
    return result;
}

[[nodiscard]] const char* spelling(semantics::Effect);
[[nodiscard]] std::string type_label(std::string_view text);
[[nodiscard]] std::string type_label(py::handle value);
py::dict value_type(const semantics::ValueType&);
semantics::ValueType read_type(py::handle);
py::dict block(const semantics::Block&, const Locations&);
py::dict term(const semantics::Term&, const Locations&);
py::dict program(const semantics::Program&, const Locations&);
semantics::Program read_program(py::dict);
semantics::Program read_spec(py::dict);
semantics::Program read_trace(py::object);

} // namespace proofline::bindings::source
