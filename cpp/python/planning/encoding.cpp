#include "proofline/planning/encoding.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_encoding(py::module_& m) {
    using namespace proofline::planning::deployment;
    py::class_<Encoding>(m, "Encoding")
        .def(
            py::init<
                std::string,
                std::string,
                std::string,
                bool,
                double,
                double,
                double,
                double,
                bool,
                Count,
                bool,
                bool,
                std::string,
                std::string
            >(),
            py::arg("format"),
            py::arg("cache_format"),
            py::arg("capability"),
            py::arg("weight_only"),
            py::arg("activation_bytes"),
            py::arg("group_metadata_bytes"),
            py::arg("sparse_metadata_bytes"),
            py::arg("unpack_cost"),
            py::arg("sparse_capable"),
            py::arg("group_size"),
            py::arg("sparse"),
            py::arg("explicit_cache"),
            py::arg("head_format"),
            py::arg("embed_format") = ""
        )
        .def("weight_bytes", &Encoding::weight_bytes)
        .def("effective_cache", &Encoding::effective_cache)
        .def("software", &Encoding::software)
        .def("tensor_rate", &Encoding::tensor_rate)
        .def(
            "offer",
            &Encoding::offer,
            py::arg("profile"),
            py::arg("devices"),
            py::arg("hourly_usd"),
            py::arg("reserve_gib")
        );
    py::class_<Generation>(m, "Generation")
        .def_readonly("estimate", &Generation::estimate)
        .def_readonly("fits_vram", &Generation::fits_vram)
        .def_readonly("decode_speedup", &Generation::decode_speedup)
        .def_readonly("end_to_end_speedup", &Generation::end_to_end_speedup);
    m.def(
        "compare",
        [](const inference::Architecture& model,
           const inference::Coefficients& costs,
           const inference::Request& request,
           Count batch,
           const std::vector<Offer>& offers,
           std::size_t baseline) {
            py::gil_scoped_release release;
            return compare_encodings(model, costs, request, batch, offers, baseline);
        }
    );
}
} // namespace proofline::bindings
