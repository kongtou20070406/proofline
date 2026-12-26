#include "proofline/kernels/emission.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

namespace {
using namespace proofline::kernels;
using Statement = std::tuple<std::string, std::vector<std::size_t>, std::optional<double>>;

KernelProgram
make_program(
    const std::string& family,
    std::size_t input_count,
    const std::vector<Statement>& program,
    std::optional<double> epsilon,
    bool transpose_b,
    bool bias,
    std::vector<std::size_t> broadcast,
    std::vector<std::size_t> normalized_shape,
    bool weight,
    bool approx_sfu
) {
    KernelProgram kernel{
        parse_family(family),
        input_count,
        {},
        epsilon,
        transpose_b,
        bias,
        std::move(broadcast),
        std::move(normalized_shape),
        weight,
        {},
        approx_sfu
    };
    kernel.program.reserve(program.size());
    for (const auto& [name, inputs, literal] : program)
        kernel.program.push_back({parse_opcode(name), inputs, literal});
    return kernel;
}
} // namespace

void
bind_emission(py::module_& module) {
    using namespace proofline::kernels;
    py::enum_<Backend>(module, "Backend")
        .value("TRITON", Backend::Triton)
        .value("CUDA", Backend::Cuda);
    py::class_<KernelProgram>(module, "KernelProgram")
        .def(
            py::init(&make_program),
            py::arg("family"),
            py::arg("input_count"),
            py::arg("program"),
            py::arg("epsilon") = py::none(),
            py::arg("transpose_b") = false,
            py::arg("bias") = false,
            py::arg("broadcast_inputs") = std::vector<std::size_t>{},
            py::arg("normalized_shape") = std::vector<std::size_t>{},
            py::arg("weight") = false,
            py::arg("approx_sfu") = false
        )
        .def(
            "spec",
            [](const KernelProgram& p,
               const std::string& backend,
               const std::string& dtype,
               const std::string& semantics) {
                return kernel_spec(p, parse_backend(backend), dtype, semantics);
            },
            py::arg("backend"),
            py::arg("dtype"),
            py::arg("semantics")
        );
    py::class_<KernelArtifact>(module, "KernelArtifact")
        .def_readonly("guard", &KernelArtifact::guard)
        .def_readonly("source", &KernelArtifact::source);
    module.def("parse_backend", &parse_backend);
    module.def("supports_autograd", &supports_autograd, py::arg("program"));
    module.def("kernel_preamble", &kernel_preamble);
    module.def("emit_launcher", &emit_launcher);
    module.def(
        "emit_autograd_launcher",
        &emit_autograd_launcher,
        py::arg("program"),
        py::arg("key"),
        py::arg("dynamic_epsilon") = false
    );
    module.def(
        "emit_kernel",
        [](const KernelProgram& p,
           Backend b,
           const std::string& dtype,
           const std::string& semantics,
           const std::vector<std::int64_t>& shape) {
            return emit_kernel(p, b, dtype, semantics, shape);
        },
        py::arg("program"),
        py::arg("backend"),
        py::arg("dtype"),
        py::arg("semantics"),
        py::arg("shape") = std::vector<std::int64_t>{},
        py::call_guard<py::gil_scoped_release>()
    );
}
} // namespace proofline::bindings
