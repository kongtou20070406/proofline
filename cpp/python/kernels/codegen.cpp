#include "proofline/kernels/codegen.hpp"

#include "proofline/kernels/gemm_search.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_codegen(py::module_& module) {
    using namespace proofline::kernels;
    py::class_<KernelSpec>(module, "KernelSpec")
        .def(
            py::init<
                std::string,
                std::string,
                std::string,
                std::string,
                std::vector<std::string>,
                std::vector<double>,
                std::vector<std::size_t>
            >(),
            py::arg("family"),
            py::arg("backend"),
            py::arg("dtype"),
            py::arg("semantics"),
            py::arg("ops"),
            py::arg("constants") = std::vector<double>{},
            py::arg("normalized_shape") = std::vector<std::size_t>{}
        )
        .def_readonly("family", &KernelSpec::family)
        .def_readonly("backend", &KernelSpec::backend)
        .def_readonly("dtype", &KernelSpec::dtype)
        .def_readonly("semantics", &KernelSpec::semantics)
        .def_readonly("ops", &KernelSpec::ops)
        .def_readonly("constants", &KernelSpec::constants)
        .def_readonly("normalized_shape", &KernelSpec::normalized_shape);
    py::class_<Guard>(module, "Guard")
        .def_readonly("supported", &Guard::supported)
        .def_readonly("reason", &Guard::reason)
        .def_readonly("block", &Guard::block)
        .def_readonly("warps", &Guard::warps)
        .def_readonly("buckets", &Guard::buckets)
        .def_readonly("min_sm", &Guard::min_sm)
        .def_property_readonly("max_elements", [](const Guard&) { return Guard::max_elements; })
        .def_readonly("max_width", &Guard::max_width);
    module.def(
        "plan_kernel",
        [](const KernelSpec& spec, const std::vector<std::int64_t>& shape) {
            return plan_kernel(spec, shape);
        },
        py::arg("spec"),
        py::arg("shape")
    );
    py::class_<FxGemmLaunch>(module, "FxGemmLaunch")
        .def(py::init<GemmSize, GemmSize, GemmSize, GemmSize, GemmSize>())
        .def_readonly("m", &FxGemmLaunch::m)
        .def_readonly("n", &FxGemmLaunch::n)
        .def_readonly("k", &FxGemmLaunch::k)
        .def_readonly("warps", &FxGemmLaunch::warps)
        .def_readonly("stages", &FxGemmLaunch::stages);
    module.def(
        "fx_gemm_launch",
        [](py::handle host,
           GemmSize m,
           GemmSize n,
           GemmSize k,
           GemmSize max_registers,
           FxGemmLaunch defaults,
           bool fp8_epilogue) {
            const GemmPlanner* planner = host.is_none() ? nullptr : host.cast<const GemmPlanner*>();
            py::gil_scoped_release release;
            return fx_gemm_launch(planner, m, n, k, max_registers, defaults, fp8_epilogue);
        }
    );
    module.def("fx_pointwise_launch", &fx_pointwise_launch, py::arg("elements"));
    module.def("fx_reduction_launch", &fx_reduction_launch, py::arg("width"));
}
} // namespace proofline::bindings
