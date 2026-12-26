#include "proofline/application/engine.hpp"
#include "transformation/mode.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_engine(py::module_& module) {
    py::class_<Workload>(module, "Workload")
        .def(
            py::init<
                std::vector<transformation::Scenario>,
                double,
                double,
                std::size_t,
                std::size_t,
                std::size_t
            >(),
            py::arg("scenarios"),
            py::arg("dispatch_us"),
            py::arg("setup_us"),
            py::arg("reuse"),
            py::arg("max_variants"),
            py::arg("hot_threshold")
        );
    py::class_<Compilation>(module, "Compilation")
        .def_readonly("target_revision", &Compilation::target_revision)
        .def_readonly("decisions", &Compilation::decisions)
        .def_readonly("source", &Compilation::source);
    py::class_<Engine>(module, "Engine")
        .def(py::init<resources::ResourceProfile>())
        .def_property_readonly(
            "target",
            [](const Engine& self) -> const resources::ResourceProfile& { return self.target(); },
            py::return_value_policy::reference_internal
        )
        .def(
            "analyze",
            &Engine::analyze,
            py::arg("plan"),
            py::arg("format"),
            py::arg("phase"),
            py::arg("sram_ratio"),
            py::call_guard<py::gil_scoped_release>()
        )
        .def(
            "compile",
            [](const Engine& self,
               std::vector<std::tuple<std::string, kernels::KernelProgram, std::size_t>> sites,
               std::vector<Workload> workloads,
               const std::string& backend,
               std::string dtype,
               std::string semantics,
               const std::string& mode,
               bool dynamic,
               bool autograd) {
                CompilationRequest request{
                    {},
                    std::move(workloads),
                    kernels::parse_backend(backend),
                    std::move(dtype),
                    std::move(semantics),
                    specialization_mode(mode),
                    dynamic,
                    autograd
                };
                request.sites.reserve(sites.size());
                for (auto& [name, program, workload] : sites)
                    request.sites.emplace_back(std::move(name), std::move(program), workload);
                return self.compile(request);
            },
            py::arg("sites"),
            py::arg("workloads"),
            py::arg("backend"),
            py::arg("dtype"),
            py::arg("semantics"),
            py::arg("mode"),
            py::arg("dynamic"),
            py::arg("autograd") = false,
            py::call_guard<py::gil_scoped_release>()
        );
}
} // namespace proofline::bindings
