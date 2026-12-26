#include "proofline/kernels/tuning.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace proofline::bindings {
namespace py = pybind11;

void
bind_tuning(py::module_& m) {
    using namespace kernels::tuning;
    using Options = std::tuple<double, double, double, double, int>;
    m.def("lower_registers", [](int value, const std::vector<int>& cliffs) {
        return lower_registers(value, cliffs);
    });
    py::enum_<Family>(m, "Family")
        .value("PRODUCTS", Family::Products)
        .value("ATTENTION", Family::Attention)
        .value("OTHER", Family::Other);
    py::enum_<Parameter>(m, "Parameter")
        .value("ROWS", Parameter::Rows)
        .value("COLUMNS", Parameter::Columns)
        .value("WARPS", Parameter::Warps)
        .value("STAGES", Parameter::Stages)
        .value("PERSISTENT", Parameter::Persistent)
        .value("SPLITS", Parameter::Splits)
        .value("FAST_MATH", Parameter::FastMath)
        .value("REGISTERS", Parameter::Registers);
    using Ladder = std::vector<int>;
    m.def(
        "neighbors",
        [](Family family,
           const std::tuple<int, int, int, int, int, int, bool, bool>& seed,
           const std::tuple<Ladder, Ladder, Ladder, Ladder, Ladder>& ladders) {
            std::vector<std::tuple<Parameter, int, bool>> result;
            for (const Move& move : neighbors(
                     family,
                     std::make_from_tuple<Knobs>(seed),
                     std::make_from_tuple<Ladders>(ladders)
                 ))
                result.emplace_back(move.knob, move.value, move.reset_other);
            return result;
        }
    );
    m.def(
        "three_way_merge",
        [](Family family,
           const std::tuple<int, int, int, int, int, int, bool, bool>& ancestor,
           const std::tuple<int, int, int, int, int, int, bool, bool>& left,
           const std::tuple<int, int, int, int, int, int, bool, bool>& right,
           bool prefer_left) {
            const Knobs m_knobs = three_way_merge(
                family,
                std::make_from_tuple<Knobs>(ancestor),
                std::make_from_tuple<Knobs>(left),
                std::make_from_tuple<Knobs>(right),
                prefer_left
            );
            return std::make_tuple(
                m_knobs.rows,
                m_knobs.columns,
                m_knobs.warps,
                m_knobs.stages,
                m_knobs.splits,
                m_knobs.registers,
                m_knobs.persistent,
                m_knobs.fast_math
            );
        },
        py::arg("family"),
        py::arg("ancestor"),
        py::arg("left"),
        py::arg("right"),
        py::arg("prefer_left") = true
    );
    py::class_<Candidate>(m, "Candidate")
        .def(
            py::init<std::string, std::string, double, std::optional<launch::Factors>, std::string>(),
            py::arg("id"),
            py::arg("revision"),
            py::arg("estimated_us"),
            py::arg("components"),
            py::arg("parent_id") = ""
        )
        .def_readonly("parent_id", &Candidate::parent_id);
    py::class_<TrialKey>(m, "TrialKey")
        .def(py::init<std::string, std::string, std::string>())
        .def_readonly("session_id", &TrialKey::session_id)
        .def_readonly("candidate_id", &TrialKey::candidate_id)
        .def_readonly("revision", &TrialKey::revision);
    py::class_<Trial>(m, "Trial")
        .def_readonly("key", &Trial::key)
        .def_readonly("predicted_us", &Trial::predicted_us);
    py::class_<Batch>(m, "Batch")
        .def_readonly("trials", &Batch::trials)
        .def_readonly("pending", &Batch::pending)
        .def_readonly("neighbor_slots", &Batch::neighbor_slots);
    py::class_<Observation>(m, "Observation")
        .def(
            py::init<
                TrialKey,
                double,
                bool,
                bool,
                std::string,
                std::vector<std::pair<std::string, double>>,
                double,
                double>(),
            py::arg("key"),
            py::arg("measured_us"),
            py::arg("parity_passed"),
            py::arg("ptx_blocked"),
            py::arg("evidence_id"),
            py::arg("instance_us") = std::vector<std::pair<std::string, double>>{},
            py::arg("ci_half_width_us") = 0.0,
            py::arg("max_abs_diff") = 0.0
        )
        .def_readonly("parity_passed", &Observation::parity_passed)
        .def_readonly("ptx_blocked", &Observation::ptx_blocked)
        .def_readonly("evidence_id", &Observation::evidence_id)
        .def_readonly("instance_us", &Observation::instance_us)
        .def_readonly("ci_half_width_us", &Observation::ci_half_width_us)
        .def_readonly("max_abs_diff", &Observation::max_abs_diff);
    py::enum_<Stop>(m, "Stop")
        .value("CONTINUE", Stop::Running)
        .value("STOP_BUDGET_REACHED", Stop::Budget)
        .value("STOP_NEAR_MODEL_FLOOR", Stop::NearFloor)
        .value("STOP_DIMINISHING_RETURNS", Stop::Patience);
    py::class_<Receipt>(m, "Receipt")
        .def_readonly("round", &Receipt::round)
        .def_readonly("promoted", &Receipt::promoted)
        .def_readonly("replayed", &Receipt::replayed)
        .def_readonly("stop", &Receipt::stop)
        .def_readonly("noisy_skip", &Receipt::noisy_skip);
    py::class_<InstanceBest>(m, "InstanceBest")
        .def_readonly("instance", &InstanceBest::instance)
        .def_readonly("candidate_id", &InstanceBest::candidate_id)
        .def_readonly("best_us", &InstanceBest::best_us);
    py::class_<MergePair>(m, "MergePair")
        .def_readonly("left_id", &MergePair::left_id)
        .def_readonly("right_id", &MergePair::right_id)
        .def_readonly("ancestor_id", &MergePair::ancestor_id)
        .def_readonly("left_wins", &MergePair::left_wins)
        .def_readonly("right_wins", &MergePair::right_wins);
    py::class_<Frontier>(m, "Frontier")
        .def_readonly("per_instance", &Frontier::per_instance)
        .def_readonly("pareto_ids", &Frontier::pareto_ids)
        .def_readonly("noisy_ids", &Frontier::noisy_ids);
    py::class_<Progress>(m, "Progress")
        .def_readonly("round", &Progress::round)
        .def_readonly("stagnant", &Progress::stagnant)
        .def_readonly("winner", &Progress::winner)
        .def_readonly("best_us", &Progress::best_us)
        .def_readonly("efficiency", &Progress::efficiency)
        .def_readonly("stop", &Progress::stop);
    py::class_<Forecast>(m, "Forecast")
        .def(py::init<double, std::optional<launch::Factors>>())
        .def("predict", &Forecast::predict);
    py::class_<Calibration>(m, "Calibration")
        .def_readonly("ratios", &Calibration::ratios)
        .def_readonly("scale", &Calibration::scale)
        .def_readonly("factors", &Calibration::factors)
        .def_readonly("scalar_error_pct", &Calibration::scalar_error_pct)
        .def_readonly("physical_error_pct", &Calibration::physical_error_pct)
        .def_property_readonly("use_physical", &Calibration::use_physical)
        .def("forecast", &Calibration::forecast);
    py::class_<ProposalWindow>(m, "ProposalWindow")
        .def(py::init<std::string, std::size_t, std::size_t, bool, bool, Forecast>())
        .def(
            "rank",
            [](const ProposalWindow& window,
               const std::vector<Candidate>& pending,
               std::size_t size,
               bool preview) { return window.rank(pending, size, preview); }
        );
    py::class_<TuningSession>(m, "TuningSession")
        .def(
            py::init([](std::string session_id,
                        double floor_us,
                        double efficiency,
                        std::size_t budget,
                        std::size_t patience,
                        const Options& options,
                        const std::vector<Candidate>& candidates,
                        const std::vector<Observation>& observations,
                        double max_rel_noise) {
                py::gil_scoped_release release;
                return TuningSession(
                    std::move(session_id),
                    {floor_us,
                     efficiency,
                     budget,
                     patience,
                     std::make_from_tuple<launch::Solver>(options),
                     max_rel_noise},
                    candidates,
                    observations
                );
            }),
            py::arg("session_id"),
            py::arg("floor_us"),
            py::arg("efficiency"),
            py::arg("budget"),
            py::arg("patience"),
            py::arg("options"),
            py::arg("candidates"),
            py::arg("observations"),
            py::arg("max_rel_noise") = 0.10
        )
        .def_property_readonly("progress", &TuningSession::progress, py::return_value_policy::copy)
        .def("frontier", &TuningSession::frontier)
        .def("merge_pairs", &TuningSession::merge_pairs)
        .def("add", &TuningSession::add)
        .def(
            "observe",
            [](TuningSession& session, const std::vector<Observation>& rows) {
                return session.observe(rows);
            }
        )
        // Releasing the GIL only after snapshotting keeps a concurrent submit
        // from mutating a calibration dataset midway through a fold.
        .def(
            "calibration",
            [](TuningSession session) {
                py::gil_scoped_release release;
                return session.calibration();
            }
        )
        .def(
            "next_batch",
            [](TuningSession session, std::size_t size, bool preview) {
                py::gil_scoped_release release;
                return session.next_batch(size, preview);
            },
            py::arg("size"),
            py::arg("preview") = false
        );
}
} // namespace proofline::bindings
