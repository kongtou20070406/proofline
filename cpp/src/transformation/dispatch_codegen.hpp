#pragma once

#include "graph_fusion_runtime.hpp"

namespace proofline::transformation::deploy::detail {

// Local SSA names are positional and independent of the source's identifiers.
// Inputs name live Python expressions; vN denotes the result of launch N.
// A region is not a new function identity in the semantic program.
struct RegionLaunch {
    const graph_fusion::DeviceSite* site;
    std::vector<std::string> operands;
    std::string owner{}, suffix{};
};

struct Control {
    std::string expression, name, annotation;
};

struct Region {
    DeviceRegion boundary;
    std::vector<RegionLaunch> schedule;
    std::vector<Control> controls;
    bool phased{};
    bool terminal_only{};
};

struct Runtime {
    bool triton{}, direct{}, adaptive{}, instrument{}, phased{}, autograd{};
    bool generated{}, library{};
    bool layout{}, broadcast{}, reductions{}, live_order{}, interpreter_context{};
    std::string mode;

    explicit Runtime(const Settings& settings, bool multiple_rows = false)
        : triton(settings.kernel_backend() == kernels::Backend::Triton),
          direct(settings.dispatch == Dispatch::Static),
          adaptive(settings.dispatch == Dispatch::Adaptive),
          instrument(settings.instrument_dispatch),
          phased(multiple_rows),
          autograd(settings.allows_training_autograd()),
          mode(name(settings.dispatch)) {}

    void emit(const graph_fusion::DeviceSite&, std::vector<Helper>&) const;
};

// Return an in-place static invocation when the launcher can be called
// directly. Otherwise materialize the external entry in the companion.
[[nodiscard]] std::optional<std::string>
emit_region(const Context&, Region&, bool inline_static, std::vector<Helper>&);

} // namespace proofline::transformation::deploy::detail
