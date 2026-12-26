#pragma once

#include <string>
#include <string_view>

namespace proofline::semantics {
struct Wrapper;
struct SourceSpan;
} // namespace proofline::semantics

namespace proofline::transformation::graph_fusion {
class Source;
}

namespace proofline::transformation::deploy {
struct Context;

[[nodiscard]] std::string module_type(
    const Context&,
    semantics::SourceSpan scope,
    std::string_view target,
    const graph_fusion::Source* = nullptr
);
[[nodiscard]] std::string wrapper_check(
    const Context&,
    semantics::SourceSpan scope,
    const semantics::Wrapper&,
    std::string_view receiver
);

[[nodiscard]] inline std::string
inherited_module(const std::string& layer, const std::string& base) {
    return "isinstance("
           + layer
           + ", "
           + base
           + ") and type("
           + layer
           + ").forward is "
           + base
           + ".forward and type("
           + layer
           + ").__call__ is "
           + base
           + ".__call__";
}

// These expressions describe the dispatch effects skipped by substituting
// a PyTorch Module.__call__. The owner of a region decides where to observe
// them and whether this implementation also requires evaluation mode.
inline std::string
hook_observation(const std::string& prefix) {
    return "("
           + prefix
           + "forward_hooks or "
           + prefix
           + "forward_pre_hooks or "
           + prefix
           + "backward_hooks or "
           + prefix
           + "backward_pre_hooks)";
}

[[nodiscard]] inline std::string
global_observation(std::string_view torch_alias) {
    return hook_observation(std::string(torch_alias) + ".nn.modules.module._global_");
}

[[nodiscard]] inline std::string
module_observation(std::string_view expression) {
    const std::string layer(expression);
    return "('forward' in vars("
           + layer
           + ") or getattr("
           + layer
           + ", '_compiled_call_impl', None) is not None or "
           + hook_observation(layer + "._")
           + ")";
}

} // namespace proofline::transformation::deploy
