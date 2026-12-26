#pragma once

#include "graph_fusion_runtime.hpp"

namespace proofline::transformation::graph_fusion::deferred_receiver {

// Each later callable has exactly two possible read sites. A successful
// prefix binds it in the short-circuit guard. After an earlier hook miss
// only the reference reaches the read, at its original lexical position.
[[nodiscard]] inline std::string
unbound(const DeviceSite& site, deploy::Alternative& owner) {
    owner.helpers.push_back(
        {site.span.file, "gpu.0.unbound", "_pl_unbound = object()\n", site.sidecar}
    );
    return site.alias + "._pl_unbound";
}

[[nodiscard]] inline std::string
initialize(const DeviceSite& site, deploy::Alternative& owner, std::span<const std::string> names) {
    return join(names, " = ") + " = " + unbound(site, owner);
}

[[nodiscard]] inline std::string
guard(const DeviceSite& site, const std::string& name, const std::string& value) {
    return "(" + name + " := " + value + ") is not " + site.alias + "._pl_unbound";
}

[[nodiscard]] inline std::string
reference(const DeviceSite& site, const std::string& name, const std::string& value) {
    return "(" + value + " if " + name + " is " + site.alias + "._pl_unbound else " + name + ")";
}

} // namespace proofline::transformation::graph_fusion::deferred_receiver
