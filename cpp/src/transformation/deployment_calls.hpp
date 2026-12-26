#pragma once

#include "proofline/transformation/deployment_analysis.hpp"

#include <unordered_map>

namespace proofline::transformation::deploy::detail {

using Invocations = std::unordered_map<std::string_view, std::vector<Invocation>>;
using Outgoing = std::unordered_map<std::string_view, std::vector<const semantics::CallEdge*>>;

[[nodiscard]] Outgoing outgoing_calls(const semantics::Linkage&);
[[nodiscard]] Invocations collect_invocations(const Analysis&, const Outgoing&);

} // namespace proofline::transformation::deploy::detail
