#pragma once

#include "proofline/transformation/deployment.hpp"

#include <functional>

namespace proofline::transformation::deploy::detail {

// Wrap the published entry, not each device region. A replay includes the
// selected kernels and library calls, never their Python dispatch paths.
using BoundEdits = std::function<std::span<const Modification>(std::size_t)>;
[[nodiscard]] Alternative forward_replay(const Context&, Plan&, const BoundEdits&);

} // namespace proofline::transformation::deploy::detail
