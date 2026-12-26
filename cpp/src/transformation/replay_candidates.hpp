#pragma once

#include "proofline/transformation/deployment_choices.hpp"

namespace proofline::transformation::deploy::detail {

struct ReplayEntry {
    const semantics::Function* function;
    // Keep an optional target-bearing branch with host effects in Python.
    bool single_input{};
    std::optional<ReplayCost> cost;
};

[[nodiscard]] std::vector<ReplayEntry>
replay_candidates(const Analysis&, std::span<const DeviceRegion>);

struct CapturedIndex {
    const semantics::Function* function;
    const semantics::Term* item;
};

[[nodiscard]] std::vector<CapturedIndex>
captured_indices(const Analysis&, std::span<const std::string> entries);

} // namespace proofline::transformation::deploy::detail
