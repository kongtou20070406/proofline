#pragma once

#include "proofline/semantics/computation.hpp"

namespace proofline::semantics {

// Container arities and preorder starts distinguish nested, adjacent and
// empty sequences, including a parent and child with identical leaf ranges.
// Construct selector paths only for consumers that need random slot access.
[[nodiscard]] inline std::vector<std::vector<std::size_t>>
step_paths(const ModuleCall& call) {
    if (call.containers.empty())
        return std::vector<std::vector<std::size_t>>(call.steps.size());
    std::vector<std::vector<std::size_t>> result;
    result.reserve(call.steps.size());
    std::vector<std::size_t> limits{call.containers.front().size};
    std::vector<std::size_t> path{0};
    std::size_t next = 1;
    while (!path.empty()) {
        if (path.back() == limits.back()) {
            limits.pop_back();
            path.pop_back();
        } else if (next < call.containers.size() && call.containers[next].begin == result.size()) {
            limits.push_back(call.containers[next++].size);
            path.push_back(0);
            continue;
        } else {
            result.push_back(path);
        }
        if (!path.empty())
            ++path.back();
    }
    return result;
}

} // namespace proofline::semantics
