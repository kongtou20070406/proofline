#pragma once

#include "proofline/kernels/emission.hpp"

#include <array>

namespace proofline::kernels::emission {
// The frequency ports often broadcast on batch and heads. Compile the
// dimension correspondence, while prefill and decode retain live extents.
struct RotaryAxes {
    struct Coordinate {
        std::size_t axis, stride;
    };

    std::size_t rank{};
    std::array<std::vector<Coordinate>, 4> inputs;
};

[[nodiscard]] std::string rotary_launcher(
    const KernelProgram& program,
    const std::string& shared_key,
    Backend backend,
    bool direct,
    const std::optional<RotaryAxes>& axes = {}
);
[[nodiscard]] std::string rotary_autograd_launcher(
    const KernelProgram& program,
    const std::string& shared_key,
    bool direct,
    const std::optional<RotaryAxes>& axes = {}
);
} // namespace proofline::kernels::emission
