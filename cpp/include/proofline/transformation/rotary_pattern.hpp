#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <array>

namespace proofline::transformation::tensor_ir {
struct Function;

// Two real data components and two phase components produce a pair in
// (real, imaginary) order. Members retain the actual topological order.
struct RotaryPattern {
    std::array<semantics::Id, 4> inputs;
    std::array<semantics::Id, 2> outputs;
    std::vector<semantics::Id> members;
};

[[nodiscard]] std::vector<RotaryPattern>
rotary_patterns(const Function& function, const semantics::Definitions& terms);

// Recover row-local query/key inputs in caller coordinates. An inline
// rotation, a helper returning a pair and an identity or cast-only path
// expose the same input contract to prefix analysis.
[[nodiscard]] std::optional<std::array<semantics::Id, 2>> paired_projection_inputs(
    const semantics::Program& program,
    const semantics::Function& function,
    semantics::Id query,
    semantics::Id key
);
} // namespace proofline::transformation::tensor_ir
