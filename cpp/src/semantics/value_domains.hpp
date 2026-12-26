#pragma once

#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics {

// The linked program is in dependency order. A definition has a single result
// category shared by its callers, even when its dimensions are unknown.
void infer_value_domains(Program& program);

} // namespace proofline::semantics
