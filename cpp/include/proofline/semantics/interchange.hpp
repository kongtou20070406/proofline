#pragma once

#include "proofline/semantics/semantic_program.hpp"

namespace proofline::semantics {

// Enrich a historical source.v1 image from its own value graph. Neither
// parsing Python nor reopening the source checkout is part of replay.
void upgrade_legacy(Program& program);

} // namespace proofline::semantics
