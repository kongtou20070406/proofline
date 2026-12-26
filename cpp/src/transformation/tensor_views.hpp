#pragma once

namespace proofline::transformation::tensor_ir {

struct Function;

// Recover row-preserving views folded into operand metadata by a trace.
// Original observations remain in Function::blocks for independent replay.
void project_views(Function&);

} // namespace proofline::transformation::tensor_ir
