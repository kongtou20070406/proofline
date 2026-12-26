#pragma once

#include "graph_fusion_kernels.hpp"

namespace proofline::transformation::graph_fusion {

// Extend the physical alternatives for a function, coalescing ordinary
// and named representations when they cover the same computation.
void
append_patterns(const tensor_ir::Function&, const Terms&, const Options&, std::vector<Choice>&);
void append_rotary(const tensor_ir::Function&, const Terms&, const Options&, std::vector<Choice>&);

} // namespace proofline::transformation::graph_fusion
