#pragma once

#include "proofline/transformation/decode.hpp"
#include "proofline/transformation/deployment_analysis.hpp"

namespace proofline::transformation::deploy::decoding {

// The original caller owns sampling and cropping. The request owns only
// the append-only interval witnessed by the loop-carried history.
[[nodiscard]] std::vector<Generation>
generations(const Analysis&, const semantics::Function& decoder);

} // namespace proofline::transformation::deploy::decoding
