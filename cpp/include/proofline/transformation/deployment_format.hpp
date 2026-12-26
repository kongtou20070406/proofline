#pragma once

#include "proofline/semantics/entry_signature.hpp"

namespace proofline::transformation::deploy {

// Select the same arithmetic rate before pricing an image or after linkage.
// The result describes the query, not an implicit cast of the program.
[[nodiscard]] std::string target_dtype(
    const semantics::EntrySignature& signature,
    std::string_view requested = {},
    const semantics::InputTypes& members = {}
);

} // namespace proofline::transformation::deploy
