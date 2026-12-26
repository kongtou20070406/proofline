#pragma once

#include "proofline/semantics/linkage.hpp"

namespace proofline::semantics {

// A trace's overall arithmetic label can describe a sampled program whose
// individual operands lacked dtype metadata. It is not a type assertion
// about any of those operands (e.g. index tensors and masks).
struct EntrySignature {
    InputTypes inputs;
    std::string observed_dtype;
};

// Read the same entry declarations and partial workload overrides used by
// linkage, before selecting format-dependent machine rates. In a library
// projection names are qualified by function to keep each declaration.
[[nodiscard]] EntrySignature
entry_signature(const Program& program, const LinkRequest& request = {});
[[nodiscard]] EntrySignature entry_signature(const Linkage& linked);

} // namespace proofline::semantics
