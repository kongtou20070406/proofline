#pragma once

#include "proofline/transformation/deployment_choices.hpp"

namespace proofline::transformation::deploy::detail {

// Canonical comparison key for physical coverage. Leave the observed
// operation order untouched for execution, diagnostics and timelines.
[[nodiscard]] std::vector<Id> members(std::span<const Id> origins);

// Each selected index addresses the decision's variants, with slot zero
// reserved for retaining the program. Alternatives follow in family order.
void schedule(const Analysis&, Families&, Plan&);

// Keep linked Python definitions intact, but install accelerated bodies
// only for calls that remain on a selected execution path.
void prune_absorbed(const Analysis&, const Families&, std::vector<Selection>&);

} // namespace proofline::transformation::deploy::detail
