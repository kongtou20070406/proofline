#pragma once

#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/refinement.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <unordered_map>

namespace proofline::semantics::refinement {

// Keep the full-shape rule and its unranked counterpart in agreement.
[[nodiscard]] bool preserves_extents(std::string_view op);

[[nodiscard]] bool factory(std::string_view op);
[[nodiscard]] TensorFacts factory_facts(const Term& term, std::span<const TensorFacts> operands);

struct Slice {
    std::size_t dim;
    std::int64_t start, stop, step;
    [[nodiscard]] std::string length(const std::string& extent) const;
};

[[nodiscard]] std::optional<Slice>
tensor_slice(const Term& term, std::span<const TensorFacts> operands);

[[nodiscard]] RefinedType transfer(
    const Term& term,
    const TensorFacts& result,
    std::span<const RefinedType* const> operands,
    const std::unordered_map<Id, const Term*>& terms,
    const Refinements& facts,
    const Member* member
);

} // namespace proofline::semantics::refinement
