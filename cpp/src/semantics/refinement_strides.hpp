#pragma once

#include "proofline/semantics/refinement.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <unordered_map>

namespace proofline::semantics::refinement {

using Strides = std::vector<std::int64_t>;
using InputStrides = std::map<std::string, Strides>;

[[nodiscard]] bool mixed_view_layouts(std::string_view left, std::string_view right);
[[nodiscard]] std::optional<std::int64_t> stride_product(std::int64_t step, std::int64_t count);
[[nodiscard]] std::optional<Strides> dense_strides(const ValueType& type);
// Output axis i reads input axis order[i]. A tensor's shape and its
// element-stride projection must use the exact same permutation.
[[nodiscard]] std::optional<std::vector<std::size_t>>
permutation(const Term& term, std::size_t rank, std::span<const TensorFacts> operands);
[[nodiscard]] std::optional<std::vector<std::size_t>>
squeezed_axes(const Shape& shape, std::span<const TensorFacts> axes);

void transfer_strides(
    RefinedType& value,
    const Term& term,
    std::span<const TensorFacts> operands,
    std::span<const RefinedType* const> inputs,
    const std::unordered_map<Id, const Term*>& terms,
    const Member* member
);

} // namespace proofline::semantics::refinement
