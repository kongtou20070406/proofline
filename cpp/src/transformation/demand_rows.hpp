#pragma once

#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/transformation/demand.hpp"
#include "proofline/transformation/deployment_analysis.hpp"

namespace proofline::transformation::deploy::tail {

using Uses = DefUse;
using semantics::selection::bound;
using semantics::selection::full_axis;
using semantics::selection::indices;
using semantics::selection::integer;

[[nodiscard]] std::optional<Selection>
selection(const semantics::Function&, const semantics::Term& item, std::size_t rank_hint = 0);
[[nodiscard]] bool
last_row(const semantics::Function&, const semantics::Term& item, std::size_t rank_hint = 0);
[[nodiscard]] bool private_gather(
    const Analysis&,
    const semantics::Function&,
    const Uses&,
    const semantics::Term& item,
    const Selection&
);
[[nodiscard]] bool
swaps_heads(const semantics::Function&, const semantics::Term&, std::size_t rank);
[[nodiscard]] std::string_view attribute(const semantics::Term&, std::string_view);
[[nodiscard]] const semantics::Term* get(const semantics::Function&, Id);
[[nodiscard]] const semantics::Term*
option(const semantics::Function&, const semantics::Term&, std::size_t, std::string_view);
[[nodiscard]] const machine::Target& hardware(const Analysis&);
[[nodiscard]] const machine::Target& hardware(
    const Analysis&,
    const semantics::ValueType& result,
    std::span<const semantics::ValueType* const> inputs = {}
);

// The lexical position of the data argument can differ from its semantic
// slot (e.g. gelu(approximate="tanh", input=x)).
using semantics::data_slot;

// Slicing the data operand along the penultimate axis commutes with this
// operation. The caller owns the use frontier and guards inference-only paths.
[[nodiscard]] bool row_local(const Analysis&, const semantics::Function&, const semantics::Term&);
// A feature reduction with a positive dimension is row-local only for
// the corresponding rank. Zero denotes end-relative (rank-free) transfer.
[[nodiscard]] std::optional<std::size_t>
row_rank(const Analysis&, const semantics::Function&, const semantics::Term&);
[[nodiscard]] bool row_layer(
    const Analysis&,
    const semantics::Function&,
    const semantics::Member&,
    const semantics::Term&,
    std::size_t* required_rank = nullptr
);

// All output rows are independent when the same selection reaches every
// input-dependent branch. This licenses both suffix demand and streaming.
[[nodiscard]] bool row_program(const Analysis&, const semantics::Function&);

// A pointwise join commutes with the same selection on both operands.
[[nodiscard]] bool row_join(const semantics::Term&);

} // namespace proofline::transformation::deploy::tail
