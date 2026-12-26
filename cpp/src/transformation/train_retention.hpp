#pragma once

#include "proofline/transformation/deployment_analysis.hpp"
#include "proofline/transformation/train_memory.hpp"

namespace proofline::transformation::train_memory {

struct Summary {
    Block block;
    semantics::ValueType output;
};

struct Slice {
    const semantics::Definitions& terms;
    std::span<const semantics::Id> members;
    semantics::Id input;
};

// A region has one chain input; extra reads (parameters, frequencies, skip
// connections crossing the region) are resident throughout its execution.
[[nodiscard]] std::optional<Summary> summarize(
    const deploy::Analysis&,
    const semantics::Function&,
    const Slice&,
    const semantics::FunctionFacts& receiver,
    const semantics::ValueType& input
);
// A slot's owner and bindings come from the caller, including for a member
// inherited by several models. Locations do not identify instantiated state.
[[nodiscard]] std::optional<Summary> summarize(
    const deploy::Analysis&,
    std::string_view owner,
    const semantics::Member&,
    const semantics::FunctionFacts&,
    const semantics::ValueType& input
);

} // namespace proofline::transformation::train_memory
