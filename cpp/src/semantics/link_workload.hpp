#pragma once

#include "proofline/semantics/linkage.hpp"
#include "refinement_strides.hpp"

#include <variant>

namespace proofline::semantics::workload {

// A receiver is a set of facts on a call edge, never a cloned method.
// In particular, module constructor arguments live outside forward.inputs.
struct Receiver {
    Attributes bindings;
    InputTypes members;
};

// A slice family is a single lazy return value. The number of elements in
// split(1) or unbind can depend on a workload, or be much larger than the IR.
struct Sections {
    enum class Rule { Unbind, Chunks, Width, Balanced, Sizes, Indices };
    Rule rule;
    ValueType source;
    std::size_t dim;
    Shape amounts;
    std::optional<refinement::Strides> strides;
    bool operator==(const Sections&) const = default;
};

// Aggregate values are transient analysis facts on call results. Carried
// members never own the FLOPs or constraints of their defining operation.
using Aggregate = std::variant<std::vector<TensorFacts>, Sections>;
using Aggregates = std::map<Id, Aggregate>;
void join_value(TensorFacts& common, const TensorFacts& incoming);
[[nodiscard]] std::optional<Aggregate> returned_elements(
    const Function& function,
    std::span<const Id> outputs,
    const FunctionFacts& summary,
    const Aggregates& returned
);
[[nodiscard]] bool section_source(std::string_view op);
void overlay(ValueType& type, const ValueType& hint);
void supply_state(InputTypes& members, const Member& field);
[[nodiscard]] std::vector<const Function*>
possible_calls(const Modules& modules, std::string_view owner, std::string_view path);
[[nodiscard]] std::optional<refinement::Strides> project_selection(
    const Function& function,
    const std::map<Id, TensorFacts>& facts,
    const Refinements& refinements,
    const Aggregates& returned,
    const Term& term,
    std::span<const TensorFacts> operands,
    const std::optional<refinement::Strides>& source_strides,
    TensorFacts& result
);
[[nodiscard]] Receiver receiver(
    const Function* init,
    std::span<const Member* const> fields,
    const Member* actual,
    const FunctionFacts* caller,
    const Attributes& bindings,
    InputTypes members
);

} // namespace proofline::semantics::workload
