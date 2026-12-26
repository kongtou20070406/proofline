#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <array>
#include <initializer_list>
#include <span>

namespace proofline::semantics {

// Qualified calls require a known package. Tensor methods and exchanged
// operators may have bare names, but never strip a third-party namespace.
enum class OperatorForm { Qualified, TensorMethod, Named };
enum class OperatorClass { Other, Pointwise, Product, Reduction, Attention };

// Semantic family, independent of tensor placement and implementation support.
[[nodiscard]] OperatorClass classify_operator(std::string_view op);
[[nodiscard]] bool is_comparison(std::string_view op);
// The shared required prefix is independent of call spelling. A pointwise
// operation may additionally accept optional broadcastable values, e.g.
// clamp's bounds; options such as add's alpha are not data ports.
[[nodiscard]] std::size_t input_prefix(std::string_view op);
[[nodiscard]] std::size_t pointwise_inputs(std::string_view op);
// The main tensor input follows the bias in addmm and condition in where.
[[nodiscard]] std::size_t data_slot(const Term& term);

struct OperatorInfo {
    std::string name;
    Effect effect = Effect::Pure;
    bool view = false;
    std::optional<std::size_t> inplace_slot{};
    std::string_view overload{};
    bool writes_output{};
    bool defaults_to_inference{};
};

[[nodiscard]] std::optional<OperatorInfo>
resolve_operator(std::string_view target, OperatorForm form = OperatorForm::Named);

// Named/observed formats supply tensor IDs and scalar metadata, retaining
// the original target independently from the normalized operation.
void identify_operator(Term& term, std::string target, const Function* supplied = nullptr);
void apply_operator(const OperatorInfo& op, Term& term, const Function* supplied = nullptr);
void assign_operand_roles(Term& term, std::span<const std::string> roles);
void project_primary_result(Term& term);

// nullopt means omitted (use the operation default); an unresolved supplied
// argument is an empty view, not evidence that the default applies.
[[nodiscard]] Effect operator_effect(
    const OperatorInfo& op,
    std::optional<std::string_view> inplace,
    std::optional<std::string_view> dropout_p,
    bool out,
    std::optional<std::string_view> training = {}
);

using ParameterNames = std::span<const std::string_view>;

// The op-only overload describes canonical mathematical operand order.
// The other two describe the source occurrence, including overloads.
[[nodiscard]] ParameterNames parameter_names(std::string_view op);
[[nodiscard]] ParameterNames
parameter_names(std::string_view op, std::size_t size, const Attributes& attrs);
[[nodiscard]] ParameterNames parameter_names(const Term& term);

// Look up an occurrence in the original term. Both repeated operands and
// evaluation order survive binding; a missing option has no occurrence.
[[nodiscard]] std::optional<std::size_t>
option_slot(std::size_t size, const Attributes& attrs, std::size_t position, std::string_view key);
[[nodiscard]] std::optional<std::size_t> option_slot(const Term& term, std::string_view key);

// Resolve a whole call in one pass into canonical (or explicitly supplied)
// argument order. Omitted operands receive Id(-1); false means ambiguous
// unpacking, conflicting bindings, or more slots than the caller supports.
[[nodiscard]] bool
bind_operands(const Term& term, std::span<Id> output, ParameterNames formals = {});

[[nodiscard]] inline bool
bind_operands(
    const Term& term,
    std::span<Id> output,
    std::initializer_list<std::string_view> formals
) {
    return bind_operands(term, output, ParameterNames(formals));
}

// Views borrow the original values. Source spellings, unquoted spec
// attributes and captured trace metadata share one scalar interface.
[[nodiscard]] std::optional<std::string_view> literal(const Term& term);
[[nodiscard]] std::optional<std::string_view>
find_option(const Attributes& attrs, std::string_view key);

[[nodiscard]] inline std::optional<std::string_view>
find_option(const Term& term, std::string_view key) {
    return find_option(term.attributes, key);
}

[[nodiscard]] inline std::string_view
option(const Attributes& attrs, std::string_view key) {
    return find_option(attrs, key).value_or(std::string_view{});
}

[[nodiscard]] inline std::string_view
option(const Term& term, std::string_view key) {
    return option(term.attributes, key);
}

// Materialize supplied literal options on a computational projection.
// Input IDs, lexical keywords, source targets and observed effects survive.
void normalize_options(Term& term, std::span<const Term* const> inputs);

// A two-input mathematical operation has no hidden scaling, rounding, out
// argument or host effect. Preserve its logical, rather than lexical, order.
[[nodiscard]] std::optional<std::array<Id, 2>>
binary_operands(const Definitions& terms, const Term& term);

// The approximation is part of the mathematical operator, independently
// of the rounding policy under which the result is evaluated.
enum class GeluMode { Erf, Tanh };
[[nodiscard]] std::string_view name(GeluMode mode);
[[nodiscard]] std::optional<GeluMode> gelu_mode(const Attributes& options);
[[nodiscard]] std::optional<GeluMode> gelu_mode(const Term& call, const Definitions& terms);

} // namespace proofline::semantics
