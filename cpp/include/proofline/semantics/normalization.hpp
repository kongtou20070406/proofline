#pragma once

#include "proofline/semantics/literals.hpp"

namespace proofline::semantics {

// Negative indexing adapts to an arbitrary input rank. A nonnegative
// index names the final axis only at the given rank. Analyses can demand
// that fact now; a specializing backend can also bind it at a call.
struct FeatureAxis {
    Id input;
    std::optional<std::size_t> rank{};

    [[nodiscard]] bool proven(const ValueType& type) const;
};

[[nodiscard]] std::optional<double>
single_number(const Definitions&, const Term& call, Id id, std::string_view key);
[[nodiscard]] bool last_axis(std::string_view axis, const ValueType& input);
[[nodiscard]] bool last_axis(const Function&, const Term* axis, const Term& input);
// A row-selection rewrite preserves the user's dtype conversion. A fused
// arithmetic kernel must independently support any conversion it absorbs.
enum class ReductionDtype { Preserve, AllowCast };
[[nodiscard]] std::optional<FeatureAxis>
last_axis(const Term& call, const Definitions&, ReductionDtype = ReductionDtype::Preserve);

struct ReductionAxes {
    Id input;
    std::size_t count;
    std::optional<std::size_t> rank{};
};

// A set of reduction dimensions covering exactly the last k axes. Positive
// indices require a known rank, unlike the conditional FeatureAxis query.
[[nodiscard]] std::optional<ReductionAxes> reduction_axes(const Term& call, const Definitions&);
class Modules;

[[nodiscard]] bool one_feature_axis(const Member& field);
[[nodiscard]] bool one_feature_axis(const Modules&, std::string_view owner, const Member& field);
[[nodiscard]] bool one_feature_axis(const Term& call, const Definitions& terms);

struct Normalization {
    Id input;
    std::size_t axes;
    // A runtime suffix of the input (e.g. x.shape[-2:]) has no prescribed
    // widths. A literal normalized_shape retains each extent individually.
    std::vector<std::size_t> shape;
    std::optional<std::size_t> rank{};
    std::optional<Id> weight{}, bias{};
    std::optional<double> epsilon{};
    std::optional<Id> live_epsilon{};
    // The value whose trailing dimensions were read. With a residual
    // expression this can be one of its operands, not the sum itself.
    std::optional<Id> domain{};
};

[[nodiscard]] std::optional<Normalization>
normalization(const Term& call, const Definitions& terms);

} // namespace proofline::semantics
