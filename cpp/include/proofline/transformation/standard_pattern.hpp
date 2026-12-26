#pragma once

#include "proofline/semantics/computation.hpp"

namespace proofline::transformation::rewrites {
struct RewritePolicy;
} // namespace proofline::transformation::rewrites

namespace proofline::transformation::tensor_ir {
struct Function;
struct Module;

// A closed subgraph expressed as one standard computation. Members identify
// the original work; inputs are the ordered tensor boundary. Scalar operands
// stay separate, including an epsilon read through an absorbed helper.
struct StandardPattern {
    std::string op;
    semantics::Id root{};
    std::vector<semantics::Id> members, inputs;
    std::optional<semantics::Id> epsilon, scale;
    std::optional<double> numeric_epsilon;

    struct MemberRead {
        semantics::Id call;
        std::string name;
    };

    std::optional<MemberRead> inherited_epsilon;
    bool fp32_only{}, reciprocal{}, invert_mask{};
    std::vector<semantics::Id> absorbed_calls, transparent;
    // Calling a module and evaluating its mathematical body have different
    // observable effects. A renderer must retain those invocation obligations.
    std::vector<semantics::Id> modules;

    struct ChildCall {
        semantics::Id parent;
        std::string member, target;
    };

    std::vector<ChildCall> children;
    std::optional<semantics::Id> mutating_gate;
    bool gradient_sensitive{};
    std::size_t trailing_axes{1};
    // A positive axis can denote a trailing axis only at a particular
    // rank. SDPA has two independent domains: scores and transposed keys.
    std::optional<std::size_t> rank, key_rank;
};

void identify_patterns(const semantics::Modules&, const rewrites::RewritePolicy&, Module&);
void identify_patterns(const semantics::Function&, const rewrites::RewritePolicy&, Function&);

// A row-local normalization is either rank-polymorphic (zero) or uses
// positive indices requiring the returned rank. Other operations return nullopt.
[[nodiscard]] std::optional<std::size_t>
last_axis_norm_rank(const semantics::Modules&, const semantics::Function&);

[[nodiscard]] inline bool
is_last_axis_norm(const semantics::Modules& modules, const semantics::Function& function) {
    return last_axis_norm_rank(modules, function) == 0;
}

} // namespace proofline::transformation::tensor_ir
