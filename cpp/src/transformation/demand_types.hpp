#pragma once

#include "proofline/transformation/deployment_analysis.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::tail {

// Price the original definition on one ordinary call edge. The caller's
// bindings stay in the cost query; the function and its SSA are shared.
struct BoundCall {
    const semantics::Function& fn;
    const semantics::FunctionFacts& facts;
    // A standard-pattern quote may read only two values of a large shared
    // body. Specialize those slots on demand and retain stable references.
    mutable std::unordered_map<Id, semantics::ValueType> actuals;
    semantics::Attributes bindings;
    semantics::InputTypes members;
    std::size_t count{1};
    bool exact{true};
    bool linked_terms{};

    [[nodiscard]] const semantics::ValueType&
    type(const semantics::Term& term) const {
        if (linked_terms)
            return term.type;
        if (const auto it = actuals.find(term.id); it != actuals.end())
            return it->second;
        const auto found = facts.facts.find(term.id);
        if (found == facts.facts.end())
            return term.type;
        if (bindings.empty())
            return found->second.type;
        return actuals
            .emplace(term.id, semantics::workload::specialize(found->second.type, bindings))
            .first->second;
    }

    [[nodiscard]] std::optional<BoundCall> callee(
        const Analysis& analysis,
        Id origin,
        std::string_view target,
        std::optional<std::size_t> ordinal = {}
    ) const;

    [[nodiscard]] std::optional<BoundCall>
    callee(const Analysis& analysis, const semantics::Term& call) const {
        return callee(analysis, call.id, call.target);
    }

    // Shape, layout and scalar transfer belong to linkage. A cost query
    // specializes the existing result rather than reinterpreting a helper.
    [[nodiscard]] semantics::TensorFacts
    value(const semantics::Term& term) const {
        const auto it = facts.facts.find(term.id);
        if (it == facts.facts.end())
            return term.op == "constant" ? semantics::infer_tensor(term, {})
                                         : semantics::TensorFacts{.type = type(term)};
        const auto& original = it->second;
        semantics::TensorFacts result{
            .type = type(term),
            .dimensions = original.dimensions,
            .scalar = original.scalar
        };
        if (!bindings.empty()) {
            if (result.scalar)
                result.scalar = semantics::workload::substitute(*result.scalar, bindings);
            if (result.dimensions)
                for (auto& dim : *result.dimensions)
                    dim = semantics::workload::substitute(dim, bindings);
        }
        return result;
    }
};

namespace invocation_detail {

inline BoundCall
at(const semantics::Function& fn,
   const semantics::FunctionFacts& facts,
   const semantics::CallEdge& edge,
   const semantics::Attributes& parent = {}) {
    auto bindings = semantics::edge_bindings(facts, edge, parent);
    auto members = edge.members;
    if (!parent.empty())
        for (auto& [_, type] : members)
            type = semantics::workload::specialize(std::move(type), parent);
    return {fn, facts, {}, std::move(bindings), std::move(members)};
}

} // namespace invocation_detail

inline std::optional<BoundCall>
BoundCall::callee(
    const Analysis& analysis,
    Id origin,
    std::string_view target,
    std::optional<std::size_t> ordinal
) const {
    const auto calls = analysis.invocations(target);
    const auto edge = std::ranges::find_if(calls, [&](const Invocation& candidate) {
        return candidate.edge->caller == fn.symbol
               && candidate.edge->source_site() == origin
               && candidate.edge->ordinal == ordinal
               && !candidate.edge->recursive;
    });
    if (edge == calls.end() || !edge->summary)
        return {};
    const auto* definition = analysis.linked_function(target);
    if (!definition)
        return {};
    return invocation_detail::at(*definition, *edge->summary, *edge->edge, bindings);
}

[[nodiscard]] inline std::vector<BoundCall>
bound_calls(const Analysis& context, const semantics::Function& fn) {
    const auto* summary = context.summary(fn.symbol);
    if (!summary)
        return {};
    std::vector<BoundCall> result;
    for (const auto& call : context.invocations(fn.symbol)) {
        auto& concrete = result.emplace_back(invocation_detail::at(fn, *summary, *call.edge));
        concrete.count = call.count;
        concrete.exact = call.exact;
    }
    if (result.empty())
        result.push_back({fn, *summary, {}, summary->bindings, summary->members, 1, true, true});
    return result;
}

} // namespace proofline::transformation::deploy::tail
