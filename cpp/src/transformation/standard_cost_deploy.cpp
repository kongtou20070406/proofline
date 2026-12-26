#include "standard_cost.hpp"

#include "demand_types.hpp"
#include "proofline/transformation/deployment.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {
using tensor_ir::StandardPattern;
namespace pricing = graph_fusion::standard_cost;

pricing::Quote
quote(
    const StandardPattern& pattern,
    const graph_fusion::Options& options,
    const graph_fusion::Kernel* kernel,
    const semantics::Definitions& terms,
    const tail::BoundCall& call
) {
    pricing::Invocation invocation;
    invocation.host = &call.fn;
    invocation.inputs.reserve(pattern.inputs.size());
    invocation.steps.reserve(pattern.members.size());
    for (const Id id : pattern.inputs) {
        const auto term = terms.find(id);
        if (term == terms.end())
            return pricing::Unpriced{};
        invocation.inputs.push_back(&call.type(*term->second));
    }
    for (const Id id : pattern.members) {
        const auto term = terms.find(id);
        if (term == terms.end())
            return pricing::Unpriced{};
        invocation.steps.push_back({*term->second, call.type(*term->second)});
    }
    return pricing::quote(invocation, pattern, options, kernel);
}
} // namespace

bool
price_standard(
    const Analysis& analysis,
    std::string_view symbol,
    const StandardPattern& pattern,
    const graph_fusion::Kernel* kernel,
    Family& family
) {
    const semantics::Function* fn = analysis.linked_function(symbol);
    if (!fn)
        return true;
    // The physical quote already includes all visits. Only lexical lifetime
    // changes (including a helper's locals) can alter a complete quote here.
    if (family.original
        && family.alternatives.back().cost
        && pattern.absorbed_calls.empty()
        && std::ranges::none_of(pattern.members, [&](Id id) {
               return id != pattern.root && !semantics::local_binding(*fn, id).empty();
           }))
        return true;
    const auto& terms = analysis.definitions(*fn);
    const graph_fusion::Options options = analysis.options(symbol);
    auto estimate = pricing::aggregate(
        tail::bound_calls(analysis, *fn),
        [&](const tail::BoundCall& call) { return quote(pattern, options, kernel, terms, call); },
        analysis.settings.dispatch == Dispatch::Static
    );
    if (auto* costs = std::get_if<pricing::Costs>(&estimate)) {
        family.original = std::move(costs->original);
        family.alternatives.back().cost = std::move(costs->replacement);
    }
    return !std::holds_alternative<pricing::Unsupported>(estimate);
}

} // namespace proofline::transformation::deploy
