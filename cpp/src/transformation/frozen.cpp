#include "frozen_internal.hpp"
#include "invocation_price.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace weights_detail {
Body::Body(const Analysis& analysis, const semantics::Function& function)
    : analysis(analysis),
      function(function),
      computation(analysis.computation(function)),
      terms(analysis.definitions(function)),
      edges(analysis.def_use(function)) {}

const semantics::Term&
Body::at(Id id) const {
    return edges.at(id);
}

// An intervening observation of the original state can invalidate a
// snapshot even when the data edges alone form an affine expression.
// Covered invocations preserve original dispatch on the live path.
bool
Body::composable(std::span<const Id> members) const {
    const auto [first, last] =
        std::ranges::minmax(members, {}, [&](Id id) { return terms.at(id); });
    const auto* begin = terms.at(first);
    const auto* end = terms.at(last);
    for (const auto* term = begin; term <= end; ++term) {
        if (term->block != begin->block
            || !term->writes.empty()
            || !term->dependencies.empty()
            || term->effect == semantics::Effect::Write)
            return false;
        if (term->effect != semantics::Effect::Pure
            && !computation.state(term->id)
            && !std::ranges::contains(members, term->id))
            return false;
    }
    return true;
}

Bodies::Bodies(const Analysis& analysis)
    : analysis_(analysis) {}

const Body&
Bodies::get(const semantics::Function& original) {
    const auto& fn = analysis_.effective_function(original);
    return bodies_.try_emplace(fn.symbol, analysis_, fn).first->second;
}

std::optional<Matrix>
matrix(const semantics::Term& term, const Actuals& actuals) {
    if (actuals.empty())
        return machine::projection_matrix(term.type);
    return machine::projection_matrix(semantics::workload::specialize(term.type, actuals));
}

std::optional<Estimate>
per_invocation(
    const Analysis& ctx,
    const std::string& symbol,
    frozen::Plan& candidate,
    const std::function<std::optional<Estimate>(const Actuals&)>& estimate
) {
    const auto common = estimate({});
    std::size_t calls = 0, owners = 0;
    bool exact = true;
    machine::InvocationPrice baseline, cached;
    for (const Invocation& site : ctx.invocations(symbol)) {
        const auto sample =
            common ? common : estimate(semantics::edge_bindings(*site.summary, *site.edge));
        if (!sample)
            return {};
        baseline.add(sample->baseline, site.count, site.owners);
        cached.add(sample->cached, site.count, site.owners);
        owners += site.owners;
        calls += site.count;
        exact &= site.exact;
    }
    if (!calls)
        return common;
    if (calls > 1)
        candidate.reason += "; mean over " + std::to_string(calls) + " linked calls";
    if (!exact)
        candidate.reason += "; storage per unresolved container slot";
    else if (owners > 1)
        candidate.reason += "; " + std::to_string(owners) + " static receivers";
    return Estimate{baseline.mean(), cached.mean()};
}

} // namespace weights_detail

frozen::Plans
frozen::plan(const Analysis& context) {
    Plans result;
    if (!context.settings.frozen || context.policy.numerics == rewrites::Numerics::Exact)
        return result;
    weights_detail::Bodies bodies(context);
    if (context.policy.eval_batch_norm)
        weights_detail::fold(context, bodies, result);
    weights_detail::merge(context, bodies, result);
    if (context.policy.shared_input)
        weights_detail::pack(context, bodies, result);
    return result;
}

} // namespace proofline::transformation::deploy
