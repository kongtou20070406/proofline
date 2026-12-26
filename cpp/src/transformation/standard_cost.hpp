#pragma once

#include "graph_fusion_kernels.hpp"
#include "invocation_price.hpp"
#include "proofline/transformation/standard_pattern.hpp"

#include <variant>

namespace proofline::transformation::graph_fusion {

// Missing facts leave this physical alternative available for later pricing.
// Only known unsupported geometry precludes the generated implementation.
[[nodiscard]] bool price_standard(
    const Terms&,
    const Terms& reference,
    const tensor_ir::StandardPattern&,
    const Options&,
    const Kernel*,
    Choice&
);

namespace standard_cost {

// The original member graph can differ from scheduled SSA after helper
// expansion or expression reuse. Index that definition once per function.
[[nodiscard]] Terms reference_terms(const tensor_ir::Function&, const Options&);

// An invocation supplies types at the input boundary and each member in
// evaluation order. Host-local lifetimes and helper definitions refine an
// existing cut; they never change its membership.
struct Step {
    const semantics::Term& term;
    const semantics::ValueType& type;
};

struct Invocation {
    std::vector<const semantics::ValueType*> inputs;
    std::vector<Step> steps;
    const semantics::Function* host{};
};

struct Costs {
    machine::Cost original, replacement;
};

struct Unpriced {};

struct Unsupported {};

using Quote = std::variant<Unpriced, Unsupported, Costs>;

[[nodiscard]] Quote
quote(const Invocation&, const tensor_ir::StandardPattern&, const Options&, const Kernel*);

// Price the complete population or keep it symbolic. A mixed set of row
// widths can still use a guarded implementation on the supported visits.
template <typename Range, typename Evaluate>
[[nodiscard]] Quote
aggregate(const Range& visits, Evaluate evaluate, bool require_all = false) {
    machine::InvocationPrice reference, implementation;
    bool unsupported = false, symbolic = false;
    for (const auto& visit : visits) {
        if (!visit.count)
            continue;
        if (!visit.exact) {
            symbolic = true;
            continue;
        }
        const Quote result = evaluate(visit);
        if (const auto* pair = std::get_if<Costs>(&result)) {
            reference.add(pair->original, visit.count);
            implementation.add(pair->replacement, visit.count);
        } else if (std::holds_alternative<Unsupported>(result)) {
            if (require_all)
                return Unsupported{};
            unsupported = true;
        } else {
            symbolic = true;
        }
    }
    if (symbolic)
        return Unpriced{};
    if (unsupported && reference.empty())
        return Unsupported{};
    if (unsupported || reference.empty())
        return Unpriced{};
    return Costs{reference.mean(), implementation.mean()};
}

} // namespace standard_cost
} // namespace proofline::transformation::graph_fusion

namespace proofline::transformation::deploy {

struct Analysis;
struct Family;

[[nodiscard]] bool price_standard(
    const Analysis&,
    std::string_view symbol,
    const tensor_ir::StandardPattern&,
    const graph_fusion::Kernel*,
    Family&
);

} // namespace proofline::transformation::deploy
