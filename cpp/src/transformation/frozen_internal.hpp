#pragma once

#include "projection_cost.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/transformation/deployment_analysis.hpp"
#include "proofline/transformation/frozen.hpp"

#include <functional>
#include <unordered_map>

namespace proofline::transformation::deploy::weights_detail {

// The call edge supplies substitutions, including intermediate container
// slots which have no independent lexical IDs. Only specialize quoted ports.
using Actuals = semantics::Attributes;

using Matrix = machine::ProjectionMatrix;

struct Estimate {
    machine::Cost baseline, cached;
};

[[nodiscard]] std::optional<Matrix> matrix(const semantics::Term&, const Actuals&);
[[nodiscard]] std::optional<Estimate> per_invocation(
    const Analysis&,
    const std::string& symbol,
    frozen::Plan&,
    const std::function<std::optional<Estimate>(const Actuals&)>&
);

// One def-use index per reachable function serves all frozen-state recipes.
// Logical terms own caller identities; the computation supplies bound ports.
struct Body {
    const Analysis& analysis;
    const semantics::Function& function;
    const semantics::Computation& computation;
    const semantics::Definitions& terms;
    const DefUse& edges;

    Body(const Analysis&, const semantics::Function&);
    [[nodiscard]] const semantics::Term& at(Id) const;

    [[nodiscard]] std::span<const semantics::Term* const>
    uses(Id id) const {
        return edges.users(id);
    }

    [[nodiscard]] bool composable(std::span<const Id>) const;
};

class Bodies {
public:
    explicit Bodies(const Analysis&);
    [[nodiscard]] const Body& get(const semantics::Function&);

private:
    const Analysis& analysis_;
    std::unordered_map<std::string_view, Body> bodies_;
};

void fold(const Analysis&, Bodies&, frozen::Plans&);
void merge(const Analysis&, Bodies&, frozen::Plans&);
void pack(const Analysis&, Bodies&, frozen::Plans&);

struct ProjectionUse {
    const semantics::Term* term;
    semantics::Projection ports;
};

} // namespace proofline::transformation::deploy::weights_detail
