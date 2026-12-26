#pragma once

#include "proofline/semantics/projection.hpp"
#include "proofline/transformation/machine_plan.hpp"

#include <array>
#include <map>
#include <variant>

namespace proofline::transformation::deploy {
struct Analysis;
}

namespace proofline::transformation::products {

using semantics::Id;

// A two-product rotation never changes the order of its three factors.
// The inner result keeps its ID, including when a helper supplies it.
struct Order {
    Id root, inner;
    std::array<Id, 3> inputs;
    bool left; // Association in the original definition.

    [[nodiscard]] std::array<Id, 2>
    first_operands() const {
        return {inputs[left ? 1 : 0], inputs[left ? 2 : 1]};
    }

    [[nodiscard]] std::array<Id, 2>
    last_operands() const {
        return left ? std::array{inputs[0], inner} : std::array{inner, inputs[2]};
    }

    [[nodiscard]] std::array<semantics::Term, 2>
    terms(const semantics::Definitions&, bool alternate) const;
};

using Axes = std::vector<compiler::Dimension>;
using ShapeKey = std::vector<Axes>;
using Steps = std::vector<compiler::Edge>;

// Members start at the outer product. Leaves are operand occurrences,
// not a set: a repeated operand occupies a separate position each time.
struct Tree {
    std::vector<Id> members, inputs;
    Steps original;

    [[nodiscard]] std::optional<Order>
    rotation() const {
        if (members.size() != 2)
            return {};
        return Order{
            members[0],
            members[1],
            {inputs[0], inputs[1], inputs[2]},
            original.front().first == 0
        };
    }
};

struct Fixed {
    Steps steps;
};

struct Adaptive {};

struct Schedule {
    Steps steps;
    std::vector<ShapeKey> shapes;
};

struct Linked {
    // Keep broadcast prefixes: equal flattened shapes need not own the
    // same storage. A miss evaluates the original association.
    std::vector<Schedule> groups;
};

// Batch-specific overrides precede ordinary four-axis observations.
// Work follows the matrix-chain solver's tie break; Improve retains the
// original on ties. The distinction matters for pinned and measured sites.
enum class Rule { Original, Alternate, Improve, Work, Other };

struct Predicate {
    Rule fallback;
    std::map<Axes, bool> overrides;
};

using Selection = std::variant<Fixed, Linked, Predicate, Adaptive>;

struct Quote {
    double gain{};
    std::optional<double> saving_us;
    std::optional<machine::Cost> original, cost;
    bool requested{};
};

// Static product forests are already priced by tensor IR. These plans
// describe only unresolved chains, before any choice of source spelling.
struct Plan {
    std::string symbol, site;
    Tree tree;
    semantics::MatrixForm form;
    bool rank_two{};
    std::vector<Id> absorbed_calls;
    Selection selection;
    Quote quote;
};

using Plans = std::vector<Plan>;
[[nodiscard]] Plans plan(const deploy::Analysis&);

} // namespace proofline::transformation::products
