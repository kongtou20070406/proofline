#pragma once

#include "demand_rows.hpp"

#include <set>

namespace proofline::transformation::deploy::tail {

// Keep the cost cut identical to the edit cut. "outer" is the row-local
// chain that can also be narrowed without changing the last attention call.
// The inner part includes only the selected final iteration, never all layers.
struct Region {
    struct Body {
        std::set<Id> active;
        std::map<Id, Id> attention; // head merge or branch result -> SDPA
    };

    std::map<std::string_view, Body> inner;
    std::set<Id> outer;
};

[[nodiscard]] std::optional<RowCosts>
price(const Analysis&, const semantics::Function&, const Region&, const RowRange&);

struct BoundCall;

// Explicit row-separable functions use their original tensor terms. A
// loop over constructor-defined Sequential slots supplies the missing
// operator list, with one body for any number of identical slots.
struct RowLayer {
    std::string op;
    std::size_t width{}; // Zero preserves the incoming feature dimension.
    bool end_of_slot{};
};

struct RowProgram {
    std::vector<RowLayer> layers;
    std::size_t repetitions{1};
};

// A visit fixes tensor widths, lifetimes and all non-row axes. Panel
// search then varies the row extent alone. Carry operation shapes, not a
// pre-scaled latency: GEMM occupancy and traffic can change with each cut.
struct RowSchedule {
    using Size = std::size_t;

    struct Projection {
        Size rows_per_panel, input, output, batches;
    };

    struct Map {
        double work, traffic, fixed_traffic, workspace;
    };

    // A non-row kernel (e.g. SDPA with full K/V) has its own cost law.
    // These only occur on a fixed demand, never a streamed panel.
    struct Fixed {
        Size index;
    };

    using Operation = std::variant<Projection, Map, Fixed>;

    struct Step {
        Operation op;
        Size rows;
        double bytes;
        Size last;
        // Borrow the matching rate from this workload's format table.
        const machine::Target* rate;
    };

    std::vector<Step> steps;
    std::vector<machine::Cost> fixed;
    Size result{}, selected{};
    double result_bytes{};

    [[nodiscard]] machine::Cost price(const machine::Target&, Size panel = 0) const;
};

[[nodiscard]] std::optional<RowSchedule> schedule_rows(
    const Analysis&,
    const BoundCall&,
    const RowProgram&,
    const semantics::ValueType& input,
    std::size_t rows
);

} // namespace proofline::transformation::deploy::tail
