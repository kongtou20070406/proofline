#pragma once

#include "proofline/semantics/semantic_program.hpp"
#include "proofline/transformation/machine_plan.hpp"

#include <cstdint>
#include <set>
#include <variant>

namespace proofline::transformation::deploy {
struct Analysis;
}

namespace proofline::transformation::deploy::tail {

using semantics::Id;

// start/stop/step are Python clipping bounds. An explicit count describes
// a rank-dropping select, a preserving narrow or a singleton gather.
struct RowRange {
    Id source;
    std::optional<std::int64_t> start, stop;
    std::int64_t step{1};
    std::optional<std::int64_t> count;
    std::string parameter;
    bool gather{}, replace_gather{};
};

enum class RowForm { Slice, Select, Narrow, Gather };

// Keep the row domain independent of the source occurrence that will carry
// it. An explicit axis depends on rank; an ellipsis is end-relative.
struct Selection {
    RowRange range;
    RowForm form;
    std::size_t component{};
    int axis{-2};
    std::size_t rank{};
    bool rank_sensitive{};
    std::optional<std::int64_t> offset;
    std::size_t suffix{};

    [[nodiscard]] bool
    dynamic() const {
        return !range.parameter.empty();
    }
};

struct RowCosts {
    machine::Cost original;
    std::optional<machine::Cost> pushdown, attention;
    std::string explanation;
};

// A backward demand follows use edges, not syntax spans. IDs are local to the
// named function in the original revision. The source backend decides
// where a use can be rewritten and how to spell the original fallback.
struct Predicate {
    Id value;
    std::optional<Id> literal;
    bool inverted;
};

struct Frontier {
    Id producer;
    std::size_t input_rank{};
    std::vector<Predicate> predicates;
};

// Propagating the same requested count through several functions never
// creates a new function identity. A loop carries it on its last visit.
struct Forward {
    Id call;
    std::string target;
    std::optional<Id> loop;
};

struct Residual {
    Id consumer;
    std::size_t operand;
    std::size_t rank;
};

struct Query {
    Id call;
    std::size_t rank;
};

struct Resize {
    Id reshape;
    std::size_t operand;
    std::optional<std::size_t> component;
};

struct Crop {
    Id join;
    Id other;
    std::size_t rank;
};

using Action = std::variant<Forward, Residual, Query, Resize, Crop>;

struct Flow {
    std::vector<Action> actions;
};

struct Demand {
    std::string symbol;
    Id item;
    Selection rows;
    std::optional<Frontier> pushdown, attention;
    std::map<std::string, Flow, std::less<>> propagation;
    std::vector<Id> origins;
    std::optional<RowCosts> costs;
};

// Every panel width is priced on the same invocation set. The caller-visible
// output is common to direct and streamed implementations.
struct PanelChoice {
    std::size_t rows;
    machine::Cost cost;
};

struct Stream {
    std::string symbol;
    Id output;
    std::vector<Id> origins;
    std::set<std::size_t> ranks;
    machine::Cost original;
    std::vector<PanelChoice> alternatives;
};

struct Plans {
    std::vector<Demand> demands;
    std::vector<Stream> streams;
};

[[nodiscard]] Plans plan(const Analysis&);

} // namespace proofline::transformation::deploy::tail
