#pragma once

#include "proofline/semantics/semantic_program.hpp"
#include "proofline/transformation/machine_plan.hpp"

namespace proofline::transformation::deploy {

struct Analysis;

namespace decoding {

using semantics::Id;

// The sampling loop belongs to the caller, which can be outside the linked
// forward closure. The iteration space is an SSA value evaluated once. A
// finite context bound is an invariant argument, scalar field or constant.
struct Generation {
    std::string symbol;
    Id loop, call, steps;
    std::string sequence, window;
    bool selects_last{};
};

// The read of a historical tensor occurs at a particular use, before head
// expansion or permutation. Its producer may also have other consumers.
struct Lane {
    Id raw, user, projection;
    std::size_t operand{};
};

struct Attention {
    std::string symbol;
    Id call;
    Lane query, key, value;
    std::string predicate;
    bool grouped{};
};

// Each position depends on the absolute token coordinate. A growing range
// labels a learned embedding; a table read follows the cursor on its time axis.
enum class Coordinate { Range, Table };

struct Position {
    Id source;
    Coordinate kind;
    std::size_t axis{};
};

enum class Strategy { Compact, Graph };

struct Alternative {
    Strategy strategy;
    std::optional<machine::Cost> cost;
    bool time_unknown{};
};

// Stable local IDs refer to the named functions in the semantic program.
// No syntax, object address or request state travels with a physical choice.
struct Request {
    std::string symbol, block;
    Id layer, invoke;
    Generation generation;
    Attention attention;
    std::vector<Position> positions;
    std::optional<machine::Cost> original;
    std::vector<Alternative> alternatives;
    // Index lists need resident device inputs during capture. A private
    // singleton may instead become a rank-preserving view on this axis.
    std::vector<std::pair<Id, std::optional<int>>> gathers;
};

using Requests = std::vector<Request>;
[[nodiscard]] std::string_view name(Strategy strategy);
[[nodiscard]] Requests requests(const Analysis&);

} // namespace decoding
} // namespace proofline::transformation::deploy
