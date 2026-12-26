#pragma once

#include "train_retention.hpp"

#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {

// One execution of a container. A direct invocation consumes its input;
// a loop body reads the carried version, which can differ from the value
// entering the loop. The original term owns the module's call effects.
struct StackUse {
    semantics::Member group;
    Stack flow;
};

struct StackTape {
    std::vector<Block> blocks;
    semantics::ValueType output;
};

struct Chain {
    Cut cut;
    std::vector<Block> blocks;
};

// Checkpoints at a callsite include every invocation below that call. Walk
// the linker's callee-first list in reverse and claim only accepted cuts.
class Coverage {
public:
    explicit Coverage(const semantics::Linkage& linked);

    [[nodiscard]] bool
    contains(const Cut& cut) const {
        return covered_.contains(cut.symbol);
    }

    void claim(const Cut& cut);

private:
    using Targets = std::unordered_multimap<semantics::Id, std::string_view>;
    std::unordered_map<std::string_view, Targets> calls_;
    std::unordered_set<std::string_view> covered_;
};

// Discover a chain on the original forward, before scheduling replay.
// The same dataflow and storage analysis applies at every invocation.
class ActivationGraph {
public:
    ActivationGraph(
        const deploy::Analysis&,
        const semantics::Function&,
        const semantics::FunctionFacts& summary,
        const semantics::FunctionFacts& receiver
    );

    [[nodiscard]] std::span<const StackUse>
    stacks() const {
        return stacks_;
    }

    [[nodiscard]] std::optional<StackTape>
    stack(const StackUse&, const semantics::ValueType& input) const;
    [[nodiscard]] bool adjacent(const Stack& first, const Stack& second) const;
    [[nodiscard]] std::vector<Chain> regions(
        const std::unordered_set<semantics::Id>& claimed,
        const std::map<semantics::Id, semantics::ValueType>& actuals
    ) const;

    const semantics::Function& function;
    const semantics::FunctionFacts& facts;
    const semantics::FunctionFacts& receiver;
    const semantics::Definitions& definitions;

private:
    const deploy::Analysis& ctx_;
    // Reader ID -> immediate input IDs whose storage a later write can change.
    std::unordered_map<semantics::Id, std::unordered_set<semantics::Id>> overwritten_;
    std::vector<StackUse> stacks_;
    const deploy::DefUse& edges_;

    void partition(
        std::span<const semantics::Id> steps,
        const std::map<semantics::Id, semantics::ValueType>& actuals,
        std::vector<Chain>& chains
    ) const;
};

} // namespace proofline::transformation::train_memory
