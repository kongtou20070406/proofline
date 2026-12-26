#pragma once

#include "proofline/semantics/computation.hpp"
#include "proofline/transformation/edit_policy.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/rewrites.hpp"
#include "proofline/transformation/standard_pattern.hpp"
#include "proofline/transformation/tensor_launch.hpp"

namespace proofline::transformation::tensor_ir {

using semantics::Id;

// Each instruction has one SSA result (possibly an aggregate). Result IDs
// survive edits to their implementation; origins point into the caller's
// SSA after helper expansion. InlineSite resolves those IDs back to source.
// Storage versions are local to this scheduling block.
struct Instruction {
    semantics::Term term;
    std::vector<Id> origins;
    Id storage{};
    std::size_t version{};
    std::vector<std::size_t> input_versions;
    std::vector<Id> fences;
};

// A lexical scope can resume after a conditional/loop. Give each consecutive
// straight-line run its own scheduling block. Captures/exports are explicit;
// adjacency of runs does not imply fall-through between sibling branches.
struct Block {
    Id scope{};
    std::vector<Id> arguments, outputs;
    std::vector<Instruction> instructions;
    std::vector<Launch> launches;
};

enum class Action { Reuse, Reassociate, Erase };

[[nodiscard]] std::string_view name(Action action);

struct Edit {
    Action action;
    std::vector<Id> before, after;
    double original_work{}, replacement_work{};
    // The same ordered slots drive SSA materialization and source rendering.
    std::vector<compiler::Edge> products;
};

// Argument and result pairs map callee SSA IDs to expanded caller IDs.
// The callee's return value keeps the original call ID. The source program
// remains the reference path if the proposed specialization does not apply.
struct InlineSite {
    Id call;
    std::string target;
    std::vector<std::pair<Id, Id>> arguments, results;
    std::vector<std::string> requirements;
};

struct Function {
    std::string symbol;
    std::vector<semantics::Block> scopes;
    std::vector<Block> blocks;
    std::vector<Id> outputs;
    std::vector<Edit> edits;
    std::vector<InlineSite> inlines;
    std::vector<machine::Decision> decisions;
    std::vector<rewrites::ProductOrders> product_orders;
    // The logical instructions record observable calls. The computational
    // projection exposes their math under the original invocation contract.
    semantics::Computation computation;
    std::vector<Block> expanded;
    std::vector<StandardPattern> patterns;

    [[nodiscard]] const std::vector<Block>&
    compute_blocks() const {
        return expanded.empty() ? blocks : expanded;
    }
};

struct Module {
    std::vector<Function> functions;
};

[[nodiscard]] Function
optimize_function(const semantics::Function& function, const rewrites::RewritePolicy& policy = {});

[[nodiscard]] Module
optimize(const semantics::Program& program, const rewrites::RewritePolicy& policy = {});

[[nodiscard]] Function optimize_function(
    const semantics::Function& function,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
);

[[nodiscard]] Module optimize(
    const semantics::Program& program,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
);

} // namespace proofline::transformation::tensor_ir
