#pragma once

#include "proofline/semantics/refinement.hpp"
#include "proofline/semantics/semantic_program.hpp"
#include "proofline/semantics/tensor_facts.hpp"

namespace proofline::semantics {

class Modules;

using InputTypes = std::map<std::string, ValueType>;

struct LinkRequest {
    // A model selects its forward method. Empty selects every definition.
    std::string entry;
    InputTypes inputs;
    // Workload facts specialize this projection, not the saved definitions.
    // State keys can name a declaration (pkg.Layer.W), an entry-relative
    // receiver path (first.W), or an unambiguous member (W).
    InputTypes members;
    Attributes bindings;

    bool operator==(const LinkRequest&) const = default;
};

struct FunctionFacts {
    std::string symbol;
    InputTypes inputs;
    Attributes bindings;
    std::map<Id, TensorFacts> facts;
    InputTypes members;
    // Intermediate results at a Sequential call, indexed in execution
    // order up to the first child whose output shape is unknown.
    std::map<Id, std::vector<TensorFacts>> slots;
    // Workload projection and facts that hold independently of its bindings.
    // Only the latter can erase a guard from a reusable source export.
    Refinements refinements, invariants;
};

struct CallEdge {
    std::string caller;
    Id site{};
    std::string target, receiver;
    SourceSpan location;
    bool recursive{};
    std::string original_target;
    InputTypes inputs;
    Attributes bindings;
    InputTypes members;
    // Implicit module invocations in a container have their own event IDs,
    // distinct from tensor results. The enclosing term supplies the source
    // address; ordinal indexes the flattened computational sequence.
    std::optional<Id> origin;
    std::optional<std::size_t> ordinal;
    // A runtime-selected child of a container has a reachable body but no
    // known position, multiplicity, operand shape or guaranteed execution.
    bool possible{};

    [[nodiscard]] Id
    source_site() const {
        return origin.value_or(site);
    }
};

// A loop over module slots can invoke a shared definition more often
// than it owns distinct states. Both counts refer to the same call edge.
struct Invocation {
    const CallEdge* edge;
    const FunctionFacts* summary;
    std::size_t count, owners;
    bool exact;
};

// One body per definition. Per-site bindings live on ordinary call edges,
// never in copies of the callee. Facts are a projection, not symbol identity.
struct Linkage {
    Program program;
    std::vector<std::string> roots;
    std::vector<FunctionFacts> functions;
    std::vector<CallEdge> calls;
};

[[nodiscard]] Linkage link_program(const Program& program, const LinkRequest& request = {});

// Price the original terms at one call without relinking, cloning the body,
// or adding a call-string identity to any semantic value.
[[nodiscard]] std::map<Id, ValueType>
edge_types(const FunctionFacts& summary, const CallEdge& edge);
// The same substitutions apply to projected values, including intermediate
// slots introduced after linkage. Compute the environment once per edge.
[[nodiscard]] Attributes edge_bindings(const FunctionFacts& summary, const CallEdge& edge);
[[nodiscard]] Attributes
edge_bindings(const FunctionFacts& summary, const CallEdge& edge, const Attributes& parent);

namespace workload {
// A direct use occurs once, while an iteration over module slots takes the
// instantiated container length. Conditional calls have no exact count.
[[nodiscard]] std::optional<std::size_t> multiplicity(
    const Modules& modules,
    const Function& caller,
    const FunctionFacts& summary,
    const CallEdge& edge
);
// Reuse the linker's constructor environment for layers nested in containers.
[[nodiscard]] std::string substitute(std::string_view text, const Attributes& bindings);
[[nodiscard]] ValueType specialize(ValueType type, const Attributes& bindings);
[[nodiscard]] Member
instantiate(Member field, const Attributes& bindings, const InputTypes& members);
// The receiver already has its caller's substitutions. Apply its supplied
// and default arguments, including inherited constructors, even for nested
// modules without an explicit forward edge.
[[nodiscard]] FunctionFacts
bind_module(const Modules& modules, const Member& receiver, const FunctionFacts& caller);
[[nodiscard]] std::optional<Member> resolve(
    const Modules& modules,
    std::string_view owner,
    std::string_view path,
    const FunctionFacts& caller
);
[[nodiscard]] std::optional<std::vector<Member>> children(
    const Modules& modules,
    std::string_view owner,
    const Member& resolved_group,
    const FunctionFacts& caller
);
} // namespace workload

} // namespace proofline::semantics
