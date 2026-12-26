#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <span>
#include <unordered_map>
#include <variant>

namespace proofline::semantics {

// This catalog names the tensor operation performed by a framework module.
// The invocation remains a distinct event, including its original effects.
[[nodiscard]] std::string_view module_op(std::string_view target);

// A static container executes its children in this order. The same addresses
// are used for querying state, shape transfer and composing nested regions.
[[nodiscard]] std::optional<std::size_t> sequence_size(const Member& group);
[[nodiscard]] std::string sequence_slot(std::string_view name, std::size_t index);

struct ModuleOccurrence {
    const Member* field;
    std::string member;
};

// Borrows a single revision. Direct declarations shadow inherited ones;
// following a dotted address traverses model identities rather than syntax.
class Modules {
public:
    explicit Modules(const Program& program);
    Modules(std::span<const Function> functions, std::span<const Model> models);
    [[nodiscard]] const Model* model(std::string_view symbol) const;
    [[nodiscard]] const Function* function(std::string_view symbol) const;
    [[nodiscard]] const Function* method(std::string_view owner, std::string_view name) const;
    [[nodiscard]] const Term* delegation(const Function& forward) const;
    [[nodiscard]] std::span<const Member* const> declarations(std::string_view owner) const;
    [[nodiscard]] const Member* field(std::string_view owner, std::string_view name) const;
    [[nodiscard]] const Member* prefix(std::string_view owner, std::string_view& path) const;
    [[nodiscard]] const Member* member(std::string_view owner, std::string_view name) const;
    [[nodiscard]] const Member* repeated(std::string_view owner, const Member& group) const;
    [[nodiscard]] std::optional<std::vector<const Member*>>
    children(std::string_view owner, const Member& group) const;
    [[nodiscard]] std::optional<std::vector<const Member*>>
    leaves(std::string_view owner, const Member& group) const;
    [[nodiscard]] std::optional<std::vector<ModuleOccurrence>>
    occurrences(std::string_view owner, const Member& group) const;

private:
    struct Definition {
        const Model* model;
        std::unordered_map<std::string_view, const Member*> names;
        std::vector<const Member*> members;
    };

    std::unordered_map<std::string_view, Definition> models_;
    std::unordered_map<std::string_view, const Function*> functions_;
    std::unordered_map<std::string_view, const Term*> delegated_;
    std::unordered_map<const Member*, std::string_view> owners_;
};

// State shape and activation behavior are properties of the instantiated
// declaration. State roles enumerate possible slots, module_state resolves
// optional slots (bias, elementwise affine, tracked statistics) per instance.
[[nodiscard]] std::span<const std::string_view> state_roles(const Member& field);
[[nodiscard]] std::optional<bool> state_present(const Member& field, std::string_view role);
[[nodiscard]] std::optional<ValueType> module_state(const Member& field, std::string_view role);

enum class ModuleInput { Read, Alias, Write, Unknown };
// The one-argument form describes evaluation mode.
[[nodiscard]] ModuleInput module_input(const Member& field);
[[nodiscard]] ModuleInput module_input(const Member& field, bool training);

struct FunctionFacts;

// A chain only exposes mutations up to its first allocating operation.
// The optional workload specializes constructor arguments for one analysis;
// reusable bindings can instead query the declared input relationship.
[[nodiscard]] ModuleInput module_input(
    const Modules& modules,
    std::string_view owner,
    const Member& field,
    bool training = false,
    const FunctionFacts* facts = nullptr
);

// The tensor body can mutate state independently of the caller's input.
// The enclosing logical call retains its observable dispatch separately.
[[nodiscard]] Effect module_effect(const Member& field, bool training);

struct Container {
    std::string member, receiver;
    std::size_t size{};
    // Half-open range of flattened computation steps, including descendants.
    std::size_t begin{}, end{};
    std::string implementation;
};

// A transparent call through a user module can expose the child's tensor
// operation. The wrapper is still invoked on the reference path and may
// have its own subclass, monkey patches, hooks or training state.
struct Wrapper {
    std::string member, receiver, target, forward;
};

struct ModuleCall {
    Id origin{};
    std::string member, receiver, target;
    Effect effect = Effect::Opaque;
    std::vector<Id> inputs, steps;
    std::vector<Container> containers;
};

using Observation = std::variant<std::monostate, bool, std::int64_t, double, std::string, Shape>;

struct ModuleStep {
    Id id{}, origin{};
    std::string member, receiver, target, op;
    Attributes attributes;
    std::vector<Id> inputs;
    std::map<std::string, Observation, std::less<>> observations;
    ValueType type;
    Effect effect = Effect::Opaque;
    std::size_t ordinal{};
    std::vector<Wrapper> wrappers;
};

// A state read can be explicit (self.up.weight) or implicit in a module
// invocation. The lexical use and the owning state slot have separate names.
enum class StateKind { Parameter, Buffer };

[[nodiscard]] StateKind state_kind(const Member& field, std::string_view role);

struct StateRead {
    Id id{}, origin{};
    StateKind kind = StateKind::Parameter;
    std::string member, receiver, role;
    bool implicit{};
    ValueType type;
    // A user may explicitly read e.g. layer.bias when bias=False. Keep the
    // read as a binding obligation even if no tensor port crosses the cut.
    bool absent{};
};

struct Computation {
    std::map<Id, ModuleCall> calls;
    std::map<Id, ModuleStep> steps;
    std::map<Id, StateRead> states;

    [[nodiscard]] const ModuleCall* call(Id origin) const;
    [[nodiscard]] const ModuleStep* step(Id id) const;
    [[nodiscard]] const StateRead* state(Id id) const;
    [[nodiscard]] Id origin(Id id) const;
    // Expand one invocation into pure math and explicit state reads. The
    // final value keeps the invocation ID for all downstream uses.
    [[nodiscard]] std::vector<Term> expand(const Term& call) const;
};

[[nodiscard]] Computation compute(const Modules& modules, const Function& function);
[[nodiscard]] Computation compute(
    const Modules& modules,
    std::string_view owner,
    std::span<const Term* const> operations,
    Id first_unused,
    const SequenceTypes& sequence_types = {}
);

} // namespace proofline::semantics
