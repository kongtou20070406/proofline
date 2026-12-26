#include "proofline/semantics/computation.hpp"

#include "method_lookup.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/normalization.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <algorithm>
#include <charconv>
#include <ranges>
#include <unordered_set>
#include <utility>

namespace proofline::semantics {
namespace {
using Name = std::string_view;
using detail::join;

bool
single_input(const Term& term) {
    return term.inputs.size() == 1
           && !term.attributes.contains("starred")
           && !term.attributes.contains("unbound_operands")
           && !term.alias
           && term.writes.empty();
}

bool
binds_input(const Modules& modules, const Member& field, const Term& term) {
    if (!single_input(term))
        return false;
    if (!term.attributes.contains("keywords"))
        return true;
    Name formal = "input";
    if (const Function* fn = modules.method(field.target, "forward")) {
        const auto names = parameters(*fn);
        if (names.empty())
            return false;
        formal = names.front();
    }
    return argument_slot(term, 0, formal) == 0;
}

// Summarize direct value forwarding once per definition. This is a property
// of the ordered semantic body, not of its Python statements or call sites.
const Term*
delegated_call(const Function& fn) {
    if (fn.owner.empty()
        || !fn.symbol.ends_with(".forward")
        || fn.parameters.size() != 2
        || fn.outputs.size() != 1
        || fn.blocks.size() > 1
        || fn.attributes.contains("decorated")
        || fn.attributes.contains("async")
        || fn.attributes.contains("reflective"))
        return nullptr;
    std::size_t arguments{};
    Id input{};
    const Term* result = nullptr;
    for (const Term& term : fn.terms) {
        if (term.op == "argument") {
            if (++arguments == 2)
                input = term.id;
            continue;
        }
        if (term.op == "return" && term.inputs == fn.outputs)
            continue;
        if (term.op != "call_module"
            || arguments != 2
            || result
            || !single_input(term)
            || !term.dependencies.empty()
            || term.inputs.front() != input
            || term.id != fn.outputs.front()
            || option(term, "member").empty()
            || term.attributes.contains("binding"))
            return nullptr;
        result = &term;
    }
    return result;
}

template <typename Number>
std::optional<Number>
integer(Name text) {
    if (text.empty())
        return {};
    Number value{};
    const char* end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || pos != end)
        return {};
    return value;
}

// A mixed sequence such as [A() for ...] + [B()] has no single wildcard
// declaration. A run owns one declared layer, with concrete state at each
// position. Literal slots are always looked up first.
std::optional<std::size_t>
run_origin(const Member& parent, std::size_t index) {
    constexpr Name prefix{"run."};
    for (auto it = parent.attributes.lower_bound(prefix);
         it != parent.attributes.end() && it->first.starts_with(prefix);
         ++it) {
        const auto start = integer<std::size_t>(Name(it->first).substr(prefix.size()));
        const auto count = integer<std::size_t>(it->second);
        if (start && count && *start <= index && index - *start < *count)
            return *start;
    }
    return {};
}

template <typename Map, typename Key>
const typename Map::mapped_type*
lookup(const Map& map, Key key) {
    const auto found = map.find(key);
    return found == map.end() ? nullptr : &found->second;
}

} // namespace

std::optional<std::size_t>
sequence_size(const Member& group) {
    return integer<std::size_t>(option(group.attributes, "length"));
}

std::string
sequence_slot(Name name, std::size_t index) {
    return std::string(name) + "[" + std::to_string(index) + "]";
}

Modules::Modules(const Program& program)
    : Modules(program.functions, program.models) {}

Modules::Modules(std::span<const Function> functions, std::span<const Model> models) {
    functions_.reserve(functions.size());
    for (const Function& fn : functions) {
        functions_.emplace(fn.symbol, &fn);
        if (const Term* term = delegated_call(fn))
            delegated_.emplace(fn.symbol, term);
    }
    models_.reserve(models.size());
    for (const Model& model : models) {
        models_.emplace(model.symbol, Definition{&model});
        for (const Member& member : model.members)
            owners_.emplace(&member, model.symbol);
    }
    for (auto& [symbol, index] : models_) {
        const auto add = [&](const Model& model) {
            for (const Member& field : model.members)
                if (index.names.emplace(field.name, &field).second)
                    index.members.push_back(&field);
        };
        index.names.reserve(index.model->members.size());
        index.members.reserve(index.model->members.size());
        add(*index.model);
        for (const std::string& base : index.model->mro)
            if (const Model* ancestor = model(base); ancestor && base != symbol)
                add(*ancestor);
    }
}

const Model*
Modules::model(Name symbol) const {
    const Definition* definition = lookup(models_, symbol);
    return definition ? definition->model : nullptr;
}

const Function*
Modules::function(Name symbol) const {
    const auto* result = lookup(functions_, symbol);
    return result ? *result : nullptr;
}

const Function*
Modules::method(Name owner, Name name) const {
    return detail::lookup_method(*this, owner, name);
}

const Term*
Modules::delegation(const Function& forward) const {
    const auto* term = lookup(delegated_, Name(forward.symbol));
    return term ? *term : nullptr;
}

std::span<const Member* const>
Modules::declarations(Name owner) const {
    const Definition* definition = lookup(models_, owner);
    if (definition)
        return definition->members;
    return {};
}

const Member*
Modules::field(Name owner, Name name) const {
    const Definition* definition = lookup(models_, owner);
    if (!definition)
        return nullptr;
    const auto& names = definition->names;
    if (const auto* found = lookup(names, name))
        return *found;
    // A comprehension has one declaration, but each concrete occurrence owns
    // separate state. Match only numeric slot addresses, never dictionary keys.
    if (name.find('[') == Name::npos)
        return nullptr;
    std::string path(name);
    for (std::size_t at = path.find('['); at != Name::npos; at = path.find('[', at + 1)) {
        const std::size_t end = path.find(']', at);
        if (end == Name::npos)
            break;
        const auto index = integer<std::size_t>(Name(path).substr(at + 1, end - at - 1));
        if (!index || names.contains(Name(path).substr(0, end + 1)))
            continue;
        std::string replacement = "*";
        if (const auto* group = lookup(names, Name(path).substr(0, at))) {
            if (const auto count = sequence_size(**group); count && *index >= *count)
                return nullptr;
            if (const auto start = run_origin(**group, *index))
                replacement = std::to_string(*start);
        }
        path.replace(at + 1, end - at - 1, replacement);
        if (const auto* found = lookup(names, path))
            return *found;
    }
    return nullptr;
}

const Member*
Modules::prefix(Name owner, Name& path) const {
    // Test the whole address first: the linker may have instantiated a field
    // with receiver-specific constructor arguments on its actual owner.
    if (const Member* declared = field(owner, path)) {
        path = {};
        return declared;
    }
    for (std::size_t dot = path.find('.'); dot != Name::npos; dot = path.find('.', dot + 1)) {
        if (const Member* parent = field(owner, path.substr(0, dot))) {
            path.remove_prefix(dot + 1);
            return parent;
        }
    }
    return nullptr;
}

const Member*
Modules::member(Name owner, Name name) const {
    while (!name.empty()) {
        const Member* parent = prefix(owner, name);
        if (!parent || name.empty())
            return parent;
        if (parent->kind != "module")
            return nullptr;
        owner = parent->target;
    }
    return nullptr;
}

const Member*
Modules::repeated(Name owner, const Member& group) const {
    if (const Name* declared = lookup(owners_, &group);
        declared && field(owner, group.name) != &group)
        owner = *declared;
    const Name address = find_option(group.attributes, "alias").value_or(group.name);
    return member(owner, std::string(address) + "[*]");
}

std::optional<std::vector<const Member*>>
Modules::children(Name owner, const Member& group) const {
    const auto count = sequence_size(group);
    if (!count)
        return {};
    if (const Name* declared = lookup(owners_, &group);
        declared && field(owner, group.name) != &group)
        owner = *declared;
    std::vector<const Member*> result;
    for (std::size_t index = 0; index < *count; ++index) {
        const Name address = find_option(group.attributes, "alias").value_or(group.name);
        const Member* child = member(owner, sequence_slot(address, index));
        if (!child)
            return {};
        result.push_back(child);
    }
    return result;
}

namespace {
struct Occurrence {
    const Member* field;
    std::string member, receiver;
};

// Use a single traversal for both per-leaf analyses and computation. Paths
// follow *occurrences*: repeated slots share a declaration, not a weight.
template <typename Visit, typename Group, typename Close>
bool
traverse(
    const Modules& modules,
    Name owner,
    Occurrence root,
    Visit visit,
    Group group,
    Close close
) {
    if (module_op(root.field->target) != "sequential") {
        visit(std::move(root));
        return true;
    }
    std::vector<Occurrence> pending;
    std::vector<const Member*> parents;
    std::unordered_set<const Member*> active;
    pending.push_back(std::move(root));
    while (!pending.empty()) {
        Occurrence slot = std::move(pending.back());
        pending.pop_back();
        if (!slot.field) {
            close();
            active.erase(parents.back());
            parents.pop_back();
            continue;
        }
        if (module_op(slot.field->target) != "sequential") {
            visit(std::move(slot));
            continue;
        }
        if (!active.insert(slot.field).second)
            return false; // A recursive container is not a finite composition.
        const auto children = modules.children(owner, *slot.field);
        if (!children)
            return false;
        group(slot, children->size());
        parents.push_back(slot.field);
        pending.push_back({});
        for (std::size_t n = children->size(); n > 0; --n)
            pending.push_back(
                {(*children)[n - 1],
                 slot.member.empty() ? std::string{} : sequence_slot(slot.member, n - 1),
                 slot.receiver.empty() ? std::string{} : sequence_slot(slot.receiver, n - 1)}
            );
    }
    return true;
}
} // namespace

std::optional<std::vector<const Member*>>
Modules::leaves(Name owner, const Member& group) const {
    std::vector<const Member*> result;
    if (!traverse(
            *this,
            owner,
            {&group, {}, {}},
            [&](const Occurrence& slot) { result.push_back(slot.field); },
            [](const Occurrence&, std::size_t) {},
            [] {}
        ))
        return {};
    return result;
}

std::optional<std::vector<ModuleOccurrence>>
Modules::occurrences(Name owner, const Member& group) const {
    std::vector<ModuleOccurrence> result;
    if (!traverse(
            *this,
            owner,
            {&group, group.name, {}},
            [&](Occurrence slot) { result.push_back({slot.field, std::move(slot.member)}); },
            [](const Occurrence&, std::size_t) {},
            [] {}
        ))
        return {};
    return result;
}

const ModuleCall*
Computation::call(Id origin) const {
    return lookup(calls, origin);
}

const ModuleStep*
Computation::step(Id id) const {
    return lookup(steps, id);
}

const StateRead*
Computation::state(Id id) const {
    return lookup(states, id);
}

Id
Computation::origin(Id id) const {
    if (const ModuleStep* layer = step(id))
        return layer->origin;
    if (const StateRead* read = state(id))
        return read->origin;
    return id;
}

namespace {

// These fields are read by the framework at invocation, after construction.
// The projection names their effective values; a source backend can observe
// them without reinterpreting a constructor or re-evaluating its arguments.
bool
observe(ModuleStep& step, const Modules& modules, Name owner, const Member& field) {
    auto& observed = step.observations;
    const Name op = step.op;
    if (op == "gelu") {
        const auto mode = gelu_mode(step.attributes);
        if (!mode)
            return false;
        observed.emplace("approximate", std::string(name(*mode)));
    }
    if (op == "softmax" || op == "log_softmax" || op == "softmin") {
        const auto dim = integer<Id>(option(step.attributes, "dim"));
        if (!dim)
            return false;
        observed.emplace("dim", *dim);
    }
    if (op == "layer_norm" || op == "rms_norm") {
        const auto shape = dimension_list(option(step.attributes, "normalized_shape"));
        if (shape && !shape->empty() && std::ranges::all_of(*shape, [](Name d) {
                return integer<Id>(d).has_value();
            })) {
            observed.emplace("normalized_shape", *shape);
        } else if (one_feature_axis(modules, owner, field)) {
            // The layer fixes the number of trailing axes even when the
            // caller supplies their actual extents at execution time.
            step.attributes["normalized_rank"] = "1";
        } else if (!integer<std::size_t>(option(step.attributes, "normalized_rank"))) {
            return false;
        }
        const auto epsilon = find_option(step.attributes, "eps");
        if (op == "rms_norm" && (!epsilon || *epsilon == "None")) {
            observed.emplace("eps", std::monostate{});
        } else if (const auto value = number(epsilon.value_or("1e-5"))) {
            observed.emplace("eps", *value);
        } else {
            return false;
        }
    }
    const auto signature = constructor_parameters(step.target);
    if (std::ranges::find(signature, "inplace") != signature.end()) {
        const auto inplace = find_option(step.attributes, "inplace").value_or("False");
        if (truth(inplace) != false)
            return false;
        observed.emplace("inplace", false);
    }
    return true;
}

void
inherit(ValueType& type, const ValueType& input) {
    if (type.dtype.empty())
        type.dtype = input.dtype;
    if (type.device.empty())
        type.device = input.device;
}

// The topology and declarations are already resolved. This projection
// contains no source access and never reparses a module invocation. SSA and
// linked-program consumers share the same binding and state identities.
class Project {
public:
    Project(const Modules& modules, Name owner, Id first_unused, const SequenceTypes& types)
        : modules_(modules),
          owner_(owner),
          fresh_(first_unused),
          types_(types) {}

    Computation
    run(std::span<const Term* const> operations) {
        operations_ = operations;
        Id position{};
        for (const Term* term : operations_) {
            if (term->id != position++)
                sparse_.emplace(term->id, term);
            if (term->op == "call_module"
                || (term->op == "call_method" && term->target.ends_with(".forward")))
                invocation(*term);
            else if (
                term->op == "parameter"
                || term->op == "buffer"
                || term->op == "member"
                || term->op == "attribute"
            )
                explicit_state(*term);
        }
        return std::move(result_);
    }

private:
    const Modules& modules_;
    Name owner_;
    Id fresh_;
    const SequenceTypes& types_;
    std::span<const Term* const> operations_;
    Definitions sparse_;
    Computation result_;

    [[nodiscard]] const Term*
    definition(Id id) const {
        if (id >= 0
            && static_cast<std::size_t>(id) < operations_.size()
            && operations_[id]->id == id)
            return operations_[id];
        const auto* term = lookup(sparse_, id);
        return term ? *term : nullptr;
    }

    void
    explicit_state(const Term& term) {
        const Name kind = option(term, "kind");
        const Name role = option(term, "name");
        const bool parameter = term.op == "parameter" || kind == "parameter";
        const bool buffer = term.op == "buffer" || kind == "buffer";
        StateKind category = buffer ? StateKind::Buffer : StateKind::Parameter;
        Name member = option(term, "member");
        const Name receiver = find_option(term, "binding").value_or(term.receiver);
        ValueType type = term.type;
        bool absent = false;
        std::string address;
        if (term.op == "attribute") {
            if (role.empty())
                return;
            // Older images record the module read on the parent rather than
            // the state read. Both describe the same instance and slot.
            if (term.inputs.size() == 1) {
                if (const Term* base = definition(term.inputs.front())) {
                    if (member.empty()) {
                        member = option(*base, "module_slot");
                        if (member.empty() && base->op == "member")
                            member = option(*base, "name");
                    }
                    if (receiver.empty())
                        address = join(base->receiver, member);
                }
            }
            if (member.empty())
                return;
            const Member* field = modules_.member(owner_, member);
            if (field) {
                const auto roles = state_roles(*field);
                absent = std::ranges::find(roles, role) != roles.end()
                         && state_present(*field, role) == false;
                const auto state = module_state(*field, role);
                if (absent) {
                    category = state_kind(*field, role);
                } else if (state) {
                    category = state_kind(*field, role);
                    if (!type.shape)
                        type.shape = state->shape;
                    inherit(type, *state);
                } else if (!parameter && !buffer) {
                    return;
                }
            } else if (!parameter && !buffer) {
                return;
            }
        } else if (!parameter && !buffer) {
            return;
        }
        if (address.empty())
            address = receiver;
        const auto path = join(member, role);
        const auto lexical = term.op != "attribute" && term.attributes.contains("binding")
                                 ? address
                                 : join(address, role);
        result_.states.emplace(
            term.id,
            StateRead{
                term.id,
                term.id,
                category,
                path,
                lexical,
                std::string(role),
                false,
                std::move(type),
                absent
            }
        );
    }

    void
    state(ModuleStep& layer, const Member& field, const ValueType& input) {
        for (const Name role : state_roles(field)) {
            const auto present = state_present(field, role);
            if (!present) {
                // A dynamic flag changes arity. Keep the invocation with
                // its declared effect until a binding determines the flag.
                layer.effect = Effect::Opaque;
                continue;
            }
            if (!*present)
                continue;
            ValueType type = module_state(field, role).value_or(ValueType{});
            if (layer.op != "embedding" && layer.op != "embedding_bag")
                inherit(type, input);
            else if (type.device.empty())
                type.device = input.device;
            const Id id = fresh_++;
            result_.states.emplace(
                id,
                StateRead{
                    id,
                    layer.origin,
                    state_kind(field, role),
                    join(layer.member, role),
                    join(layer.receiver, role),
                    std::string(role),
                    true,
                    std::move(type)
                }
            );
            layer.inputs.push_back(id);
        }
    }

    std::vector<Wrapper>
    delegate(Occurrence& slot) const {
        if (!module_op(slot.field->target).empty())
            return {};
        Occurrence current = slot;
        std::vector<Wrapper> wrappers;
        std::unordered_set<const Function*> active;
        while (module_op(current.field->target).empty()) {
            const Function* fn = modules_.method(current.field->target, "forward");
            if (!fn)
                return {};
            const Term* call = modules_.delegation(*fn);
            if (!call || !active.insert(fn).second)
                return {};
            const Name relative = option(*call, "member");
            const Member* child = modules_.member(current.field->target, relative);
            if (!child || child->kind != "module" || !binds_input(modules_, *child, *call))
                return {};
            wrappers.push_back(
                {current.member, current.receiver, current.field->target, fn->symbol}
            );
            const Name receiver = call->receiver;
            const Name parameter = fn->parameters.front();
            const Name binding = receiver.starts_with(parameter)
                                         && receiver.size() > parameter.size()
                                         && receiver[parameter.size()] == '.'
                                     ? receiver.substr(parameter.size() + 1)
                                     : relative;
            current = {child, join(current.member, relative), join(current.receiver, binding)};
        }
        // A composite body has independent selectable outputs. It keeps its
        // own scheduled region rather than acquiring another caller-specific copy.
        if (module_op(current.field->target) == "sequential")
            return {};
        slot = std::move(current);
        return wrappers;
    }

    void
    invocation(const Term& term) {
        const Name path = option(term, "member");
        const Member* field = modules_.member(owner_, path);
        if (!field || field->kind != "module")
            return;
        const auto name = find_option(term, "binding").value_or(term.receiver);
        ModuleCall call{
            term.id,
            std::string(path),
            std::string(name),
            field->target,
            term.effect,
            term.inputs
        };
        std::vector<Occurrence> slots;
        std::vector<std::size_t> parents;
        if (!traverse(
                modules_,
                owner_,
                {field, call.member, call.receiver},
                [&](Occurrence slot) { slots.push_back(std::move(slot)); },
                [&](const Occurrence& slot, std::size_t count) {
                    parents.push_back(call.containers.size());
                    call.containers.push_back(
                        {slot.member,
                         slot.receiver,
                         count,
                         slots.size(),
                         0,
                         std::string(option(slot.field->attributes, "implementation"))}
                    );
                },
                [&] {
                    call.containers[parents.back()].end = slots.size();
                    parents.pop_back();
                }
            )) {
            call.containers.clear();
            result_.calls.emplace(call.origin, std::move(call));
            return;
        }
        const bool unary = binds_input(modules_, *field, term);
        TensorFacts previous;
        if (!term.inputs.empty())
            if (const Term* input = definition(term.inputs.front()))
                previous.type = input->type;
        call.steps.reserve(slots.size());
        const auto* outputs = lookup(types_, term.id);
        for (Occurrence& slot : slots) {
            std::vector<Wrapper> wrappers = unary ? delegate(slot) : std::vector<Wrapper>{};
            const Member& child = *slot.field;
            const bool last = &slot == &slots.back();
            const Id id = last ? term.id : fresh_++;
            const Name builtin = module_symbol(child.target);
            ModuleStep layer{
                id,
                term.id,
                std::move(slot.member),
                std::move(slot.receiver),
                builtin.empty() ? child.target : std::string(builtin),
                std::string(module_op(child.target)),
                child.attributes
            };
            layer.ordinal = call.steps.size();
            layer.wrappers = std::move(wrappers);
            layer.inputs = call.steps.empty() ? term.inputs : std::vector<Id>{call.steps.back()};
            if (unary) {
                layer.effect = module_effect(child, false);
                if (layer.effect == Effect::Pure
                    && (layer.op.empty() || !observe(layer, modules_, owner_, child)))
                    layer.effect = Effect::Opaque;
                if (last && term.type.shape) {
                    layer.type = term.type;
                } else if (outputs && layer.ordinal < outputs->size()) {
                    layer.type = outputs->at(layer.ordinal);
                } else {
                    const TensorFacts output = infer_module(child, previous);
                    layer.type = output.type;
                }
            }
            // State identity is useful for accounting even on compound,
            // multi-argument and effectful calls without a device lowering.
            state(layer, child, previous.type);
            if (!last)
                previous.type = layer.type;
            else if (!term.type.shape || !unary) {
                if (!unary)
                    layer.type = term.type;
                if (!term.type.dtype.empty())
                    layer.type.dtype = term.type.dtype;
                if (!term.type.device.empty())
                    layer.type.device = term.type.device;
                if (!term.type.layout.empty())
                    layer.type.layout = term.type.layout;
            }
            result_.steps.emplace(id, std::move(layer));
            call.steps.push_back(id);
        }
        result_.calls.emplace(call.origin, std::move(call));
    }
};
} // namespace

Computation
compute(
    const Modules& modules,
    Name owner,
    std::span<const Term* const> operations,
    Id first_unused,
    const SequenceTypes& sequence_types
) {
    return Project(modules, owner, first_unused, sequence_types).run(operations);
}

Computation
compute(const Modules& modules, const Function& function) {
    std::vector<const Term*> operations;
    operations.reserve(function.terms.size());
    Id first_unused{};
    for (const Term& term : function.terms) {
        operations.push_back(&term);
        first_unused = std::max(first_unused, term.id + 1);
    }
    return compute(
        modules,
        receiver_type(function),
        operations,
        first_unused,
        function.sequence_types
    );
}

std::vector<Term>
Computation::expand(const Term& original) const {
    // Registered state is an input to tensor math. Its observable read,
    // including an optional None, stays on the logical instruction.
    if (const StateRead* port = state(original.id);
        port && !port->implicit && (original.op == "attribute" || original.op == "member")) {
        Term read{
            original.id,
            port->kind == StateKind::Buffer ? "buffer" : "parameter",
            {},
            Effect::Pure,
            original.location,
            original.block
        };
        read.alias = original.alias;
        read.dependencies = original.dependencies;
        if (port->absent) {
            read.op = "constant";
            read.attributes = {{"value", "None"}, {"kind", "NoneType"}};
        } else {
            read.type = port->type;
            read.attributes = {{"name", port->member}, {"kind", read.op}};
        }
        std::vector<Term> result;
        result.push_back(std::move(read));
        return result;
    }
    if ((original.op == "attribute" || original.op == "getitem")
        && original.attributes.contains("module_slot")
        && original.effect == Effect::Opaque) {
        Term slot = original;
        slot.op = "member";
        slot.effect = Effect::Pure;
        return {std::move(slot)};
    }
    const ModuleCall* invocation = call(original.id);
    if (!invocation || std::ranges::all_of(invocation->steps, [&](Id id) {
            return steps.at(id).effect == Effect::Opaque;
        }))
        return {};
    std::vector<Term> result;
    result.reserve(
        invocation->steps.size() + steps.at(invocation->steps.front()).inputs.size() - 1
    );
    for (const Id id : invocation->steps) {
        const ModuleStep& step = steps.at(id);
        std::vector<std::string> roles;
        for (const Id input : step.inputs) {
            const StateRead* port = state(input);
            if (!port || !port->implicit || port->origin != original.id)
                continue;
            if (roles.empty()) {
                roles.reserve(step.inputs.size());
                roles.emplace_back("input");
            }
            roles.push_back(port->role);
            const bool buffer = port->kind == StateKind::Buffer;
            Term read{
                input,
                buffer ? "buffer" : "parameter",
                {},
                Effect::Pure,
                original.location,
                original.block
            };
            read.type = port->type;
            read.attributes = {{"name", port->member}, {"kind", read.op}};
            if (!step.ordinal)
                read.dependencies = original.dependencies;
            result.push_back(std::move(read));
        }
        Term term{
            id,
            step.op.empty() ? "call_module" : step.op,
            step.inputs,
            step.effect,
            original.location,
            original.block
        };
        term.type = step.type;
        term.attributes = step.attributes;
        // A schedule token gates the first computation and its state.
        // Later layers depend on it through ordinary activation operands.
        if (!step.ordinal)
            term.dependencies = original.dependencies;
        if (step.effect == Effect::Write) {
            term.alias = step.inputs.front();
            term.writes.push_back(*term.alias);
        } else if (step.effect == Effect::State) {
            for (const Id input : step.inputs)
                if (const StateRead* port = state(input);
                    port
                    && port->implicit
                    && port->origin == original.id
                    && writes_state(step.op, port->role, false))
                    term.writes.push_back(input);
        } else if (eval_identity(step.op)) {
            term.alias = step.inputs.front();
        }
        // Tensor roles need not be adjacent in the functional signature:
        // layer_norm omits its scalar shape; batch_norm orders statistics
        // before optional affine parameters.
        if (!roles.empty())
            assign_operand_roles(term, roles);
        if (step.effect != Effect::Pure) {
            term.receiver = step.receiver;
            term.target = step.target + ".forward";
            term.attributes["member"] = step.member;
        }
        result.push_back(std::move(term));
    }
    return result;
}

} // namespace proofline::semantics
