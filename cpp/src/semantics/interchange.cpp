#include "proofline/semantics/interchange.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"

#include <algorithm>
#include <deque>
#include <unordered_map>
#include <unordered_set>

namespace proofline::semantics {
namespace {
using Name = std::string_view;

// Labels such as torch.device(type="cuda", index=i) survive v1 as a
// constructor invocation. Preserve its known kind even for a dynamic index.
std::string
device_target(const Term& value, const Definitions& terms) {
    if (value.op == "constant" && option(value, "kind") == "str")
        return std::string(literal(value).value_or(""));
    if (value.op != "call" || value.target != "torch.device")
        return {};
    const auto at = [&](std::size_t position, Name name) -> const Term* {
        const auto slot = option_slot(value.inputs.size(), value.attributes, position, name);
        return slot ? terms.at(value.inputs[*slot]) : nullptr;
    };
    const Term* kind = at(0, "type");
    if (!kind)
        kind = at(0, "device");
    if (!kind || option(*kind, "kind") != "str")
        return {};
    std::string label(literal(*kind).value_or(""));
    if (const Term* index = at(1, "index"))
        if (const auto i = integer(*index))
            label += ":" + std::to_string(*i);
    return label;
}

void
restore_config(
    Member& field,
    const Term& call,
    const Definitions& terms,
    const Constructors& constructors,
    const Attributes& bindings
) {
    const auto formals = constructor_parameters(field.target);
    for (std::size_t i = 0; i < formals.size(); ++i) {
        const Name key = formals[i];
        const auto slot = option_slot(call.inputs.size(), call.attributes, i, key);
        const Term* value = slot && module_symbol(call.target) == field.target
                                ? terms.at(call.inputs[*slot])
                                : nullptr;
        if (value && key == "device") {
            std::string label = device_target(*value, terms);
            if (!label.empty())
                field.attributes.try_emplace("device.target", std::move(label));
        }
        const bool symbol =
            value && (value->op == "attribute" || value->op == "global") && !value->target.empty();
        if (symbol
            && (key == "activation"
                || (key == "dtype"
                    && value->target.starts_with("torch.")
                    && value->target.find('.', 6) == std::string::npos)))
            field.attributes.try_emplace(std::string(key) + ".target", value->target);
        if (field.attributes.contains(key))
            continue;
        if (const auto actual = constructors.argument(call, terms, i, key)) {
            if (value && option(*value, "kind") == "str")
                field.attributes.emplace(key, quoted_key(*actual));
            else
                field.attributes.emplace(key, *actual);
            continue;
        }
        // Keep a supplied symbolic argument distinct from an omitted one.
        // Factory arguments have the factory's schema, not the layer's.
        if (!value)
            continue;
        if ((key == "activation" || key == "dtype") && symbol) {
            field.attributes.emplace(key, value->target);
        } else if (
            const auto arg = option(*value, "name"); value->op == "argument" && !arg.empty()
        ) {
            if (const auto actual = bindings.find(arg); actual != bindings.end())
                field.attributes.emplace(key, actual->second);
            else
                field.attributes.emplace(key, arg);
            if (const auto it = value->attributes.find("default"); it != value->attributes.end())
                field.attributes.emplace("default." + std::string(arg), it->second);
        } else
            field.attributes.emplace(key, "?");
    }
    normalize_constructor(field.attributes);
}

// A factory body has its own SSA namespace. Follow references to the original
// body rather than cloning it into the caller. Only the bindings change.
struct Scope {
    const Function& function;
    const Scope* parent{};
    Definitions terms;
    Attributes arguments;

    explicit Scope(const Function& fn, const Scope* outer = nullptr)
        : function(fn),
          parent(outer) {
        terms.reserve(fn.terms.size());
        for (const Term& term : fn.terms)
            terms.emplace(term.id, &term);
    }

    bool
    contains(const Function& fn) const {
        for (const Scope* current = this; current; current = current->parent)
            if (&current->function == &fn)
                return true;
        return false;
    }

    void
    bind(const Term& call, const Member& field) {
        for (std::size_t n = 0; n < function.parameters.size(); ++n) {
            const std::string& key = function.parameters[n];
            const auto index = argument_slot(call, n, key);
            if (!index)
                continue;
            // A saved call can reference a local expression whose name no
            // longer survives in lowered SSA. Prefer the declaration's copy.
            const auto named = field.attributes.find("kw." + key);
            const auto positional = field.attributes.find("arg." + std::to_string(n));
            if (named != field.attributes.end())
                arguments[key] = named->second;
            else if (positional != field.attributes.end())
                arguments[key] = positional->second;
            else {
                const Term& actual = *parent->terms.at(call.inputs[*index]);
                if (const auto value = literal(actual))
                    arguments[key] =
                        option(actual, "kind") == "str" ? quoted_key(*value) : std::string(*value);
                else if (actual.op == "argument") {
                    const Name symbol = option(actual, "name");
                    const auto it = parent->arguments.find(symbol);
                    arguments[key] =
                        it != parent->arguments.end() ? it->second : std::string(symbol);
                } else
                    arguments[key] = "?";
            }
        }
    }
};

struct Occurrence {
    const Scope* scope;
    const Term* value;
};

// Older frontends represented named Sequential containers as a constructor
// term and one top-level field. Reuse its original slot order and identities,
// including repeated declarations. Mutations of the vector preserve indices.
void
restore_members(
    Model& model,
    const Function& init,
    const Constructors& constructors,
    const std::unordered_set<Name>& classes
) {
    std::deque<Scope> scopes;
    const Scope& root = scopes.emplace_back(init);
    std::unordered_map<std::string, std::size_t> members;
    std::unordered_map<std::size_t, Occurrence> assignments;
    for (std::size_t i = 0; i < model.members.size(); ++i)
        members.emplace(model.members[i].name, i);
    for (const Term& term : init.terms) {
        if (term.op == "setattr"
            && term.inputs.size() == 2
            && term.inputs[0] == init.terms.front().id) {
            const auto it = members.find(std::string(option(term, "name")));
            if (it != members.end())
                assignments[it->second] = {&root, root.terms.at(term.inputs.back())};
        }
    }
    for (std::size_t i = 0; i < model.members.size(); ++i) {
        const auto assigned = assignments.find(i);
        if (assigned == assignments.end())
            continue;
        Member& field = model.members[i];
        Occurrence construction = assigned->second;
        if (construction.value->op != "call")
            continue;
        const Name target = constructors.target(*construction.value);
        if (target.empty())
            continue;
        if (const auto* factory = constructors.factory(construction.value->target);
            factory
            && field.target == construction.value->target
            && !module_symbol(target).empty()) {
            field.attributes.try_emplace("factory", field.target);
            field.target = target;
            field.kind = "module";
        }
        if (field.kind != "module" || field.target != target)
            continue;
        while (const auto* factory = constructors.factory(construction.value->target)) {
            if (construction.scope->contains(*factory->function))
                break;
            Scope& scope = scopes.emplace_back(*factory->function, construction.scope);
            scope.bind(*construction.value, field);
            construction = {&scope, factory->result};
        }
        const Term& call = *construction.value;
        const Definitions& terms = construction.scope->terms;
        if (constructors.factory(call.target))
            continue;
        restore_config(field, call, terms, constructors, construction.scope->arguments);
        if (target != "torch.nn.Sequential" && target != "torch.nn.ModuleList")
            continue;
        std::vector<std::string> registrations;
        const auto slots = constructor_slots(call, terms, &registrations);
        // Unknown-length containers retain their possible calls. Heterogeneous
        // dynamic elements keep their original, partially known declaration.
        if (slots.empty() || std::ranges::any_of(slots, [&](Id id) {
                const Term& slot = *terms.at(id);
                return slot.op != "call" || constructors.target(slot).empty();
            }))
            continue;
        field.attributes["length"] = std::to_string(slots.size());
        const std::string parent = field.name;
        for (std::size_t j = 0; j < slots.size(); ++j) {
            const std::string path = sequence_slot(parent, j);
            const Term& slot = *terms.at(slots[j]);
            auto it = members.find(path);
            if (it == members.end()) {
                const Name type = constructors.target(slot);
                if (module_symbol(type).empty() && !classes.contains(type))
                    continue;
                it = members.emplace(path, model.members.size()).first;
                Member& item = model.members.emplace_back();
                item.name = path;
                item.kind = "module";
                item.target = type;
                item.location = slot.location;
                item.attributes["container"] = parent;
                item.attributes["item"] = std::to_string(j);
                if (constructors.factory(slot.target))
                    item.attributes["factory"] = slot.target;
            }
            if (j < registrations.size()) {
                const std::string registration = quoted_key(registrations[j]);
                model.members[it->second].attributes.try_emplace("registration", registration);
                model.members[i].attributes.try_emplace("slot." + registration, std::to_string(j));
            }
            assignments[it->second] = {construction.scope, &slot};
        }
        if (slots.size() == 1)
            if (const auto it = members.find(parent + "[*]"); it != members.end())
                assignments[it->second] = {construction.scope, terms.at(slots.front())};
    }
}

void
restore_calls(Function& function, const Modules& modules) {
    Definitions terms;
    for (Term& t : function.terms) {
        terms.emplace(t.id, &t);
        if (t.op == "getitem"
            && t.inputs.size() == 2
            && t.alias == t.inputs.front()
            && !selection::literal_indices(function, t).empty())
            t.alias.reset();
        if ((t.effect == Effect::State || t.effect == Effect::Random)
            && !t.attributes.contains("starred")
            && !t.attributes.contains("unbound_operands")
            && !t.alias
            && t.writes.empty())
            if (const auto op = resolve_operator(t.target, OperatorForm::Qualified);
                op && op->name == t.op && op->effect == t.effect)
                apply_operator(*op, t, &function);
        if (t.op == "call_method"
            && t.target.empty()
            && !function.parameters.empty()
            && !function.owner.empty()
            && t.receiver == function.parameters.front()) {
            const Name name = option(t, "member");
            const Member* field = modules.member(function.owner, name);
            if (field && field->kind == "module" && field->attributes.contains("factory")) {
                t.op = "call_module";
                t.target = field->target + ".forward";
                t.receiver += "." + std::string(name);
                t.attributes.erase("callee");
            }
        }
        if (t.op == "loop" && !t.inputs.empty() && !t.attributes.contains("member")) {
            const Term* value = terms.at(t.inputs.front());
            if (value->target == "builtins.enumerate" && !value->inputs.empty())
                value = terms.at(value->inputs.front());
            if (value->op == "member" && option(*value, "kind") == "module")
                t.attributes["member"] = option(*value, "name");
        }
        if (t.op == "call" && t.target.empty()) {
            const Name callee = option(t, "callee");
            if (!t.attributes.contains("indirect") && (callee == "range" || callee == "enumerate"))
                t.target = "builtins." + std::string(callee);
            if (!function.owner.empty()
                && !function.parameters.empty()
                && callee == function.parameters.front()
                && !t.inputs.empty()
                && t.attributes.contains("indirect")) {
                const Term& receiver = *terms.at(t.inputs.front());
                const auto* forward = modules.method(function.owner, "forward");
                if (forward && receiver.op == "argument" && option(receiver, "name") == callee) {
                    t.op = "call_module";
                    t.target = forward->symbol;
                    t.receiver = callee;
                    t.attributes["member"] = "forward";
                    t.attributes.erase("indirect");
                    t.attributes.erase("callee");
                    t.inputs.erase(t.inputs.begin());
                }
            }
        }
        if (t.op == "call"
            && t.target.starts_with("torch.")
            && !t.attributes.contains("starred")
            && !t.attributes.contains("unbound_operands")
            && !t.attributes.contains("indirect")
            && !t.attributes.contains("dynamic")
            && t.effect == Effect::Opaque
            && !t.alias
            && t.writes.empty()) {
            // Recover newly recognized pure functional aliases, never an
            // unresolved overload carrying a write or an explicit output.
            const auto op = resolve_operator(t.target, OperatorForm::Qualified);
            if (op && op->effect == Effect::Pure && !op->inplace_slot && !option_slot(t, "out")) {
                t.attributes.erase("callee");
                apply_operator(*op, t, &function);
            }
        }
    }
}
} // namespace

void
upgrade_legacy(Program& program) {
    const bool python = option(program.attributes, "frontend") == "python";
    if (python) {
        const Constructors constructors(program);
        std::unordered_map<Name, const Function*> initializers;
        std::unordered_set<Name> classes;
        for (const Model& model : program.models)
            classes.insert(model.symbol);
        for (const Function& fn : program.functions)
            if (!fn.owner.empty() && fn.symbol.ends_with(".__init__"))
                initializers.emplace(fn.owner, &fn);
        for (Model& model : program.models)
            if (const auto it = initializers.find(model.symbol); it != initializers.end())
                restore_members(model, *it->second, constructors, classes);
    }
    const Modules modules(program);
    for (Function& function : program.functions) {
        if (python)
            restore_calls(function, modules);
        for (Term& term : function.terms) {
            if (const auto op = resolve_operator(term.op); op && op->name != term.op) {
                term.op = op->name;
                if (!op->overload.empty())
                    term.attributes.try_emplace("overload", op->overload);
            }
        }
    }
}
} // namespace proofline::semantics
