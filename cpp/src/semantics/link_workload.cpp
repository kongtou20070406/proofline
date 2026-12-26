#include "link_workload.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace proofline::semantics::workload {

namespace {

// The same path names a Sequential index, a loop template or a decoded
// ModuleDict key. Keep brackets inside the name, including in arithmetic
// such as 2*state.blocks[*].ffn[2].weight_axis0.
std::size_t
name_end(std::string_view text, std::size_t start) {
    std::size_t end = start;
    while (end < text.size()) {
        const unsigned char c = text[end];
        if (std::isalnum(c) || c == '_' || c >= 128 || c == '.') {
            ++end;
            continue;
        }
        if (c != '[' || end == start || end + 1 == text.size())
            break;
        std::size_t key = end + 1;
        if (text[key] == '*')
            ++key;
        else if (text[key] == '"' || text[key] == '\'') {
            const char quote = text[key++];
            while (key < text.size() && text[key] != quote) {
                if (text[key] == '\\')
                    ++key;
                ++key;
            }
            if (key >= text.size())
                break;
            ++key;
        } else {
            while (key < text.size() && text[key] >= '0' && text[key] <= '9')
                ++key;
        }
        if (key == end + 1 || key == text.size() || text[key] != ']')
            break;
        end = key + 1;
    }
    return end;
}

} // namespace

// Substitute whole names only. A constructor slot called "width" cannot
// capture config.width or an occurrence inside a quoted Python literal.
std::string
substitute(std::string_view text, const Attributes& bindings) {
    std::string result;
    for (std::size_t i = 0; i < text.size();) {
        if (text[i] == '"' || text[i] == '\'')
            return std::string(text);
        const auto end = name_end(text, i);
        if (end == i) {
            result += text[i++];
            continue;
        }
        const auto token = text.substr(i, end - i);
        const auto it = bindings.find(token);
        if (it == bindings.end())
            result += token;
        else if (token == text || name_end(it->second, 0) == it->second.size())
            result += it->second;
        else
            result += "(" + it->second + ")";
        i = end;
    }
    return simplify_dimension(result);
}

ValueType
specialize(ValueType type, const Attributes& bindings) {
    if (type.shape)
        for (auto& dim : *type.shape)
            dim = substitute(dim, bindings);
    type.dtype = element_name(type.dtype);
    return type;
}

void
overlay(ValueType& type, const ValueType& hint) {
    if (hint.shape)
        type.shape = hint.shape;
    if (!hint.device.empty())
        type.device = hint.device;
    if (!hint.layout.empty())
        type.layout = hint.layout;
    if (!hint.dtype.empty())
        type.dtype = element_name(hint.dtype);
}

namespace {

std::string
value(const Attributes& attrs, std::string_view key) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::string{} : it->second;
}

// Each actual retains the source spelling alongside any nested constructor
// metadata. Under wrapper(Linear(m,n)), arg.0.in_features therefore binds
// to e.g. base_layer.in_features without recognizing a Python string here.
std::string
argument_name(const Function* init, std::string_view key) {
    if (key.starts_with("kw."))
        return std::string(key.substr(3));
    if (!init || !key.starts_with("arg."))
        return {};
    key.remove_prefix(4);
    std::size_t index{};
    const auto end = key.data() + key.size();
    const auto [pos, error] = std::from_chars(key.data(), end, index);
    if (error != std::errc{}
        || (pos != end && *pos != '.')
        || init->parameters.empty()
        || index >= init->parameters.size() - 1)
        return {};
    return init->parameters[index + 1] + std::string(pos, end);
}

void
arguments(
    Receiver& state,
    const Function* init,
    const Member& actual,
    const FunctionFacts& caller
) {
    for (const auto& [key, text] : actual.attributes) {
        const auto name = argument_name(init, key);
        if (name.empty())
            continue;
        state.bindings[name] = text;
        if (name.contains('.'))
            continue;
        // Passing a configuration object also forwards its known properties:
        // e.g. TransformerBlock(i, params) binds args.dim from params.dim.
        const auto prefix = text + ".";
        for (auto it = caller.bindings.lower_bound(prefix);
             it != caller.bindings.end() && it->first.starts_with(prefix);
             ++it)
            state.bindings[name + it->first.substr(text.size())] = it->second;
        if (const auto it = caller.members.find(text); it != caller.members.end())
            state.members.try_emplace(name, it->second);
    }
}

// Evaluate the tensor part of a constructor only when a workload supplied
// tensor arguments. Stores are local to the constructor; the caller retains
// its original tensor slots. Conditional writes give no unconditional fact.
void
constructor(const Function& init, Receiver& state) {
    InputTypes assigned;
    std::unordered_map<Id, TensorFacts> facts;
    std::vector<TensorFacts> operands;
    for (const auto& term : init.terms) {
        const std::string name = value(term.attributes, "name");
        operands.clear();
        for (const Id input : term.inputs)
            operands.push_back(facts.at(input));
        auto& result = facts[term.id];
        if (term.op == "argument") {
            if (const auto it = state.members.find(name); it != state.members.end())
                result.type = it->second;
            else if (state.bindings.contains(name))
                result.scalar = state.bindings.at(name);
        } else if (
            term.op == "setattr"
            && operands.size() == 2
            && !init.parameters.empty()
            && term.inputs.front() == init.terms.front().id
        ) {
            if (term.block == 0 && operands.back().type.shape)
                assigned[name] = operands.back().type;
            else
                assigned.erase(name);
        } else if (term.op == "member" || term.op == "buffer" || term.op == "parameter") {
            if (const auto it = assigned.find(name); it != assigned.end())
                result.type = it->second;
            else if (state.members.contains(name))
                result.type = state.members.at(name);
        } else
            result = infer_tensor(term, operands);
    }
    state.members.merge(assigned);
}

} // namespace

Member
instantiate(Member field, const Attributes& bindings, const InputTypes& members) {
    // A module passed as a constructor argument can be assigned to self.base.
    // Keep its kind and metadata even when distinct instances have different
    // widths; the joined weight dimensions below parameterize those widths.
    const auto base = value(field.attributes, "value");
    const auto target = bindings.find(base + ".target");
    if (field.kind == "field" && !base.empty() && target != bindings.end()) {
        field.kind = "module";
        field.target = target->second;
        field.attributes.clear();
        const auto prefix = base + ".";
        for (auto it = bindings.lower_bound(prefix);
             it != bindings.end() && it->first.starts_with(prefix);
             ++it)
            if (it != target)
                field.attributes[it->first.substr(prefix.size())] = it->second;
    }
    const bool optional_bound = bindings.contains(value(field.attributes, "optional"));
    const auto local = field.attributes.lower_bound("local.");
    Attributes scope;
    for (auto it = local; it != field.attributes.end() && it->first.starts_with("local."); ++it) {
        if (scope.empty())
            scope = bindings;
        scope[it->first.substr(6)] = substitute(it->second, bindings);
    }
    const auto& environment = scope.empty() ? bindings : scope;
    field.type = specialize(std::move(field.type), environment);
    for (auto& [key, text] : field.attributes)
        if (!key.starts_with("default.") && key != "alias" && !key.ends_with(".target"))
            text = substitute(text, environment);
    if (optional_bound
        && field.attributes.contains("optional")
        && field.attributes.contains("fallback")) {
        const auto& option = field.attributes.at("optional");
        if (option == "None")
            field.attributes["value"] = field.attributes.at("fallback");
        else
            field.attributes["value"] = option;
    }
    if (field.kind == "module") {
        const auto weight = members.find(field.name + ".weight");
        if (weight != members.end()) {
            const auto& type = weight->second;
            if (!type.dtype.empty())
                field.type.dtype = type.dtype;
            if (!type.device.empty())
                field.type.device = type.device;
            if (type.shape && type.shape->size() == 2) {
                const auto op = module_op(field.target);
                if (op == "linear") {
                    field.attributes["out_features"] = type.shape->front();
                    field.attributes["in_features"] = type.shape->back();
                } else if (op == "embedding") {
                    field.attributes["num_embeddings"] = type.shape->front();
                    field.attributes["embedding_dim"] = type.shape->back();
                }
            }
        }
    } else if (const auto it = members.find(field.name); it != members.end()) {
        overlay(field.type, it->second);
        if (field.type.shape)
            field.attributes.erase("value");
    }
    return field;
}

void
supply_state(InputTypes& members, const Member& field) {
    for (const std::string_view role : state_roles(field)) {
        std::string key = field.name + "." + std::string(role);
        const auto bound = members.find(key);
        // A conditional slot's shape describes the case where it exists.
        // A dynamic constructor flag alone cannot establish its presence.
        if (bound == members.end() && state_present(field, role) != true)
            continue;
        if (auto slot = module_state(field, role)) {
            if (bound != members.end())
                overlay(*slot, bound->second);
            members.insert_or_assign(std::move(key), std::move(*slot));
        }
    }
}

Receiver
receiver(
    const Function* init,
    std::span<const Member* const> fields,
    const Member* actual,
    const FunctionFacts* caller,
    const Attributes& bindings,
    InputTypes members
) {
    Receiver state{bindings, std::move(members)};
    if (!actual || !actual->attributes.contains("dynamic")) {
        for (const auto* field : fields)
            for (const auto& [key, text] : field->attributes)
                if (key.starts_with("default."))
                    state.bindings.try_emplace(key.substr(8), text);
        if (actual && caller)
            arguments(state, init, *actual, *caller);
    }
    for (auto& [key, type] : state.members)
        type = specialize(std::move(type), state.bindings);
    if (init && std::ranges::any_of(init->parameters, [&](const std::string& key) {
            return state.members.contains(key);
        }))
        constructor(*init, state);
    const auto prefix =
        init && !init->parameters.empty() ? init->parameters.front() + "." : "self.";
    for (const auto* declaration : fields) {
        const Member field = instantiate(*declaration, state.bindings, state.members);
        if (field.type.shape)
            state.members[field.name] = field.type;
        if (field.kind == "field" && field.attributes.contains("value"))
            state.bindings.try_emplace(prefix + field.name, field.attributes.at("value"));
        if (field.kind == "module")
            supply_state(state.members, field);
    }
    return state;
}

FunctionFacts
bind_module(const Modules& modules, const Member& bound, const FunctionFacts& caller) {
    InputTypes hints;
    const std::string prefix = bound.name + ".";
    for (auto it = caller.members.lower_bound(prefix);
         it != caller.members.end() && it->first.starts_with(prefix);
         ++it)
        hints.emplace(it->first.substr(prefix.size()), it->second);
    Receiver state = receiver(
        modules.method(bound.target, "__init__"),
        modules.declarations(bound.target),
        &bound,
        &caller,
        {},
        std::move(hints)
    );
    return {.bindings = std::move(state.bindings), .members = std::move(state.members)};
}

namespace {

struct MemberLookup {
    std::string_view owner, path;
    const FunctionFacts& caller;
    std::optional<FunctionFacts> nested;

    [[nodiscard]] const FunctionFacts&
    frame() const {
        return nested ? *nested : caller;
    }

    // Dotted access crosses constructor environments. A directly-declared
    // slot (including a dictionary key containing dots) always wins.
    [[nodiscard]] const Member*
    find(const Modules& modules) {
        while (!path.empty()) {
            const auto remaining = path;
            const Member* parent = modules.prefix(owner, path);
            if (!parent)
                return nullptr;
            if (path.empty()) {
                path = remaining;
                return parent;
            }
            if (parent->kind != "module")
                return nullptr;
            const Member bound = instantiate(*parent, frame().bindings, frame().members);
            nested = bind_module(modules, bound, frame());
            owner = parent->target;
        }
        return nullptr;
    }
};

} // namespace

std::optional<Member>
resolve(
    const Modules& modules,
    std::string_view owner,
    std::string_view path,
    const FunctionFacts& caller
) {
    MemberLookup cursor{owner, path, caller};
    const Member* field = cursor.find(modules);
    if (!field)
        return {};
    const auto& frame = cursor.frame();
    Member result = instantiate(*field, frame.bindings, frame.members);
    result.name = path;
    return result;
}

std::optional<std::vector<Member>>
children(
    const Modules& modules,
    std::string_view owner,
    const Member& resolved_group,
    const FunctionFacts& caller
) {
    MemberLookup cursor{owner, resolved_group.name, caller};
    if (!cursor.find(modules))
        return {};
    Member local = resolved_group;
    local.name = cursor.path;
    const auto slots = modules.children(cursor.owner, local);
    if (!slots)
        return {};
    const auto& frame = cursor.frame();
    std::vector<Member> result;
    result.reserve(slots->size());
    for (const Member* slot : *slots) {
        Member field = instantiate(*slot, frame.bindings, frame.members);
        field.name = sequence_slot(resolved_group.name, result.size());
        result.push_back(std::move(field));
    }
    return result;
}

std::optional<std::size_t>
multiplicity(
    const Modules& modules,
    const Function& caller,
    const FunctionFacts& summary,
    const CallEdge& edge
) {
    if (edge.possible)
        return {};
    if (!edge.receiver.contains("[*]"))
        return 1;
    const auto* call = selection::find(caller, edge.source_site());
    std::string_view path = call ? option(*call, "member") : std::string_view{};
    if (!path.contains("[*]")) {
        path = edge.receiver;
        if (const auto dot = path.find('.'); dot != path.npos)
            path.remove_prefix(dot + 1);
    }
    const std::string_view cls = receiver_type(caller);
    std::size_t count = 1;
    for (auto wildcard = path.find("[*]"); wildcard != path.npos;
         wildcard = path.find("[*]", wildcard + 3)) {
        const auto group = resolve(modules, cls, path.substr(0, wildcard), summary);
        const auto length = group ? sequence_size(*group) : std::nullopt;
        if (!length || (*length && count > std::numeric_limits<std::size_t>::max() / *length))
            return {};
        count *= *length;
    }
    return count;
}

std::vector<const Function*>
possible_calls(const Modules& modules, std::string_view owner, std::string_view path) {
    // A runtime-dependent container has no fixed composition to optimize.
    // Nevertheless the initializer's data dependencies reveal which user
    // modules its call may execute. Follow only values feeding this member,
    // never every module mentioned by the class or every constructor input.
    while (path.contains('.') && !modules.field(owner, path)) {
        const auto* parent = modules.prefix(owner, path);
        if (!parent || parent->kind != "module")
            return {};
        owner = parent->target;
    }
    const Function* init = modules.method(owner, "__init__");
    if (!init)
        return {};
    std::vector<const Function*> result;
    std::vector<const Function*> pending{init};
    std::unordered_set<const Function*> examined, emitted;
    while (!pending.empty()) {
        const Function& body = *pending.back();
        pending.pop_back();
        if (!examined.insert(&body).second)
            continue;
        std::unordered_map<Id, std::vector<Id>> inserted;
        std::unordered_map<std::string_view, std::vector<Id>> fields;
        for (const Term& term : body.terms) {
            if (term.op == "setattr"
                && term.inputs.size() == 2
                && term.inputs.front() == body.terms.front().id)
                fields[option(term, "name")].push_back(term.inputs.back());
            if (term.op == "call_method" && !term.inputs.empty()) {
                const std::string_view method = option(term, "member");
                if ((method == "append" || method == "extend" || method == "insert")
                    && term.inputs.size() >= 2)
                    inserted[term.inputs.front()].push_back(term.inputs.back());
                if (term.target.ends_with(".append")
                    || term.target.ends_with(".extend")
                    || term.target.ends_with(".insert"))
                    fields[method].push_back(term.inputs.back());
            }
        }
        std::vector<Id> values = &body == init ? fields[path] : body.outputs;
        std::unordered_set<Id> seen;
        const auto append = [&](const std::vector<Id>& ids) {
            values.insert(values.end(), ids.rbegin(), ids.rend());
        };
        while (!values.empty()) {
            const Id id = values.back();
            values.pop_back();
            if (!seen.insert(id).second)
                continue;
            const Term& term = selection::definition(body, id);
            if (const auto it = inserted.find(id); it != inserted.end())
                append(it->second);
            if (term.op == "member") {
                if (const auto it = fields.find(option(term, "name")); it != fields.end())
                    append(it->second);
            } else if (term.op == "call") {
                if (const auto* target = modules.model(term.target)
                                             ? modules.method(term.target, "forward")
                                             : nullptr) {
                    if (emitted.insert(target).second)
                        result.push_back(target);
                } else if (const auto* factory = modules.function(term.target)) {
                    pending.push_back(factory);
                } else {
                    const auto container = module_op(term.target);
                    if (container == "sequential"
                        || container == "module_list"
                        || container == "module_dict"
                        || term.target == "collections.OrderedDict")
                        append(term.inputs);
                }
            } else if (
                term.op == "list"
                || term.op == "tuple"
                || term.op == "dict"
                || term.op == "unpack_args"
                || term.op == "unpack_dict"
                || term.op == "add"
                || term.op == "collect"
            ) {
                append(term.inputs);
            } else if (
                (term.op == "phi" || term.op == "loop_result" || term.op == "loop_arg")
                && term.inputs.size() > 1
            ) {
                values.insert(values.end(), term.inputs.begin() + 1, term.inputs.end());
            } else if (term.op == "getitem" && !term.inputs.empty())
                values.push_back(term.inputs.front());
        }
    }
    return result;
}

} // namespace proofline::semantics::workload
