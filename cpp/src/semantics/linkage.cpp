#include "proofline/semantics/linkage.hpp"
#include "link_workload.hpp"
#include "method_lookup.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/entry_signature.hpp"
#include "proofline/semantics/normalization.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "refinement_flow.hpp"
#include "value_domains.hpp"

#include <algorithm>
#include <charconv>
#include <set>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace proofline::semantics {
namespace {

std::string
attribute(const Attributes& attrs, std::string_view name) {
    const auto it = attrs.find(name);
    return it == attrs.end() ? std::string{} : it->second;
}

std::optional<std::size_t>
index_of(std::string_view text) {
    std::size_t value{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, value);
    if (error == std::errc{} && pos == end)
        return value;
    return std::nullopt;
}

struct Arguments {
    InputTypes types;
    Attributes scalars;
    refinement::InputStrides strides;

    void
    bind(const std::string& slot, const TensorFacts& value, const RefinedType* refined) {
        types.emplace(slot, value.type);
        if (value.scalar)
            scalars.emplace(slot, *value.scalar);
        if (refined && refined->dense_input_strides)
            strides.emplace(slot, *refined->dense_input_strides);
    }
};

Arguments
bind_arguments(
    const Function& function,
    const Term& call,
    std::span<const TensorFacts> operands,
    const Refinements& projection
) {
    Arguments arguments;
    const auto slots = parameters(function);
    for (std::size_t i = 0; i < slots.size(); ++i)
        if (const auto index = argument_slot(call, i, slots[i]))
            arguments
                .bind(slots[i], operands[*index], projection.at_use(call.id, call.inputs[*index]));
    return arguments;
}

// Retain dimensions common to all uses. When callers disagree on an axis,
// expose that axis as a formal of the one shared mathematical expression.
std::string
axis(const std::string& slot, std::size_t i) {
    return slot + "_axis" + std::to_string(i);
}

// In f(f(x)), the outer call initially has no rank. Use the known rank to
// form a symbolic transfer function for f; its extents stay unconstrained
// until all call sites report them. A known rank conflict remains unknown.
InputTypes
common_types(const std::vector<const CallEdge*>& callers, InputTypes CallEdge::* group) {
    InputTypes result = callers.front()->*group;
    const bool state = group == &CallEdge::members;
    if (callers.size() == 1)
        return result;
    for (auto it = result.begin(); it != result.end();) {
        auto& [name, type] = *it;
        const auto slot = state ? "state." + name : name;
        bool missing = false, unknown = !type.shape, conflict = false;
        for (std::size_t i = 1; i < callers.size(); ++i) {
            const auto& values = callers[i]->*group;
            const auto arg = values.find(name);
            if (arg == values.end()) {
                missing = true;
                break;
            }
            const ValueType& incoming = arg->second;
            // An unranked downstream occurrence can be waiting on this
            // same function's output. Let the first known occurrence seed
            // the summary instead of erasing its dtype and placement.
            const auto merge = [&](std::string& existing, const std::string& other) {
                if (!type.shape && existing.empty())
                    existing = other;
                else if (existing != other && (incoming.shape || !other.empty()))
                    existing.clear();
            };
            merge(type.dtype, incoming.dtype);
            merge(type.device, incoming.device);
            // A shared helper receiving both x and x.T has no single stride
            // map. Retain the possibility of a view for static dispatch.
            if (refinement::mixed_view_layouts(type.layout, incoming.layout))
                type.layout = "strided";
            else
                merge(type.layout, incoming.layout);
            if (!incoming.shape)
                unknown = true;
            else if (!type.shape)
                type.shape = incoming.shape;
            else if (type.shape->size() != incoming.shape->size())
                conflict = true;
            else
                for (std::size_t k = 0; k < type.shape->size(); ++k)
                    if ((*type.shape)[k] != (*incoming.shape)[k])
                        (*type.shape)[k] = axis(slot, k);
        }
        if (conflict || (state && unknown))
            type.shape.reset();
        else if (unknown && type.shape)
            for (std::size_t k = 0; k < type.shape->size(); ++k)
                (*type.shape)[k] = axis(slot, k);
        if (missing)
            it = result.erase(it);
        else
            ++it;
    }
    return result;
}

void
bind_axes(
    Attributes& bindings,
    const InputTypes& formal,
    const InputTypes& actual,
    const std::string& prefix = {}
) {
    for (const auto& [name, type] : formal) {
        const auto arg = actual.find(name);
        if (!type.shape || arg == actual.end() || !arg->second.shape)
            continue;
        const auto n = std::min(type.shape->size(), arg->second.shape->size());
        for (std::size_t i = 0; i < n; ++i)
            if ((*type.shape)[i] == axis(prefix + name, i))
                bindings.emplace((*type.shape)[i], (*arg->second.shape)[i]);
    }
}

struct Exits {
    std::vector<Id> values;
    std::optional<RefinedType> result;
    bool operator==(const Exits&) const = default;
};

// Follow the callee value, not any tensor supplied to the call. A dynamic
// subscript/iteration can select several members without resolving to one
// directly callable module for specialization.
std::vector<std::string_view>
indirect_members(const Function& fn, const Term& call) {
    std::vector<std::string_view> fields;
    if (!call.attributes.contains("indirect") || call.inputs.empty())
        return fields;
    std::vector<Id> pending{call.inputs.front()};
    std::unordered_set<Id> seen;
    while (!pending.empty()) {
        const Id id = pending.back();
        pending.pop_back();
        if (!seen.insert(id).second)
            continue;
        const auto& value = selection::definition(fn, id);
        if (const auto it = value.attributes.find("module_slot"); it != value.attributes.end())
            fields.emplace_back(it->second);
        else if (value.op == "member" && value.attributes.contains("name"))
            fields.emplace_back(value.attributes.at("name"));
        else if (
            (value.op == "getitem" || value.op == "iterate" || value.op == "loop")
            && !value.inputs.empty()
        )
            pending.push_back(value.inputs.front());
        else if (value.op == "phi" && value.inputs.size() == 3) {
            pending.push_back(value.inputs[2]);
            pending.push_back(value.inputs[1]);
        }
    }
    return fields;
}

// A return can refer to an argument defined outside the branch. Its read
// carries the local refinement even when both branches return the same ID.
Exits
reachable_outputs(const Function& fn, const FunctionFacts& summary) {
    Exits active;
    std::size_t n = 0;
    for (const auto& term : fn.terms) {
        if (term.op != "return")
            continue;
        if (term.inputs.size() != 1 || n >= fn.outputs.size() || fn.outputs[n++] != term.inputs[0])
            return {fn.outputs};
        if (summary.refinements.unreachable_blocks.contains(term.block))
            continue;
        const Id output = term.inputs.front();
        const auto* read = summary.refinements.at_use(term.id, output);
        const RefinedType unknown;
        const auto& value = read ? *read : unknown;
        active.result = active.result ? refinement::join(term.id, *active.result, value) : value;
        active.values.push_back(output);
    }
    return n == fn.outputs.size() ? std::move(active) : Exits{fn.outputs};
}

// A return transfers only the value. Work and constraints remain at their
// defining sites, including when a caller unpacks several returned tensors.
bool
transfer_return(
    const Function& function,
    std::span<const Id> outputs,
    const RefinedType* returned,
    const FunctionFacts& summary,
    const CallEdge& edge,
    const workload::Aggregates& source,
    workload::Aggregates& destination,
    TensorFacts& result
) {
    if (outputs.empty() || summary.facts.empty())
        return destination.erase(edge.site) != 0;
    const auto& first = summary.facts.at(outputs.front());
    result.type = first.type;
    result.dimensions = first.dimensions;
    result.scalar = first.scalar;
    for (const auto id : outputs.subspan(1))
        workload::join_value(result, summary.facts.at(id));
    if (returned)
        result.type = returned->type;
    auto elements = result.type.shape
                        ? std::nullopt
                        : workload::returned_elements(function, outputs, summary, source);
    if (result.type.shape || result.dimensions || result.scalar || elements) {
        const auto bindings = edge_bindings(summary, edge);
        const auto specialize = [&](TensorFacts& item) {
            item.type = workload::specialize(std::move(item.type), bindings);
            if (item.scalar)
                item.scalar = workload::substitute(*item.scalar, bindings);
            if (item.dimensions)
                for (auto& dim : *item.dimensions)
                    dim = workload::substitute(dim, bindings);
        };
        specialize(result);
        if (elements) {
            if (auto* sections = std::get_if<workload::Sections>(&*elements)) {
                sections->source = workload::specialize(std::move(sections->source), bindings);
                for (auto& extent : sections->amounts)
                    extent = workload::substitute(extent, bindings);
            } else
                for (auto& item : std::get<std::vector<TensorFacts>>(*elements))
                    specialize(item);
        }
    }
    if (!elements)
        return destination.erase(edge.site) != 0;
    destination.insert_or_assign(edge.site, std::move(*elements));
    return true;
}

struct Entry {
    const Function& function;
    std::string owner;
};

// Pricing a saved image needs one signature, not an index of all its
// inherited fields. Linkage reuses its own symbol tables for the same query.
struct Signatures {
    const Program& program;

    [[nodiscard]] const Function*
    function(std::string_view symbol) const {
        const auto it = std::ranges::find(program.functions, symbol, &Function::symbol);
        return it == program.functions.end() ? nullptr : &*it;
    }

    [[nodiscard]] const Model*
    model(std::string_view symbol) const {
        const auto it = std::ranges::find(program.models, symbol, &Model::symbol);
        return it == program.models.end() ? nullptr : &*it;
    }
};

template <class Symbols>
Entry
entry(const Program& program, const Symbols& modules, const LinkRequest& request) {
    std::string name = request.entry;
    if (name.empty()) {
        if (program.models.size() == 1)
            name = program.models.front().symbol;
        else if (program.models.empty() && program.functions.size() == 1)
            name = program.functions.front().symbol;
        else
            throw std::invalid_argument("Select a unique entry for input bindings");
    }
    std::string symbol = name;
    if (!modules.model(name) && !modules.function(name)) {
        std::string match;
        const std::string suffix = "." + name;
        const auto consider = [&](const std::string& candidate) {
            if (!candidate.ends_with(suffix))
                return;
            if (!match.empty())
                throw std::invalid_argument(
                    "Ambiguous entry '" + name + "': " + match + " or " + candidate
                );
            match = candidate;
        };
        for (const auto& model : program.models)
            consider(model.symbol);
        for (const auto& function : program.functions)
            consider(function.symbol);
        if (match.empty() && name.ends_with(".forward")) {
            const auto owner_name = name.substr(0, name.size() - 8);
            const std::string owner_suffix = "." + owner_name;
            for (const auto& model : program.models) {
                if (model.symbol != owner_name && !model.symbol.ends_with(owner_suffix))
                    continue;
                if (!match.empty())
                    throw std::invalid_argument("Ambiguous inherited entry '" + name + "'");
                match = model.symbol;
            }
        }
        if (match.empty())
            throw std::invalid_argument("Unknown entry '" + name + "'");
        symbol = std::move(match);
    }
    if (modules.model(symbol)) {
        const auto* forward = detail::lookup_method(modules, symbol, "forward");
        if (!forward)
            throw std::invalid_argument("Entry '" + symbol + "' has no linked forward method");
        return {*forward, std::move(symbol)};
    }
    return {*modules.function(symbol), {}};
}

enum class InputScope { Bound, Signature };

// Keep linkage sparse. The execution signature also represents required
// open ports: CPU metadata says nothing about an unbound activation.
void
declarations(InputTypes& inputs, const Function& fn, InputScope scope) {
    const auto slots = parameters(fn);
    if (inputs.size() == slots.size())
        return;
    std::size_t remaining = fn.parameters.size();
    for (const Term& term : fn.terms) {
        if (!remaining)
            break;
        if (term.op != "argument")
            continue;
        --remaining;
        if (!term.type.shape
            && term.type.dtype.empty()
            && term.type.device.empty()
            && term.type.layout.empty()) {
            if (scope == InputScope::Bound
                || term.attributes.contains("default")
                || !is_tensor_operand(term))
                continue;
            const auto kind = option(term, "kind");
            if (kind == "vararg" || kind == "kwarg")
                continue;
        }
        const auto name = term.attributes.find("name");
        if (name == term.attributes.end()
            || (slots.size() < fn.parameters.size() && name->second == fn.parameters.front()))
            continue;
        inputs.try_emplace(name->second, term.type);
    }
}

// A shape-only workload specializes an existing declaration. It keeps
// independent facts such as device, element type and physical layout.
InputTypes
bind_inputs(const Function& fn, const LinkRequest& request, InputScope scope) {
    InputTypes inputs;
    declarations(inputs, fn, scope);
    if (!request.inputs.empty()) {
        const auto slots = parameters(fn);
        std::unordered_set<std::string_view> available(slots.begin(), slots.end());
        for (const auto& [key, type] : request.inputs) {
            const auto index = index_of(key);
            const auto& slot = index && *index < slots.size() ? slots[*index] : key;
            if (!available.erase(slot)) {
                if (std::ranges::find(slots, slot) == slots.end())
                    throw std::invalid_argument("Unknown input '" + key + "' for " + fn.symbol);
                throw std::invalid_argument("Duplicate binding for " + slot + " in " + fn.symbol);
            }
            workload::overlay(inputs[slot], type);
        }
    }
    for (auto& [_, type] : inputs)
        type = workload::specialize(std::move(type), request.bindings);
    return inputs;
}

class Linker {
    const Program& input_;
    Linkage result_;
    Modules modules_;
    std::unordered_map<std::string, InputTypes> state_;
    std::unordered_map<std::string, std::size_t> indices_;
    std::unordered_map<std::string, std::map<Id, std::size_t>> edges_;
    std::vector<std::vector<const CallEdge*>> callers_;

    struct ImplicitCall {
        std::string member;
        std::size_t edge;
    };

    // Outer call index -> explicit callable children, in execution order.
    // Built-in tensor operations carry no extra call-edge allocation.
    std::unordered_map<std::size_t, std::vector<ImplicitCall>> nested_;
    std::map<std::pair<std::string, std::string>, std::vector<const Function*>> possible_;

    // Definitions observe argument changes on the descending walk, and
    // results returning to individual call sites on either walk.
    struct Changes {
        bool incoming{true};
        std::unordered_set<Id> values;
    };

    std::vector<Changes> changes_;
    std::vector<workload::Aggregates> returned_;
    std::unordered_map<std::size_t, Exits> exits_;
    std::unordered_map<const CallEdge*, Attributes> scalars_;
    std::unordered_map<const CallEdge*, refinement::InputStrides> strides_;

    refinement::InputStrides
    argument_strides(std::size_t index) const {
        refinement::InputStrides arguments;
        if (callers_[index].empty()) {
            // Only the workload entry accepts the dense-input convention.
            // A helper's actual argument may have been transposed by a caller.
            for (const auto& [name, type] : result_.functions[index].inputs)
                if (type.layout.empty() || type.layout == "contiguous")
                    if (auto steps = refinement::dense_strides(type))
                        arguments.emplace(name, std::move(*steps));
            return arguments;
        }
        bool first = true;
        for (const auto* caller : callers_[index]) {
            const auto found = strides_.find(caller);
            if (found == strides_.end())
                return {};
            if (first) {
                arguments = found->second;
                first = false;
            } else
                std::erase_if(arguments, [&](const auto& entry) {
                    const auto other = found->second.find(entry.first);
                    return other == found->second.end() || entry.second != other->second;
                });
        }
        return arguments;
    }

    std::optional<std::string>
    common_scalar(std::size_t index, const std::string& name) const {
        std::optional<std::string> value;
        for (const auto* caller : callers_[index]) {
            const auto found = scalars_.find(caller);
            if (found == scalars_.end())
                return {};
            const auto arg = found->second.find(name);
            if (arg == found->second.end() || (value && *value != arg->second))
                return {};
            value = arg->second;
        }
        return value;
    }

    std::set<std::pair<std::size_t, std::string>> known_arguments_;
    // A definition has at most one exact receiver. Distinct subclasses can
    // share the same method; keep their constructor state on the call edges.
    std::unordered_map<std::string_view, std::string> receivers_;
    std::unordered_map<std::string_view, std::set<std::string>> shared_;
    bool selected_{}, rediscover_{};
    // Only paths that cross constructor boundaries need materialization.
    // The linked model owns these bound members, not the saved definitions.
    std::unordered_map<std::string, std::map<std::string, Member, std::less<>>> resolved_;

    [[nodiscard]] const std::string&
    owner(const Function& fn) const {
        const auto it = receivers_.find(fn.symbol);
        return it == receivers_.end() ? fn.owner : it->second;
    }

    void
    observe_receiver(const Function& fn, const std::string& type) {
        if (!selected_ || fn.owner.empty())
            return;
        const auto& cls = type.empty() ? fn.owner : type;
        if (const auto it = shared_.find(fn.symbol); it != shared_.end()) {
            rediscover_ |= it->second.insert(cls).second;
            return;
        }
        const auto [it, fresh] = receivers_.try_emplace(fn.symbol, cls);
        if (!fresh && it->second != cls) {
            // Dispatch in a body visited earlier may have depended on its
            // first receiver. Widen that definition once, then rediscover the
            // closure before assigning facts or synthetic call-site IDs.
            shared_.emplace(fn.symbol, std::set<std::string>{it->second, cls});
            rediscover_ = true;
            receivers_.erase(it);
        }
    }

    void
    materialize(const std::string& cls, Member field, FunctionFacts& summary) {
        auto& table = resolved_[cls];
        const auto [it, fresh] = table.try_emplace(field.name, std::move(field));
        if (!fresh)
            return;
        const Member& bound = it->second;
        workload::supply_state(summary.members, bound);
        if (module_op(bound.target) == "sequential")
            if (auto slots = workload::children(modules_, cls, bound, summary))
                for (auto& child : *slots)
                    materialize(cls, std::move(child), summary);
    }

    void
    bind_field(const Function& fn, Term& term, FunctionFacts& summary) {
        const auto& cls = owner(fn);
        std::string path = attribute(term.attributes, "member");
        if (term.op == "attribute" && path.empty() && term.inputs.size() == 1) {
            // Legacy images keep a separate member read before the attribute.
            const auto& parent = selection::definition(fn, term.inputs.front());
            if (parent.op == "member")
                path = attribute(parent.attributes, "name");
        }
        if (path.empty())
            return;
        const auto* declaration = modules_.field(cls, path);
        if ((declaration && declaration->name != path) || (!declaration && path.contains('.'))) {
            if (const auto found = resolved_[cls].find(path); found != resolved_[cls].end())
                workload::supply_state(summary.members, found->second);
            else if (auto nested = workload::resolve(modules_, cls, path, summary))
                materialize(cls, std::move(*nested), summary);
        }
        if (term.op != "attribute")
            return;
        const auto role = attribute(term.attributes, "name");
        const auto state = summary.members.find(path + "." + role);
        if (state != summary.members.end())
            workload::overlay(term.type, state->second);
    }

    // Resolve a state query against the reachable model definitions. A
    // receiver path belongs to the entry, while a declaration binding
    // applies to every use of that definition. Preserve both on call edges.
    void
    bind_state(const LinkRequest& request) {
        if (request.members.empty())
            return;
        std::set<std::string> scope;
        for (const auto& fn : result_.program.functions)
            scope.insert(owner(fn));
        const auto root = result_.roots.size() == 1
                              ? owner(*modules_.function(result_.roots.front()))
                              : std::string{};
        const auto declares = [&](const std::string& model, const std::string& slot) {
            const auto head = slot.substr(0, slot.find('.'));
            if (modules_.member(model, head))
                return true;
            if (const auto* init = modules_.method(model, "__init__")) {
                const auto params = parameters(*init);
                if (std::ranges::find(params, head) != params.end())
                    return true;
            }
            return false;
        };
        for (const auto& [key, type] : request.members) {
            std::string name = key.starts_with("self.") ? key.substr(5) : key;
            std::string target = root;
            if (!declares(root, name)) {
                auto slot = name;
                bool found = false;
                const auto select = [&](const std::string& candidate, const std::string& path) {
                    if (found && target != candidate)
                        throw std::invalid_argument(
                            "Ambiguous member '" + key + "' in " + target + " and " + candidate
                        );
                    target = candidate;
                    slot = path;
                    found = true;
                };
                for (const auto& candidate : scope)
                    if (!candidate.empty() && name.starts_with(candidate + "."))
                        select(candidate, name.substr(candidate.size() + 1));
                if (!found)
                    for (const auto& candidate : scope) {
                        if (declares(candidate, name)) {
                            select(candidate, name);
                            continue;
                        }
                        for (auto dot = name.find('.'); dot != name.npos;
                             dot = name.find('.', dot + 1))
                            if (candidate.ends_with("." + name.substr(0, dot)))
                                select(candidate, name.substr(dot + 1));
                    }
                if (!found && scope.size() == 1)
                    target = *scope.begin();
                if (!found && target.empty() && !scope.contains(""))
                    throw std::invalid_argument("Unknown member '" + key + "'");
                name = slot;
            }
            if (!state_[target].emplace(name, type).second)
                throw std::invalid_argument("Duplicate binding for " + target + "." + name);
        }
    }

    void
    bind_receiver(
        const LinkRequest& request,
        const FunctionFacts& summary,
        const std::string& cls,
        const std::string& name,
        CallEdge& edge
    ) {
        if (edge.target.empty() || edge.recursive)
            return;
        const auto target_index = indices_.at(edge.target);
        const auto actual = workload::resolve(modules_, cls, name, summary);
        const auto& child = actual && actual->kind == "module"
                                ? actual->target
                                : owner(result_.program.functions[target_index]);
        if (!actual && !cls.empty() && cls == child) {
            edge.bindings = summary.bindings;
            edge.members = summary.members;
        } else {
            auto hints = state_[child];
            if (actual) {
                const auto prefix = name + ".";
                for (auto it = summary.members.lower_bound(prefix);
                     it != summary.members.end() && it->first.starts_with(prefix);
                     ++it)
                    hints[it->first.substr(prefix.size())] = it->second;
            }
            auto state = workload::receiver(
                modules_.method(child, "__init__"),
                modules_.declarations(child),
                actual ? &*actual : nullptr,
                &summary,
                request.bindings,
                std::move(hints)
            );
            edge.bindings = std::move(state.bindings);
            edge.members = std::move(state.members);
        }
        callers_[target_index].push_back(&edge);
    }

    // Constructor facts follow the acyclic call graph once. They do not
    // depend on progressively discovered return ranks. A shared callee gets
    // one summary; any differences remain symbolic axes in that summary.
    void
    receivers(const LinkRequest& request) {
        bind_state(request);
        callers_.resize(result_.functions.size());
        for (std::size_t i = result_.functions.size(); i-- > 0;) {
            auto& fn = result_.program.functions[i];
            auto& summary = result_.functions[i];
            const auto& cls = owner(fn);
            if (cls != fn.owner)
                fn.attributes["receiver_type"] = cls;
            if (callers_[i].empty()) {
                auto state = workload::receiver(
                    modules_.method(cls, "__init__"),
                    modules_.declarations(cls),
                    nullptr,
                    nullptr,
                    request.bindings,
                    state_[cls]
                );
                summary.bindings = std::move(state.bindings);
                summary.members = std::move(state.members);
            } else {
                summary.members = common_types(callers_[i], &CallEdge::members);
                summary.bindings = callers_[i].front()->bindings;
                for (std::size_t j = 1; j < callers_[i].size(); ++j) {
                    const auto& bindings = callers_[i][j]->bindings;
                    std::erase_if(summary.bindings, [&](const auto& kv) {
                        return !bindings.contains(kv.first) || bindings.at(kv.first) != kv.second;
                    });
                }
            }
            for (auto& term : fn.terms) {
                term.type = workload::specialize(std::move(term.type), summary.bindings);
                if (term.op == "attribute" || term.attributes.contains("member"))
                    bind_field(fn, term, summary);
                const auto site = edges_[fn.symbol].find(term.id);
                if (site == edges_[fn.symbol].end())
                    continue;
                bind_receiver(
                    request,
                    summary,
                    cls,
                    attribute(term.attributes, "member"),
                    result_.calls[site->second]
                );
                if (const auto it = nested_.find(site->second); it != nested_.end())
                    for (const auto& nested : it->second)
                        bind_receiver(
                            request,
                            summary,
                            cls,
                            nested.member,
                            result_.calls[nested.edge]
                        );
            }
        }
    }

    struct Dispatch {
        const Function* target{};
        const Member* field{};
        const std::string* receiver{};
    };

    // Resolve a virtual call only if the reachable receiver classes agree
    // on the declaration. Different instances of that declaration still
    // share its symbolic body. Different overrides are possible edges.
    Dispatch
    dispatch(const Function& fn, const Term& term, const std::string& cls) const {
        const bool local = !fn.parameters.empty() && term.receiver == fn.parameters.front();
        const auto name = option(term, "member");
        if (term.attributes.contains("super"))
            return {modules_.function(term.target), nullptr, &cls};
        if (term.op == "call_module" || (term.op == "call_method" && local)) {
            const auto* field = modules_.member(cls, name);
            if (field && field->kind == "module")
                return {modules_.method(field->target, "forward"), field, &field->target};
            if (local && term.op == "call_method")
                return {modules_.method(cls, name), field, &cls};
        } else if (term.op == "call_method" && term.attributes.contains("explicit")) {
            if (const auto* field = modules_.member(cls, name))
                return {modules_.function(term.target), field, &field->target};
        }
        const auto* target = modules_.function(term.target);
        return {target, nullptr, target ? &target->owner : nullptr};
    }

    // Discover the closure with an explicit DFS stack: generated helper
    // chains may be much deeper than the C++ thread's machine stack.
    void
    discover(const Function& root) {
        if (indices_.contains(root.symbol))
            return;

        struct Frame {
            const Function* fn;
            std::size_t next;
            std::vector<const Function*> pending;
            Id next_site{-2};
            std::unordered_set<Id> occupied;
            std::vector<std::size_t> dynamic;

            Id
            implicit_site() {
                if (next_site == -2)
                    for (const Term& term : fn->terms)
                        if (term.id < -1)
                            occupied.insert(term.id);
                while (occupied.contains(next_site))
                    --next_site;
                return next_site--;
            }
        };

        std::vector<Frame> stack{{&root, 0}};
        std::set<std::string> active{root.symbol};
        while (!stack.empty()) {
            auto& frame = stack.back();
            const auto& fn = *frame.fn;
            if (!frame.pending.empty()) {
                const auto* child = frame.pending.back();
                frame.pending.pop_back();
                if (!indices_.contains(child->symbol)) {
                    active.insert(child->symbol);
                    stack.push_back({child, 0});
                }
                continue;
            }
            if (frame.next == fn.terms.size()) {
                active.erase(fn.symbol);
                indices_.emplace(fn.symbol, result_.functions.size());
                auto& linked = result_.program.functions.emplace_back(fn);
                for (const auto index : frame.dynamic) {
                    // Preserve the lexical call in the definitions. The
                    // linked operation has no statically known tensor body.
                    Term& call = linked.terms[index];
                    call.op = "call";
                    call.effect = Effect::Opaque;
                    call.target.clear();
                    call.attributes["indirect"] = "true";
                }
                result_.functions.push_back({fn.symbol});
                stack.pop_back();
                continue;
            }
            const auto& term = fn.terms[frame.next++];
            if (term.op != "call"
                && term.op != "call_method"
                && term.op != "call_module"
                && term.op != "gpu.launch")
                continue;
            const auto name = attribute(term.attributes, "member");
            const Dispatch binding = dispatch(fn, term, owner(fn));
            const Function* target = binding.target;
            std::vector<Dispatch> alternatives;
            bool varies = false;
            if (!shared_.empty() && (term.op == "call_module" || term.op == "call_method")) {
                if (const auto it = shared_.find(fn.symbol); it != shared_.end()) {
                    for (const auto& cls : it->second) {
                        const Dispatch candidate = dispatch(fn, term, cls);
                        varies |= candidate.field != binding.field || candidate.target != target;
                        alternatives.push_back(candidate);
                    }
                    if (varies) {
                        target = nullptr;
                        frame.dynamic.push_back(frame.next - 1);
                    }
                }
            }
            if (alternatives.empty()) {
                if (target)
                    observe_receiver(*target, *binding.receiver);
            } else {
                for (const Dispatch& candidate : alternatives)
                    if (candidate.target)
                        observe_receiver(*candidate.target, *candidate.receiver);
            }
            const bool recursive = target && active.contains(target->symbol);
            const std::size_t outer = result_.calls.size();
            edges_[fn.symbol].emplace(term.id, outer);
            result_.calls.push_back(
                {fn.symbol,
                 term.id,
                 target ? target->symbol : std::string{},
                 term.receiver,
                 term.location,
                 recursive,
                 term.target,
                 {}}
            );
            if (target && !recursive && !indices_.contains(target->symbol)) {
                active.insert(target->symbol);
                stack.push_back({target, 0});
            } else if (!target) {
                const auto invoke = [&](const Function* definition,
                                        std::string receiver,
                                        std::string target_name,
                                        std::optional<std::size_t> ordinal) {
                    const bool cycle = active.contains(definition->symbol);
                    result_.calls.push_back(
                        {.caller = fn.symbol,
                         .site = frame.implicit_site(),
                         .target = definition->symbol,
                         .receiver = std::move(receiver),
                         .location = term.location,
                         .recursive = cycle,
                         .original_target = std::move(target_name),
                         .origin = term.id,
                         .ordinal = ordinal,
                         .possible = !ordinal}
                    );
                    if (!cycle && !indices_.contains(definition->symbol))
                        frame.pending.push_back(definition);
                };
                if (varies) {
                    std::unordered_set<const Function*> seen;
                    for (const auto& candidate : alternatives)
                        if (candidate.target && seen.insert(candidate.target).second)
                            invoke(candidate.target, term.receiver, candidate.target->symbol, {});
                    std::ranges::reverse(frame.pending);
                    continue;
                }
                const auto possible = [&](std::string_view path, const std::string& address) {
                    auto [it, fresh] =
                        possible_.try_emplace(std::pair{owner(fn), std::string(path)});
                    if (fresh)
                        it->second = workload::possible_calls(modules_, owner(fn), path);
                    for (const auto* definition : it->second) {
                        observe_receiver(*definition, definition->owner);
                        invoke(definition, address + "[*]", definition->symbol, std::nullopt);
                    }
                };
                if (term.op == "call" && !fn.parameters.empty()) {
                    for (const auto path : indirect_members(fn, term))
                        possible(path, fn.parameters.front() + "." + std::string(path));
                    std::ranges::reverse(frame.pending);
                    continue;
                }
                if (name.empty() || (term.op != "call_module" && term.op != "call_method"))
                    continue;
                const Member* group = modules_.member(owner(fn), name);
                if (!group)
                    continue;
                const bool sequential = module_op(group->target) == "sequential";
                if (!sequential && group->kind != "field" && !group->attributes.contains("dynamic"))
                    continue;
                const std::string address =
                    term.op == "call_method" ? term.receiver + "." + name : term.receiver;
                Member instance = *group;
                instance.name = name;
                const auto slots =
                    sequential ? modules_.occurrences(owner(fn), instance) : std::nullopt;
                if (!slots || std::ranges::any_of(*slots, [](const auto& slot) {
                        return slot.field->kind != "module" || slot.field->target.empty();
                    })) {
                    possible(name, address);
                } else {
                    for (std::size_t ordinal = 0; ordinal < slots->size(); ++ordinal) {
                        const auto& slot = slots->at(ordinal);
                        const auto* definition = modules_.method(slot.field->target, "forward");
                        if (!definition)
                            continue;
                        observe_receiver(*definition, slot.field->target);
                        nested_[outer].push_back({slot.member, result_.calls.size()});
                        invoke(
                            definition,
                            address + slot.member.substr(name.size()),
                            slot.field->target + ".forward",
                            ordinal
                        );
                    }
                }
                std::ranges::reverse(frame.pending);
            }
        }
    }

    // Named calls and implicit container slots participate in the same
    // fixed point. Only their argument binding differs.
    bool
    apply(
        std::size_t caller,
        std::size_t site,
        Arguments arguments,
        TensorFacts& facts,
        const RefinedType*& returned
    ) {
        auto& edge = result_.calls[site];
        const auto index = indices_.at(edge.target);
        auto& target = result_.functions[index];
        const auto& fn = result_.program.functions[index];
        if (!edge.recursive && (!arguments.strides.empty() || strides_.contains(&edge))) {
            auto& known = strides_[&edge];
            if (arguments.strides != known) {
                for (const auto& [key, _] : arguments.strides)
                    known_arguments_.emplace(site, "stride." + key);
                known = std::move(arguments.strides);
                changes_[index].incoming = true;
            }
        }
        if (!edge.recursive && edge.inputs != arguments.types)
            changes_[index].incoming = true;
        edge.inputs = std::move(arguments.types);
        if (!edge.recursive && (!arguments.scalars.empty() || scalars_.contains(&edge))) {
            auto& known = scalars_[&edge];
            if (arguments.scalars != known) {
                for (const auto& [key, _] : arguments.scalars)
                    known_arguments_.emplace(site, key);
                known = std::move(arguments.scalars);
                changes_[index].incoming = true;
            }
        }
        if (!edge.recursive) {
            for (const auto& [key, type] : edge.inputs)
                if (type.shape)
                    known_arguments_.emplace(site, key);
            const auto live = exits_.find(index);
            const auto& outputs = live == exits_.end() ? fn.outputs : live->second.values;
            if (live != exits_.end() && live->second.result)
                returned = &*live->second.result;
            return transfer_return(
                fn,
                outputs,
                returned,
                target,
                edge,
                returned_[index],
                returned_[caller],
                facts
            );
        }
        return false;
    }

    struct Execution {
        std::size_t caller;
        const Term& term;
        std::span<const ImplicitCall> pending;
        std::vector<ValueType>& types;
        std::optional<Id> aggregate;
    };

    TensorFacts
    step(const Member& layer, const TensorFacts& input, Execution& execution) {
        TensorFacts next;
        execution.aggregate.reset();
        if (!execution.pending.empty()
            && result_.calls[execution.pending.front().edge].ordinal == execution.types.size()) {
            const auto site = execution.pending.front().edge;
            execution.pending = execution.pending.subspan(1);
            const auto& edge = result_.calls[site];
            const auto& callee = result_.program.functions[indices_.at(edge.target)];
            const auto formals = parameters(callee);
            const auto& current = execution.term;
            const auto* read = execution.types.empty()
                                   ? result_.functions[execution.caller].refinements.at_use(
                                         current.id,
                                         current.inputs.front()
                                     )
                                   : nullptr;
            Arguments args;
            if (!formals.empty())
                args.bind(formals.front(), input, read);
            const RefinedType* returned = nullptr;
            if (apply(execution.caller, site, std::move(args), next, returned))
                execution.aggregate = edge.site;
        } else
            next = infer_module(layer, input);
        execution.types.push_back(next.type);
        return next;
    }

    [[nodiscard]] TensorFacts
    sequence(
        const Member& group,
        const std::string& cls,
        const FunctionFacts& summary,
        const TensorFacts& input,
        std::vector<TensorFacts>& slots,
        Execution& execution
    ) {
        slots.clear();
        const auto children = workload::children(modules_, cls, group, summary);
        if (!children)
            return {};
        TensorFacts result;
        bool complete = true;
        std::string work;
        for (const Member& layer : *children) {
            const auto& previous = slots.empty() ? input : slots.back();
            TensorFacts next;
            if (module_op(layer.target) == "sequential") {
                // One parent slot, one result. Preserve the outer slot
                // numbering used by source addresses and deployment.
                std::vector<TensorFacts> nested;
                next = sequence(layer, cls, summary, previous, nested, execution);
            } else
                next = step(layer, previous, execution);
            result.constraints
                .insert(result.constraints.end(), next.constraints.begin(), next.constraints.end());
            if (next.flops.empty())
                complete = false;
            else if (complete)
                work += (work.empty() ? "" : " + ") + next.flops;
            slots.push_back(std::move(next));
        }
        const auto& output = slots.empty() ? input : slots.back();
        result.type = output.type;
        result.dimensions = output.dimensions;
        result.scalar = output.scalar;
        const auto unknown =
            std::ranges::find_if(slots, [](const auto& value) { return !value.type.shape; });
        slots.erase(unknown, slots.end());
        if (complete)
            result.flops = work.empty() ? "0" : std::move(work);
        return result;
    }

    void
    evaluate(std::size_t i, bool propagate) {
        auto& function = result_.program.functions[i];
        auto& summary = result_.functions[i];
        auto& changed = changes_[i].values;
        const bool full = propagate && std::exchange(changes_[i].incoming, false);
        if (!full && changed.empty())
            return;
        if (full && !callers_[i].empty())
            summary.inputs = common_types(callers_[i], &CallEdge::inputs);
        const auto& edges = edges_[function.symbol];
        const auto strides = argument_strides(i);
        refinement::Flow flow(function, summary.facts, summary.refinements, returned_[i], strides);
        for (auto& term : function.terms) {
            // A changed predicate or alias also affects reads with no direct
            // data edge to it. Straight-line functions keep the sparse walk.
            if (!full
                && !flow.scoped()
                && !changed.contains(term.id)
                && std::ranges::none_of(term.inputs, [&](Id input) {
                       return changed.contains(input);
                   }))
                continue;
            const auto operands = flow.read(term);
            const auto name = attribute(term.attributes, "name");
            std::optional<Member> field;
            if (term.op == "member"
                || term.op == "parameter"
                || term.op == "buffer"
                || term.op == "call_module"
                || (term.op == "call_method"
                    && !term.attributes.contains("super")
                    && (term.attributes.contains("explicit")
                        || (!function.parameters.empty()
                            && term.receiver == function.parameters.front())))) {
                const auto key =
                    term.op.starts_with("call") ? attribute(term.attributes, "member") : name;
                field = workload::resolve(modules_, owner(function), key, summary);
                if (!field && summary.members.contains(key))
                    field = Member{.name = key, .type = summary.members.at(key)};
                if (field && field->type.shape && !term.op.starts_with("call"))
                    term.type = field->type;
            }
            if (field && field->kind == "module") {
                if (term.op == "call_method" && !term.attributes.contains("explicit")) {
                    // Method lookup has the owner's address. Module lookup
                    // needs the callable itself, including on implicit state
                    // reads and on subsequent visits to the same receiver.
                    term.receiver = detail::join(term.receiver, option(term, "member"));
                    if (const auto site = edges.find(term.id); site != edges.end())
                        result_.calls[site->second].receiver = term.receiver;
                    term.op = "call_module";
                    term.target = field->target + ".forward";
                } else if (term.op == "call_module" && owner(function) != function.owner)
                    term.target = field->target + ".forward";
            }
            auto facts = infer_tensor(term, operands, field ? &*field : nullptr);
            bool aggregate = false;
            if (term.op == "call_module"
                && field
                && module_op(field->target) == "sequential"
                && operands.size() == 1) {
                auto& types = function.sequence_types[term.id];
                types.clear();
                Execution body{i, term, {}, types};
                if (const auto site = edges.find(term.id); site != edges.end())
                    if (const auto nested = nested_.find(site->second); nested != nested_.end())
                        body.pending = nested->second;
                facts = sequence(
                    *field,
                    owner(function),
                    summary,
                    operands.front(),
                    summary.slots[term.id],
                    body
                );
                workload::overlay(facts.type, term.type);
                if (body.aggregate && returned_[i].contains(*body.aggregate)) {
                    returned_[i].insert_or_assign(term.id, returned_[i].at(*body.aggregate));
                    aggregate = true;
                } else
                    aggregate = returned_[i].erase(term.id) != 0;
            }
            if (term.op == "argument" && summary.inputs.contains(name)) {
                facts.type = summary.inputs.at(name);
                if (!facts.type.shape && !scalars_.empty())
                    facts.scalar = common_scalar(i, name);
            }
            const RefinedType* returned = nullptr;
            facts.type.dtype = element_name(facts.type.dtype);
            if (const auto site = edges.find(term.id); site != edges.end()) {
                auto& edge = result_.calls[site->second];
                if (!edge.target.empty()) {
                    term.target = edge.target;
                    const auto index = indices_.at(edge.target);
                    const auto& fn = result_.program.functions[index];
                    auto arguments = bind_arguments(fn, term, operands, summary.refinements);
                    aggregate = apply(i, site->second, std::move(arguments), facts, returned);
                }
            }
            const bool refined = flow.define(term, facts, field ? &*field : nullptr, returned);
            if (!full) {
                const auto& prior = summary.facts.at(term.id);
                // Selection reads through aggregate values to their operands,
                // even when the aggregate itself has no tensor type.
                if (refined
                    || aggregate
                    || term.op == "list"
                    || term.op == "tuple"
                    || term.op == "slice"
                    || workload::section_source(term.op)
                    || prior.type != facts.type
                    || prior.dimensions != facts.dimensions
                    || prior.scalar != facts.scalar)
                    changed.insert(term.id);
                else
                    changed.erase(term.id);
            }
            summary.facts.insert_or_assign(term.id, std::move(facts));
        }
        bool exits_changed = false;
        if (!function.outputs.empty() && !callers_[i].empty()) {
            auto live = reachable_outputs(function, summary);
            auto& prior = exits_[i];
            exits_changed = prior != live;
            prior = std::move(live);
        }
        if (full || exits_changed || std::ranges::any_of(function.outputs, [&](Id id) {
                return changed.contains(id);
            }))
            for (const CallEdge* caller : callers_[i])
                changes_[indices_.at(caller->caller)].values.insert(caller->source_site());
        changed.clear();
    }

public:
    explicit Linker(const Program& program)
        : input_(program),
          modules_(program) {
        result_.program.models = program.models;
        result_.program.attributes = program.attributes;
    }

    Linkage
    run(const LinkRequest& request) {
        if (request.entry.empty() && request.inputs.empty()) {
            for (const auto& fn : input_.functions) {
                result_.roots.push_back(fn.symbol);
                discover(fn);
            }
        } else {
            const Entry root = entry(input_, modules_, request);
            selected_ = true;
            result_.roots.push_back(root.function.symbol);
            do {
                if (rediscover_) {
                    result_.program.functions.clear();
                    result_.functions.clear();
                    result_.calls.clear();
                    indices_.clear();
                    edges_.clear();
                    nested_.clear();
                    receivers_.clear();
                    rediscover_ = false;
                }
                observe_receiver(root.function, root.owner);
                discover(root.function);
            } while (rediscover_);
            result_.functions.back().inputs =
                bind_inputs(root.function, request, InputScope::Bound);
        }
        receivers(request);
        for (std::size_t i = 0; i < result_.functions.size(); ++i)
            result_.functions[i].invariants = refinement::invariants(result_.program.functions[i]);
        // Postorder puts dependencies first. Propagate argument shapes down,
        // then return facts up. Back edges are retained as recursive calls.
        changes_.resize(result_.functions.size());
        returned_.resize(result_.functions.size());
        std::size_t seen;
        do {
            for (std::size_t i = result_.functions.size(); i-- > 0;)
                evaluate(i, true);
            seen = known_arguments_.size();
            for (std::size_t i = 0; i < result_.functions.size(); ++i)
                evaluate(i, false);
            // In b(a(x)), the upward walk may reveal a tensor rank or a
            // scalar value for b. A site can discover each slot once.
        } while (known_arguments_.size() != seen);
        for (auto& function : result_.program.functions) {
            const auto& table = result_.functions[indices_.at(function.symbol)].facts;
            for (auto& term : function.terms) {
                const auto& facts = table.at(term.id);
                term.type = facts.type;
                if (facts.type.shape && !term.op.starts_with("call"))
                    term.attributes.erase("value_kind");
                if (facts.scalar)
                    term.attributes["value_kind"] = "scalar";
                else if (facts.dimensions)
                    term.attributes["value_kind"] = "dimensions";
            }
        }
        infer_value_domains(result_.program);
        for (auto& model : result_.program.models) {
            // A linked body retains only reachable methods. Capture the
            // axis fact supplied by the constructor before its declaration
            // goes out of scope. The extent itself can still vary at runtime.
            for (Member& field : model.members)
                if (field.attributes.contains("normalized_shape")
                    && !field.attributes.contains("normalized_rank")
                    && one_feature_axis(modules_, model.symbol, field))
                    field.attributes.emplace("normalized_rank", "1");
            const auto* forward = modules_.method(model.symbol, "forward");
            if (!forward || owner(*forward) != model.symbol || !indices_.contains(forward->symbol))
                continue;
            const auto& summary = result_.functions[indices_.at(forward->symbol)];
            for (auto& field : model.members)
                field = workload::instantiate(std::move(field), summary.bindings, summary.members);
            if (auto extra = resolved_.find(model.symbol); extra != resolved_.end())
                for (auto& [_, field] : extra->second)
                    model.members.push_back(std::move(field));
        }
        return std::move(result_);
    }
};

std::string
observed_dtype(const Program& program, const Function& fn) {
    // Combining independently compiled units scopes each trace's metadata
    // to the functions originating in that unit.
    const auto unit = fn.attributes.find("unit.trace.dtype");
    const std::string recorded =
        unit != fn.attributes.end() ? unit->second : attribute(program.attributes, "trace.dtype");
    if (!recorded.empty())
        return std::string(element_name(recorded));
    if (!fn.attributes.contains("trace.scope"))
        return {};

    // Older traces sometimes label only the recorded results. A uniform
    // arithmetic trace can price that format, but a cast, an unknown result
    // or a mixed trace cannot determine a single arithmetic channel.
    std::string_view uniform;
    for (const Term& term : fn.terms) {
        if (term.target.empty())
            continue; // Synthetic operand, view or scalar.
        if (term.effect != Effect::Pure
            || classify_operator(term.op) == OperatorClass::Other
            || !term.attributes.contains("trace.out_dtype")
            || term.type.dtype.empty())
            return {};
        const std::string_view dtype = element_name(term.type.dtype);
        if (!uniform.empty() && uniform != dtype)
            return {};
        uniform = dtype;
    }
    return std::string(uniform);
}

} // namespace

EntrySignature
entry_signature(const Program& program, const LinkRequest& request) {
    const bool selected = !request.entry.empty() || !request.inputs.empty();
    if (selected || program.functions.size() == 1) {
        const Function& fn = selected ? entry(program, Signatures{program}, request).function
                                      : program.functions.front();
        return {bind_inputs(fn, request, InputScope::Signature), observed_dtype(program, fn)};
    }
    EntrySignature signature;
    if (!program.functions.empty())
        signature.observed_dtype = observed_dtype(program, program.functions.front());
    for (const Function& fn : program.functions) {
        if (!signature.observed_dtype.empty()
            && signature.observed_dtype != observed_dtype(program, fn))
            signature.observed_dtype.clear();
        for (auto& [name, type] : bind_inputs(fn, request, InputScope::Signature))
            signature.inputs.emplace(fn.symbol + "." + name, std::move(type));
    }
    return signature;
}

EntrySignature
entry_signature(const Linkage& linked) {
    // The single selected definition ends its dependency postorder. Its
    // summary already resolves positional arguments and inherited methods;
    // a session reprice must not rebuild the project-wide symbol index.
    if (linked.roots.size() == 1) {
        const Function& root = linked.program.functions.back();
        EntrySignature signature{
            linked.functions.back().inputs,
            observed_dtype(linked.program, root)
        };
        declarations(signature.inputs, root, InputScope::Signature);
        return signature;
    }
    return entry_signature(linked.program);
}

Linkage
link_program(const Program& program, const LinkRequest& request) {
    return Linker(program).run(request);
}

std::map<Id, ValueType>
edge_types(const FunctionFacts& summary, const CallEdge& edge) {
    const auto bindings = edge_bindings(summary, edge);
    std::map<Id, ValueType> result;
    for (const auto& [id, facts] : summary.facts)
        result.emplace_hint(result.end(), id, workload::specialize(facts.type, bindings));
    return result;
}

Attributes
edge_bindings(const FunctionFacts& summary, const CallEdge& edge) {
    Attributes bindings = edge.bindings;
    bind_axes(bindings, summary.inputs, edge.inputs);
    bind_axes(bindings, summary.members, edge.members, "state.");
    return bindings;
}

Attributes
edge_bindings(const FunctionFacts& summary, const CallEdge& edge, const Attributes& parent) {
    Attributes bindings = edge_bindings(summary, edge);
    if (!parent.empty()) {
        // A shared definition introduces formal axes. A single-caller helper
        // can instead carry its caller's symbols through the body unchanged.
        for (auto& [_, text] : bindings)
            text = workload::substitute(text, parent);
        bindings.insert(parent.begin(), parent.end());
    }
    return bindings;
}

} // namespace proofline::semantics
