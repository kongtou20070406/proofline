#include "dispatch_regions.hpp"
#include "graph_fusion_binding.hpp"
#include "proofline/semantics/module_path.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Alternative;
using deploy::Context;
using deploy::Dispatch;
using deploy::SlotRange;
using semantics::Computation;
using semantics::Function;
using semantics::ModuleCall;
using semantics::SourceSpan;
using semantics::Term;
using Strings = std::vector<std::string>;
using std::to_string;
} // namespace

// A set of operations wholly inside a container owns a half-open range of
// its logical slots. Two disjoint ranges then need just one source edit.
std::optional<SlotRange>
internal_range(const Computation& computation, std::span<const Id> members) {
    if (members.empty())
        return {};
    const auto* call = computation.call(computation.origin(members.front()));
    if (!call || call->containers.empty())
        return {};
    std::size_t begin = call->steps.size(), end = 0;
    for (Id id : members) {
        const auto* step = computation.step(id);
        if (!step || step->origin != call->origin)
            return {};
        begin = std::min(begin, step->ordinal);
        end = std::max(end, step->ordinal + 1);
    }
    if (end - begin != members.size())
        return {};
    return SlotRange{call->origin, begin, end};
}

namespace {
const std::string&
invoked_receiver(const semantics::ModuleStep& step) {
    return step.wrappers.empty() ? step.receiver : step.wrappers.front().receiver;
}

using SelectedDevice = std::shared_ptr<const DeviceSite>;

// A cut can start or finish inside a call, for example when a functional
// consumer reads the result of a container. Its unselected steps are host
// operations. Keep their live continuation separate from the untouched
// reference call, so a failed launch never repeats an evaluated prefix.
struct Continuation {
    const Computation& computation;
    const Invocation& cut;
    const std::string& prefix;
    std::unordered_map<Id, std::string> values;
    std::string prepare, resume;

    std::string
    steps(
        const ModuleCall& call,
        std::size_t begin,
        std::size_t end,
        const std::string& value,
        std::string_view indent
    ) const {
        std::string code;
        for (std::size_t i = begin; i < end; ++i) {
            const auto& layer = computation.steps.at(call.steps[i]);
            const auto path = relative(call, invoked_receiver(layer), false, cut.receivers);
            code += indent;
            code += value + " = " + path + "(" + value + ")\n";
        }
        return code;
    }

    void
    incoming(Id id, const std::string& argument) {
        const auto* step = computation.step(id);
        if (!step || step->origin == id) {
            values.emplace(id, argument);
            return;
        }
        const auto& call = computation.calls.at(step->origin);
        const std::string name = prefix + "prefix_" + to_string(id);
        values.emplace(id, name);
        prepare += "    " + name + " = " + argument + "\n";
        prepare += steps(call, 0, step->ordinal + 1, name, "    ");
        resume += steps(call, step->ordinal + 1, call.steps.size(), name, "        ");
    }

    std::string
    finish(Id output, const std::string& variable) const {
        const auto* step = computation.step(output);
        if (!step || step->origin == output)
            return {};
        const auto& call = computation.calls.at(step->origin);
        return steps(call, step->ordinal + 1, call.steps.size(), variable, "    ");
    }
};

} // namespace

bool
bind_continuation(const Binding& binding, std::span<const Device> sites, Alternative& result) {
    const auto& ctx = binding.context;
    const auto& fn = binding.original;
    const auto& computation = binding.function.computation;
    const auto& last = sites.back();
    const auto* root = binding.source.definition(computation.origin(*last->result));
    if (!root || fn.parameters.empty())
        return false;
    const auto anchor = root->location;
    const auto prefix = ctx.prefix(anchor.file);
    const bool direct = ctx.settings.dispatch == Dispatch::Static;
    Invocation cut{root->id, {}, {}, last};
    cut.outlined = true;
    std::vector<Id> incoming;
    std::unordered_set<Id> seen, produced;
    // Merge only the lexical occurrence, retaining every launch and ABI
    // from the planner. A later use may consume a hidden previous result.
    for (const auto& site : sites) {
        for (Id member : site->kernel.members)
            if (const Id origin = computation.origin(member); seen.insert(origin).second)
                cut.members.push_back(origin);
        cut.members
            .insert(cut.members.end(), site->kernel.metadata.begin(), site->kernel.metadata.end());
        const auto add = [&](Id id) {
            const auto* state = computation.state(id);
            if ((state && state->implicit)
                || produced.contains(id)
                || std::ranges::find(incoming, id) != incoming.end())
                return;
            incoming.push_back(id);
            if (const auto* step = computation.step(id); step && step->id != step->origin) {
                const auto& call = computation.calls.at(step->origin);
                cut.inputs.push_back(call.inputs.front());
                cut.retained.emplace_back(step->origin, prefix + "prefix_" + to_string(id));
            } else {
                cut.inputs.push_back(id);
            }
        };
        for (Id input : site->kernel.inputs)
            add(input);
        if (site->kernel.live_epsilon)
            add(*site->kernel.live_epsilon);
        produced.insert(*site->result);
    }
    binding.capture_receivers(cut);
    auto bound = binding.source.bind(cut, std::array{cut.root});
    if (!bound)
        return false;
    binding.observe_omissions(cut, *bound, result);
    Continuation body{computation, cut, prefix};
    Strings before;
    for (std::size_t i = 0; i < incoming.size(); ++i) {
        body.incoming(incoming[i], bound->arguments[i]);
        const auto* step = computation.step(incoming[i]);
        if (direct || !step || step->id == step->origin)
            continue;
        const auto& call = computation.calls.at(step->origin);
        const auto& alias = last->alias;
        if (before.empty())
            before = {
                alias + "._device_runtime",
                alias + "._pl_module_entry(" + fn.parameters.front() + ")"
            };
        for (const auto& group : call.containers)
            container_checks(
                before,
                alias,
                relative(call, group.receiver, false, cut.receivers),
                group
            );
    }
    Strings checks;
    const std::string value = prefix + "value";
    for (const auto& site : sites) {
        site->span = anchor;
        site->captured = true;
        if (!direct)
            site->chain = sites.front()->key;
        for (Id id : site->kernel.inputs) {
            if (const auto* slot = computation.state(id); slot && slot->implicit) {
                const auto& call = computation.calls.at(slot->origin);
                site->arguments.push_back(relative(call, slot->receiver, false, cut.receivers));
            } else {
                site->arguments.push_back(body.values.at(id));
            }
        }
        if (site->kernel.live_epsilon)
            site->arguments.push_back(body.values.at(*site->kernel.live_epsilon));
        if (!bind_module_guards(
                *site,
                result,
                ctx,
                fn,
                binding.function,
                site->kernel.members,
                cut.receivers
            ))
            return false;
        for (const auto& guard : site->module_guards)
            if (std::ranges::find(checks, guard) == checks.end())
                checks.push_back(guard);
        body.values.emplace(*site->result, value);
    }
    if (std::ranges::find(bound->names, fn.parameters.front()) == bound->names.end())
        bound->names.push_back(fn.parameters.front());
    const std::string entry = prefix + last->key + "(" + join(bound->names) + ")";
    std::string code = "def " + entry + ":\n";
    if (!before.empty())
        code += "    if not ("
                + module_conditions(before)
                + "):\n"
                  "        return "
                + bound->references.front()
                + "\n";
    code += body.prepare;
    if (direct) {
        for (const auto& site : sites)
            code += "    " + value + " = " + site->expression(ctx) + "\n";
    } else {
        const auto invoke = deploy::detail::sequence_expression(result.devices);
        // The prefix may run user code; observe the live consumer *after*
        // that execution and resume from its output on any kind of miss.
        code += "    if not "
                + guarded_hit(checks, value, invoke, "\n    ")
                + ":\n"
                + body.resume
                + "        return "
                + bound->residual.value_or(bound->references.front())
                + "\n";
    }
    code += body.finish(*last->result, value);
    code += "    return " + value + "\n";
    result.helpers.push_back({anchor.file, "gpu.3." + last->key, std::move(code), {}});
    result.edits = std::move(bound->edits);
    result.absorbed_calls = std::move(bound->absorbed_calls);
    result.edits.push_back({anchor, capture_expression(bound->bindings, entry)});
    return true;
}

namespace {
// Several independently selected regions may live inside one invocation.
// The planner owns the order of steps; the linker joins adjacent launches
// without moving a host operation through a device boundary.
struct Sequence {
    const Computation& computation;
    const ModuleCall& call;
    const Function& definition;
    Alternative& owner;
    std::vector<std::pair<SlotRange, SelectedDevice>> schedule;

    void
    append(Alternative& choice, bool direct) {
        for (const auto& device : choice.devices) {
            const auto part = internal_range(computation, device->kernel.members);
            schedule.emplace_back(part.value(), device);
        }
        // A multiversion run is linked here with its own single-output ABI.
        // Static specializations still share the normal final launch pass,
        // including propagation of step-specific input shapes.
        if (!direct)
            choice.devices.clear();
        if (&choice != &owner)
            choice.edits.clear();
    }

    // A user operation between launches may replace any later child. Resume
    // the original iteration at its live position, including enclosing
    // containers, rather than replaying the already-observed prefix.
    std::string
    resume(const std::string& alias, std::size_t begin) {
        if (paths.empty()) {
            paths = semantics::step_paths(call);
            const auto& site = *schedule.front().second;
            owner.helpers.push_back(
                {site.span.file,
                 "gpu.0a.continuation",
                 R"PY(
def _pl_resume(module, value, path):
    start = path[0]
    if len(path) > 1:
        value = _pl_resume(module[start], value, path[1:])
        start += 1
    for index, layer in enumerate(module):
        if index >= start:
            value = layer(value)
    return value
)PY",
                 site.sidecar}
            );
        }
        auto path = std::span<const std::size_t>(paths.at(begin));
        while (path.size() > 1 && path.back() == 0)
            path = path.first(path.size() - 1);
        Strings parts;
        for (auto index : path)
            parts.push_back(to_string(index));
        return "        return " + alias + "._pl_resume(module, value, (" + join(parts) + ",))\n";
    }

    std::vector<std::vector<std::size_t>> paths;

    std::string
    reference(std::size_t begin, std::size_t end, std::string_view indent) const {
        std::string code;
        for (std::size_t i = begin; i < end; ++i) {
            const auto& step = computation.steps.at(call.steps[i]);
            // Host work observes the live module table. Only generated
            // launches inside one uninterrupted run use a common snapshot.
            code += indent;
            code += "value = module"
                    + invoked_receiver(step).substr(call.receiver.size())
                    + "(value)\n";
        }
        return code;
    }

    void
    publish(const Context& ctx, deploy::Plan& plan) {
        std::ranges::sort(schedule, {}, [](const auto& item) { return item.first.begin; });
        const auto& term = *std::ranges::find(definition.terms, call.origin, &Term::id);
        const auto* operand = deploy::syntax::operand(ctx, term);
        const bool direct = ctx.settings.dispatch == Dispatch::Static;
        const auto file = term.location.file;
        const std::string key = "sequence_" + to_string(term.location.begin);
        const auto name = ctx.prefix(file) + key;
        std::string code = "def " + name + "(owner, module, value):\n";
        const auto& alias = schedule.front().second->alias;
        const auto fallback = term.attributes.contains("explicit") ? "module.forward" : "module";
        const auto input = term.attributes.contains("keywords") ? "input=value" : "value";
        const std::string original =
            std::string("        return ") + fallback + "(" + input + ")\n";
        const Strings entry{alias + "._device_runtime", alias + "._pl_module_entry(owner)"};
        if (!direct) {
            Strings checks = entry;
            // Host compilers and training enter the whole original call,
            // before enumerating or reading any of its children.
            for (const auto& group : call.containers) {
                const auto receiver = "module" + group.receiver.substr(call.receiver.size());
                container_checks(checks, alias, receiver, group);
            }
            code += "    if not (" + module_conditions(checks) + "):\n" + original;
        } else {
            code += "    slots = tuple(module)\n";
        }

        std::size_t cursor = 0;
        for (std::size_t i = 0; i < schedule.size();) {
            const auto begin = schedule[i].first.begin;
            code += reference(cursor, begin, "    ");
            if (direct) {
                code += "    value = " + schedule[i].second->expression(ctx) + "\n";
                cursor = schedule[i++].first.end;
                continue;
            }
            std::vector<SelectedDevice> run;
            do {
                run.push_back(schedule[i].second);
                cursor = schedule[i++].first.end;
            } while (i < schedule.size() && schedule[i].first.begin == cursor);
            // Snapshot only the current run. An opaque host operation may
            // replace children, change their options, or register hooks.
            code += "    slots = tuple(module)\n";
            Strings checks;
            if (begin) {
                checks = entry;
                checks.push_back("len(slots) == " + to_string(call.containers.front().size));
                for (const auto& group : call.containers)
                    if (group.receiver != call.receiver
                        && group.begin < cursor
                        && begin < group.end)
                        container_checks(
                            checks,
                            alias,
                            relative(call, group.receiver, true),
                            group
                        );
            }
            std::unordered_set<std::string_view> unique(entry.begin(), entry.end());
            for (const auto& device : run)
                for (const auto& requirement : device->module_guards)
                    if (unique.emplace(requirement).second)
                        checks.push_back(requirement);
            if (!checks.empty())
                code += "    if not ("
                        + module_conditions(checks)
                        + "):\n"
                        + (begin ? resume(alias, begin) : original);
            const auto invoke =
                deploy::detail::sequence_call(ctx, definition.symbol, run, owner, plan);
            code += "    output = "
                    + invoke
                    + "\n"
                      "    if output is None:\n"
                    + reference(begin, cursor, "        ")
                    + "    else:\n"
                      "        value = output\n"
                      "        del output\n";
        }
        code += reference(cursor, call.steps.size(), "    ") + "    return value\n";
        owner.helpers.push_back({file, "gpu.3." + key, std::move(code), {}});
        owner.edits.front().replacement = name
                                          + "("
                                          + definition.parameters.front()
                                          + ", "
                                          + call.receiver
                                          + ", "
                                          + deploy::syntax::expression(ctx, operand)
                                          + ")";
    }
};
} // namespace

void
realize_sequences(const Context& context, deploy::Families& families, deploy::Plan& plan) {
    std::map<std::pair<std::string_view, Id>, Sequence> groups;
    const bool direct = context.settings.dispatch == Dispatch::Static;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto selected = plan.decisions[i].decision.selected;
        if (!selected)
            continue;
        auto& family = families[i];
        auto& variant = family.alternatives.at(selected - 1);
        if (!variant.slots)
            continue;
        const Id id = variant.slots->call;
        const auto& computation = context.tensor_function(family.symbol)->computation;
        auto [it, fresh] = groups.try_emplace(
            {family.symbol, id},
            computation,
            computation.calls.at(id),
            *context.function(family.symbol),
            variant
        );
        it->second.append(variant, direct);
    }
    for (auto& [key, sequence] : groups)
        sequence.publish(context, plan);
}

} // namespace proofline::transformation::graph_fusion
