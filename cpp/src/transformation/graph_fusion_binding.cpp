#include "graph_fusion_binding.hpp"
#include "deferred_receiver.hpp"

#include "module_observation.hpp"
#include "proofline/semantics/source_map.hpp"
#include "source_syntax.hpp"
#include "weights.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <type_traits>
#include <unordered_set>

namespace proofline::transformation::deploy {

std::string
module_type(
    const Context& ctx,
    semantics::SourceSpan scope,
    std::string_view target,
    const graph_fusion::Source* source
) {
    if (target.ends_with(".forward"))
        target.remove_suffix(std::string_view(".forward").size());
    if (target.starts_with("torch."))
        return ctx.torch_alias(scope.file) + std::string(target.substr(5));
    const auto spelling = ctx.index.spelling(scope.file, target);
    if (!spelling)
        return {};
    const auto base = spelling->substr(0, spelling->find('.'));
    // A locally bound name must not hide the class selected by the index.
    if (!source || source->mentions(base, scope))
        return "globals()['" + base + "']" + spelling->substr(base.size());
    return *spelling;
}

std::string
wrapper_check(
    const Context& ctx,
    semantics::SourceSpan scope,
    const semantics::Wrapper& wrapper,
    std::string_view receiver
) {
    const auto expected = module_type(ctx, scope, wrapper.target);
    if (expected.empty())
        return {};
    const std::string layer(receiver);
    return "(type("
           + layer
           + ") is "
           + expected
           + (ctx.settings.allows_training_autograd() ? "" : " and not " + layer + ".training")
           + " and not "
           + module_observation(layer)
           + ")";
}

} // namespace proofline::transformation::deploy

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
using semantics::StateRead;
using semantics::Term;
using Strings = std::vector<std::string>;
using Ids = std::vector<Id>;
using std::to_string;

// Only an invocation being substituted needs these observations. Functional
// calls with the very same tensor program still just read their lexical ports.
const std::string&
module_entry(bool training_autograd) {
    static const std::string inference_code =
        R"PY(
def _pl_module_entry(owner: torch.nn.Module) -> bool:
    if _compiling() or owner.training or torch.is_grad_enabled() or _pl_execution_mode():
        return False
    registry = torch.nn.modules.module
    return not )PY"
        + deploy::hook_observation("registry._global_")
        + R"PY(


def _pl_module(layer: torch.nn.Module, expected: type) -> bool:
    return type(layer) is expected and not layer.training and not )PY"
        + deploy::module_observation("layer")
        + "\n";
    static const std::string training_code =
        R"PY(
def _pl_module_entry(owner: torch.nn.Module) -> bool:
    if _compiling() or _pl_execution_mode():
        return False
    registry = torch.nn.modules.module
    return not )PY"
        + deploy::hook_observation("registry._global_")
        + R"PY(


def _pl_module(layer: torch.nn.Module, expected: type) -> bool:
    return type(layer) is expected and not )PY"
        + deploy::module_observation("layer")
        + "\n";
    return training_autograd ? training_code : inference_code;
}

} // namespace

void
observe_module_entry(
    DeviceSite& site,
    Alternative& result,
    const std::string& owner,
    bool training_autograd
) {
    if (!site.module_guards.empty())
        return;
    if (!site.packed)
        site.module_guards.push_back(site.alias + "._device_runtime");
    site.module_guards.push_back(site.alias + "._pl_module_entry(" + owner + ")");
    result.helpers.push_back(
        {site.span.file, "gpu.0a.modules", module_entry(training_autograd), site.sidecar}
    );
}

namespace {

std::string
literal(const semantics::Observation& observation) {
    return std::visit(
        [](const auto& value) -> std::string {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::monostate>)
                return "None";
            else if constexpr (std::is_same_v<T, bool>)
                return value ? "True" : "False";
            else if constexpr (std::is_same_v<T, std::string>) {
                std::string text = "'";
                for (char c : value) {
                    if (c == '\'' || c == '\\')
                        text += '\\';
                    text += c;
                }
                return text + "'";
            } else if constexpr (std::is_same_v<T, semantics::Shape>)
                return "(" + join(value) + (value.size() == 1 ? ",)" : ")");
            else {
                std::array<char, 64> text{};
                const auto result = std::to_chars(text.data(), text.data() + text.size(), value);
                return std::string(text.data(), result.ptr);
            }
        },
        observation
    );
}

void
append_once(Strings& names, std::string value) {
    if (std::ranges::find(names, value) == names.end())
        names.push_back(std::move(value));
}

} // namespace

// Within the outlined body a container is a live argument, not the lookup
// that happened to bind it at this particular Python call site.
std::string
relative(const ModuleCall& call, const std::string& path, bool outlined, Receivers receivers) {
    if (outlined)
        return path == call.receiver ? "module" : "slots" + path.substr(call.receiver.size());
    for (const auto& [id, name] : receivers)
        if (id == call.origin)
            return name + path.substr(call.receiver.size());
    return path;
}

void
container_checks(
    Strings& checks,
    const std::string& alias,
    const std::string& receiver,
    const semantics::Container& group
) {
    const std::string base = alias + ".torch.nn.Sequential";
    if (group.implementation.empty()) {
        checks.push_back(alias + "._pl_module(" + receiver + ", " + base + ")");
    } else {
        checks.push_back(deploy::inherited_module(receiver, base));
        checks.push_back("type(" + receiver + ").__iter__ is " + base + ".__iter__");
        checks.push_back(alias + "._pl_module(" + receiver + ", type(" + receiver + "))");
    }
    checks.push_back("len(" + receiver + ") == " + to_string(group.size));
}

namespace {

// A module descriptor is a property of the physical call interface. Emit
// its exact observer once, however many times that descriptor occurs. Read
// the receiver and its state once per invocation; both the applicability
// decision and the launch consume the same live values.
void
observe_step(
    DeviceSite& site,
    Alternative& result,
    const Context& ctx,
    const Computation& computation,
    const semantics::ModuleStep& step,
    const std::string& receiver
) {
    const bool inherited = step.attributes.contains("implementation");
    const auto& base = step.target;
    std::string test =
        inherited ? deploy::inherited_module("layer", base) + " and _pl_module(layer, type(layer))"
                  : "_pl_module(layer, " + base + ")";
    for (const auto& [key, value] : step.observations)
        test += " and layer." + key + " == " + literal(value);
    const auto roles = semantics::state_roles({.target = step.target});
    if (roles.empty() && step.observations.empty() && !inherited) {
        append_once(
            site.module_guards,
            site.alias + "._pl_module(" + receiver + ", " + site.alias + "." + step.target + ")"
        );
        return;
    }
    const auto ports = ctx.prefix(site.span.file) + "state_" + to_string(step.id);
    std::string reads;
    Strings output;
    for (const auto role : roles) {
        const auto input = std::ranges::find_if(step.inputs, [&](Id id) {
            const StateRead* slot = computation.state(id);
            return slot && slot->implicit && slot->role == role;
        });
        if (input == step.inputs.end()) {
            test += " and layer." + std::string(role) + " is None";
            continue;
        }
        const auto index = to_string(output.size());
        const auto local = "s" + index;
        reads += "    " + local + " = layer." + std::string(role) + "\n";
        output.push_back(local);
        for (std::size_t n = 0; n < site.kernel.inputs.size(); ++n)
            if (site.kernel.inputs[n] == *input && n < site.arguments.size())
                site.arguments[n] = ports + "[" + index + "]";
    }
    // A live module can be replaced without changing its class. Compare
    // the actual row contract, including each axis of a flattened suffix.
    bool check_affine_shape = false;
    if (step.attributes.contains("normalized_rank")
        && !step.observations.contains("normalized_shape")) {
        const auto& suffix = site.kernel.program.normalized_shape;
        if (!suffix.empty()) {
            Strings axes;
            for (const auto extent : suffix)
                axes.push_back(to_string(extent));
            test += " and layer.normalized_shape == (" + join(axes) + ",)";
        } else if (!output.empty()) {
            check_affine_shape = true;
        } else {
            site.live_suffix = "tuple(" + receiver + ".normalized_shape)";
        }
    }
    std::string code;
    if (output.empty()) {
        code = "    return " + test + "\n";
    } else {
        code = "    if not (" + test + "):\n        return None\n" + reads;
        code += "    if " + join(output, " is None or ") + " is None:\n        return None\n";
        if (check_affine_shape)
            code += "    if layer.normalized_shape != "
                    + output.front()
                    + ".shape:\n        return None\n";
        code += "    return (" + join(output) + ",)\n";
    }
    const auto name = "_pl_" + step.op + "_" + semantics::source_key(code);
    const auto read = site.alias + "." + name + "(" + receiver + ")";
    append_once(
        site.module_guards,
        output.empty() ? read : "(" + ports + " := " + read + ") is not None"
    );
    result.helpers.push_back(
        {site.span.file, "gpu.0b." + name, "def " + name + "(layer):\n" + code, site.sidecar}
    );
}

bool
observe(
    DeviceSite& site,
    Alternative& result,
    const Context& ctx,
    const Function& fn,
    const Computation& computation,
    std::span<const Id> members,
    bool outlined,
    Receivers receivers = {}
) {
    if (ctx.settings.dispatch == Dispatch::Static)
        return true;
    auto& conditions = site.module_guards;
    std::unordered_set<Id> entered;
    for (Id id : members) {
        const auto* step = computation.step(id);
        if (!step || step->op.empty())
            continue;
        const auto* call = computation.call(step->origin);
        if (!call || fn.parameters.empty() || step->receiver.empty() || step->target.empty())
            return false;
        observe_module_entry(
            site,
            result,
            outlined ? "owner" : fn.parameters.front(),
            ctx.settings.allows_training_autograd()
        );
        // Establish the container type and arity before indexing its slots,
        // and the live layer type before touching optional attributes.
        if (!outlined && entered.insert(call->origin).second) {
            for (const auto& group : call->containers) {
                const auto receiver = relative(*call, group.receiver, outlined, receivers);
                container_checks(conditions, site.alias, receiver, group);
            }
        }
        for (const auto& wrapper : step->wrappers) {
            std::string test = deploy::wrapper_check(
                ctx,
                fn.location,
                wrapper,
                relative(*call, wrapper.receiver, outlined, receivers)
            );
            if (test.empty())
                return false;
            append_once(conditions, std::move(test));
        }
        observe_step(
            site,
            result,
            ctx,
            computation,
            *step,
            relative(*call, step->receiver, outlined, receivers)
        );
    }
    return true;
}

// Restore the direct-call ABI only if substituting bound values into ports
// preserves Python's evaluation order. Reordered keywords bind once instead.
void
inline_captures(DeviceSite& site) {
    if (site.bindings.empty())
        return;
    Strings args = site.arguments;
    auto next = args.begin();
    for (const auto& [name, expr] : site.bindings) {
        next = std::find(next, args.end(), name);
        if (next == args.end())
            return;
        *next++ = expr;
    }
    if (std::ranges::none_of(site.bindings, [&](const auto& item) {
            return std::ranges::find(args, item.first) != args.end();
        })) {
        site.arguments = std::move(args);
        site.bindings.clear();
    }
}

} // namespace

bool
bind_module_guards(
    DeviceSite& site,
    Alternative& result,
    const Context& context,
    const Function& original,
    const tensor_ir::Function& function,
    std::span<const Id> members,
    Receivers receivers
) {
    return observe(
        site,
        result,
        context,
        original,
        function.computation,
        members,
        false,
        receivers
    );
}

std::string
capture_expression(
    std::span<const std::pair<std::string, std::string>> bindings,
    std::string code
) {
    if (bindings.empty())
        return code;
    Strings names, values;
    for (const auto& [name, expr] : bindings) {
        names.push_back(name);
        values.push_back(expr);
    }
    // At a full statement the region linker instead emits assignments.
    return "(lambda " + join(names) + ": " + code + ")(" + join(values) + ")";
}

std::string
capture_expression(const DeviceSite& site, std::string code) {
    return capture_expression(site.bindings, std::move(code));
}

namespace {

Device
install(
    const Context& context,
    const Choice& choice,
    const Launch& launch,
    SourceSpan anchor,
    std::string_view strategy,
    bool packed
) {
    const std::string key =
        std::string(strategy) + "_" + to_string(anchor.begin) + "_" + to_string(launch.root);
    auto site = packed ? emit_packed_site(context, anchor.file, launch.kernel, key, *launch.prelude)
                       : emit_site(
                             context,
                             anchor.file,
                             launch.kernel,
                             key,
                             launch.prelude ? &*launch.prelude : nullptr
                         );
    if (site) {
        site->span = anchor;
        site->result = launch.root;
        site->choice_id = choice.id;
    }
    return site;
}

// Keep the kernel's mathematical input order. Lexical expressions have
// already been evaluated in source order; implicit state reads happen after
// the observations protecting the substituted module invocation.
void
arguments(
    const Computation& computation,
    DeviceSite& site,
    const BoundRegion& bound,
    Receivers receivers
) {
    auto next = bound.arguments.begin();
    for (Id input : site.kernel.inputs) {
        if (const auto* port = computation.state(input); port && port->implicit)
            site.arguments.push_back(
                relative(computation.calls.at(port->origin), port->receiver, false, receivers)
            );
        else
            site.arguments.push_back(*next++);
    }
    if (site.kernel.live_epsilon)
        site.arguments.push_back(*next);
}

// Producer preparation consumes leaf parameters even when the callable
// captured at the original call site was a transparent wrapper.
std::vector<std::pair<Id, std::string>>
leaf_receivers(const Computation& computation, const Invocation& request) {
    auto layers = request.receivers;
    for (auto& [id, name] : layers)
        if (const auto* step = computation.step(id); step && !step->wrappers.empty()) {
            const auto& call = computation.calls.at(step->origin);
            name += step->receiver.substr(call.receiver.size());
        }
    return layers;
}

// The physical ABI can order the selected operations differently from their
// source. Check one lexical receiver at a time: after a hook miss the
// reference must perform every remaining lookup at its original use.
bool
observe_receivers(
    const Binding& binding,
    const Invocation& request,
    const BoundRegion& bound,
    Alternative& result,
    std::span<const Id> members
) {
    DeviceSite& site = *request.site;
    const auto observe_group = [&](std::span<const Id> steps) {
        return bind_module_guards(
            site,
            result,
            binding.context,
            binding.original,
            binding.function,
            steps,
            request.receivers
        );
    };
    if (bound.deferred.empty())
        return observe_group(members);
    const auto& computation = binding.function.computation;
    Ids order;
    for (Id id : members)
        if (computation.step(id)) {
            if (!binding.source.definition(computation.origin(id)))
                return false;
            order.push_back(id);
        }
    const auto origin = [&](Id id) { return computation.origin(id); };
    std::ranges::stable_sort(order, {}, [&](Id id) {
        return binding.source.definition(origin(id))->location.begin;
    });
    std::span<const Id> rest(order);
    for (const auto& receiver : bound.deferred) {
        const auto first = std::ranges::find(rest, receiver.id, origin);
        if (first == rest.end() || !observe_group(rest.first(first - rest.begin())))
            return false;
        site.module_guards.push_back(
            deferred_receiver::guard(site, receiver.name, receiver.expression)
        );
        rest = rest.subspan(first - rest.begin());
    }
    return observe_group(rest);
}

std::optional<std::string>
packed_expression(
    const Binding& binding,
    const Invocation& request,
    BoundRegion& bound,
    Alternative& result,
    std::span<const Id> members
) {
    DeviceSite& site = *request.site;
    const Context& ctx = binding.context;
    const bool direct = ctx.settings.dispatch == Dispatch::Static;
    const auto& fn = binding.original;
    const auto prefix = ctx.prefix(site.span.file);
    std::vector<const Term*> producers;
    for (const auto& [id, name] : request.retained) {
        const auto* term = binding.source.definition(id);
        if (!term)
            return {};
        producers.push_back(term);
    }
    if (fn.parameters.empty())
        return {};
    if (!direct)
        observe_module_entry(
            site,
            result,
            fn.parameters.front(),
            ctx.settings.allows_training_autograd()
        );
    if (!observe_receivers(binding, request, bound, result, members))
        return {};
    binding.observe_omissions(request, bound, result);
    const auto layers = leaf_receivers(binding.function.computation, request);
    const auto packed = deploy::weights_detail::packed_result(
        ctx,
        fn,
        producers,
        result.helpers,
        bound.arguments.front(),
        direct ? nullptr : &site.module_guards,
        layers
    );
    if (!packed)
        return {};
    result.retention = deploy::Retention::Model;
    if (direct) {
        site.arguments.front() = *packed;
        inline_captures(site);
        return capture_expression(site, site.expression(ctx));
    }
    if (!bound.residual)
        return {};
    // A module call and its state survive independently in the source.
    // Keep the packed result inside one invocation rather than retaining it
    // through the rest of the caller or recomputing its producer on a miss.
    site.captured = true;
    append_once(bound.names, fn.parameters.front());
    const auto joined = prefix + "packed", output = prefix + "output";
    site.arguments.front() = joined;
    const std::string entry = prefix + site.key + "(" + join(bound.names) + ")";
    std::string body = "def " + entry + ":\n";
    if (!bound.deferred.empty()) {
        Strings names;
        for (const auto& receiver : bound.deferred)
            names.push_back(receiver.name);
        body += "    " + deferred_receiver::initialize(site, result, names) + "\n";
    }
    if (!site.module_guards.empty())
        body += "    if not ("
                + module_conditions(site.module_guards)
                + "):\n"
                  "        return "
                + site.reference
                + "\n";
    body += "    "
            + joined
            + " = "
            + *packed
            + "\n"
              "    "
            + output
            + " = "
            + site.alias
            + ".region_"
            + site.key
            + "("
            + site.entry_arguments()
            + ")\n"
              "    if "
            + output
            + " is not None:\n"
              "        return "
            + output
            + "\n";
    Strings retained;
    for (const auto& [id, name] : request.retained)
        retained.push_back(name);
    body += "    "
            + join(retained)
            + " = "
            + joined
            + ".chunk("
            + to_string(retained.size())
            + ", dim=-1)\n"
              "    return "
            + *bound.residual
            + "\n";
    result.helpers.push_back({site.span.file, "gpu.3." + site.key, std::move(body), {}});
    return capture_expression(site, entry);
}

} // namespace

void
logical_call(
    const Computation& computation,
    const Launch& launch,
    const ProjectionPack* pack,
    Invocation& request
) {
    for (Id id : launch.kernel.members) {
        const Id origin = computation.origin(id);
        if (std::ranges::find(request.members, origin) == request.members.end())
            request.members.push_back(origin);
    }
    request.members.insert(
        request.members.end(),
        launch.kernel.metadata.begin(),
        launch.kernel.metadata.end()
    );
    if (pack) {
        request.inputs.push_back(pack->input);
        for (Id id : pack->projections)
            request.members.push_back(computation.origin(id));
    }
    const auto incoming =
        std::span<const Id>(launch.kernel.inputs).subspan(pack ? pack->projections.size() : 0);
    for (Id id : incoming) {
        const auto* port = computation.state(id);
        if (port && port->implicit)
            continue;
        request.inputs.push_back(id);
    }
    if (launch.kernel.live_epsilon)
        request.inputs.push_back(*launch.kernel.live_epsilon);
}

namespace {

bool
in_sequence(const Binding& binding, const SlotRange& slots, DeviceSite& site, Alternative& result) {
    const auto& computation = binding.function.computation;
    const auto& call = computation.calls.at(slots.call);
    const auto segment = internal_range(computation, site.kernel.members);
    if (!segment
        || segment->call != slots.call
        || call.inputs.size() != 1
        || !site.result
        || *site.result != call.steps[segment->end - 1])
        return false;
    const Id first = segment->begin ? call.steps[segment->begin - 1] : call.inputs.front();
    for (Id id : site.kernel.inputs) {
        if (id == first)
            site.arguments.emplace_back("value");
        else if (const auto* state = computation.state(id); state && state->implicit)
            site.arguments.push_back(relative(call, state->receiver, true));
        else
            return false;
    }
    site.captured = true;
    return observe(
        site,
        result,
        binding.context,
        binding.original,
        computation,
        site.kernel.members,
        true
    );
}

} // namespace

void
Binding::capture_receivers(Invocation& request) const {
    const auto& computation = function.computation;
    const bool direct = context.settings.dispatch == Dispatch::Static;
    const bool single = !direct && std::ranges::count_if(request.members, [&](Id id) {
                                       return computation.call(id) != nullptr;
                                   }) == 1;
    // A nested receiver can run a descriptor or __getitem__. Preserve the
    // one read at the lexical use and share it with all implicit ports.
    for (Id id : request.members) {
        const auto* term = source.definition(id);
        // The mathematical projection can omit a statically absent state
        // slot even though Python still evaluates the explicit argument.
        if (term)
            for (Id input : term->inputs)
                if (const auto* slot = computation.state(input); slot && slot->absent)
                    request.inputs.push_back(input);
        if (!computation.call(id))
            continue;
        const bool observed = source.capture_receiver(id, request.root);
        if (single || observed || request.defer_receivers) {
            if (request.site && single && !request.outlined && !observed && !request.site->packed)
                request.site->deferred = true;
            request.receivers.emplace_back(
                id,
                context.prefix(original.location.file) + "module_" + to_string(id)
            );
        }
    }
}

void
Binding::observe_omissions(
    const Invocation& request,
    const BoundRegion& bound,
    Alternative& result
) const {
    if (context.settings.dispatch == Dispatch::Static || original.parameters.empty())
        return;
    for (std::size_t n = 0; n < request.inputs.size(); ++n) {
        const auto* slot = function.computation.state(request.inputs[n]);
        if (slot && slot->absent) {
            observe_module_entry(
                *request.site,
                result,
                original.parameters.front(),
                context.settings.allows_training_autograd()
            );
            append_once(request.site->module_guards, bound.arguments[n] + " is None");
        }
    }
}

bool
Binding::place(
    const Choice& choice,
    const Candidate& candidate,
    SourceSpan anchor,
    std::string_view strategy,
    const std::optional<deploy::Product>& product,
    Alternative& result
) const {
    const auto& computation = function.computation;
    result.slots = internal_range(computation, choice.members);
    const ProjectionPack* pack = candidate.pack ? &*candidate.pack : nullptr;
    const bool crosses =
        !result.slots && std::ranges::any_of(candidate.launches, [&](const Launch& launch) {
            return computation.origin(launch.root) != launch.root
                   || std::ranges::any_of(launch.kernel.inputs, [&](Id id) {
                          const auto* step = computation.step(id);
                          return step && step->id != step->origin;
                      });
        });
    std::vector<Invocation> calls;
    std::vector<Device> sequence;
    for (const auto& launch : candidate.launches) {
        auto site = install(context, choice, launch, anchor, strategy, pack != nullptr);
        if (!site)
            return false;
        if (launch.kernel.prepared_weight) {
            if (original.owner.empty() || original.parameters.empty())
                return false;
            site->owner = result.slots ? "owner" : original.parameters.front();
            result.retention = deploy::Retention::Model;
        }
        result.devices.push_back(site);
        if (result.slots) {
            if (!in_sequence(*this, *result.slots, *site, result))
                return false;
            continue;
        }
        if (crosses) {
            sequence.push_back(std::move(site));
            continue;
        }
        Invocation& request = calls.emplace_back(
            computation.origin(launch.root),
            Ids{},
            Ids{},
            std::move(site),
            product
        );
        logical_call(computation, launch, pack, request);
        request.defer_receivers = context.settings.dispatch != Dispatch::Static;
        capture_receivers(request);
        if (pack) {
            const auto part = context.prefix(anchor.file) + "projection_";
            for (Id id : pack->projections)
                request.retained.emplace_back(computation.origin(id), part + to_string(id));
        }
    }
    if (crosses)
        return !pack && !product && bind_continuation(*this, sequence, result);
    if (result.slots) {
        const auto* term = source.definition(result.slots->call);
        if (!term || !deploy::syntax::operand(context, *term))
            return false;
        // Reserve the original expression against unrelated text edits.
        // Selection compares these candidates in slot space, not byte space.
        result.edits.push_back({anchor, std::string(context.text(anchor))});
        return true;
    }
    const auto emit = [&](const Invocation& request,
                          BoundRegion&& bound) -> std::optional<std::string> {
        auto& site = *request.site;
        site.reference = std::move(bound.references.front());
        site.bindings = std::move(bound.bindings);
        site.deferred = site.deferred
                        && site.bindings.size() == 1
                        && site.bindings.front().first == request.receivers.front().second;
        // The logical first input still describes one panel for tile
        // selection. The published ABI consumes one live concatenation.
        if (pack)
            site.kernel.inputs.erase(
                site.kernel.inputs.begin() + 1,
                site.kernel.inputs.begin() + pack->projections.size()
            );
        arguments(computation, site, bound, request.receivers);
        if (pack)
            return packed_expression(*this, request, bound, result, choice.members);
        if (!observe_receivers(*this, request, bound, result, site.kernel.members))
            return {};
        if (!bound.deferred.empty()) {
            const auto sentinel = deferred_receiver::unbound(site, result);
            for (const auto& receiver : bound.deferred)
                site.bindings.emplace_back(receiver.name, sentinel);
        }
        observe_omissions(request, bound, result);
        if (context.settings.dispatch == Dispatch::Static)
            inline_captures(site);
        return capture_expression(site, site.expression(context));
    };
    auto edits = source.render(calls, result.absorbed_calls, emit);
    if (!edits)
        return false;
    result.edits = std::move(*edits);
    return true;
}

} // namespace proofline::transformation::graph_fusion
