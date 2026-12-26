#include "replay_candidates.hpp"
#include "machine_extent.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::detail {
namespace {

using semantics::Effect;
using semantics::Function;
using semantics::Member;
using semantics::ModuleInput;
using semantics::option;
using semantics::Term;
using semantics::selection::find;

using Symbols = std::unordered_set<std::string_view>;
using Sites = std::unordered_map<Id, std::string_view>;

// A replay entry already needs an input copy and an owned result. Charging
// these two launches avoids capturing a pair of small GEMMs or a lone fusion.
constexpr unsigned copies = 2;

struct Summary {
    std::size_t work{};
    bool callable{true}, aliases{}, variable_work{};
    bool single_input{};
};

struct Projection {
    Sites calls;
    std::unordered_map<Id, std::unordered_map<std::size_t, std::string_view>> slots;
    std::unordered_set<Id> performed;
    Summary result;
};

using Projections = std::unordered_map<std::string_view, Projection>;

// A repeated reset is observable only when the owner changed between
// invocations. The single-input runtime checks that post-call snapshot.
bool
reset(const Function& fn, const Term& t, Summary& summary) {
    if (t.inputs.size() != 2 || t.inputs.front() != fn.terms.front().id)
        return false;
    const auto* value = find(fn, t.inputs.back());
    if (!value || !semantics::none(*value))
        return false;
    summary.single_input = true;
    return true;
}

bool
host_call(const Term& t) {
    const auto name = option(t, "callee");
    return name == "len"
           || name == "range"
           || name == "hasattr"
           || name == "isinstance"
           || name == "enumerate"
           || name == "zip"
           || t.target.starts_with("math.");
}

// The shared catalog owns borrow/alias composition. A partially fused
// container retains its logical invocation; only the projected steps that
// run outside installed launches still contribute work to the graph.
struct ModuleWork {
    const Analysis& ctx;
    const Function& fn;
    const semantics::Computation& computation;
    std::vector<const Function*>& pending;
    Projection& projection;
    const Projections& all;
    std::unordered_set<Id>& external;

    bool
    visit(const Term& term, bool borrowed) const {
        Summary& summary = projection.result;
        const auto* field = ctx.member(semantics::receiver_type(fn), option(term, "member"));
        const auto* call = computation.call(term.id);
        const auto& modules = ctx.modules();
        const auto use =
            borrowed && field
                ? semantics::module_input(modules, semantics::receiver_type(fn), *field)
                : ModuleInput::Read;
        if (use == ModuleInput::Write)
            return false;
        if (call && !call->steps.empty()) {
            const auto children = projection.slots.find(term.id);
            bool forwards = borrowed && use == ModuleInput::Unknown;
            for (std::size_t i = 0; i < call->steps.size(); ++i) {
                const Id id = call->steps[i];
                if (children != projection.slots.end()) {
                    if (const auto it = children->second.find(i); it != children->second.end()) {
                        const Summary& child = all.at(it->second).result;
                        if (!child.callable || child.single_input)
                            return false;
                        forwards &= child.aliases;
                        summary.work += child.work;
                        summary.variable_work |= child.variable_work;
                        continue;
                    }
                }
                const auto& step = *computation.step(id);
                const Member* slot = ctx.member(semantics::receiver_type(fn), step.member);
                if (const auto* body = modules.method(step.target, "forward")) {
                    pending.push_back(body);
                    summary.variable_work = true;
                }
                if (slot) {
                    const ModuleInput leaf = semantics::module_input(*slot);
                    if (forwards
                        && (leaf == ModuleInput::Write
                            || (leaf == ModuleInput::Unknown
                                && slot->attributes.contains("inplace"))))
                        return false;
                    if (leaf == ModuleInput::Alias)
                        continue;
                }
                forwards = false;
                if (!projection.performed.contains(id))
                    ++summary.work;
            }
            if (forwards)
                external.insert(term.id);
        } else if (field && semantics::module_op(field->target) == "sequential") {
            if (semantics::sequence_size(*field) != 0) {
                if (const auto* slot = modules.repeated(semantics::receiver_type(fn), *field))
                    if (const auto* body = modules.method(slot->target, "forward"))
                        pending.push_back(body);
                // The exact count of factory-supplied layers is learned only
                // when the model is constructed. Keep structural admission.
                summary.variable_work = true;
                summary.work += copies + 1;
            }
        } else if (!projection.performed.contains(term.id)) {
            ++summary.work;
            summary.variable_work = true;
        }
        if (use == ModuleInput::Alias)
            external.insert(term.id);
        return true;
    }
};

// Definitions are in callee-first order. Use the already linked target, not
// a spelling like self.block, and charge its work at each call site.
bool
analyze(
    const Analysis& ctx,
    const Function& fn,
    const Projections& all,
    Projection& p,
    std::vector<const Function*>& pending,
    bool first_only = false
) {
    auto& result = p.result;
    std::unordered_set<Id> external, data;
    const ModuleWork modules{ctx, fn, ctx.computation(fn), pending, p, all, external};
    const auto borrowed = [&](Id id) { return external.contains(id); };
    const auto dependent = [&](Id id) { return data.contains(id); };
    for (const auto& t : fn.terms) {
        if (first_only && t.block && semantics::requires_extra_argument(fn, t))
            continue;
        const auto& op = t.op;
        const auto kind = semantics::value_kind(t);
        const bool state = modules.computation.state(t.id) != nullptr;
        const bool member = state || op == "member" || op == "argument";
        const bool aggregate = op == "tuple"
                               || op == "list"
                               || op == "dict"
                               || op == "phi"
                               || op == "loop_arg"
                               || op == "loop_result";
        if (member
            || (t.alias && borrowed(*t.alias))
            || (aggregate && std::ranges::any_of(t.inputs, borrowed)))
            external.insert(t.id);
        if (op == "setattr") {
            if (!reset(fn, t, result))
                return false;
            continue;
        }
        if (t.effect == Effect::Write
            && (borrowed(t.id) || std::ranges::any_of(t.writes, borrowed)))
            return false;
        if (t.effect == Effect::Host) {
            result.variable_work |= op == "loop";
            if (op == "branch" || op == "assert" || op == "loop") {
                if (std::ranges::any_of(t.inputs, dependent))
                    return false;
            } else if (op != "return" && op != "iterate" && op != "break" && op != "continue") {
                return false;
            }
            continue;
        }
        if (op == "cpu" || op == "gpu.launch" || op == "item")
            return false;
        if (kind == semantics::ValueKind::Scalar || kind == semantics::ValueKind::Dimensions)
            continue;
        if (op == "call_module" || op == "call_method" || op == "call") {
            if (const auto edge = p.calls.find(t.id); edge != p.calls.end()) {
                const auto& child = all.at(edge->second).result;
                if (!child.callable || child.single_input)
                    return false;
                result.work += child.work;
                result.variable_work |= child.variable_work;
                if (child.aliases && std::ranges::any_of(t.inputs, borrowed))
                    external.insert(t.id);
            } else if (const auto* body = ctx.function(t.target)) {
                pending.push_back(body);
                result.variable_work = true;
                ++result.work;
            } else if (host_call(t)) {
                continue;
            } else if (op == "call_module") {
                if (!modules.visit(t, !t.inputs.empty() && borrowed(t.inputs.front())))
                    return false;
            } else if (
                (op == "call_method"
                 && !fn.owner.empty()
                 && !fn.parameters.empty()
                 && t.receiver == fn.parameters.front())
                || semantics::resolve_operator(t.target, semantics::OperatorForm::Qualified)
            ) {
                // Constructors and factory-provided layers are often opaque
                // to the linker, including Sequential and residual blocks.
                result.variable_work |= op == "call_method";
                ++result.work;
            } else {
                return false;
            }
            data.insert(t.id);
            continue;
        }
        if (op == "opaque" && option(t, "syntax") != "Compare")
            return false;
        if (op == "argument"
            || state
            || (op != "member" && std::ranges::any_of(t.inputs, dependent)))
            data.insert(t.id);
        if (!p.performed.contains(t.id)
            && !t.alias
            && !aggregate
            && !member
            && dependent(t.id)
            && semantics::resolve_operator(op))
            ++result.work;
    }
    result.aliases = std::ranges::any_of(fn.outputs, borrowed);
    return true;
}

// Quote a fresh input batch and an independently retained result. Native
// replay can further skip staging when the caller reuses the same address.
// A symbolic boundary or variable launch count keeps the structural offer.
std::optional<ReplayCost>
quote(
    const Analysis& ctx,
    const Function& fn,
    const semantics::FunctionFacts& facts,
    const Summary& summary
) {
    if (!ctx.target || summary.variable_work || facts.inputs.empty() || fn.outputs.empty())
        return {};
    const auto& target = *ctx.target;
    const double issue = std::max(target.host_launch_us, target.launch_us);
    if (!(target.bandwidth > 0 && issue > 0))
        return {};
    const auto bytes = [&](const semantics::ValueType& type) {
        // The target width prices untyped activations. Leave heterogeneous
        // boundaries (e.g. token IDs + scores) to the live shape policy.
        if (!type.shape
            || (!type.dtype.empty()
                && semantics::element_name(type.dtype)
                       != semantics::element_name(ctx.settings.dtype)))
            return 0.;
        double size = static_cast<double>(target.element_bytes);
        for (const auto& dimension : *type.shape)
            size *= machine::extent(dimension);
        return size;
    };
    double input = 0., output = 0.;
    for (const auto& [name, type] : facts.inputs) {
        const double payload = bytes(type);
        if (!payload)
            return {};
        input += payload;
    }
    for (auto id : fn.outputs) {
        const auto it = facts.facts.find(id);
        if (it == facts.facts.end())
            return {};
        const double payload = bytes(it->second.type);
        if (!payload)
            return {};
        output += payload;
    }
    // Replace N submissions by a graph and boundary copies. Copies both
    // read and write their payload. These are differential costs, not
    // predictions of the total forward latency.
    const double saved = (summary.work - 1) * issue;
    const double transfer = 2.e6 * (input + output) / target.bandwidth;
    const double setup =
        target.graph_capture_us.value_or(0.) / std::max<std::size_t>(1, target.reuse);
    const double boundary = (facts.inputs.size() + fn.outputs.size()) * issue + transfer + setup;
    return ReplayCost{fn.symbol, summary.work, input, output, saved, boundary};
}

} // namespace

std::vector<ReplayEntry>
replay_candidates(const Analysis& ctx, std::span<const DeviceRegion> regions) {
    const auto& linked = ctx.linked;
    const Symbols roots(linked.roots.begin(), linked.roots.end());
    Symbols nested;
    if (roots.size() > 1)
        for (const auto& model : ctx.program.models) {
            nested.insert(model.components.begin(), model.components.end());
            for (const auto& member : model.members)
                if (member.kind == "module")
                    nested.insert(member.target);
        }
    Projections all;
    for (const auto& edge : linked.calls)
        if (!edge.target.empty()) {
            auto& projection = all[edge.caller];
            if (edge.ordinal)
                projection.slots[edge.source_site()].emplace(*edge.ordinal, edge.target);
            else
                projection.calls.emplace(edge.site, edge.target);
            if (edge.recursive)
                projection.result.callable = false;
        }
    // Physical launches are scheduled after global selection: a region can
    // fuse modules, carry multiple launches or recompute a producer. Count
    // those launches once and suppress only the SSA work they replaced.
    for (const auto& region : regions) {
        auto& projection = all[region.symbol];
        projection.performed.insert(region.performed.begin(), region.performed.end());
        projection.result.work += region.launches.size();
    }
    std::vector<const Function*> pending;
    for (const Function& fn : linked.program.functions) {
        auto& projection = all[fn.symbol];
        auto& eligible = projection.result.callable;
        pending.clear();
        const Summary scheduled = projection.result;
        eligible = eligible && analyze(ctx, fn, all, projection, pending);
        // Keep full-signature replay whenever possible. A root with optional
        // operands may instead install an entry for its default path alone;
        // every other invocation still executes the unmodified method.
        if (!eligible
            && scheduled.callable
            && roots.contains(fn.symbol)
            && std::ranges::any_of(fn.terms, [&](const Term& term) {
                   return term.block && semantics::requires_extra_argument(fn, term);
               })) {
            pending.clear();
            projection.result = scheduled;
            projection.result.single_input = true;
            eligible = analyze(ctx, fn, all, projection, pending, true);
        }
        // Sequential is one opaque call in the link graph. A user-defined
        // layer in a declared slot can still contain observable host code.
        std::unordered_set<const Function*> visited;
        while (eligible && !pending.empty()) {
            const auto* body = pending.back();
            pending.pop_back();
            if (!visited.insert(body).second)
                continue;
            Projection child;
            eligible = analyze(ctx, *body, all, child, pending) && !child.result.single_input;
            // Its slot already accounted for one call. Use the extra
            // visible work for admission, not as an exact container price.
            if (child.result.work > 1)
                projection.result.work += child.result.work - 1;
        }
    }
    std::vector<ReplayEntry> entries;
    for (const Function& fn : linked.program.functions) {
        if (fn.owner.empty()
            || fn.parameters.size() < 2
            || !fn.symbol.ends_with(".forward")
            || !roots.contains(fn.symbol)
            || fn.attributes.contains("async")
            || fn.attributes.contains("classmethod")
            || fn.attributes.contains("staticmethod"))
            continue;
        if (roots.size() > 1
            && (nested.contains(semantics::receiver_type(fn))
                || std::ranges::any_of(ctx.invocations(fn.symbol), [](const Invocation& site) {
                       return site.edge->caller.ends_with(".forward");
                   })))
            continue;
        const Summary& result = all.at(fn.symbol).result;
        if (!result.callable || result.aliases || result.work <= copies)
            continue;
        entries.push_back({&fn, result.single_input, quote(ctx, fn, ctx.facts_for(fn), result)});
    }
    return entries;
}

std::vector<CapturedIndex>
captured_indices(const Analysis& analysis, std::span<const std::string> entries) {
    std::vector<CapturedIndex> result;
    if (entries.empty())
        return result;
    Symbols live(entries.begin(), entries.end());
    std::unordered_multimap<std::string_view, std::string_view> children;
    for (const auto& edge : analysis.linked.calls)
        if (!edge.target.empty())
            children.emplace(edge.caller, edge.target);
    // Visit real descendants of a captured entry once, including calls
    // in other files. Dead and separately published functions keep Python.
    const auto& definitions = analysis.linked.program.functions;
    for (auto it = definitions.rbegin(); it != definitions.rend(); ++it) {
        if (!live.contains(it->symbol))
            continue;
        const auto [first, end] = children.equal_range(it->symbol);
        for (auto child = first; child != end; ++child)
            live.insert(child->second);
        for (const Term& term : it->terms)
            if (term.op == "getitem" && !semantics::selection::literal_indices(*it, term).empty())
                result.push_back({&*it, &term});
    }
    return result;
}

} // namespace proofline::transformation::deploy::detail
