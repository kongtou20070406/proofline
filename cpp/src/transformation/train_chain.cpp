#include "train_chain.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>

namespace proofline::transformation::train_memory {
namespace {

using deploy::Analysis;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Id;
using semantics::Member;
using semantics::module_op;
using semantics::option;
using semantics::Term;
using semantics::ValueType;
namespace workload = semantics::workload;

// Heterogeneous slots lower the callable as an indirect operand. Follow the
// loop result back through its producer to the corresponding carried input
// rather than assuming a position, loop variable name, or source address.
std::optional<StackUse>
carry(const semantics::Definitions& terms, const Term& result, Member group) {
    const Id loop = result.inputs[0], incoming = result.inputs[1];
    const Term& call = *terms.at(result.inputs[2]);
    if (call.op != "call_module" && call.op != "call")
        return {};
    for (const Id id : call.inputs) {
        const Term& argument = *terms.at(id);
        if (argument.op == "loop_arg"
            && argument.inputs.size() == 2
            && argument.inputs[0] == loop
            && argument.inputs[1] == incoming)
            return StackUse{std::move(group), {loop, call.id, id, incoming, result.id, 0}};
    }
    return {};
}

std::vector<StackUse>
sequences(const Analysis& analysis, const ActivationGraph& graph) {
    const Function& fn = graph.function;
    std::unordered_map<Id, const Term*> loops;
    for (const Term& result : fn.terms) {
        if (result.op == "loop_result"
            && result.inputs.size() == 3
            && graph.definitions.at(result.inputs[2])->op.starts_with("call"))
            loops.emplace(result.inputs[0], &result);
    }
    std::unordered_set<Id> claimed;
    std::vector<StackUse> uses;
    for (const Term& term : fn.terms) {
        const bool direct = term.op == "call_module" && term.inputs.size() == 1;
        if ((!direct && !loops.contains(term.id)) || claimed.contains(term.id))
            continue;
        const auto key = option(term, "member");
        if (key.empty() || term.attributes.contains("starred"))
            continue;
        auto group = workload::resolve(
            analysis.declarations(),
            semantics::receiver_type(fn),
            key,
            graph.receiver
        );
        if (!group || !semantics::sequence_size(*group))
            continue;
        const auto op = module_op(group->target);
        if (direct) {
            if (op == "sequential")
                uses.push_back(
                    {std::move(*group),
                     {term.id, term.id, term.inputs.front(), term.inputs.front(), term.id, 0}}
                );
        } else if (op == "module_list" || op == "sequential") {
            if (auto use = carry(graph.definitions, *loops.at(term.id), std::move(*group))) {
                claimed.insert(use->flow.invoke);
                uses.push_back(std::move(*use));
            }
        }
    }
    return uses;
}

} // namespace

Coverage::Coverage(const semantics::Linkage& linked) {
    for (const auto& edge : linked.calls)
        if (!edge.recursive)
            calls_[edge.caller].emplace(edge.source_site(), edge.target);
}

void
Coverage::claim(const Cut& cut) {
    const auto caller = calls_.find(cut.symbol);
    if (caller == calls_.end())
        return;
    std::vector<std::string_view> pending;
    const auto add = [&](std::string_view symbol) {
        if (covered_.insert(symbol).second)
            pending.push_back(symbol);
    };
    for (const Id origin : cut.origins) {
        auto [it, end] = caller->second.equal_range(origin);
        for (; it != end; ++it)
            add(it->second);
    }
    for (std::size_t i = 0; i < pending.size(); ++i)
        if (const auto children = calls_.find(pending[i]); children != calls_.end())
            for (const auto& [id, target] : children->second)
                add(target);
}

ActivationGraph::ActivationGraph(
    const Analysis& analysis,
    const Function& fn,
    const FunctionFacts& summary,
    const FunctionFacts& frame
)
    : function(fn),
      facts(summary),
      receiver(frame),
      definitions(analysis.definitions(fn)),
      ctx_(analysis),
      edges_(analysis.def_use(fn)) {
    stacks_ = sequences(ctx_, *this);

    // Saving a checkpoint input can introduce a version dependency absent
    // from ordinary backward. Follow storage through all possible joins.
    std::unordered_set<Id> writes;
    std::unordered_map<Id, Id> aliases;
    for (const Term& term : fn.terms) {
        if (term.effect == semantics::Effect::Write || !term.writes.empty())
            writes.insert(term.id);
        if (term.alias)
            aliases.emplace(term.id, *term.alias);
        if (term.op != "call_module" || term.inputs.empty())
            continue;
        const Member* member =
            analysis.declarations().member(semantics::receiver_type(fn), option(term, "member"));
        if (!member)
            continue;
        const auto access = semantics::module_input(
            analysis.declarations(),
            semantics::receiver_type(fn),
            *member,
            true,
            &frame
        );
        if (access == semantics::ModuleInput::Write)
            writes.insert(term.id);
        if (access == semantics::ModuleInput::Alias || access == semantics::ModuleInput::Write)
            aliases.emplace(term.id, term.inputs.front());
    }
    if (writes.empty())
        return;
    using Storage = std::unordered_set<Id>;
    std::unordered_map<Id, Storage> roots;
    for (const Term& term : fn.terms) {
        Storage& storage = roots[term.id];
        if (const auto alias = aliases.find(term.id); alias != aliases.end())
            storage = roots.at(alias->second);
        else if (term.op == "loop_arg" || term.op == "loop_result" || term.op == "phi") {
            for (std::size_t i = 1; i < term.inputs.size(); ++i) {
                const Storage& incoming = roots.at(term.inputs[i]);
                storage.insert(incoming.begin(), incoming.end());
            }
        } else
            storage.insert(term.id);
    }
    Storage modified;
    for (auto it = fn.terms.rbegin(); it != fn.terms.rend(); ++it) {
        for (const Id input : it->inputs)
            if (std::ranges::any_of(roots.at(input), [&](Id id) { return modified.contains(id); }))
                overwritten_[it->id].insert(input);
        if (writes.contains(it->id)) {
            const auto mark = [&](Id id) {
                const Storage& storage = roots.at(id);
                modified.insert(storage.begin(), storage.end());
            };
            mark(it->id);
            for (const Id id : it->writes)
                mark(id);
        }
    }
}

std::optional<StackTape>
ActivationGraph::stack(const StackUse& use, const ValueType& input) const {
    bool overwritten = false;
    if (const auto it = overwritten_.find(use.flow.invoke); it != overwritten_.end()) {
        // Every layer sees a shared mask/frequency operand. A write to
        // it affects every replay. The initial state reaches only the
        // leading views and the first fresh output allocation.
        if (it->second.size() != 1 || !it->second.contains(use.flow.input))
            return {};
        overwritten = true;
    }
    const auto slots = workload::children(
        ctx_.declarations(),
        semantics::receiver_type(function),
        use.group,
        receiver
    );
    if (!slots || slots->empty())
        return {};
    StackTape tape{{}, input};
    tape.blocks.reserve(slots->size());
    const Member* previous = nullptr;
    ValueType analyzed;
    std::optional<Summary> prior;
    for (const Member& slot : *slots) {
        // A regular stack reuses a single linked definition and a single
        // lifetime analysis. Shape-changing stages carry their actual type.
        if (!previous
            || tape.output != analyzed
            || slot.target != previous->target
            || slot.type != previous->type
            || slot.attributes != previous->attributes
            || option(slot.attributes, "item") != "*") {
            analyzed = tape.output;
            prior = summarize(ctx_, semantics::receiver_type(function), slot, receiver, analyzed);
            if (!prior)
                return {};
        }
        tape.blocks.push_back(prior->block);
        if (overwritten) {
            tape.blocks.back().eligible = false;
            overwritten = prior->block.aliases_input;
        }
        tape.output = prior->output;
        previous = &slot;
    }
    return tape;
}

bool
ActivationGraph::adjacent(const Stack& first, const Stack& second) const {
    if (first.outgoing != second.incoming || semantics::local_escapes(function, first.outgoing))
        return false;
    // Contracting two calls must not move computation through a state
    // update, host observation or a different control-flow scope.
    const Term* left = definitions.at(first.outgoing);
    const Term* right = definitions.at(second.site);
    if (left >= right || left->block != right->block)
        return false;
    for (const Term* term = left + 1; term != right; ++term) {
        if (!second.direct() && !right->inputs.empty() && right->inputs.front() == term->id)
            continue; // The iterator is consumed by the next stage.
        if (term->effect != semantics::Effect::Pure || !term->dependencies.empty())
            return false;
    }
    const auto users = edges_.users(first.outgoing);
    if (users.empty())
        return false;
    // Both the loop argument and its zero-trip result read the entering
    // activation. A separate observer (e.g. a residual) needs its value.
    return std::ranges::all_of(users, [&](const Term* reader) {
        return reader->id == second.input || reader->id == second.outgoing;
    });
}

std::vector<Chain>
ActivationGraph::regions(
    const std::unordered_set<Id>& claimed,
    const std::map<Id, ValueType>& actuals
) const {
    std::vector<Chain> chains;
    std::vector<Id> steps;
    const auto flush = [&]() {
        if (steps.size() > 1)
            partition(steps, actuals, chains);
        steps.clear();
    };
    for (const Term& term : function.terms) {
        if (claimed.contains(term.id) || !term.dependencies.empty()) {
            flush();
            continue;
        }
        // Constants, parameters and scalar settings are operands, not
        // independently schedulable activation boundaries.
        if (term.op == "argument"
            || term.op == "constant"
            || term.op == "parameter"
            || term.op == "buffer"
            || term.op == "member"
            || term.op == "attribute")
            continue;
        const bool invocation = term.op == "call_module" || ctx_.function(term.target);
        if (!invocation
            && (term.effect == semantics::Effect::Host
                || term.effect == semantics::Effect::Opaque
                || term.effect == semantics::Effect::Write
                || term.op == "return"
                || term.op == "loop_result"
                || term.op == "phi")) {
            flush();
            continue;
        }
        const auto fact = facts.facts.find(term.id);
        if (!invocation
            && (!semantics::is_tensor_operand(term)
                || (!term.type.shape && (fact == facts.facts.end() || !fact->second.type.shape))))
            continue;
        if (!steps.empty() && definitions.at(steps.back())->block != term.block)
            flush();
        steps.push_back(term.id);
    }
    flush();
    return chains;
}

void
ActivationGraph::partition(
    std::span<const Id> steps,
    const std::map<Id, ValueType>& actuals,
    std::vector<Chain>& chains
) const {
    // A chain boundary exports exactly one activation. A branch and its
    // eventual join form a single block while other outputs remain live.
    const std::size_t n = steps.size();
    std::vector<std::size_t> last(n);
    std::vector<bool> follows(n);
    std::unordered_map<Id, std::size_t> owners;
    for (std::size_t i = 0; i < n; ++i)
        owners.emplace(steps[i], i);
    for (std::size_t i = 0; i < n; ++i) {
        const Id id = steps[i];
        last[i] = semantics::local_escapes(function, id)
                          || std::ranges::find(function.outputs, id) != function.outputs.end()
                      ? n
                      : i;
        for (const Term* reader : edges_.users(id)) {
            const auto next = owners.find(reader->id);
            if (next == owners.end()) {
                last[i] = n;
                break;
            }
            last[i] = std::max(last[i], next->second);
            follows[i] = follows[i] || next->second == i + 1;
        }
    }

    const auto& computation = ctx_.computation(function);
    const auto input = [&](std::span<const Id> members) -> std::pair<Id, ValueType> {
        for (const Id id : members)
            for (const Id arg : definitions.at(id)->inputs)
                if (!computation.state(arg)
                    && semantics::is_tensor_operand(*definitions.at(arg))
                    && (owners.find(arg) == owners.end()
                        || owners.at(arg) < owners.at(members.front()))) {
                    const auto it = actuals.find(arg);
                    const ValueType& type =
                        it == actuals.end() ? definitions.at(arg)->type : it->second;
                    if (type.shape)
                        return {arg, type};
                    if (const auto fact = facts.facts.find(arg);
                        fact != facts.facts.end() && fact->second.type.shape)
                        return {arg, fact->second.type};
                }
        return {};
    };

    Chain current{Cut{function.symbol}};
    std::size_t live_until = 0;
    ValueType previous;
    bool modified = false;
    std::size_t begin = 0;
    for (std::size_t i = 0; i < n; ++i) {
        // Independent siblings can have different shapes. Delay the cut
        // until the next expression actually consumes our output.
        if (live_until > i || (last[i] > i + 1 && last[i] < n && !follows[i])) {
            live_until = std::max(live_until, last[i]);
            continue;
        }
        const auto members = steps.subspan(begin, i + 1 - begin);
        const auto [incoming, type] =
            previous.shape ? std::pair{current.cut.exits.back(), previous} : input(members);
        const auto summary =
            summarize(ctx_, function, Slice{definitions, members, incoming}, receiver, type);
        if (summary) {
            current.blocks.push_back(summary->block);
            if (modified
                || std::ranges::any_of(members, [&](Id id) { return overwritten_.contains(id); })) {
                current.blocks.back().eligible = false;
                modified = summary->block.aliases_input;
            }
            current.cut.origins.insert(current.cut.origins.end(), members.begin(), members.end());
            current.cut.exits.push_back(steps[i]);
            previous = summary->output;
        }
        begin = i + 1;
        if (!summary || last[i] == n || last[i] == i) {
            if (current.blocks.size() > 1)
                chains.push_back(std::move(current));
            current = Chain{Cut{function.symbol}};
            previous = {};
            modified = false;
            live_until = 0;
        } else
            live_until = last[i];
    }
    if (current.blocks.size() > 1)
        chains.push_back(std::move(current));
}

} // namespace proofline::transformation::train_memory
