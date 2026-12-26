#include "demand_attention.hpp"
#include "demand_cost.hpp"
#include "demand_types.hpp"
#include "invocation_price.hpp"
#include "machine_extent.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <unordered_set>

namespace proofline::transformation::deploy::tail {
namespace {
using machine::Cost;
using machine::extent;
using semantics::Function;
using semantics::Member;
using Size = std::size_t;
using semantics::Term;

std::optional<Predicate>
predicate(const Function& fn, const Uses& uses, const Term& condition, bool invert) {
    if (condition.op == "not" && condition.inputs.size() == 1)
        return predicate(fn, uses, uses.at(condition.inputs.front()), !invert);
    if (semantics::selection::owner_member(fn, condition, "training")
        || (condition.op == "argument"
            && (attribute(condition, "annotation") == "bool"
                || attribute(condition, "default") == "True"
                || attribute(condition, "default") == "False")))
        return Predicate{condition.id, {}, invert};
    if ((condition.op != "is" && condition.op != "is_not") || condition.inputs.size() != 2)
        return {};
    const Term* a = &uses.at(condition.inputs[0]);
    const Term* b = &uses.at(condition.inputs[1]);
    if (b->op == "argument")
        std::swap(a, b);
    if (a->op != "argument"
        || b->op != "constant"
        || (!semantics::none(*b) && attribute(*b, "kind") != "bool"))
        return {};
    return Predicate{a->id, b->id, (condition.op == "is_not") != invert};
}

// A value can feed both the loss and next-token paths. The demand on one
// arm may cross the branch only when every other use belongs to the opposite
// arm. Sibling branches need not have the same demanded rows.
class Path {
public:
    Path(const Function& fn, const Uses& uses, const Term& item)
        : fn_(fn),
          uses_(uses),
          scope_(item.block) {
        for (Id id = scope_; id != 0; id = fn_.blocks.at(id).parent) {
            const auto& block = fn_.blocks.at(id);
            if (block.condition && (block.kind == "then" || block.kind == "else"))
                arms_[*block.condition] = block.kind == "then";
        }
    }

    std::optional<Frontier>
    frontier(const Term& producer, Id consumer) const {
        if (semantics::local_captured(fn_, semantics::local_binding(fn_, producer.id)))
            return {};
        // Spec and trace producers may be public results even when there
        // is no explicit return terminator. Python's explicit returns also
        // carry the branch on which their full value is observable.
        const auto users = uses_.users(producer.id);
        if (std::ranges::find(fn_.outputs, producer.id) != fn_.outputs.end()
            && std::ranges::none_of(users, [](const Term* user) { return user->op == "return"; }))
            return {};
        for (const Term* user : users) {
            if (user->id == consumer)
                continue;
            bool disjoint = false;
            for (Id id = user->block; id != 0; id = fn_.blocks.at(id).parent) {
                const auto& block = fn_.blocks.at(id);
                if (!block.condition || (block.kind != "then" && block.kind != "else"))
                    continue;
                const auto it = arms_.find(*block.condition);
                if (it != arms_.end() && it->second != (block.kind == "then")) {
                    disjoint = true;
                    break;
                }
            }
            if (!disjoint)
                return {};
        }
        Frontier result{producer.id};
        for (Id id = scope_; id != producer.block; id = fn_.blocks.at(id).parent) {
            if (!id)
                return {};
            const auto& block = fn_.blocks.at(id);
            if (!block.condition || (block.kind != "then" && block.kind != "else"))
                return {};
            const auto test =
                predicate(fn_, uses_, uses_.at(*block.condition), block.kind == "else");
            if (!test)
                return {};
            result.predicates.push_back(*test);
        }
        return result;
    }

private:
    const Function& fn_;
    const Uses& uses_;
    Id scope_;
    std::unordered_map<Id, bool> arms_;
};

class Attention {
public:
    Attention(const Analysis& analysis, Demand& candidate, Region& region)
        : analysis_(analysis),
          candidate_(candidate),
          region_(region),
          rank_(candidate.rows.rank) {}

    bool
    start(const Function& fn, const Uses& uses, const Term& term) {
        if (!candidate_.rows.suffix && !candidate_.rows.dynamic())
            return false;
        active_.insert(fn.symbol);
        if (term.op == "loop_result" && term.inputs.size() == 3) {
            const Term& call = uses.at(term.inputs[2]);
            if (call.op != "call_module"
                || call.inputs.empty()
                || !call.attributes.contains("binding"))
                return false;
            const Term& carried = uses.at(call.inputs.front());
            const Term& loop = uses.at(term.inputs.front());
            if (carried.op != "loop_arg"
                || carried.inputs.empty()
                || carried.inputs.front() != loop.id
                || loop.op != "loop"
                || attribute(loop, "kind") != "for"
                || attribute(carried, "name") != attribute(term, "name"))
                return false;
            region_.inner[fn.symbol].active.insert(term.id);
            return invoke(fn, call, &loop);
        }
        return region(fn, term, uses);
    }

private:
    const Analysis& analysis_;
    Demand& candidate_;
    Region& region_;
    std::size_t rank_;
    std::unordered_set<std::string_view> active_, specialized_;

    Flow&
    flow(const Function& fn) {
        return candidate_.propagation[fn.symbol];
    }

    bool
    invoke(const Function& caller, const Term& call, const Term* loop = nullptr) {
        const Function* original = analysis_.function(call.target);
        const Function* fn = original ? &analysis_.effective_function(*original) : nullptr;
        if (!fn
            || call.attributes.contains("starred")
            || fn->outputs.size() != 1
            || fn->attributes.contains("decorated")
            || fn->attributes.contains("async"))
            return false;
        if (!specialized_.contains(fn->symbol)) {
            if (!active_.insert(fn->symbol).second)
                return false;
            const Uses& uses = analysis_.def_use(*fn);
            const Term& result = uses.at(fn->outputs.front());
            const bool returned = std::ranges::all_of(uses.users(result.id), [](const auto* user) {
                return user->op == "return";
            });
            const bool found = returned && region(*fn, result, uses);
            active_.erase(fn->symbol);
            if (!found)
                return false;
            specialized_.insert(fn->symbol);
        }
        flow(caller).actions.emplace_back(
            Forward{call.id, fn->symbol, loop ? std::optional{loop->id} : std::nullopt}
        );
        return true;
    }

    bool
    region(const Function& fn, const Term& root, const Uses& uses) {
        std::unordered_map<Id, std::size_t> demands;
        if (!trace(fn, root, uses, demands))
            return false;
        // A tensor feeding K/V and the short residual needs distinct uses.
        // Only a producer whose entire use frontier agrees can be narrowed.
        for (const auto& [id, seen] : demands)
            if (id != root.id && uses.users(id).size() != seen)
                return false;
        return true;
    }

    // Both branches of a gated FFN may share an input. Only a path crossing
    // a non-local operation requires that input to keep its complete history.
    bool
    skip_edge(const Function& fn, const Uses& uses, Id skip, const Term& branch) const {
        std::vector<Id> local{branch.id}, work;
        std::unordered_set<Id> visited;
        while (!local.empty()) {
            const Id next = local.back();
            local.pop_back();
            if (next == skip || !visited.insert(next).second)
                continue;
            const Term& term = uses.at(next);
            if (row_local(analysis_, fn, term))
                local.push_back(term.inputs[data_slot(term)]);
            else if (row_join(term))
                local.insert(local.end(), term.inputs.begin(), term.inputs.end());
            else
                work.push_back(next);
        }
        visited.clear();
        while (!work.empty()) {
            const Id next = work.back();
            work.pop_back();
            if (next == skip)
                return true;
            if (visited.insert(next).second) {
                const auto& inputs = uses.at(next).inputs;
                work.insert(work.end(), inputs.begin(), inputs.end());
            }
        }
        return false;
    }

    bool
    trace(
        const Function& fn,
        const Term& term,
        const Uses& uses,
        std::unordered_map<Id, std::size_t>& demands
    ) {
        if (++demands[term.id] > 1)
            return true;
        auto& body = region_.inner[fn.symbol];
        body.active.insert(term.id);
        if (const auto rank = row_rank(analysis_, fn, term)) {
            if (*rank) {
                if (rank_ && *rank != rank_)
                    return false;
                rank_ = *rank;
            }
            return trace(fn, uses.at(term.inputs[data_slot(term)]), uses, demands);
        }
        if (row_join(term)) {
            bool producer = false;
            for (std::size_t side = 0; side < 2; ++side) {
                const Term& arg = uses.at(term.inputs[side]);
                const Term& other = uses.at(term.inputs[1 - side]);
                if (skip_edge(fn, uses, arg.id, other)) {
                    flow(fn).actions.emplace_back(Residual{term.id, side, rank_});
                } else {
                    if (!trace(fn, arg, uses, demands))
                        return false;
                    producer = true;
                }
            }
            return producer;
        }
        if (term.op == "call_module" || term.op == "call" || term.op == "call_method")
            return invoke(fn, term);
        const auto site = attention(analysis_, fn, uses, term, rank_, &flow(fn));
        if (!site)
            return false;
        body.attention.emplace(term.id, *site);
        return true;
    }
};

struct Workload {
    RowSchedule schedule;
    Size rows, count;
    Cost direct;
};

// Cost one full panel and the residual panel for each shape. Repeating
// the former multiplies traffic and launches, never live buffers.
Cost
tiled(const machine::Target& target, const Workload& run, Size size) {
    if (size >= run.rows)
        return run.direct;
    Cost full = run.schedule.price(target, size);
    machine::scale_execution(full, run.rows / size);
    if (const Size left = run.rows % size)
        full = machine::sequence(std::move(full), run.schedule.price(target, left));
    return full;
}

// Follow the SSA-carried tensor through a homogeneous template or an
// ordered heterogeneous list. Both use the same last-visit lifetime.
const Member*
loop_container(
    const Analysis& analysis,
    const Function& fn,
    const Term& result,
    const Term& input
) {
    if (result.inputs.size() != 3 || result.inputs[1] != input.id)
        return nullptr;
    const auto* loop = get(fn, result.inputs.front());
    const auto* call = get(fn, result.inputs.back());
    if (!loop
        || loop->op != "loop"
        || attribute(*loop, "kind") != "for"
        || loop->inputs.size() != 1
        || !call
        || call->inputs.empty()
        || !call->writes.empty())
        return nullptr;
    const auto* iter = get(fn, loop->inputs.front());
    const auto* state = get(fn, call->inputs.back());
    if (!iter
        || iter->op != "member"
        || !state
        || state->op != "loop_arg"
        || state->inputs.size() != 2
        || state->inputs.front() != loop->id
        || state->inputs.back() != input.id)
        return nullptr;
    if (call->op == "call_module" && call->inputs.size() == 1) {
        if (!call->attributes.contains("binding"))
            return nullptr;
    } else if (call->op == "call" && call->inputs.size() == 2) {
        const auto* binding = get(fn, call->inputs.front());
        if (!binding
            || binding->op != "iterate"
            || binding->inputs.size() != 1
            || binding->inputs.front() != loop->id)
            return nullptr;
    } else
        return nullptr;
    for (const Term& op : fn.terms)
        if (op.id != loop->id
            && op.id != call->id
            && op.op != "iterate"
            && op.op != "return"
            && op.effect != semantics::Effect::Pure)
            return nullptr;
    const auto* group =
        analysis.declarations().member(semantics::receiver_type(fn), attribute(*iter, "name"));
    if (!group)
        return nullptr;
    const auto kind = semantics::module_op(group->target);
    return kind == "module_list" || kind == "sequential" ? group : nullptr;
}

std::optional<RowProgram>
loop_program(
    const Analysis& analysis,
    const BoundCall& site,
    const Member& group,
    const Term& input
) {
    const auto& modules = analysis.declarations();
    const auto instance = semantics::workload::instantiate(group, site.bindings, site.members);
    const auto count = semantics::sequence_size(instance);
    if (!count || !*count)
        return {};
    RowProgram plan;
    const auto append = [&](const Member& slot) {
        const auto layers = modules.leaves(semantics::receiver_type(site.fn), slot);
        if (!layers)
            return false;
        for (const Member* layer : *layers) {
            const auto member =
                semantics::workload::instantiate(*layer, site.bindings, site.members);
            if (!row_layer(analysis, site.fn, member, input))
                return false;
            const auto op = semantics::module_op(member.target);
            if (semantics::eval_identity(op))
                continue;
            const auto width =
                op == "linear" ? extent(semantics::option(member.attributes, "out_features")) : 0;
            if (op == "linear" && !width)
                return false;
            plan.layers.push_back({std::string(op), width});
        }
        if (!plan.layers.empty())
            plan.layers.back().end_of_slot = true;
        return true;
    };
    if (const Member* repeated = modules.repeated(semantics::receiver_type(site.fn), group)) {
        plan.repetitions = *count;
        if (!append(*repeated))
            return {};
    } else {
        const auto items = modules.children(semantics::receiver_type(site.fn), instance);
        if (!items)
            return {};
        for (const Member* item : *items)
            if (!append(*item))
                return {};
    }
    if (plan.layers.empty())
        return {};
    return plan;
}

void
cover(const semantics::Computation& graph, const Term& term, std::vector<Id>& origins) {
    if (const auto* call = graph.call(term.id); call && !call->steps.empty()) {
        for (const Id step : call->steps)
            if (!semantics::eval_identity(graph.steps.at(step).op))
                origins.push_back(step);
    } else if (
        !semantics::eval_identity(term.op)
        && !semantics::eval_identity(semantics::module_op(term.target))
    )
        origins.push_back(term.id);
}

// Include every active row operation in the same scope as a physical
// fusion choice, never the number of source expressions or only its root.
std::vector<Id>
coverage(const Analysis& analysis, const Function& fn, const Term& input) {
    std::vector<Id> origins;
    const auto& graph = analysis.computation(fn);
    std::unordered_set<Id> visible{input.id};
    for (const Term& op : fn.terms) {
        if (op.op == "return"
            || op.op == "dim"
            || op.op == "ndim"
            || op.op == "dtype"
            || op.op == "device"
            || op.op == "loop_arg"
            || op.op == "loop_result"
            || op.op == "iterate"
            || !semantics::is_tensor_operand(op)
            || op.inputs.empty()
            || !visible.contains(op.inputs[data_slot(op)]))
            continue;
        visible.insert(op.id);
        cover(graph, op, origins);
    }
    return origins;
}

std::optional<Stream>
stream(const Analysis& analysis, const Function& fn) {
    const Size input_slot = fn.owner.empty() ? 0 : 1;
    if (fn.parameters.size() != input_slot + 1
        || fn.outputs.size() != 1
        || fn.attributes.contains("decorated")
        || fn.attributes.contains("async"))
        return {};
    const auto arg = std::ranges::find_if(fn.terms, [&](const Term& op) {
        return op.op == "argument" && attribute(op, "name") == fn.parameters[input_slot];
    });
    const auto* root = get(fn, fn.outputs.front());
    if (!root || arg == fn.terms.end())
        return {};
    const bool loop = root->op == "loop_result";
    const auto* group = loop ? loop_container(analysis, fn, *root, *arg) : nullptr;
    if (loop ? !group : !row_program(analysis, fn))
        return {};
    Stream stream{fn.symbol, root->id};
    if (loop)
        cover(analysis.computation(fn), *get(fn, root->inputs.back()), stream.origins);
    else {
        stream.origins = coverage(analysis, fn, *arg);
        while (root->inputs.size() == 1
               && semantics::eval_identity(semantics::module_op(root->target)))
            root = get(fn, root->inputs.front());
        stream.output = root->id;
    }
    if (stream.origins.empty())
        return {};
    const auto edges = bound_calls(analysis, fn);
    std::vector<Workload> workloads;
    machine::InvocationPrice baseline;
    Size maximum = 0;
    for (const auto& site : edges) {
        const auto& input = site.type(*arg);
        if (!input.shape || input.shape->size() < 2)
            return {};
        stream.ranks.insert(input.shape->size());
        const Size rows = extent((*input.shape)[input.shape->size() - 2]);
        if (!rows)
            return {};
        auto program =
            group ? loop_program(analysis, site, *group, *arg) : std::optional{RowProgram{}};
        if (!program)
            return {};
        auto schedule = schedule_rows(analysis, site, *program, input, rows);
        if (!schedule)
            return {};
        auto sample = schedule->price(hardware(analysis));
        if (!sample.peak_bytes || !*sample.peak_bytes)
            return {};
        maximum = std::max(maximum, rows);
        baseline.add(sample, site.count);
        workloads.push_back({std::move(*schedule), rows, site.count, std::move(sample)});
    }
    if (maximum < 2)
        return {};
    stream.original = baseline.mean();
    std::set<Size> sizes;
    for (Size n = maximum; n > 1; n = n / 2 + n % 2)
        sizes.insert(n / 2 + n % 2);
    for (const Size rows : sizes) {
        machine::InvocationPrice unit;
        for (const auto& workload : workloads)
            unit.add(tiled(hardware(analysis), workload, rows), workload.count);
        Cost cost = unit.mean();
        if (cost.peak_bytes && *cost.peak_bytes < *stream.original.peak_bytes)
            stream.alternatives.push_back({rows, std::move(cost)});
    }
    if (stream.alternatives.empty())
        return {};
    return stream;
}

std::optional<Demand>
analyze_selection(
    const Analysis& analysis,
    const Function& fn,
    const Uses& uses,
    const Term& item
) {
    const auto rows = selection(fn, item);
    if (!rows)
        return {};
    Demand result{fn.symbol, item.id, *rows};
    Region region;
    const Path path(fn, uses, item);
    const Term* value = &uses.at(rows->range.source);
    Id consumer = item.id;
    result.origins.push_back(item.id);
    const auto& computation = analysis.computation(fn);
    while (auto frontier = path.frontier(*value, consumer)) {
        const auto rank = row_rank(analysis, fn, *value);
        if (!rank) {
            if (Attention(analysis, result, region).start(fn, uses, *value)) {
                result.attention = std::move(frontier);
                const auto& inner = region.inner.at(fn.symbol);
                result.origins
                    .insert(result.origins.end(), inner.active.begin(), inner.active.end());
            } else {
                result.propagation.clear();
                region.inner.clear();
            }
            break;
        }
        if (*rank) {
            result.rows.rank_sensitive = true;
            if (!result.rows.rank)
                result.rows.rank = *rank;
        }
        result.pushdown = std::move(frontier);
        region.outer.insert(value->id);
        cover(computation, *value, result.origins);
        consumer = value->id;
        value = &uses.at(value->inputs[data_slot(*value)]);
        result.pushdown->input_rank =
            value->type.shape ? value->type.shape->size() : result.rows.rank;
    }
    if (!result.attention && !result.pushdown)
        return {};
    // A linked workload can suggest a legal rank. Only an invariant of the
    // producer-side use (for example a rank-fixed reshape) discharges it
    // for every future invocation of a reusable Python export.
    if (result.pushdown && result.rows.rank_sensitive)
        if (const auto* facts = analysis.summary(fn.symbol)) {
            const auto* input = facts->invariants.at_use(result.pushdown->producer, value->id);
            if (input && input->rank == result.pushdown->input_rank)
                result.rows.rank_sensitive = false;
        }
    result.rows.range.replace_gather = private_gather(analysis, fn, uses, item, *rows);
    result.costs = price(analysis, fn, region, result.rows.range);
    return result;
}

} // namespace

Plans
plan(const Analysis& analysis) {
    Plans result;
    if ((!analysis.settings.inference && !analysis.settings.frozen)
        || analysis.policy.numerics == rewrites::Numerics::Exact)
        return result;
    for (const auto& fn : analysis.linked.program.functions) {
        if (auto schedule = stream(analysis, fn))
            result.streams.push_back(std::move(*schedule));
    }
    for (const auto& original : analysis.program.functions) {
        if (!analysis.reachable(original.symbol))
            continue;
        const Function& fn = analysis.effective_function(original);
        if (fn.parameters.empty()
            || fn.terms.empty()
            || fn.attributes.contains("async")
            || fn.symbol.ends_with(".__init__")
            || (fn.attributes.contains("decorated")
                && !fn.terms.front().attributes.contains("static")))
            continue;
        const Uses* uses = nullptr;
        for (const Term& item : fn.terms) {
            if (item.op != "getitem"
                && item.op != "select"
                && item.op != "narrow"
                && !(item.op == "slice" && !item.target.empty()))
                continue;
            if (!uses)
                uses = &analysis.def_use(fn);
            if (auto proposal = analyze_selection(analysis, fn, *uses, item))
                result.demands.push_back(std::move(*proposal));
        }
    }
    return result;
}

} // namespace proofline::transformation::deploy::tail
