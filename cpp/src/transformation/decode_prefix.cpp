#include "decode_cost.hpp"
#include "decode_graph.hpp"
#include "decode_loop.hpp"
#include "demand_attention.hpp"
#include "demand_rows.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/rotary_pattern.hpp"

#include <algorithm>
#include <array>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using semantics::Function;
using semantics::Term;
using semantics::selection::definition;
using tail::attribute;
using tail::get;
using tail::integer;

const Term*
data(const Function& fn, const Term& op) {
    const auto slot = semantics::data_slot(op);
    return slot < op.inputs.size() ? get(fn, op.inputs[slot]) : nullptr;
}

// Reuse the same row transfer functions as final-query narrowing. The
// transformed call is the only exceptional operation allowed to read old
// rows. Activation dimensions and symbol identity remain unchanged.
bool
suffix(
    const Analysis& analysis,
    const Function& fn,
    Id source,
    const Term* attention,
    bool require_last = false
) {
    std::unordered_set<Id> rows{source}, final;
    const auto row = [&](Id id) { return rows.contains(id); };
    bool active = false;
    for (const Term& term : fn.terms) {
        if (term.id == source) {
            active = true;
            continue;
        }
        if (!active || term.op == "return" || semantics::requires_extra_argument(fn, term))
            continue;
        if (std::ranges::none_of(term.inputs, row)) {
            if (term.effect == semantics::Effect::Write && term.op != "setattr")
                return false;
            continue;
        }
        const bool cropped = !attention && tail::last_row(fn, term, 3);
        const auto* operand = data(fn, term);
        if (&term == attention
            || (term.op == "phi" && !attention)
            || (tail::row_join(term) && std::ranges::all_of(term.inputs, row))
            || (operand && row(operand->id) && tail::row_local(analysis, fn, term))
            || cropped) {
            rows.insert(term.id);
            if (cropped || std::ranges::all_of(term.inputs, [&](Id id) {
                    return !row(id) || final.contains(id);
                }))
                final.insert(term.id);
            continue;
        }
        return false;
    }
    return fn.outputs.size() == 1
           && row(fn.outputs.front())
           && (!require_last || final.contains(fn.outputs.front()));
}

bool
argument(const Function& fn, const Term& term) {
    return fn.parameters.size() >= 2
           && term.op == "argument"
           && attribute(term, "name") == fn.parameters[1];
}

// Each Q/K/V lane must still be a row-local projection before any rotation,
// head replication or exchange of the time and head axes.
bool
projection(const Analysis& analysis, const Function& fn, const Term& lane) {
    if (lane.op != "view" && lane.op != "reshape" && lane.op != "unflatten")
        return false;
    if (lane.op == "unflatten") {
        const auto axis = integer(fn, tail::option(fn, lane, 1, "dim"));
        if (axis != -1 && axis != 2)
            return false;
    }
    const Term* x = data(fn, lane);
    if (x && x->op == "getitem" && x->inputs.size() == 2) {
        const Term& tuple = definition(fn, x->inputs.front());
        if (tuple.op == "tuple" || tuple.op == "list") {
            const auto idx = integer(fn, get(fn, x->inputs.back()));
            if (!idx)
                return false;
            const auto offset = *idx >= 0 ? *idx : static_cast<int>(tuple.inputs.size()) + *idx;
            if (offset < 0 || static_cast<std::size_t>(offset) >= tuple.inputs.size())
                return false;
            x = get(fn, tuple.inputs[offset]);
        } else if (
            tuple.op == "split"
            || tuple.op == "chunk"
            || tuple.op == "split_with_sizes"
            || tuple.op == "tensor_split"
        ) {
            const auto axis = integer(fn, tail::option(fn, tuple, 2, "dim"));
            if (axis != -1 && axis != 2)
                return false;
            x = data(fn, tuple);
        }
    }
    while (x && tail::row_local(analysis, fn, *x))
        x = data(fn, *x);
    return x && argument(fn, *x);
}

// Adjacent repetitions preserve the mapping of query heads to compact K/V
// heads. A repeated group axis before G would instead tile the heads.
bool
adjacent_groups(const Function& helper) {
    if (helper.outputs.empty())
        return false;
    const Term& result = definition(helper, helper.outputs.back());
    if (result.op != "reshape" && result.op != "view")
        return false;
    const Term* expand = data(helper, result);
    if (!expand || expand->op != "expand")
        return false;
    const Term* source = data(helper, *expand);
    if (!source)
        return false;
    if (source->op == "unsqueeze") {
        const auto axis = integer(helper, tail::option(helper, *source, 1, "dim"));
        return axis == 3 || axis == -2;
    }
    const auto axes = tail::indices(helper, *source);
    if (axes.empty() || axes.size() > 6)
        return false;
    // Expand an ellipsis against the four input axes. Trailing full slices
    // can remain implicit in x[:, :, :, None] or x[..., None, :].
    std::size_t axis = 0;
    bool inserted = false;
    for (const Id id : axes) {
        const auto& selector = definition(helper, id);
        if (semantics::selection::ellipsis(selector))
            axis += 6 - axes.size();
        else if (tail::full_axis(selector))
            ++axis;
        else if (!inserted && axis == 3 && semantics::none(selector))
            inserted = true;
        else
            return false;
    }
    return inserted && axis <= 4;
}

struct Input {
    Lane lane;
    bool grouped;
};

std::optional<Input>
input(const Analysis& analysis, const Function& fn, const Term* op) {
    while (op && op->op == "contiguous")
        op = data(fn, *op);
    if (!op || !tail::swaps_heads(fn, *op, 4))
        return {};
    const Term* user = op;
    const Term* raw = data(fn, *user);
    bool grouped = false;
    std::size_t slot = semantics::data_slot(*user);
    if (raw && raw->op == "call") {
        const Function* helper = analysis.linked_function(raw->target);
        if (!helper || helper->parameters.empty() || !adjacent_groups(*helper))
            return {};
        user = raw;
        const auto operand = semantics::argument_slot(*user, 0, helper->parameters.front());
        if (!operand)
            return {};
        slot = *operand;
        raw = get(fn, user->inputs[slot]);
        grouped = true;
    } else if (raw && raw->op == "repeat_interleave") {
        // Repeating the head axis preserves temporal locality even when
        // variable counts need the original expansion on the graph path.
        const auto axis = integer(fn, tail::option(fn, *raw, 2, "dim"));
        if (axis != 2 && axis != -2)
            return {};
        const Term* count = tail::option(fn, *raw, 1, "repeats");
        grouped = count
                  && (count->op == "constant"
                          ? semantics::integer(*count).has_value()
                          : semantics::value_kind(*count) == semantics::ValueKind::Scalar);
        user = raw;
        slot = semantics::data_slot(*user);
        raw = data(fn, *user);
    }
    if (!raw)
        return {};
    return Input{{raw->id, user->id, raw->id, slot}, grouped};
}

bool
inference_dropout(const Function& fn, const semantics::Definitions& terms, Id probability) {
    if (probability == -1)
        return true;
    const Term& op = *terms.at(probability);
    if (op.op == "phi" && op.inputs.size() == 3) {
        const Term& test = *terms.at(op.inputs.front());
        if (!semantics::selection::owner_member(fn, test, "training"))
            return false;
        probability = op.inputs.back();
    }
    return semantics::number(terms, probability) == 0.;
}

std::optional<Attention>
attention(const Analysis& analysis, const Function& fn) {
    const Term* sdpa = nullptr;
    for (const Term& term : fn.terms)
        if (term.op == "scaled_dot_product_attention") {
            if (sdpa)
                return {};
            sdpa = &term;
        }
    if (!sdpa || fn.outputs.size() != 1)
        return {};
    std::array<Id, 8> args;
    const DefUse& uses = analysis.def_use(fn);
    if (!semantics::bind_operands(*sdpa, args)
        || semantics::operand(uses.values, *sdpa, args[5], "is_causal") != "True"
        || !semantics::none(uses.values, args[3])
        || !inference_dropout(fn, uses.values, args[4])
        || tail::attention(analysis, fn, uses, definition(fn, fn.outputs.front()), 3) != sdpa->id)
        return {};
    std::string predicate;
    if (sdpa->block) {
        const auto& arm = fn.blocks.at(sdpa->block);
        if (arm.kind != "then" || arm.parent || !arm.condition)
            return {};
        const auto* test = get(fn, *arm.condition);
        if (!test)
            return {};
        predicate = attribute(*test, "name");
        // The request reads this flag on each attention module before the loop.
        if (predicate.empty() || !semantics::selection::owner_member(fn, *test, predicate))
            return {};
    }
    auto query = input(analysis, fn, get(fn, args[0]));
    auto key = input(analysis, fn, get(fn, args[1]));
    const auto value = input(analysis, fn, get(fn, args[2]));
    if (!query || !key || !value || query->grouped || key->lane.user == value->lane.user)
        return {};
    if (!projection(analysis, fn, definition(fn, value->lane.projection)))
        return {};
    if (!projection(analysis, fn, definition(fn, query->lane.projection))
        || !projection(analysis, fn, definition(fn, key->lane.projection))) {
        const auto pair = tensor_ir::paired_projection_inputs(
            analysis.linked.program,
            fn,
            query->lane.raw,
            key->lane.raw
        );
        if (!pair
            || !projection(analysis, fn, definition(fn, (*pair)[0]))
            || !projection(analysis, fn, definition(fn, (*pair)[1])))
            return {};
        query->lane.projection = (*pair)[0];
        key->lane.projection = (*pair)[1];
    }
    const bool grouped = key->grouped
                         && value->grouped
                         && args[6] == -1
                         && analysis.policy.numerics == rewrites::Numerics::Numerical;
    return Attention{
        fn.symbol,
        sdpa->id,
        query->lane,
        key->lane,
        value->lane,
        std::move(predicate),
        grouped
    };
}

bool
sequence_length(const Function& fn, const Term* length) {
    if (!length || length->inputs.size() != 2)
        return false;
    const Term* base = data(fn, *length);
    if (length->op == "getitem" && base && (base->op == "shape" || base->op == "size"))
        base = data(fn, *base);
    else if (length->op != "size")
        return false;
    const auto axis = integer(fn, tail::option(fn, *length, 1, "dim"));
    return base && argument(fn, *base) && (axis == 1 || axis == -1);
}

// A growing causal prefix has two independent row sources: the user's
// tokens and their absolute coordinates. Both may flow through row maps or
// joins. Record each coordinate producer once, even when several layers use it.
class Prefix {
public:
    Prefix(const Analysis& analysis, const Function& decoder)
        : analysis_(analysis),
          fn_(decoder) {}

    std::optional<std::vector<Position>>
    collect(const Term& initial, const Term& layer, std::size_t activation) {
        if (rows(initial) != Dependency::Tokens)
            return {};
        for (std::size_t i = 0; i < layer.inputs.size(); ++i) {
            if (i == activation)
                continue;
            const Dependency input = rows(definition(fn_, layer.inputs[i]));
            if (input != Dependency::Position && input != Dependency::Invariant)
                return {};
        }
        return std::move(positions_);
    }

private:
    enum class Dependency { Tokens, Position, Invariant, Unknown };

    const Analysis& analysis_;
    const Function& fn_;
    std::vector<Position> positions_;
    std::unordered_map<Id, Dependency> seen_;

    bool
    range(const Term& op) const {
        std::array<Id, 7> args;
        if (op.op != "arange"
            || op.effect != semantics::Effect::Pure
            || !semantics::bind_operands(op, args))
            return false;
        return (args[0] == -1 || integer(fn_, get(fn_, args[0])) == 0)
               && sequence_length(fn_, get(fn_, args[1]))
               && (args[2] == -1 || integer(fn_, get(fn_, args[2])) == 1);
    }

    std::optional<std::size_t>
    table(const Term& op) const {
        const auto axes = tail::indices(fn_, op);
        if (axes.empty())
            return {};
        const auto& base = definition(fn_, op.inputs.front());
        if (base.op != "member" && !analysis_.computation(fn_).state(base.id))
            return {};
        std::optional<std::size_t> at;
        for (std::size_t i = 0; i < axes.size(); ++i) {
            const Term& axis = definition(fn_, axes[i]);
            if (tail::full_axis(axis)) {
                if (semantics::selection::ellipsis(axis) && !at)
                    return {};
                continue;
            }
            const auto* from = tail::bound(fn_, axis, "lower");
            const auto* step = tail::bound(fn_, axis, "step");
            if (at
                || !sequence_length(fn_, tail::bound(fn_, axis, "upper"))
                || (from && integer(fn_, from) != 0)
                || (step && integer(fn_, step) != 1))
                return {};
            at = i;
        }
        return at;
    }

    Dependency
    rows(const Term& op) {
        if (const auto it = seen_.find(op.id); it != seen_.end())
            return it->second;
        const Dependency result = classify(op);
        seen_.emplace(op.id, result);
        return result;
    }

    Dependency
    classify(const Term& op) {
        if (argument(fn_, op))
            return Dependency::Tokens;
        if (op.op == "constant")
            return Dependency::Invariant;
        if (range(op)) {
            positions_.push_back({op.id, Coordinate::Range});
            return Dependency::Position;
        }
        if (const auto axis = table(op)) {
            positions_.push_back({op.id, Coordinate::Table, *axis});
            return Dependency::Position;
        }
        if (tail::row_join(op)) {
            const Dependency lhs = rows(definition(fn_, op.inputs[0]));
            const Dependency rhs = rows(definition(fn_, op.inputs[1]));
            if (lhs != Dependency::Unknown && rhs != Dependency::Unknown) {
                if (lhs == Dependency::Tokens || rhs == Dependency::Tokens)
                    return Dependency::Tokens;
                return lhs == Dependency::Invariant ? rhs : lhs;
            }
        }
        const Term* source = data(fn_, op);
        if (!source)
            return Dependency::Unknown;
        if (op.op == "embedding"
            || semantics::module_op(op.target) == "embedding"
            || tail::row_local(analysis_, fn_, op))
            return rows(*source);
        if (op.op == "unsqueeze"
            && integer(fn_, tail::option(fn_, op, 1, "dim")) == 0
            && rows(*source) == Dependency::Position)
            return Dependency::Position;
        return Dependency::Unknown;
    }
};

std::optional<std::vector<Position>>
prefix(
    const Analysis& analysis,
    const Function& decoder,
    const Term& layer,
    const Function& block,
    const Term& invoke,
    bool caller_selects_last
) {
    if (block.parameters.size() < 2)
        return {};
    const auto slot = semantics::argument_slot(layer, 0, block.parameters[1]);
    if (!slot)
        return {};
    const Term* initial = get(decoder, layer.inputs[*slot]);
    if (!initial)
        return {};
    Id result = layer.id;
    if (initial->op == "loop_arg" && initial->inputs.size() == 2) {
        const auto exit = std::ranges::find_if(decoder.terms, [&](const Term& term) {
            return term.op == "loop_result"
                   && term.inputs.size() == 3
                   && term.inputs.back() == layer.id
                   && term.inputs.front() == initial->inputs.front();
        });
        if (exit == decoder.terms.end())
            return {};
        result = exit->id;
        initial = get(decoder, initial->inputs[1]);
    } else if (layer.block)
        return {};
    if (!initial || !suffix(analysis, decoder, result, nullptr, !caller_selects_last))
        return {};
    const auto hidden =
        std::ranges::find_if(block.terms, [&](const Term& term) { return argument(block, term); });
    if (hidden == block.terms.end() || !suffix(analysis, block, hidden->id, &invoke))
        return {};
    return Prefix(analysis, decoder).collect(*initial, layer, *slot);
}

void
options(const Analysis& analysis, const Function& decoder, Request& request) {
    const auto costs = price(analysis, request);
    if (costs)
        request.original = costs->original;
    request.alternatives.push_back(
        {Strategy::Compact, costs ? std::optional{costs->cached} : std::nullopt}
    );
    const auto& settings = analysis.settings;
    if (settings.allows_cuda_graphs()
        && (!settings.decode_steps || *settings.decode_steps > graph_min_growth)
        && (!costs || costs->graph)) {
        const DefUse& uses = analysis.def_use(decoder);
        for (const Term& term : decoder.terms) {
            if (semantics::requires_extra_argument(decoder, term)
                || semantics::selection::literal_indices(decoder, term).empty())
                continue;
            const auto rows = tail::selection(decoder, term, 3);
            std::optional<int> axis;
            if (rows && tail::private_gather(analysis, decoder, uses, term, *rows))
                axis = rows->axis;
            request.gathers.emplace_back(term.id, axis);
        }
        // Device-only quotes omit avoided host submissions. Keep footprints
        // and work, but compare latency only with calibrated end-to-end costs.
        request.alternatives.push_back(
            {Strategy::Graph,
             costs ? costs->graph : std::nullopt,
             !costs || !costs->calibrated_graph}
        );
    }
}

} // namespace

std::string_view
name(Strategy strategy) {
    return strategy == Strategy::Compact ? "compact_kv" : "graph_kv";
}

Requests
requests(const Analysis& analysis) {
    if ((analysis.settings.decode_steps && *analysis.settings.decode_steps <= 1)
        || (!analysis.settings.inference && !analysis.settings.frozen)
        || analysis.policy.numerics == rewrites::Numerics::Exact
        || analysis.linked.roots.size() != 1)
        return {};
    const auto* root = analysis.linked_function(analysis.linked.roots.front());
    if (!root || root->owner.empty())
        return {};
    const auto loops = generations(analysis, *root);
    if (loops.empty())
        return {};
    Requests plans;
    for (const Term& layer : root->terms) {
        if (layer.op != "call_module" || layer.inputs.empty())
            continue;
        const auto* block = analysis.linked_function(layer.target);
        if (!block)
            continue;
        for (const Term& invoke : block->terms) {
            if (invoke.op != "call_module" || invoke.inputs.empty() || invoke.block)
                continue;
            const auto* mixer = analysis.linked_function(invoke.target);
            if (!mixer)
                continue;
            const auto cut = attention(analysis, *mixer);
            if (!cut)
                continue;
            for (const auto& loop : loops) {
                auto coordinates =
                    prefix(analysis, *root, layer, *block, invoke, loop.selects_last);
                if (!coordinates)
                    continue;
                Request& plan = plans.emplace_back(
                    Request{
                        root->symbol,
                        block->symbol,
                        layer.id,
                        invoke.id,
                        loop,
                        *cut,
                        std::move(*coordinates)
                    }
                );
                options(analysis, *root, plan);
            }
        }
    }
    return plans;
}

} // namespace proofline::transformation::deploy::decoding
