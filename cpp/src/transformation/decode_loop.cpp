#include "decode_loop.hpp"

#include "demand_rows.hpp"
#include "proofline/semantics/operators.hpp"

#include <algorithm>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using semantics::Effect;
using semantics::Function;
using semantics::Term;
using tail::attribute;
using tail::get;
using tail::integer;

// Resolve the bound where the request is constructed, before the loop. The
// loop can bind a local alias of an invariant field, or the field itself.
std::optional<std::string>
window(const Function& fn, const Term& negative) {
    if (negative.op != "neg" || negative.inputs.size() != 1)
        return {};
    const Term* value = get(fn, negative.inputs.front());
    if (const auto width = integer(fn, value); width && *width > 0)
        return std::to_string(*width);

    std::string suffix;
    while (value && (value->op == "member" || value->op == "attribute")) {
        const auto key = attribute(*value, "name");
        if (value->inputs.size() != 1 || key.empty())
            return {};
        suffix = "." + std::string(key) + suffix;
        value = get(fn, value->inputs.front());
    }
    if (!value || value->op != "argument")
        return {};
    return std::string(attribute(*value, "name")) + suffix;
}

std::optional<std::string>
crop(const Function& fn, const Term& input, const Term& history) {
    if (input.id == history.id)
        return std::string{};
    const Term* value = &input;
    if (input.op == "phi" && input.inputs.size() == 3) {
        if (input.inputs[1] == history.id)
            value = get(fn, input.inputs[2]);
        else if (input.inputs[2] == history.id)
            value = get(fn, input.inputs[1]);
    }
    if (!value
        || value->op != "getitem"
        || value->inputs.empty()
        || value->inputs.front() != history.id)
        return {};
    const auto axes = tail::indices(fn, *value);
    if (axes.size() != 2 || !tail::full_axis(*get(fn, axes.front())))
        return {};
    const Term& tokens = *get(fn, axes.back());
    const Term* start = tail::bound(fn, tokens, "lower");
    const Term* step = tail::bound(fn, tokens, "step");
    if (!start || tail::bound(fn, tokens, "upper") || (step && integer(fn, step) != 1))
        return {};
    return window(fn, *start);
}

// A loop result sits in the enclosing block. Only iterations and their nested
// branches can invalidate a previously consumed prefix. No source ranges are
// needed to determine membership in the loop body.
bool
within(const Function& fn, Id block, Id body) {
    while (block && block != body)
        block = fn.blocks.at(block).parent;
    return block == body;
}

bool
append_only(const Function& fn, const Term& history, Id call, Id cat, Id token) {
    std::unordered_set<Id> aliases{history.id, cat}, sampled{call};
    for (const Term& term : fn.terms) {
        if (!within(fn, term.block, history.block))
            continue;
        if (std::ranges::any_of(term.inputs, [&](Id id) { return sampled.contains(id); }))
            sampled.insert(term.id);
        const auto live = [&](Id id) { return aliases.contains(id); };
        if (std::ranges::any_of(term.writes, live))
            return false;
        if (term.alias && live(*term.alias)) {
            if (term.effect == Effect::Write)
                return false;
            aliases.insert(term.id);
        }
        if (term.id == call || term.id == cat || !std::ranges::any_of(term.inputs, live))
            continue;
        if (term.op == "phi" || term.op == "tuple" || term.op == "list")
            aliases.insert(term.id);
        if (term.effect == Effect::Opaque)
            return false;
    }
    return sampled.contains(token);
}

bool
calls_decoder(const Function& caller, const Term& term, const Function& decoder) {
    return (term.op == "call_module" || term.op == "call_method")
           && term.target == decoder.symbol
           && term.receiver == caller.parameters.front()
           && term.inputs.size() == 1;
}

std::optional<Generation>
match(const Analysis& analysis, const Function& fn, const Function& decoder, const Term& result) {
    // The loop back edge must be the concatenation of the exact carried
    // tensor and a value derived from this iteration's decoder output.
    const Term* cat = get(fn, result.inputs.back());
    if (!cat || cat->op != "cat" || cat->inputs.size() != 2)
        return {};
    const Term* list = tail::option(fn, *cat, 0, "tensors");
    const Term* dim = tail::option(fn, *cat, 1, "dim");
    if (!list || (list->op != "tuple" && list->op != "list") || list->inputs.size() != 2)
        return {};
    const auto axis = integer(fn, dim);
    if (axis != 1 && axis != -1)
        return {};
    const Term* history = get(fn, list->inputs.front());
    const Term* edge = get(fn, result.inputs.front());
    if (!history
        || history->op != "loop_arg"
        || history->inputs.size() != 2
        || !edge
        || edge->op != "loop"
        || edge->block
        || edge->inputs.size() != 1
        || attribute(*edge, "kind") != "for"
        || history->inputs.front() != edge->id
        || history->inputs.back() != result.inputs[1]
        || !history->block
        || history->block != cat->block
        || attribute(*history, "name") != attribute(result, "name"))
        return {};
    const Term* range = get(fn, edge->inputs.front());
    if (!range || range->target != "builtins.range" || range->inputs.empty())
        return {};
    for (const Term& term : fn.terms) {
        if (term.block != history->block || !calls_decoder(fn, term, decoder))
            continue;
        const Term* input = get(fn, term.inputs.back());
        if (!input)
            continue;
        const auto limit = crop(fn, *input, *history);
        if (!limit || !append_only(fn, *history, term.id, cat->id, list->inputs.back()))
            continue;
        const DefUse& uses = analysis.def_use(fn);
        const bool selects_last = std::ranges::all_of(uses.users(term.id), [&](const auto* user) {
            return tail::last_row(fn, *user, 3)
                   || (user->op == "loop_result" && uses.users(user->id).empty());
        });
        return Generation{
            fn.symbol,
            edge->id,
            term.id,
            range->id,
            std::string(attribute(result, "name")),
            *limit,
            selects_last
        };
    }
    return {};
}

} // namespace

std::vector<Generation>
generations(const Analysis& analysis, const Function& decoder) {
    std::vector<Generation> callers;
    // Generation is a caller of the linked forward entry, so it remains
    // in the original program even when outside the entry's callee closure.
    for (const auto& fn : analysis.program.functions) {
        if (fn.owner != decoder.owner || fn.symbol == decoder.symbol || fn.parameters.empty())
            continue;
        for (const Term& term : fn.terms)
            if (term.op == "loop_result" && term.inputs.size() == 3)
                if (auto result = match(analysis, fn, decoder, term))
                    callers.push_back(std::move(*result));
    }
    return callers;
}

} // namespace proofline::transformation::deploy::decoding
