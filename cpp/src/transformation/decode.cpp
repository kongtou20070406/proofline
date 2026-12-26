#include "capture_indices.hpp"
#include "cuda_capture.hpp"
#include "decode_graph.hpp"
#include "decode_runtime.hpp"
#include "demand_rows.hpp"
#include "proofline/semantics/operators.hpp"
#include "source_syntax.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {

using semantics::Function;
using semantics::Term;
using semantics::selection::definition;
using tail::attribute;

std::string
binding(const Context& ctx, const Function& fn) {
    return ctx.prefix(fn.location.file) + "kv";
}

bool
connect(
    const Context& ctx,
    const Function& owner,
    const Term& call,
    const Function& child,
    Alternative& plan
) {
    const std::string variable = binding(ctx, child);
    return syntax::keyword(ctx, ctx.node(child.location, "FunctionDef"), variable, "None", plan)
           && syntax::keyword(
               ctx,
               ctx.node(call.location, "Call"),
               variable,
               binding(ctx, owner),
               plan
           );
}

bool
positions(
    const Context& ctx,
    const Function& root,
    const decoding::Request& request,
    Alternative& plan
) {
    const auto state = binding(ctx, root);
    for (const auto& position : request.positions) {
        const auto& read = definition(root, position.source);
        if (position.kind == decoding::Coordinate::Range) {
            // Keep argument evaluation and the author's dtype/device. The
            // captured step reads the device cursor instead of launching a
            // disposable one-element range on every replay.
            const Node* call = ctx.node(read.location, "Call");
            if (!call || !call->child("func"))
                return false;
            const Node* callee = call->child("func");
            plan.edits.push_back(
                {callee->location,
                 "("
                     + syntax::expression(ctx, callee)
                     + " if "
                     + state
                     + " is None else "
                     + state
                     + ".positions)"}
            );
            continue;
        }
        const Node* sub = ctx.node(read.location, "Subscript");
        if (!sub || !sub->child("value"))
            return false;
        const std::string original(ctx.text(read.location));
        const std::string offset = state
                                   + ".offset("
                                   + syntax::expression(ctx, sub->child("value"))
                                   + ", "
                                   + root.parameters[1]
                                   + ".size(1), "
                                   + std::to_string(position.axis)
                                   + ")";
        plan.edits.push_back(
            {read.location, "(" + original + " if " + state + " is None else " + offset + ")"}
        );
    }
    return true;
}

// Place a write at the operand occurrence instead of changing its producer
// or moving a view across Python statements. Named, chained and inline
// operands have the same IR edge, and their external uses keep the original.
std::optional<TextEdit>
write(
    const Context& ctx,
    const Function& fn,
    const decoding::Lane& lane,
    std::size_t column,
    const std::string& state,
    bool grouped
) {
    const auto& use = definition(fn, lane.user);
    const auto operands = syntax::operands(ctx.node(use.location), use);
    if (lane.operand >= operands.size() || !operands[lane.operand])
        return {};
    const Node* input = operands[lane.operand];
    const std::string value = syntax::expression(ctx, input);
    const std::string update = state + ".update(" + std::to_string(column) + ", " + value + ")";
    TextEdit cached{
        input->location,
        "(" + value + " if " + state + " is None else " + update + ")"
    };
    if (!grouped)
        return cached;
    // The grouped graph reads compact heads. The portable branch retains
    // the original expansion and its argument order after the cache update.
    const std::string expand = syntax::splice(ctx, use.location, {cached});
    if (expand.empty())
        return {};
    return TextEdit{
        use.location,
        "(" + update + " if " + state + " is not None and " + state + ".fast else " + expand + ")"
    };
}

bool
attention(
    const Context& ctx,
    const Function& fn,
    const decoding::Attention& cut,
    bool graph,
    Alternative& plan
) {
    const Term& sdpa = definition(fn, cut.call);
    const Node* call = ctx.node(sdpa.location, "Call");
    const auto operands = syntax::operands(call, sdpa);
    const auto read = [&](std::string_view key) -> const Node* {
        const auto slot = semantics::option_slot(sdpa, key);
        return slot && *slot < operands.size() ? operands[*slot] : nullptr;
    };
    const Node* causal = read("is_causal");
    if (!causal)
        return false;
    const std::string state = binding(ctx, fn);
    const bool grouped = graph && cut.grouped;
    const auto key = write(ctx, fn, cut.key, 0, state, grouped);
    const auto value = write(ctx, fn, cut.value, 1, state, grouped);
    if (!key || !value)
        return false;
    plan.edits.push_back(*key);
    plan.edits.push_back(*value);
    // During one-token decode the compact prefix is entirely visible. The
    // graph variant masks unused capacity through a device-side cursor.
    std::string replace = "(" + state + " is None or " + state + ".causal)";
    const std::string selected = "(None if " + state + " is None else " + state + ".mask)";
    if (const Node* mask = read("attn_mask")) {
        plan.edits.push_back({mask->location, selected});
    } else {
        causal = ctx.parent(causal);
        if (!causal || causal->kind != "keyword")
            return false;
        replace = "is_causal=" + replace + ", attn_mask=" + selected;
    }
    plan.edits.push_back({causal->location, std::move(replace)});
    if (grouped) {
        std::string args;
        for (const auto name : {"query", "key", "value"}) {
            const Node* use = read(name);
            if (!use)
                return false;
            std::vector<TextEdit> nested;
            for (const TextEdit* edit : {&*key, &*value})
                if (syntax::contains(use->location, edit->span))
                    nested.push_back(*edit);
            args += (args.empty() ? "" : ", ")
                    + (nested.empty() ? syntax::expression(ctx, use)
                                      : syntax::splice(ctx, use->location, std::move(nested)));
        }
        const SourceSpan span = sdpa.location;
        plan.edits.push_back(
            {{span.file, span.begin, span.begin},
             "("
                 + state
                 + ".attend("
                 + args
                 + ") if "
                 + state
                 + " is not None and "
                 + state
                 + ".fast else "}
        );
        plan.edits.push_back({{span.file, span.end, span.end}, ")"});
    }
    return true;
}

bool
emit(
    const Context& ctx,
    const Function& decoder,
    const Term& layer,
    const Term& invoke,
    const decoding::Request& request,
    bool graph,
    Alternative& plan
) {
    const auto& loop = request.generation;
    const auto* caller = ctx.function(loop.symbol);
    if (!caller)
        return false;
    const auto& edge = definition(*caller, loop.call);
    const auto& iteration = definition(*caller, loop.loop);
    const Node* call = ctx.node(edge.location, "Call");
    const Node* statement = ctx.node(iteration.location, "For");
    if (!call || !statement)
        return false;
    const auto args = syntax::operands(call, edge);
    if (args.size() != 1 || !args.front())
        return false;
    const auto file = caller->location.file;
    const std::string prefix = ctx.prefix(file);
    const std::string state = prefix + "request";
    const std::string range = prefix + "iterations";
    const auto receiver = caller->parameters.front();
    const auto window = loop.window.empty() ? "None" : loop.window;
    const std::string indent = ctx.indent(iteration.location);
    // Materialize the user's iteration space once. A nonzero start or stride
    // changes the number of appends, not the user's loop variable or sampling.
    const Node* iter = statement->child("iter");
    std::string creation = range
                           + " = "
                           + syntax::expression(ctx, iter)
                           + "\n"
                           + indent
                           + state
                           + " = "
                           + prefix
                           + (graph ? "GraphDecode(" : "Decode(")
                           + receiver
                           + ", "
                           + loop.sequence
                           + ", len("
                           + range
                           + "), "
                           + window
                           + ")\n"
                           + indent;
    if (!request.attention.predicate.empty()) {
        const auto field = attribute(invoke, "member");
        const auto list = attribute(layer, "member");
        if (field.empty() || list.empty())
            return false;
        const std::string suffix = "." + std::string(field) + "." + request.attention.predicate;
        const std::string item = prefix + "layer";
        const std::string condition = list.ends_with("[*]")
                                          ? "all("
                                                + item
                                                + suffix
                                                + " for "
                                                + item
                                                + " in "
                                                + receiver
                                                + "."
                                                + std::string(list.substr(0, list.size() - 3))
                                                + ")"
                                          : receiver + "." + std::string(list) + suffix;
        creation += state + ".active = " + state + ".active and " + condition + "\n" + indent;
    }
    SourceSpan at = iteration.location;
    at.end = at.begin;
    plan.edits.push_back({at, std::move(creation)});
    plan.edits.push_back({iter->location, range});
    plan.edits.push_back(
        {edge.location,
         state
             + ".step("
             + syntax::expression(ctx, call->child("func"))
             + ", "
             + syntax::expression(ctx, args.front())
             + ")"}
    );
    std::string code = decoding::runtime(prefix, request, attribute(edge, "keywords"));
    if (graph) {
        plan.helpers.push_back(detail::capture_helper(ctx, file));
        code += "\n" + decoding::graph_runtime(prefix, ctx.settings.dtype, request);
        for (const auto& [id, axis] : request.gathers)
            if (!detail::bind_indices(ctx, decoder, definition(decoder, id), plan, axis))
                return false;
    }
    plan.helpers.push_back({file, prefix + "decode", std::move(code)});
    return true;
}

std::optional<Family>
realize(const Context& ctx, const decoding::Request& request) {
    const Function* decoder = ctx.function(request.symbol);
    const Function* caller = ctx.function(request.generation.symbol);
    const Function* block = ctx.function(request.block);
    const Function* mixer = ctx.function(request.attention.symbol);
    if (!decoder || !caller || !block || !mixer)
        return {};
    const Term& layer = definition(*decoder, request.layer);
    const Term& invoke = definition(*block, request.invoke);
    const Term& call = definition(*caller, request.generation.call);
    Alternative common;
    if (!syntax::keyword(
            ctx,
            ctx.node(decoder->location, "FunctionDef"),
            binding(ctx, *decoder),
            "None",
            common
        )
        || !positions(ctx, *decoder, request, common)
        || !connect(ctx, *decoder, layer, *block, common)
        || !connect(ctx, *block, invoke, *mixer, common))
        return {};
    Family family{"decode_cache", decoder->symbol, call.location, {}, request.original, {layer.id}};
    for (const auto& option : request.alternatives) {
        const bool graph = option.strategy == decoding::Strategy::Graph;
        Alternative plan = common;
        if (!attention(ctx, *mixer, request.attention, graph, plan)
            || !emit(ctx, *decoder, layer, invoke, request, graph, plan))
            continue;
        plan.name = decoding::name(option.strategy);
        plan.retention = Retention::Request;
        plan.cost = option.cost;
        plan.reason =
            graph ? "Request-local CUDA graph with fixed K/V slots, device cursor and causal mask"
                  : "Prefill once; retain compact K/V per layer for append-only decoding";
        if (graph) {
            plan.gain = 2.;
            if (option.time_unknown) {
                family.time_unknown = plan.time_unknown = true;
                plan.reason += "; default replay for repeated increments; compact K/V otherwise";
            }
        }
        family.alternatives.push_back(std::move(plan));
    }
    if (family.alternatives.empty())
        return {};
    return family;
}

} // namespace

Families
decode(const Context& ctx) {
    Families result;
    for (const auto& request : ctx.plans().decode)
        if (auto family = realize(ctx, request))
            result.push_back(std::move(*family));
    return result;
}

} // namespace proofline::transformation::deploy
