#include "source_syntax.hpp"
#include "source_text.hpp"
#include "train_chain.hpp"
#include "train_regions.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {

namespace tm = train_memory;
using semantics::Function;
using semantics::Term;

// Hooks observe the module call itself. Replaying a child would run them
// twice, and iterating a Sequential would bypass its container hooks.
constexpr std::string_view runtime =
    R"PY(from torch.utils.checkpoint import checkpoint as @P@rematerialize


def @P@can_replay(owner):
    if not owner.training or not @P@torch.is_grad_enabled():
        return False
    registry = @P@torch.nn.modules.module
    if (registry._global_forward_hooks or registry._global_forward_pre_hooks
            or registry._global_backward_hooks or registry._global_backward_pre_hooks):
        return False
    return all(not (module._forward_hooks or module._forward_pre_hooks
                    or module._backward_hooks or module._backward_pre_hooks
                    or 'forward' in vars(module)) for module in owner.modules())
)PY";

constexpr std::string_view explicit_runtime = R"PY(def @P@checkpoint(owner, fn, *args):
    if @P@can_replay(owner):
        return @P@rematerialize(fn, *args, use_reentrant=False, preserve_rng_state=True)
    return fn(*args)
)PY";

// Pass the exact slice and all tensor operands to checkpoint. In particular,
// a closure over the loop variable would replay the last layer every time.
constexpr std::string_view container_runtime = R"PY(def @P@apply(steps, x):
    for layer, args, kwargs in steps:
        x = layer(x, *args, **kwargs)
    return x


def @P@run(owner, stages, x, spans):
    if not owner.training or not all(
        len(layers) == depth and @P@can_replay(layers)
        and (mode == 'loop' or type(layers) is @P@torch.nn.Sequential)
        for layers, depth, mode, _, _, _ in stages
    ):
        for layers, _, mode, keyword, args, kwargs in stages:
            if mode == 'loop':
                for layer in layers:
                    x = layer(x, *args, **kwargs)
            else:
                invoke = layers.forward if mode == 'forward' else layers
                x = invoke(input=x) if keyword else invoke(x)
        return x
    steps = tuple((layer, args, kwargs) for layers, _, _, _, args, kwargs in stages
                  for layer in layers)
    cursor = 0
    for start, stop in spans:
        x = @P@apply(steps[cursor:start], x)
        x = @P@rematerialize(@P@apply, steps[start:stop], x,
                             use_reentrant=False, preserve_rng_state=True)
        cursor = stop
    return @P@apply(steps[cursor:], x)
)PY";

Helper
helper(const Context& ctx, std::size_t file, std::string key, std::string_view code) {
    return {file, std::move(key), syntax::prefixed(code, ctx.prefix(file))};
}

struct Container {
    const tm::Stack* use;
    std::string receiver, state, extra;
    const Node* site;
    const Node* operand{};
    bool keyword{};
    bool explicit_forward{};
};

// The reference branch preserves how the owner was called: a module hook
// can distinguish an input keyword from a positional argument.
std::optional<Container>
direct(const Context& ctx, const tm::Stack& use, const Term& term) {
    const Node* call = ctx.node(term.location, "Call");
    if (!call)
        return {};
    const auto args = syntax::operands(call, term);
    if (args.size() != 1 || !args.front() || args.front()->kind == "Starred")
        return {};
    const Node* keyword = call->first("keywords");
    if (keyword && keyword->text("arg") != "input")
        return {};
    const bool explicit_forward = term.attributes.contains("explicit");
    const Node* receiver = call->child("func");
    if (explicit_forward)
        receiver = receiver->child("value");
    if (!receiver)
        return {};
    return Container{
        &use,
        syntax::expression(ctx, receiver),
        syntax::expression(ctx, args.front()),
        {},
        call,
        args.front(),
        keyword != nullptr,
        explicit_forward
    };
}

bool
read_after(const Node& node, SourceSpan loop, std::string_view variable) {
    if (node.location.known() && node.location.end <= loop.end)
        return false;
    // Consecutive stacks often reuse the same induction variable. A load
    // in the second loop body observes that loop's binding, not the first.
    if (node.kind == "For" && node.location.begin >= loop.end) {
        const Node* target = node.child("target");
        if (target->text("id") == variable
            || std::ranges::any_of(target->children("elts"), [&](const Node* item) {
                   return item->text("id") == variable;
               }))
            return read_after(*node.child("iter"), loop, variable);
    }
    if (node.kind == "Name"
        && node.text("id") == variable
        && node.child("ctx")
        && node.child("ctx")->kind == "Load")
        return true;
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child && read_after(*child, loop, variable))
                return true;
    return false;
}

std::optional<Container>
loop(
    const Context& ctx,
    const Function& fn,
    const semantics::Definitions& terms,
    const tm::Stack& use,
    const Term& term
) {
    const Node* statement = ctx.node(term.location, "For");
    if (!statement || statement->children("body").size() != 1 || statement->child("orelse"))
        return {};
    const Node* binding = statement->child("target");
    const Node* iterator = statement->child("iter");
    const Node* function = ctx.node(fn.location, "FunctionDef");
    if (!function)
        return {};
    std::string_view ordinal;
    if (binding->kind == "Tuple"
        && binding->children("elts").size() == 2
        && iterator->kind == "Call"
        && iterator->child("func")->dotted() == "enumerate"
        && iterator->children("args").size() == 1
        && !iterator->child("keywords")) {
        const auto names = binding->children("elts");
        ordinal = names[0]->text("id");
        if (names[0]->kind != "Name" || read_after(*function, term.location, ordinal))
            return {};
        binding = names[1];
        iterator = iterator->child("args");
    }
    if (binding->kind != "Name" || read_after(*function, term.location, binding->text("id")))
        return {};
    const Node* assign = statement->child("body");
    const Node* state = syntax::assigned(assign);
    const Node* call = assign->child("value");
    if (!state
        || state->kind != "Name"
        || !call
        || call->kind != "Call"
        || terms.at(use.invoke)->location != call->location
        || call->child("func")->dotted() != binding->dotted())
        return {};
    const auto args = call->children("args");
    if (args.empty()
        || args.front()->dotted() != state->dotted()
        || state->text("id") == ordinal
        || state->dotted() == binding->dotted())
        return {};

    // Hoist only invariant arguments, e.g. precomputed rotary frequencies.
    // Data-dependent masks or writes need their own control/dataflow region.
    const auto invariant = [&](const Node* operand) {
        return operand->kind == "Constant"
               || (operand->kind == "Name"
                   && operand->text("id") != ordinal
                   && operand->dotted() != state->dotted()
                   && operand->dotted() != binding->dotted());
    };
    std::string extra;
    if (args.size() > 1 || call->child("keywords")) {
        extra = ", (";
        for (const Node* arg : args.subspan(1)) {
            if (!invariant(arg))
                return {};
            extra += syntax::expression(ctx, arg) + ",";
        }
        extra += "), {";
        for (const Node* kw : call->children("keywords")) {
            if (kw->text("arg").empty() || !invariant(kw->child("value")))
                return {};
            extra += "'"
                     + std::string(kw->text("arg"))
                     + "': "
                     + syntax::expression(ctx, kw->child("value"))
                     + ",";
        }
        extra += "}";
    }

    return Container{
        &use,
        syntax::expression(ctx, iterator),
        state->dotted(),
        std::move(extra),
        statement
    };
}

const Node*
statement(const Context& ctx, const Container& container) {
    if (!container.use->direct())
        return container.site;
    const Node* parent = ctx.parent(container.site);
    if (!parent || parent->child("value") != container.site)
        return nullptr;
    if (parent->kind == "Return")
        return parent;
    const Node* target = syntax::assigned(parent);
    return target && target->kind == "Name" ? parent : nullptr;
}

std::string
destination(const Container& container, const Node& statement) {
    if (!container.use->direct())
        return container.state;
    const Node* target = syntax::assigned(&statement);
    return target ? target->dotted() : std::string{};
}

// SSA identity proves the flow. Lexical adjacency and a single live-out
// make replacing the interval one source edit, including loop statements.
bool
adjacent(const Context& ctx, const Function& fn, const Container& first, const Container& second) {
    if (first.use->direct() && second.use->direct() && second.operand == first.site)
        return true;
    const Node* left = statement(ctx, first);
    const Node* right = statement(ctx, second);
    if (!left || !right || ctx.parent(left) != ctx.parent(right))
        return false;
    const std::string target = destination(first, *left);
    if (target.empty() || target != second.state)
        return false;
    const Node* body = ctx.node(fn.location, "FunctionDef");
    if (!body
        || (destination(second, *right) != target && read_after(*body, right->location, target)))
        return false;
    for (const auto& field : ctx.parent(left)->fields) {
        const auto siblings = field.children();
        const auto it = std::ranges::find(siblings, left);
        if (it != siblings.end())
            return it + 1 != siblings.end() && it[1] == right;
    }
    return false;
}

std::optional<tm::Region>
chain(const Context& ctx, const Function& fn, const tm::Cut& cut) {
    const auto& terms = ctx.definitions(fn);
    std::vector<Container> stages;
    for (const tm::Stack& stack : cut.stacks) {
        const Term& term = *terms.at(stack.site);
        auto container =
            stack.direct() ? direct(ctx, stack, term) : loop(ctx, fn, terms, stack, term);
        if (!container || (!stages.empty() && !adjacent(ctx, fn, stages.back(), *container)))
            return {};
        stages.push_back(std::move(*container));
    }
    const Container& first = stages.front();
    const Container& last = stages.back();
    SourceSpan span = last.site->location;
    std::string start = last.use->direct() ? "" : last.state + " = ";
    std::string groups;
    tm::Region region;
    for (const Container& container : stages) {
        groups += "("
                  + container.receiver
                  + ", "
                  + std::to_string(container.use->depth)
                  + ", "
                  + (container.explicit_forward ? "'forward'"
                     : container.use->direct()  ? "'call'"
                                                : "'loop'")
                  + (container.keyword ? ", True" : ", False")
                  + (container.extra.empty() ? ", (), {}" : container.extra)
                  + "), ";
        // A nested expression already lies inside the last call's source
        // range. Joining neighboring statements also replaces their bindings.
        if (const Node* item = statement(ctx, container);
            item && item->location.end <= span.begin) {
            const Node& tail = *statement(ctx, last);
            span = {span.file, item->location.begin, tail.location.end};
            start = tail.kind == "Return" ? "return " : destination(last, tail) + " = ";
        }
    }
    region.anchor = span;
    start += ctx.prefix(span.file)
             + "run("
             + fn.parameters.front()
             + ", ("
             + groups
             + "), "
             + first.state
             + ", (";
    region.render = [span, start](const tm::Schedule& schedule, Alternative& alt) {
        std::string call = start;
        for (const auto [begin, stop] : schedule.segments) {
            if (begin != schedule.segments.front().begin)
                call += " ";
            call += "(" + std::to_string(begin) + ", " + std::to_string(stop) + "),";
        }
        alt.edits.push_back({span, call + "))"});
        return true;
    };
    return region;
}

std::optional<Family>
family(const Context& ctx, const tm::Cut& cut) {
    const Function* fn = ctx.function(cut.symbol);
    if (!fn || fn->owner.empty() || fn->parameters.empty())
        return {};
    const auto region =
        cut.stacks.empty() ? tm::explicit_region(ctx, *fn, cut) : chain(ctx, *fn, cut);
    if (!region)
        return {};
    Family result{
        "activation_checkpoint",
        cut.symbol,
        region->anchor,
        {},
        cut.alternatives.front().cost,
        cut.origins
    };
    const auto calls = ctx.invocations(cut.symbol);
    for (std::size_t j = 0; j < cut.visits.size(); ++j)
        result.activation_uses.push_back({calls[j].edge, {cut.visits[j].front()}});
    const std::size_t file = region->anchor.file;
    const Helper base = helper(ctx, file, "activation", runtime);
    const Helper kind = cut.stacks.empty()
                            ? helper(ctx, file, "activation.explicit", explicit_runtime)
                            : helper(ctx, file, "activation.container", container_runtime);
    for (std::size_t i = 1; i < cut.alternatives.size(); ++i) {
        const tm::Schedule& schedule = cut.alternatives[i];
        Alternative alt{"checkpoint"};
        // Checkpointing has no structural speedup. It wins on storage or
        // a measured end-to-end speedup, never on a missing time estimate.
        alt.gain = 0.;
        for (const auto [begin, end] : schedule.segments)
            alt.name += "_" + std::to_string(begin) + "_" + std::to_string(end);
        alt.cost = schedule.cost;
        alt.checkpoints = schedule.segments;
        alt.helpers = {base, kind};
        alt.reason =
            "Non-reentrant replay; saved_activations="
            + std::to_string(static_cast<std::size_t>(schedule.retained_bytes))
            + " bytes after forward (original "
            + std::to_string(static_cast<std::size_t>(*result.original->saved_activation_bytes))
            + ")";
        if (!region->render(schedule, alt))
            continue;
        for (std::size_t j = 0; j < cut.visits.size(); ++j)
            result.activation_uses[j].costs.push_back(cut.visits[j][i]);
        result.alternatives.push_back(std::move(alt));
    }
    if (result.alternatives.empty())
        return {};
    return result;
}

} // namespace

Families
train_memory(const Context& ctx) {
    const auto& cuts = ctx.plans().training;
    if (cuts.empty())
        return {};
    Families result;
    // A valid parent schedule may not lift to one Python region (e.g. a
    // loop with an additional statement). Its child remains schedulable.
    tm::Coverage coverage(ctx.linked);
    for (auto it = cuts.rbegin(); it != cuts.rend(); ++it) {
        if (coverage.contains(*it))
            continue;
        if (auto offer = family(ctx, *it)) {
            coverage.claim(*it);
            result.push_back(std::move(*offer));
        }
    }
    std::ranges::reverse(result);
    return result;
}

} // namespace proofline::transformation::deploy
