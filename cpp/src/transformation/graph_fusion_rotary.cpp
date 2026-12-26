#include "graph_fusion_rotary.hpp"

#include "graph_fusion_source.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <array>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Node;
using semantics::Id;
using semantics::SourceSpan;
using semantics::Term;
namespace syntax = deploy::syntax;

struct Destination {
    SourceSpan span;
    std::string prefix;
    std::optional<SourceSpan> sibling{};
    bool list{};
};

// Both outputs have been chosen by the planner. Here we only need their
// host destinations, which need not follow the physical result order.
std::optional<Destination>
destination(
    const deploy::Context& ctx,
    const Source& source,
    const Node* first,
    const Node* second,
    BoundRegion& bound
) {
    const Node* a = ctx.parent(first);
    const Node* b = ctx.parent(second);
    if (!a || !b)
        return {};
    if (a == b && (a->kind == "Tuple" || a->kind == "List")) {
        const auto elements = a->children("elts");
        if (elements.size() == 2)
            return Destination{a->location, {}, {}, a->kind == "List"};
        const auto pos = std::ranges::find(elements, first);
        if (pos == elements.end() || pos + 1 == elements.end() || *(pos + 1) != second)
            return {};
        // The spans of individual operands omit enclosing parentheses.
        // Bind the result once, preserving the delimiters, comments and
        // unrelated elements around both uses.
        return Destination{first->location, {}, second->location};
    }
    const Node* x = syntax::assigned(a);
    const Node* y = syntax::assigned(b);
    const Node* suite = ctx.parent(a);
    if (!suite
        || suite != ctx.parent(b)
        || !x
        || !y
        || x->kind != "Name"
        || y->kind != "Name"
        || x->text("id") == y->text("id")
        || a->child("value") != first
        || b->child("value") != second)
        return {};
    for (const auto& field : suite->fields) {
        const auto siblings = field.children();
        const auto pos = std::ranges::find(siblings, a);
        if (pos == siblings.end())
            continue;
        const auto end = std::find(pos + 1, siblings.end(), b);
        if (end == siblings.end())
            return {};
        const auto assignment =
            std::string(ctx.text(x->location)) + ", " + std::string(ctx.text(y->location)) + " = ";
        if (pos + 1 == end)
            return Destination{{a->location.file, a->location.begin, b->location.end}, assignment};

        // Prefer late execution, preserving interleaved work and keeping
        // the second result's lifetime short. An early reader of the first
        // result instead requires both input sets at the first assignment.
        const SourceSpan between{a->location.file, a->location.end, b->location.begin};
        if (!source.mentions(x->text("id"), between)) {
            bound.edits.push_back(syntax::remove(ctx, *a));
            return Destination{b->location, assignment};
        }
        if (!bound.can_advance)
            return {};
        if (!source.mentions(y->text("id"), between)) {
            bound.edits.push_back(syntax::remove(ctx, *b));
            return Destination{a->location, assignment};
        }
        // An older value of y is still visible; bind the second result
        // to a private name until the original store, then relinquish it.
        const auto temp =
            ctx.prefix(a->location.file) + "pending_" + std::to_string(a->location.begin);
        bound.edits.push_back(
            {b->location, std::string(ctx.text(y->location)) + " = " + temp + "; del " + temp}
        );
        return Destination{a->location, std::string(ctx.text(x->location)) + ", " + temp + " = "};
    }
    return {};
}
} // namespace

std::optional<deploy::Family>
bind_rotary(
    const deploy::Context& ctx,
    const semantics::Function& original,
    const tensor_ir::Function& ssa,
    const Choice& choice,
    const Source& source
) {
    const auto unplaced = [&](std::string reason) -> std::optional<deploy::Family> {
        ctx.unplaced(choice, std::move(reason));
        return {};
    };
    const auto& outputs = choice.outputs;
    std::array<Id, 2> roots{ssa.computation.origin(outputs[0]), ssa.computation.origin(outputs[1])};
    const Term* real = source.definition(roots[0]);
    const Term* imag = source.definition(roots[1]);
    if (!real || !imag)
        return unplaced("The two rotary outputs belong to different lexical definitions");
    const bool reversed = real->location.begin > imag->location.begin;
    if (reversed)
        std::swap(roots[0], roots[1]);
    const Node* first = ctx.node(reversed ? imag->location : real->location);
    const Node* second = ctx.node(reversed ? real->location : imag->location);
    if (!first || !second)
        return unplaced("Both rotary results need source occurrences in this definition");

    const Candidate& candidate = choice.alternatives.front();
    const Kernel& kernel = candidate.launches.front().kernel;
    const Invocation invocation{choice.root, choice.members, kernel.inputs, {}};
    auto bound = source.bind(invocation, roots);
    if (!bound)
        return unplaced(
            "The rotary inputs and private products cannot move to one evaluation point"
        );
    auto where = destination(ctx, source, first, second, *bound);
    if (!where || !syntax::contains(original.location, where->span))
        return unplaced("The two rotary results require separate observable Python assignments");
    const auto anchor = where->span;
    auto site =
        emit_rotary_site(ctx, anchor.file, kernel, "rotary_" + std::to_string(anchor.begin));
    if (!site)
        return unplaced("The selected backend cannot bind the two-output rotary launch");
    site->span = anchor;
    site->choice_id = choice.id;
    site->reverse = reversed;
    site->reference = "(" + join(bound->references) + ")";
    site->arguments = std::move(bound->arguments);
    site->bindings = std::move(bound->bindings);
    site->captured = where->sibling.has_value() || where->list;
    // Keep an assignment outside the lexical capture of its right hand side.
    std::string expression = capture_expression(*site, site->expression(ctx));
    site->assignment = std::move(where->prefix);
    if (where->list)
        expression = "[*" + expression + "]";
    if (where->sibling) {
        const auto result = ctx.prefix(anchor.file) + "pair_" + std::to_string(anchor.begin);
        expression = "(" + result + " := " + expression + ")[0]";
        bound->edits.push_back({*where->sibling, result + "[1]"});
    }
    bound->edits.push_back({anchor, site->assignment + expression});

    deploy::Family
        family{"gpu_rotary", original.symbol, anchor, {}, choice.original, choice.members, {}};
    family.choice_ids = {choice.id};
    deploy::Alternative alternative = deploy::Alternative::realize(choice, candidate);
    alternative.name = std::string(ctx.settings.kernel_name()) + ".rotary";
    alternative.edits = std::move(bound->edits);
    alternative.reason = "Compute both complex components in one launch sharing four tensor loads";
    alternative.absorbed_calls = std::move(bound->absorbed_calls);
    alternative.devices.push_back(std::move(site));
    family.alternatives.push_back(std::move(alternative));
    return family;
}

} // namespace proofline::transformation::graph_fusion
