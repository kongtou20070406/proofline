#include "demand_rows.hpp"
#include "source_syntax.hpp"
#include "source_text.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {
using semantics::Function;
using semantics::Term;
using Size = std::size_t;

// A Python list of panel outputs followed by cat keeps all the outputs
// and a second copy alive. Install each panel in its final location, then
// release it before the next projection begins.
constexpr std::string_view runtime = R"PY(def @P@rows(owner, apply, x, rows, ranks):
    # A positive-axis softmax can change from feature to row reduction
    # if an extra batch dimension moves the penultimate axis.
    if ((owner is not None and owner.training) or @P@torch.is_grad_enabled() or x.ndim not in ranks
            or x.size(-2) <= rows):
        return apply(x)
    registry = @P@torch.nn.modules.module
    if (registry._global_forward_hooks or registry._global_forward_pre_hooks
            or any(m.training or m._forward_hooks or m._forward_pre_hooks
                   or 'forward' in vars(m) for m in (() if owner is None else owner.modules()))):
        return apply(x)
    result = None
    length = x.size(-2)
    for start in range(0, length, rows):
        width = min(rows, length - start)
        panel = apply(x.narrow(-2, start, width))
        if result is None:
            result = panel.new_empty((*panel.shape[:-2], length, panel.size(-1)))
        result.narrow(-2, start, width).copy_(panel)
        del panel
    return result
)PY";

std::string
helper(const std::string& prefix) {
    return syntax::prefixed(runtime, prefix);
}

std::string
render(
    const Context& ctx,
    const Function& fn,
    SourceSpan span,
    Size rows,
    const std::string& ranks
) {
    const std::string prefix = ctx.prefix(span.file);
    const std::string& input = fn.parameters.back();
    const std::string invoke =
        prefix + "rows(" + (fn.owner.empty() ? "None" : fn.parameters[0]) + ", ";
    const std::string suffix = ", " + input + ", " + std::to_string(rows) + ", " + ranks + ")";
    const auto* stmt = ctx.node(span, "Return");
    if (stmt)
        return "return "
               + invoke
               + "lambda "
               + input
               + ": ("
               + std::string(ctx.text(stmt->child("value")->location))
               + ")"
               + suffix;
    const std::string indent = ctx.indent(span);
    const std::string pad = indent.ends_with('\t') ? "\t" : "    ";
    std::string text = "def " + prefix + "panel(" + input + "):\n" + indent + pad;
    for (const char c : ctx.text(span)) {
        text += c;
        if (c == '\n')
            text += pad;
    }
    return text + "\n" + indent + "return " + invoke + prefix + "panel" + suffix;
}

std::optional<Family>
offer(const Context& ctx, const Function& fn, const tail::Stream& stream) {
    const auto* def = ctx.node(fn.location, "FunctionDef");
    if (!def)
        return {};
    auto body = def->children("body");
    if (!body.empty()
        && body.front()->kind == "Expr"
        && body.front()->child("value")->kind == "Constant")
        body = body.subspan(1);
    if (body.empty() || body.back()->kind != "Return" || !body.back()->child("value"))
        return {};
    const SourceSpan span{
        fn.location.file,
        body.front()->location.begin,
        body.back()->location.end
    };
    // The conflict anchor is the value producer, not the surrounding
    // return statement. A fused implementation of that same producer
    // retires this region's original allocation, and vice versa.
    const Term* root = tail::get(fn, stream.output);
    const SourceSpan cut =
        body.size() == 1 && root && syntax::contains(span, root->location) ? root->location : span;
    Family family{"row_stream", fn.symbol, cut, {}, stream.original, stream.origins};
    std::string supported{"("};
    for (Size rank : stream.ranks)
        supported += std::to_string(rank) + ",";
    supported += ")";
    const Helper kernel{span.file, "rows.stream", helper(ctx.prefix(span.file))};
    for (const auto& [rows, cost] : stream.alternatives) {
        Alternative alternative{"rows_" + std::to_string(rows)};
        alternative.cost = cost;
        alternative.gain = 0.;
        alternative.reason = "Stream independent feature rows directly into the returned tensor";
        alternative.helpers.push_back(kernel);
        alternative.edits.push_back({span, render(ctx, fn, span, rows, supported)});
        family.alternatives.push_back(std::move(alternative));
    }
    if (family.alternatives.empty())
        return {};
    return family;
}

} // namespace

Families
row_stream(const Context& context) {
    Families result;
    for (const auto& stream : context.plans().demand.streams)
        if (const Function* fn = context.function(stream.symbol))
            if (auto candidate = offer(context, *fn, stream))
                result.push_back(std::move(*candidate));
    return result;
}

} // namespace proofline::transformation::deploy
