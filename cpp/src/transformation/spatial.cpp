#include "proofline/transformation/spatial.hpp"
#include "proofline/semantics/selection.hpp"
#include "source_syntax.hpp"
#include "source_text.hpp"

#include <algorithm>
#include <set>

namespace proofline::transformation::deploy {
namespace {
using semantics::Function;
using strips::Cut;
using strips::Size;

constexpr std::string_view runtime =
    R"PY(def @P@spatial(owner, apply, x, convolutions, batch, rows):
    # A submodule hook may read or replace the entire feature map.
    if owner.training or @P@torch.is_grad_enabled() or x.ndim not in (3, 4):
        return apply(owner, x)
    registry = @P@torch.nn.modules.module
    if registry._global_forward_hooks or registry._global_forward_pre_hooks:
        return apply(owner, x)
    for layer in owner.modules():
        if (layer.training or layer._forward_hooks or layer._forward_pre_hooks
                or 'forward' in vars(layer)):
            return apply(owner, x)
        if isinstance(layer, @P@torch.nn.BatchNorm2d) and layer.running_mean is None:
            return apply(owner, x)

    count = x.shape[0] if x.ndim == 4 else 1
    height = x.size(-2)
    if not count or not height:
        return apply(owner, x)
    # Derive the row lattice from the live modules, including constructor
    # arguments that differ from the workload used for choosing a tile.
    jump = 1
    left = right = bottom = 0
    if rows:
        def vertical(value):
            if isinstance(value, (tuple, list)):
                return value[0]
            return value
        for layer in convolutions():
            if type(layer) is tuple:
                weight, stride, pad, dilation = layer
                if weight.ndim != 4:
                    return apply(owner, x)
                reach = (weight.shape[2] - 1) * vertical(dilation)
                step = vertical(stride)
                mode = 'zeros'
            else:
                if type(layer) is not @P@torch.nn.Conv2d or layer.padding_mode == 'circular':
                    return apply(owner, x)
                reach = (layer.kernel_size[0] - 1) * layer.dilation[0]
                step, pad, mode = layer.stride[0], layer.padding, layer.padding_mode
            if pad == 'same':
                before, after = reach // 2, reach - reach // 2
            elif pad == 'valid':
                before = after = 0
            else:
                before = after = vertical(pad)
            if before > reach or (mode == 'reflect' and before * 2 > reach):
                return apply(owner, x)
            # At the lower physical edge, reflect can map the extra
            # sample of an even same-padded kernel one more row up.
            left += (max(before, after) if mode == 'reflect' else before) * jump
            right += (reach - before) * jump
            bottom += after * jump
            jump *= step
    padding = bottom - right
    # A batch-only cut treats an entire output as one indivisible row.
    output_rows = (height + padding - 1) // jump + 1 if rows else 1
    if output_rows <= 0 or (count <= batch and (not rows or rows >= output_rows)):
        return apply(owner, x)
    margin = (left + jump - 1) // jump
    step = rows or output_rows
    result = None
    for start in range(0, count, batch):
        slab = x[start:start + batch] if x.ndim == 4 else x
        for first in range(0, output_rows, step):
            last = min(first + step, output_rows)
            lo = max(0, first - margin) * jump
            hi = min(height, (last - 1) * jump + right + 1) if rows else height
            part = apply(owner, slab[..., lo:hi, :])
            if result is None:
                # A terminal PixelShuffle scales the crop as well as the
                # output. Allocate once in the actual (possibly AMP) dtype.
                local = (hi - lo + padding - 1) // jump + 1 if rows else 1
                scale = part.size(-2) // local
                shape = list(part.shape)
                shape[-2] = output_rows * scale
                if x.ndim == 4:
                    shape[0] = count
                if x.ndim == 4 and part.is_contiguous(memory_format=@P@torch.channels_last) and part.stride(1) == 1:
                    result = @P@torch.empty(shape, dtype=part.dtype, device=part.device,
                                            memory_format=@P@torch.channels_last)
                else:
                    result = part.new_empty(shape)
            offset = (first - lo // jump) * scale
            target = result[start:start + batch] if x.ndim == 4 else result
            target[..., first * scale:last * scale, :].copy_(
                part[..., offset:offset + (last - first) * scale, :])
            del part
    return result
)PY";

using Names = std::set<std::string, std::less<>>;

// The only edited coordinates are operand uses and private assignments of
// the already planned SSA cut. A local alias is passed as read, not rebuilt
// by running its defining expression on every strip.
void
external_reads(const Node& expr, const Node* input, const Names& bound, Names& free) {
    if (&expr == input)
        return;
    if (expr.kind == "Name"
        && expr.child("ctx")->kind == "Load"
        && !bound.contains(expr.text("id")))
        free.emplace(expr.text("id"));
    for (const auto& field : expr.fields)
        for (const Node* child : field.children())
            if (child)
                external_reads(*child, input, bound, free);
}

struct Fragment {
    const Node* expression;
    const Node* assignment{};
};

// Several physical steps can belong to one Python expression. A fragment
// boundary is required only when the producer had a private local binding.
std::vector<Fragment>
fragments(const Context& ctx, const Function& fn, const Cut& cut) {
    std::vector<Fragment> result;
    for (const Id id : cut.origins) {
        const auto* term = semantics::selection::find(fn, id);
        if (!term)
            return {};
        const Node* expression = ctx.node(term->location);
        if (!expression)
            return {};
        if (result.empty()) {
            result.push_back({expression});
            continue;
        }
        auto& current = result.back();
        if (syntax::contains(expression->location, current.expression->location)) {
            current.expression = expression;
            continue;
        }
        const Node* stmt = ctx.parent(current.expression);
        const Node* target = syntax::assigned(stmt);
        if (!target
            || target->kind != "Name"
            || stmt->child("value") != current.expression
            || target->text("id") != syntax::local_operand(ctx, *term, semantics::data_slot(*term)))
            return {};
        current.assignment = stmt;
        result.push_back({expression});
    }
    if (result.size() > 1) {
        const Node* scope = ctx.parent(result.front().assignment);
        if (!scope)
            return {};
        // Move only adjacent statements; closing over an intervening host
        // write would change which value a captured Python name denotes.
        const auto body = scope->children("body");
        auto cursor = std::ranges::find(body, result.front().assignment);
        for (const Fragment& part : result) {
            if (cursor == body.end()
                || (part.assignment
                        ? part.assignment != *cursor
                        : !syntax::contains((*cursor)->location, part.expression->location)))
                return {};
            ++cursor;
        }
    }
    return result;
}

// Live call arguments, unlike a particular workload's numeric prices, can
// change when the same published class is instantiated with new settings.
// For an inlined footprint, rebase reads of the callee's module on the
// actual receiver. Locals outside that callee's scope remain unliftable.
std::string
argument(
    const Context& ctx,
    const strips::Functional& site,
    const std::string& owner,
    const semantics::Term& call,
    std::string_view role,
    std::string_view fallback
) {
    const auto slot = semantics::option_slot(call, role);
    if (!slot)
        return std::string(fallback);
    const Node* value = syntax::operand(ctx, call, *slot);
    if (!value)
        return {};
    if (site.receiver.empty())
        return syntax::expression(ctx, value);
    const auto* fn = ctx.function(site.symbol);
    if (!fn || fn->parameters.empty())
        return {};
    std::vector<TextEdit> redirects;
    std::vector<const Node*> work{value};
    while (!work.empty()) {
        const Node* current = work.back();
        work.pop_back();
        if (current->kind == "Name") {
            if (current->text("id") != fn->parameters.front())
                return {};
            redirects.push_back({current->location, owner + "." + site.receiver});
        }
        for (const auto& field : current->fields)
            for (const auto* child : field.children())
                if (child)
                    work.push_back(child);
    }
    return syntax::splice(ctx, value->location, std::move(redirects));
}

std::string
convolutions(const Context& ctx, const std::string& owner, const Cut& cut) {
    std::string result;
    for (const auto& site : cut.convolutions) {
        if (site.member.starts_with("__") || site.member.contains("[*]"))
            return {};
        if (const auto& source = site.functional) {
            const auto* fn = ctx.function(source->symbol);
            if (!fn)
                return {};
            const auto* call = semantics::selection::find(*fn, source->site);
            if (!call)
                return {};
            const auto parameter = [&](std::string_view role, std::string_view fallback) {
                return argument(ctx, *source, owner, *call, role, fallback);
            };
            const std::string weight = parameter("weight", "");
            const std::string stride = parameter("stride", "1");
            const std::string padding = parameter("padding", "0");
            const std::string dilation = parameter("dilation", "1");
            if (weight.empty() || stride.empty() || padding.empty() || dilation.empty())
                return {};
            result += "(" + weight + ", " + stride + ", " + padding + ", " + dilation + "), ";
        } else {
            if (site.member.empty())
                return {};
            result += owner + "." + site.member + ", ";
        }
    }
    return result;
}

std::optional<Family>
realize(const Context& ctx, const Function& fn, const Cut& cut) {
    const auto parts = fragments(ctx, fn, cut);
    if (parts.empty() || fn.parameters.empty())
        return {};
    const auto* first = semantics::selection::find(fn, cut.origins.front());
    const Node* input = syntax::operand(ctx, *first, semantics::data_slot(*first));
    if (!input)
        return {};
    const auto& owner = fn.parameters.front();
    const auto layers = convolutions(ctx, owner, cut);
    if (layers.empty())
        return {};
    const auto& output = parts.back().expression->location;
    SourceSpan span = output;
    if (parts.size() > 1)
        span.begin = parts.front().assignment->location.begin;
    const std::string prefix = ctx.prefix(span.file);
    const std::string key = "spatial_body_" + std::to_string(span.begin);
    const std::string argument = prefix + "image";
    std::string apply = prefix + key;

    Names external, bound{owner};
    std::string contents;
    std::vector<TextEdit> edits;
    for (const Fragment& part : parts) {
        const auto& expr = *part.expression;
        external_reads(expr, input, bound, external);
        const auto value = &part == &parts.front()
                               ? syntax::splice(ctx, expr.location, {{input->location, argument}})
                               : std::string(ctx.text(expr.location));
        if (value.empty())
            return {};
        if (part.assignment) {
            const std::string local(syntax::assigned(part.assignment)->text("id"));
            bound.insert(local);
            contents += "    " + local + " = " + value + "\n";
            edits.push_back(syntax::remove(ctx, *part.assignment));
        } else {
            contents += "    return " + value + "\n";
        }
    }
    std::string parameters = owner + ", " + argument;
    for (const auto& capture : external)
        parameters += ", " + capture;
    const std::string body = "def " + apply + "(" + parameters + "):\n" + contents;
    if (!external.empty())
        apply = "(lambda " + owner + ", " + argument + ": " + apply + "(" + parameters + "))";
    std::string code = syntax::prefixed(runtime, prefix);
    const std::string call = prefix
                             + "spatial("
                             + owner
                             + ", "
                             + apply
                             + ", "
                             + syntax::expression(ctx, input)
                             + ", lambda: ("
                             + layers
                             + "), ";
    const auto& prices = cut.prices;
    const auto explanation = "convolution row stride="
                             + std::to_string(prices.stride)
                             + ", halo="
                             + std::to_string(prices.before)
                             + "/"
                             + std::to_string(prices.after);
    Family family{"spatial_tile", fn.symbol, span, {}, prices.original, cut.origins};
    for (const strips::Tile& tile : prices.options) {
        const auto batch = std::to_string(tile.batch), rows = std::to_string(tile.rows);
        Alternative alt{tile.rows ? "strips_" + batch + "x" + rows : "batch_" + batch};
        alt.cost = tile.cost;
        alt.reason = tile.rows ? explanation + "; crop disjoint rows from overlapping strips"
                               : "batch partition; full spatial extent";
        alt.gain = 0.;
        alt.edits = edits;
        alt.edits.push_back({output, call + batch + ", " + rows + ")"});
        alt.helpers = {{span.file, "spatial", code}, {span.file, key, body}};
        family.alternatives.push_back(std::move(alt));
    }
    return family;
}

} // namespace

Families
spatial(const Context& context) {
    const auto& cuts = context.plans().spatial;
    Families result;
    Names covered;
    // Callee-first analysis is projected in reverse: placing a whole parent
    // cut keeps its child calls inside that edit, rather than tiling twice.
    for (auto it = cuts.rbegin(); it != cuts.rend(); ++it) {
        if (covered.contains(it->symbol))
            continue;
        const auto* fn = context.function(it->symbol);
        if (!fn || fn->owner.empty())
            continue;
        if (auto family = realize(context, *fn, *it)) {
            covered.insert(it->callees.begin(), it->callees.end());
            result.push_back(std::move(*family));
        }
    }
    return result;
}

} // namespace proofline::transformation::deploy
