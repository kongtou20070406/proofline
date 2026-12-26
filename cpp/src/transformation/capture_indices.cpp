#include "capture_indices.hpp"
#include "proofline/semantics/selection.hpp"
#include "source_syntax.hpp"
#include "source_text.hpp"
#include "torch_runtime.hpp"

namespace proofline::transformation::deploy::detail {
namespace {

// CUDA graph recording cannot create a temporary index by copying a
// Python list from pageable host memory. The ordinary warm-up materializes
// each immutable index once on its data device. Retain the winning address
// in the exported module, even when two streams warm up concurrently.
// Unlike select(...).clone(), this preserves advanced indexing's layout,
// including the strides of singleton axes on non-dense input views.
constexpr std::string_view helper = R"PY(
@P@index_cache = {}

def @P@index(value, indices):
    torch = @P@torch
    if (@P@index_compiling() or type(value) is not torch.Tensor
            or not value.is_cuda or torch.is_grad_enabled()):
        return list(indices)
    cache = @P@index_cache
    key = value.device, indices
    result = cache.get(key)
    if result is None:
        result = cache.setdefault(key, torch.tensor(indices, device=value.device,
                                                    dtype=torch.long))
    return result
)PY";

std::string
index_helper(const std::string& prefix) {
    std::string code = compiler_binding("@P@index_compiling", "@P@torch") + std::string(helper);
    return syntax::prefixed(code, prefix);
}

} // namespace

bool
bind_indices(
    const Context& ctx,
    const semantics::Function& fn,
    const semantics::Term& item,
    Alternative& plan,
    std::optional<int> private_axis
) {
    const auto* subscript = ctx.node(item.location, "Subscript");
    const auto* input = subscript ? subscript->child("value") : nullptr;
    if (!input)
        return false;
    const auto span = item.location;
    if (private_axis) {
        const SourceSpan suffix{span.file, input->location.end, span.end};
        if (ctx.text(suffix).starts_with("[")) {
            const std::string axis = std::to_string(*private_axis);
            plan.edits.push_back({suffix, ".select(" + axis + ", -1).unsqueeze(" + axis + ")"});
            return true;
        }
    }

    const auto prefix = ctx.prefix(span.file);
    const bool direct = input->kind == "Name";
    // Chained equal gathers can share a starting offset. Their distinct
    // wrapper names retain both insertions when identical edits coalesce.
    const std::string name =
        direct ? std::string(input->text("id")) : prefix + "operand_" + std::to_string(span.end);
    std::vector<TextEdit> edits;
    const Node* selectors = subscript->child("slice");
    if (!selectors || item.inputs.size() != 2)
        return false;
    const auto& group = semantics::selection::definition(fn, item.inputs[1]);
    if (group.op == "tuple" && selectors->kind != "Tuple")
        return false;
    for (const auto& index : semantics::selection::literal_indices(fn, item)) {
        // Bind the operand occurrence rather than changing the list's
        // declaration. An immutable named list can feed several tensors.
        const Node* occurrence = selectors;
        if (group.op == "tuple") {
            const auto children = selectors->children("elts");
            if (index.position >= children.size())
                return false;
            occurrence = children[index.position];
        }
        if (!occurrence || (occurrence->kind != "List" && occurrence->kind != "Name"))
            continue;
        const SourceSpan location = occurrence->location;
        std::string values = "(";
        for (const auto value : index.values)
            values += std::to_string(value) + ",";
        values += ")";
        edits.push_back({location, prefix + "index(" + name + ", " + values + ")"});
    }
    if (edits.empty())
        return false;
    if (direct) {
        plan.edits.insert(plan.edits.end(), edits.begin(), edits.end());
    } else {
        // Wrap the existing producer instead of copying it. A selected
        // row-demand or device edit inside it still addresses its original
        // coordinates. Parentheses grouping the producer stay in place.
        const auto tail = ctx.text({span.file, input->location.end, span.end});
        const auto start = tail.find_first_not_of(") \t\f\r\n");
        if (start == tail.npos || tail[start] != '[')
            return false;
        const SourceSpan suffix{span.file, input->location.end + start, span.end};
        const auto expr = syntax::splice(ctx, suffix, std::move(edits));
        if (expr.empty())
            return false;
        plan.edits.push_back(
            {{span.file, span.begin, span.begin}, "(lambda " + name + ": " + name + expr + ")("}
        );
        plan.edits.push_back({suffix, ")"});
    }
    plan.helpers.push_back({span.file, "constant_indices", index_helper(prefix)});
    return true;
}

} // namespace proofline::transformation::deploy::detail
