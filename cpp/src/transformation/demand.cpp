#include "capture_indices.hpp"
#include "demand_rows.hpp"
#include "source_syntax.hpp"

#include <algorithm>

namespace proofline::transformation::deploy {
namespace {
using semantics::Function;
using semantics::Term;
using semantics::selection::definition;
using tail::Demand;
using tail::RowForm;
using tail::Selection;

std::string
spelling(const Context& context, const Node& node) {
    return std::string(context.text(node.location));
}

std::string
builtins(const Context& context, std::size_t file, Alternative& plan) {
    const std::string name = context.prefix(file) + "builtins";
    plan.helpers.push_back({file, name, "import builtins as " + name + "\n", {}});
    return name;
}

// Keep the full-demand path's call signature verbatim, including named
// query/key/value and scale or GQA options. Let Python bind optional operands
// once on the selected path. Dropout draws still cover the full score matrix.
std::string
suffix_helper(const std::string& name, const std::string& torch) {
    return "def "
           + name
           + R"py((attend, rows, rank, /, *args, **options):
    if not rows:
        return attend(*args, **options)
    return )py"
           + name
           + R"py(_suffix(attend, rows, rank, *args, **options)

def )py"
           + name
           + R"py(_suffix(
    attend, rows, rank, query, key, value,
    attn_mask=None, dropout_p=0.0, is_causal=False, **options
):
    # A positive-axis selector e.g. [:, -1:, :] could address heads in a
    # higher-rank invocation. Leave that selector to its original consumer.
    if rank and (query.ndim != rank or key.ndim > rank or value.ndim > rank):
        return attend(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                      is_causal=is_causal, **options)
    length = query.size(-2)
    if (rows >= length or dropout_p or
            (attn_mask is not None and (is_causal or attn_mask.__class__ is not )py"
           + torch
           + R"py(.Tensor))):
        output = attend(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                        is_causal=is_causal, **options)
        return output[..., -rows:, :]
    if is_causal:
        # PyTorch's original causal mask is upper-left aligned. The first
        # retained query has absolute index length - rows, even for L != S.
        offset = length - rows
        columns = key.size(-2)
        if offset + 1 < columns:
            attn_mask = query.new_ones((rows, columns), dtype=)py"
           + torch
           + R"py(.bool).tril_(offset)
    elif attn_mask is not None and attn_mask.ndim >= 2:
        attn_mask = attn_mask[..., -rows:, :]
    return attend(query[..., -rows:, :], key, value, attn_mask=attn_mask, is_causal=False, **options)
)py";
}

// An SSA argument can outlive its lexical name. The semantic predicate is
// unchanged by a rebind, but this particular spelling no longer denotes it.
bool
rebound(const Node* node, std::string_view name, std::size_t before) {
    if (!node || node->location.begin >= before)
        return false;
    if (node->kind == "Name" && node->text("id") == name)
        return node->child("ctx")->kind != "Load";
    for (const auto& field : node->fields)
        for (const auto* child : field.children())
            if (rebound(child, name, before))
                return true;
    return false;
}

std::string
condition(
    const Context& context,
    const Function& fn,
    const tail::Frontier& boundary,
    const Selection& rows,
    Alternative& plan
) {
    std::string active = fn.owner.empty() || fn.terms.front().attributes.contains("static")
                             ? "True"
                             : "not " + fn.parameters.front() + ".training";
    if (boundary.predicates.empty() && !rows.dynamic())
        return active;
    const Node* declaration = context.node(fn.location, "FunctionDef");
    const auto before = definition(fn, boundary.producer).location.begin;
    for (const auto& predicate : boundary.predicates) {
        const auto& input = definition(fn, predicate.value);
        const std::string& name = input.attributes.at("name");
        if (input.op == "argument" && rebound(declaration, name, before))
            return {};
        active += " and ";
        if (predicate.literal) {
            active += name
                      + (predicate.inverted ? " is not " : " is ")
                      + definition(fn, *predicate.literal).attributes.at("value");
        } else {
            if (predicate.inverted)
                active += "not ";
            active += input.op == "member" ? input.receiver + "." + name : name;
        }
    }
    if (rows.dynamic()) {
        // In Python -0: is the full range. A negative count is a positive
        // start, so the resulting slice would not be idempotent.
        const std::string name(rows.range.parameter);
        if (rebound(declaration, name, before))
            return {};
        const auto mod = builtins(context, definition(fn, boundary.producer).location.file, plan);
        active += " and " + mod + ".type(" + name + ") is " + mod + ".int and " + name + " > 0";
    }
    return active;
}

// Synthesize the index from the dataflow fact. A user may have introduced
// the lexical name for a constant *after* the new producer-side occurrence.
std::string
push(const Selection& rows, const std::string& base, std::size_t input_rank) {
    const bool relative = rows.axis < 0 || (rows.rank && input_rank && input_rank < rows.rank);
    const auto axis = relative ? "-2" : std::to_string(rows.axis);
    if (rows.form == RowForm::Slice) {
        const auto bound = [](std::optional<std::int64_t> value) {
            return value ? std::to_string(*value) : std::string{};
        };
        std::string index = relative ? "..., " : "";
        if (!relative)
            for (int i = 0; i < rows.axis; ++i)
                index += ":, ";
        index += rows.dynamic() ? "-" + std::string(rows.range.parameter) : bound(rows.range.start);
        index += ":" + bound(rows.range.stop);
        if (rows.range.step != 1)
            index += ":" + std::to_string(rows.range.step);
        return base + "[" + index + ", :]";
    }
    const auto offset = std::to_string(*rows.offset);
    if (rows.form == RowForm::Narrow)
        return base
               + ".narrow("
               + axis
               + ", "
               + offset
               + ", "
               + std::to_string(*rows.range.count)
               + ")";
    return base + ".select(" + axis + ", " + offset + ").unsqueeze(" + axis + ")";
}

// A suffix applied to itself is idempotent. An interior slice consumes its
// already-selected rows when active, retaining the original index otherwise.
bool
finish(
    const Context& context,
    const Term& item,
    const Selection& rows,
    const std::string& active,
    Alternative& plan
) {
    if (rows.suffix || rows.dynamic())
        return true;
    if (item.op == "slice") {
        // Tensor slice calls (including ATen) have separate bounds rather
        // than a syntax-level Slice node. Retain all data argument uses.
        for (const std::string_view key : {"start", "end", "step"}) {
            const auto slot = semantics::option_slot(item, key);
            if (!slot)
                continue;
            const Node* bound = syntax::operand(context, item, *slot);
            if (!bound)
                return false;
            std::string replacement = key == "step" ? "1" : "None";
            if (active != "True")
                replacement = "("
                              + replacement
                              + " if "
                              + active
                              + " else "
                              + spelling(context, *bound)
                              + ")";
            plan.edits.push_back({bound->location, std::move(replacement)});
        }
        return true;
    }
    const Node* component = nullptr;
    if (item.op == "getitem") {
        const Node* sub = context.node(item.location, "Subscript");
        if (!sub)
            return false;
        component = sub->child("slice");
        if (component->kind == "Tuple") {
            const auto axes = component->children("elts");
            if (rows.component >= axes.size())
                return false;
            component = axes[rows.component];
        }
    } else {
        component = syntax::operand(context, item, rows.component);
    }
    if (!component)
        return false;
    std::string selection;
    if (rows.form == RowForm::Slice) {
        if (component->kind != "Slice")
            return false;
        const auto bound = [&](std::string_view key) {
            const Node* node = component->child(key);
            return !node || active == "True"
                       ? std::string{}
                       : "(None if " + active + " else " + spelling(context, *node) + ")";
        };
        selection = bound("lower") + ":" + bound("upper");
        if (component->child("step"))
            selection += ":" + bound("step");
    } else {
        selection = active == "True"
                        ? "0"
                        : "(0 if " + active + " else " + spelling(context, *component) + ")";
    }
    plan.edits.push_back({component->location, std::move(selection)});
    return true;
}

// Inspect a computed argument at the same occurrence where it would
// otherwise be used. The rank check must evaluate first so either arm
// observes that single evaluation, even on a training or fallback path.
std::string
rank_condition(
    const std::string& active,
    std::size_t rank,
    const Node& operand,
    const std::string& name,
    std::string& value
) {
    std::string subject = value;
    if (operand.kind != "Name") {
        subject = "(" + name + " := " + value + ")";
        value = name;
    }
    const auto test = subject + ".ndim == " + std::to_string(rank);
    return active == "True" ? test : test + " and " + active;
}

bool
pushdown(
    const Context& context,
    const Function& fn,
    const Term& item,
    const Demand& demand,
    Alternative& plan
) {
    const Selection& rows = demand.rows;
    const Term& producer = definition(fn, demand.pushdown->producer);
    const auto slot = tail::data_slot(producer);
    const Node* frontier = syntax::operand(context, producer, slot);
    if (!frontier)
        return false;
    std::string active = condition(context, fn, *demand.pushdown, rows, plan);
    if (active.empty())
        return false;
    const auto rank = demand.pushdown->input_rank;
    std::string source = syntax::expression(context, frontier);
    if (rows.rank_sensitive) {
        const auto argument =
            context.prefix(item.location.file) + "row_input_" + std::to_string(item.id);
        active = rank_condition(active, rank, *frontier, argument, source);
    }
    std::string replacement = push(rows, source, rank);
    // The input name can denote a different object at the consumer.
    // An interior slice needs the producer's decision exactly once.
    std::string consumed = active;
    if (!rows.suffix && !rows.dynamic() && active != "True") {
        consumed = context.prefix(item.location.file) + "selected_" + std::to_string(item.id);
        active = "(" + consumed + " := " + active + ")";
    }
    if (active != "True")
        replacement = "(" + replacement + " if " + active + " else " + source + ")";
    plan.edits.push_back({frontier->location, std::move(replacement)});
    return finish(context, item, rows, consumed, plan);
}

class Projection {
public:
    Projection(const Context& context, Alternative& plan)
        : context_(context),
          plan_(plan) {}

    bool
    render(const Function& root, const Demand& demand) {
        const std::string active = condition(context_, root, *demand.attention, demand.rows, plan_);
        if (active.empty())
            return false;
        const std::string suffix = demand.rows.dynamic() ? std::string(demand.rows.range.parameter)
                                                         : std::to_string(demand.rows.suffix);
        for (const auto& [name, flow] : demand.propagation) {
            function_ = context_.function(name);
            if (!function_)
                return false;
            const auto& fn = *function_;
            if (name == root.symbol)
                count_ = active == "True" ? suffix : "(" + suffix + " if " + active + " else 0)";
            else {
                const auto* declaration = context_.node(fn.location, "FunctionDef");
                count_ = context_.prefix(fn.location.file) + "rows";
                if (!declaration || !syntax::keyword(context_, *declaration, count_, "0", plan_))
                    return false;
            }
            for (const auto& action : flow.actions)
                if (!std::visit([&](const auto& edit) { return write(edit); }, action))
                    return false;
        }
        return true;
    }

private:
    const Context& context_;
    Alternative& plan_;
    std::string count_;
    const Function* function_{};

    bool
    write(const tail::Forward& edge) {
        const Term& invoke = definition(*function_, edge.call);
        const auto* call = context_.node(invoke.location, "Call");
        const auto* target = context_.function(edge.target);
        if (!call || !target)
            return false;
        std::string count = count_;
        if (edge.loop) {
            const auto* loop = context_.node(definition(*function_, *edge.loop).location, "For");
            if (!loop)
                return false;
            const auto& iter = *loop->child("iter");
            const auto& var = *loop->child("target");
            if (var.kind != "Name"
                || var.text("id") != tail::attribute(invoke, "binding")
                || iter.dotted().empty())
                return false;
            const auto index = context_.prefix(loop->location.file) + "position";
            const auto builtin = builtins(context_, loop->location.file, plan_);
            count = "("
                    + count
                    + " if "
                    + index
                    + " + 1 == "
                    + builtin
                    + ".len("
                    + spelling(context_, iter)
                    + ") else 0)";
            plan_.edits.push_back({var.location, index + ", " + spelling(context_, var)});
            plan_.edits.push_back(
                {iter.location, builtin + ".enumerate(" + spelling(context_, iter) + ")"}
            );
        }
        const auto parameter = context_.prefix(target->location.file) + "rows";
        return syntax::keyword(context_, *call, parameter, count, plan_);
    }

    bool
    write(const tail::Residual& residual) {
        const auto* edge =
            syntax::operand(context_, definition(*function_, residual.consumer), residual.operand);
        if (!edge)
            return false;
        std::string value = syntax::expression(context_, edge);
        std::string active = count_;
        if (residual.rank) {
            const auto name = context_.prefix(edge->location.file)
                              + "row_input_"
                              + std::to_string(residual.consumer);
            active = rank_condition(count_, residual.rank, *edge, name, value);
        }
        plan_.edits.push_back(
            {edge->location,
             "(" + value + "[..., -" + count_ + ":, :] if " + active + " else " + value + ")"}
        );
        return true;
    }

    bool
    write(const tail::Crop& crop) {
        // A phi may reference a value evaluated before the branch. Only
        // edit the occurrence owned by its alternative arm.
        const Node* node = context_.node(definition(*function_, crop.other).location);
        if (!syntax::contains(
                definition(*function_, crop.join).location,
                definition(*function_, crop.other).location
            )
            || !node
            || (node->kind != "BinOp" && node->kind != "Call" && node->kind != "IfExp"))
            return false;
        const std::string other = syntax::expression(context_, node);
        std::string axes;
        if (!crop.rank)
            axes = "..., ";
        else
            for (std::size_t i = 2; i < crop.rank; ++i)
                axes += ":, ";
        const std::string suffix = other + "[" + axes + "-(" + count_ + "):, :]";
        plan_.edits.push_back(
            {node->location, "(" + suffix + " if " + count_ + " else " + other + ")"}
        );
        return true;
    }

    bool
    write(const tail::Resize& edit) {
        const Node* rows =
            syntax::operand(context_, definition(*function_, edit.reshape), edit.operand);
        if (!rows)
            return false;
        const auto file = rows->location.file;
        const auto builtin = builtins(context_, file, plan_);
        if (edit.component) {
            if (rows->kind == "Tuple" || rows->kind == "List") {
                const auto elements = rows->children("elts");
                if (*edit.component >= elements.size())
                    return false;
                rows = elements[*edit.component];
            } else {
                // A shape tuple can be shared. Change the one call operand
                // rather than the tuple's definition or its other consumers.
                const auto helper = context_.prefix(file) + "row_shape";
                const auto text = "def "
                                  + helper
                                  + "(shape, rows):\n"
                                    "    if not rows:\n        return shape\n"
                                    "    return (*shape[:-2], "
                                  + builtin
                                  + ".min(rows, shape[-2]), shape[-1])\n";
                plan_.helpers.push_back({file, helper, text, {}});
                plan_.edits.push_back(
                    {rows->location, helper + "(" + spelling(context_, *rows) + ", " + count_ + ")"}
                );
                return true;
            }
        }
        const std::string size = spelling(context_, *rows);
        plan_.edits.push_back(
            {rows->location,
             "("
                 + builtin
                 + ".min("
                 + count_
                 + ", "
                 + size
                 + ") if "
                 + count_
                 + " else "
                 + size
                 + ")"}
        );
        return true;
    }

    bool
    write(const tail::Query& query) {
        const auto& term = definition(*function_, query.call);
        const Node* call = context_.node(term.location, "Call");
        const Node* fn = call ? call->child("func") : nullptr;
        if (!fn)
            return false;
        const auto original = context_.text(term.location);
        // Keep the original argument bytes and comments and allow independent
        // edits to argument expressions. Only the call prefix changes.
        std::size_t open = fn->location.end - term.location.begin;
        while (open < original.size() && original[open] != '(') {
            if (original[open] == '#') {
                open = original.find_first_of("\r\n", open);
                if (open == original.npos)
                    return false;
            } else {
                ++open;
            }
        }
        if (open >= original.size())
            return false;
        const std::string name = context_.prefix(term.location.file) + "tail_sdpa";
        const SourceSpan prefix{
            term.location.file,
            term.location.begin,
            term.location.begin + open + 1
        };
        std::string replacement = name + "(" + std::string(original.substr(0, open)) + ", ";
        replacement.append(count_).append(", ").append(std::to_string(query.rank)).append(", ");
        plan_.edits.push_back({prefix, std::move(replacement)});
        plan_.helpers.push_back(
            {prefix.file, name, suffix_helper(name, context_.torch_alias(prefix.file)), {}}
        );
        return true;
    }
};

void
offer(
    const Context& context,
    const Function& fn,
    const Term& item,
    const Demand& demand,
    Families& families
) {
    Family family{"row_demand", fn.symbol, item.location};
    family.origins = demand.origins;
    if (demand.attention) {
        Alternative plan{"attention_tail"};
        if (Projection(context, plan).render(fn, demand)) {
            plan.gain = 10.;
            plan.reason = "Only the final attention queries and downstream rows are consumed; "
                          "retain full K/V and rotary positions";
            family.alternatives.push_back(std::move(plan));
        }
    }
    if (demand.pushdown) {
        Alternative plan{"slice_pushdown"};
        if (pushdown(context, fn, item, demand, plan)) {
            plan.gain = std::min<double>(4., family.origins.size());
            plan.reason =
                "Transport the requested row slice to the input of the row-local producer chain";
            family.alternatives.push_back(std::move(plan));
        }
    }
    if (family.alternatives.empty())
        return;
    if (demand.rows.range.replace_gather) {
        for (auto& alternative : family.alternatives)
            if (!detail::bind_indices(context, fn, item, alternative, demand.rows.axis))
                return;
    }
    const auto& price = demand.costs;
    if (price)
        family.original = price->original;
    for (Alternative& implementation : family.alternatives) {
        if (price) {
            implementation.cost =
                implementation.name == "attention_tail" ? price->attention : price->pushdown;
            implementation.reason += price->explanation;
        } else
            implementation.reason += "; symbolic row domain or incomplete shape facts";
    }
    families.push_back(std::move(family));
}

} // namespace

Families
demand(const Context& context) {
    Families result;
    for (const auto& demand : context.plans().demand.demands) {
        const auto* fn = context.function(demand.symbol);
        if (!fn)
            continue;
        const Term& item = definition(*fn, demand.item);
        if (item.location.known())
            offer(context, *fn, item, demand, result);
    }
    return result;
}

} // namespace proofline::transformation::deploy
