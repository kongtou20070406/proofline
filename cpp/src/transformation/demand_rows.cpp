#include "demand_rows.hpp"
#include "graph_fusion_cost.hpp"
#include "proofline/semantics/normalization.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/standard_pattern.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace proofline::transformation::deploy::tail {
using semantics::Effect;
using semantics::Function;
using semantics::Shape;
using semantics::Term;

const machine::Target&
hardware(const Analysis& context) {
    return context.target ? *context.target : machine::nominal(context.settings.dtype);
}

const machine::Target&
hardware(
    const Analysis& context,
    const semantics::ValueType& result,
    std::span<const semantics::ValueType* const> inputs
) {
    if (context.settings.explicit_dtype
        || (result.dtype.empty() && inputs.empty())
        || semantics::element_name(result.dtype) == context.settings.dtype)
        return hardware(context);
    const auto dtype = graph_fusion::arithmetic_dtype(context.options(), result, inputs);
    const auto* target = context.formats.resolve(dtype);
    return target ? *target : machine::nominal(dtype);
}

std::string_view
attribute(const Term& term, std::string_view name) {
    return semantics::option(term, name);
}

const Term*
get(const Function& fn, Id id) {
    return semantics::selection::find(fn, id);
}

const Term*
option(const Function& fn, const Term& op, std::size_t index, std::string_view keyword) {
    const auto actual = semantics::option_slot(op.inputs.size(), op.attributes, index, keyword);
    return actual ? get(fn, op.inputs[*actual]) : nullptr;
}

namespace {
using Index = std::int64_t;

// Scalar operands are regular SSA edges in a Python definition; traces
// and named model specs can instead carry the same values as metadata.
struct Argument {
    std::size_t slot{};
    std::optional<Index> value;
    bool unresolved{};
};

Argument
index_argument(const Function& fn, const Term& call, std::string_view name) {
    if (const auto slot = semantics::option_slot(call, name)) {
        const auto* operand = get(fn, call.inputs[*slot]);
        if (operand && semantics::none(*operand))
            return {};
        const auto number = semantics::selection::integer64(fn, operand);
        return {*slot, number, !number};
    }
    const auto text = semantics::find_option(call, name);
    if (!text || *text == "None")
        return {};
    const auto number = semantics::integer(*text);
    return {0, number, !number};
}

// Semantic rows are always penultimate. A relative axis remains so at any
// input rank, while a positive axis is conditional on the supplied rank.
std::optional<Selection>
call_selection(const Function& fn, const Term& call, const Term& base, std::size_t rank) {
    const bool slice = call.op == "slice";
    const bool narrow = call.op == "narrow";
    const Argument dim = index_argument(fn, call, "dim");
    if (dim.unresolved || (!dim.value && !slice))
        return {};
    const auto axis = dim.value.value_or(0);
    if (axis != -2
        && (axis < 0 || !std::in_range<int>(axis) || static_cast<std::size_t>(axis) + 2 != rank))
        return {};
    const Argument first = index_argument(fn, call, slice || narrow ? "start" : "index");
    if (first.unresolved || (!first.value && !slice))
        return {};
    Selection result{
        {base.id},
        slice    ? RowForm::Slice
        : narrow ? RowForm::Narrow
                 : RowForm::Select
    };
    result.component = first.slot;
    result.axis = static_cast<int>(axis);
    result.rank_sensitive = axis >= 0;
    result.rank = result.rank_sensitive ? rank : 0;
    if (slice) {
        const Argument end = index_argument(fn, call, "end");
        const Argument step = index_argument(fn, call, "step");
        if (end.unresolved || step.unresolved || step.value.value_or(1) <= 0)
            return {};
        result.range.start = first.value;
        // ATen uses the largest representable index for an omitted stop.
        if (end.value != std::numeric_limits<Index>::max())
            result.range.stop = end.value;
        result.range.step = step.value.value_or(1);
        if (!result.range.stop && result.range.step == 1) {
            if (first.value.value_or(0) == 0)
                return {};
            if (*first.value < 0)
                result.suffix = std::size_t(0) - static_cast<std::size_t>(*first.value);
        }
    } else {
        result.offset = first.value;
        result.range.count = narrow ? index_argument(fn, call, "length").value : 1;
        if (!result.range.count || *result.range.count < 0)
            return {};
        if (*first.value == -*result.range.count)
            result.suffix = static_cast<std::size_t>(*result.range.count);
    }
    return result;
}
} // namespace

std::optional<Selection>
selection(const Function& fn, const Term& item, std::size_t rank_hint) {
    if (item.inputs.empty()
        || item.effect != Effect::Pure
        || !item.writes.empty()
        || !item.dependencies.empty()
        || item.attributes.contains("starred")
        || item.attributes.contains("unbound_operands"))
        return {};
    const bool index = item.op == "getitem";
    if (!index
        && item.op != "narrow"
        && item.op != "select"
        && !(item.op == "slice" && !item.target.empty()))
        return {};
    const Term* base = index ? get(fn, item.inputs[0]) : option(fn, item, 0, "input");
    if (!base)
        return {};
    const std::size_t rank = base->type.shape ? base->type.shape->size() : rank_hint;
    if (!index)
        return call_selection(fn, item, *base, rank);

    const std::span<const Id> axes = indices(fn, item);
    if (axes.empty())
        return {};
    const bool relative =
        semantics::selection::ellipsis(semantics::selection::definition(fn, axes.front()));
    const bool implicit = !relative && rank == axes.size() + 1;
    const std::size_t explicit_rank = axes.size() + implicit;
    if (explicit_rank < 2 || (!relative && rank && explicit_rank != rank))
        return {};
    const std::size_t row = explicit_rank - 2;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const auto& axis = semantics::selection::definition(fn, axes[i]);
        if (i != row && (!full_axis(axis) || (i && semantics::selection::ellipsis(axis))))
            return {};
    }
    const Term& key = semantics::selection::definition(fn, axes[row]);
    Selection result{{base->id}, RowForm::Slice};
    result.component = row;
    result.rank_sensitive = implicit;
    if (!relative) {
        result.rank = explicit_rank;
        result.axis = static_cast<int>(row);
    }
    if (key.op == "slice") {
        const Term* lower = bound(fn, key, "lower");
        const Term* upper = bound(fn, key, "upper");
        const Term* step = bound(fn, key, "step");
        if (step)
            result.range.step = semantics::selection::integer64(fn, step).value_or(0);
        if (result.range.step <= 0 || key.inputs.empty())
            return {};
        if (lower
            && !upper
            && result.range.step == 1
            && lower->op == "neg"
            && lower->inputs.size() == 1) {
            const Term* width = get(fn, lower->inputs[0]);
            if (width && width->op == "argument" && !attribute(*width, "name").empty()) {
                result.range.parameter = attribute(*width, "name");
                return result;
            }
        }
        result.range.start = semantics::selection::integer64(fn, lower);
        result.range.stop = semantics::selection::integer64(fn, upper);
        if ((lower && !result.range.start) || (upper && !result.range.stop))
            return {};
        if (!upper && result.range.step == 1 && result.range.start.value_or(0) < 0)
            result.suffix = std::size_t(0) - static_cast<std::size_t>(*result.range.start);
    } else {
        result.range.gather = key.inputs.size() == 1 && semantics::selection::literal_list(fn, key);
        result.form = result.range.gather ? RowForm::Gather : RowForm::Select;
        result.offset = semantics::selection::integer64(
            fn,
            result.range.gather ? get(fn, key.inputs[0]) : &key
        );
        if (!result.offset || (result.range.gather && *result.offset != -1))
            return {};
        result.range.count = 1;
        if (*result.offset == -1)
            result.suffix = 1;
    }
    return result;
}

bool
last_row(const Function& fn, const Term& term, std::size_t rank_hint) {
    const auto rows = selection(fn, term, rank_hint);
    return rows && rows->suffix == 1;
}

bool
private_gather(
    const Analysis& analysis,
    const Function& fn,
    const Uses& uses,
    const Term& item,
    const Selection& rows
) {
    if (rows.form != RowForm::Gather
        || rows.suffix != 1
        || semantics::local_escapes(fn, item.id)
        || std::ranges::contains(fn.outputs, item.id))
        return false;
    const auto users = uses.users(item.id);
    if (users.size() != 1)
        return false;
    // The following projection allocates its own output. No alias to the
    // selected input escapes, so this last-row gather can become a view.
    const Term& read = *users.front();
    return semantics::linear_map(read, analysis.computation(fn)) || semantics::matrix_product(read);
}

namespace {

bool
binary(std::string_view op) {
    // PReLU's one-dimensional parameter is aligned to the channel axis
    // rather than the last axis by ordinary broadcasting.
    return semantics::pointwise_inputs(op) == 2 && op != "prelu";
}

bool
unary(std::string_view op) {
    return semantics::pointwise_inputs(op) == 1
           || op == "clone"
           || op == "contiguous"
           || op == "float"
           || op == "half"
           || op == "bfloat16"
           || op == "double"
           || op == "type_as";
}

// A row-local callee receives a single selected tensor. Inside that function
// multiple branches may independently transform the same rows and then join
// (e.g. SiLU(up(x)) * gate(x)). Outside the call each operand occurrence is
// separate: x*x cannot be narrowed by slicing only its first occurrence.
class Rows {
public:
    explicit Rows(const Analysis& context)
        : context_(context) {}

    std::size_t required_rank{};

    bool
    local(const Function& fn, const Term& op) {
        if (op.inputs.empty()
            || !op.writes.empty()
            || !op.dependencies.empty()
            || op.effect == Effect::Write
            || !semantics::is_tensor_operand(op)
            || op.attributes.contains("starred")
            || op.attributes.contains("unbound_operands"))
            return false;
        const Term* input = get(fn, op.inputs[data_slot(op)]);
        if (!input
            || !semantics::is_tensor_operand(*input)
            || (input->type.shape && input->type.shape->size() < 2))
            return false;
        if (op.op == "call_module" || op.op == "call_method" || op.op == "call") {
            if (op.inputs.size() != 1 || op.attributes.contains("indirect"))
                return false;
            if (op.op == "call_module" && !semantics::module_op(op.target).empty())
                return module(fn, op, *input);
            const Function* target = context_.function(op.target);
            return target && summary(*target);
        }
        if (op.op == "dropout") {
            const auto* mode = option(fn, op, 2, "training");
            return mode
                   && ((mode->op == "constant" && attribute(*mode, "value") == "False")
                       || (inference()
                           && semantics::selection::owner_member(fn, *mode, "training")));
        }
        if (op.effect != Effect::Pure)
            return false;
        if (const auto form = semantics::matrix_form(op)) {
            const auto& definitions = context_.definitions(fn);
            const auto operands = semantics::binary_operands(definitions, op);
            if (!operands || (*operands)[0] != input->id)
                return false;
            if (*form != semantics::MatrixForm::Matmul)
                return true; // mm and bmm fix both operand ranks.
            const auto* rhs = get(fn, (*operands)[1]);
            const Shape* dims = rhs ? shape(fn, *rhs) : nullptr;
            if (!dims && rhs)
                if (const auto view = semantics::matrix_transpose(*rhs, definitions))
                    if (const auto* base = get(fn, view->input))
                        dims = shape(fn, *base);
            if (!dims || dims->size() < 2)
                return false;
            if (dims->size() > 2) {
                // Vector @ batched-matrix yields batch axes rather than
                // matrix rows. Keep this operand a matrix across variants.
                if (!input->type.shape)
                    return false;
                return require(input->type.shape->size());
            }
            return true;
        }
        if (semantics::is_projection(op)) {
            const auto matrix = semantics::projection(op, context_.definitions(fn));
            return matrix && matrix->input == input->id;
        }
        if (op.op == "softmax" || op.op == "log_softmax") {
            const auto axis = semantics::last_axis(
                op,
                context_.definitions(fn),
                semantics::ReductionDtype::AllowCast
            );
            if (!axis || axis->input != input->id || !axis->proven(input->type))
                return false;
            return require(axis->rank.value_or(0));
        }
        if (op.op == "layer_norm" || op.op == "rms_norm")
            return semantics::one_feature_axis(op, context_.definitions(fn));
        const auto count = semantics::pointwise_inputs(op.op);
        if (count > 1 && op.op != "prelu") {
            // A query without a data port, e.g. where(condition), is not a map.
            if (!semantics::option_slot(op, "input"))
                return false;
            const auto names = semantics::parameter_names(op);
            for (std::size_t i = 0; i < count; ++i) {
                if (i >= names.size())
                    return false;
                const auto slot = semantics::option_slot(op, names[i]);
                if (!slot || *slot == data_slot(op))
                    continue;
                const auto* rhs = get(fn, op.inputs[*slot]);
                if (!rhs || rhs->id == input->id || !broadcast(fn, *rhs))
                    return false;
            }
            return true;
        }
        return unary(op.op);
    }

private:
    const Analysis& context_;
    std::unordered_map<const Function*, bool> summaries_;

    bool
    require(std::size_t rank) {
        if (!rank)
            return true;
        if (required_rank && required_rank != rank)
            return false;
        required_rank = rank;
        return true;
    }

    bool
    inference() const {
        return context_.settings.inference || context_.settings.frozen;
    }

    const Shape*
    shape(const Function& fn, const Term& term) const {
        if (term.type.shape)
            return &*term.type.shape;
        if (const auto* state = context_.computation(fn).state(term.id); state && state->type.shape)
            return &*state->type.shape;
        if (term.op == "member" || term.op == "parameter") {
            const auto* slot =
                context_.member(semantics::receiver_type(fn), attribute(term, "name"));
            if (slot && slot->type.shape)
                return &*slot->type.shape;
        }
        return nullptr;
    }

    bool
    broadcast(const Function& fn, const Term& rhs) const {
        if (semantics::value_kind(rhs) == semantics::ValueKind::Scalar)
            return true;
        const auto* dims = shape(fn, rhs);
        return dims && (dims->size() < 2 || (*dims)[dims->size() - 2] == "1");
    }

    bool
    module(const Function& fn, const Term& op, const Term& input) {
        const auto* field = context_.member(semantics::receiver_type(fn), attribute(op, "member"));
        if (!field)
            return false;
        if (semantics::module_op(field->target) != "sequential")
            return row_layer(context_, fn, *field, input, &required_rank);
        const auto slots = context_.modules().leaves(semantics::receiver_type(fn), *field);
        if (!slots)
            return false;
        for (const semantics::Member* slot : *slots) {
            if (const Function* target = context_.modules().method(slot->target, "forward")) {
                if (!summary(*target))
                    return false;
            } else if (!row_layer(context_, fn, *slot, input, &required_rank))
                return false;
        }
        return true;
    }

public:
    bool
    summary(const Function& original) {
        const Function& fn = context_.effective_function(original);
        // A recursive cycle has no established locality. Memoize that initial
        // answer before descending and replace it once the body is known.
        const auto [it, fresh] = summaries_.emplace(&fn, false);
        if (!fresh)
            return it->second;
        const std::size_t argument = fn.owner.empty() ? 0 : 1;
        if (fn.parameters.size() != argument + 1
            || fn.outputs.size() != 1
            || fn.blocks.size() > 1
            || fn.attributes.contains("decorated")
            || fn.attributes.contains("async"))
            return false;
        std::unordered_set<Id> rows;
        for (const Term& term : fn.terms) {
            if (term.op == "argument") {
                if (attribute(term, "name") == fn.parameters[argument])
                    rows.insert(term.id);
                continue;
            }
            if (term.op == "return")
                continue;
            if (semantics::local_captured(fn, semantics::local_binding(fn, term.id)))
                return false;
            if (semantics::selection::owner_member(fn, term, "training"))
                continue;
            const auto is_row = [&](Id id) { return rows.contains(id); };
            if (std::ranges::none_of(term.inputs, is_row)) {
                if (term.effect != Effect::Pure && !context_.computation(fn).state(term.id))
                    return false;
                continue;
            }
            if (term.op == "dtype" || term.op == "dim" || term.op == "device" || term.op == "ndim")
                continue;
            // A reduction normally mixes rows. Recognize a whole custom
            // last-axis RMS reduction only when its body is free of effects.
            if (term.op == "mean") {
                const bool pure = std::ranges::all_of(fn.terms, [](const Term& t) {
                    return t.op == "return" || t.effect == Effect::Pure;
                });
                if (!pure)
                    return false;
                const auto rank = tensor_ir::last_axis_norm_rank(context_.modules(), fn);
                const bool local = rank && require(*rank);
                summaries_[&fn] = local;
                return local;
            }
            const bool joined = row_join(term) && std::ranges::all_of(term.inputs, is_row);
            if (!joined
                && (!is_row(term.inputs[data_slot(term)])
                    || !local(fn, term)
                    || (term.op != "type_as" && std::ranges::count_if(term.inputs, is_row) != 1)))
                return false;
            rows.insert(term.id);
        }
        const bool valid = rows.contains(fn.outputs.front());
        summaries_[&fn] = valid;
        return valid;
    }
};
} // namespace

bool
row_layer(
    const Analysis& analysis,
    const Function& fn,
    const semantics::Member& field,
    const Term& input,
    std::size_t* required_rank
) {
    const auto op = semantics::module_op(field.target);
    if (semantics::eval_identity(op))
        return op == "identity" || analysis.settings.inference || analysis.settings.frozen;
    if (semantics::module_input(field) != semantics::ModuleInput::Read)
        return false;
    if (op == "layer_norm" || op == "rms_norm")
        return semantics::one_feature_axis(analysis.modules(), semantics::receiver_type(fn), field);
    if (op == "softmax" || op == "log_softmax") {
        const auto axis = semantics::option(field.attributes, "dim");
        if (!semantics::last_axis(axis, input.type))
            return false;
        if (required_rank && semantics::integer(axis) != -1 && input.type.shape) {
            if (*required_rank && *required_rank != input.type.shape->size())
                return false;
            *required_rank = input.type.shape->size();
        }
        return true;
    }
    return op == "linear" || unary(op);
}

bool
row_join(const Term& term) {
    return binary(term.op) && term.inputs.size() == 2 && term.effect == Effect::Pure;
}

bool
row_local(const Analysis& context, const Function& fn, const Term& term) {
    return row_rank(context, fn, term).has_value();
}

std::optional<std::size_t>
row_rank(const Analysis& context, const Function& fn, const Term& term) {
    Rows query(context);
    if (!query.local(fn, term))
        return {};
    if (query.required_rank) {
        const auto* input = get(fn, term.inputs[data_slot(term)]);
        if (input->type.shape && input->type.shape->size() != query.required_rank)
            return {};
    }
    return query.required_rank;
}

bool
row_program(const Analysis& context, const Function& fn) {
    Rows query(context);
    if (!query.summary(fn))
        return false;
    if (!query.required_rank)
        return true;
    const auto* summary = context.summary(fn.symbol);
    if (!summary)
        return false;
    const auto input = summary->inputs.find(fn.parameters.back());
    return input != summary->inputs.end()
           && input->second.shape
           && input->second.shape->size() == query.required_rank;
}

} // namespace proofline::transformation::deploy::tail
