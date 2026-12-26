#include "proofline/semantics/normalization.hpp"

#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace proofline::semantics {
namespace {
using Index = std::int64_t;
using Text = std::string_view;
using Value = const Term*;
constexpr Id missing = -1;

Value
get(const Definitions& terms, Id id) {
    const auto it = terms.find(id);
    return it == terms.end() ? nullptr : it->second;
}

bool
sequence(Value value) {
    return value && (value->op == "tuple" || value->op == "list");
}

// For x.dim()-1 and x.ndim-1 the rank need not be known. The owner of
// the rank query must be the value being reduced.
template <typename Lookup>
std::optional<Index>
axis_value(Value value, Id input, const Lookup& find) {
    if (!value)
        return {};
    if (value->op == "sub" && value->inputs.size() == 2) {
        const Value rank = find(value->inputs[0]);
        const Value one = find(value->inputs[1]);
        if (rank
            && (rank->op == "dim" || rank->op == "ndim")
            && rank->inputs.size() == 1
            && rank->inputs[0] == input
            && one
            && integer(*one) == 1)
            return -1;
    }
    bool negative = false;
    while (value && (value->op == "neg" || value->op == "positive") && value->inputs.size() == 1) {
        negative ^= value->op == "neg";
        value = find(value->inputs.front());
    }
    return value ? integer(*value, negative) : std::nullopt;
}

std::optional<FeatureAxis>
final_axis(Id input, std::optional<Index> axis) {
    if (!axis || *axis < -1)
        return {};
    if (*axis == -1)
        return FeatureAxis{input};
    return FeatureAxis{input, static_cast<std::size_t>(*axis) + 1};
}

struct Reduction {
    Id input;
    std::vector<Index> axes;
};

std::optional<Reduction>
reduction(const Term& call, const Definitions& terms, ReductionDtype dtype) {
    if (call.effect != Effect::Pure
        || call.alias
        || !call.writes.empty()
        || !call.dependencies.empty())
        return {};
    const ParameterNames fields = parameter_names(call.op);
    if (fields.size() < 2 || fields[0] != "input" || fields[1] != "dim")
        return {};
    std::array<Id, 5> args;
    if (!bind_operands(call, args) || args[0] == missing)
        return {};
    for (const Text key : {"dtype", "out"}) {
        if (key == "dtype" && dtype == ReductionDtype::AllowCast)
            continue;
        const auto pos = std::ranges::find(fields, key);
        const auto option = find_option(call, key);
        if ((pos != fields.end() && !none(terms, args[pos - fields.begin()]))
            || (option && *option != "None"))
            return {};
    }
    Reduction result{args[0], {}};
    if (args[1] == missing) {
        const std::optional<Shape> axes = dimension_list(option(call, "dim"));
        if (!axes)
            return {};
        for (const std::string& part : *axes) {
            const auto axis = integer(part);
            if (!axis)
                return {};
            result.axes.push_back(*axis);
        }
    } else {
        const Value axis = get(terms, args[1]);
        if (!axis)
            return {};
        const auto find = [&](Id id) -> Value { return get(terms, id); };
        const auto axes =
            sequence(axis) ? std::span<const Id>(axis->inputs) : std::span<const Id>(&axis->id, 1);
        for (const Id id : axes) {
            const auto index = axis_value(find(id), result.input, find);
            if (!index)
                return {};
            result.axes.push_back(*index);
        }
    }
    if (result.axes.empty())
        return {};
    return result;
}

std::optional<Id>
shape_of(Value value) {
    if (value && (value->op == "shape" || value->op == "size") && value->inputs.size() == 1)
        return value->inputs.front();
    return {};
}

// A normalized suffix is either explicit extents or the input's own
// trailing dimensions. A partial mixture can become explicit when the
// linked input provides those extents; retain every axis for placement.
bool
suffix(const Definitions& terms, Value dims, Normalization& result) {
    if (!dims)
        return false;
    const auto find = [&](Id id) -> Value { return get(terms, id); };
    if (dims->op == "getitem" && dims->inputs.size() == 2) {
        result.domain = shape_of(find(dims->inputs[0]));
        if (!result.domain)
            return false;
        const Value range = find(dims->inputs[1]);
        if (!range
            || range->op != "slice"
            || range->inputs.size() != 1
            || !range->attributes.contains("lower"))
            return false;
        const auto start = axis_value(find(range->inputs[0]), result.input, find);
        if (!start || *start >= 0 || *start == std::numeric_limits<Index>::min())
            return false;
        result.axes = static_cast<std::size_t>(-*start);
        return true;
    }
    if (!sequence(dims) || dims->inputs.empty())
        return false;
    result.axes = dims->inputs.size();
    for (std::size_t i = 0; i < result.axes; ++i) {
        const Value element = find(dims->inputs[i]);
        if (!element)
            return false;
        if (const auto width = integer(*element); width && *width > 0) {
            result.shape.push_back(static_cast<std::size_t>(*width));
            continue;
        }
        if (element->inputs.size() != 2)
            return false;
        const Id object = element->inputs[0];
        std::optional<Id> owner;
        if (element->op == "size")
            owner = object;
        else if (element->op == "getitem")
            owner = shape_of(find(object));
        if (!owner || (result.domain && result.domain != owner))
            return false;
        result.domain = owner;
        const auto dim = axis_value(find(element->inputs[1]), *owner, find);
        if (!dim)
            return false;
        const std::size_t reversed = result.axes - i;
        if (*dim >= 0) {
            const auto rank = static_cast<std::size_t>(*dim) + reversed;
            if (rank < result.axes || (result.rank && rank != *result.rank))
                return false;
            result.rank = rank;
        } else if (*dim != -static_cast<Index>(reversed))
            return false;
        result.shape.push_back(0);
    }
    if (std::ranges::all_of(result.shape, [](std::size_t width) { return !width; }))
        result.shape.clear();
    return true;
}
} // namespace

bool
FeatureAxis::proven(const ValueType& type) const {
    return !rank || (type.shape && type.shape->size() == *rank);
}

std::optional<double>
single_number(const Definitions& terms, const Term& call, Id id, Text key) {
    if (id == missing) {
        const std::optional<Shape> axes = dimension_list(option(call, key));
        if (!axes || axes->size() != 1)
            return {};
        return number(axes->front());
    }
    const Value value = get(terms, id);
    if (sequence(value)) {
        if (value->inputs.size() != 1)
            return {};
        id = value->inputs.front();
    }
    return number(terms, id);
}

bool
last_axis(Text axis, const ValueType& input) {
    const std::optional<FeatureAxis> result = final_axis(missing, integer(axis));
    return result && result->proven(input);
}

bool
last_axis(const Function& fn, Value axis, const Term& input) {
    const auto find = [&](Id id) -> Value { return selection::find(fn, id); };
    if (sequence(axis) && axis->inputs.size() == 1)
        axis = find(axis->inputs.front());
    const auto result = final_axis(input.id, axis_value(axis, input.id, find));
    return result && result->proven(input.type);
}

std::optional<FeatureAxis>
last_axis(const Term& call, const Definitions& terms, ReductionDtype dtype) {
    const auto result = reduction(call, terms, dtype);
    if (!result || result->axes.size() != 1)
        return {};
    return final_axis(result->input, result->axes.front());
}

std::optional<ReductionAxes>
reduction_axes(const Term& call, const Definitions& terms) {
    auto result = reduction(call, terms, ReductionDtype::Preserve);
    if (!result)
        return {};
    const Value input = get(terms, result->input);
    const auto rank = input && input->type.shape ? input->type.shape->size() : 0;
    if (rank && rank < result->axes.size())
        return {};
    ReductionAxes suffix{result->input, result->axes.size()};
    for (Index& axis : result->axes)
        if (axis >= 0) {
            if (!rank)
                return {};
            suffix.rank = rank;
            axis -= static_cast<Index>(rank);
        }
    std::ranges::sort(result->axes);
    for (std::size_t i = 0; i < result->axes.size(); ++i)
        if (result->axes[i] != -static_cast<Index>(result->axes.size() - i))
            return {};
    return suffix;
}

bool
one_feature_axis(const Member& field) {
    if (const auto rank = find_option(field.attributes, "normalized_rank"))
        return integer(*rank) == 1;
    const Text value = option(field.attributes, "normalized_shape");
    const auto shape = dimension_list(value);
    return shape
           && shape->size() == 1
           && (integer(shape->front()) || value.starts_with('(') || value.starts_with('['));
}

bool
one_feature_axis(const Modules& modules, Text owner, const Member& field) {
    if (one_feature_axis(field))
        return true;
    if (field.attributes.contains("normalized_rank"))
        return false;
    const Text symbol = option(field.attributes, "normalized_shape");
    if (symbol.empty())
        return false;
    // A symbolic constructor argument may be a scalar or a tuple of extents.
    // Preserve its declaration and constraints, rather than picking a rank
    // from a particular linked workload.
    const auto initial = find_option(field.attributes, "default." + std::string(symbol));
    if (initial && integer(*initial))
        return true;
    if (const Function* init = modules.method(owner, "__init__"))
        for (const Term& term : init->terms) {
            if (term.op != "argument" || option(term, "name") != symbol)
                continue;
            const auto annotation = option(term, "annotation");
            if (annotation == "int" || annotation == "builtins.int")
                return true;
        }
    for (const Member* layer : modules.declarations(owner))
        if (module_op(layer->target) == "linear"
            && (option(layer->attributes, "in_features") == symbol
                || option(layer->attributes, "out_features") == symbol))
            return true;
    return false;
}

bool
one_feature_axis(const Term& call, const Definitions& terms) {
    // Row locality depends on the number of axes, even when a caller
    // supplies the extent only at execution time.
    const auto slot = option_slot(call, "normalized_shape");
    const Value shape = slot ? get(terms, call.inputs[*slot]) : nullptr;
    if (sequence(shape) && shape->inputs.size() == 1) {
        const Value item = get(terms, shape->inputs.front());
        return item && item->op != "unpack_args";
    }
    const std::optional<Normalization> contract = normalization(call, terms);
    return contract && contract->axes == 1;
}

std::optional<Normalization>
normalization(const Term& call, const Definitions& terms) {
    const bool layer = call.op == "layer_norm";
    if ((!layer && call.op != "rms_norm")
        || call.effect != Effect::Pure
        || call.alias
        || !call.writes.empty()
        || !call.dependencies.empty())
        return {};
    std::array<Id, 5> args;
    const auto dimensions = find_option(call, "normalized_shape");
    const auto rank = integer(option(call, "normalized_rank"));
    Normalization result{missing, 0, {}};
    if (dimensions || rank) {
        // A module projection or trace carries the shape as metadata,
        // followed by tensor ports only.
        if (!bind_operands(call, args, {"input", "weight", "bias"}))
            return {};
        const auto shape = dimensions ? dimension_list(*dimensions) : std::nullopt;
        if (rank && *rank <= 0)
            return {};
        result.axes = rank ? static_cast<std::size_t>(*rank) : shape ? shape->size() : 0;
        if (!result.axes)
            return {};
        // A constructor can take one symbolic tuple or a list of known
        // arity with symbolic members. Only the rank fact establishes the
        // number of axes in the former case. The live module owns widths.
        if (shape && shape->size() == result.axes) {
            for (const std::string& extent : *shape) {
                const auto value = integer(extent);
                if (value ? *value <= 0 : !rank)
                    return {};
                result.shape.push_back(static_cast<std::size_t>(value.value_or(0)));
            }
            if (std::ranges::all_of(result.shape, [](std::size_t width) { return !width; }))
                result.shape.clear();
        }
        args[3] = args[2];
        args[2] = args[1];
    } else if (bind_operands(call, args)) {
        result.input = args[0];
        if (!suffix(terms, get(terms, args[1]), result))
            return {};
    } else
        return {};
    if (args[0] == missing)
        return {};
    result.input = args[0];
    if (!none(terms, args[2]))
        result.weight = args[2];
    if (layer && !none(terms, args[3]))
        result.bias = args[3];
    const Id epsilon = args[layer ? 4 : 3];
    if (!none(terms, epsilon)
        || (epsilon == missing && option(call, "eps") != "None" && find_option(call, "eps"))) {
        result.epsilon = number(terms, call, epsilon, "eps");
        if (!result.epsilon) {
            if (epsilon == missing)
                return {};
            result.live_epsilon = epsilon;
        }
    } else if (layer)
        result.epsilon = 1e-5;
    return result;
}
} // namespace proofline::semantics
