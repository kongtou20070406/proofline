#include "link_workload.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/selection.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace proofline::semantics::workload {

bool
section_source(std::string_view op) {
    return op == "unbind"
           || op == "chunk"
           || op == "split"
           || op == "split_with_sizes"
           || op == "tensor_split";
}

namespace {

using Table = std::map<Id, TensorFacts>;

using selection::definition;

std::optional<std::size_t>
axis(std::string_view value, std::size_t rank) {
    auto index = integer(value);
    if (!index)
        return {};
    if (*index < 0)
        *index += static_cast<std::int64_t>(rank);
    if (*index < 0 || static_cast<std::size_t>(*index) >= rank)
        return {};
    return static_cast<std::size_t>(*index);
}

struct Bounds {
    std::int64_t start, stop, step;
};

std::optional<std::int64_t>
component(const Term& selector, const Table& facts, std::string_view name, std::int64_t fallback) {
    const auto attr = selector.attributes.find(name);
    if (attr == selector.attributes.end())
        return fallback;
    const auto pos = selection::bound_position(selector, name);
    return pos ? integer(facts.at(selector.inputs[*pos]).scalar.value_or("")) : std::nullopt;
}

std::optional<Bounds>
slice(const Term& selector, const Table& facts, std::int64_t size) {
    const auto lower = component(selector, facts, "lower", 0);
    const auto upper = component(selector, facts, "upper", size);
    const auto step = component(selector, facts, "step", 1);
    if (!lower || !upper || !step || *step <= 0 || size < 0)
        return {};
    const auto bound = [&](std::int64_t x) {
        return std::clamp(x < 0 ? x + size : x, std::int64_t{}, size);
    };
    return Bounds{bound(*lower), bound(*upper), *step};
}

std::optional<std::string>
slice_extent(const Term& selector, const Table& facts, const std::string& extent) {
    if (selector.inputs.empty())
        return extent;
    const auto lower = component(selector, facts, "lower", 0);
    const auto upper =
        component(selector, facts, "upper", std::numeric_limits<std::int64_t>::max());
    const auto step = component(selector, facts, "step", 1);
    if (!lower || !upper || !step || *step <= 0)
        return {};
    return refinement::Slice{0, *lower, *upper, *step}.length(extent);
}

std::optional<Shape>
selected_shape(
    const Function& fn,
    const Table& facts,
    const Shape& source,
    const Term& index,
    const std::optional<refinement::Strides>& strides,
    std::optional<refinement::Strides>& steps
) {
    const std::span<const Id> selectors = selection::axes(index);
    std::size_t consumed = 0;
    for (const Id id : selectors) {
        const Term& item = definition(fn, id);
        if (!none(item) && !selection::ellipsis(item))
            ++consumed;
    }
    if (consumed > source.size())
        return {};
    Shape result;
    if (strides && strides->size() == source.size())
        steps.emplace();
    const auto append = [&](std::size_t start, std::size_t stop) {
        result.insert(result.end(), source.begin() + start, source.begin() + stop);
        if (steps)
            steps->insert(steps->end(), strides->begin() + start, strides->begin() + stop);
    };
    std::size_t current = 0;
    bool ellipsis = false, gathered = false;
    for (const Id id : selectors) {
        const Term& item = definition(fn, id);
        if (none(item)) {
            result.push_back("1");
            if (steps) {
                if (current == source.size())
                    steps->push_back(1);
                else if (
                    const auto stride = refinement::stride_product(
                        (*strides)[current],
                        integer(source[current]).value_or(-1)
                    )
                )
                    steps->push_back(*stride);
                else
                    steps.reset();
            }
            continue;
        }
        if (selection::ellipsis(item)) {
            if (ellipsis)
                return {};
            ellipsis = true;
            const auto next = current + source.size() - consumed;
            append(current, next);
            current = next;
            continue;
        }
        const auto& extent = source[current++];
        if (item.op == "slice") {
            auto length = slice_extent(item, facts, extent);
            if (!length)
                return {};
            result.push_back(std::move(*length));
            if (steps) {
                const auto step = component(item, facts, "step", 1);
                const auto stride =
                    refinement::stride_product((*strides)[current - 1], step.value_or(-1));
                if (stride)
                    steps->push_back(*stride);
                else
                    steps.reset();
            }
        } else if (
            item.op == "list"
            && !gathered
            && facts.at(id).dimensions
            && std::ranges::all_of(*facts.at(id).dimensions, [](const auto& x) {
                   return integer(x).has_value();
               })
        ) {
            // A single integer gather preserves its axis, unlike x[:, -1].
            gathered = true;
            steps.reset(); // Advanced indexing allocates independent storage.
            result.push_back(std::to_string(item.inputs.size()));
        } else if (!integer(facts.at(id).scalar.value_or("")))
            return {};
    }
    append(current, source.size());
    return result;
}

std::optional<Sections>
sections(
    const Term& producer,
    const Table& facts,
    const Refinements& refinements,
    const Aggregates& returned
) {
    if (const auto it = returned.find(producer.id); it != returned.end()) {
        if (const auto* result = std::get_if<Sections>(&it->second))
            return *result;
        return {};
    }
    if (!section_source(producer.op) || producer.inputs.empty())
        return {};
    const auto source = option_slot(producer, "input");
    if (!source)
        return {};
    const Id id = producer.inputs[*source];
    const auto* read = refinements.at_use(producer.id, id);
    const auto& type = read ? read->type : facts.at(id).type;
    if (!type.shape)
        return {};
    const auto index = option_slot(producer, "dim");
    const auto dim = axis(
        index ? facts.at(producer.inputs[*index]).scalar.value_or("")
              : find_option(producer, "dim").value_or("0"),
        type.shape->size()
    );
    if (!dim)
        return {};
    using Rule = Sections::Rule;
    Sections result{Rule::Unbind, type, *dim};
    if (read)
        result.strides = read->dense_input_strides;
    if (producer.op == "unbind")
        return result;
    const std::string_view key = parameter_names(producer)[1];
    bool list = false;
    if (const auto amount = option_slot(producer, key)) {
        const auto& value = facts.at(producer.inputs[*amount]);
        if (value.dimensions) {
            list = true;
            result.amounts = *value.dimensions;
        } else if (value.scalar)
            result.amounts.push_back(*value.scalar);
        else
            return {};
    } else {
        const auto amounts = option(producer, key);
        const auto sizes = dimension_list(amounts);
        if (!sizes)
            return {};
        list = amounts.starts_with('[') || amounts.starts_with('(');
        result.amounts = *sizes;
    }
    if (producer.op == "tensor_split")
        result.rule = list ? Rule::Indices : Rule::Balanced;
    else if (producer.op == "chunk")
        result.rule = Rule::Chunks;
    else
        result.rule = list ? Rule::Sizes : Rule::Width;
    return result;
}

std::optional<std::string>
width(const Sections& group, std::string_view index) {
    using Rule = Sections::Rule;
    const auto& extent = group.source.shape->at(group.dim);
    if (group.rule == Rule::Sizes) {
        const auto i = axis(index, group.amounts.size());
        return i ? std::optional{group.amounts[*i]} : std::nullopt;
    }
    if (group.rule == Rule::Indices) {
        const auto i = axis(index, group.amounts.size() + 1);
        if (!i)
            return {};
        // tensor_split accepts repeated, unsorted and negative boundaries.
        const auto point = [&](std::size_t n) {
            if (n == 0)
                return std::string("0");
            if (n > group.amounts.size())
                return extent;
            const auto& item = group.amounts[n - 1];
            return item.starts_with('-') ? "max(0,(" + extent + ")+(" + item + "))"
                                         : "min(" + extent + "," + item + ")";
        };
        return simplify_dimension("max(0,(" + point(*i + 1) + ")-(" + point(*i) + "))");
    }
    if (group.amounts.size() != 1)
        return {};
    const auto units = integer(group.amounts.front());
    const auto offset = integer(index);
    if (!offset || !units || *units < 0)
        return {};
    if (!*units)
        return group.rule == Rule::Width && extent == "0" && (*offset == 0 || *offset == -1)
                   ? std::optional<std::string>{"0"}
                   : std::nullopt;
    const auto n = integer(extent);
    if (n && *n >= 0) {
        if (group.rule == Rule::Balanced) {
            const auto i = axis(index, *units);
            if (!i)
                return {};
            return std::to_string(*n / *units + (static_cast<std::int64_t>(*i) < *n % *units));
        }
        // torch.chunk can return fewer than the requested number of chunks;
        // empty tensors are the exception and expose all requested slots.
        const auto ceil = [](std::int64_t a, std::int64_t b) { return a / b + (a % b != 0); };
        const auto length = group.rule == Rule::Chunks ? ceil(*n, *units) : *units;
        const auto count = *n ? ceil(*n, length) : group.rule == Rule::Chunks ? *units : 1;
        const auto i = axis(index, count);
        if (!i)
            return {};
        return std::to_string(std::min(length, *n - static_cast<std::int64_t>(*i) * length));
    }
    const std::string divisor = std::to_string(*units);
    const std::string size = "(" + extent + ")";
    if (group.rule == Rule::Balanced) {
        const auto i = axis(index, *units);
        if (!i)
            return {};
        return size
               + "//"
               + divisor
               + "+min(1,max(0,"
               + size
               + "%"
               + divisor
               + "-"
               + std::to_string(*i)
               + "))";
    }
    const std::string length =
        group.rule == Rule::Chunks ? "ceildiv(" + size + "," + divisor + ")" : divisor;
    std::string slot(index);
    if (*offset < 0)
        slot = "(ceildiv(" + size + ",max(1," + length + "))" + slot + ")";
    return "min(" + length + ",max(0," + size + "-" + slot + "*" + length + "))";
}

std::optional<refinement::Strides>
project(Sections group, std::string_view index, TensorFacts& result) {
    if (group.rule == Sections::Rule::Unbind) {
        group.source.shape->erase(group.source.shape->begin() + group.dim);
        if (group.strides && group.dim < group.strides->size())
            group.strides->erase(group.strides->begin() + group.dim);
    } else {
        auto extent = width(group, index);
        if (!extent)
            return {};
        group.source.shape->at(group.dim) = std::move(*extent);
    }
    result.type = std::move(group.source);
    result.type.layout = "strided";
    return std::move(group.strides);
}

// Local tuples borrow existing definitions. Across a call boundary the
// elements have already been specialized by the edge's axis bindings.
class Elements {
    const Term& producer_;
    const Table& facts_;
    std::span<const TensorFacts> returned_;

public:
    Elements(const Term& producer, const Table& facts, const Aggregates& returned)
        : producer_(producer),
          facts_(facts) {
        if (const auto it = returned.find(producer.id); it != returned.end())
            if (const auto* elements = std::get_if<std::vector<TensorFacts>>(&it->second))
                returned_ = *elements;
    }

    std::size_t
    size() const {
        return producer_.op == "tuple" || producer_.op == "list" ? producer_.inputs.size()
                                                                 : returned_.size();
    }

    const TensorFacts&
    operator[](std::size_t index) const {
        return returned_.empty() ? facts_.at(producer_.inputs[index]) : returned_[index];
    }
};

void
combine(const Term& term, const Elements& group, const Table& facts, TensorFacts& result) {
    if (!group.size())
        return;
    const auto index = option_slot(term, "dim");
    const std::string dim = index ? facts.at(term.inputs[*index]).scalar.value_or("")
                                  : std::string(find_option(term, "dim").value_or("0"));
    std::vector<TensorFacts> values;
    values.reserve(group.size());
    for (std::size_t i = 0; i < group.size(); ++i)
        values.push_back({.type = group[i].type});
    result = infer_tensor(Term{.op = term.op, .attributes = {{"dim", dim}}}, values);
}

} // namespace

void
join_value(TensorFacts& common, const TensorFacts& incoming) {
    if (common.type.shape != incoming.type.shape)
        common.type.shape.reset();
    if (common.type.dtype != incoming.type.dtype)
        common.type.dtype.clear();
    if (common.type.device != incoming.type.device)
        common.type.device.clear();
    if (common.type.layout != incoming.type.layout)
        common.type.layout.clear();
    if (common.dimensions != incoming.dimensions)
        common.dimensions.reset();
    if (common.scalar != incoming.scalar)
        common.scalar.reset();
}

std::optional<Aggregate>
returned_elements(
    const Function& function,
    std::span<const Id> outputs,
    const FunctionFacts& summary,
    const Aggregates& returned
) {
    if (outputs.size() == 1) {
        if (auto slices = sections(
                definition(function, outputs.front()),
                summary.facts,
                summary.refinements,
                returned
            ))
            return std::move(*slices);
    }
    std::vector<TensorFacts> elements;
    for (const Id output : outputs) {
        const Elements values(definition(function, output), summary.facts, returned);
        if (!values.size())
            return {};
        if (elements.empty()) {
            elements.reserve(values.size());
            for (std::size_t i = 0; i < values.size(); ++i)
                elements.push_back({values[i].type, values[i].dimensions, values[i].scalar});
        } else {
            if (elements.size() != values.size())
                return {};
            // A disagreement in one return position does not invalidate
            // the independent tensor in a different position.
            for (std::size_t i = 0; i < values.size(); ++i)
                join_value(elements[i], values[i]);
        }
    }
    return elements;
}

std::optional<refinement::Strides>
project_selection(
    const Function& function,
    const Table& facts,
    const Refinements& refinements,
    const Aggregates& returned,
    const Term& term,
    std::span<const TensorFacts> operands,
    const std::optional<refinement::Strides>& source_strides,
    TensorFacts& result
) {
    if (term.inputs.empty() || term.type.shape)
        return {};
    const bool concatenate = term.op == "stack" || term.op == "cat";
    const std::size_t source = concatenate ? option_slot(term, "tensors").value_or(0) : 0;
    const auto& producer = definition(function, term.inputs[source]);
    const Elements group(producer, facts, returned);
    if (concatenate) {
        if (auto pieces = sections(producer, facts, refinements, returned)) {
            const auto idx = option_slot(term, "dim");
            const auto dim = axis(
                idx ? facts.at(term.inputs[*idx]).scalar.value_or("")
                    : find_option(term, "dim").value_or("0"),
                pieces->source.shape->size()
            );
            // These compositions preserve the extent, independent of how
            // many pieces the workload produces. Arbitrary split indices
            // may overlap and are not such a partition.
            if (dim && pieces->rule == Sections::Rule::Unbind && term.op == "stack") {
                Shape& shape = *pieces->source.shape;
                std::string width = std::move(shape[pieces->dim]);
                shape.erase(shape.begin() + pieces->dim);
                shape.insert(shape.begin() + *dim, std::move(width));
            } else if (
                term.op != "cat"
                || dim != pieces->dim
                || pieces->rule == Sections::Rule::Indices
                || pieces->rule == Sections::Rule::Unbind
            )
                return {};
            result.type = std::move(pieces->source);
            result.type.layout = "contiguous";
            return {};
        }
        combine(term, group, facts, result);
        return {};
    }
    if (term.inputs.size() < 2)
        return {};
    const auto& selector = definition(function, term.inputs[1]);
    // The branch may have established extents or invalidated the original
    // definition before this selection.
    const auto& value = operands.front();
    const auto& index = operands[1];
    if (group.size() && index.scalar) {
        // A projection borrows the producer's type, never its computation
        // cost. Otherwise tuple unpacking would charge every matmul twice.
        if (const auto i = axis(*index.scalar, group.size())) {
            const auto& entry = group[*i];
            result.type = entry.type;
            result.scalar = entry.scalar;
            result.dimensions = entry.dimensions;
        }
    } else if (index.scalar && (section_source(producer.op) || returned.contains(producer.id))) {
        if (auto slices = sections(producer, facts, refinements, returned))
            return project(std::move(*slices), *index.scalar, result);
    } else if (value.dimensions && selector.op == "slice") {
        const auto range =
            slice(selector, facts, static_cast<std::int64_t>(value.dimensions->size()));
        if (!range)
            return {};
        result.dimensions.emplace();
        for (auto k = range->start; k < range->stop;) {
            result.dimensions->push_back(value.dimensions->at(k));
            if (range->step >= range->stop - k)
                break;
            k += range->step;
        }
    } else if (value.type.shape) {
        std::optional<refinement::Strides> steps;
        if (auto shape = selected_shape(
                function,
                facts,
                *value.type.shape,
                selector,
                source_strides,
                steps
            )) {
            result.type = {std::move(shape), value.type.dtype, value.type.device, "strided"};
            return steps;
        }
    }
    return {};
}

} // namespace proofline::semantics::workload
