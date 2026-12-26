#include "refinement_strides.hpp"
#include "proofline/semantics/computation.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <numeric>

namespace proofline::semantics::refinement {

bool
mixed_view_layouts(std::string_view left, std::string_view right) {
    const auto may_stride = [](std::string_view layout) {
        return layout == "strided" || layout.starts_with("channels_last");
    };
    return left != right && (may_stride(left) || may_stride(right));
}

std::optional<std::int64_t>
stride_product(std::int64_t step, std::int64_t count) {
    if (step < 0 || count < 0 || (step && count > std::numeric_limits<std::int64_t>::max() / step))
        return {};
    return step * count;
}

namespace {

using Index = std::int64_t;
using Order = std::vector<std::size_t>;
using Inputs = std::span<const TensorFacts>;

std::optional<Index>
number(std::string_view text) {
    Index n{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, n);
    if (error == std::errc{} && pos == end)
        return n;
    return {};
}

std::optional<Strides>
sizes(const ValueType& type) {
    if (!type.shape)
        return {};
    Strides result;
    result.reserve(type.shape->size());
    for (const auto& dim : *type.shape) {
        const auto n = number(dim);
        if (!n || *n < 0)
            return {};
        result.push_back(*n);
    }
    return result;
}

std::optional<std::size_t>
axis(std::size_t rank, std::string_view text) {
    auto n = number(text);
    if (!n)
        return {};
    if (*n < 0)
        *n += static_cast<Index>(rank);
    if (*n < 0 || static_cast<std::size_t>(*n) >= rank)
        return {};
    return static_cast<std::size_t>(*n);
}

std::optional<Order>
axes(std::size_t rank, Inputs args) {
    Order result;
    const auto append = [&](const std::string& slot) {
        if (const auto i = axis(rank, slot)) {
            result.push_back(*i);
            return true;
        }
        return false;
    };
    if (args.size() == 1 && args.front().dimensions) {
        for (const auto& slot : *args.front().dimensions)
            if (!append(slot))
                return {};
    } else {
        for (const auto& arg : args)
            if (!arg.scalar || !append(*arg.scalar))
                return {};
    }
    return result;
}

std::optional<Strides>
pack(const Strides& shape, const Order& fastest, Index minimum_extent = 1) {
    Strides steps(shape.size());
    Index span = 1;
    for (const auto i : fastest) {
        steps[i] = span;
        const auto next = stride_product(span, std::max(minimum_extent, shape[i]));
        if (!next)
            return {};
        span = *next;
    }
    return steps;
}

Order
row_major(std::size_t rank) {
    Order order(rank);
    std::iota(order.rbegin(), order.rend(), 0);
    return order;
}

bool
contiguous(const Strides& shape, const Strides& steps) {
    if (std::ranges::find(shape, 0) != shape.end())
        return true;
    Index next = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        if (shape[i] == 1)
            continue;
        if (steps[i] != next)
            return false;
        const auto span = stride_product(next, shape[i]);
        if (!span)
            return false;
        next = *span;
    }
    return true;
}

// TensorIterator considers inputs in semantic operand order. A broadcast
// dimension abstains, so a later peer can resolve the axis order. This is
// deliberately not a comparator for std::sort: ties are only partial.
Order
iteration_order(const Strides& shape, std::span<const Strides> inputs) {
    const auto compare = [&](std::size_t a, std::size_t b) {
        for (const auto& steps : inputs) {
            if (!steps[a] || !steps[b])
                continue;
            if (steps[a] < steps[b])
                return -1;
            if (steps[a] > steps[b] || shape[a] > shape[b])
                return 1;
        }
        return 0;
    };
    Order order = row_major(shape.size());
    for (std::size_t i = 1; i < order.size(); ++i) {
        std::size_t slot = i;
        for (std::size_t j = i; j-- > 0;) {
            const auto a = order[j], b = order[slot];
            const int direction = compare(a, b);
            if (direction < 0)
                break;
            if (direction > 0) {
                std::swap(order[j], order[slot]);
                slot = j;
            }
        }
    }
    return order;
}

// preserve_format keeps the exact strides of a dense non-overlapping
// tensor. For a stepped or broadcast view, ATen's infer_dense_strides
// retains the iteration order, not necessarily logical row-major order.
std::optional<Strides>
clone_steps(const Strides& shape, const Strides& steps) {
    if (contiguous(shape, steps))
        return steps;
    const auto packed = pack(shape, iteration_order(shape, {&steps, 1}));
    if (!packed)
        return {};
    for (std::size_t i = 0; i < shape.size(); ++i)
        if (shape[i] > 1 && steps[i] != (*packed)[i])
            return packed;
    return steps;
}

// A view can repartition an adjacent run iff it preserves that run's
// volume. Its innermost step can be greater than one or even zero. This
// is the element-stride rule in ATen/TensorUtils.cpp::computeStride.
std::optional<Strides>
reshape_steps(const Strides& shape, const Strides& steps, const Strides& target) {
    if (shape.empty())
        return Strides(target.size(), 1);
    if (std::ranges::find(shape, 0) != shape.end())
        return shape == target ? std::optional<Strides>{steps}
                               : pack(target, row_major(target.size()));
    Strides result(target.size());
    std::size_t remaining = target.size();
    std::size_t end = shape.size();
    while (end) {
        const Index base = steps[end - 1];
        Index volume = shape[--end];
        while (end) {
            if (shape[end - 1] != 1 && stride_product(volume, base) != steps[end - 1])
                break;
            const auto larger = stride_product(volume, shape[--end]);
            if (!larger)
                return {};
            volume = *larger;
        }
        Index consumed = 1;
        while (remaining && (consumed < volume || target[remaining - 1] == 1)) {
            const auto step = stride_product(consumed, base);
            const auto larger = stride_product(consumed, target[--remaining]);
            if (!step || !larger)
                return {};
            result[remaining] = *step;
            consumed = *larger;
        }
        if (consumed != volume)
            return {};
    }
    if (remaining)
        return {};
    return result;
}

std::optional<Strides>
expand_steps(const Strides& shape, const Strides& steps, const Strides& target) {
    if (shape.size() > target.size())
        return {};
    Strides result(target.size(), 0);
    if (shape.empty())
        return result;
    const auto added = target.size() - shape.size();
    for (std::size_t i = target.size(); i-- > 0;) {
        if (i < added) {
            if (target[i] == 1) {
                const auto step = stride_product(result[i + 1], target[i + 1]);
                if (!step)
                    return {};
                result[i] = *step;
            }
        } else if (target[i] == shape[i - added])
            result[i] = steps[i - added];
        else if (shape[i - added] != 1)
            return {};
    }
    return result;
}

bool
one_of(std::string_view name, std::initializer_list<std::string_view> names) {
    return std::ranges::find(names, name) != names.end();
}

std::optional<Strides>
pointwise_steps(
    const ValueType& type,
    const Term& term,
    std::span<const RefinedType* const> inputs,
    Inputs operands,
    std::size_t arity
) {
    const auto target = sizes(type);
    if (!target)
        return {};
    std::array<Strides, 3> local;
    std::vector<Strides> wide;
    if (arity > local.size())
        wide.resize(arity);
    auto layouts = wide.empty() ? std::span<Strides>(local) : std::span<Strides>(wide);
    const auto names = parameter_names(term);
    std::size_t count = 0;
    bool same_shape = true;
    for (std::size_t port = 0; port < arity; ++port) {
        const auto name = port < names.size() ? names[port] : port ? "other" : "input";
        const auto index = option_slot(inputs.size(), term.attributes, port, name);
        if (!index && port >= input_prefix(term.op))
            continue;
        if (!index)
            return {};
        const RefinedType& input = *inputs[*index];
        if (operands[*index].scalar || (input.type.shape && input.type.shape->empty())) {
            same_shape = false;
            continue;
        }
        const auto shape = sizes(input.type);
        if (!shape
            || !input.dense_input_strides
            || input.dense_input_strides->size() != shape->size()
            || shape->size() > target->size())
            return {};
        const auto& steps = *input.dense_input_strides;
        auto& expanded = layouts[count++];
        if (*shape == *target) {
            expanded = steps;
            continue;
        }
        same_shape = false;
        expanded.resize(target->size(), 0);
        const std::size_t offset = target->size() - shape->size();
        for (std::size_t i = 0; i < shape->size(); ++i) {
            if ((*shape)[i] == (*target)[offset + i])
                expanded[offset + i] = steps[i];
            else if ((*shape)[i] != 1)
                return {};
        }
    }
    if (!count)
        return {};
    const auto views = std::span<const Strides>(layouts).first(count);
    // TensorIterator's same-shape fast path is also observable through
    // stride() on singleton dimensions, where several layouts are contiguous.
    if (same_shape) {
        if (std::ranges::all_of(views, [&](const auto& steps) {
                return contiguous(*target, steps);
            }))
            return pack(*target, row_major(target->size()));
        if (std::ranges::all_of(views.subspan(1), [&](const Strides& layout) {
                return layout == layouts[0];
            }))
            return clone_steps(*target, layouts[0]);
    }
    const Order order = iteration_order(*target, views);
    // The row-major allocator treats an empty axis as unit extent. The
    // explicit permuted output map instead accumulates the actual volume.
    return pack(*target, order, std::ranges::is_sorted(order, std::greater<>{}) ? 1 : 0);
}

} // namespace

std::optional<Strides>
dense_strides(const ValueType& type) {
    const auto shape = sizes(type);
    if (!shape)
        return {};
    Order order = row_major(shape->size());
    if (type.layout == "channels_last" || type.layout == "channels_last_3d") {
        if (shape->size() != (type.layout == "channels_last" ? 4u : 5u))
            return {};
        std::rotate(order.begin(), order.end() - 2, order.end() - 1);
    }
    return pack(*shape, order);
}

std::optional<Order>
squeezed_axes(const Shape& shape, Inputs dims) {
    if (shape.empty())
        return Order{};
    const auto selected = dims.empty() ? std::optional<Order>{Order{}} : axes(shape.size(), dims);
    if (!selected)
        return {};
    Order retained;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (dims.empty() || std::ranges::find(*selected, i) != selected->end()) {
            const auto size = number(shape[i]);
            if (!size)
                return {};
            if (*size == 1)
                continue;
        }
        retained.push_back(i);
    }
    return retained;
}

void
transfer_strides(
    RefinedType& value,
    const Term& term,
    Inputs operands,
    std::span<const RefinedType* const> inputs,
    const std::unordered_map<Id, const Term*>& terms,
    const Member* member
) {
    const auto& op = term.op;
    if (value.tensor == false
        || term.effect == Effect::Write
        || term.attributes.contains("starred"))
        return;
    const auto& source = *inputs[data_slot(term)];
    const std::string_view operation =
        op == "call_module" && member ? module_op(member->target) : std::string_view(op);
    if (one_of(
            operation,
            {"softmax",
             "log_softmax",
             "matmul",
             "mm",
             "bmm",
             "addmm",
             "baddbmm",
             "linear",
             "embedding",
             "layer_norm"}
        )) {
        value.dense_input_strides = dense_strides(value.type);
        return;
    }
    if (const auto arity = pointwise_inputs(operation)) {
        value.dense_input_strides = pointwise_steps(value.type, term, inputs, operands, arity);
        if (value.type.layout.empty() && std::ranges::any_of(inputs, [](const auto* input) {
                return input->type.layout == "strided"
                       || input->type.layout.starts_with("channels_last");
            }))
            value.type.layout = "strided";
        return;
    }
    const bool selection = op == "getitem" && source.tensor != false;
    const bool identity = op == "detach" || operation == "identity";
    const bool reshape = op == "reshape"
                         || op == "reshape_as"
                         || op == "flatten"
                         || op == "view"
                         || op == "view_as"
                         || op == "unflatten";
    const bool transpose = op == "transpose" || op == "permute" || op == "t" || op == "movedim";
    const bool adjust = op == "squeeze"
                        || op == "unsqueeze"
                        || op == "expand"
                        || op == "expand_as"
                        || op == "select"
                        || op == "narrow";
    const bool reinterpret = op == "view_as_real"
                             || op == "view_as_complex"
                             || op == "real"
                             || op == "imag"
                             || (op == "view" && one_of(option(term, "name"), {"real", "imag"}));
    const bool cast = op == "to"
                      || op == "type_as"
                      || op == "cpu"
                      || op == "cuda"
                      || op == "npu"
                      || op == "xpu"
                      || op == "mps"
                      || op == "hpu"
                      || op == "mlu"
                      || op == "musa"
                      || op == "half"
                      || op == "float"
                      || op == "bfloat16"
                      || op == "double"
                      || op == "long"
                      || op == "int"
                      || op == "bool";
    if (value.type.layout.empty()
        && (selection
            || transpose
            || adjust
            || reshape
            || reinterpret
            || ((identity || cast || preserves_extents(op)) && source.type.layout == "strided")))
        value.type.layout = "strided";
    if (selection || !source.dense_input_strides)
        return;
    const auto& steps = *source.dense_input_strides;
    if (identity) {
        value.dense_input_strides = steps;
        return;
    }
    if (op == "slice") {
        if (const auto slice = tensor_slice(term, operands); slice && slice->dim < steps.size()) {
            if (const auto step = stride_product(steps[slice->dim], slice->step)) {
                value.dense_input_strides = steps;
                value.dense_input_strides->at(slice->dim) = *step;
            }
        }
        return;
    }
    if (reinterpret) {
        if (op == "view_as_complex") {
            if (steps.empty() || steps.back() != 1)
                return;
            Strides result(steps.begin(), steps.end() - 1);
            for (auto& step : result) {
                if (step % 2)
                    return;
                step /= 2;
            }
            value.dense_input_strides = std::move(result);
        } else if (
            op == "view_as_real"
            || op == "imag"
            || option(term, "name") == "imag"
            || source.type.dtype.starts_with("complex")
            || terms.at(term.inputs.front())->op == "view_as_complex"
        ) {
            Strides result;
            for (const auto step : steps) {
                const auto scaled = stride_product(step, 2);
                if (!scaled)
                    return;
                result.push_back(*scaled);
            }
            if (op == "view_as_real")
                result.push_back(1);
            value.dense_input_strides = std::move(result);
        } else if (!source.type.dtype.empty())
            value.dense_input_strides = steps;
        return;
    }
    if (!reshape && !transpose && !adjust && !cast && op != "clone" && op != "contiguous")
        return;
    const auto shape = sizes(source.type);
    const auto target = sizes(value.type);
    if (!shape || !target || shape->size() != steps.size())
        return;
    auto& out = value.dense_input_strides;
    const auto dim = [&](std::size_t position, std::string_view key, std::size_t rank) {
        const auto slot = option_slot(operands.size(), term.attributes, position, key);
        return slot && operands[*slot].scalar ? axis(rank, *operands[*slot].scalar) : std::nullopt;
    };
    if (transpose || op == "squeeze" || (op == "view" && term.attributes.contains("name"))) {
        const auto order = op == "squeeze" ? squeezed_axes(*source.type.shape, operands.subspan(1))
                                           : permutation(term, steps.size(), operands);
        if (order && order->size() == target->size()) {
            out.emplace();
            for (const auto i : *order)
                out->push_back(steps[i]);
        }
    } else if (op == "unsqueeze") {
        if (const auto i = dim(1, "dim", target->size())) {
            const auto step = *i == steps.size() ? std::optional<Index>{1}
                                                 : stride_product(steps[*i], (*shape)[*i]);
            if (step) {
                out = steps;
                out->insert(out->begin() + *i, *step);
            }
        }
    } else if (op == "narrow")
        out = steps;
    else if (op == "select") {
        if (const auto i = dim(1, "dim", steps.size())) {
            out = steps;
            out->erase(out->begin() + *i);
        }
    } else if (op == "expand" || op == "expand_as")
        out = expand_steps(*shape, steps, *target);
    else if (reshape) {
        out = reshape_steps(*shape, steps, *target);
        if (!out && op != "view" && op != "view_as")
            out = dense_strides(value.type);
    } else if (op == "contiguous") {
        if (value.contiguous == true && contiguous(*shape, steps))
            out = steps;
    } else {
        if (const auto format = option_slot(
                operands.size(),
                term.attributes,
                std::string_view::npos,
                "memory_format"
            );
            format && terms.at(term.inputs[*format])->target != "torch.preserve_format")
            return;
        // A no-op cast can keep a stepped view while a copy densifies it.
        // Emit an exact cast stride only when both outcomes agree.
        const auto packed = clone_steps(*shape, steps);
        if (!cast || packed == steps)
            out = packed;
    }
}

} // namespace proofline::semantics::refinement
