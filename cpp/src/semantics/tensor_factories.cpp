#include "placement_literals.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/literals.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::semantics::refinement {
namespace {

using Inputs = std::span<const TensorFacts>;

// Keep symbolic bounds in the same integer algebra as tensor extents.
// The signed endpoints can be farther apart than INT64_MAX.
std::optional<std::string>
extent(std::string_view start, std::string_view end, std::string_view step) {
    if (start.empty() || end.empty() || step.empty())
        return {};
    const auto first = integer(start), last = integer(end), stride = integer(step);
    if (stride == 0)
        return {};
    if (first && last && stride) {
        if ((*last < *first && *stride > 0) || (*last > *first && *stride < 0))
            return {};
        const auto a = static_cast<std::uint64_t>(*first);
        const auto b = static_cast<std::uint64_t>(*last);
        const auto c = static_cast<std::uint64_t>(*stride);
        const auto delta = *stride < 0 ? a - b : b - a;
        const auto width = *stride < 0 ? -c : c;
        return std::to_string(delta / width + (delta % width != 0));
    }
    if (const auto a = number(start), b = number(end), c = number(step); a && b && c && *c != 0.) {
        const double count = std::ceil((*b - *a) / *c);
        if (count >= 0. && count < 0x1p63)
            return std::to_string(static_cast<std::int64_t>(count));
        return {};
    }
    if (!stride)
        return {};
    if (*stride < 0)
        std::swap(start, end);
    if (start == "0" && (*stride == 1 || *stride == -1))
        return std::string(end);
    const auto distance = "(" + std::string(end) + ")-(" + std::string(start) + ")";
    if (*stride == 1 || *stride == -1)
        return simplify_dimension(distance);
    const auto magnitude = *stride < 0 ? step.substr(1) : step;
    return simplify_dimension("ceildiv(" + distance + "," + std::string(magnitude) + ")");
}

struct Arguments {
    const Term& term;
    Inputs inputs;
    ParameterNames names;
    std::size_t positional;

    [[nodiscard]] std::string_view
    scalar(std::string_view key, std::string_view fallback = {}) const {
        const auto it = std::ranges::find(names, key);
        const auto position = it == names.end() ? key.npos : std::size_t(it - names.begin());
        if (const auto index = option_slot(inputs.size(), term.attributes, position, key)) {
            const auto& value = inputs[*index].scalar;
            return value ? std::string_view(*value) : std::string_view{};
        }
        return find_option(term, key).value_or(fallback);
    }

    [[nodiscard]] std::optional<Shape>
    shape() const {
        const bool method = term.op.starts_with("new_");
        const auto offset = static_cast<std::size_t>(method);
        const bool variadic = !method && term.op != "full" && term.op != "randint";
        if (variadic && positional > 1) {
            Shape sizes;
            sizes.reserve(positional);
            for (const auto& input : inputs.first(positional)) {
                if (!input.scalar)
                    return {};
                sizes.push_back(*input.scalar);
            }
            return sizes;
        }
        const auto size =
            term.op == "randint"
                ? static_cast<std::size_t>(std::ranges::find(names, "size") - names.begin())
                : offset;
        if (const auto index = option_slot(inputs.size(), term.attributes, size, "size")) {
            const auto& input = inputs[*index];
            if (input.dimensions)
                return input.dimensions;
            if (variadic && input.scalar)
                return Shape{*input.scalar};
            return {};
        }
        if (const auto sizes = find_option(term, "size"))
            return dimension_list(*sizes);
        return dimension_list(option(term, "shape"));
    }
};

} // namespace

bool
factory(std::string_view op) {
    static constexpr std::string_view names[]{
        "arange",
        "linspace",
        "logspace",
        "randperm",
        "eye",
        "zeros",
        "ones",
        "empty",
        "full",
        "rand",
        "randn",
        "randint",
        "new_empty",
        "new_zeros",
        "new_ones",
        "new_full"
    };
    return std::ranges::find(names, op) != std::end(names);
}

TensorFacts
factory_facts(const Term& term, Inputs inputs) {
    const std::string_view names = option(term, "keywords");
    const std::size_t keywords = names.empty() ? 0 : 1 + std::ranges::count(names, ',');
    if (keywords > inputs.size())
        return {};
    Arguments args{
        term,
        inputs,
        parameter_names(term.op, inputs.size(), term.attributes),
        inputs.size() - keywords
    };
    TensorFacts result;
    ValueType& type = result.type;
    const auto& op = term.op;
    if (op == "arange") {
        const auto start = args.scalar("start", "0");
        const auto end = args.scalar("end");
        const auto step = args.scalar("step", "1");
        if (auto count = extent(start, end, step)) {
            type.shape = Shape{std::move(*count)};
            const auto integral = [](std::string_view value) {
                return integer(value).has_value() || !number(value);
            };
            if (integral(start) && integral(end) && integral(step))
                type.dtype = "int64";
        }
    } else if (op == "linspace" || op == "logspace" || op == "randperm") {
        const auto size = args.scalar(op == "randperm" ? "n" : "steps");
        if (!size.empty())
            type.shape = Shape{std::string(size)};
        if (op == "randperm")
            type.dtype = "int64";
    } else if (op == "eye") {
        const auto n = args.scalar("n");
        const auto m = args.scalar("m", n);
        if (!n.empty() && !m.empty())
            type.shape = Shape{std::string(n), std::string(m)};
    } else {
        type.shape = args.shape();
        if (op.starts_with("new_") && !inputs.empty()) {
            type.device = inputs.front().type.device;
            type.dtype = inputs.front().type.dtype;
        } else if (op == "randint")
            type.dtype = "int64";
        else if (op == "full") {
            const auto fill = args.scalar("fill_value");
            if (fill == "True" || fill == "False")
                type.dtype = "bool";
            else if (integer(fill))
                type.dtype = "int64";
        }
    }
    // The host's current default device and floating type are not facts
    // about the model. Explicit arguments are resolved by Flow at their use.
    if (const auto dtype = option(term, "dtype"); !dtype.empty() && dtype != "None")
        type.dtype = literal_dtype(dtype, false);
    if (const auto device = option(term, "device"); !device.empty() && device != "None")
        type.device = literal_device(device, false);
    if (!find_option(term, "out")
        && !find_option(term, "memory_format")
        && !find_option(term, "layout"))
        type.layout = "contiguous";
    return result;
}

} // namespace proofline::semantics::refinement
