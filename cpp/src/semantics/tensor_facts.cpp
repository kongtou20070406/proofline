#include "proofline/semantics/tensor_facts.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/selection.hpp"
#include "refinement_strides.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <numeric>
#include <string_view>

namespace proofline::semantics {

std::optional<Shape>
dimension_list(std::string_view value) {
    const auto trim = [](std::string_view text) {
        const auto start = text.find_first_not_of(" \t\r\n");
        return start == text.npos
                   ? std::string_view{}
                   : text.substr(start, text.find_last_not_of(" \t\r\n") + 1 - start);
    };
    value = trim(value);
    if (value.empty())
        return {};
    if (value == "None")
        return Shape{};
    if (value.starts_with("torch.Size(") && value.ends_with(')'))
        value = trim(value.substr(11, value.size() - 12));
    if (value.empty() || (value.front() != '(' && value.front() != '['))
        return Shape{simplify_dimension(value)};
    if (value.back() != (value.front() == '(' ? ')' : ']'))
        return Shape{simplify_dimension(value)};
    value = trim(value.substr(1, value.size() - 2));
    Shape result;
    std::size_t start = 0, depth = 0;
    for (std::size_t i = 0; i <= value.size(); ++i) {
        if (i == value.size() || (!depth && value[i] == ',')) {
            const auto part = trim(value.substr(start, i - start));
            if (!part.empty())
                result.push_back(simplify_dimension(part));
            else if (i != value.size())
                return {};
            start = i + 1;
        } else if (value[i] == '(' || value[i] == '[')
            ++depth;
        else if (value[i] == ')' || value[i] == ']') {
            if (!depth)
                return {};
            --depth;
        }
    }
    if (depth)
        return {};
    return result;
}

std::optional<Shape>
spatial_dimensions(std::string_view text, std::size_t rank) {
    auto dimensions = dimension_list(text);
    if (!dimensions || dimensions->empty())
        return {};
    if (dimensions->size() == 1)
        dimensions->resize(rank, dimensions->front());
    if (dimensions->size() != rank)
        return {};
    return dimensions;
}

namespace {
using Inputs = std::span<const TensorFacts>;
using Dims = std::span<const std::string>;

std::string
attr(const Attributes& attrs, std::string_view key, std::string fallback = {}) {
    const auto it = attrs.find(key);
    return it == attrs.end() ? std::move(fallback) : it->second;
}

template <class T>
std::optional<T>
number(std::string_view text) {
    if (text.empty())
        return {};
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error == std::errc{} && end == text.data() + text.size())
        return value;
    return {};
}

std::string
factor(const std::string& value) {
    return value.find_first_of(" +-*/%") == std::string::npos ? value : "(" + value + ")";
}

// Fold constants in the integer domain. Retain the product itself if its
// coefficient exceeds the host word size; the equation is still meaningful.
std::string
product(Dims dims, std::uint64_t coefficient = 1) {
    std::string symbols;
    for (const std::string& dim : dims) {
        const auto size = number<std::uint64_t>(dim);
        if (size && *size == 0)
            return "0";
        if (size && coefficient <= std::numeric_limits<std::uint64_t>::max() / *size)
            coefficient *= *size;
        else {
            if (!symbols.empty())
                symbols += "*";
            symbols += factor(dim);
        }
    }
    if (symbols.empty())
        return std::to_string(coefficient);
    return coefficient == 1 ? symbols : std::to_string(coefficient) + "*" + symbols;
}

std::optional<std::size_t>
axis(std::size_t rank, std::string_view s) {
    auto index = number<std::int64_t>(s);
    if (!index)
        return {};
    if (*index < 0)
        *index += static_cast<std::int64_t>(rank);
    if (*index < 0 || static_cast<std::size_t>(*index) >= rank)
        return {};
    return static_cast<std::size_t>(*index);
}

void
require_equal(TensorFacts& facts, const std::string& a, const std::string& b) {
    if (a != b)
        facts.constraints.push_back(a + " == " + b);
}

Shape
broadcast(TensorFacts& facts, Dims a, Dims b) {
    Shape result(std::max(a.size(), b.size()));
    for (std::size_t i = 1; i <= result.size(); ++i) {
        const std::string x = i > a.size() ? "1" : a[a.size() - i];
        const std::string y = i > b.size() ? "1" : b[b.size() - i];
        std::string& dim = result[result.size() - i];
        if (x == y || y == "1")
            dim = x;
        else if (x == "1")
            dim = y;
        else {
            facts.constraints.push_back("broadcastable(" + x + ", " + y + ")");
            // For a valid broadcast a known non-unit extent fixes the
            // result, including zero. The open axis must equal it or one.
            const auto left = number<std::size_t>(x);
            const auto right = number<std::size_t>(y);
            if (left && !right)
                dim = x;
            else if (right && !left)
                dim = y;
            else
                dim = "broadcast(" + x + ", " + y + ")";
        }
    }
    return result;
}

void
matmul(TensorFacts& result, Dims a, Dims b, std::string_view op) {
    const bool linear = op == "linear";
    const bool batched = op == "bmm" || op == "baddbmm";
    if (batched && (a.size() != 3 || b.size() != 3))
        return;
    if ((op == "mm" || op == "addmm") && (a.size() != 2 || b.size() != 2))
        return;
    if (a.empty() || b.empty() || (linear && b.size() > 2))
        return;
    const auto k = a.back();
    require_equal(result, k, linear || b.size() == 1 ? b.back() : b[b.size() - 2]);
    // Vector operands contribute a unit row/column for the contraction
    // but that dimension disappears from the observable result.
    Shape out;
    if (batched) {
        require_equal(result, a.front(), b.front());
        out.push_back(a.front());
    } else {
        out = broadcast(
            result,
            a.first(a.size() > 2 ? a.size() - 2 : 0),
            b.first(b.size() > 2 ? b.size() - 2 : 0)
        );
    }
    if (a.size() >= 2)
        out.push_back(a[a.size() - 2]);
    if (b.size() >= 2)
        out.push_back(linear ? b[0] : b.back());
    result.type.shape = out;
    out.push_back(k);
    result.flops = product(out, 2);
}

void
attention(TensorFacts& result, Dims q, Dims k, Dims v, bool grouped) {
    if (q.size() < 2 || k.size() < 2 || v.size() < 2)
        return;
    require_equal(result, q.back(), k.back());
    require_equal(result, k[k.size() - 2], v[v.size() - 2]);
    const std::size_t suffix = grouped ? 3 : 2;
    if (std::min({q.size(), k.size(), v.size()}) < suffix)
        return;
    Shape batch = broadcast(result, q.first(q.size() - suffix), k.first(k.size() - suffix));
    Shape out = broadcast(result, batch, v.first(v.size() - suffix));
    if (grouped) {
        const auto& heads = q[q.size() - 3];
        const auto& kv = k[k.size() - 3];
        require_equal(result, kv, v[v.size() - 3]);
        require_equal(result, simplify_dimension(factor(heads) + "%" + factor(kv)), "0");
        out.push_back(heads);
    }
    out.push_back(q[q.size() - 2]);
    out.push_back(v.back());
    result.type.shape = out;
    // Dense QK^T and P V only; a causal or sparse implementation may
    // realize a different amount of work. Normalization is separate.
    out.back() = k[k.size() - 2];
    if (q.back() == v.back()) {
        out.push_back(q.back());
        result.flops = product(out, 4);
    } else {
        out.push_back(q.back());
        result.flops = product(out, 2);
        out.back() = v.back();
        result.flops += " + " + product(out, 2);
    }
}

std::optional<Shape>
dimensions(Inputs args) {
    if (args.size() == 1 && args[0].dimensions)
        return args[0].dimensions;
    Shape dims;
    for (const auto& arg : args) {
        if (!arg.scalar)
            return {};
        dims.push_back(*arg.scalar);
    }
    return dims;
}

void
reshape(TensorFacts& result, Dims shape, Shape target) {
    auto inferred = std::find(target.begin(), target.end(), "-1");
    if (inferred != target.end()) {
        *inferred = "1";
        const std::string known = product(target);
        const std::string total = product(shape);
        const auto numerator = number<std::uint64_t>(total);
        const auto denominator = number<std::uint64_t>(known);
        if (known == "0" || std::find(target.begin(), target.end(), "-1") != target.end())
            return;
        if (numerator && denominator && *numerator % *denominator == 0) {
            *inferred = std::to_string(*numerator / *denominator);
        } else {
            *inferred = known == "1" ? total : factor(total) + "//" + factor(known);
            result.constraints.push_back(known + " > 0");
        }
    }
    require_equal(result, product(shape), product(target));
    result.type.shape = std::move(target);
}

const TensorFacts*
slot(Inputs args, const Attributes& attrs, std::size_t position, std::string_view key) {
    const auto index = option_slot(args.size(), attrs, position, key);
    return index ? &args[*index] : nullptr;
}

std::string
option(
    Inputs args,
    const Attributes& attrs,
    std::size_t position,
    std::string_view key,
    std::string fallback = {}
) {
    if (const auto* value = slot(args, attrs, position, key))
        return value->scalar.value_or("");
    if (const auto value = find_option(attrs, key))
        return std::string(*value);
    return fallback;
}

void
reduction(TensorFacts& result, Dims shape, Inputs args, const Attributes& attrs) {
    const bool trace = attrs.contains("trace.input_parents");
    std::optional<Shape> dims;
    if (const auto* arg = slot(args, attrs, 0, "dim"))
        dims = dimensions({arg, 1});
    else if (const auto dim = find_option(attrs, "dim"))
        dims = dimension_list(*dim);
    else if (const auto axes = find_option(attrs, "reduce_dims"))
        dims = dimension_list(*axes);
    else if (!trace)
        dims = Shape{};
    if (!dims)
        return;

    // The existing ATen tracer saves reduce_dims and the observed shape,
    // but usually omits keepdim. Only a rank-preserving reduction keeps axes.
    bool keep = trace && result.type.shape && result.type.shape->size() == shape.size();
    const auto setting = option(args, attrs, 1, "keepdim", keep ? "True" : "False");
    keep = setting == "True" || setting == "true" || setting == "1";
    if (!keep && setting != "False" && setting != "false" && setting != "0")
        return;
    std::vector<bool> reduced(shape.size(), dims->empty());
    for (const std::string& dim : *dims) {
        const auto i = axis(shape.size(), dim);
        if (!i || reduced[*i])
            return;
        reduced[*i] = true;
    }
    Shape out;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (!reduced[i])
            out.push_back(shape[i]);
        else if (keep)
            out.emplace_back("1");
    }
    result.type.shape = std::move(out);
}

// Pooling and convolution use the same sliding-window geometry. In ceil
// mode the last candidate is discarded when it starts in right padding;
// ceildiv(input + left_padding, stride) is that upper bound (ATen Pool.h).
std::string
window(
    const std::string& extent,
    const std::string& kernel,
    const std::string& stride,
    const std::string& padding,
    const std::string& dilation,
    bool ceil
) {
    if (stride == "1"
        && dilation == "1"
        && simplify_dimension("2*" + factor(padding) + "+1") == kernel)
        return extent;
    const auto span =
        factor(extent) + "+2*" + factor(padding) + "-" + factor(dilation) + "*(" + kernel + "-1)-1";
    if (!ceil)
        return simplify_dimension("(" + span + ")//" + factor(stride) + "+1");
    return simplify_dimension(
        "min(ceildiv("
        + span
        + ", "
        + stride
        + ")+1, ceildiv("
        + factor(extent)
        + "+"
        + factor(padding)
        + ", "
        + stride
        + "))"
    );
}

void
convolution(
    TensorFacts& facts,
    Dims x,
    const Attributes& config,
    std::size_t rank,
    bool transposed
) {
    const auto kernel = spatial_dimensions(attr(config, "kernel_size"), rank);
    const auto stride = spatial_dimensions(attr(config, "stride", "1"), rank);
    const auto dilation = spatial_dimensions(attr(config, "dilation", "1"), rank);
    std::string mode = attr(config, "padding", "0");
    if (mode == "valid" || mode == "'valid'" || mode == R"("valid")")
        mode = "0";
    const bool same = mode == "same" || mode == "'same'" || mode == R"("same")";
    const auto padding = spatial_dimensions(mode, rank);
    const auto extra = spatial_dimensions(attr(config, "output_padding", "0"), rank);
    const auto channels = attr(config, "out_channels");
    if ((x.size() != rank + 1 && x.size() != rank + 2)
        || channels.empty()
        || !kernel
        || !stride
        || !dilation
        || !padding
        || !extra)
        return;
    Shape out(x.begin(), x.end());
    const std::size_t c = x.size() - rank - 1;
    if (const auto channels_in = attr(config, "in_channels"); !channels_in.empty())
        require_equal(facts, x[c], channels_in);
    out[c] = channels;
    for (std::size_t i = 0; i < rank && !same; ++i) {
        const std::size_t j = c + 1 + i;
        if (transposed)
            out[j] = simplify_dimension(
                "("
                + x[j]
                + "-1)*"
                + factor((*stride)[i])
                + "-2*"
                + factor((*padding)[i])
                + "+"
                + factor((*dilation)[i])
                + "*("
                + (*kernel)[i]
                + "-1)+"
                + factor((*extra)[i])
                + "+1"
            );
        else
            out[j] = window(x[j], (*kernel)[i], (*stride)[i], (*padding)[i], (*dilation)[i], false);
    }
    facts.type.shape = out;
    const auto groups = attr(config, "groups", "1");
    if (groups.empty())
        return;
    if (groups != "1") {
        require_equal(facts, simplify_dimension(factor(x[c]) + "%" + factor(groups)), "0");
        require_equal(facts, simplify_dimension(factor(channels) + "%" + factor(groups)), "0");
    }
    // A transposed convolution scatters a kernel from each input point.
    if (transposed)
        out.assign(x.begin(), x.end());
    const auto& reduction = transposed ? channels : x[c];
    out.push_back(
        groups == "1" ? reduction : simplify_dimension(factor(reduction) + "//" + factor(groups))
    );
    out.insert(out.end(), kernel->begin(), kernel->end());
    facts.flops = product(out, 2);
}

void
pool(
    TensorFacts& facts,
    Dims x,
    const Attributes& attrs,
    Inputs args,
    std::size_t rank,
    bool adaptive,
    bool maximum,
    bool module
) {
    if (x.size() != rank + 1 && x.size() != rank + 2)
        return;
    const auto read = [&](std::size_t pos,
                          std::string_view key,
                          std::string fallback = {}) -> std::optional<Shape> {
        if (const auto* input = slot(args, attrs, pos, key); input && input->dimensions)
            return input->dimensions->size() == rank ? input->dimensions : std::nullopt;
        return spatial_dimensions(option(args, attrs, pos, key, std::move(fallback)), rank);
    };
    const auto off = x.size() - rank;
    Shape out(x.begin(), x.end());
    if (maximum
        && option(
               args,
               attrs,
               adaptive ? 1
               : module ? 4
                        : 5,
               "return_indices",
               "False"
           ) != "False")
        return;
    if (adaptive) {
        const auto size = read(0, "output_size");
        if (!size)
            return;
        for (std::size_t i = 0; i < rank; ++i)
            if ((*size)[i] != "None")
                out[off + i] = (*size)[i];
    } else {
        const auto kernel = read(0, "kernel_size");
        const auto stride = read(1, "stride", "None");
        const auto padding = read(2, "padding", "0");
        const auto dilation =
            maximum ? read(3, "dilation", "1") : std::optional<Shape>{Shape(rank, "1")};
        const auto ceil = option(args, attrs, maximum ? (module ? 5 : 4) : 3, "ceil_mode", "False");
        if (!kernel || !stride || !padding || !dilation || (ceil != "True" && ceil != "False"))
            return;
        for (std::size_t i = 0; i < rank; ++i)
            out[off + i] = window(
                x[off + i],
                (*kernel)[i],
                (*stride)[i] == "None" ? (*kernel)[i] : (*stride)[i],
                (*padding)[i],
                (*dilation)[i],
                ceil == "True"
            );
    }
    facts.type.shape = std::move(out);
}

void
flatten(TensorFacts& result, Dims shape, const std::string& first, const std::string& last) {
    const auto i = axis(shape.size(), first);
    const auto j = axis(shape.size(), last);
    if (shape.empty())
        result.type.shape = Shape{"1"};
    else if (i && j && *i <= *j) {
        Shape out(shape.begin(), shape.begin() + *i);
        out.push_back(product(shape.subspan(*i, *j - *i + 1)));
        out.insert(out.end(), shape.begin() + *j + 1, shape.end());
        result.type.shape = std::move(out);
    }
}

void
unflatten(TensorFacts& result, Dims shape, std::string_view dim, std::optional<Shape> sizes) {
    const auto index = axis(shape.size(), dim);
    if (!index || !sizes || sizes->empty())
        return;
    reshape(result, shape.subspan(*index, 1), std::move(*sizes));
    if (!result.type.shape)
        return;
    auto& out = *result.type.shape;
    out.insert(out.begin(), shape.begin(), shape.begin() + *index);
    out.insert(out.end(), shape.begin() + *index + 1, shape.end());
}

bool
matches(std::string_view value, std::initializer_list<std::string_view> names) {
    return std::find(names.begin(), names.end(), value) != names.end();
}

void
pixel_shuffle(TensorFacts& result, const ValueType& input, const std::string& scale, bool inverse) {
    if (!input.shape || input.shape->size() < 3 || scale.empty())
        return;
    const auto value = number<std::int64_t>(scale);
    if (!value || *value <= 0) {
        result.constraints.push_back(factor(scale) + " > 0");
        if (value)
            return;
    }
    // Both operations permute the same elements across the final C,H,W axes.
    // PyTorch's CPU unshuffle returns a clone before resizing empty inputs.
    Shape out = *input.shape;
    result.flops = "0";
    if (scale != "1"
        && !(inverse && input.device == "cpu" && std::ranges::find(out, "0") != out.end())) {
        const auto square = simplify_dimension(factor(scale) + "**2");
        for (std::size_t i = out.size() - 3; i < out.size(); ++i) {
            const bool channel = i == out.size() - 3;
            const auto& ratio = channel ? square : scale;
            if (channel != inverse) {
                const auto divisor = factor(ratio);
                require_equal(result, simplify_dimension(factor(out[i]) + "%" + divisor), "0");
                out[i] = simplify_dimension(factor(out[i]) + "//" + divisor);
            } else {
                out[i] = product(Shape{ratio, out[i]});
            }
        }
    }
    result.type.shape = std::move(out);
}

void
module(TensorFacts& result, const Member& member, const ValueType& input) {
    const Shape& shape = *input.shape;
    const std::string_view name = module_op(member.target);
    const Attributes& attrs = member.attributes;
    if ((name == "linear" || name == "lazy_linear")
        && !semantics::option(attrs, "out_features").empty()
        && !shape.empty()) {
        const auto in = semantics::option(attrs, "in_features");
        const Shape weights{attrs.at("out_features"), in.empty() ? shape.back() : std::string(in)};
        matmul(result, shape, weights, "linear");
    } else if (const auto conv = convolution_kind(name)) {
        convolution(result, shape, attrs, conv->rank, conv->transposed);
    } else if (name == "flatten") {
        flatten(result, shape, attr(attrs, "start_dim", "1"), attr(attrs, "end_dim", "-1"));
    } else if (name == "unflatten") {
        unflatten(
            result,
            shape,
            attr(attrs, "dim"),
            dimension_list(attr(attrs, "unflattened_size"))
        );
    } else if (name == "pixel_shuffle" || name == "pixel_unshuffle") {
        const bool inverse = name == "pixel_unshuffle";
        pixel_shuffle(
            result,
            input,
            attr(attrs, inverse ? "downscale_factor" : "upscale_factor"),
            inverse
        );
    } else if (const auto p = pooling_kind(name)) {
        pool(result, shape, attrs, {}, p->rank, p->adaptive, p->maximum, true);
    } else if (name == "embedding" && !semantics::option(attrs, "embedding_dim").empty()) {
        result.type.shape = Shape(shape.begin(), shape.end());
        result.type.shape->push_back(attrs.at("embedding_dim"));
        if (const auto weight = module_state(member, "weight")) {
            result.type.dtype = weight->dtype;
            result.type.device = weight->device;
        }
    } else if (refinement::preserves_extents(name)) {
        result.type.shape = Shape(shape.begin(), shape.end());
        if (name == "identity")
            result.flops = "0";
    }
}

std::string
tuple(Dims dims) {
    std::string text = "(";
    for (const auto& dim : dims)
        text += dim + ",";
    return text + ")";
}

void
functional_convolution(TensorFacts& result, const Term& term, Inputs inputs) {
    const auto* x = slot(inputs, term.attributes, 0, "input");
    if (!x || !x->type.shape)
        return;
    const auto spec = convolution_spec(term, inputs);
    if (!spec)
        return;
    convolution(result, *x->type.shape, spec->attributes, spec->kind.rank, spec->kind.transposed);
    result.type.dtype = x->type.dtype;
    result.type.device = x->type.device;
}

std::optional<std::string>
scalar_arithmetic(std::string_view op, const std::string& a, const std::string& b) {
    std::string_view symbol;
    if (op == "add")
        symbol = "+";
    else if (op == "sub")
        symbol = "-";
    else if (op == "mul")
        symbol = "*";
    else if (op == "floor_divide" || op == "floordiv")
        symbol = "//";
    else if (op == "mod")
        symbol = "%";
    else
        return {};
    return simplify_dimension(factor(a) + std::string(symbol) + factor(b));
}

std::optional<std::string>
scalar_comparison(std::string_view op, std::string_view a, std::string_view b) {
    const auto lhs = number<std::int64_t>(a), rhs = number<std::int64_t>(b);
    if (!lhs || !rhs || !is_comparison(op))
        return {};
    const bool match = op == "eq"   ? *lhs == *rhs
                       : op == "ne" ? *lhs != *rhs
                       : op == "lt" ? *lhs < *rhs
                       : op == "le" ? *lhs <= *rhs
                       : op == "gt" ? *lhs > *rhs
                                    : *lhs >= *rhs;
    return match ? "1" : "0";
}

void
binary(TensorFacts& result, const std::string& op, const TensorFacts& a, const TensorFacts& b) {
    if (op == "add" && a.dimensions && b.dimensions) {
        result.dimensions = a.dimensions;
        result.dimensions
            ->insert(result.dimensions->end(), b.dimensions->begin(), b.dimensions->end());
        return;
    }
    if (a.scalar && b.scalar) {
        result.scalar = scalar_arithmetic(op, *a.scalar, *b.scalar);
        if (!result.scalar)
            result.scalar = scalar_comparison(op, *a.scalar, *b.scalar);
        return;
    }
    if (a.type.shape && b.type.shape) {
        result.type.shape = broadcast(result, *a.type.shape, *b.type.shape);
        if (a.type.dtype != b.type.dtype)
            result.type.dtype.clear();
    } else if (a.type.shape && b.scalar)
        result.type.shape = a.type.shape;
    else if (a.scalar && b.type.shape) {
        result.type = b.type;
        result.type.layout.clear();
    }
    if (result.type.shape && matches(op, {"mul", "add", "sub", "div"}))
        result.flops = product(*result.type.shape);
}

// Unlike unary activations, selectors and tensor-valued clamp bounds can
// introduce broadcast axes. Scalar options (e.g. alpha) are not tensor ports.
void
pointwise(TensorFacts& result, const Term& term, Inputs inputs) {
    const std::size_t arity = pointwise_inputs(term.op);
    const auto names = parameter_names(term);
    if (arity > names.size() || (term.op == "where" && inputs.size() != 3))
        return;
    const auto required = input_prefix(term.op);
    bool typed = false;
    Shape combined;
    for (std::size_t port = 0; port < arity; ++port) {
        const auto* arg = slot(inputs, term.attributes, port, names[port]);
        if (!arg) {
            if (port < required)
                return;
            continue;
        }
        if (arg->scalar)
            continue;
        if (!arg->type.shape)
            return;
        combined = broadcast(result, combined, *arg->type.shape);
        if (names[port] == "condition" || names[port] == "mask")
            continue;
        if (!typed) {
            result.type.dtype = arg->type.dtype;
            result.type.device = arg->type.device;
            typed = true;
        } else if (result.type.dtype != arg->type.dtype)
            result.type.dtype.clear();
    }
    if (typed)
        result.type.shape = std::move(combined);
}

void
combine(TensorFacts& result, const Term& term, Inputs inputs) {
    const bool stack = term.op == "stack";
    const auto empty_vector = [](const TensorFacts& value) {
        return value.type.shape
               && value.type.shape->size() == 1
               && value.type.shape->front() == "0";
    };
    const auto first = stack ? inputs.begin() : std::ranges::find_if_not(inputs, empty_vector);
    if (first == inputs.end()) {
        result.type = inputs.front().type;
        return;
    }
    if (!first->type.shape)
        return;
    Shape shape = *first->type.shape;
    const auto dim = axis(shape.size() + stack, find_option(term, "dim").value_or("0"));
    if (!dim)
        return;
    std::string dtype = first->type.dtype;
    for (auto it = inputs.begin(); it != inputs.end(); ++it) {
        if (it->type.dtype != dtype)
            dtype.clear();
        if (it == first || (!stack && empty_vector(*it)))
            continue;
        if (!it->type.shape || it->type.shape->size() != shape.size())
            return;
        for (std::size_t j = 0; j < shape.size(); ++j) {
            const auto& extent = (*it->type.shape)[j];
            if (!stack && j == *dim)
                shape[j] = simplify_dimension(shape[j] + "+" + extent);
            else
                require_equal(result, shape[j], extent);
        }
    }
    if (stack)
        shape.insert(shape.begin() + *dim, std::to_string(inputs.size()));
    result.type = {std::move(shape), std::move(dtype), first->type.device, "contiguous"};
}

// A dimension map zips shape vectors and broadcasts scalar operands over
// their axes. Predicates compare ordinal values, not the tensor data; an
// unresolved comparison leaves the projection open until the next link.
std::optional<std::string>
axis_operation(std::string_view op, std::span<const std::string* const> values) {
    const auto& a = *values.front();
    const auto number_at = [&](std::size_t i) { return number<std::int64_t>(*values[i]); };
    if (op == "where" && values.size() == 3) {
        if (const auto test = number_at(0))
            return *values[*test ? 1 : 2];
        return {};
    }
    if (op == "and" || op == "or") {
        for (std::size_t i = 0; i < values.size(); ++i) {
            const auto v = number_at(i);
            if (!v)
                return {};
            if ((*v != 0) == (op == "or"))
                return *values[i];
        }
        return *values.back();
    }
    if (op == "in" || op == "not_in") {
        if (!number_at(0))
            return {};
        for (std::size_t i = 1; i < values.size(); ++i) {
            if (!number_at(i))
                return {};
            if (a == *values[i])
                return op == "in" ? "1" : "0";
        }
        return op == "in" ? "0" : "1";
    }
    if (op == "neg")
        return simplify_dimension("-" + factor(a));
    if (op == "not" && number_at(0))
        return *number_at(0) ? "0" : "1";
    if (values.size() != 2)
        return {};
    const auto& b = *values[1];
    if (op == "collect")
        return b;
    if (auto result = scalar_arithmetic(op, a, b))
        return result;
    return scalar_comparison(op, a, b);
}

TensorFacts
map_axes(const Term& term, Inputs inputs) {
    TensorFacts result;
    if (inputs.empty())
        return result;
    if (term.op == "shape_rank" || term.op == "shape_indices") {
        if (!inputs.front().dimensions)
            return result;
        const auto rank = inputs.front().dimensions->size();
        if (term.op == "shape_rank") {
            result.scalar = std::to_string(rank);
            return result;
        }
        std::string start = "0";
        if (attr(term.attributes, "bound") == "range") {
            // Only index-aligned ranges can read the entire source shape:
            // range(rank), range(0,rank), or range(-rank,0).
            if (inputs.size() < 2 || !inputs.back().scalar)
                return {};
            if (inputs.size() > 2)
                start = inputs[1].scalar.value_or("");
            const auto& stop = *inputs.back().scalar;
            if (!(start == "0" && stop == std::to_string(rank))
                && !(start == "-" + std::to_string(rank) && stop == "0"))
                return {};
        } else if (inputs.size() > 1) {
            if (!inputs[1].scalar)
                return {};
            start = *inputs[1].scalar;
        }
        result.dimensions.emplace();
        for (std::size_t i = 0; i < rank; ++i)
            result.dimensions->push_back(
                start == "0" ? std::to_string(i)
                             : simplify_dimension(factor(start) + "+" + std::to_string(i))
            );
        return result;
    }
    std::optional<std::size_t> rank;
    for (const auto& input : inputs) {
        if (input.dimensions) {
            if (rank && *rank != input.dimensions->size())
                return {};
            rank = input.dimensions->size();
        } else if (!input.scalar)
            return {};
    }
    const std::string op = attr(term.attributes, "operation");
    std::vector<const std::string*> values(inputs.size());
    if (rank)
        result.dimensions.emplace();
    for (std::size_t i = 0; i < rank.value_or(1); ++i) {
        for (std::size_t j = 0; j < inputs.size(); ++j)
            values[j] = inputs[j].dimensions ? &(*inputs[j].dimensions)[i] : &*inputs[j].scalar;
        auto value = axis_operation(op, values);
        if (!value)
            return {};
        if (rank)
            result.dimensions->push_back(std::move(*value));
        else
            result.scalar = std::move(value);
    }
    return result;
}

TensorFacts
derive(const Term& term, Inputs operands, const Member* member) {
    TensorFacts result;
    result.type = term.type;
    const std::string& op = term.op;
    const auto& attrs = term.attributes;
    if (op == "argument")
        return result;
    if (op == "shape_map" || op == "shape_indices" || op == "shape_rank")
        return map_axes(term, operands);
    if (op == "parameter" || op == "member" || op == "buffer") {
        if (member && member->type.shape)
            result.type = member->type;
        if (member && !result.type.shape && member->attributes.contains("value"))
            result.scalar = member->attributes.at("value");
        return result;
    }
    if (op == "constant") {
        const auto kind = attr(attrs, "kind");
        if (attrs.contains("value") && matches(kind, {"int", "float", "bool", ""}))
            result.scalar = attrs.at("value");
        return result;
    }
    if (op == "tuple" || op == "list") {
        // A shape argument may be passed as a tuple instead of variadically.
        // A tuple literal, in contrast, preserves each level of nesting.
        if (operands.size() != 1 || !operands.front().dimensions)
            result.dimensions = dimensions(operands);
        return result;
    }
    if (op == "shape_sequence" && operands.size() == 1) {
        result.dimensions = operands.front().dimensions;
        return result;
    }
    if (op == "loop_arg" && operands.size() == 2) {
        result.type = operands.back().type;
        return result;
    }
    if (op == "phi" || op == "loop_result") {
        if (op == "phi" && operands.size() == 3 && operands.front().scalar) {
            const auto& test = *operands.front().scalar;
            if (matches(test, {"1", "0", "True", "False"})) {
                const auto& value = operands[test == "1" || test == "True" ? 1 : 2];
                return {.type = value.type, .dimensions = value.dimensions, .scalar = value.scalar};
            }
        }
        if (operands.size() == 3 && operands[1].type == operands[2].type)
            result.type = operands[1].type;
        return result;
    }
    if (attrs.contains("starred") || attr(attrs, "keywords").find("**") != std::string::npos)
        return result;
    if (refinement::factory(op))
        return refinement::factory_facts(term, operands);
    if (operands.empty())
        return result;
    if (op == "stack" || op == "cat") {
        if (operands.front().type.shape)
            combine(result, term, operands);
        return result;
    }
    if (op == "scaled_dot_product_attention") {
        const auto* q = slot(operands, attrs, 0, "query");
        const auto* k = slot(operands, attrs, 1, "key");
        const auto* v = slot(operands, attrs, 2, "value");
        const auto grouped = option(operands, attrs, 7, "enable_gqa", "False");
        if (q
            && k
            && v
            && q->type.shape
            && k->type.shape
            && v->type.shape
            && (grouped == "True" || grouped == "False")) {
            attention(result, *q->type.shape, *k->type.shape, *v->type.shape, grouped == "True");
            result.type.dtype = q->type.dtype;
            result.type.device = q->type.device;
        }
        return result;
    }
    if (op == "addmm" || op == "baddbmm") {
        const auto* left = slot(operands, attrs, 1, op == "addmm" ? "mat1" : "batch1");
        const auto* right = slot(operands, attrs, 2, op == "addmm" ? "mat2" : "batch2");
        if (left && right && left->type.shape && right->type.shape) {
            matmul(result, *left->type.shape, *right->type.shape, op);
            result.type.dtype = left->type.dtype;
            result.type.device = left->type.device;
            const auto* bias = slot(operands, attrs, 0, "input");
            if (bias && bias->type.shape && result.type.shape) {
                // Bias may expand into the product, never vice versa.
                const auto& output = *result.type.shape;
                const auto combined = broadcast(result, *bias->type.shape, output);
                if (combined.size() > output.size())
                    require_equal(
                        result,
                        std::to_string(combined.size()),
                        std::to_string(output.size())
                    );
                else
                    for (std::size_t i = 0; i < output.size(); ++i)
                        require_equal(result, combined[i], output[i]);
            }
        }
        return result;
    }
    const auto source = term.inputs.size() == operands.size()
                            ? data_slot(term)
                            : option_slot(operands.size(), attrs, 0, "input").value_or(0);
    if (source >= operands.size())
        return result;
    const TensorFacts& x = operands[source];
    const Inputs args = operands.subspan(1);
    if (op == "embedding") {
        // ATen takes weight first; functional.embedding takes indices first.
        const auto names = parameter_names(term);
        const auto* indices = slot(operands, attrs, names.front() == "input" ? 0 : 1, "input");
        const auto* weights = slot(operands, attrs, names.front() == "weight" ? 0 : 1, "weight");
        if (weights) {
            result.type.dtype = weights->type.dtype;
            result.type.device = weights->type.device;
            if (indices
                && indices->type.shape
                && weights->type.shape
                && weights->type.shape->size() == 2) {
                result.type.shape = indices->type.shape;
                result.type.shape->push_back(weights->type.shape->back());
            }
        }
        if (indices && result.type.device.empty())
            result.type.device = indices->type.device;
        return result;
    }
    if (op == "convolution" || convolution_kind(op)) {
        functional_convolution(result, term, operands);
        return result;
    }
    if (matches(
            op,
            {"where", "clamp", "clamp_min", "clamp_max", "addcmul", "addcdiv", "masked_fill"}
        )) {
        pointwise(result, term, operands);
        return result;
    }
    if (op == "view_as_complex"
        || op == "view_as_real"
        || op == "real"
        || op == "imag"
        || (op == "view" && matches(attr(attrs, "name"), {"real", "imag"}))) {
        result.type.device = x.type.device;
        result.type.layout = "strided";
        const auto dtype = element_name(x.type.dtype);
        if (op == "view_as_complex") {
            if (x.type.shape && !x.type.shape->empty()) {
                require_equal(result, x.type.shape->back(), "2");
                result.type.shape = Shape(x.type.shape->begin(), x.type.shape->end() - 1);
            }
            result.type.dtype = dtype == "fp64"   ? "complex128"
                                : dtype == "fp32" ? "complex64"
                                : dtype == "fp16" ? "complex32"
                                                  : "";
        } else {
            result.type.shape = x.type.shape;
            if (op == "view_as_real" && result.type.shape)
                result.type.shape->push_back("2");
            result.type.dtype = dtype == "complex128"  ? "fp64"
                                : dtype == "complex64" ? "fp32"
                                : dtype == "complex32" ? "fp16"
                                                       : dtype;
        }
        return result;
    }
    if (op == "neg" && x.scalar)
        result.scalar = simplify_dimension("-" + factor(*x.scalar));
    if (op == "getitem" && x.dimensions) {
        const auto i = axis(
            x.dimensions->size(),
            attr(attrs, "index", args.empty() ? "" : args[0].scalar.value_or(""))
        );
        if (i)
            result.scalar = (*x.dimensions)[*i];
    }
    const bool comparison = is_comparison(op) || op == "logical_and" || op == "logical_or";
    if (!args.empty()
        && (comparison
            || matches(
                op,
                {"add",
                 "sub",
                 "mul",
                 "div",
                 "floor_divide",
                 "floordiv",
                 "mod",
                 "pow",
                 "minimum",
                 "maximum"}
            ))) {
        result.type.dtype = x.type.dtype;
        result.type.device = x.type.device;
        const auto names = parameter_names(term);
        const auto* rhs = slot(operands, attrs, 1, names.size() > 1 ? names[1] : "other");
        if (!rhs)
            return result;
        binary(result, op, x, *rhs);
        if (comparison && result.type.shape)
            result.type.dtype = "bool";
        return result;
    }
    if (!x.type.shape && (op == "reshape" || op == "view") && !args.empty()) {
        // The producer may be opaque, but view(b, t, -1) still determines
        // rank and two extents. A downstream Linear can constrain the last
        // axis without guessing how many elements the producer returned.
        auto dims = dimensions(args);
        if (dims && std::ranges::count(*dims, "-1") <= 1) {
            for (std::size_t i = 0; i < dims->size(); ++i)
                if ((*dims)[i] == "-1")
                    (*dims)[i] = "view" + std::to_string(term.id) + "_axis" + std::to_string(i);
            result.type.shape = std::move(dims);
            result.type.dtype = x.type.dtype;
            result.type.device = x.type.device;
        }
        return result;
    }
    if (!x.type.shape)
        return result;
    const Shape& shape = *x.type.shape;
    if (op == "shape" || op == "size") {
        if (args.empty())
            result.dimensions = shape;
        else if (const auto i = axis(shape.size(), args[0].scalar.value_or("")))
            result.scalar = shape[*i];
        return result;
    }
    if (op == "dim" || op == "ndim")
        result.scalar = std::to_string(shape.size());
    if (op == "numel")
        result.scalar = product(shape);

    if (term.target == "torch.diag"
        && shape.size() == 1
        && option(args, attrs, 0, "diagonal", "0") == "0") {
        result.type.shape = Shape{shape.front(), shape.front()};
    } else if (
        term.target == "torch.nn.Parameter" || term.target == "torch.nn.parameter.Parameter"
    ) {
        result.type = x.type;
    } else if (op == "call_method" && attr(attrs, "member") == "inverse" && shape.size() >= 2) {
        require_equal(result, shape[shape.size() - 2], shape.back());
        result.type.shape = shape;
    } else if (matches(op, {"float", "half", "bfloat16", "double", "bool", "int", "long"})) {
        result.type.shape = shape;
        result.type.dtype = element_name(op);
    } else if (op == "type_as" && !args.empty()) {
        result.type.shape = shape;
        result.type.dtype = args[0].type.dtype;
        result.type.device = args[0].type.device;
        return result;
    } else if (matches(op, {"isfinite", "logical_not"})) {
        result.type.shape = shape;
        result.type.dtype = "bool";
    } else if (op == "call_module" && member) {
        module(result, *member, x.type);
    } else if (matches(op, {"matmul", "linear", "mm", "bmm", "mv"})) {
        const auto names = parameter_names(term);
        const auto* rhs = slot(operands, attrs, 1, names.size() > 1 ? names[1] : "other");
        if (!rhs || !rhs->type.shape)
            return result;
        const auto spelling = semantics::option(term, "overload");
        const auto contract = op == "matmul" && (spelling == "mm" || spelling == "bmm")
                                  ? spelling
                                  : std::string_view(op);
        matmul(result, shape, *rhs->type.shape, contract);
        if (x.type.dtype.empty())
            result.type.dtype = rhs->type.dtype;
        if (x.type.device.empty())
            result.type.device = rhs->type.device;
    } else if (matches(op, {"sum", "mean", "amax", "amin", "prod", "argmax", "argmin"})) {
        reduction(result, shape, args, attrs);
        if (op == "argmax" || op == "argmin")
            result.type.dtype = "int64";
    } else if (
        (op == "view" && attrs.contains("name"))
        || matches(op, {"t", "transpose", "permute", "movedim"})
    ) {
        if (const auto order = refinement::permutation(term, shape.size(), operands)) {
            Shape out;
            out.reserve(order->size());
            for (auto i : *order)
                out.push_back(shape[i]);
            result.type.shape = std::move(out);
            result.type.layout = "strided";
        }
    } else if (op == "flatten") {
        if (attrs.contains("trace.input_parents")
            && !find_option(attrs, "start_dim")
            && !find_option(attrs, "end_dim"))
            return result;
        flatten(
            result,
            shape,
            option(args, attrs, 0, "start_dim", "0"),
            option(args, attrs, 1, "end_dim", "-1")
        );
    } else if (op == "unflatten") {
        const auto* sizes = slot(args, attrs, 1, "sizes");
        unflatten(
            result,
            shape,
            option(args, attrs, 0, "dim"),
            sizes ? sizes->dimensions : dimension_list(semantics::option(term, "sizes"))
        );
    } else if (op == "pixel_shuffle" || op == "pixel_unshuffle") {
        const bool inverse = op == "pixel_unshuffle";
        pixel_shuffle(
            result,
            x.type,
            option(args, attrs, 0, inverse ? "downscale_factor" : "upscale_factor"),
            inverse
        );
    } else if (const auto p = pooling_kind(op)) {
        pool(result, shape, attrs, args, p->rank, p->adaptive, p->maximum, false);
    } else if (matches(op, {"reshape_as", "view_as", "expand_as"}) && !args.empty()) {
        result.type.shape = args.front().type.shape;
        result.type.layout = "strided";
    } else if (matches(op, {"reshape", "view"})) {
        std::optional<Shape> dims;
        if (!args.empty())
            dims = dimensions(args);
        else if (const auto shape_arg = find_option(attrs, "shape"))
            dims = dimension_list(*shape_arg);
        else if (const auto size = find_option(attrs, "size"); op == "view" && size)
            dims = dimension_list(*size);
        if (dims)
            reshape(result, shape, *dims);
    } else if (op == "expand") {
        auto dims = dimensions(args);
        if (dims && dims->size() >= shape.size()) {
            const auto offset = dims->size() - shape.size();
            for (std::size_t i = 0; i < dims->size(); ++i) {
                if ((*dims)[i] == "-1") {
                    if (i < offset)
                        return result;
                    (*dims)[i] = shape[i - offset];
                } else if (i >= offset && shape[i - offset] != "1")
                    require_equal(result, shape[i - offset], (*dims)[i]);
            }
            result.type.shape = std::move(dims);
            result.type.layout = "strided";
        }
    } else if (op == "slice") {
        if (const auto range = refinement::tensor_slice(term, operands)) {
            result.type.shape = shape;
            result.type.shape->at(range->dim) = range->length(shape[range->dim]);
            result.type.layout = "strided";
        }
    } else if (op == "select" || op == "narrow" || op == "index_select") {
        if (const auto i = axis(shape.size(), option(args, attrs, 0, "dim"))) {
            result.type.shape = shape;
            if (op == "select")
                result.type.shape->erase(result.type.shape->begin() + *i);
            else if (op == "narrow") {
                const auto length = option(args, attrs, 2, "length");
                if (length.empty())
                    return {};
                (*result.type.shape)[*i] = length;
            } else {
                const auto* indices = slot(args, attrs, 1, "index");
                if (!indices || !indices->type.shape || indices->type.shape->size() > 1)
                    return {};
                (*result.type.shape)[*i] =
                    indices->type.shape->empty() ? "1" : indices->type.shape->front();
            }
            result.type.layout = op == "index_select" ? "contiguous" : "strided";
        }
    } else if (op == "gather") {
        if (const auto* indices = slot(args, attrs, 1, "index"))
            result.type.shape = indices->type.shape;
    } else if (op == "repeat") {
        const auto repeats =
            args.empty() ? dimension_list(option(args, attrs, 0, "repeats")) : dimensions(args);
        if (!repeats || repeats->size() < shape.size())
            return result;
        Shape out = *repeats;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            auto& repeat = out[i + out.size() - shape.size()];
            repeat = product(Shape{shape[i], repeat});
        }
        result.type.shape = std::move(out);
        result.type.layout = "contiguous";
    } else if (op == "repeat_interleave") {
        const auto dim = option(args, attrs, 1, "dim", "None");
        Shape out = dim == "None" ? Shape{product(shape)} : shape;
        const auto i = axis(out.size(), dim == "None" ? "0" : dim);
        const auto count = option(args, attrs, 0, "repeats");
        const auto total = option(args, attrs, 2, "output_size");
        if (i && (!total.empty() || !count.empty())) {
            out[*i] = total.empty() ? product(Shape{out[*i], count}) : total;
            result.type.shape = std::move(out);
        }
    } else if (op == "multinomial" && (shape.size() == 1 || shape.size() == 2)) {
        const auto samples = option(args, attrs, 0, "num_samples");
        if (!samples.empty()) {
            result.type.shape = shape;
            result.type.shape->back() = samples;
            result.type.dtype = "int64";
        }
    } else if (
        op == "getitem"
        && !shape.empty()
        && (attrs.contains("index") || (!args.empty() && args[0].scalar))
    ) {
        result.type.shape = Shape(shape.begin() + 1, shape.end());
        result.type.layout = "strided";
    } else if (op == "squeeze") {
        if (const auto order = refinement::squeezed_axes(shape, args)) {
            result.type.shape.emplace();
            for (const auto i : *order)
                result.type.shape->push_back(shape[i]);
        }
    } else if (op == "unsqueeze") {
        if (const auto i = axis(shape.size() + 1, option(args, attrs, 0, "dim"))) {
            result.type.shape = shape;
            result.type.shape->insert(result.type.shape->begin() + *i, "1");
        }
    } else if (refinement::preserves_extents(op)) {
        result.type.shape = shape;
        if (op == "contiguous")
            result.type.layout = "contiguous";
        if (op == "square" || op == "neg")
            result.flops = product(shape);
    }
    // A linked local call already has its return type. Never infer facts for
    // an opaque call from the first input just because it has a known rank.
    if (result.type.shape && !term.type.shape) {
        if (result.type.dtype.empty() && (!member || module_op(member->target) != "embedding"))
            result.type.dtype = x.type.dtype;
        if (result.type.device.empty())
            result.type.device = x.type.device;
    }
    return result;
}

} // namespace

std::optional<ConvolutionSpec>
convolution_spec(const Term& term, std::span<const TensorFacts> inputs) {
    const auto& attrs = term.attributes;
    const auto* w = slot(inputs, attrs, 1, "weight");
    if (!w || !w->type.shape)
        return {};
    const Shape& weight = *w->type.shape;
    if (weight.size() < 3 || weight.size() > 5)
        return {};
    const auto keys = parameter_names(term);
    const auto setting = [&](std::string_view key, std::string_view fallback) {
        const auto it = std::ranges::find(keys, key);
        const auto index =
            it == keys.end() ? key.npos : static_cast<std::size_t>(it - keys.begin());
        if (const auto* param = slot(inputs, attrs, index, key)) {
            if (param->dimensions)
                return tuple(*param->dimensions);
            return param->scalar.value_or("");
        }
        return std::string(find_option(attrs, key).value_or(fallback));
    };
    auto kind = convolution_kind(term.op);
    if (term.op == "convolution") {
        const auto transposed = setting("transposed", "");
        if (!matches(transposed, {"True", "true", "1", "False", "false", "0"}))
            return {};
        kind = Convolution{weight.size() - 2, matches(transposed, {"True", "true", "1"})};
    }
    if (!kind || kind->rank + 2 != weight.size())
        return {};
    const std::string groups = setting("groups", "1");
    if (groups.empty())
        return {};
    const auto channels = product(Shape{weight[1], groups});
    Attributes config{
        {"kernel_size", tuple(Dims(weight).subspan(2))},
        {"in_channels", kind->transposed ? weight[0] : channels},
        {"out_channels", kind->transposed ? channels : weight[0]},
        {"stride", setting("stride", "1")},
        {"padding", setting("padding", "0")},
        {"dilation", setting("dilation", "1")},
        {"groups", groups},
        {"output_padding", setting("output_padding", "0")}
    };
    return ConvolutionSpec{*kind, std::move(config)};
}

std::string
refinement::Slice::length(const std::string& extent) const {
    if (const auto size = semantics::integer(extent); size && *size >= 0) {
        const auto clipped = [size](std::int64_t position) {
            return std::clamp(position < 0 ? position + *size : position, std::int64_t{}, *size);
        };
        const auto count = clipped(stop) - clipped(start);
        return std::to_string(count <= 0 ? 0 : 1 + (count - 1) / step);
    }
    const auto clipped = [&](std::int64_t k) {
        return k < 0 ? "max(0, (" + extent + ")" + std::to_string(k) + ")"
                     : "min(" + extent + ", " + std::to_string(k) + ")";
    };
    const bool tail = stop == std::numeric_limits<std::int64_t>::max();
    std::string count;
    if (start == 0)
        count = tail ? extent : clipped(stop);
    else if (tail && start < 0)
        count = "min(" + extent + ", " + std::to_string(start).substr(1) + ")";
    else {
        const std::string end = tail ? extent : clipped(stop);
        count = "max(0, (" + end + ")-" + clipped(start) + ")";
    }
    return step == 1 ? count : "ceildiv(" + count + ", " + std::to_string(step) + ")";
}

std::optional<refinement::Slice>
refinement::tensor_slice(const Term& term, Inputs operands) {
    const auto source = data_slot(term);
    if (source >= operands.size() || !operands[source].type.shape)
        return {};
    const auto& attrs = term.attributes;
    const auto dim =
        axis(operands[source].type.shape->size(), option(operands, attrs, 1, "dim", "0"));
    const auto bound = [&](std::size_t pos, std::string_view key, std::int64_t fallback) {
        const auto text = option(operands, attrs, pos, key, "None");
        return text == "None" ? std::optional{fallback} : semantics::integer(text);
    };
    const auto start = bound(2, "start", 0);
    const auto stop = bound(3, "end", std::numeric_limits<std::int64_t>::max());
    const auto step = bound(4, "step", 1);
    if (!dim || !start || !stop || !step || *step <= 0)
        return {};
    return Slice{*dim, *start, *stop, *step};
}

std::optional<std::vector<std::size_t>>
refinement::permutation(const Term& term, std::size_t rank, Inputs operands) {
    std::vector<std::size_t> order(rank);
    std::iota(order.begin(), order.end(), 0);
    const Attributes& attrs = term.attributes;
    if (term.op == "transpose") {
        const auto a = axis(rank, option(operands, attrs, 1, "dim0"));
        const auto b = axis(rank, option(operands, attrs, 2, "dim1"));
        if (!a || !b)
            return {};
        std::swap(order[*a], order[*b]);
    } else if (term.op == "permute") {
        std::optional<Shape> dims;
        if (operands.size() > 2 && !attrs.contains("keywords"))
            dims = dimensions(operands.subspan(1));
        else if (const auto* named = slot(operands, attrs, 1, "dims"))
            dims = dimensions({named, 1});
        else
            dims = dimension_list(semantics::option(term, "dims"));
        if (!dims || dims->size() != rank)
            return {};
        std::vector<bool> used(rank);
        for (std::size_t i = 0; i < rank; ++i) {
            const auto idx = axis(rank, (*dims)[i]);
            if (!idx || used[*idx])
                return {};
            used[*idx] = true;
            order[i] = *idx;
        }
    } else if (term.op == "movedim") {
        const auto axes = [&](std::size_t index, std::string_view name) {
            const auto* value = slot(operands, attrs, index, name);
            return value ? dimensions({value, 1}) : dimension_list(semantics::option(term, name));
        };
        const auto from = axes(1, "source"), to = axes(2, "destination");
        if (!from || !to || from->size() != to->size())
            return {};
        std::ranges::fill(order, rank);
        std::vector<bool> moved(rank);
        for (std::size_t i = 0; i < from->size(); ++i) {
            const auto a = axis(rank, (*from)[i]), b = axis(rank, (*to)[i]);
            if (!a || !b || moved[*a] || order[*b] != rank)
                return {};
            moved[*a] = true;
            order[*b] = *a;
        }
        std::size_t next = 0;
        for (auto& i : order)
            if (i == rank) {
                while (moved[next])
                    ++next;
                i = next++;
            }
    } else if (term.op == "t" || semantics::option(term, "name") == "T")
        std::ranges::reverse(order);
    else if (rank >= 2 && semantics::option(term, "name") == "mT")
        std::swap(order.back(), order[rank - 2]);
    else
        return {};
    return order;
}

std::optional<std::vector<std::size_t>>
refinement::permutation(const Function& function, const Term& term, std::size_t rank) {
    std::vector<TensorFacts> operands(term.inputs.size());
    const auto input = data_slot(term);
    for (std::size_t i = 0; i < operands.size(); ++i) {
        if (i == input)
            continue;
        const Term& arg = selection::definition(function, term.inputs[i]);
        if (arg.op == "list" || arg.op == "tuple") {
            Shape& dims = operands[i].dimensions.emplace();
            for (const Id id : arg.inputs) {
                const auto dim = selection::integer64(function, selection::find(function, id));
                if (!dim)
                    return {};
                dims.push_back(std::to_string(*dim));
            }
        } else if (const auto dim = selection::integer64(function, &arg))
            operands[i].scalar = std::to_string(*dim);
    }
    return permutation(term, rank, operands);
}

bool
refinement::preserves_extents(std::string_view op) {
    if (op.starts_with("torch.nn."))
        op = module_op(op);
    if (pointwise_inputs(op) == 1)
        return true;
    return matches(
        op,
        {"contiguous",
         "detach",
         "clone",
         "hardshrink",
         "threshold",
         "softmin",
         "softmax2d",
         "softshrink",
         "prelu",
         "rrelu",
         "softmax",
         "log_softmax",
         "dropout",
         "dropout1d",
         "dropout2d",
         "dropout3d",
         "alpha_dropout",
         "feature_alpha_dropout",
         "rms_norm",
         "layer_norm",
         "batch_norm",
         "group_norm",
         "instance_norm",
         "sync_batch_norm",
         "local_response_norm",
         "normalize",
         "identity",
         "channel_shuffle",
         "transformer_encoder_layer",
         "transformer_encoder",
         "cumsum",
         "empty_like",
         "randint_like",
         "ones_like",
         "zeros_like",
         "full_like",
         "rand_like",
         "randn_like",
         "tril",
         "triu"}
    );
}

TensorFacts
infer_tensor(const Term& term, Inputs operands, const Member* member) {
    TensorFacts result = derive(term, operands, member);
    // A trace or spec may carry a more precise type than the operator rule.
    // Keep that observation, and expose any required symbolic equalities.
    const ValueType& declared = term.type;
    if (declared.shape && result.type.shape != declared.shape) {
        if (result.type.shape) {
            const auto& derived = *result.type.shape;
            if (declared.shape->size() != derived.size())
                require_equal(
                    result,
                    std::to_string(declared.shape->size()),
                    std::to_string(derived.size())
                );
            else
                for (std::size_t i = 0; i < derived.size(); ++i)
                    require_equal(result, declared.shape->at(i), derived[i]);
        }
        result.type.shape = declared.shape;
    }
    if (!declared.dtype.empty())
        result.type.dtype = declared.dtype;
    if (!declared.device.empty())
        result.type.device = declared.device;
    if (!declared.layout.empty())
        result.type.layout = declared.layout;
    return result;
}

TensorFacts
infer_module(const Member& field, const TensorFacts& input) {
    static const Term invocation{.op = "call_module"};
    TensorFacts result = infer_tensor(invocation, {&input, 1}, &field);
    if (!result.type.shape) {
        // A composite has no explicit instruction at which the ordinary
        // refinement walk would transfer rank-independent placement facts.
        const RefinedType source{.type = input.type};
        const RefinedType* operand = &source;
        result.type = refinement::transfer(invocation, result, {&operand, 1}, {}, {}, &field).type;
    }
    return result;
}
} // namespace proofline::semantics
