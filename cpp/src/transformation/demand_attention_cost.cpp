#include "demand_attention_cost.hpp"

#include "demand_rows.hpp"
#include "demand_types.hpp"
#include "machine_extent.hpp"
#include "projection_cost.hpp"
#include "proofline/graph.hpp"
#include "proofline/operators.hpp"
#include "proofline/semantics/literals.hpp"

#include <algorithm>
#include <array>

namespace proofline::transformation::deploy::tail {
namespace {

using semantics::Function;
using semantics::TensorFacts;
using semantics::Term;
using semantics::ValueType;

struct Matrix {
    double copies;
    std::size_t rows, width;

    double
    elements() const {
        return copies * rows * width;
    }
};

std::optional<Matrix>
matrix(const ValueType& type) {
    const auto axes = machine::contraction_matrix(type);
    if (!axes)
        return {};
    return Matrix{static_cast<double>(axes->batch), axes->rows, axes->cols};
}

std::optional<bool>
enabled(const BoundCall& invocation, const Term& call, std::string_view key) {
    const Function& fn = invocation.fn;
    const auto slot = semantics::option_slot(call, key);
    const Term* term = slot ? get(fn, call.inputs[*slot]) : nullptr;
    // The deployed suffix is queried for inference. Preserve positive
    // unconditional dropout: the emitted helper consumes all original draws.
    if (term && term->op == "phi" && term->inputs.size() == 3) {
        const Term& test = *get(fn, term->inputs.front());
        if (semantics::selection::owner_member(fn, test, "training"))
            term = get(fn, term->inputs[2]);
    }
    const auto scalar = term ? invocation.value(*term).scalar : std::optional<std::string>{};
    if (term && !scalar)
        return {};
    const std::string_view text = scalar ? std::string_view(*scalar) : semantics::option(call, key);
    if (text.empty() || text == "False" || text == "false")
        return false;
    if (text == "True" || text == "true")
        return true;
    const auto value = semantics::number(text);
    if (!value)
        return {};
    return *value != 0.;
}

} // namespace

double
prefix_workspace(const Analysis& context) {
    if (context.linked.roots.size() != 1)
        return 0.;
    double peak = 0.;
    for (const Function& fn : context.linked.program.functions) {
        for (const Term& term : fn.terms) {
            if (term.op != "scaled_dot_product_attention")
                continue;
            for (const BoundCall& site : bound_calls(context, fn)) {
                if (site.count < 2)
                    continue;
                std::map<Id, double> buffers;
                const auto charge = [&](const Term* value) {
                    if (!value)
                        return;
                    const auto shape = matrix(site.type(*value));
                    if (!shape)
                        return;
                    while (value->alias) {
                        const Term* base = get(fn, *value->alias);
                        if (!base || base->id >= value->id)
                            return;
                        value = base;
                    }
                    if (value->op == "argument"
                        || value->op == "parameter"
                        || value->op == "member")
                        return;
                    const auto physical = matrix(site.type(*value));
                    const double count = physical
                                             ? std::min(shape->elements(), physical->elements())
                                             : shape->elements();
                    auto& bytes = buffers[value->id];
                    bytes =
                        std::max(bytes, count * hardware(context, site.type(*value)).element_bytes);
                };
                charge(option(fn, term, 0, "query"));
                charge(option(fn, term, 1, "key"));
                charge(option(fn, term, 2, "value"));
                double live = 0.;
                for (const auto& [id, bytes] : buffers)
                    live += bytes;
                peak = std::max(peak, live);
            }
        }
    }
    return peak;
}

std::optional<AttentionCost>
price_sdpa(
    const Analysis& context,
    const BoundCall& invocation,
    const Term& call,
    std::size_t rows
) {
    const auto& fn = invocation.fn;
    if (call.op != "scaled_dot_product_attention"
        || call.attributes.contains("starred")
        || attribute(call, "keywords").contains("**"))
        return {};
    const Term* query = option(fn, call, 0, "query");
    const Term* key = option(fn, call, 1, "key");
    const Term* value = option(fn, call, 2, "value");
    if (!query || !key || !value)
        return {};
    const Term* mask = option(fn, call, 3, "attn_mask");
    if (mask && semantics::none(*mask))
        mask = nullptr;
    const std::array operands{
        &invocation.type(*query),
        &invocation.type(*key),
        &invocation.type(*value)
    };
    return price_sdpa(
        hardware(context, invocation.type(call), operands),
        invocation.type(*query),
        invocation.type(*key),
        invocation.type(*value),
        invocation.type(call),
        mask ? &invocation.type(*mask) : nullptr,
        enabled(invocation, call, "is_causal"),
        enabled(invocation, call, "dropout_p"),
        rows,
        enabled(invocation, call, "enable_gqa")
    );
}

std::optional<AttentionCost>
price_sdpa(
    const machine::Target& target,
    const ValueType& query,
    const ValueType& key,
    const ValueType& value,
    const ValueType& result,
    const ValueType* mask,
    std::optional<bool> causal,
    std::optional<bool> dropout,
    std::size_t rows,
    std::optional<bool> grouped
) {
    const auto q = matrix(query), k = matrix(key), v = matrix(value);
    if (!q || !k || !v || q->width != k->width || k->rows != v->rows)
        return {};
    auto output = matrix(result);
    if (!output && grouped) {
        // Use the ordinary broadcast and grouped-query transfer for the
        // result, while billing each operand at its own physical extent.
        const std::array<TensorFacts, 3> inputs{{{query}, {key}, {value}}};
        const Term op{
            .op = "scaled_dot_product_attention",
            .attributes = {{"enable_gqa", *grouped ? "True" : "False"}}
        };
        output = matrix(infer_tensor(op, inputs).type);
    }
    if (!output)
        return {};
    const bool narrow =
        rows && rows < q->rows && !dropout.value_or(true) && causal && !(mask && *causal);
    const std::size_t length = narrow ? rows : q->rows;
    const bool triangular = !narrow && causal.value_or(false);
    const bool generate = narrow && *causal && q->rows - length + 1 < k->rows;
    const double bytes = target.element_bytes;
    double mask_elements = generate ? double(length) * k->rows : 0.;
    std::string_view mask_dtype;
    if (mask) {
        const auto& type = *mask;
        if (!type.shape)
            return {};
        mask_dtype = semantics::element_name(type.dtype);
        const auto& shape = *type.shape;
        mask_elements = 1.;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            const auto width = machine::extent(shape[i]);
            if (!width)
                return {};
            mask_elements *= i + 2 == shape.size() ? std::min(length, width) : width;
        }
    }
    const bool boolean = generate || mask_dtype == "bool";
    // PyTorch 2.11 attention.cpp converts boolean masks to additive biases.
    // new_ones + tril_ write once then read/write; the conversion reads the
    // predicate and writes a bias, both live through attention.
    const double bias = mask_elements * (mask_dtype == "fp32" ? 4. : bytes);
    const double temporary = (generate ? mask_elements : 0.) + (boolean ? bias : 0.);
    const double preparation =
        (generate ? 3. * mask_elements : 0.) + (boolean ? mask_elements + bias : 0.);
    const std::size_t launches = (generate ? 2 : 0) + (boolean ? 1 : 0);

    // PyTorch's original causal SDPA is upper-left aligned. The retained
    // suffix uses a dense rectangular kernel even with an explicit bias.
    const double pairs = output->copies
                         * (triangular ? double(operators::band_size(length, k->rows, -1, 0, false))
                                       : double(length) * k->rows);
    // Same units as proofline/config/data/work_models.json: two FLOPs per
    // MAC for QK and PV, plus normalization, mask and optional RNG work.
    const double tensor = pairs * 2. * (q->width + v->width);
    const double scalar = pairs * (6. + (mask || generate) + 2. * dropout.value_or(true));
    const double written = output->copies * length * v->width * bytes;
    const double read = (q->copies * length * q->width + k->elements() + v->elements()) * bytes;
    // Streaming attention keeps score tiles on chip. Model a single-split
    // Flash forward with one fp32 log-sum-exp per output row.
    const double lse = output->copies * length * sizeof(float);
    const double traffic = graph::sdpa_io(
        output->copies,
        length,
        k->rows,
        q->width,
        bytes,
        read + written,
        std::max(target.shared_bytes, target.cache_bytes),
        triangular
    );
    machine::Cost main = machine::estimate(
        target,
        {.work = scalar,
         .bytes = traffic + bias + lse,
         .launches = 1,
         .peak_bytes = temporary + lse}
    );
    if (target.peak_flops > 0 && target.bandwidth > 0)
        main.us = std::max(main.us, target.launch_us + 1e6 * tensor / target.peak_flops);
    main.work += tensor;
    if (launches) {
        const auto build = machine::estimate(
            target,
            {.bytes = preparation, .launches = launches, .peak_bytes = temporary}
        );
        main = machine::sequence(build, main);
    }
    return AttentionCost{
        std::move(main),
        written,
        !causal || !dropout || !grouped || (mask && mask_dtype.empty()),
        q->rows,
        v->width,
        output->copies
    };
}

} // namespace proofline::transformation::deploy::tail
