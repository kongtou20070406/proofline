#include "demand_cost.hpp"
#include "invocation_price.hpp"

#include "demand_attention_cost.hpp"
#include "demand_types.hpp"
#include "machine_extent.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/projection.hpp"

#include <algorithm>
#include <limits>

namespace proofline::transformation::deploy::tail {
namespace {

using machine::Cost;
using semantics::Term;
using semantics::ValueType;
using Size = std::size_t;

std::optional<Size>
selected(const RowRange& range, Size length, const BoundCall& site) {
    if (!range.parameter.empty()) {
        const auto it = site.bindings.find(range.parameter);
        if (it == site.bindings.end())
            return {};
        const auto width = machine::extent(it->second);
        if (!width && it->second != "0")
            return {};
        return width ? std::min(length, width) : length;
    }
    if (range.count)
        return std::min(length, static_cast<Size>(*range.count));
    const auto index = [length](std::optional<std::int64_t> bound, Size fallback) {
        if (!bound)
            return fallback;
        if (*bound < 0)
            return length - std::min(length, Size(0) - static_cast<Size>(*bound));
        return std::min(length, static_cast<Size>(*bound));
    };
    const Size start = index(range.start, 0), stop = index(range.stop, length);
    return start >= stop ? 0 : 1 + (stop - start - 1) / range.step;
}

Size
dimension(const ValueType& type, Size axis) {
    if (!type.shape || type.shape->size() < axis)
        return 0;
    return machine::extent((*type.shape)[type.shape->size() - axis]);
}

// Collapse only axes before the row axis. A broadcast can change this
// multiplicity, and a linear changes the width, never the number of tokens.
struct Panel {
    Size batch{}, width{};
    const machine::Target* rate{}; // Null inherits the workload format.

    [[nodiscard]] double
    elements(Size rows) const {
        return double(batch) * rows * width;
    }
};

Panel
panel(const Analysis& analysis, const ValueType& type, Panel fallback = {}) {
    if (!analysis.settings.explicit_dtype && !type.dtype.empty())
        fallback.rate = &hardware(analysis, type);
    if (!type.shape || type.shape->size() < 2)
        return fallback;
    Size batch = 1;
    for (Size i = 0; i + 2 < type.shape->size(); ++i) {
        const Size n = machine::extent((*type.shape)[i]);
        if (!n || batch > std::numeric_limits<Size>::max() / n)
            return fallback;
        batch *= n;
    }
    const auto width = dimension(type, 1);
    return {batch, width ? width : fallback.width, fallback.rate};
}

struct Value {
    Panel shape;
    Size slot{}; // Zero denotes a borrowed input, not a local allocation.
};

// Number slots from one so zero always denotes a borrowed value. A local
// can extend the lifetime past the final tensor use, until rebinding or return.
class Timeline {
public:
    void
    read(Value value) {
        if (value.slot)
            schedule_.steps[value.slot - 1].last = schedule_.steps.size();
    }

    Value
    produce(
        RowSchedule::Operation op,
        Size rows,
        Panel shape,
        double bytes,
        Value x = {},
        Value y = {}
    ) {
        const Size id = schedule_.steps.size() + 1;
        schedule_.steps.push_back({op, rows, bytes, id, shape.rate});
        read(x);
        read(y);
        return {shape, id};
    }

    Value
    fixed(Cost cost, Panel shape, double bytes, Value input = {}) {
        const auto id = schedule_.fixed.size();
        schedule_.fixed.push_back(std::move(cost));
        return produce(RowSchedule::Fixed{id}, 1, shape, bytes, input);
    }

    RowSchedule
    finish(Value output, Size selected, double bytes) {
        schedule_.result = output.slot;
        schedule_.selected = selected;
        schedule_.result_bytes = bytes;
        return std::move(schedule_);
    }

private:
    RowSchedule schedule_;
};

double
arithmetic(std::string_view op) {
    if (op == "layer_norm")
        return 7;
    if (op == "gelu")
        return 6;
    if (op == "silu" || op == "rms_norm" || op == "softmax" || op == "log_softmax")
        return 5;
    if (op == "sigmoid")
        return 4;
    if (op == "clone" || op == "contiguous")
        return 0;
    return 1;
}

enum class Mode { Original, Pushdown, Attention };

// Replay the same inference arm in all alternatives. With slice_pushdown
// the attention block stays full and its output is sliced as a view. Only
// attention_tail shrinks the final query and the block's internal edges.
class Pricing {
public:
    Pricing(const Analysis& context, const Region& region, Size length, Size width, Mode choice)
        : context_(context),
          target_(hardware(context)),
          region_(region),
          full_(length),
          width_(width),
          inner_(choice == Mode::Attention ? width : length),
          outer_(choice == Mode::Original ? length : width),
          original_(choice == Mode::Original) {}

    std::optional<Cost>
    run(const BoundCall& site, const RowRange& range) {
        const auto result = execute(site, range.source, true);
        if (!result)
            return {};
        const double bytes = result->shape.elements(1) * element(result->shape);
        Value output = *result;
        if (range.gather && (original_ || !range.replace_gather))
            output = timeline_.produce(
                RowSchedule::Map{0., 2 * bytes, 0., 0.},
                width_,
                result->shape,
                bytes,
                *result
            );
        return timeline_.finish(output, width_, bytes).price(target_);
    }

    bool approximate{};

    std::optional<RowSchedule>
    rows(const BoundCall& site, const RowProgram& program, Panel input) {
        if (!input.width || !input.batch)
            return {};
        std::optional<Value> value{Value{input}};
        if (program.layers.empty()) {
            value = execute(site, site.fn.outputs.front(), false, value, width_);
        } else {
            for (Size i = 0; i < program.repetitions; ++i) {
                Value argument = *value;
                for (const RowLayer& layer : program.layers) {
                    Panel shape = value->shape;
                    if (layer.width)
                        shape.width = layer.width;
                    value = kernel(layer.op, width_, *value, shape);
                    if (!value)
                        return {};
                    if (layer.end_of_slot) {
                        // In 'x = block(x)' the old binding outlives all
                        // temporaries made by that entire Sequential slot.
                        timeline_.read(argument);
                        argument = *value;
                    }
                }
            }
        }
        if (!value || !value->slot)
            return {};
        return timeline_.finish(*value, width_, value->shape.elements(1) * element(value->shape));
    }

private:
    const Analysis& context_;
    const machine::Target& target_;
    const Region& region_;
    const Size full_, width_, inner_, outer_;
    const bool original_;
    Timeline timeline_;

    Size
    element(Panel shape) const {
        return shape.rate ? shape.rate->element_bytes : target_.element_bytes;
    }

    std::optional<Value>
    kernel(
        std::string_view op,
        Size rows,
        Value input,
        Panel output,
        Value rhs = {},
        double broadcast = 0.,
        bool batched = false
    ) {
        if (semantics::eval_identity(op))
            return input;
        if (!output.width || !output.batch)
            return {};
        const auto bytes = element(output);
        const double n = output.elements(1), result = bytes * n;
        if (op == "linear" || op == "addmm" || op == "matmul" || op == "mm" || op == "bmm") {
            if (!input.shape.width
                || (rows && output.batch > std::numeric_limits<Size>::max() / rows))
                return {};
            return timeline_.produce(
                RowSchedule::Projection{
                    batched ? 1 : output.batch,
                    input.shape.width,
                    output.width,
                    batched ? output.batch : 1
                },
                rows,
                output,
                result,
                input,
                rhs
            );
        }
        const auto x = input.shape.elements(1), y = rhs.shape.elements(1);
        if (!x && rows)
            return {};
        const bool layer = op == "layer_norm";
        const bool rms = op == "rms_norm";
        const double affine = (layer ? 2. : rms ? 1. : 0.) * output.width;
        const double auxiliary = (layer ? 8. : rms ? 4. : 0.) * output.batch;
        const RowSchedule::Map work{
            op == "mean" ? x : n * arithmetic(op),
            element(input.shape) * x + element(rhs.shape) * y + result + auxiliary,
            bytes * (affine + broadcast),
            auxiliary
        };
        return timeline_.produce(work, rows, output, result, input, rhs);
    }

    std::optional<Value>
    attention(const BoundCall& site, const Term& result, Id id) {
        const auto* call = get(site.fn, id);
        if (!call)
            return {};
        auto sample = price_sdpa(context_, site, *call, inner_ == full_ ? 0 : inner_);
        if (!sample)
            return {};
        approximate |= sample->approximate;
        Panel output = panel(context_, site.type(result));
        if (!output.batch)
            output.batch = static_cast<Size>(sample->heads);
        if (!output.batch)
            return {};
        if (!output.width)
            output.width = static_cast<Size>(sample->heads * sample->value_width / output.batch);
        Value value = timeline_.fixed(std::move(sample->cost), output, sample->output_bytes);
        // A single query has no sequence stride to reorder. With several
        // rows the head transpose followed by a merge may need a copy.
        if ((result.op == "view" || result.op == "reshape" || result.op == "flatten")
            && inner_ > 1
            && sample->heads > output.batch) {
            approximate = true;
            return kernel("contiguous", inner_, value, output);
        }
        return value;
    }

    std::optional<Value>
    sequential(const BoundCall& site, const Term& call, Value x, Size rows) {
        const auto& computation = context_.computation(site.fn);
        const auto* sequence = computation.call(call.id);
        if (!sequence || sequence->steps.empty())
            return {};
        // Use the entire ordered computation, including nested containers.
        // A shared definition can have a different width on each call edge.
        for (const Id id : sequence->steps) {
            const auto& layer = computation.steps.at(id);
            if (layer.op.empty()) {
                const auto* target = context_.modules().method(layer.target, "forward");
                if (!target || target->outputs.size() != 1)
                    return {};
                const auto bound = site.callee(context_, call.id, target->symbol, layer.ordinal);
                if (!bound)
                    return {};
                const auto next = execute(*bound, target->outputs.front(), false, x, rows);
                if (!next)
                    return {};
                x = *next;
                continue;
            }
            Panel output = x.shape;
            if (!context_.settings.explicit_dtype && !layer.type.dtype.empty())
                output.rate = &hardware(context_, layer.type);
            if (layer.op == "linear") {
                output.width = 0;
                if (!site.members.empty()) {
                    const auto w = site.members.find(layer.member + ".weight");
                    if (w != site.members.end())
                        output.width = dimension(w->second, 2);
                }
                if (!output.width && layer.type.shape && !layer.type.shape->empty()) {
                    const auto& width = layer.type.shape->back();
                    output.width = machine::extent(width);
                    if (!output.width)
                        output.width =
                            machine::extent(semantics::workload::substitute(width, site.bindings));
                }
                if (!output.width)
                    output.width = machine::extent(
                        semantics::workload::substitute(
                            semantics::option(layer.attributes, "out_features"),
                            site.bindings
                        )
                    );
            }
            const auto value = kernel(layer.op, rows, x, output);
            if (!value)
                return {};
            x = *value;
        }
        return x;
    }

    std::optional<Value> execute(
        const BoundCall&,
        Id result,
        bool root,
        std::optional<Value> argument = {},
        Size inherited_rows = 0
    );
};

std::optional<Value>
Pricing::execute(
    const BoundCall& site,
    Id result,
    bool root,
    std::optional<Value> argument,
    Size inherited_rows
) {
    const auto& fn = site.fn;
    const auto body = region_.inner.find(fn.symbol);
    const auto* inner = body != region_.inner.end() ? &body->second : nullptr;
    std::unordered_map<Id, Value> edges;
    std::unordered_map<std::string_view, Value> locals;
    const auto operand = [&](Id id) -> Value {
        if (const auto found = edges.find(id); found != edges.end())
            return found->second;
        const auto* term = get(fn, id);
        return term ? Value{panel(context_, site.type(*term))} : Value{};
    };
    for (const Term& term : fn.terms) {
        const bool outer = root && region_.outer.contains(term.id);
        const bool traced = inner && inner->active.contains(term.id);
        if (argument) {
            // Inside a row-local helper the argument can feed multiple
            // projections. Keep a single slot for each SSA definition.
            if (term.op == "argument"
                && attribute(term, "name") == fn.parameters[fn.owner.empty() ? 0 : 1])
                edges.emplace(term.id, *argument);
            if (term.inputs.empty()
                || !edges.contains(term.inputs[data_slot(term)])
                || term.op == "return"
                || term.op == "dtype"
                || term.op == "device"
                || term.op == "ndim"
                || term.op == "dim")
                continue;
        } else if (!outer && !traced) {
            continue;
        }
        const Size rows = argument ? inherited_rows : outer ? outer_ : inner_;
        std::optional<Value> output;
        if (traced && inner->attention.contains(term.id)) {
            output = attention(site, term, inner->attention.at(term.id));
        } else if (term.op == "loop_result") {
            const auto* call = get(fn, term.inputs.back());
            if (!call)
                return {};
            const auto child = site.callee(context_, *call);
            if (child && child->fn.outputs.size() == 1)
                output = execute(*child, child->fn.outputs.front(), false);
        } else {
            if (term.inputs.empty())
                return {};
            Value x = operand(term.inputs[data_slot(term)]);
            const bool call =
                term.op == "call_module" || term.op == "call_method" || term.op == "call";
            const std::string_view op =
                call ? semantics::module_op(term.target) : std::string_view(term.op);
            if (op == "sequential") {
                output = sequential(site, term, x, rows);
            } else if (call && op.empty()) {
                const auto child = site.callee(context_, term);
                if (!child || child->fn.outputs.size() != 1)
                    return {};
                const bool enters_attention = traced && region_.inner.contains(child->fn.symbol);
                output = execute(
                    *child,
                    child->fn.outputs.front(),
                    false,
                    enters_attention ? std::nullopt : std::optional{x},
                    rows
                );
            } else {
                const auto matrix = semantics::matrix_form(term);
                const bool affine = op == "linear" || matrix || semantics::is_projection(term);
                bool batched = matrix == semantics::MatrixForm::Bmm;
                if (matrix == semantics::MatrixForm::Matmul && term.inputs.size() == 2) {
                    const auto* rhs = get(fn, term.inputs[1 - data_slot(term)]);
                    const auto& dims = site.type(*rhs).shape;
                    batched = dims && dims->size() > 2;
                }
                Panel shape = panel(
                    context_,
                    site.type(term),
                    {x.shape.batch, affine ? 0 : x.shape.width, x.shape.rate}
                );
                if (call && op == "linear" && (!shape.width || !x.shape.width)) {
                    const auto w =
                        site.members.find(std::string(attribute(term, "member")) + ".weight");
                    if (w != site.members.end()) {
                        if (!shape.width)
                            shape.width = dimension(w->second, 2);
                        if (!x.shape.width)
                            x.shape.width = dimension(w->second, 1);
                    }
                }
                Value rhs;
                double broadcast = 0.;
                if (row_join(term)) {
                    const Id other_id = term.inputs[1 - data_slot(term)];
                    const auto* other = get(fn, other_id);
                    if (edges.contains(other_id)
                        || (other && dimension(site.type(*other), 2) == full_))
                        rhs = operand(other_id);
                    else if (other) {
                        const auto& type = site.type(*other);
                        if (type.shape && type.shape->size() == 1)
                            broadcast = dimension(type, 1);
                        else if (dimension(type, 2) == 1)
                            broadcast = panel(context_, type).elements(1);
                    }
                }
                // Many hand-written RMS normalizations execute reductions
                // in fp32 and cast back. The two edges can have different
                // physical sizes even when they have identical shapes.
                std::string_view cast;
                if (term.op == "type_as" && term.inputs.size() == 2) {
                    const auto* other = get(fn, term.inputs[1]);
                    if (other)
                        cast = semantics::element_name(site.type(*other).dtype);
                    if (cast.empty())
                        shape.rate = operand(term.inputs[1]).shape.rate;
                } else if (
                    term.op == "float"
                    || term.op == "double"
                    || term.op == "half"
                    || term.op == "bfloat16"
                )
                    cast = semantics::element_name(term.op);
                if (!cast.empty()) {
                    // Equal storage width does not mean an identity: fp16
                    // and bf16 use different representations.
                    const auto& input = site.type(*get(fn, term.inputs[data_slot(term)]));
                    if (cast == semantics::element_name(input.dtype))
                        output = x;
                    else {
                        shape.rate = context_.formats.resolve(cast);
                        if (!shape.rate)
                            shape.rate = &machine::nominal(cast);
                    }
                }
                if (!output)
                    output = kernel(op, rows, x, shape, rhs, broadcast, batched);
            }
        }
        if (!output)
            return {};
        edges.emplace(term.id, *output);
        if (const auto name = semantics::local_binding(fn, term.id); !name.empty()) {
            auto& previous = locals[name];
            timeline_.read(previous);
            previous = *output;
        }
    }
    if (argument)
        timeline_.read(*argument);
    for (const auto& [_, value] : locals)
        timeline_.read(value);
    const auto it = edges.find(result);
    if (it == edges.end())
        return {};
    return it->second;
}

} // namespace

std::optional<RowCosts>
price(
    const Analysis& analysis,
    const semantics::Function& fn,
    const Region& region,
    const RowRange& range
) {
    const auto* source = get(fn, range.source);
    if (!source)
        return {};
    Size full = 0, width = 0, calls = 0;
    bool approximate = false;
    bool exact = true;
    machine::InvocationPrice original, pushdown, attention;
    for (const auto& site : bound_calls(analysis, fn)) {
        calls += site.count;
        exact &= site.exact;
        full = dimension(site.type(*source), 2);
        if (!full && source->op == "scaled_dot_product_attention") {
            const auto kernel = price_sdpa(analysis, site, *source, 0);
            if (kernel)
                full = kernel->query_length;
        }
        const auto selected_rows = selected(range, full, site);
        if (!full || !selected_rows)
            return {};
        width = *selected_rows;
        const auto charge = [&](Mode mode, machine::InvocationPrice& samples) {
            Pricing pricing(analysis, region, full, width, mode);
            const auto sample = pricing.run(site, range);
            if (!sample)
                return false;
            samples.add(*sample, site.count);
            approximate |= pricing.approximate;
            return true;
        };
        if (!charge(Mode::Original, original)
            || (!region.outer.empty() && !charge(Mode::Pushdown, pushdown))
            || (!region.inner.empty() && !charge(Mode::Attention, attention)))
            return {};
    }
    if (!calls)
        return {};
    RowCosts result{original.mean()};
    if (!pushdown.empty())
        result.pushdown = pushdown.mean();
    if (!attention.empty())
        result.attention = attention.mean();
    result.explanation = approximate ? "; estimated layout or opaque extents" : "; linked extents";
    result.explanation +=
        calls == 1
            ? "; " + std::to_string(full) + " to " + std::to_string(width) + " rows"
            : "; mean per call and maximum workspace over " + std::to_string(calls) + " calls";
    if (!exact)
        result.explanation += "; symbolic container multiplicity";
    return result;
}

machine::Cost
RowSchedule::price(const machine::Target& target, Size panel) const {
    // At a cut we reuse the same lifetimes but reprice every kernel. A
    // basic slice can keep its entire backing allocation alive: only the
    // selected logical result is common to the original and the replacement.
    const double common = result_bytes * (panel ? panel : selected);
    std::vector<double> release(steps.size() + 1);
    double live = 0., peak = 0.;
    Cost total;
    Size id = 0;
    for (const Step& step : steps) {
        ++id;
        const Size rows = panel ? panel : step.rows;
        const auto& rate = step.rate ? *step.rate : target;
        Cost kernel;
        if (const auto* product = std::get_if<Projection>(&step.op)) {
            kernel = machine::gemm(
                rate,
                rows * product->rows_per_panel,
                product->input,
                product->output,
                product->batches
            );
        } else if (const auto* op = std::get_if<Map>(&step.op)) {
            kernel = machine::estimate(
                rate,
                {.work = rows * op->work,
                 .bytes = rows * op->traffic + op->fixed_traffic,
                 .launches = 1,
                 .peak_bytes = rows * op->workspace}
            );
        } else {
            kernel = fixed[std::get<Fixed>(step.op).index];
        }
        const double bytes =
            std::max(0., step.bytes * rows - (id == result && !panel ? common : 0.));
        live += bytes;
        peak = std::max(peak, live + kernel.peak_bytes.value_or(0.));
        release[step.last] += bytes;
        live -= release[id];
        total = machine::sequence(std::move(total), kernel);
    }
    total.peak_bytes = peak;
    if (panel) {
        // Stream directly into the returned tensor. The panel remains live
        // through this copy; the destination is common to both schedules.
        const auto write =
            machine::estimate(target, {.bytes = 2 * common, .launches = 1, .peak_bytes = 0.});
        total = machine::sequence(std::move(total), write);
    }
    return total;
}

std::optional<RowSchedule>
schedule_rows(
    const Analysis& context,
    const BoundCall& site,
    const RowProgram& program,
    const semantics::ValueType& input,
    std::size_t rows
) {
    const Region region;
    Pricing pricing(context, region, rows, rows, Mode::Original);
    return pricing.rows(site, program, panel(context, input));
}

} // namespace proofline::transformation::deploy::tail
