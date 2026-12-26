#include "machine_extent.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/deployment_analysis.hpp"
#include "proofline/transformation/spatial.hpp"

#include <algorithm>
#include <unordered_map>

namespace proofline::transformation::deploy::strips {
namespace {

using semantics::Attributes;
using semantics::Computation;
using semantics::Definitions;
using semantics::Effect;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Member;
using semantics::ModuleInput;
using semantics::ModuleStep;
using semantics::option;
using semantics::Term;
using semantics::ValueType;
using std::string_view;

struct Pair {
    Size height, width;
};

std::optional<Pair>
pair_of(string_view text) {
    const auto dims = semantics::spatial_dimensions(text, 2);
    if (!dims)
        return {};
    const auto y = semantics::integer((*dims)[0]);
    const auto x = semantics::integer((*dims)[1]);
    if (!x || !y || *x < 0 || *y < 0)
        return {};
    return Pair{static_cast<Size>(*y), static_cast<Size>(*x)};
}

std::optional<Layer>
convolution(const Attributes& attrs) {
    const auto value = [&](string_view key, string_view fallback) {
        return semantics::find_option(attrs, key).value_or(fallback);
    };
    const auto channels = machine::extent(option(attrs, "out_channels"));
    const auto groups = machine::extent(value("groups", "1"));
    const auto kernel = pair_of(option(attrs, "kernel_size"));
    const auto stride = pair_of(value("stride", "1"));
    const auto dilation = pair_of(value("dilation", "1"));
    const auto padding = value("padding", "0");
    const bool same = padding == "same";
    const auto pads = pair_of(same || padding == "valid" ? "0" : padding);
    if (!channels || !groups || !kernel || !stride || !dilation || !pads)
        return {};
    const auto kind = value("padding_mode", "zeros");
    if (kind != "zeros" && kind != "replicate" && kind != "reflect")
        return {};
    const auto axis = [&](Size k, Size jump, Size pad, Size gap) -> std::optional<Window> {
        if (!k || !jump || !gap)
            return {};
        const Size reach = (k - 1) * gap;
        const Size top = same ? reach / 2 : pad;
        if (top > reach || (kind == "reflect" && top > reach / 2))
            return {};
        return Window{k, jump, top, reach - top, same ? reach - top : top};
    };
    const auto y = axis(kernel->height, stride->height, pads->height, dilation->height);
    const auto x = axis(kernel->width, stride->width, pads->width, dilation->width);
    if (!y || !x)
        return {};
    return Layer{
        Operator::Convolution,
        *y,
        *x,
        channels,
        groups,
        kind != "zeros",
        false,
        kind == "reflect"
    };
}

std::optional<Image>
image(const Analysis& analysis, const ValueType& input) {
    if (!input.shape || (input.shape->size() != 3 && input.shape->size() != 4))
        return {};
    const auto& shape = *input.shape;
    const Size batch = shape.size() == 4 ? machine::extent(shape[0]) : 1;
    const Size channels = machine::extent(shape[shape.size() - 3]);
    const Size height = machine::extent(shape[shape.size() - 2]);
    const Size width = machine::extent(shape.back());
    if (!batch || !channels || !height || !width)
        return {};
    const auto dtype =
        semantics::element_name(input.dtype.empty() ? analysis.settings.dtype : input.dtype);
    return Image{
        batch,
        channels,
        height,
        width,
        dtype == "fp16" || dtype == "bf16" ? 2.
        : dtype == "fp64"                  ? 8.
                                           : 4.
    };
}

// A footprint composes by concatenation. A child summary retains the defined
// operator order; only its state addresses change at a call site.
struct Footprint {
    std::vector<Layer> layers;
    std::vector<Convolution> convolutions;
    std::vector<std::string> callees;
    bool shuffled{};

    bool
    append(const Footprint& next, string_view prefix = {}) {
        if (shuffled && !next.convolutions.empty())
            return false;
        shuffled |= next.shuffled;
        layers.insert(layers.end(), next.layers.begin(), next.layers.end());
        for (const Convolution& site : next.convolutions) {
            auto& applied = convolutions.emplace_back(site);
            if (!prefix.empty()) {
                const std::string outer(prefix);
                if (!site.member.empty())
                    applied.member = outer + "." + site.member;
                if (auto& binding = applied.functional)
                    binding->receiver =
                        binding->receiver.empty() ? outer : outer + "." + binding->receiver;
            }
        }
        callees.insert(callees.end(), next.callees.begin(), next.callees.end());
        return true;
    }
};

using Summaries = std::unordered_map<string_view, Footprint>;

struct Procedure {
    const Analysis& analysis;
    const Function& fn;
    const FunctionFacts& facts;
    const Computation& computation;
    const Summaries& summaries;
    const Definitions& terms;
    const DefUse& uses;

    Procedure(const Analysis& context, const Function& body, const Summaries& children)
        : analysis(context),
          fn(body),
          facts(context.facts_for(body)),
          computation(context.computation(fn)),
          summaries(children),
          terms(context.definitions(fn)),
          uses(context.def_use(fn)) {}

    bool
    private_value(Id id) const {
        return uses.users(id).size() == 1 && !semantics::local_escapes(fn, id);
    }

    bool
    slot(const ModuleStep& step, Footprint& out) const {
        const auto& op = step.op;
        const Member* raw = analysis.member(semantics::receiver_type(fn), step.member);
        if (!raw)
            return false;
        if (op == "conv2d") {
            if (out.shuffled || option(step.attributes, "padding_mode") == "circular")
                return false;
            out.layers.push_back({Operator::Convolution});
            out.convolutions.push_back({step.member});
        } else if (op == "pixel_shuffle") {
            out.shuffled = true;
            out.layers.push_back({Operator::Shuffle});
        } else if (op == "batch_norm") {
            if (semantics::state_present(*raw, "running_mean") == false)
                return false;
            out.layers.push_back({});
        } else if (tensor_ir::classify(op) == tensor_ir::Operator::Pointwise) {
            const ModuleInput mode = semantics::module_input(*raw);
            if (mode == ModuleInput::Unknown)
                return false;
            out.layers.push_back({.inplace = mode == ModuleInput::Write});
        } else if (!semantics::eval_identity(op)) {
            const Function* target = analysis.modules().method(step.target, "forward");
            if (!target)
                return false;
            const auto body = summaries.find(target->symbol);
            if (body == summaries.end() || !out.append(body->second, step.member))
                return false;
            out.callees.push_back(target->symbol);
        }
        return true;
    }

    // A tile supplies a smaller image, never a new weight or a different
    // stride. Values built from module state and scalar arguments are
    // invariant across strips. Shape reads of the local activation are not.
    bool
    invariant(Id id, Id image) const {
        if (id == image)
            return false;
        const Term& term = *terms.at(id);
        if (computation.state(id)
            || term.op == "argument"
            || term.op == "constant"
            || term.op == "member")
            return true;
        if (term.effect != Effect::Pure)
            return false;
        if (term.op != "list"
            && term.op != "tuple"
            && tensor_ir::classify(term.op) != tensor_ir::Operator::Pointwise)
            return false;
        return std::ranges::all_of(term.inputs, [&](Id child) { return invariant(child, image); });
    }

    bool
    functional_conv(const Term& term, Footprint& out) const {
        const auto weight_slot = semantics::option_slot(term, "weight");
        if (!weight_slot)
            return false;
        const auto* weight = computation.state(term.inputs[*weight_slot]);
        const auto data = semantics::data_slot(term);
        std::vector<semantics::TensorFacts> operands(term.inputs.size());
        for (Size i = 0; i < operands.size(); ++i) {
            const Id id = term.inputs[i];
            if (i != data && !invariant(id, term.inputs[data]))
                return false;
            if (const auto it = facts.facts.find(id); it != facts.facts.end())
                operands[i] = it->second;
        }
        if (weight && !operands[*weight_slot].type.shape)
            operands[*weight_slot].type = weight->type;
        const auto spec = semantics::convolution_spec(term, operands);
        if (!spec || spec->kind.rank != 2 || spec->kind.transposed)
            return false;
        const auto layer = convolution(spec->attributes);
        if (!layer)
            return false;
        out.layers.push_back(*layer);
        out.convolutions.push_back(
            {weight ? weight->member : std::string{}, Functional{fn.symbol, {}, term.id}}
        );
        return true;
    }

    bool
    stage(const Term& term, Footprint& out) const {
        if (term.inputs.empty()
            || !term.dependencies.empty()
            || term.attributes.contains("starred")
            || term.attributes.contains("unbound_operands"))
            return false;
        if (const auto* call = computation.call(term.id)) {
            if (call->inputs.size() != 1 || call->steps.empty())
                return false;
            for (const auto step : call->steps)
                if (!slot(*computation.step(step), out))
                    return false;
            return true;
        }
        if (term.effect != Effect::Pure && term.effect != Effect::Write)
            return false;
        if (term.op == "conv2d" || term.op == "convolution")
            return functional_conv(term, out);
        const bool shuffle = term.op == "pixel_shuffle";
        if (!shuffle && tensor_ir::classify(term.op) != tensor_ir::Operator::Pointwise)
            return false;
        const Size data = semantics::data_slot(term);
        for (Size i = 0; i < term.inputs.size(); ++i) {
            if (i == data)
                continue;
            const auto* arg = terms.at(term.inputs[i]);
            if (!semantics::literal(*arg)
                && !semantics::number(terms, arg->id)
                && !(shuffle && arg->op == "member" && option(*arg, "kind") == "field"))
                return false;
        }
        out.shuffled = shuffle;
        out.layers.push_back(
            {.op = shuffle ? Operator::Shuffle : Operator::Activation,
             .inplace = term.effect == Effect::Write}
        );
        return true;
    }
};

// Scan once in evaluation order. The only joins inside a strip are through
// the image SSA value; a second live use makes that value a region boundary.
// A pure scalar or a state read explains an operand and adds no image work.
struct Path {
    Id incoming{}, outgoing{}, block{};
    Footprint footprint;
    std::vector<Id> origins;

    bool
    append(const Procedure& fn, const Term& term, const Footprint& next) {
        const Id input = term.inputs[semantics::data_slot(term)];
        if (origins.empty()) {
            incoming = input;
            block = term.block;
        } else if (term.block != block || input != outgoing || !fn.private_value(outgoing)) {
            return false;
        }
        if (!footprint.append(next))
            return false;
        outgoing = term.id;
        origins.push_back(term.id);
        return true;
    }

    void
    emit(const Procedure& fn, Cuts& cuts) const {
        if (footprint.convolutions.empty() || footprint.layers.front().inplace)
            return;
        const auto facts = fn.facts.facts.find(incoming);
        if (facts == fn.facts.facts.end())
            return;
        const auto input = image(fn.analysis, facts->second.type);
        if (!input)
            return;
        // A shared definition can serve instances with different widths
        // and kernels. Compose paths symbolically; specialize state only at
        // the receiver that owns this quote. A symbolic callee can therefore
        // still form a concrete multi-layer schedule in its caller.
        std::vector<Layer> layers = footprint.layers;
        Size index = 0;
        for (auto& layer : layers) {
            if (layer.op != Operator::Convolution)
                continue;
            const auto& site = footprint.convolutions[index++];
            if (site.functional)
                continue;
            const auto field = semantics::workload::resolve(
                fn.analysis.declarations(),
                semantics::receiver_type(fn.fn),
                site.member,
                fn.facts
            );
            if (!field)
                return;
            const auto spec = convolution(field->attributes);
            if (!spec)
                return;
            layer = *spec;
        }
        Plan prices = price(fn.analysis.target, layers, *input);
        if (!prices.options.empty())
            cuts.push_back(
                {fn.fn.symbol,
                 incoming,
                 outgoing,
                 origins,
                 footprint.convolutions,
                 footprint.callees,
                 std::move(prices)}
            );
    }
};

bool
scaffold(const Procedure& proc, const Term& term) {
    if (term.op == "argument"
        || term.op == "constant"
        || term.op == "member"
        || proc.computation.state(term.id))
        return true;
    if (term.effect != Effect::Pure)
        return false;
    if (term.op == "tuple" || term.op == "list")
        return std::ranges::all_of(term.inputs, [&](Id id) {
            return semantics::literal(*proc.terms.at(id)).has_value();
        });
    return semantics::value_kind(term) == semantics::ValueKind::Scalar
           || semantics::number(proc.terms, term.id);
}

void
discover(const Procedure& proc, Summaries& summaries, Cuts& cuts) {
    const auto& fn = proc.fn;
    Path path;
    bool entire = fn.parameters.size() == 2
                  && fn.outputs.size() == 1
                  && !fn.attributes.contains("decorated")
                  && !fn.attributes.contains("async");
    const auto flush = [&]() {
        path.emit(proc, cuts);
        entire = false;
        path = {};
    };
    for (const Term& term : fn.terms) {
        if (term.op == "return" || scaffold(proc, term))
            continue;
        Footprint stage;
        if (!proc.stage(term, stage)) {
            flush();
            continue;
        }
        if (!path.append(proc, term, stage)) {
            flush();
            path.append(proc, term, stage);
        }
    }
    path.emit(proc, cuts);
    if (entire
        && !path.origins.empty()
        && fn.terms.size() > 1
        && path.incoming == fn.terms[1].id
        && path.outgoing == fn.outputs.front())
        summaries.emplace(fn.symbol, std::move(path.footprint));
}
} // namespace

Cuts
plan(const Analysis& analysis) {
    if ((!analysis.settings.inference && !analysis.settings.frozen)
        || analysis.policy.numerics == rewrites::Numerics::Exact)
        return {};
    Summaries summaries;
    Cuts cuts;
    // The linker supplies callee-first order. Whole-body footprints compose
    // into the caller even when the child lacks an independently priced input.
    for (const Function& fn : analysis.linked.program.functions)
        discover(Procedure(analysis, fn, summaries), summaries, cuts);
    return cuts;
}
} // namespace proofline::transformation::deploy::strips
