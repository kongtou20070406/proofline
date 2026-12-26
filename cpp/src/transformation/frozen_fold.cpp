#include "frozen_internal.hpp"
#include "machine_extent.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"
#include "structural_gain.hpp"

#include <algorithm>
#include <array>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using semantics::Constructors;
using semantics::Function;
using semantics::option;
using semantics::Term;

using Pair = frozen::FoldPair;

std::optional<Pair>
compatible(std::string_view layer, std::string_view norm) {
    const auto rank = semantics::batch_norm_rank(norm);
    if (!rank)
        return {};
    const auto op = semantics::module_op(layer);
    const auto conv = semantics::convolution_kind(op);
    if (conv ? conv->lazy || conv->rank != *rank : (op != "linear" || *rank != 1))
        return {};
    // BatchNorm1d and Linear share the normalized axis only on matrices.
    return Pair{
        std::string(layer),
        std::string(norm),
        conv ? *rank + 2 : 2,
        conv && conv->transposed ? std::string(op) : std::string{}
    };
}

std::string_view
module(const Body& body, const Constructors& constructors, const Term& term) {
    if (const auto* call = body.computation.call(term.id)) {
        const auto* layer = body.computation.step(term.id);
        if (!call->containers.empty() || !layer)
            return {};
        if (option(layer->attributes, "track_running_stats") == "False")
            return {};
        return constructors.target(layer->target);
    }
    if (term.op != "call_module" && term.op != "call_method")
        return {};
    const auto* member =
        body.analysis.member(semantics::receiver_type(body.function), option(term, "member"));
    if (!member || option(member->attributes, "track_running_stats") == "False")
        return {};
    return constructors.target(member->target);
}

// Price the *difference* around the common convolution/matmul. A plain
// PyTorch convolution gaining a bias can replace BN with a separate add,
// rather than removing an entire launch (see the ResNet20 CUDA inventory).
// Unknown dimensions leave a structural offer open to measured overrides.
Estimate
filter_cost(
    const Analysis& context,
    const semantics::ValueType& input,
    std::size_t rank,
    double elements,
    double channels,
    double weights,
    std::size_t groups,
    bool biased
) {
    const machine::Target& target =
        context.target ? *context.target : machine::nominal(context.settings.dtype);
    const auto transfer = [&](double ops, double values, std::size_t launches) {
        return machine::estimate(
            target,
            {.work = ops,
             .bytes = values * target.element_bytes,
             .launches = launches,
             .peak_bytes = {}}
        );
    };
    auto original = transfer(2 * elements, 2 * elements + 4 * channels, 1);
    machine::Cost folded;
    if (rank > 2 && !biased && context.settings.backend != Backend::Inductor) {
        const bool depthwise = groups > 1
                               && input.shape
                               && input.shape->size() == rank
                               && machine::extent(input.shape->at(1)) == groups;
        if (!depthwise)
            folded = transfer(elements, 2 * elements + channels, 1);
    }
    // Eager preparation: seven per-channel scale/shift operations followed
    // by a single read and write of each filter coefficient.
    folded.setup_us = transfer(weights + 7 * channels, 2 * weights + 20 * channels, 8).us;
    // BN materializes an extra, unnormalized activation. After folding only
    // the prepared filter and its bias stay resident across steady-state calls.
    original.peak_bytes = elements * target.element_bytes;
    folded.retained_bytes = (weights + channels) * target.element_bytes;
    folded.peak_bytes = folded.retained_bytes;
    return Estimate{original, folded};
}

std::optional<Estimate>
estimate(
    const Analysis& context,
    const semantics::Member& member,
    const semantics::ValueType& input,
    const semantics::ValueType& output,
    std::string_view flops
) {
    const auto op = semantics::module_op(member.target);
    const auto conv = semantics::convolution_kind(op);
    const std::size_t rank = conv ? conv->rank + 2 : 2;
    if (!output.shape || (!conv && op != "linear") || output.shape->size() != rank)
        return {};
    const auto& shape = *output.shape;
    double elements = 1.;
    for (const auto& dim : shape)
        elements *= machine::extent(dim);
    if (!elements)
        return {};
    const double channels = machine::extent(shape[1]);
    // Call-edge shapes can be concrete even when a shared definition has
    // symbolic work. Reuse the same affine transfer rule with those operands.
    double work = machine::extent(flops);
    if (!work && input.shape) {
        auto layer = member;
        layer.attributes[rank == 2 ? "out_features" : "out_channels"] = shape[1];
        semantics::TensorFacts operand;
        operand.type = input;
        work = machine::extent(semantics::infer_module(layer, operand).flops);
    }
    if (!work)
        return {};
    // Each filter coefficient contributes one multiply-add per output
    // position (per input position in a transposed convolution).
    double positions = elements / channels;
    if (conv && conv->transposed) {
        if (!input.shape || input.shape->size() != rank)
            return {};
        positions = machine::extent(input.shape->front());
        for (std::size_t i = 2; i < rank; ++i)
            positions *= machine::extent(input.shape->at(i));
        if (!positions)
            return {};
    }
    const double weights = work / (2 * positions);
    const auto& attrs = member.attributes;
    const auto groups = attrs.contains("groups") ? machine::extent(attrs.at("groups")) : 1;
    return filter_cost(
        context,
        input,
        rank,
        elements,
        channels,
        weights,
        groups,
        option(attrs, "bias") != "False"
    );
}

void
price(
    const Analysis& context,
    const Term& layer,
    const semantics::FunctionFacts* facts,
    frozen::Plan& family
) {
    if (!facts)
        return;
    const auto* function = context.linked_function(family.symbol);
    const auto* step = context.computation(*function).step(layer.id);
    const auto* member = context.member(
        semantics::receiver_type(*function),
        step ? step->member : option(layer, "member")
    );
    const auto& ports = std::get<frozen::Fold>(family.recipe).ports;
    const auto in = facts->facts.find(family.inputs.front()), out = facts->facts.find(layer.id);
    if ((!member && !ports) || in == facts->facts.end() || out == facts->facts.end())
        return;
    const auto costs = per_invocation(
        context,
        family.symbol,
        family,
        [&](const Actuals& actuals) -> std::optional<Estimate> {
            const auto input = semantics::workload::specialize(in->second.type, actuals);
            const auto output = semantics::workload::specialize(out->second.type, actuals);
            if (member)
                return estimate(
                    context,
                    *member,
                    input,
                    output,
                    semantics::workload::substitute(out->second.flops, actuals)
                );
            const auto& operand = *context.computation(*function).state(ports->weight);
            const auto weight = semantics::workload::specialize(operand.type, actuals);
            if (!weight.shape || !output.shape || output.shape->size() < 2)
                return {};
            double elements = 1., weights = 1.;
            for (const auto& dim : *output.shape)
                elements *= machine::extent(dim);
            for (const auto& dim : *weight.shape)
                weights *= machine::extent(dim);
            if (!elements || !weights)
                return {};
            return filter_cost(
                context,
                input,
                output.shape->size(),
                elements,
                machine::extent(output.shape->at(1)),
                weights,
                ports->groups,
                ports->bias.has_value()
            );
        }
    );
    if (costs) {
        family.original = costs->baseline;
        family.cost = costs->cached;
    }
}

// A Sequential edit belongs to its constructor; the intermediate shapes
// belong to forward invocations. Join on the declaration, not a class name.
struct SequenceCall {
    const semantics::FunctionFacts& summary;
    const std::string& owner;
    const std::string& name;
    Id input;
    const std::vector<semantics::TensorFacts>& slots;

    const semantics::Member*
    slot(const Analysis& context, std::size_t i) const {
        return context.member(owner, semantics::sequence_slot(name, i));
    }
};

using SequenceUses = std::map<std::pair<std::string_view, Id>, std::vector<SequenceCall>>;

SequenceUses
sequence_uses(const Analysis& context) {
    SequenceUses uses;
    using Assignments = std::unordered_map<std::string_view, Id>;
    std::unordered_map<const Function*, Assignments> declarations;
    for (const auto& summary : context.linked.functions) {
        if (summary.slots.empty())
            continue;
        const auto* fn = context.linked_function(summary.symbol);
        if (!fn)
            continue;
        for (const Term& term : fn->terms) {
            const auto slots = summary.slots.find(term.id);
            if (slots == summary.slots.end()
                || !term.attributes.contains("member")
                || term.inputs.empty())
                continue;
            const auto* group =
                context.member(semantics::receiver_type(*fn), term.attributes.at("member"));
            const auto* init = context.modules().method(semantics::receiver_type(*fn), "__init__");
            if (!group || !init)
                continue;
            const auto [it, fresh] = declarations.try_emplace(init);
            if (fresh)
                for (const Term& assignment : init->terms) {
                    if (assignment.op == "setattr" && assignment.inputs.size() == 2)
                        it->second.insert_or_assign(
                            option(assignment, "name"),
                            assignment.inputs[1]
                        );
                }
            const auto binding = it->second.find(group->name);
            if (binding != it->second.end())
                uses[{init->symbol, binding->second}].push_back(
                    {summary,
                     semantics::receiver_type(*fn),
                     group->name,
                     term.inputs.front(),
                     slots->second}
                );
        }
    }
    return uses;
}

void
price_container(
    const Analysis& context,
    const std::vector<std::size_t>& positions,
    const std::vector<SequenceCall>& calls,
    frozen::Plan& family
) {
    const auto& symbol = calls.front().summary.symbol;
    const auto costs = per_invocation(
        context,
        symbol,
        family,
        [&](const Actuals& actuals) -> std::optional<Estimate> {
            Estimate total;
            double live = 0., retained = 0.;
            for (const SequenceCall& call : calls) {
                if (call.summary.symbol != symbol)
                    return {};
                // Intermediate slot facts include custom child forwards.
                // Apply the same edge bindings as the parent graph instead
                // of re-running shape transfer on a guessed module chain.
                if (positions.back() >= call.slots.size())
                    return {};
                for (const auto index : positions) {
                    const auto* member = call.slot(context, index);
                    if (!member)
                        return {};
                    const auto& x =
                        index ? call.slots[index - 1] : call.summary.facts.at(call.input);
                    const auto& y = call.slots[index];
                    auto pair = estimate(
                        context,
                        *member,
                        semantics::workload::specialize(x.type, actuals),
                        semantics::workload::specialize(y.type, actuals),
                        semantics::workload::substitute(y.flops, actuals)
                    );
                    if (!pair)
                        return {};
                    // Calls to an existing container reuse the same snapshots.
                    if (&call == &calls.front())
                        retained += pair->cached.retained_bytes;
                    else
                        pair->cached.setup_us = 0.;
                    total.baseline = machine::sequence(total.baseline, pair->baseline);
                    total.cached = machine::sequence(total.cached, pair->cached);
                    live = std::max(live, *pair->baseline.peak_bytes);
                }
            }
            // Activation lifetimes are disjoint, snapshots coexist.
            total.baseline.peak_bytes = live;
            total.cached.peak_bytes = total.cached.retained_bytes = retained;
            return total;
        }
    );
    if (costs) {
        family.original = costs->baseline;
        family.cost = costs->cached;
    }
}

void
append(
    frozen::Plan& plan,
    frozen::Fold& fold,
    std::size_t pos,
    const Pair& pair,
    Id source,
    Id norm
) {
    fold.positions.push_back(pos);
    fold.operations.push_back(pair);
    plan.origins.insert(plan.origins.end(), {source, norm});
    plan.operations.emplace_back(semantics::module_op(pair.layer));
    plan.operations.emplace_back(semantics::module_op(pair.norm));
}

void
container(
    const Body& body,
    const Constructors& constructors,
    const SequenceUses& sequences,
    const Term& seq,
    frozen::Plans& plans
) {
    const auto ids = semantics::constructor_slots(seq, body.terms);
    if (ids.size() < 2)
        return;
    frozen::Fold fold;
    fold.count = ids.size();
    frozen::Plan plan;
    plan.symbol = body.function.symbol;
    plan.root = seq.id;
    plan.rule = "batch_norm_fold";
    plan.implementation = "folded";
    plan.reason = "Fold adjacent affine and BatchNorm slots while retaining checkpoint keys";
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
        const auto& layer = body.at(ids[i]);
        const auto& norm = body.at(ids[i + 1]);
        const auto pair = compatible(constructors.target(layer), constructors.target(norm));
        if (!pair || constructors.argument(norm, body.terms, "track_running_stats") == "False")
            continue;
        append(plan, fold, i, *pair, layer.id, norm.id);
        const auto channels = constructors.argument(norm, body.terms, "num_features");
        plan.channels.emplace_back(channels.value_or(""));
        ++i;
    }
    if (fold.positions.empty())
        return;
    if (const auto site = sequences.find({plan.symbol, seq.id}); site != sequences.end()) {
        for (const auto& use : site->second)
            for (const auto index : fold.positions) {
                plan.state.push_back(semantics::sequence_slot(use.name, index));
                plan.state.push_back(semantics::sequence_slot(use.name, index + 1));
            }
        price_container(body.analysis, fold.positions, site->second, plan);
    }
    plan.gain = machine::structural_gain(fold.positions.size(), 0., plan.original, plan.cost);
    plan.recipe = std::move(fold);
    plans.push_back(std::move(plan));
}

// Only state-backed operands can be prepared across invocations. Keep
// dynamic scalar or data inputs on the activation path.
bool
read(const Body& body, Id id, std::optional<Id>& value) {
    if (semantics::none(body.terms, id))
        return true;
    const auto* state = body.computation.state(id);
    if (!state || state->member.empty())
        return false;
    if (!state->absent)
        value = id;
    return true;
}

void
explicit_fold(
    const Body& body,
    const Term& layer,
    const Term& norm,
    std::string_view layer_name,
    std::string_view norm_name,
    frozen::Plans& plans
) {
    const auto& math = body.computation;
    frozen::FoldPorts ports;
    std::vector<Id> origins{layer.id, norm.id};
    Id input = -1;
    const auto module_state = [&](const Term& term, std::string_view role) -> std::optional<Id> {
        const auto* step = math.step(term.id);
        if (!step)
            return {};
        for (Id operand : step->inputs)
            if (const auto* state = math.state(operand);
                state && state->implicit && state->origin == term.id && state->role == role)
                return operand;
        return {};
    };
    if (norm_name.empty()) {
        std::array<Id, 9> args;
        if (norm.op != "batch_norm" || !semantics::bind_operands(norm, args) || args[0] != layer.id)
            return;
        if (norm.effect != semantics::Effect::Pure) {
            // Evaluation mode at the region entry also determines an
            // explicit training=self.training argument on the same owner.
            if (norm.effect != semantics::Effect::State
                || args[5] == -1
                || !semantics::selection::owner_member(body.function, body.at(args[5]), "training"))
                return;
            origins.push_back(args[5]);
        }
        std::optional<Id> mean, variance;
        if (!read(body, args[1], mean)
            || !read(body, args[2], variance)
            || !mean
            || !variance
            || !read(body, args[3], ports.scale)
            || !read(body, args[4], ports.shift))
            return;
        ports.mean = *mean;
        ports.variance = *variance;
        if (args[7] != -1 || semantics::find_option(norm, "eps")) {
            const auto epsilon = semantics::number(body.terms, norm, args[7], "eps");
            if (!epsilon)
                return;
            ports.epsilon = *epsilon;
        }
    } else {
        const auto mean = module_state(norm, "running_mean");
        const auto variance = module_state(norm, "running_var");
        if (!mean || !variance)
            return;
        ports.mean = *mean;
        ports.variance = *variance;
        ports.scale = module_state(norm, "weight");
        ports.shift = module_state(norm, "bias");
    }
    const auto conv = semantics::convolution_kind(
        layer_name.empty() ? std::string_view(layer.op) : semantics::module_op(layer_name)
    );
    if (conv) {
        if (conv->lazy)
            return;
        ports.op = layer_name.empty() ? std::string(layer.op)
                                      : std::string(semantics::module_op(layer_name));
        if (layer_name.empty()) {
            std::array<Id, 8> args;
            if (layer.effect != semantics::Effect::Pure || !semantics::bind_operands(layer, args))
                return;
            std::optional<Id> filter;
            if (args[0] == -1
                || !read(body, args[1], filter)
                || !filter
                || !read(body, args[2], ports.bias))
                return;
            input = args[0];
            ports.weight = *filter;
            const auto names = semantics::parameter_names(layer.op);
            for (std::size_t i = 3; i < names.size(); ++i)
                if (args[i] != -1)
                    ports.options.emplace_back(names[i], args[i]);
            if (args[6] != -1 || semantics::find_option(layer, "groups")) {
                const auto groups = semantics::number(body.terms, layer, args[6], "groups");
                if (!groups || *groups < 1)
                    return;
                ports.groups = static_cast<std::size_t>(*groups);
            }
        } else {
            const auto filter = module_state(layer, "weight");
            if (!filter)
                return;
            ports.weight = *filter;
            ports.bias = module_state(layer, "bias");
            input = layer.inputs.front();
        }
    } else {
        const auto affine = semantics::state_projection(layer, math, body.terms);
        if (!affine)
            return;
        input = affine->input;
        ports.op = "linear";
        ports.weight = affine->weight;
        ports.bias = affine->bias;
        ports.transpose = affine->transpose;
    }
    const auto rank = conv ? conv->rank + 2 : 2;
    if ((!norm_name.empty() && semantics::batch_norm_rank(norm_name) != (conv ? conv->rank : 1))
        || (layer.type.shape && layer.type.shape->size() != rank))
        return;
    frozen::Plan plan;
    plan.symbol = body.function.symbol;
    plan.rule = "batch_norm_fold";
    plan.implementation = "folded";
    plan.root = norm.id;
    plan.inputs.push_back(input);
    if (!body.composable(origins))
        return;
    plan.origins = std::move(origins);
    plan.operations = {ports.op, "batch_norm"};
    plan.reason = "Fold stored moments and affine state into a single filter";
    const auto visit_state = [&](Id id) {
        const auto& state = *math.state(id);
        plan.state.push_back(state.member);
    };
    visit_state(ports.weight);
    if (ports.bias)
        visit_state(*ports.bias);
    visit_state(ports.mean);
    visit_state(ports.variance);
    if (ports.scale)
        visit_state(*ports.scale);
    if (ports.shift)
        visit_state(*ports.shift);
    if (layer.type.shape)
        plan.channels.push_back((*layer.type.shape)[1]);
    frozen::Fold fold;
    fold.operations.push_back(
        Pair{
            std::string(layer_name),
            std::string(norm_name),
            rank,
            conv && conv->transposed ? ports.op : std::string{}
        }
    );
    fold.ports = std::move(ports);
    plan.recipe = std::move(fold);
    price(body.analysis, layer, body.analysis.summary(plan.symbol), plan);
    plan.gain = machine::structural_gain(1., 0., plan.original, plan.cost);
    plans.push_back(std::move(plan));
}
} // namespace

void
fold(const Analysis& context, Bodies& bodies, frozen::Plans& families) {
    if (!rewrites::fold(false, context.policy).apply)
        return;
    const Constructors constructors(context.program);
    const SequenceUses sequences = sequence_uses(context);
    for (const Function& original : context.program.functions) {
        if (!context.reachable(original.symbol))
            continue;
        const Body& body = bodies.get(original);
        const Function& fn = body.function;
        for (const Term& term : fn.terms) {
            if (term.op == "call" && semantics::module_op(term.target) == "sequential") {
                container(body, constructors, sequences, term, families);
                continue;
            }
            const bool functional = term.op == "batch_norm";
            if ((!functional && term.op != "call_module" && term.op != "call_method")
                || term.attributes.contains("explicit")
                || term.inputs.empty())
                continue;
            const auto norm = functional ? std::string_view{} : module(body, constructors, term);
            if (!functional && !semantics::batch_norm_rank(norm))
                continue;
            const auto index = semantics::data_slot(term);
            const Term* layer = &body.at(term.inputs[index]);
            if (body.uses(layer->id).size() != 1
                || layer->block != term.block
                || layer->attributes.contains("explicit")
                || layer->inputs.empty()
                || std::ranges::contains(fn.outputs, layer->id))
                continue;
            const auto layer_name = module(body, constructors, *layer);
            const auto delegated = [&](const Term& op) {
                const auto* step = body.computation.step(op.id);
                return step && !step->wrappers.empty();
            };
            if (functional || layer_name.empty() || delegated(term) || delegated(*layer)) {
                explicit_fold(body, *layer, term, layer_name, norm, families);
                continue;
            }
            if (layer->inputs.size() != 1
                || term.inputs.size() != 1
                || !body.composable(std::array{layer->id, term.id}))
                continue;
            const auto pair = compatible(layer_name, norm);
            if (!pair || (layer->type.shape && layer->type.shape->size() != pair->rank))
                continue;
            frozen::Fold fold;
            frozen::Plan plan;
            plan.symbol = fn.symbol;
            plan.rule = "batch_norm_fold";
            plan.root = term.id;
            plan.inputs.push_back(layer->inputs.front());
            plan.implementation = "folded";
            plan.reason = "Fold the affine producer into its only BatchNorm consumer";
            append(plan, fold, 0, *pair, layer->id, term.id);
            plan.state.emplace_back(option(*layer, "member"));
            plan.state.emplace_back(option(term, "member"));
            if (layer->type.shape && layer->type.shape->size() >= 2)
                plan.channels.push_back((*layer->type.shape)[1]);
            plan.recipe = std::move(fold);
            price(context, *layer, context.summary(fn.symbol), plan);
            plan.gain = machine::structural_gain(1., 0., plan.original, plan.cost);
            families.push_back(std::move(plan));
        }
    }
}

} // namespace proofline::transformation::deploy::weights_detail
