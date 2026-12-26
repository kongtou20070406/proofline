#include "proofline/transformation/standard_pattern.hpp"

#include "proofline/semantics/normalization.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <unordered_map>

namespace proofline::transformation::tensor_ir {
namespace {
using semantics::Effect;
using Definition = semantics::Function;
using semantics::Modules;
using semantics::Term;
using Value = const Term*;

std::string_view
attribute(Value value, std::string_view key) {
    return value ? semantics::option(*value, key) : std::string_view{};
}

bool
is(Value value, std::string_view op, std::size_t arity) {
    return value
           && value->op == op
           && value->inputs.size() == arity
           && !value->attributes.contains("starred")
           && value->writes.empty()
           && value->effect != Effect::Write;
}

using semantics::number;

// Pattern matching deals only in dataflow identities. Source spelling and
// statement ownership enter later when a particular alternative is rendered.
class Graph {
public:
    const Definition& function;
    const Modules* functions;
    using Uses = std::unordered_map<Id, std::size_t>;

    Graph(const Definition& fn, const Modules* fs)
        : function(fn),
          functions(fs) {
        definitions_.reserve(fn.terms.size());
        for (const Term& value : fn.terms) {
            definitions_.emplace(value.id, &value);
            if (value.effect != Effect::Pure && value.effect != Effect::State)
                barriers_.push_back(&value);
        }
        // The cone traversal counts edges too, so comparing counts proves
        // all dependent values remain inside without building users lists.
        uses_.resize(fn.terms.size());
        const auto observe = [&](Id id) {
            if (const Value value = find(id))
                ++uses_[value - fn.terms.data()];
        };
        for (const Term& value : fn.terms) {
            for (Id input : value.inputs)
                observe(input);
            for (Id input : value.dependencies)
                observe(input);
            if (value.alias && std::ranges::find(value.inputs, *value.alias) == value.inputs.end())
                observe(*value.alias);
            for (Id input : value.writes)
                if (std::ranges::find(value.inputs, input) == value.inputs.end())
                    observe(input);
        }
        for (Id output : fn.outputs)
            observe(output);
        for (const auto& block : fn.blocks)
            if (block.condition)
                observe(*block.condition);
    }

    Value
    find(Id id) const {
        const auto it = definitions_.find(id);
        return it == definitions_.end() ? nullptr : it->second;
    }

    std::size_t
    uses(Value value) const {
        return uses_[value - function.terms.data()];
    }

    bool
    binary(Value value, std::string_view op) const {
        return value
               && value->op == op
               && semantics::binary_operands(definitions_, *value).has_value();
    }

    std::optional<semantics::MatrixTranspose>
    transpose(Value term) const {
        return term ? semantics::matrix_transpose(*term, definitions_) : std::nullopt;
    }

    bool
    closed_between(
        Value start,
        Value end,
        const Uses& region,
        const StandardPattern& pattern
    ) const {
        auto it = std::ranges::lower_bound(barriers_, start);
        for (; it != barriers_.end() && *it < end; ++it) {
            const Id id = (*it)->id;
            if (!region.contains(id)
                && pattern.epsilon != id
                && pattern.scale != id
                && std::ranges::find(pattern.inputs, id) == pattern.inputs.end())
                return false;
        }
        return true;
    }

    Value
    arg(Value op, std::size_t position = 0) const {
        if (!op || position >= op->inputs.size())
            return nullptr;
        if (op->attributes.contains("keywords")) {
            const auto schema = semantics::parameter_names(op->op);
            if (position < schema.size())
                return option(op, position, schema[position]);
        }
        return find(op->inputs[position]);
    }

    Value
    option(Value op, std::size_t position, std::string_view name) const {
        if (!op)
            return nullptr;
        const auto slot = semantics::option_slot(op->inputs.size(), op->attributes, position, name);
        return slot ? find(op->inputs[*slot]) : nullptr;
    }

    std::optional<double>
    literal(Value op) const {
        return op ? semantics::number(definitions_, op->id) : std::nullopt;
    }

    std::optional<double>
    numeric_option(Value op, std::size_t position, std::string_view key) const {
        const Value value = option(op, position, key);
        return semantics::single_number(definitions_, *op, value ? value->id : -1, key);
    }

    bool
    flag(Value op, std::size_t position, std::string_view key, bool expected) const {
        const Value value = option(op, position, key);
        const auto text = value ? semantics::literal(*value).value_or(std::string_view{})
                                : semantics::option(*op, key);
        return expected ? (text == "True" || text == "true" || text == "1")
                        : (text == "False" || text == "false" || text == "0");
    }

    std::optional<semantics::ReductionAxes>
    reduction_axes(Value op) const {
        if (!op || op->effect != Effect::Pure || op->inputs.empty())
            return {};
        const bool variance = op->op == "var";
        // LayerNorm divides by N. torch.var defaults to a denominator of
        // N - 1, expressed as either 'correction' or the older 'unbiased'.
        if (variance && !flag(op, 2, "unbiased", false) && numeric_option(op, 2, "correction") != 0)
            return {};
        if (!flag(op, variance ? 3 : 2, "keepdim", true))
            return {};
        return semantics::reduction_axes(*op, definitions_);
    }

    std::optional<semantics::FeatureAxis>
    last(Value op) const {
        if (!op || op->effect != Effect::Pure)
            return {};
        if (op->op != "softmax") {
            const auto axes = reduction_axes(op);
            if (!axes || axes->count != 1)
                return {};
            return semantics::FeatureAxis{axes->input, axes->rank};
        }
        const auto axis = semantics::last_axis(*op, definitions_);
        const Value input = axis ? find(axis->input) : nullptr;
        return input && axis->proven(input->type) ? axis : std::nullopt;
    }

    const Definition*
    callee(Value call) const {
        if (!call
            || call->target.empty()
            || call->attributes.contains("starred")
            || call->attributes.contains("decorated")
            || call->attributes.contains("dynamic"))
            return nullptr;
        const Definition* helper = functions ? functions->function(call->target) : nullptr;
        if (!helper)
            return nullptr;
        const Definition& fn = *helper;
        if (fn.blocks.size() > 1
            || fn.outputs.size() != 1
            || fn.attributes.contains("decorated")
            || fn.attributes.contains("async"))
            return nullptr;
        return &fn;
    }

private:
    semantics::Definitions definitions_;
    std::vector<Value> barriers_;
    std::vector<std::size_t> uses_;
};

struct Pattern {
    std::string op;
    std::vector<Value> inputs;
    Value epsilon{}, scale{};
    std::optional<StandardPattern::MemberRead> inherited_epsilon;
    std::optional<double> numeric_epsilon;
    bool fp32_only{}, reciprocal{}, invert_mask{};
    Value helper{};
    std::size_t trailing_axes{1};
    std::optional<std::size_t> rank, key_rank;
};

// A custom helper is transparent here only if its output expression accounts
// for all its work. A logging call or a write inside the helper stays observable.
bool
transparent(const Definition& fn, Value helper = nullptr) {
    for (const Term& term : fn.terms)
        if (&term != helper && term.effect != Effect::Pure && term.op != "return")
            return false;
    return true;
}

Value
square_input(const Graph& g, Value op) {
    if (is(op, "square", 1)
        || ((is(op, "pow", 2) || is(op, "pow", 1)) && g.numeric_option(op, 1, "exponent") == 2)
        || (g.binary(op, "mul") && g.arg(op) == g.arg(op, 1)))
        return g.arg(op);
    return nullptr;
}

bool
scalar(const Graph& g, Value value) {
    if (!value)
        return false;
    if (g.literal(value) || semantics::value_kind(*value) == semantics::ValueKind::Scalar)
        return true;
    if (value->op == "member")
        return attribute(value, "kind") == "field" || value->effect == Effect::State;
    if (value->op == "argument")
        return !value->type.shape && attribute(value, "annotation") != "torch.Tensor";
    if (is(value, "size", 2) || (is(value, "getitem", 2) && is(g.arg(value), "shape", 1)))
        return true;
    if (value->target == "math.sqrt" && is(value, "call", 1))
        return scalar(g, g.arg(value));
    if (is(value, "pow", 2))
        return scalar(g, g.arg(value)) && g.literal(g.arg(value, 1)).has_value();
    return false;
}

struct Feature {
    Value input{};
    std::optional<std::size_t> rank;
};

Feature
centering_input(const Graph& g, Value op, std::size_t count) {
    if (!g.binary(op, "sub"))
        return {};
    const Value mean = g.arg(op, 1);
    if (!mean || mean->op != "mean")
        return {};
    const auto axes = g.reduction_axes(mean);
    if (!axes || axes->count != count || g.find(axes->input) != g.arg(op))
        return {};
    return {g.arg(op), axes->rank};
}

bool
affine_operand(Value value) {
    return value && (value->op == "parameter" || value->op == "argument" || value->op == "member");
}

std::optional<Pattern>
normalization_core(const Graph& g, Value root) {
    // Match both x * rsqrt(mean(square(x)) + eps) and x / sqrt(...).
    if (!g.binary(root, "mul") && !g.binary(root, "div") && !g.binary(root, "true_divide"))
        return {};
    const bool mul = root->op == "mul";
    Value input = g.arg(root), inverse = g.arg(root, 1);
    if (mul && is(input, "rsqrt", 1))
        std::swap(input, inverse);
    if (!is(inverse, mul ? "rsqrt" : "sqrt", 1))
        return {};
    const Value add = g.arg(inverse);
    if (!g.binary(add, "add"))
        return {};
    Value mean = g.arg(add), eps = g.arg(add, 1);
    if (eps && (eps->op == "mean" || eps->op == "var"))
        std::swap(mean, eps);
    if (!input || !mean || (mean->op != "mean" && mean->op != "var") || !scalar(g, eps))
        return {};
    const auto axes = g.reduction_axes(mean);
    if (!axes)
        return {};
    const Value squared = mean->op == "mean" ? square_input(g, g.arg(mean)) : nullptr;
    const auto classify = [&](Value numerator) -> std::optional<Pattern> {
        if (!numerator)
            return {};
        const Feature centered = centering_input(g, numerator, axes->count);
        const Value x = centered.input;
        if (squared != numerator
            && !(x && mean->op == "var" && (g.arg(mean) == x || g.arg(mean) == numerator)))
            return {};
        Pattern matched{x ? "layer_norm" : "rms_norm", {x ? x : numerator}, eps};
        matched.trailing_axes = axes->count;
        matched.rank = axes->rank ? axes->rank : centered.rank;
        return matched;
    };
    if (auto match = classify(input))
        return match;
    // Multiplication by a learned gain may precede the division.
    if (g.binary(input, "mul")) {
        for (std::size_t i : {0, 1}) {
            const Value weight = g.arg(input, 1 - i);
            if (affine_operand(weight)) {
                if (auto match = classify(g.arg(input, i))) {
                    match->inputs.push_back(weight);
                    return match;
                }
            }
        }
    }
    return {};
}

std::optional<Pattern>
normalized(const Graph& g, Value value) {
    if (!value)
        return {};
    // Karpathy-style modules split the reduction into a method, convert to
    // FP32 before that method and convert back before the learned multiply.
    const bool cast = is(value, "type_as", 2);
    const Value inner = cast ? g.arg(value) : value;
    auto norm = normalization_core(g, inner);
    if (!norm) {
        const Definition* fn = g.callee(inner);
        if (!fn || !transparent(*fn) || inner->inputs.empty())
            return {};
        const Graph body(*fn, g.functions);
        norm = normalization_core(body, body.find(fn->outputs.front()));
        if (!norm || norm->inputs.size() != 1)
            return {};
        const std::size_t self = fn->owner.empty() ? 0 : 1;
        if (fn->parameters.size() <= self
            || norm->inputs.front()->op != "argument"
            || attribute(norm->inputs.front(), "name") != fn->parameters[self])
            return {};
        norm->inputs.front() = g.option(inner, 0, fn->parameters[self]);
        if (!norm->inputs.front())
            return {};
        norm->helper = inner;
        const Value eps = norm->epsilon;
        if (eps->op == "member") {
            norm->inherited_epsilon =
                StandardPattern::MemberRead{inner->id, std::string(attribute(eps, "name"))};
        } else if (body.literal(eps)) {
            if (eps->op != "constant")
                return {};
            norm->numeric_epsilon = body.literal(eps);
        } else if (
            eps->op == "argument"
            && fn->parameters.size() == self + 2
            && fn->parameters.back() == attribute(eps, "name")
        ) {
            if (inner->inputs.size() == 2) {
                norm->epsilon = g.option(inner, 1, fn->parameters.back());
                if (!scalar(g, norm->epsilon))
                    return {};
            } else if (number(attribute(eps, "default"))) {
                norm->numeric_epsilon = number(attribute(eps, "default"));
            } else {
                return {};
            }
        } else {
            return {};
        }
        if (norm->inherited_epsilon || norm->numeric_epsilon)
            norm->epsilon = nullptr;
        if (inner->inputs.size() != (norm->epsilon ? 2 : 1))
            return {};
    }
    if (cast) {
        const Value up = norm->inputs.front();
        if (norm->inputs.size() != 1 || !is(up, "float", 1) || g.arg(up) != g.arg(value, 1))
            return {};
        norm->inputs.front() = g.arg(up);
        norm->fp32_only = true;
    }
    return norm;
}

std::optional<Pattern>
scaled_norm(const Graph& g, Value op) {
    if (g.binary(op, "mul")) {
        for (std::size_t i : {0, 1}) {
            const Value weight = g.arg(op, 1 - i);
            if (!affine_operand(weight))
                continue;
            if (auto p = normalized(g, g.arg(op, i)); p && p->inputs.size() == 1) {
                p->inputs.push_back(weight);
                return p;
            }
        }
    }
    return normalized(g, op);
}

std::optional<Pattern>
normalization(const Graph& g, Value op) {
    if (!g.binary(op, "add"))
        return scaled_norm(g, op);
    for (std::size_t i : {0, 1}) {
        const Value bias = g.arg(op, 1 - i);
        if (!affine_operand(bias))
            continue;
        auto p = scaled_norm(g, g.arg(op, i));
        if (p && p->op == "layer_norm" && p->inputs.size() == 2) {
            p->inputs.push_back(bias);
            return p;
        }
    }
    return {};
}

Value
clip_six(const Graph& g, Value op) {
    if ((is(op, "call_module", 1) && semantics::module_op(op->target) == "relu6")
        || is(op, "relu6", 1)
        || (op
            && op->op == "relu6"
            && op->inputs.size() == 2
            && attribute(g.arg(op, 1), "kind") == "bool"
            && (attribute(op, "keywords").empty() || attribute(op, "keywords") == "inplace")))
        return g.arg(op);
    if (op
        && (op->op == "clamp" || op->op == "clip")
        && !op->inputs.empty()
        && op->inputs.size() <= 3
        && g.numeric_option(op, 1, "min") == 0
        && g.numeric_option(op, 2, "max") == 6)
        return g.arg(op);
    return nullptr;
}

Value
ramp(const Graph& g, Value op) {
    const Value up = clip_six(g, op);
    if (!g.binary(up, "add"))
        return nullptr;
    for (std::size_t i : {0, 1})
        if (g.literal(g.arg(up, i)) == 3)
            return g.arg(up, 1 - i);
    return nullptr;
}

Value
hard_gate(const Graph& g, Value op, bool follow = true) {
    if (is(op, "hardsigmoid", 1))
        return g.arg(op);
    if ((g.binary(op, "div") || g.binary(op, "true_divide")) && g.literal(g.arg(op, 1)) == 6)
        return ramp(g, g.arg(op));
    if (!follow || !op || op->inputs.size() != 1)
        return nullptr;
    if (semantics::module_op(op->target) == "hardsigmoid")
        return g.arg(op);
    const Definition* fn = g.callee(op);
    if (!fn)
        return nullptr;
    const Graph body(*fn, g.functions);
    const Value output = body.find(fn->outputs.front());
    const Value x = hard_gate(body, output, false);
    const Value clip = body.arg(output);
    if (!x
        || x->op != "argument"
        || !transparent(
            *fn,
            clip && semantics::module_op(clip->target) == "relu6" ? clip : nullptr
        ))
        return nullptr;
    const std::size_t self = fn->owner.empty() ? 0 : 1;
    return fn->parameters.size() == self + 1 && attribute(x, "name") == fn->parameters.back()
               ? g.arg(op)
               : nullptr;
}

std::optional<Pattern>
activation(const Graph& g, Value op) {
    if (g.binary(op, "mul")) {
        for (std::size_t i : {0, 1}) {
            const Value x = g.arg(op, i), gate = g.arg(op, 1 - i);
            if (!x || !gate)
                continue;
            if ((is(gate, "sigmoid", 1) || semantics::module_op(gate->target) == "sigmoid")
                && g.arg(gate) == x)
                return Pattern{"silu", {x}};
            if (hard_gate(g, gate) == x)
                return Pattern{"hardswish", {x}};
        }
    }
    if ((g.binary(op, "div") || g.binary(op, "true_divide")) && g.literal(g.arg(op, 1)) == 6) {
        const Value numerator = g.arg(op);
        if (g.binary(numerator, "mul"))
            for (std::size_t i : {0, 1}) {
                const Value x = g.arg(numerator, i);
                if (x && ramp(g, g.arg(numerator, 1 - i)) == x)
                    return Pattern{"hardswish", {x}};
            }
        if (const Value x = ramp(g, numerator))
            return Pattern{"hardsigmoid", {x}};
    }
    return {};
}

Feature
probability_input(const Graph& g, Value op, bool numerical) {
    if (op && op->op == "softmax") {
        const auto axis = g.last(op);
        return axis ? Feature{g.find(axis->input), axis->rank} : Feature{};
    }
    if (!g.binary(op, "div") && !g.binary(op, "true_divide"))
        return {};
    const Value numerator = g.arg(op), denominator = g.arg(op, 1);
    if (!is(numerator, "exp", 1) || !denominator || denominator->op != "sum")
        return {};
    const auto sum = g.last(denominator);
    if (!sum)
        return {};
    const Value other = g.find(sum->input);
    if (!is(other, "exp", 1) || g.arg(other) != g.arg(numerator))
        return {};
    const Value shifted = g.arg(numerator);
    if (g.binary(shifted, "sub")) {
        Value reduction = g.arg(shifted, 1);
        if (is(reduction, "attribute", 1) && attribute(reduction, "name") == "values")
            reduction = g.arg(reduction);
        else if (is(reduction, "getitem", 2) && g.literal(g.arg(reduction, 1)) == 0)
            reduction = g.arg(reduction);
        if (reduction && (reduction->op == "amax" || reduction->op == "max")) {
            const auto maximum = g.last(reduction);
            if (maximum && g.find(maximum->input) == g.arg(shifted))
                return {g.arg(shifted), sum->rank ? sum->rank : maximum->rank};
        }
    }
    // Stabilizing an unshifted exponential also changes overflow behavior.
    return numerical ? Feature{shifted, sum->rank} : Feature{};
}

bool
negative_infinity(const Graph& g, Value term) {
    if (is(term, "neg", 1))
        return g.arg(term)
               && (g.arg(term)->target == "torch.inf" || g.arg(term)->target == "math.inf");
    if (!is(term, "call", 1)
        || (attribute(term, "callee") != "float" && term->target != "builtins.float"))
        return false;
    const auto* literal = g.arg(term);
    return literal && semantics::literal(*literal) == "-inf";
}

std::optional<Pattern>
attention(const Graph& g, Value output, bool numerical) {
    if (!g.binary(output, "matmul") && !g.binary(output, "bmm"))
        return {};
    const Feature probability = probability_input(g, g.arg(output), numerical);
    Value score = probability.input;
    if (!score)
        return {};
    Pattern pattern{"scaled_dot_product_attention"};
    Value mask{};
    if (g.binary(score, "add")) {
        mask = g.arg(score, 1);
        score = g.arg(score);
    } else if (is(score, "masked_fill", 3) && negative_infinity(g, g.arg(score, 2))) {
        // masked_fill excludes true entries; SDPA includes true entries.
        mask = g.arg(score, 1);
        pattern.invert_mask = true;
        score = g.arg(score);
    }
    if (g.binary(score, "mul") || g.binary(score, "div") || g.binary(score, "true_divide")) {
        pattern.reciprocal = score->op != "mul";
        pattern.scale = g.arg(score, 1);
        score = g.arg(score);
        if (!pattern.reciprocal && scalar(g, score))
            std::swap(score, pattern.scale);
        if (!scalar(g, pattern.scale) || (pattern.reciprocal && g.literal(pattern.scale) == 0))
            return {};
    }
    if (!g.binary(score, "matmul") && !g.binary(score, "bmm"))
        return {};
    const auto transpose = g.transpose(g.arg(score, 1));
    if (!transpose)
        return {};
    const Value q = g.arg(score), k = g.find(transpose->input), v = g.arg(output, 1);
    if (!q || !k || !v || (transpose->matrix_only && k->type.shape && k->type.shape->size() != 2))
        return {};
    pattern.inputs = {q, k, v};
    pattern.rank = probability.rank;
    pattern.key_rank = transpose->rank;
    if (mask)
        pattern.inputs.push_back(mask);
    return pattern;
}

std::optional<Pattern>
match(const Graph& graph, Value root, bool product, bool numerical) {
    if (product)
        return attention(graph, root, numerical);
    if (auto match = activation(graph, root))
        return match;
    if (auto match = normalization(graph, root))
        return match;
    if (const Feature feature = probability_input(graph, root, numerical); feature.input) {
        Pattern result{"softmax", {feature.input}};
        result.rank = feature.rank;
        return result;
    }
    return {};
}

// A rewrite is a closed subgraph with a single observable result. A reused
// internal value is legal inside the region; an escaping one must stay live.
// Resolve this on dataflow identities so that named and nested intermediates
// have the same candidate set, even in a source-free program.
std::optional<StandardPattern>
close(const Graph& graph, Value root, const Pattern& pattern) {
    if (std::ranges::any_of(pattern.inputs, [](Value input) {
            return !input || !semantics::is_tensor_operand(*input);
        }))
        return {};
    const auto dtype = semantics::element_name(pattern.inputs.front()->type.dtype);
    if (!dtype.empty() && dtype != "fp16" && dtype != "bf16" && dtype != "fp32" && dtype != "fp64")
        return {};
    StandardPattern result{pattern.op, root->id};
    result.inherited_epsilon = pattern.inherited_epsilon;
    result.trailing_axes = pattern.trailing_axes;
    result.rank = pattern.rank;
    result.key_rank = pattern.key_rank;
    result.fp32_only = pattern.fp32_only;
    result.reciprocal = pattern.reciprocal;
    result.invert_mask = pattern.invert_mask;
    for (const Value input : pattern.inputs)
        result.inputs.push_back(input->id);
    if (pattern.epsilon)
        result.epsilon = pattern.epsilon->id;
    result.numeric_epsilon =
        pattern.epsilon ? graph.literal(pattern.epsilon) : pattern.numeric_epsilon;
    if (pattern.scale)
        result.scale = pattern.scale->id;
    const auto clamp = [](const Term& term) { return term.op == "clamp" || term.op == "clip"; };
    Graph::Uses region;
    std::vector<Value> ordered;
    std::vector<Value> stack{root};
    while (!stack.empty()) {
        const Value term = stack.back();
        stack.pop_back();
        if (!term)
            return {};
        if (term == pattern.epsilon
            || term == pattern.scale
            || std::ranges::find(pattern.inputs, term) != pattern.inputs.end()
            || term->op == "constant"
            || graph.literal(term)
            || ++region[term->id] > 1)
            continue;
        if (term->block != root->block
            || !term->writes.empty()
            || !term->dependencies.empty()
            || term->attributes.contains("starred")
            || term->attributes.contains("unbound_operands"))
            return {};
        const bool module = term->op == "call_module";
        const Definition* helper = graph.callee(term);
        if (term->effect != Effect::Pure
            && !module
            && !helper
            && term->op != "relu6"
            && term->op != "attribute"
            && !negative_infinity(graph, term))
            return {};
        if (term->effect != Effect::Pure)
            result.transparent.push_back(term->id);
        if (helper)
            result.absorbed_calls.push_back(term->id);
        if (module) {
            result.modules.push_back(term->id);
            if (semantics::module_op(term->target) == "hardsigmoid")
                result.mutating_gate = term->id;
            if (helper)
                for (const Term& inner : helper->terms)
                    if (inner.op == "call_module") {
                        const std::string member(attribute(&inner, "member"));
                        if (member.empty())
                            return {};
                        result.children.push_back({term->id, member, inner.target});
                    }
        }
        // clamp and ReLU6 differ at both boundaries when differentiating.
        result.gradient_sensitive |=
            clamp(*term) || (helper && std::ranges::any_of(helper->terms, clamp));
        ordered.push_back(term);
        if (negative_infinity(graph, term))
            continue;
        for (const Id input : term->inputs)
            stack.push_back(graph.find(input));
    }
    if (ordered.empty()
        || !graph.closed_between(*std::ranges::min_element(ordered), root, region, result))
        return {};
    std::ranges::sort(ordered);
    for (const Value term : ordered) {
        if (term != root && graph.uses(term) != region.at(term->id))
            return {};
        result.members.push_back(term->id);
    }
    return result;
}

void
identify(
    const Definition& definition,
    const Modules* functions,
    const rewrites::RewritePolicy& policy,
    Function& output
) {
    output.patterns.clear();
    if (policy.numerics == rewrites::Numerics::Exact || definition.attributes.contains("kernel"))
        return;
    const bool numerical = policy.numerics == rewrites::Numerics::Numerical;
    std::optional<Graph> graph;
    for (const Term& term : definition.terms) {
        const bool product = policy.manual_sdpa && (term.op == "matmul" || term.op == "bmm");
        if (!product
            && term.op != "mul"
            && term.op != "div"
            && term.op != "true_divide"
            && term.op != "add")
            continue;
        if (!graph)
            graph.emplace(definition, functions);
        if (const auto pattern = match(*graph, &term, product, numerical))
            if (auto result = close(*graph, &term, *pattern))
                output.patterns.push_back(std::move(*result));
    }
    // Public SSA IDs may be sparse and need not follow execution order.
    std::ranges::sort(output.patterns, {}, &StandardPattern::root);
}

} // namespace

std::optional<std::size_t>
last_axis_norm_rank(const Modules& modules, const Definition& function) {
    if (function.outputs.size() != 1
        || function.blocks.size() > 1
        || function.attributes.contains("decorated"))
        return {};
    const Graph g(function, &modules);
    const Value output = g.find(function.outputs.front());
    const auto norm = normalization(g, output);
    if (!norm || norm->trailing_axes != 1 || !transparent(function, norm->helper))
        return {};
    const Value input = norm->inputs.front();
    if (norm->epsilon && norm->epsilon->op != "member" && !g.literal(norm->epsilon))
        return {};
    for (std::size_t i = 1; i < norm->inputs.size(); ++i) {
        const Value weight = norm->inputs[i];
        if (weight->op != "parameter")
            return {};
        const auto* member = modules.member(function.owner, attribute(weight, "name"));
        if (!member || !member->type.shape || member->type.shape->size() != 1)
            return {};
    }
    const std::size_t x = function.owner.empty() ? 0 : 1;
    if (!input
        || input->op != "argument"
        || x >= function.parameters.size()
        || attribute(input, "name") != function.parameters[x])
        return {};
    return norm->rank.value_or(0);
}

void
identify_patterns(const Modules& modules, const rewrites::RewritePolicy& policy, Module& module) {
    for (Function& function : module.functions)
        if (const auto* source = modules.function(function.symbol))
            identify(*source, &modules, policy, function);
}

void
identify_patterns(
    const Definition& function,
    const rewrites::RewritePolicy& policy,
    Function& output
) {
    identify(function, nullptr, policy, output);
}

} // namespace proofline::transformation::tensor_ir
