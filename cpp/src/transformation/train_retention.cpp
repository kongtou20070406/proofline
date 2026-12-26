#include "train_retention.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/literals.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::train_memory {
namespace {

using namespace semantics;
using deploy::Analysis;
using std::string_view;

bool
one_of(string_view value, std::initializer_list<string_view> options) {
    return std::ranges::find(options, value) != options.end();
}

double
numeric(string_view text) {
    return semantics::number(text).value_or(0.);
}

double
elements(const ValueType& type) {
    if (!type.shape)
        return 0.;
    double result = 1.;
    for (const std::string& extent : *type.shape)
        result *= numeric(extent);
    return result;
}

double
width(string_view dtype) {
    dtype = element_name(dtype);
    if (one_of(dtype, {"fp64", "int64", "complex64"}))
        return 8;
    if (one_of(dtype, {"fp16", "bf16", "int16", "uint16"}))
        return 2;
    if (one_of(dtype, {"bool", "int8", "uint8"}) || dtype.starts_with("float8"))
        return 1;
    return 4;
}

struct Value {
    TensorFacts facts;
    std::optional<std::size_t> storage; // No slot for weights or extra resident reads.
    std::vector<Value> items;
    bool expanded{};
    bool differentiable{};
    std::vector<std::size_t> permutation;

    const ValueType&
    type() const {
        return facts.type;
    }
};

using Inputs = std::span<const Value>;

std::optional<bool>
predicate(const Value& value) {
    return value.facts.scalar ? truth(*value.facts.scalar) : std::nullopt;
}

struct Storage {
    double bytes;
    std::size_t birth, last_read;
    bool saved;
};

// A single allocation timeline spans nested calls. A tuple, a view and a
// callee returning its input all forward storage identities; autograd may
// save the same allocation through several aliases, but keeps it only once.
class Tape {
public:
    Tape(const Analysis& context, const ValueType& type)
        : ctx(context) {
        input.facts.type = type;
        input.differentiable = true;
        // A zero-size sentinel keeps the chain input's storage identity
        // through nested calls/views. The inter-block planner owns its bytes.
        input.storage = 0;
        allocations.push_back({});
        block.input_bytes = bytes(type);
    }

    Value input;

    std::optional<Summary>
    finish(const Value& output) {
        if (output.items.empty() && elements(output.type()) <= 0)
            return {};
        block.saves_input = allocations.front().saved;
        block.aliases_input = output.storage == input.storage;
        release(output);
        if (!(block.input_bytes > 0))
            return {};
        std::vector<double> events(step + 2);
        for (const Storage& s : allocations) {
            events[s.birth] += s.bytes;
            if (s.saved)
                block.saved_bytes += s.bytes;
            else
                events[s.last_read + 1] -= s.bytes;
        }
        double live{};
        for (double delta : events) {
            live += delta;
            block.workspace_bytes = std::max(block.workspace_bytes, live);
        }
        return Summary{block, output.type()};
    }

    Value function(
        const Function& fn,
        Inputs args,
        const Slice* slice = nullptr,
        const FunctionFacts* local = nullptr,
        const Term* site = nullptr
    );
    Value module(
        string_view owner,
        const Member& field,
        Inputs args,
        const FunctionFacts& frame,
        const Term* site = nullptr
    );

private:
    const Analysis& ctx;
    Block block;
    std::size_t step{};
    std::vector<Storage> allocations;
    std::unordered_set<string_view> active;

    double
    bytes(const ValueType& type) const {
        return elements(type) * width(type.dtype.empty() ? ctx.settings.dtype : type.dtype);
    }

    void
    release(const Value& value) {
        if (value.storage) {
            Storage& slot = allocations[*value.storage];
            block.saves_output |= slot.saved;
            slot.bytes = 0;
        }
        for (const Value& item : value.items)
            release(item);
    }

    void
    read(const Value& value, bool save = false) {
        if (value.storage) {
            Storage& slot = allocations[*value.storage];
            slot.last_read = step;
            slot.saved |= save;
        }
        for (const Value& item : value.items)
            read(item, save);
    }

    Value operation(
        string_view op,
        TensorFacts result,
        Inputs args,
        bool inplace = false,
        const Term* site = nullptr
    );
    Value encoder(const Member& layer, const Value& x);
    Value evaluate(
        const Function& fn,
        const FunctionFacts& frame,
        const TensorFacts& fallback,
        const Term& term,
        Inputs args
    );
};

Value
Tape::operation(string_view op, TensorFacts result, Inputs args, bool inplace, const Term* site) {
    const std::size_t primary = site ? data_slot(*site) : 0;
    const Value& x = args[primary];
    const double n = elements(result.type);
    if (!(n > 0))
        return {std::move(result)};
    ++step;
    const double output = bytes(result.type);
    const auto& dims = *result.type.shape;
    const double columns = dims.empty() ? 1. : numeric(dims.back());
    machine::Cost cost{};
    cost.work = numeric(simplify_dimension(result.flops));
    cost.bytes = output;
    cost.launches = 1;
    for (const Value& arg : args) {
        read(arg);
        cost.bytes += bytes(arg.type());
        for (const Value& item : arg.items)
            cost.bytes += bytes(item.type());
    }

    // PyTorch derivatives.yaml distinguishes input-dependent backwards
    // (GELU/SiLU), output-dependent ones (ReLU/sigmoid) and masks/statistics.
    bool save_output =
        one_of(op, {"relu", "sigmoid", "tanh", "softmax", "log_softmax", "exp", "rsqrt", "sqrt"});
    double auxiliary{};
    if (op.starts_with("dropout")) {
        auxiliary = n; // native_dropout's byte mask; RNG state is per checkpoint.
        if (op.size() == 9 && op.ends_with('d')) {
            const auto spatial = static_cast<std::size_t>(op[7] - '0');
            if (spatial < dims.size())
                for (std::size_t i = dims.size() - spatial; i < dims.size(); ++i)
                    auxiliary /= numeric(dims[i]);
        }
    } else if (one_of(op, {"layer_norm", "rms_norm", "group_norm"})) {
        read(x, true);
        auxiliary = (op == "rms_norm" ? 4. : 8.) * (n / columns);
        cost.work = 7 * n;
    } else if (op == "batch_norm" || op == "sync_batch_norm") {
        read(x, true);
        if (dims.size() > 1)
            auxiliary = 8 * numeric(dims[1]);
    } else if (op == "scaled_dot_product_attention") {
        for (const Value& arg : args)
            read(arg, true);
        save_output = true;
        auxiliary = 4 * (n / columns); // Fused SDPA retains row LSE, not the Q x K matrix.
        const auto key_slot = site ? option_slot(*site, "key") : std::optional<std::size_t>{1};
        if (cost.work <= 0 && key_slot && args[*key_slot].type().shape) {
            const auto& key = *args[*key_slot].type().shape;
            if (key.size() >= 2)
                cost.work = 4 * n * numeric(key[key.size() - 2]); // QKᵀ and PV.
        }
    } else if ((op == "mul" || op == "div") && args.size() == 2) {
        // d(x*c)/dx needs c, not x. Multiplication by a fixed rotary
        // frequency table must not pin the projection behind every view.
        const Value& other = args[1 - primary];
        read(x, other.differentiable);
        read(other, x.differentiable || (op == "div" && other.differentiable));
    } else if (op == "linear" && args.size() == 1) {
        // Module parameters are model-owned. A functional call instead has
        // explicit tensor inputs, including any computed weight or bias.
        read(x, true);
        if (x.type().shape && !x.type().shape->empty()) {
            const double k = numeric(x.type().shape->back());
            cost.work = 2 * n * k;
            cost.bytes += k * columns * output / n;
        }
    } else if (one_of(op, {"matmul", "mm", "bmm", "einsum", "addmm", "linear"})) {
        for (const Value& arg : args)
            read(arg, true);
    } else if (
        op.starts_with("conv")
        || one_of(
            op,
            {"gelu",
             "silu",
             "leaky_relu",
             "hardswish",
             "hardsigmoid",
             "relu6",
             "pow",
             "square",
             "abs",
             "log",
             "sin",
             "cos",
             "elu"}
        )
    ) {
        read(x, true);
    }
    cost.bytes += auxiliary;
    if (cost.work <= 0)
        cost.work = n;
    // A dense projection replays as GEMM, not a scalar ALU loop. Let the
    // same occupancy and tile model used by graph fusion price it.
    if (ctx.target
        && ctx.target->peak_flops > 0
        && op == "linear"
        && x.type().shape
        && !x.type().shape->empty()
        && numeric(x.type().shape->back()) > 0) {
        cost = machine::gemm(
            *ctx.target,
            static_cast<std::size_t>(n / columns),
            static_cast<std::size_t>(numeric(x.type().shape->back())),
            static_cast<std::size_t>(columns)
        );
    } else if (ctx.target)
        cost = machine::estimate(*ctx.target, cost);
    // Non-reentrant PyTorch can exit at the final saved-tensor hook,
    // before dispatching mm/addmm. A later output/mask save moves the
    // stop past that kernel; an ordinary residual add has no tensor save.
    // See docs/train-programs.md for the CUDA launch counterfactual.
    if (one_of(op, {"linear", "mm", "matmul", "addmm", "bmm"}))
        block.replay_prefix = block.cost;
    else if (!one_of(op, {"add", "sub", "contiguous", "clone"}))
        block.replay_prefix.reset();
    block.cost = machine::sequence(block.cost, cost);
    if (auxiliary > 0)
        allocations.push_back({auxiliary, step, step, true});
    if (inplace) {
        read(x, save_output);
        return x;
    }
    allocations.push_back({output, step, step, save_output});
    Value value{std::move(result), allocations.size() - 1};
    value.differentiable = true;
    // Fused SDPA preserves the query layout. A transpose back to B,T,H,D
    // followed by contiguous() can therefore reuse its saved output.
    if (op == "scaled_dot_product_attention")
        value.permutation = x.permutation;
    return value;
}

// PyTorch's built-in TransformerEncoderLayer has no project-local body.
// Expand its training path on the same tape as source-defined blocks.
// The emitted source still calls the original layer and its parameters.
Value
Tape::encoder(const Member& layer, const Value& x) {
    if (!x.type().shape || !elements(x.type()))
        return {};
    const Shape& dims = *x.type().shape;
    if (dims.size() != 2 && dims.size() != 3)
        return {};
    const Attributes& attrs = layer.attributes;
    // d_model also constrains an otherwise symbolic feed-forward dimension.
    const auto input_width = option(attrs, "d_model");
    Attributes widths;
    if (!input_width.empty() && !numeric(input_width))
        widths.emplace(input_width, dims.back());
    const std::string heads = workload::substitute(option(attrs, "nhead"), widths);
    const auto count = static_cast<std::size_t>(numeric(heads));
    const auto features = static_cast<std::size_t>(numeric(dims.back()));
    const auto hidden = attrs.contains("dim_feedforward")
                            ? workload::substitute(attrs.at("dim_feedforward"), widths)
                            : std::string("2048");
    if (!count || features % count || numeric(hidden) <= 0.)
        return {};
    const auto activation =
        attrs.contains("activation") ? option(attrs, "activation.op") : string_view("relu");
    if (!one_of(activation, {"gelu", "relu"}))
        return {}; // Arbitrary activation callables carry their own effects.
    const bool batch_first = dims.size() == 3 && truth(option(attrs, "batch_first")) == true;
    const bool pre = truth(option(attrs, "norm_first")).value_or(false);
    const bool dropout = semantics::number(option(attrs, "dropout")) != 0.;

    const auto unary = [&](string_view op, const Value& arg) {
        return operation(op, TensorFacts{.type = arg.type()}, {&arg, 1});
    };
    const auto linear = [&](const Value& arg, const std::string& width) {
        ValueType out = arg.type();
        out.shape->back() = width;
        return operation("linear", TensorFacts{.type = std::move(out)}, {&arg, 1});
    };
    const auto drop = [&](const Value& arg) { return dropout ? unary("dropout", arg) : arg; };
    const auto residual = [&](const Value& input, const Value& delta) {
        const Value pair[] = {input, drop(delta)};
        Value sum = operation("add", TensorFacts{.type = input.type()}, pair);
        return pre ? sum : unary("layer_norm", sum);
    };

    Value src = pre ? unary("layer_norm", x) : x;
    // Batch-first MHA transposes to sequence-major before its packed linear.
    if (batch_first && dims[0] != "1" && dims[1] != "1")
        src = unary("contiguous", src);
    Value packed = unary("contiguous", linear(src, std::to_string(3 * features)));
    packed.facts.type.shape = Shape{
        dims.size() == 2 ? "1" : dims[batch_first ? 0 : 1],
        heads,
        dims[batch_first ? 1 : 0],
        std::to_string(features / count)
    };
    // The three head views refer to one packed backing allocation.
    const Value qkv[] = {packed, packed, packed};
    Value attended = operation("scaled_dot_product_attention", packed.facts, qkv);
    attended.facts.type = x.type();
    const Value state = residual(x, linear(attended, dims.back()));
    const Value feed = pre ? unary("layer_norm", state) : state;
    const Value expanded = unary(activation, linear(feed, hidden));
    return residual(state, linear(drop(expanded), dims.back()));
}

Value
Tape::module(
    string_view owner,
    const Member& field,
    Inputs args,
    const FunctionFacts& frame,
    const Term* site
) {
    const Modules& modules = ctx.declarations();
    if (const Function* fn = modules.method(field.target, "forward")) {
        // Per-slot constructor facts can differ even when the shared
        // forward summary has joined them into one symbolic dimension.
        const auto local = workload::bind_module(modules, field, frame);
        return function(ctx.effective_function(*fn), args, nullptr, &local, site);
    }
    if (args.size() != 1)
        return {};
    const Value& x = args.front();
    const auto name = module_op(field.target);
    if (name.empty())
        return {};
    if (name == "sequential") {
        const auto slots = workload::children(modules, owner, field, frame);
        if (!slots)
            return {};
        Value result = x;
        for (const Member& child : *slots) {
            result = module(owner, child, {&result, 1}, frame);
            if (!result.type().shape)
                return {};
        }
        return result;
    }
    if (name == "transformer_encoder_layer")
        return encoder(field, x);
    const ModuleInput access = module_input(field, true);
    if (access == ModuleInput::Write
        || access == ModuleInput::Unknown
        || module_effect(field, true) == Effect::State)
        block.eligible = false;
    TensorFacts result = infer_module(field, x.facts);
    if (name == "embedding" && result.type.dtype.empty())
        result.type.dtype = ctx.settings.dtype;
    if (access == ModuleInput::Alias) {
        Value view = x;
        if (result.type.shape)
            view.facts = std::move(result);
        return view;
    }
    return operation(name, std::move(result), {&x, 1}, access == ModuleInput::Write);
}

TensorFacts
transfer(const Term& term, Inputs args) {
    // The tape keeps tuples intact for storage lifetime. Tensor transfer
    // consumes flat items, as in traces and model specifications.
    std::vector<TensorFacts> operands;
    if (term.op == "stack" || term.op == "cat") {
        const auto group = option_slot(term, "tensors");
        if (group && !args[*group].items.empty()) {
            const auto& items = args[*group].items;
            operands.reserve(items.size());
            for (const Value& item : items)
                operands.push_back(item.facts);
            if (const auto dim = option_slot(term, "dim"); dim && args[*dim].facts.scalar) {
                Term flat{.op = term.op};
                flat.attributes["dim"] = *args[*dim].facts.scalar;
                return infer_tensor(flat, operands);
            }
            return infer_tensor(term, operands);
        }
    }
    operands.reserve(args.size());
    for (const Value& arg : args)
        operands.push_back(arg.facts);
    return infer_tensor(term, operands);
}

Value
Tape::evaluate(
    const Function& fn,
    const FunctionFacts& frame,
    const TensorFacts& fallback,
    const Term& t,
    Inputs args
) {
    const std::string& op = t.op;
    if (t.effect == Effect::Write || !t.writes.empty())
        block.eligible = false;
    if (const auto* state = ctx.computation(fn).state(t.id))
        return {.facts = fallback, .differentiable = state->kind == StateKind::Parameter};
    if (one_of(op, {"member", "parameter", "buffer"})) {
        const auto key = option(t, "name");
        if (key == "training")
            return {TensorFacts{.scalar = "True"}};
        // The non-reentrant checkpoint runtime supplies SDPA. Answer only
        // the capability guaranteed by this runtime, not arbitrary hasattr.
        if (const Member* field = ctx.member(semantics::receiver_type(fn), key);
            field && field->attributes.contains("capability")) {
            const auto checked =
                resolve_operator(option(field->attributes, "capability"), OperatorForm::Qualified);
            if (checked && checked->name == "scaled_dot_product_attention")
                return {TensorFacts{.scalar = "True"}};
        }
        return {.facts = fallback, .differentiable = op == "parameter"};
    }
    // Structural assertions still execute with the original forward. A
    // replay sees the same shape and has no additional tensor state to save.
    if (op == "opaque" || op == "assert") {
        if (option(t, "structural") != "true")
            block.eligible = false;
        return {fallback};
    }
    if (op == "call_module" || op == "call_method" || op == "call") {
        if (op == "call_module") {
            if (const auto member = workload::resolve(
                    ctx.declarations(),
                    semantics::receiver_type(fn),
                    option(t, "member"),
                    frame
                )) {
                Value result = module(semantics::receiver_type(fn), *member, args, frame, &t);
                if (result.type().shape || !result.items.empty())
                    return result;
            }
        } else if (const Function* callee = ctx.function(t.target))
            return function(ctx.effective_function(*callee), args, nullptr, nullptr, &t);
        block.eligible = false;
        return {fallback};
    }
    if (op == "branch" || op == "unbound")
        return {};
    if (t.effect != Effect::Pure
        && !(
            t.effect == Effect::Random
            && (op.starts_with("dropout") || op == "scaled_dot_product_attention")
        ))
        block.eligible = false;
    if (op == "phi" && args.size() == 3) {
        if (const auto choice = predicate(args.front()))
            return args[*choice ? 1 : 2];
        block.eligible = false;
        return args[1].type().shape ? args[1] : args[2];
    }
    TensorFacts result = transfer(t, args);
    if (!elements(result.type) && elements(fallback.type))
        result = fallback;
    if (!result.scalar && fallback.scalar)
        result.scalar = fallback.scalar;
    if (!result.dimensions && fallback.dimensions)
        result.dimensions = fallback.dimensions;
    if (op == "tuple" || op == "list")
        return {std::move(result), {}, {args.begin(), args.end()}};
    if (args.empty())
        return {std::move(result)};
    const auto primary = data_slot(t);
    const Value& x = args[primary];
    if (op.starts_with("dropout")) {
        const auto scalar = [&](string_view key) -> string_view {
            if (const auto slot = option_slot(t, key); slot && args[*slot].facts.scalar)
                return *args[*slot].facts.scalar;
            return option(t, key);
        };
        if (semantics::number(scalar("p")) == 0. || truth(scalar("training")) == false)
            return x;
        result.type = x.type();
    }
    if (t.effect == Effect::Write && t.alias == t.inputs[primary]) {
        string_view name = op;
        if (name.ends_with('_'))
            name.remove_suffix(1);
        result.type = x.type();
        return operation(name, std::move(result), args, true, &t);
    }
    if (op == "getitem" && !x.items.empty() && args.size() == 2 && args[1].facts.scalar) {
        const auto i = static_cast<std::ptrdiff_t>(numeric(*args[1].facts.scalar));
        const auto offset = i < 0 ? i + static_cast<std::ptrdiff_t>(x.items.size()) : i;
        if (offset >= 0 && static_cast<std::size_t>(offset) < x.items.size())
            return x.items[offset];
    }
    // A broadcast-only operand can be a read-only runtime buffer with no
    // declared shape (e.g. rotary frequencies). The other tensor carries the
    // iteration domain; its view still points at its original allocation.
    if (!result.type.shape && one_of(op, {"mul", "add", "sub", "div"}) && args.size() == 2)
        result.type = x.type().shape ? x.type() : args[1 - primary].type();
    if (op == "scaled_dot_product_attention" && !result.type.shape)
        result.type = x.type();
    if (t.alias) {
        const bool conversion =
            one_of(op, {"float", "half", "double", "type_as", "to", "bfloat16"});
        const auto dtype = [&](const ValueType& type) {
            return element_name(type.dtype.empty() ? ctx.settings.dtype : type.dtype);
        };
        const bool copy =
            (op == "contiguous"
             && (!x.permutation.empty() || x.expanded || x.type().layout == "strided"))
            || (op == "reshape" && x.expanded)
            || (conversion && dtype(x.type()) != dtype(result.type));
        if (!copy) {
            Value view{
                std::move(result),
                x.storage,
                {},
                x.expanded || op == "expand",
                x.differentiable,
                x.permutation
            };
            if (x.type().shape && view.type().layout == "strided") {
                if (auto order = refinement::permutation(fn, t, x.type().shape->size())) {
                    if (view.permutation.size() == order->size())
                        for (std::size_t& axis : *order)
                            axis = view.permutation[axis];
                    if (std::ranges::is_sorted(*order)) {
                        view.permutation.clear();
                        view.facts.type.layout = "contiguous";
                    } else
                        view.permutation = std::move(*order);
                }
            }
            return view;
        }
    }
    if (!result.type.shape)
        return {std::move(result)};
    return operation(op, std::move(result), args, false, &t);
}

Value
Tape::function(
    const Function& fn,
    Inputs args,
    const Slice* slice,
    const FunctionFacts* local,
    const Term* site
) {
    if (!active.insert(fn.symbol).second) {
        block.eligible = false;
        return {};
    }
    const FunctionFacts& linked = ctx.facts_for(fn);
    const FunctionFacts& frame = local ? *local : linked;
    const auto& computation = ctx.computation(fn);
    std::unordered_map<Id, Value> values;
    std::size_t position{};
    Value result;
    // Blocks refer to ordered SSA slices. Replaying a short block walks
    // only its operations, not the entire enclosing function for each cut.
    const std::size_t count = slice ? slice->members.size() : fn.terms.size();
    for (std::size_t i = 0; i < count; ++i) {
        const Term& t = slice ? *slice->terms.at(slice->members[i]) : fn.terms[i];
        if (t.block && !slice) {
            const auto scope = std::ranges::find(fn.blocks, t.block, &semantics::Block::id);
            if (scope != fn.blocks.end() && scope->condition) {
                const auto condition = predicate(values[*scope->condition]);
                if ((scope->kind == "else" && condition == true)
                    || (scope->kind == "then" && condition == false))
                    continue;
                if (!condition)
                    block.eligible = false;
            }
        }
        if (t.op == "argument") {
            if (parameters(fn).size() != fn.parameters.size()
                && option(t, "name") == fn.parameters.front()) {
                values[t.id] = {};
                continue;
            }
            const auto slot =
                site ? argument_slot(*site, position, option(t, "name")) : std::optional{position};
            ++position;
            if (slot && *slot < args.size())
                values[t.id] = args[*slot];
            else if (auto bound = linked.facts.find(t.id); bound != linked.facts.end())
                values[t.id].facts = bound->second;
            continue;
        }
        std::vector<Value> operands;
        operands.reserve(t.inputs.size());
        for (Id id : t.inputs) {
            auto [it, inserted] = values.try_emplace(id);
            if (inserted && slice) {
                if (id == slice->input)
                    it->second = args.front();
                else {
                    if (const auto bound = linked.facts.find(id); bound != linked.facts.end())
                        it->second.facts = bound->second;
                    if (const auto* state = computation.state(id))
                        it->second.differentiable = state->kind == StateKind::Parameter;
                }
            }
            operands.push_back(it->second);
        }
        if (t.op == "return") {
            if (!operands.empty())
                result = operands.front();
            break;
        }
        Value& value = values[t.id];
        const auto bound = linked.facts.find(t.id);
        const TensorFacts unknown{.type = t.type};
        value =
            evaluate(fn, frame, bound == linked.facts.end() ? unknown : bound->second, t, operands);
        if (value.type().shape || !value.items.empty())
            result = value;
    }
    active.erase(fn.symbol);
    return result;
}

} // namespace

std::optional<Summary>
summarize(
    const Analysis& ctx,
    const Function& fn,
    const Slice& slice,
    const FunctionFacts& receiver,
    const ValueType& input
) {
    Tape tape(ctx, input);
    return tape.finish(tape.function(fn, {&tape.input, 1}, &slice, &receiver));
}

std::optional<Summary>
summarize(
    const Analysis& ctx,
    string_view owner,
    const Member& member,
    const FunctionFacts& frame,
    const ValueType& input
) {
    Tape tape(ctx, input);
    return tape.finish(tape.module(owner, member, {&tape.input, 1}, frame));
}

} // namespace proofline::transformation::train_memory
