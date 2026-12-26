#include "proofline/semantics/operators.hpp"
#include "proofline/foundation/decimal_parse.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/selection.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace proofline::semantics {
namespace {
using Name = std::string_view;
using Names = std::initializer_list<Name>;

// One vocabulary for source, model descriptions and dispatched operations.
// Positions describe formal slots, not the order of evaluating arguments.
// Source-only attributes such as keyword spelling stay on the original Term.
struct Ports {
    std::size_t required{1}, optional{};
};

struct Schema {
    Names operators, parameters;
    OperatorClass category = OperatorClass::Other;
    Ports ports{};
    Effect effect = Effect::Pure;
    bool view = false;
    bool comparison = false;
};

// The backing arrays for the names and parameters have static storage.
using enum OperatorClass;
const Schema schemas[]{
    {{"t",
      "detach",
      "real",
      "imag",
      "conj",
      "resolve_conj",
      "resolve_neg",
      "view_as_real",
      "view_as_complex",
      "alias",
      "cpu"},
     {"input"},
     Other,
     {},
     Effect::Pure,
     true},
    {{"transpose"}, {"input", "dim0", "dim1"}, Other, {}, Effect::Pure, true},
    {{"movedim"}, {"input", "source", "destination"}, Other, {}, Effect::Pure, true},
    {{"permute"}, {"input", "dims"}, Other, {}, Effect::Pure, true},
    {{"view", "reshape", "_unsafe_view"}, {"input", "shape"}, Other, {}, Effect::Pure, true},
    {{"_reshape_alias", "as_strided"},
     {"input", "size", "stride", "storage_offset"},
     Other,
     {},
     Effect::Pure,
     true},
    {{"view_as", "reshape_as", "expand_as", "type_as"},
     {"input", "other"},
     Other,
     {2},
     Effect::Pure,
     true},
    {{"flatten"}, {"input", "start_dim", "end_dim"}, Other, {}, Effect::Pure, true},
    {{"unflatten"}, {"input", "dim", "sizes"}, Other, {}, Effect::Pure, true},
    {{"squeeze", "unsqueeze", "unbind"}, {"input", "dim"}, Other, {}, Effect::Pure, true},
    {{"split"}, {"input", "split_size_or_sections", "dim"}, Other, {}, Effect::Pure, true},
    {{"split_with_sizes"}, {"input", "split_sizes", "dim"}, Other, {}, Effect::Pure, true},
    {{"tensor_split"}, {"input", "indices_or_sections", "dim"}, Other, {}, Effect::Pure, true},
    {{"chunk"}, {"input", "chunks", "dim"}, Other, {}, Effect::Pure, true},
    {{"expand"}, {"input", "size"}, Other, {}, Effect::Pure, true},
    {{"narrow"}, {"input", "dim", "start", "length"}, Other, {}, Effect::Pure, true},
    {{"select"}, {"input", "dim", "index"}, Other, {}, Effect::Pure, true},
    {{"slice"}, {"input", "dim", "start", "end", "step"}, Other, {}, Effect::Pure, true},
    {{"diagonal"}, {"input", "offset", "dim1", "dim2"}, Other, {}, Effect::Pure, true},
    {{"unfold"}, {"input", "dimension", "size", "step"}, Other, {}, Effect::Pure, true},
    {{"contiguous", "float", "double", "half", "bfloat16", "long", "int", "bool"},
     {"input", "memory_format"},
     Other,
     {},
     Effect::Pure,
     true},
    {{"to", "cuda", "npu", "xpu", "mps", "hpu", "mlu", "musa"},
     {"input", "device", "dtype", "non_blocking", "copy", "memory_format"},
     Other,
     {},
     Effect::Pure,
     true},
    {{"type"}, {"input", "dtype", "non_blocking"}, Other, {}, Effect::Pure, true},
    {{"clone"}, {"input", "memory_format"}},
    {{"_to_copy"},
     {"input", "dtype", "layout", "device", "pin_memory", "non_blocking", "memory_format"}},
    {{"is_tensor", "dim", "numel"}, {"input"}},
    {{"size", "stride"}, {"input", "dim"}},
    {{"is_contiguous"}, {"input", "memory_format"}},
    {{"item",
      "tolist",
      "numpy",
      "cuda.synchronize",
      "npu.synchronize",
      "xpu.synchronize",
      "mps.synchronize"},
     {"input"},
     Other,
     {},
     Effect::Host},

    {{"abs",
      "neg",
      "square",
      "sqrt",
      "rsqrt",
      "reciprocal",
      "sin",
      "cos",
      "tan",
      "tanh",
      "sigmoid",
      "exp",
      "exp2",
      "expm1",
      "log",
      "log2",
      "log10",
      "erf",
      "logical_not",
      "isfinite",
      "softsign",
      "logsigmoid",
      "tanhshrink"},
     {"input"},
     Pointwise},
    {{"add", "sub"}, {"input", "other", "alpha"}, Pointwise, {2}},
    {{"gt", "ge", "lt", "le", "eq", "ne"},
     {"input", "other"},
     Pointwise,
     {2},
     Effect::Pure,
     false,
     true},
    {{"mul", "floor_divide", "maximum", "minimum", "logical_and", "logical_or"},
     {"input", "other"},
     Pointwise,
     {2}},
    {{"div"}, {"input", "other", "rounding_mode"}, Pointwise, {2}},
    {{"addcmul", "addcdiv"}, {"input", "tensor1", "tensor2", "value"}, Pointwise, {3}},
    {{"clamp"}, {"input", "min", "max"}, Pointwise, {1, 2}},
    {{"clamp_min"}, {"input", "min"}, Pointwise, {1, 1}},
    {{"clamp_max"}, {"input", "max"}, Pointwise, {1, 1}},
    {{"pow"}, {"input", "exponent"}, Pointwise, {2}},
    {{"where"}, {"condition", "input", "other"}, Pointwise, {0, 3}},
    {{"masked_fill"}, {"input", "mask", "value"}, Pointwise, {3}},
    {{"relu", "relu6", "silu", "mish", "hardswish", "hardsigmoid", "selu"},
     {"input", "inplace"},
     Pointwise},
    {{"leaky_relu"}, {"input", "negative_slope", "inplace"}, Pointwise},
    {{"prelu"}, {"input", "weight"}, Pointwise, {2}},
    {{"elu", "celu"}, {"input", "alpha", "inplace"}, Pointwise},
    {{"hardtanh"}, {"input", "min_val", "max_val", "inplace"}, Pointwise},
    {{"gelu"}, {"input", "approximate"}, Pointwise},
    {{"softplus"}, {"input", "beta", "threshold"}, Pointwise},
    {{"softmax", "log_softmax"}, {"input", "dim", "dtype", "_stacklevel"}, Reduction},
    {{"_softmax", "_log_softmax"}, {"input", "dim", "half_to_float"}, Reduction},
    {{"rrelu"}, {"input", "lower", "upper", "training", "inplace"}, Other, {}, Effect::Random},
    {{"dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout", "feature_alpha_dropout"},
     {"input", "p", "training", "inplace"},
     Other,
     {},
     Effect::Random},

    {{"matmul"}, {"input", "other"}, Product, {2}},
    {{"mv"}, {"input", "vec"}, Product, {2}},
    {{"linear"}, {"input", "weight", "bias"}, Product, {2, 1}},
    {{"addmm"}, {"input", "mat1", "mat2", "beta", "alpha", "out"}, Product, {3}},
    {{"baddbmm"}, {"input", "batch1", "batch2", "beta", "alpha", "out"}, Product, {3}},
    {{"conv1d", "conv2d", "conv3d"},
     {"input", "weight", "bias", "stride", "padding", "dilation", "groups"},
     Other,
     {2}},
    {{"conv_transpose1d", "conv_transpose2d", "conv_transpose3d"},
     {"input", "weight", "bias", "stride", "padding", "output_padding", "groups", "dilation"},
     Other,
     {2}},
    {{"convolution"},
     {"input",
      "weight",
      "bias",
      "stride",
      "padding",
      "dilation",
      "transposed",
      "output_padding",
      "groups"},
     Other,
     {2}},
    {{"einsum"}, {"equation", "operands"}, Other, {0}},
    {{"layer_norm", "native_layer_norm"},
     {"input", "normalized_shape", "weight", "bias", "eps"},
     Reduction},
    {{"group_norm"}, {"input", "num_groups", "weight", "bias", "eps"}, Reduction},
    {{"rms_norm"}, {"input", "normalized_shape", "weight", "eps"}, Reduction},
    {{"normalize"}, {"input", "p", "dim", "eps", "out"}, Reduction},
    {{"batch_norm",
      "native_batch_norm",
      "_native_batch_norm_legit",
      "_native_batch_norm_legit_no_training"},
     {"input",
      "running_mean",
      "running_var",
      "weight",
      "bias",
      "training",
      "momentum",
      "eps",
      "cudnn_enabled"},
     Other,
     {},
     Effect::State},
    {{"embedding"},
     {"input", "weight", "padding_idx", "max_norm", "norm_type", "scale_grad_by_freq", "sparse"},
     Other,
     {0},
     Effect::State},
    {{"scaled_dot_product_attention"},
     {"query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa"},
     Attention,
     {3},
     Effect::Random},

    {{"sum", "mean", "prod", "amax", "amin", "min", "max", "argmin", "argmax"},
     {"input", "dim", "keepdim", "dtype"},
     Reduction},
    {{"std", "var", "var_mean"}, {"input", "dim", "unbiased", "keepdim", "correction"}, Reduction},
    {{"norm"}, {"input", "p", "dim", "keepdim", "out", "dtype"}, Reduction},
    {{"linalg_vector_norm"}, {"input", "ord", "dim", "keepdim", "dtype"}, Reduction},
    {{"cumsum"}, {"input", "dim", "dtype"}},
    {{"cat", "stack"}, {"tensors", "dim"}},
    {{"repeat"}, {"input", "repeats"}},
    {{"repeat_interleave"}, {"input", "repeats", "dim", "output_size"}},
    {{"index_select", "gather"}, {"input", "dim", "index"}},
    {{"tril", "triu"}, {"input", "diagonal"}},
    {{"pixel_shuffle"}, {"input", "upscale_factor"}},
    {{"pixel_unshuffle"}, {"input", "downscale_factor"}},
    {{"pad"}, {"input", "pad", "mode", "value"}},
    {{"interpolate"},
     {"input",
      "size",
      "scale_factor",
      "mode",
      "align_corners",
      "recompute_scale_factor",
      "antialias"}},
    {{"adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d"},
     {"input", "output_size"}},
    {{"max_pool1d", "max_pool2d", "max_pool3d"},
     {"input", "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices"}},
    {{"avg_pool1d", "avg_pool2d", "avg_pool3d"},
     {"input",
      "kernel_size",
      "stride",
      "padding",
      "ceil_mode",
      "count_include_pad",
      "divisor_override"}},

    {{"arange"},
     {"start", "end", "step", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0}},
    {{"linspace"},
     {"start", "end", "steps", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0}},
    {{"logspace"},
     {"start", "end", "steps", "base", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0}},
    {{"eye"}, {"n", "m", "dtype", "layout", "device", "requires_grad"}, Other, {0}},
    {{"empty", "ones", "zeros"},
     {"size", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0}},
    {{"full"}, {"size", "fill_value", "dtype", "layout", "device", "requires_grad"}, Other, {0}},
    {{"ones_like", "zeros_like", "empty_like"},
     {"input", "dtype", "layout", "device", "requires_grad"}},
    {{"full_like"}, {"input", "fill_value", "dtype", "layout", "device", "requires_grad"}},
    {{"new_empty", "new_ones", "new_zeros"},
     {"input", "size", "dtype", "layout", "device", "requires_grad"}},
    {{"new_full"}, {"input", "size", "fill_value", "dtype", "layout", "device", "requires_grad"}},
    {{"rand", "randn"},
     {"size", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0},
     Effect::Random},
    {{"rand_like", "randn_like"},
     {"input", "dtype", "layout", "device", "requires_grad"},
     Other,
     {},
     Effect::Random},
    {{"randint"},
     {"low", "high", "size", "dtype", "layout", "device", "requires_grad"},
     Other,
     {0},
     Effect::Random},
    {{"randint_like"},
     {"input", "low", "high", "dtype", "layout", "device", "requires_grad"},
     Other,
     {},
     Effect::Random},
    {{"randperm"}, {"n", "dtype", "layout", "device", "requires_grad"}, Other, {0}, Effect::Random},
    {{"normal"}, {"mean", "std", "size"}, Other, {0}, Effect::Random},
    {{"bernoulli", "poisson"}, {"input", "generator"}, Other, {}, Effect::Random},
    {{"multinomial"},
     {"input", "num_samples", "replacement", "generator"},
     Other,
     {},
     Effect::Random}
};

const Schema*
schema(Name op) {
    static const std::unordered_map<Name, const Schema*> vocabulary = [] {
        std::unordered_map<Name, const Schema*> result;
        for (const Schema& group : schemas)
            for (Name name : group.operators)
                result.emplace(name, &group);
        return result;
    }();
    const auto it = vocabulary.find(op);
    return it == vocabulary.end() ? nullptr : it->second;
}

Name
canonical(Name name) {
    static const std::unordered_map<Name, Name> aliases{
        {"mm", "matmul"},
        {"bmm", "matmul"},
        {"true_divide", "div"},
        {"divide", "div"},
        {"multiply", "mul"},
        {"subtract", "sub"},
        {"negative", "neg"},
        {"absolute", "abs"},
        {"clip", "clamp"},
        {"concat", "cat"},
        {"concatenate", "cat"},
        {"moveaxis", "movedim"},
        {"swapaxes", "transpose"},
        {"swapdims", "transpose"},
        {"linalg.vector_norm", "linalg_vector_norm"},
        {"special.expit", "sigmoid"},
        {"greater", "gt"},
        {"greater_equal", "ge"},
        {"less", "lt"},
        {"less_equal", "le"},
        {"not_equal", "ne"}
    };
    const auto it = aliases.find(name);
    return it == aliases.end() ? name : it->second;
}

Name
unquote(Name value) {
    if (value.size() >= 2
        && (value.front() == '\'' || value.front() == '"')
        && value.front() == value.back())
        return value.substr(1, value.size() - 2);
    return value;
}

struct OptionAlias {
    Name key, spelling;
};

constexpr OptionAlias option_aliases[]{
    {"dim", "axis"},
    {"dim", "softmax_dim"},
    {"dim", "softmax_axis"},
    {"dim", "reduce_dims"},
    {"keepdim", "keepdims"},
    {"exponent", "power"},
    {"dim0", "axis0"},
    {"dim1", "axis1"},
    {"eps", "epsilon"},
    {"split_size_or_sections", "split_size"},
    {"unbiased", "unbiased_estimator"},
    {"training", "bn_training"},
    {"training", "train"},
    {"training", "dropout_train"}
};

bool
matches(Name formal, Name supplied) {
    if (formal == supplied
        || (formal == "input" && supplied == "self")
        || (formal == "other" && supplied == "mat2"))
        return true;
    return std::ranges::any_of(option_aliases, [&](const OptionAlias& pair) {
        return formal == pair.key && supplied == pair.spelling;
    });
}

struct Keywords {
    Name tail;
    std::size_t count{};

    explicit Keywords(const Attributes& attrs) {
        const auto it = attrs.find("keywords");
        if (it != attrs.end() && !it->second.empty()) {
            tail = it->second;
            count = 1 + std::ranges::count(tail, ',');
        }
    }

    Name
    pop() {
        const auto split = tail.find(',');
        const auto name = tail.substr(0, split);
        tail = split == Name::npos ? Name{} : tail.substr(split + 1);
        --count;
        return name;
    }

    [[nodiscard]] bool
    has(Name key) const {
        auto rest = *this;
        while (rest.count)
            if (matches(key, rest.pop()))
                return true;
        return false;
    }
};

std::optional<Name>
lookup(const Attributes& attrs, Name key) {
    if (const auto it = attrs.find(key); it != attrs.end())
        return unquote(it->second);
    if (attrs.contains("trace.input_parents")) {
        const auto it = attrs.find("trace." + std::string(key));
        if (it != attrs.end())
            return unquote(it->second);
    }
    return {};
}

} // namespace

OperatorClass
classify_operator(Name op) {
    const Schema* rule = schema(canonical(op));
    return rule ? rule->category : OperatorClass::Other;
}

bool
is_comparison(Name op) {
    const Schema* rule = schema(canonical(op));
    return rule && rule->comparison;
}

std::size_t
input_prefix(Name op) {
    const Schema* rule = schema(canonical(op));
    return rule ? rule->ports.required : 0;
}

std::size_t
pointwise_inputs(Name op) {
    const Schema* rule = schema(canonical(op));
    return rule && rule->category == OperatorClass::Pointwise
               ? rule->ports.required + rule->ports.optional
               : 0;
}

std::optional<OperatorInfo>
resolve_operator(Name target, OperatorForm form) {
    const bool functional = target.starts_with("torch.nn.functional.");
    const bool qualified = target.starts_with("torch.");
    if (form == OperatorForm::Qualified && !qualified)
        return {};
    if (functional)
        target.remove_prefix(Name("torch.nn.functional.").size());
    else if (target.starts_with("torch.Tensor."))
        target.remove_prefix(Name("torch.Tensor.").size());
    else if (target.starts_with("torch._C._nn."))
        target.remove_prefix(Name("torch._C._nn.").size());
    else if (target.starts_with("torch.ops.aten."))
        target.remove_prefix(Name("torch.ops.").size());
    else if (qualified)
        target.remove_prefix(6);

    const bool aten = target.starts_with("aten.") || target.starts_with("aten::");
    Name suffix;
    if (aten) {
        target.remove_prefix(target[4] == '.' ? 5 : 6);
        if (const auto dot = target.find('.'); dot != Name::npos) {
            suffix = target.substr(dot + 1);
            target = target.substr(0, dot);
        }
    }
    // Only the ATen dialect permits overload suffixes. A custom namespace
    // ending in a familiar name or in '_' has its own effect contract.
    const Name op = canonical(target);
    const Schema* rule = schema(op);
    if (!rule) {
        if (op.ends_with('_') && !op.ends_with("__") && !op.contains('.'))
            return OperatorInfo{std::string(op), Effect::Write};
        return {};
    }
    OperatorInfo info{std::string(op), rule->effect, rule->view};
    info.defaults_to_inference = ((functional || (!aten && !qualified))
                                  && (op == "batch_norm"
                                      || op == "alpha_dropout"
                                      || op == "feature_alpha_dropout"
                                      || op == "rrelu"))
                                 || op == "_native_batch_norm_legit_no_training";
    if (target == "mm" || target == "bmm")
        info.overload = target == "mm" ? "mm" : "bmm";
    if (suffix == "out" || suffix.ends_with("_out")) {
        info.writes_output = true;
        info.effect = Effect::Write;
        info.view = false;
    }
    if (functional || (form == OperatorForm::Named && !qualified && !aten)) {
        const auto it = std::ranges::find(rule->parameters, "inplace");
        if (it != rule->parameters.end())
            info.inplace_slot = static_cast<std::size_t>(it - rule->parameters.begin());
    }
    return info;
}

Effect
operator_effect(
    const OperatorInfo& op,
    std::optional<Name> inplace,
    std::optional<Name> dropout_p,
    bool out,
    std::optional<Name> training
) {
    if (out || op.writes_output)
        return Effect::Write;
    const bool inference = training
                               ? *training == "False" || *training == "false" || *training == "0"
                               : op.defaults_to_inference;
    if (op.effect == Effect::Random
        && eval_identity(op.name)
        && (inference || (dropout_p && decimal::parse(*dropout_p) == 0.)))
        return Effect::Pure;
    if (inplace && *inplace != "False" && *inplace != "false" && *inplace != "0")
        return Effect::Write;
    if (inference && ((op.effect == Effect::State && op.name != "embedding") || op.name == "rrelu"))
        return Effect::Pure;
    if (op.name == "scaled_dot_product_attention") {
        if (!dropout_p)
            return Effect::Pure;
        if (const auto value = decimal::parse(*dropout_p); value && *value == 0.)
            return Effect::Pure;
    }
    return op.effect;
}

// The dispatcher records tensor operands in order and scalar options as
// attributes. Supply both to the same operator schema as the source adapter.
void
identify_operator(Term& t, std::string name, const Function* supplied) {
    t.target = std::move(name);
    if (t.target == "constant" && t.attributes.contains("value")) {
        t.op = "constant";
        t.effect = Effect::Pure;
        return;
    }
    const Name observed = option(t, "overload_name");
    const auto op = resolve_operator(observed.starts_with("aten.") ? observed : Name(t.target));
    if (!op) {
        // A model specification can identify a layer by its qualified
        // constructor name. Its state ports are supplied explicitly, unlike
        // source module calls where the receiver owns the corresponding slots.
        const Name operation = module_op(t.target);
        if (operation.empty()) {
            t.op = t.target;
            t.effect = Effect::Opaque;
            return;
        }
        const Member field{.kind = "module", .target = t.target, .attributes = t.attributes};
        const Name training = option(t, "training");
        t.op = operation;
        t.effect =
            module_effect(field, training != "False" && training != "false" && training != "0");
        if (t.inputs.size() < input_prefix(t.op))
            t.effect = Effect::Opaque;
        if (!t.inputs.empty()
            && (t.effect == Effect::Write || module_input(field) == ModuleInput::Alias))
            t.alias = t.inputs[data_slot(t)];
        return;
    }
    apply_operator(*op, t, supplied);
}

void
apply_operator(const OperatorInfo& op, Term& t, const Function* supplied) {
    t.op = op.name;
    if (!op.overload.empty())
        t.attributes["overload"] = op.overload;
    const auto scalar = [&](Name key) -> std::optional<Name> {
        if (supplied)
            if (const auto i = option_slot(t, key)) {
                const Term& actual = selection::definition(*supplied, t.inputs[*i]);
                return literal(actual).value_or(Name{});
            }
        return find_option(t, key);
    };
    if (t.op == "_softmax" || t.op == "_log_softmax") {
        // The third ATen operand is a promotion flag, not a dtype. Keep
        // the original signature on the normalized scalar-result operation.
        const auto cast = scalar("half_to_float");
        const bool promote = cast == "True" || cast == "1" || cast == "true";
        if (!cast || promote || cast == "False" || cast == "false" || cast == "0") {
            if (cast)
                t.attributes.try_emplace("half_to_float", *cast);
            if (promote)
                t.attributes["dtype"] = "torch.float32";
            t.op.erase(0, 1);
        }
    }
    const auto out = t.attributes.contains("keywords") || t.op == "addmm" || t.op == "baddbmm"
                         ? scalar("out")
                         : find_option(t, "out");
    const bool output = op.writes_output || (out && *out != "None");
    const bool mask = op.effect == Effect::Random && eval_identity(t.op);
    auto training =
        op.effect == Effect::State || mask || t.op == "rrelu" ? scalar("training") : std::nullopt;
    if (t.op == "_native_batch_norm_legit_no_training")
        t.attributes["training"] = "False";
    else if (!training && t.op == "batch_norm" && t.attributes.contains("trace.input_parents"))
        training = Name{};
    const auto inplace = op.inplace_slot ? scalar("inplace") : find_option(t, "inplace");
    const auto dropout = mask                                     ? scalar("p")
                         : t.op == "scaled_dot_product_attention" ? scalar("dropout_p")
                                                                  : std::nullopt;
    t.effect = operator_effect(op, inplace, dropout, output, training);
    if (t.op == "embedding" && t.effect == Effect::State) {
        // F.embedding optionally renormalizes the table in-place before
        // gathering. The result is fresh, never an alias of the table.
        const auto limit = scalar("max_norm");
        if (!limit || *limit == "None") {
            t.effect = Effect::Pure;
        } else if (
            const auto slot = option_slot(t, "weight"); slot && writes_state(t.op, "weight", false)
        ) {
            t.writes.push_back(t.inputs[*slot]);
        }
        return;
    }
    if (!t.inputs.empty()
        && (op.view || t.effect == Effect::Write || (mask && t.effect == Effect::Pure))) {
        if (!output)
            t.alias = t.inputs[data_slot(t)];
        else if (const auto slot = option_slot(t, "out"))
            t.alias = t.inputs[*slot];
        else if (op.writes_output && t.inputs.size() > input_prefix(t.op))
            t.alias = t.inputs.back();
    }
}

// Native normalization returns auxiliary statistics used by some graphs.
// The caller proves that only the primary result is observed before asking
// for the scalar-result form; the source target remains intact.
void
project_primary_result(Term& term) {
    if (term.op == "native_layer_norm")
        term.op = "layer_norm";
    else if (
        term.op == "native_batch_norm"
        || term.op == "_native_batch_norm_legit"
        || term.op == "_native_batch_norm_legit_no_training"
    )
        term.op = "batch_norm";
}

// Tensor-only graphs may skip optional or non-tensor operands. Preserve
// their named bindings while leaving repeated occurrences in trace order.
void
assign_operand_roles(Term& term, std::span<const std::string> roles) {
    if (roles.size() != term.inputs.size() || term.attributes.contains("keywords"))
        return;
    const auto formals = parameter_names(term);
    if (roles.size() > formals.size())
        return;
    std::string keywords;
    for (std::size_t i = 0; i < roles.size(); ++i) {
        const Name name = roles[i];
        if (keywords.empty() && matches(formals[i], name))
            continue;
        const auto it = std::ranges::find_if(formals, [&](Name key) { return matches(key, name); });
        if (it == formals.end())
            return;
        if (!keywords.empty())
            keywords += ',';
        keywords += *it;
    }
    if (!keywords.empty())
        term.attributes.emplace("keywords", std::move(keywords));
}

ParameterNames
parameter_names(Name op) {
    const Schema* rule = schema(canonical(op));
    return rule ? ParameterNames(rule->parameters) : ParameterNames{};
}

ParameterNames
parameter_names(Name op, std::size_t size, const Attributes& attrs) {
    const auto formals = parameter_names(op);
    if (op == "arange" || op == "randint" || op == "randint_like") {
        const Keywords keywords(attrs);
        const std::size_t positional = size - std::min(size, keywords.count);
        if (op == "arange"
            && positional <= 1
            && !keywords.has("start")
            && !(positional == 1 && keywords.has("end")))
            return formals.subspan(1);
        if (op == "randint"
            && positional < 3
            && !keywords.has("low")
            && !(positional && keywords.has("high"))
            && !(positional == 2 && keywords.has("size")))
            return formals.subspan(1);
        if (op == "randint_like"
            && positional < 3
            && !keywords.has("low")
            && !(positional == 2 && keywords.has("high"))) {
            static constexpr Name
                high_only[]{"input", "high", "dtype", "layout", "device", "requires_grad"};
            return high_only;
        }
    }
    return formals;
}

ParameterNames
parameter_names(const Term& term) {
    if (term.op == "where" && (!term.receiver.empty() || term.target == "torch.Tensor.where")) {
        static constexpr Name method[]{"input", "condition", "other"};
        return method;
    }
    if ((term.op == "softmax" || term.op == "log_softmax")
        && term.attributes.contains("half_to_float"))
        return parameter_names("_softmax");
    if ((term.op == "softmax" || term.op == "log_softmax")
        && term.target.starts_with("torch.nn.functional.")) {
        static constexpr Name functional[]{"input", "dim", "_stacklevel", "dtype"};
        return functional;
    }
    const bool dispatched = term.attributes.contains("trace.input_parents")
                            || term.target.starts_with("aten.")
                            || term.target.starts_with("aten::")
                            || term.target.starts_with("torch.ops.aten.");
    if (term.op == "embedding" && (term.target == "torch.embedding" || dispatched)) {
        static constexpr Name
            aten[]{"weight", "input", "padding_idx", "scale_grad_by_freq", "sparse"};
        return aten;
    }
    if ((term.op == "batch_norm" && (term.target == "torch.batch_norm" || dispatched))
        || term.op == "native_batch_norm"
        || term.op == "_native_batch_norm_legit"
        || term.op == "_native_batch_norm_legit_no_training") {
        static constexpr Name aten[]{
            "input",
            "weight",
            "bias",
            "running_mean",
            "running_var",
            "training",
            "momentum",
            "eps",
            "cudnn_enabled"
        };
        return aten;
    }
    return parameter_names(term.op, term.inputs.size(), term.attributes);
}

namespace {
template <class Match>
std::optional<std::size_t>
occurrence(std::size_t size, const Attributes& attrs, std::size_t position, Match match) {
    Keywords keys(attrs);
    if (keys.count > size)
        return {};
    const std::size_t positional = size - keys.count;
    if (position < positional)
        return position;
    for (std::size_t i = positional; i < size; ++i)
        if (match(keys.pop()))
            return i;
    return {};
}
} // namespace

std::optional<std::size_t>
argument_slot(const Term& call, std::size_t position, Name formal) {
    if (call.attributes.contains("starred"))
        return {};
    // A launch grid participates in execution, but not in the kernel ABI.
    const std::size_t offset = call.op == "gpu.launch" && !call.inputs.empty();
    const auto index =
        occurrence(call.inputs.size() - offset, call.attributes, position, [formal](Name key) {
            return key == formal;
        });
    return index ? std::optional{*index + offset} : std::nullopt;
}

std::optional<std::size_t>
option_slot(std::size_t size, const Attributes& attrs, std::size_t position, Name key) {
    return occurrence(size, attrs, position, [key](Name name) { return matches(key, name); });
}

std::optional<std::size_t>
option_slot(const Term& term, Name key) {
    const auto names = parameter_names(term);
    const auto it = std::ranges::find_if(names, [&](Name formal) { return matches(formal, key); });
    const auto pos =
        it == names.end() ? term.inputs.size() : static_cast<std::size_t>(it - names.begin());
    return option_slot(term.inputs.size(), term.attributes, pos, it == names.end() ? key : *it);
}

std::size_t
data_slot(const Term& term) {
    if (term.op == "addmm" || term.op == "baddbmm")
        return option_slot(term, term.op == "addmm" ? "mat1" : "batch1").value_or(0);
    if (term.op == "where" || term.op == "embedding" || term.attributes.contains("keywords")) {
        const auto formals = parameter_names(term.op);
        const Name key = term.op == "where" ? "input" : formals.empty() ? "input" : formals.front();
        return option_slot(term, key).value_or(0);
    }
    return 0;
}

bool
bind_operands(const Term& term, std::span<Id> output, ParameterNames formals) {
    constexpr Id omitted = -1;
    std::ranges::fill(output, omitted);
    if (term.attributes.contains("starred") || term.attributes.contains("unbound_operands"))
        return false;
    const bool custom = !formals.empty();
    const ParameterNames occurrence = custom ? formals : parameter_names(term);
    if (!custom)
        formals = parameter_names(term.op);
    Keywords keys(term.attributes);
    if (keys.count > term.inputs.size() || term.inputs.size() > output.size())
        return false;
    const std::size_t positional = term.inputs.size() - keys.count;
    if (positional > occurrence.size())
        return false;
    for (std::size_t i = 0; i < term.inputs.size(); ++i) {
        std::size_t dest = i;
        if (i >= positional || occurrence.data() != formals.data()) {
            const Name key = i >= positional ? keys.pop() : occurrence[i];
            const auto it =
                std::ranges::find_if(formals, [&](Name formal) { return matches(formal, key); });
            if (it == formals.end())
                return false;
            dest = static_cast<std::size_t>(it - formals.begin());
        }
        if (dest >= output.size() || output[dest] != omitted)
            return false;
        output[dest] = term.inputs[i];
    }
    return true;
}

std::optional<Name>
literal(const Term& term) {
    if (term.op != "constant")
        return {};
    if (const auto decoded = term.attributes.find("decoded"); decoded != term.attributes.end())
        return decoded->second;
    return find_option(term.attributes, "value");
}

std::optional<Name>
find_option(const Attributes& attrs, Name key) {
    if (attrs.empty())
        return {};
    if (auto value = lookup(attrs, key))
        return value;
    for (const auto& pair : option_aliases)
        if (pair.key == key)
            if (auto value = lookup(attrs, pair.spelling))
                return value;
    return {};
}

void
normalize_options(Term& term, std::span<const Term* const> inputs) {
    const auto names = parameter_names(term);
    if (names.empty()
        || (term.op == "slice" && term.target.empty())
        || term.attributes.contains("starred")
        || term.attributes.contains("unbound_operands"))
        return;
    Keywords keys(term.attributes);
    if (keys.count > inputs.size())
        return;
    const std::size_t positional = inputs.size() - keys.count;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const Name key = i < positional ? (i < names.size() ? names[i] : Name{}) : keys.pop();
        if (key.empty()
            || !inputs[i]
            || key == "input"
            || key == "weight"
            || key == "bias"
            || key == "other"
            || key == "out"
            || key == "normalized_shape")
            continue;
        if (const auto value = literal(*inputs[i]))
            term.attributes.try_emplace(std::string(key), *value);
    }
}

std::optional<std::array<Id, 2>>
binary_operands(const Definitions& terms, const Term& term) {
    if (term.effect != Effect::Pure
        || term.alias
        || !term.writes.empty()
        || !term.dependencies.empty())
        return {};
    const ParameterNames fields = parameter_names(term.op);
    if (fields.size() < 2 || fields[0] != "input" || fields[1] != "other")
        return {};
    std::array<Id, 3> args;
    if (!bind_operands(term, args) || args[0] == -1 || args[1] == -1)
        return {};
    if (fields.size() > 2) {
        if (fields[2] == "alpha") {
            if ((args[2] != -1 || find_option(term, "alpha"))
                && number(terms, term, args[2], "alpha") != 1.)
                return {};
        } else if (fields[2] == "rounding_mode") {
            const auto rounding = find_option(term, "rounding_mode");
            if (!none(terms, args[2]) || (rounding && *rounding != "None"))
                return {};
        } else
            return {};
    }
    return std::array<Id, 2>{args[0], args[1]};
}

std::string_view
name(GeluMode mode) {
    return mode == GeluMode::Tanh ? "tanh" : "none";
}

namespace {
std::optional<GeluMode>
approximation(std::string_view text) {
    for (const GeluMode mode : {GeluMode::Erf, GeluMode::Tanh})
        if (text == name(mode))
            return mode;
    return {};
}
} // namespace

std::optional<GeluMode>
gelu_mode(const Attributes& options) {
    return approximation(find_option(options, "approximate").value_or(name(GeluMode::Erf)));
}

std::optional<GeluMode>
gelu_mode(const Term& call, const Definitions& terms) {
    const auto slot = option_slot(call, "approximate");
    if (!slot)
        return gelu_mode(call.attributes);
    // Unknown supplied mode is different from the absence of an argument.
    const auto value = operand(terms, call, call.inputs[*slot], "approximate");
    return value ? approximation(*value) : std::nullopt;
}

} // namespace proofline::semantics
