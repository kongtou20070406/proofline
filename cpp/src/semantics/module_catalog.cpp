#include "placement_literals.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/dimension.hpp"
#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <algorithm>

namespace proofline::semantics {
namespace {

using Name = std::string_view;
using Roles = std::span<const Name>;

std::size_t
spatial_rank(Name& op) {
    if (op.size() < 3 || op.back() != 'd')
        return 0;
    const char rank = op[op.size() - 2];
    if (rank < '1' || rank > '3')
        return 0;
    op.remove_suffix(2);
    return static_cast<std::size_t>(rank - '0');
}

// A class describes a tensor operation, a state layout and the relationship
// of the returned storage to the caller's input. The public symbol catalog
// resolves aliases independently, so each behavior has one definition.
enum class Layout {
    None,
    Linear,
    Bilinear,
    Convolution,
    Embedding,
    Layer,
    Rms,
    Group,
    Batch,
    Instance,
    PRelu,
    Attention,
    Cell,
    WeightedLoss,
    BinaryLogits
};

enum class Behavior { Allocate, View, Identity, Dropout, Composite };

struct Schema {
    Name op;
    Layout layout = Layout::None;
    Behavior behavior = Behavior::Allocate;
};

Name
class_name(Name target) {
    constexpr Name suffix = ".forward";
    if (target.ends_with(suffix))
        target.remove_suffix(suffix.size());
    constexpr Name prefix = "torch.nn.";
    if (!target.starts_with(prefix))
        return {};
    if (target.starts_with("torch.nn.modules."))
        target = module_symbol(target);
    if (!target.starts_with(prefix))
        return {};
    return target.substr(prefix.size());
}

const std::unordered_map<Name, Schema>&
catalog() {
    // Keep lazy declarations distinct until the first materialization.
    // Their shape and ownership obligations differ from the eager class.
    static const std::unordered_map<Name, Schema> classes{
        {"ModuleList", {"module_list", Layout::None, Behavior::Composite}},
        {"ModuleDict", {"module_dict", Layout::None, Behavior::Composite}},
        {"Sequential", {"sequential", Layout::None, Behavior::Composite}},
        {"ParameterList", {"parameter_list", Layout::None, Behavior::Composite}},
        {"ParameterDict", {"parameter_dict", Layout::None, Behavior::Composite}},
        {"Identity", {"identity", Layout::None, Behavior::Identity}},
        {"Flatten", {"flatten", Layout::None, Behavior::View}},
        {"Unflatten", {"unflatten", Layout::None, Behavior::View}},
        {"Linear", {"linear", Layout::Linear}},
        {"LazyLinear", {"lazy_linear", Layout::Linear}},
        {"Bilinear", {"bilinear", Layout::Bilinear}},
        {"Embedding", {"embedding", Layout::Embedding}},
        {"EmbeddingBag", {"embedding_bag", Layout::Embedding}},
        {"Conv1d", {"conv1d", Layout::Convolution}},
        {"Conv2d", {"conv2d", Layout::Convolution}},
        {"Conv3d", {"conv3d", Layout::Convolution}},
        {"ConvTranspose1d", {"conv_transpose1d", Layout::Convolution}},
        {"ConvTranspose2d", {"conv_transpose2d", Layout::Convolution}},
        {"ConvTranspose3d", {"conv_transpose3d", Layout::Convolution}},
        {"LazyConv1d", {"lazy_conv1d", Layout::Convolution}},
        {"LazyConv2d", {"lazy_conv2d", Layout::Convolution}},
        {"LazyConv3d", {"lazy_conv3d", Layout::Convolution}},
        {"LazyConvTranspose1d", {"lazy_conv_transpose1d", Layout::Convolution}},
        {"LazyConvTranspose2d", {"lazy_conv_transpose2d", Layout::Convolution}},
        {"LazyConvTranspose3d", {"lazy_conv_transpose3d", Layout::Convolution}},
        {"AvgPool1d", {"avg_pool1d"}},
        {"AvgPool2d", {"avg_pool2d"}},
        {"AvgPool3d", {"avg_pool3d"}},
        {"MaxPool1d", {"max_pool1d"}},
        {"MaxPool2d", {"max_pool2d"}},
        {"MaxPool3d", {"max_pool3d"}},
        {"AdaptiveAvgPool1d", {"adaptive_avg_pool1d"}},
        {"AdaptiveAvgPool2d", {"adaptive_avg_pool2d"}},
        {"AdaptiveAvgPool3d", {"adaptive_avg_pool3d"}},
        {"AdaptiveMaxPool1d", {"adaptive_max_pool1d"}},
        {"AdaptiveMaxPool2d", {"adaptive_max_pool2d"}},
        {"AdaptiveMaxPool3d", {"adaptive_max_pool3d"}},
        {"FractionalMaxPool2d", {"fractional_max_pool2d"}},
        {"FractionalMaxPool3d", {"fractional_max_pool3d"}},
        {"LPPool1d", {"lp_pool1d"}},
        {"LPPool2d", {"lp_pool2d"}},
        {"LPPool3d", {"lp_pool3d"}},
        {"MaxUnpool1d", {"max_unpool1d"}},
        {"MaxUnpool2d", {"max_unpool2d"}},
        {"MaxUnpool3d", {"max_unpool3d"}},
        {"PixelShuffle", {"pixel_shuffle"}},
        {"PixelUnshuffle", {"pixel_unshuffle"}},
        {"ChannelShuffle", {"channel_shuffle"}},
        {"Fold", {"fold"}},
        {"Unfold", {"unfold"}},
        {"Upsample", {"interpolate"}},
        {"UpsamplingNearest2d", {"upsampling_nearest2d"}},
        {"UpsamplingBilinear2d", {"upsampling_bilinear2d"}},
        {"ConstantPad1d", {"constant_pad1d"}},
        {"ConstantPad2d", {"constant_pad2d"}},
        {"ConstantPad3d", {"constant_pad3d"}},
        {"ZeroPad1d", {"zero_pad1d"}},
        {"ZeroPad2d", {"zero_pad2d"}},
        {"ZeroPad3d", {"zero_pad3d"}},
        {"CircularPad1d", {"circular_pad1d"}},
        {"CircularPad2d", {"circular_pad2d"}},
        {"CircularPad3d", {"circular_pad3d"}},
        {"ReflectionPad1d", {"reflection_pad1d"}},
        {"ReflectionPad2d", {"reflection_pad2d"}},
        {"ReflectionPad3d", {"reflection_pad3d"}},
        {"ReplicationPad1d", {"replication_pad1d"}},
        {"ReplicationPad2d", {"replication_pad2d"}},
        {"ReplicationPad3d", {"replication_pad3d"}},
        {"LayerNorm", {"layer_norm", Layout::Layer}},
        {"RMSNorm", {"rms_norm", Layout::Rms}},
        {"GroupNorm", {"group_norm", Layout::Group}},
        {"BatchNorm1d", {"batch_norm", Layout::Batch}},
        {"BatchNorm2d", {"batch_norm", Layout::Batch}},
        {"BatchNorm3d", {"batch_norm", Layout::Batch}},
        {"LazyBatchNorm1d", {"lazy_batch_norm", Layout::Batch}},
        {"LazyBatchNorm2d", {"lazy_batch_norm", Layout::Batch}},
        {"LazyBatchNorm3d", {"lazy_batch_norm", Layout::Batch}},
        {"SyncBatchNorm", {"sync_batch_norm", Layout::Batch}},
        {"InstanceNorm1d", {"instance_norm", Layout::Instance}},
        {"InstanceNorm2d", {"instance_norm", Layout::Instance}},
        {"InstanceNorm3d", {"instance_norm", Layout::Instance}},
        {"LazyInstanceNorm1d", {"lazy_instance_norm", Layout::Instance}},
        {"LazyInstanceNorm2d", {"lazy_instance_norm", Layout::Instance}},
        {"LazyInstanceNorm3d", {"lazy_instance_norm", Layout::Instance}},
        {"LocalResponseNorm", {"local_response_norm"}},
        {"CrossMapLRN2d", {"cross_map_lrn2d"}},
        {"Dropout", {"dropout", Layout::None, Behavior::Dropout}},
        {"Dropout1d", {"dropout1d", Layout::None, Behavior::Dropout}},
        {"Dropout2d", {"dropout2d", Layout::None, Behavior::Dropout}},
        {"Dropout3d", {"dropout3d", Layout::None, Behavior::Dropout}},
        {"AlphaDropout", {"alpha_dropout", Layout::None, Behavior::Dropout}},
        {"FeatureAlphaDropout", {"feature_alpha_dropout", Layout::None, Behavior::Dropout}},
        {"ReLU", {"relu"}},
        {"ReLU6", {"relu6"}},
        {"LeakyReLU", {"leaky_relu"}},
        {"PReLU", {"prelu", Layout::PRelu}},
        {"RReLU", {"rrelu"}},
        {"GELU", {"gelu"}},
        {"GLU", {"glu"}},
        {"SiLU", {"silu"}},
        {"CELU", {"celu"}},
        {"ELU", {"elu"}},
        {"SELU", {"selu"}},
        {"Mish", {"mish"}},
        {"Hardsigmoid", {"hardsigmoid"}},
        {"Hardswish", {"hardswish"}},
        {"Hardshrink", {"hardshrink"}},
        {"Hardtanh", {"hardtanh"}},
        {"Sigmoid", {"sigmoid"}},
        {"LogSigmoid", {"logsigmoid"}},
        {"Tanh", {"tanh"}},
        {"Tanhshrink", {"tanhshrink"}},
        {"Threshold", {"threshold"}},
        {"Softmin", {"softmin"}},
        {"Softmax", {"softmax"}},
        {"Softmax2d", {"softmax2d"}},
        {"LogSoftmax", {"log_softmax"}},
        {"Softplus", {"softplus"}},
        {"Softshrink", {"softshrink"}},
        {"Softsign", {"softsign"}},
        {"CosineSimilarity", {"cosine_similarity"}},
        {"PairwiseDistance", {"pairwise_distance"}},
        {"MultiheadAttention", {"multi_head_attention", Layout::Attention}},
        {"TransformerEncoderLayer", {"transformer_encoder_layer"}},
        {"TransformerDecoderLayer", {"transformer_decoder_layer"}},
        {"TransformerEncoder", {"transformer_encoder"}},
        {"TransformerDecoder", {"transformer_decoder"}},
        {"Transformer", {"transformer"}},
        {"GRUCell", {"gru_cell", Layout::Cell}},
        {"LSTMCell", {"lstm_cell", Layout::Cell}},
        {"RNNCell", {"rnn_cell", Layout::Cell}},
        {"GRU", {"gru"}},
        {"LSTM", {"lstm"}},
        {"RNN", {"rnn"}},
        {"AdaptiveLogSoftmaxWithLoss", {"adaptive_log_softmax_with_loss"}},
        {"BCELoss", {"binary_cross_entropy", Layout::WeightedLoss}},
        {"BCEWithLogitsLoss", {"binary_cross_entropy_with_logits", Layout::BinaryLogits}},
        {"CTCLoss", {"ctc_loss"}},
        {"CosineEmbeddingLoss", {"cosine_embedding_loss"}},
        {"CrossEntropyLoss", {"cross_entropy", Layout::WeightedLoss}},
        {"GaussianNLLLoss", {"gaussian_nll_loss"}},
        {"HingeEmbeddingLoss", {"hinge_embedding_loss"}},
        {"HuberLoss", {"huber_loss"}},
        {"KLDivLoss", {"kl_div"}},
        {"L1Loss", {"l1_loss"}},
        {"MSELoss", {"mse_loss"}},
        {"MarginRankingLoss", {"margin_ranking_loss"}},
        {"MultiLabelMarginLoss", {"multilabel_margin_loss"}},
        {"MultiLabelSoftMarginLoss", {"multilabel_soft_margin_loss", Layout::WeightedLoss}},
        {"MultiMarginLoss", {"multi_margin_loss", Layout::WeightedLoss}},
        {"NLLLoss", {"nll_loss", Layout::WeightedLoss}},
        {"NLLLoss2d", {"nll_loss", Layout::WeightedLoss}},
        {"PoissonNLLLoss", {"poisson_nll_loss"}},
        {"SmoothL1Loss", {"smooth_l1_loss"}},
        {"SoftMarginLoss", {"soft_margin_loss"}},
        {"TripletMarginLoss", {"triplet_margin_loss"}},
        {"TripletMarginWithDistanceLoss", {"triplet_margin_with_distance_loss"}}
    };
    return classes;
}

Schema
schema(Name target) {
    const Name name = class_name(target);
    if (name.empty())
        return {};
    const auto& classes = catalog();
    const auto found = classes.find(name);
    return found == classes.end() ? Schema{} : found->second;
}

Schema
operation(Name op) {
    static const std::unordered_map<Name, const Schema*> operations = [] {
        std::unordered_map<Name, const Schema*> result;
        result.reserve(catalog().size());
        for (const auto& [name, module] : catalog())
            result.try_emplace(module.op, &module);
        return result;
    }();
    const auto found = operations.find(op);
    return found == operations.end() ? Schema{} : *found->second;
}

Roles
slots(Layout layout) {
    static constexpr Name affine[]{"weight", "bias"};
    static constexpr Name statistics[]{"weight", "bias", "running_mean", "running_var"};
    static constexpr Name attention[]{
        "in_proj_weight",
        "q_proj_weight",
        "k_proj_weight",
        "v_proj_weight",
        "in_proj_bias",
        "bias_k",
        "bias_v",
        "out_proj.weight",
        "out_proj.bias"
    };
    static constexpr Name recurrent[]{"weight_ih", "weight_hh", "bias_ih", "bias_hh"};
    static constexpr Name binary_logits[]{"weight", "pos_weight"};
    switch (layout) {
    case Layout::None:
        return {};
    case Layout::Rms:
    case Layout::Embedding:
    case Layout::WeightedLoss:
    case Layout::PRelu:
        return Roles(affine).first(1);
    case Layout::BinaryLogits:
        return binary_logits;
    case Layout::Batch:
    case Layout::Instance:
        return statistics;
    case Layout::Cell:
        return recurrent;
    case Layout::Attention:
        return attention;
    default:
        return affine;
    }
}

// An option that could have come from unpacking is unresolved (empty),
// not omitted (nullopt). Only omission licenses a constructor default.
std::optional<Name>
supplied(const Attributes& options, Name key) {
    if (const std::optional<Name> value = find_option(options, key))
        return value;
    if (options.contains("dynamic") || options.contains("unbound_operands"))
        return Name{};
    return {};
}

std::optional<bool>
flag(const Attributes& options, Name key, bool fallback) {
    const std::optional<Name> value = supplied(options, key);
    if (!value)
        return fallback;
    if (*value == "True" || *value == "true" || *value == "1")
        return true;
    if (*value == "False" || *value == "false" || *value == "0" || *value == "None")
        return false;
    return {};
}

std::optional<bool>
enabled(std::optional<bool> first, std::optional<bool> second) {
    if (first == false || second == false)
        return false;
    if (first && second)
        return true;
    return {};
}

// MultiheadAttention uses one projection unless a key/value width differs.
// Distinct symbols may coincide at runtime; only known inequalities split it.
std::optional<bool>
combined_projection(const Attributes& options) {
    const Name width = option(options, "embed_dim");
    bool resolved = true;
    for (const Name key : {"kdim", "vdim"}) {
        const std::optional<Name> dim = supplied(options, key);
        if (!dim || *dim == "None" || (!dim->empty() && *dim == width))
            continue;
        const std::optional<std::int64_t> expected = integer(width);
        const std::optional<std::int64_t> actual = integer(*dim);
        if (expected && actual) {
            if (*expected != *actual)
                return false;
            continue;
        }
        resolved = false;
    }
    if (!resolved)
        return {};
    return true;
}

bool
statistic(Layout layout, Name role) {
    return (layout == Layout::Batch || layout == Layout::Instance)
           && (role == "running_mean" || role == "running_var" || role == "num_batches_tracked");
}

std::optional<bool>
present(Layout layout, const Attributes& options, Name role) {
    const Roles roles = slots(layout);
    // The counter is observable state, but it is not an eval-mode tensor
    // operand. Callers can query it by name without adding a fake input.
    if (statistic(layout, role))
        return flag(options, "track_running_stats", layout == Layout::Batch);
    if (std::ranges::find(roles, role) == roles.end())
        return false;
    if (layout == Layout::WeightedLoss || layout == Layout::BinaryLogits) {
        const std::optional<Name> value = supplied(options, role);
        if (!value || value == "None")
            return false;
        // A supplied buffer is optional. Its constructor expression may
        // denote either an existing tensor or None in another instance.
        return {};
    }
    if (layout == Layout::Attention) {
        if (role == "out_proj.weight")
            return true;
        if (role == "bias_k" || role == "bias_v")
            return flag(options, "add_bias_kv", false);
        if (role == "in_proj_bias" || role == "out_proj.bias")
            return flag(options, "bias", true);
        const std::optional<bool> combined = combined_projection(options);
        if (!combined)
            return {};
        return *combined == (role == "in_proj_weight");
    }
    if (layout == Layout::Batch || layout == Layout::Instance || layout == Layout::Group)
        return flag(options, "affine", layout != Layout::Instance);
    if (layout == Layout::Layer || layout == Layout::Rms) {
        const std::optional<bool> affine = flag(options, "elementwise_affine", true);
        return role == "bias" ? enabled(affine, flag(options, "bias", true)) : affine;
    }
    if (role == "bias" || role.starts_with("bias_"))
        return flag(options, "bias", true);
    return true;
}

std::optional<Shape>
shape_of(const Schema& module, const Attributes& options, Name role) {
    const auto dim = [&](Name key) { return option(options, key); };
    const auto axes = [](std::initializer_list<Name> dimensions) -> std::optional<Shape> {
        Shape result;
        result.reserve(dimensions.size());
        for (const Name axis : dimensions) {
            if (axis.empty() || axis == "None")
                return {};
            result.push_back(simplify_dimension(axis));
        }
        return result;
    };
    const auto scaled = [](Name width, Name multiplier) {
        return width.empty() || multiplier == "1"
                   ? std::string(width)
                   : std::string(multiplier) + "*(" + std::string(width) + ")";
    };
    switch (module.layout) {
    case Layout::Linear:
        if (role == "bias")
            return axes({dim("out_features")});
        return axes({dim("out_features"), dim("in_features")});
    case Layout::Bilinear:
        if (role == "bias")
            return axes({dim("out_features")});
        return axes({dim("out_features"), dim("in1_features"), dim("in2_features")});
    case Layout::Embedding:
        return axes({dim("num_embeddings"), dim("embedding_dim")});
    case Layout::Layer:
    case Layout::Rms: {
        const Name normalized = dim("normalized_shape");
        if (normalized.empty() || normalized == "None")
            return {};
        return dimension_list(normalized);
    }
    case Layout::Group:
        return axes({dim("num_channels")});
    case Layout::Batch:
    case Layout::Instance:
        if (role == "num_batches_tracked")
            return Shape{};
        return axes({dim("num_features")});
    case Layout::PRelu:
        return axes({supplied(options, "num_parameters").value_or("1")});
    case Layout::Convolution: {
        if (role == "bias")
            return axes({dim("out_channels")});
        // Transposed kernels group the output side; ordinary kernels
        // group the input side. See the _ConvNd constructor:
        // https://github.com/pytorch/pytorch/blob/v2.11.0/torch/nn/modules/conv.py
        const std::optional<Convolution> convolution = convolution_kind(module.op);
        if (!convolution)
            return {};
        const Name first = dim(convolution->transposed ? "in_channels" : "out_channels");
        const Name second = dim(convolution->transposed ? "out_channels" : "in_channels");
        const Name groups = supplied(options, "groups").value_or("1");
        const Name kernel = dim("kernel_size");
        if (kernel.empty() || second.empty() || groups.empty())
            return {};
        const std::string grouped =
            groups == "1" ? std::string(second)
                          : "(" + std::string(second) + ")//(" + std::string(groups) + ")";
        std::optional<Shape> shape = axes({first, grouped});
        std::optional<Shape> spatial = dimension_list(kernel);
        if (!shape || !spatial)
            return {};
        if (spatial->size() == 1)
            spatial->resize(convolution->rank, spatial->front());
        if (spatial->size() != convolution->rank)
            return {};
        shape->insert(shape->end(), spatial->begin(), spatial->end());
        return shape;
    }
    case Layout::Cell: {
        const Name gates = module.op == "rnn_cell" ? "1" : module.op == "gru_cell" ? "3" : "4";
        const Name hidden = dim("hidden_size");
        const std::string width = scaled(hidden, gates);
        if (role.starts_with("bias_"))
            return axes({width});
        return axes({width, role == "weight_ih" ? dim("input_size") : hidden});
    }
    case Layout::Attention: {
        const Name width = dim("embed_dim");
        if (role == "out_proj.bias")
            return axes({width});
        if (role == "bias_k" || role == "bias_v")
            return axes({"1", "1", width});
        if (role == "in_proj_bias")
            return axes({scaled(width, "3")});
        if (role == "in_proj_weight")
            return axes({scaled(width, "3"), width});
        const Name input = role == "k_proj_weight"   ? supplied(options, "kdim").value_or(width)
                           : role == "v_proj_weight" ? supplied(options, "vdim").value_or(width)
                                                     : width;
        return axes({width, input == "None" ? width : input});
    }
    default:
        return {};
    }
}

// A constructor preserves symbolic arguments for later substitution. Only
// resolved identities, string literals or known values supplied by the
// workload describe a tensor. In particular "x.device" is not a backend.
struct Declaration {
    Name spelling;
    bool resolved;
};

Declaration
declaration(const Attributes& options, Name key, Name target) {
    if (const Name resolved = option(options, target); !resolved.empty() && resolved != "None")
        return {resolved, true};
    const auto it = options.find(key);
    if (it == options.end() || it->second == "None")
        return {};
    const Name raw = it->second;
    const bool literal =
        raw.size() >= 2 && (raw.front() == '\'' || raw.front() == '"') && raw.front() == raw.back();
    return {option(options, key), literal};
}

} // namespace

std::optional<Convolution>
convolution_kind(Name op) {
    const std::size_t rank = spatial_rank(op);
    const bool lazy = op.starts_with("lazy_");
    if (lazy)
        op.remove_prefix(5);
    if (rank && (op == "conv" || op == "conv_transpose"))
        return Convolution{rank, op == "conv_transpose", lazy};
    return {};
}

std::optional<Pooling>
pooling_kind(Name op) {
    const std::size_t rank = spatial_rank(op);
    const bool adaptive = op.starts_with("adaptive_");
    if (adaptive)
        op.remove_prefix(9);
    if (rank && (op == "max_pool" || op == "avg_pool"))
        return Pooling{rank, adaptive, op == "max_pool"};
    return {};
}

std::optional<std::size_t>
batch_norm_rank(Name target) {
    Name name = class_name(target);
    const std::size_t rank = spatial_rank(name);
    if (rank && name == "BatchNorm")
        return rank;
    return {};
}

std::string_view
module_op(std::string_view target) {
    return schema(target).op;
}

bool
eval_identity(Name op) {
    const Behavior behavior = operation(op).behavior;
    return behavior == Behavior::Identity || behavior == Behavior::Dropout;
}

bool
writes_state(Name op, Name role, bool training) {
    const Layout layout = operation(op).layout;
    if (layout == Layout::Embedding)
        return role == "weight";
    return training && statistic(layout, role);
}

std::span<const std::string_view>
state_roles(const Member& field) {
    return slots(schema(field.target).layout);
}

std::optional<bool>
state_present(const Member& field, Name role) {
    return present(schema(field.target).layout, field.attributes, role);
}

StateKind
state_kind(const Member& field, Name role) {
    const Layout layout = schema(field.target).layout;
    if (statistic(layout, role) || layout == Layout::WeightedLoss || layout == Layout::BinaryLogits)
        return StateKind::Buffer;
    return StateKind::Parameter;
}

std::optional<ValueType>
module_state(const Member& field, Name role) {
    const Schema module = schema(field.target);
    if (present(module.layout, field.attributes, role) == false)
        return {};
    ValueType type = field.type;
    type.shape = shape_of(module, field.attributes, role);
    if (role == "num_batches_tracked")
        type.dtype = "int64";
    if (!type.dtype.empty())
        type.dtype = element_name(type.dtype);
    else {
        const Declaration dtype = declaration(field.attributes, "dtype", "dtype.target");
        type.dtype = literal_dtype(dtype.spelling, dtype.resolved);
    }
    if (type.device.empty()) {
        const Declaration device = declaration(field.attributes, "device", "device.target");
        type.device = literal_device(device.spelling, device.resolved);
    }
    return type;
}

ModuleInput
module_input(const Member& field, bool training) {
    const Schema module = schema(field.target);
    if (module.op.empty() || module.behavior == Behavior::Composite)
        return ModuleInput::Unknown;
    if (module.behavior == Behavior::View || module.behavior == Behavior::Identity)
        return ModuleInput::Alias;
    if (module.behavior == Behavior::Dropout) {
        if (!training)
            return ModuleInput::Alias;
        const std::optional<double> probability =
            number(supplied(field.attributes, "p").value_or("0.5"));
        if (!probability)
            return ModuleInput::Unknown;
        if (*probability == 0.)
            return ModuleInput::Alias;
    }
    const std::optional<bool> inplace = flag(field.attributes, "inplace", false);
    if (!inplace) {
        const auto formals = constructor_parameters(field.target);
        if (std::ranges::find(formals, "inplace") == formals.end())
            return ModuleInput::Read;
        return ModuleInput::Unknown;
    }
    return *inplace ? ModuleInput::Write : ModuleInput::Read;
}

ModuleInput
module_input(const Member& field) {
    return module_input(field, false);
}

ModuleInput
module_input(
    const Modules& modules,
    Name owner,
    const Member& field,
    bool training,
    const FunctionFacts* facts
) {
    // The logical operation order, not the last child's effect, determines
    // the fate of an incoming borrow. Mutations of an allocated intermediate
    // are internal even when another step later returns a view of that value.
    const auto visit = [&](const auto& self, const Member& current) -> ModuleInput {
        if (module_op(current.target) != "sequential")
            return module_input(current, training);
        if (!sequence_size(current)) {
            const Member* repeated = modules.repeated(owner, current);
            if (!repeated)
                return ModuleInput::Unknown;
            const ModuleInput use =
                facts
                    ? self(self, workload::instantiate(*repeated, facts->bindings, facts->members))
                    : self(self, *repeated);
            // A symbolic repeat count can also be zero. In that case even
            // an allocating repeated layer leaves the original input live.
            return use == ModuleInput::Read ? ModuleInput::Alias : use;
        }
        if (facts) {
            const auto children = workload::children(modules, owner, current, *facts);
            if (!children)
                return ModuleInput::Unknown;
            for (const Member& child : *children)
                if (const ModuleInput use = self(self, child); use != ModuleInput::Alias)
                    return use;
        } else {
            const auto children = modules.children(owner, current);
            if (!children)
                return ModuleInput::Unknown;
            for (const Member* child : *children)
                if (const ModuleInput use = self(self, *child); use != ModuleInput::Alias)
                    return use;
        }
        return ModuleInput::Alias;
    };
    if (facts) {
        if (const auto bound = workload::resolve(modules, owner, field.name, *facts))
            return visit(visit, *bound);
        return visit(visit, workload::instantiate(field, facts->bindings, facts->members));
    }
    return visit(visit, field);
}

Effect
module_effect(const Member& field, bool training) {
    const ModuleInput use = module_input(field, training);
    if (use == ModuleInput::Write)
        return Effect::Write;
    // An alias remains a dispatch boundary until represented explicitly as
    // a view. Replacing it by a fresh pure tensor changes storage identity.
    if (use != ModuleInput::Read)
        return Effect::Opaque;
    const Schema module = schema(field.target);
    // Opaque aggregate bodies own further state (e.g. recurrent layers
    // indexed by depth and direction), or can dispatch a custom callable.
    if (module.op.starts_with("lazy_")
        || module.op.starts_with("transformer")
        || module.op == "gru"
        || module.op == "lstm"
        || module.op == "rnn"
        || module.op == "adaptive_log_softmax_with_loss"
        || module.op == "triplet_margin_with_distance_loss")
        return Effect::Opaque;
    if (module.layout == Layout::Embedding) {
        const std::optional<Name> limit = supplied(field.attributes, "max_norm");
        if (limit && *limit != "None")
            return Effect::State; // renorm_ updates the embedding table.
    }
    if (module.op.starts_with("fractional_max_pool")) {
        const std::optional<Name> samples = supplied(field.attributes, "_random_samples");
        if (!samples || samples->empty() || *samples == "None")
            return Effect::Random;
    }
    if (training) {
        if ((module.layout == Layout::Batch || module.layout == Layout::Instance)
            && state_present(field, "running_mean") != false)
            return Effect::State;
        if (module.behavior == Behavior::Dropout || module.op == "rrelu")
            return Effect::Random;
        if (module.layout == Layout::Attention) {
            const std::optional<Name> dropout = supplied(field.attributes, "dropout");
            if (dropout && number(*dropout) != 0.)
                return Effect::Random;
        }
    }
    return Effect::Pure;
}

} // namespace proofline::semantics
