#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/operators.hpp"

#include <initializer_list>
#include <unordered_map>

namespace proofline::semantics {
namespace {
using Names = std::initializer_list<std::string_view>;
using Signatures = std::unordered_map<std::string_view, std::vector<std::string_view>>;

// Published torch.nn signatures, including inherited constructor slots.
// https://github.com/pytorch/pytorch/tree/v2.11.0/torch/nn/modules
// Supplied options are distinct from defaults: a new keyword is retained
// by the frontend even when using a newer framework than this catalog.
Signatures
signatures() {
    Signatures result;
    const auto add = [&](Names classes, Names parameters) {
        for (const std::string_view name : classes)
            result.emplace(name, parameters);
    };
    add({"AdaptiveAvgPool1d", "AdaptiveAvgPool2d", "AdaptiveAvgPool3d"}, {"output_size"});
    add({"AdaptiveLogSoftmaxWithLoss"},
        {"in_features", "n_classes", "cutoffs", "div_value", "head_bias", "device", "dtype"});
    add({"AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d"},
        {"output_size", "return_indices"});
    add({"AlphaDropout", "Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "FeatureAlphaDropout"},
        {"p", "inplace"});
    add({"AvgPool1d"}, {"kernel_size", "stride", "padding", "ceil_mode", "count_include_pad"});
    add({"AvgPool2d", "AvgPool3d"},
        {"kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override"});
    add({"BCELoss", "MultiLabelSoftMarginLoss"}, {"weight", "size_average", "reduce", "reduction"});
    add({"BCEWithLogitsLoss"}, {"weight", "size_average", "reduce", "reduction", "pos_weight"});
    add({"BatchNorm1d",
         "BatchNorm2d",
         "BatchNorm3d",
         "InstanceNorm1d",
         "InstanceNorm2d",
         "InstanceNorm3d"},
        {"num_features", "eps", "momentum", "affine", "track_running_stats", "device", "dtype"});
    add({"Bilinear"}, {"in1_features", "in2_features", "out_features", "bias", "device", "dtype"});
    add({"CELU", "ELU"}, {"alpha", "inplace"});
    add({"CTCLoss"}, {"blank", "reduction", "zero_infinity"});
    add({"ChannelShuffle"}, {"groups"});
    add({"CircularPad1d",
         "CircularPad2d",
         "CircularPad3d",
         "ReflectionPad1d",
         "ReflectionPad2d",
         "ReflectionPad3d",
         "ReplicationPad1d",
         "ReplicationPad2d",
         "ReplicationPad3d",
         "ZeroPad1d",
         "ZeroPad2d",
         "ZeroPad3d"},
        {"padding"});
    add({"ConstantPad1d", "ConstantPad2d", "ConstantPad3d"}, {"padding", "value"});
    add({"Conv1d", "Conv2d", "Conv3d"},
        {"in_channels",
         "out_channels",
         "kernel_size",
         "stride",
         "padding",
         "dilation",
         "groups",
         "bias",
         "padding_mode",
         "device",
         "dtype"});
    add({"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"},
        {"in_channels",
         "out_channels",
         "kernel_size",
         "stride",
         "padding",
         "output_padding",
         "groups",
         "bias",
         "dilation",
         "padding_mode",
         "device",
         "dtype"});
    add({"CosineEmbeddingLoss", "HingeEmbeddingLoss", "MarginRankingLoss"},
        {"margin", "size_average", "reduce", "reduction"});
    add({"CosineSimilarity"}, {"dim", "eps"});
    add({"CrossEntropyLoss"},
        {"weight", "size_average", "ignore_index", "reduce", "reduction", "label_smoothing"});
    add({"CrossMapLRN2d", "LocalResponseNorm"}, {"size", "alpha", "beta", "k"});
    add({"Embedding"},
        {"num_embeddings",
         "embedding_dim",
         "padding_idx",
         "max_norm",
         "norm_type",
         "scale_grad_by_freq",
         "sparse",
         "_weight",
         "_freeze",
         "device",
         "dtype"});
    add({"EmbeddingBag"},
        {"num_embeddings",
         "embedding_dim",
         "max_norm",
         "norm_type",
         "scale_grad_by_freq",
         "mode",
         "sparse",
         "_weight",
         "include_last_offset",
         "padding_idx",
         "device",
         "dtype"});
    add({"Flatten"}, {"start_dim", "end_dim"});
    add({"Fold"}, {"output_size", "kernel_size", "dilation", "padding", "stride"});
    add({"FractionalMaxPool2d", "FractionalMaxPool3d"},
        {"kernel_size", "output_size", "output_ratio", "return_indices", "_random_samples"});
    add({"GELU"}, {"approximate"});
    add({"GLU", "LogSoftmax", "Softmax", "Softmin"}, {"dim"});
    add({"GRU"},
        {"input_size",
         "hidden_size",
         "num_layers",
         "bias",
         "batch_first",
         "dropout",
         "bidirectional",
         "device",
         "dtype"});
    add({"GRUCell", "LSTMCell"}, {"input_size", "hidden_size", "bias", "device", "dtype"});
    add({"GaussianNLLLoss"}, {"full", "eps", "reduction"});
    add({"GroupNorm"}, {"num_groups", "num_channels", "eps", "affine", "device", "dtype"});
    add({"Hardshrink", "Softshrink"}, {"lambd"});
    add({"Hardsigmoid", "Hardswish", "Mish", "ReLU", "ReLU6", "SELU", "SiLU"}, {"inplace"});
    add({"Hardtanh"}, {"min_val", "max_val", "inplace", "min_value", "max_value"});
    add({"HuberLoss"}, {"reduction", "delta"});
    add({"KLDivLoss"}, {"size_average", "reduce", "reduction", "log_target"});
    add({"L1Loss", "MSELoss", "MultiLabelMarginLoss", "SoftMarginLoss"},
        {"size_average", "reduce", "reduction"});
    add({"LPPool1d", "LPPool2d", "LPPool3d"}, {"norm_type", "kernel_size", "stride", "ceil_mode"});
    add({"LSTM"},
        {"input_size",
         "hidden_size",
         "num_layers",
         "bias",
         "batch_first",
         "dropout",
         "bidirectional",
         "proj_size",
         "device",
         "dtype"});
    add({"LayerNorm"},
        {"normalized_shape", "eps", "elementwise_affine", "bias", "device", "dtype"});
    add({"LazyBatchNorm1d",
         "LazyBatchNorm2d",
         "LazyBatchNorm3d",
         "LazyInstanceNorm1d",
         "LazyInstanceNorm2d",
         "LazyInstanceNorm3d"},
        {"eps", "momentum", "affine", "track_running_stats", "device", "dtype"});
    add({"LazyConv1d", "LazyConv2d", "LazyConv3d"},
        {"out_channels",
         "kernel_size",
         "stride",
         "padding",
         "dilation",
         "groups",
         "bias",
         "padding_mode",
         "device",
         "dtype"});
    add({"LazyConvTranspose1d", "LazyConvTranspose2d", "LazyConvTranspose3d"},
        {"out_channels",
         "kernel_size",
         "stride",
         "padding",
         "output_padding",
         "groups",
         "bias",
         "dilation",
         "padding_mode",
         "device",
         "dtype"});
    add({"LazyLinear"}, {"out_features", "bias", "device", "dtype"});
    add({"LeakyReLU"}, {"negative_slope", "inplace"});
    add({"Linear"}, {"in_features", "out_features", "bias", "device", "dtype"});
    add({"MaxPool1d", "MaxPool2d", "MaxPool3d"},
        {"kernel_size", "stride", "padding", "dilation", "return_indices", "ceil_mode"});
    add({"MaxUnpool1d", "MaxUnpool2d", "MaxUnpool3d"}, {"kernel_size", "stride", "padding"});
    add({"ModuleDict", "ModuleList"}, {"modules"});
    add({"MultiMarginLoss"}, {"p", "margin", "weight", "size_average", "reduce", "reduction"});
    add({"MultiheadAttention"},
        {"embed_dim",
         "num_heads",
         "dropout",
         "bias",
         "add_bias_kv",
         "add_zero_attn",
         "kdim",
         "vdim",
         "batch_first",
         "device",
         "dtype"});
    add({"NLLLoss", "NLLLoss2d"},
        {"weight", "size_average", "ignore_index", "reduce", "reduction"});
    add({"PReLU"}, {"num_parameters", "init", "device", "dtype"});
    add({"PairwiseDistance"}, {"p", "eps", "keepdim"});
    add({"ParameterDict"}, {"parameters"});
    add({"ParameterList"}, {"values"});
    add({"PixelShuffle"}, {"upscale_factor"});
    add({"PixelUnshuffle"}, {"downscale_factor"});
    add({"PoissonNLLLoss"}, {"log_input", "full", "size_average", "eps", "reduce", "reduction"});
    add({"RMSNorm"}, {"normalized_shape", "eps", "elementwise_affine", "device", "dtype"});
    add({"RNN"},
        {"input_size",
         "hidden_size",
         "num_layers",
         "nonlinearity",
         "bias",
         "batch_first",
         "dropout",
         "bidirectional",
         "device",
         "dtype"});
    add({"RNNBase"},
        {"mode",
         "input_size",
         "hidden_size",
         "num_layers",
         "bias",
         "batch_first",
         "dropout",
         "bidirectional",
         "proj_size",
         "device",
         "dtype"});
    add({"RNNCell"}, {"input_size", "hidden_size", "bias", "nonlinearity", "device", "dtype"});
    add({"RNNCellBase"}, {"input_size", "hidden_size", "bias", "num_chunks", "device", "dtype"});
    add({"RReLU"}, {"lower", "upper", "inplace"});
    add({"SmoothL1Loss"}, {"size_average", "reduce", "reduction", "beta"});
    add({"Softplus"}, {"beta", "threshold"});
    add({"SyncBatchNorm"},
        {"num_features",
         "eps",
         "momentum",
         "affine",
         "track_running_stats",
         "process_group",
         "device",
         "dtype"});
    add({"Threshold"}, {"threshold", "value", "inplace"});
    add({"Transformer"},
        {"d_model",
         "nhead",
         "num_encoder_layers",
         "num_decoder_layers",
         "dim_feedforward",
         "dropout",
         "activation",
         "custom_encoder",
         "custom_decoder",
         "layer_norm_eps",
         "batch_first",
         "norm_first",
         "bias",
         "device",
         "dtype"});
    add({"TransformerDecoder"}, {"decoder_layer", "num_layers", "norm"});
    add({"TransformerDecoderLayer", "TransformerEncoderLayer"},
        {"d_model",
         "nhead",
         "dim_feedforward",
         "dropout",
         "activation",
         "layer_norm_eps",
         "batch_first",
         "norm_first",
         "bias",
         "device",
         "dtype"});
    add({"TransformerEncoder"},
        {"encoder_layer", "num_layers", "norm", "enable_nested_tensor", "mask_check"});
    add({"TripletMarginLoss"},
        {"margin", "p", "eps", "swap", "size_average", "reduce", "reduction"});
    add({"TripletMarginWithDistanceLoss"}, {"distance_function", "margin", "swap", "reduction"});
    add({"Unflatten"}, {"dim", "unflattened_size"});
    add({"Unfold"}, {"kernel_size", "dilation", "padding", "stride"});
    add({"Upsample"}, {"size", "scale_factor", "mode", "align_corners", "recompute_scale_factor"});
    add({"UpsamplingBilinear2d", "UpsamplingNearest2d"}, {"size", "scale_factor"});
    return result;
}
} // namespace

std::span<const std::string_view>
constructor_parameters(std::string_view target) {
    constexpr std::string_view prefix = "torch.nn.";
    const std::string_view symbol = module_symbol(target);
    if (!symbol.starts_with(prefix))
        return {};
    static const Signatures names = signatures();
    const auto it = names.find(symbol.substr(prefix.size()));
    if (it == names.end())
        return {};
    return it->second;
}

std::string
quoted_key(std::string_view decoded) {
    std::string label = "\"";
    for (const char c : decoded) {
        if (static_cast<unsigned char>(c) < 32 || c == 127) {
            constexpr std::string_view hex = "0123456789abcdef";
            label += "\\x";
            label += hex[c / 16];
            label += hex[c % 16];
            continue;
        }
        if (c == '"' || c == '\\')
            label += '\\';
        label += c;
    }
    return label + '"';
}

void
normalize_constructor(Attributes& attrs) {
    const auto activation = attrs.find("activation");
    if (activation == attrs.end() || attrs.contains("activation.op"))
        return;
    std::optional<OperatorInfo> operation;
    if (const auto target = find_option(attrs, "activation.target"))
        operation = resolve_operator(*target, OperatorForm::Qualified);
    else if (activation->second.starts_with('"') || activation->second.starts_with('\''))
        operation = resolve_operator(option(attrs, "activation"));
    if (operation)
        attrs.emplace("activation.op", operation->name);
}
} // namespace proofline::semantics
