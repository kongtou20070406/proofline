#include "proofline/semantics/catalog.hpp"

#include <initializer_list>
#include <map>
#include <string>

namespace proofline::semantics {
namespace {
using Names = std::initializer_list<std::string_view>;
using Exports = std::map<std::string, std::string, std::less<>>;

// The published base type and its definition site denote the same class.
// Group by definition module so every type has one authoring site. Keep
// quantized and intrinsic variants distinct from their floating equivalents.
// Reference: https://github.com/pytorch/pytorch/tree/v2.11.0/torch/nn
Exports
build_catalog() {
    Exports types;
    const auto publish =
        [&](const std::string& package, const std::string& definition, Names names) {
            for (const std::string_view name : names) {
                const std::string suffix = "." + std::string(name);
                const std::string identity = package + suffix;
                types.emplace(identity, identity);
                types.emplace(definition + suffix, identity);
                if (definition.starts_with(package + ".modules.")) {
                    types.emplace(package + ".modules" + suffix, identity);
                }
            }
        };
    const auto nn = [&](const std::string& group, Names names) {
        publish("torch.nn", "torch.nn.modules." + group, names);
    };
    nn("module", {"Module"});
    nn("container",
       {"Container", "ModuleDict", "ModuleList", "ParameterDict", "ParameterList", "Sequential"});
    nn("linear", {"Bilinear", "Identity", "LazyLinear", "Linear"});
    nn("conv",
       {"Conv1d",
        "Conv2d",
        "Conv3d",
        "ConvTranspose1d",
        "ConvTranspose2d",
        "ConvTranspose3d",
        "LazyConv1d",
        "LazyConv2d",
        "LazyConv3d",
        "LazyConvTranspose1d",
        "LazyConvTranspose2d",
        "LazyConvTranspose3d"});
    nn("activation",
       {"CELU",
        "ELU",
        "GELU",
        "GLU",
        "Hardshrink",
        "Hardsigmoid",
        "Hardswish",
        "Hardtanh",
        "LeakyReLU",
        "LogSigmoid",
        "LogSoftmax",
        "Mish",
        "MultiheadAttention",
        "PReLU",
        "RReLU",
        "ReLU",
        "ReLU6",
        "SELU",
        "SiLU",
        "Sigmoid",
        "Softmax",
        "Softmax2d",
        "Softmin",
        "Softplus",
        "Softshrink",
        "Softsign",
        "Tanh",
        "Tanhshrink",
        "Threshold"});
    nn("adaptive", {"AdaptiveLogSoftmaxWithLoss"});
    nn("batchnorm",
       {"BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "LazyBatchNorm1d",
        "LazyBatchNorm2d",
        "LazyBatchNorm3d",
        "SyncBatchNorm"});
    nn("channelshuffle", {"ChannelShuffle"});
    nn("distance", {"CosineSimilarity", "PairwiseDistance"});
    nn("dropout",
       {"AlphaDropout", "Dropout", "Dropout1d", "Dropout2d", "Dropout3d", "FeatureAlphaDropout"});
    nn("flatten", {"Flatten", "Unflatten"});
    nn("fold", {"Fold", "Unfold"});
    nn("instancenorm",
       {"InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
        "LazyInstanceNorm1d",
        "LazyInstanceNorm2d",
        "LazyInstanceNorm3d"});
    nn("loss",
       {"BCELoss",
        "BCEWithLogitsLoss",
        "CTCLoss",
        "CosineEmbeddingLoss",
        "CrossEntropyLoss",
        "GaussianNLLLoss",
        "HingeEmbeddingLoss",
        "HuberLoss",
        "KLDivLoss",
        "L1Loss",
        "MSELoss",
        "MarginRankingLoss",
        "MultiLabelMarginLoss",
        "MultiLabelSoftMarginLoss",
        "MultiMarginLoss",
        "NLLLoss",
        "NLLLoss2d",
        "PoissonNLLLoss",
        "SmoothL1Loss",
        "SoftMarginLoss",
        "TripletMarginLoss",
        "TripletMarginWithDistanceLoss"});
    nn("normalization",
       {"CrossMapLRN2d", "GroupNorm", "LayerNorm", "LocalResponseNorm", "RMSNorm"});
    nn("padding",
       {"CircularPad1d",
        "CircularPad2d",
        "CircularPad3d",
        "ConstantPad1d",
        "ConstantPad2d",
        "ConstantPad3d",
        "ReflectionPad1d",
        "ReflectionPad2d",
        "ReflectionPad3d",
        "ReplicationPad1d",
        "ReplicationPad2d",
        "ReplicationPad3d",
        "ZeroPad1d",
        "ZeroPad2d",
        "ZeroPad3d"});
    nn("pixelshuffle", {"PixelShuffle", "PixelUnshuffle"});
    nn("pooling",
       {"AdaptiveAvgPool1d",
        "AdaptiveAvgPool2d",
        "AdaptiveAvgPool3d",
        "AdaptiveMaxPool1d",
        "AdaptiveMaxPool2d",
        "AdaptiveMaxPool3d",
        "AvgPool1d",
        "AvgPool2d",
        "AvgPool3d",
        "FractionalMaxPool2d",
        "FractionalMaxPool3d",
        "LPPool1d",
        "LPPool2d",
        "LPPool3d",
        "MaxPool1d",
        "MaxPool2d",
        "MaxPool3d",
        "MaxUnpool1d",
        "MaxUnpool2d",
        "MaxUnpool3d"});
    nn("rnn", {"GRU", "GRUCell", "LSTM", "LSTMCell", "RNN", "RNNBase", "RNNCell", "RNNCellBase"});
    nn("sparse", {"Embedding", "EmbeddingBag"});
    nn("transformer",
       {"Transformer",
        "TransformerDecoder",
        "TransformerDecoderLayer",
        "TransformerEncoder",
        "TransformerEncoderLayer"});
    nn("upsampling", {"Upsample", "UpsamplingBilinear2d", "UpsamplingNearest2d"});

    // Several public extension examples subclass these internal types directly.
    const auto internal = [&](const std::string& group, Names names) {
        const std::string path = "torch.nn.modules." + group;
        publish(path, path, names);
    };
    internal("batchnorm", {"_NormBase", "_BatchNorm", "_LazyNormBase"});
    internal("conv", {"_ConvNd", "_ConvTransposeNd", "_ConvTransposeMixin"});
    internal("dropout", {"_DropoutNd"});
    internal("instancenorm", {"_InstanceNorm"});
    internal("linear", {"NonDynamicallyQuantizableLinear"});
    internal("loss", {"_Loss", "_WeightedLoss"});
    internal(
        "padding",
        {"_CircularPadNd", "_ConstantPadNd", "_ReflectionPadNd", "_ReplicationPadNd"}
    );
    internal(
        "pooling",
        {"_MaxPoolNd",
         "_MaxUnpoolNd",
         "_AvgPoolNd",
         "_LPPoolNd",
         "_AdaptiveMaxPoolNd",
         "_AdaptiveAvgPoolNd"}
    );

    publish("torch.nn", "torch.nn.parallel.data_parallel", {"DataParallel"});
    types.emplace("torch.nn.parallel.DataParallel", "torch.nn.DataParallel");
    publish("torch.nn.parallel", "torch.nn.parallel.distributed", {"DistributedDataParallel"});
    types.emplace(
        "torch.nn.parallel.DistributedDataParallelCPU",
        "torch.nn.parallel.DistributedDataParallelCPU"
    );
    publish(
        "torch.distributed.fsdp",
        "torch.distributed.fsdp.fully_sharded_data_parallel",
        {"FullyShardedDataParallel"}
    );
    publish("torch.jit", "torch.jit._script", {"ScriptModule", "RecursiveScriptModule"});
    publish(
        "torch.jit",
        "torch.jit._trace",
        {"ONNXTracedModule", "TopLevelTracedModule", "TracedModule"}
    );
    publish("torch.fx", "torch.fx.graph_module", {"GraphModule"});

    const auto ao = [&](const std::string& family, const std::string& group, Names names) {
        const std::string path = "torch.ao.nn." + family;
        publish(path, path + ".modules" + (group.empty() ? "" : "." + group), names);
    };
    ao("quantized", "", {"DeQuantize", "Quantize"});
    ao("quantized", "batchnorm", {"BatchNorm2d", "BatchNorm3d"});
    ao("quantized",
       "activation",
       {"ELU",
        "Hardswish",
        "LeakyReLU",
        "MultiheadAttention",
        "ReLU6",
        "Sigmoid",
        "Softmax",
        "PReLU"});
    ao("quantized",
       "normalization",
       {"GroupNorm", "InstanceNorm1d", "InstanceNorm2d", "InstanceNorm3d", "LayerNorm"});
    ao("quantized", "rnn", {"LSTM"});
    ao("quantized", "dropout", {"Dropout"});
    ao("quantized", "functional_modules", {"FloatFunctional", "FXFloatFunctional", "QFunctional"});
    types.emplace("torch.ao.nn.quantized.MaxPool2d", "torch.nn.MaxPool2d");
    for (const std::string_view family :
         {"quantized", "quantized.dynamic", "quantized.reference", "qat"}) {
        ao(std::string(family), "linear", {"Linear"});
        ao(std::string(family), "conv", {"Conv1d", "Conv2d", "Conv3d"});
        if (family != "qat")
            ao(std::string(family),
               "conv",
               {"ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"});
    }
    for (const std::string_view family : {"quantized.dynamic", "quantized.reference"})
        ao(std::string(family), "rnn", {"LSTM", "GRU", "LSTMCell", "RNNCell", "GRUCell"});
    ao("quantized", "embedding_ops", {"Embedding", "EmbeddingBag"});
    ao("qat", "embedding_ops", {"Embedding", "EmbeddingBag"});
    ao("quantized.reference", "sparse", {"Embedding", "EmbeddingBag"});
    ao("quantizable", "activation", {"MultiheadAttention"});
    ao("quantizable", "rnn", {"LSTM", "LSTMCell"});
    ao("intrinsic",
       "fused",
       {"BNReLU2d",
        "BNReLU3d",
        "ConvBn1d",
        "ConvBn2d",
        "ConvBn3d",
        "ConvBnReLU1d",
        "ConvBnReLU2d",
        "ConvBnReLU3d",
        "ConvReLU1d",
        "ConvReLU2d",
        "ConvReLU3d",
        "LinearBn1d",
        "LinearReLU",
        "LinearLeakyReLU",
        "LinearTanh",
        "ConvAdd2d",
        "ConvAddReLU2d",
        "_FusedModule"});
    ao("intrinsic.qat", "linear_relu", {"LinearReLU"});
    ao("intrinsic.qat", "linear_fused", {"LinearBn1d"});
    ao("intrinsic.qat",
       "conv_fused",
       {"ConvReLU1d",
        "ConvReLU2d",
        "ConvReLU3d",
        "ConvBn1d",
        "ConvBn2d",
        "ConvBn3d",
        "ConvBnReLU1d",
        "ConvBnReLU2d",
        "ConvBnReLU3d"});
    ao("intrinsic.quantized", "linear_relu", {"LinearReLU", "LinearLeakyReLU", "LinearTanh"});
    ao("intrinsic.quantized", "conv_relu", {"ConvReLU1d", "ConvReLU2d", "ConvReLU3d"});
    ao("intrinsic.quantized", "bn_relu", {"BNReLU2d", "BNReLU3d"});
    ao("intrinsic.quantized", "conv_add", {"ConvAdd2d", "ConvAddReLU2d"});
    ao("intrinsic.quantized.dynamic", "linear_relu", {"LinearReLU"});
    publish(
        "torch.ao.quantization",
        "torch.ao.quantization.stubs",
        {"QuantStub", "DeQuantStub", "QuantWrapper"}
    );
    publish(
        "torch.ao.quantization",
        "torch.ao.quantization.fake_quantize",
        {"FakeQuantizeBase",
         "FakeQuantize",
         "FixedQParamsFakeQuantize",
         "FusedMovingAvgObsFakeQuantize"}
    );
    publish(
        "torch.ao.quantization",
        "torch.ao.quantization.observer",
        {"FixedQParamsObserver",
         "HistogramObserver",
         "MinMaxObserver",
         "MovingAverageMinMaxObserver",
         "MovingAveragePerChannelMinMaxObserver",
         "NoopObserver",
         "ObserverBase",
         "PerChannelMinMaxObserver",
         "PlaceholderObserver",
         "RecordingObserver",
         "ReuseInputObserver",
         "UniformQuantizationObserverBase",
         "AffineQuantizedObserverBase"}
    );
    return types;
}

} // namespace

std::string_view
module_symbol(std::string_view qualified) {
    if (!qualified.starts_with("torch."))
        return {};
    static const Exports types = build_catalog();
    const auto it = types.find(qualified);
    if (it != types.end())
        return it->second;
    // torch.ao.nn and torch.ao.quantization supersede these legacy paths.
    if (qualified.starts_with("torch.nn.") || qualified.starts_with("torch.quantization.")) {
        const auto legacy = types.find("torch.ao." + std::string(qualified.substr(6)));
        if (legacy != types.end())
            return legacy->second;
    }
    return {};
}
} // namespace proofline::semantics
