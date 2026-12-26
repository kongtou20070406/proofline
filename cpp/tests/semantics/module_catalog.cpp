#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/python/catalog.hpp"

#include <cassert>

namespace {
using namespace proofline::semantics;

void
symbols() {
    // The parser, a saved image and a call target all identify the same op.
    for (const std::string_view path :
         {"torch.nn.Linear", "torch.nn.modules.Linear", "torch.nn.modules.linear.Linear"}) {
        assert(module_symbol(path) == "torch.nn.Linear");
        assert(python::canonical_symbol(path) == module_symbol(path));
        assert(module_op(path) == "linear");
        assert(module_op(std::string(path) + ".forward") == "linear");
    }
    assert(module_op("torch.nn.modules.activation.Hardswish") == "hardswish");
    assert(module_op("torch.nn.TransformerEncoderLayer") == "transformer_encoder_layer");
    assert(module_op("torch.nn.modules.loss.CrossEntropyLoss.forward") == "cross_entropy");
    assert(module_op("custom.Linear").empty());
    assert(module_op("torch.nn.modules.custom.Linear").empty());
    assert(module_op("torch.nn.quantized.Linear").empty());
    assert(module_op("torch.nn.LazyLinear") != "linear");
    const auto conv = convolution_kind(module_op("torch.nn.ConvTranspose3d"));
    assert(conv && conv->transposed && conv->rank == 3 && !conv->lazy);
    const auto lazy = convolution_kind(module_op("torch.nn.LazyConvTranspose3d"));
    assert(lazy && lazy->lazy && lazy->rank == conv->rank);
    assert(batch_norm_rank("torch.nn.modules.batchnorm.BatchNorm3d") == conv->rank);
    assert(!batch_norm_rank("torch.nn.SyncBatchNorm"));
    const auto pool = pooling_kind(module_op("torch.nn.AdaptiveMaxPool2d"));
    assert(pool && pool->rank == 2 && pool->maximum && pool->adaptive);
    assert(!pooling_kind("max_unpool1d"));
    assert(eval_identity(module_op("torch.nn.Identity")));
    assert(eval_identity(module_op("torch.nn.FeatureAlphaDropout")));
    assert(eval_identity(module_op("torch.nn.Dropout2d")));
    assert(!eval_identity(module_op("torch.nn.Flatten")));
    assert(!eval_identity("custom_dropout"));
}

void
placement() {
    Member layer{
        .target = "torch.nn.Linear",
        .attributes = {{"device", "x.device"}, {"dtype", "precision if half else None"}}
    };
    const ValueType unknown = *module_state(layer, "weight");
    assert(unknown.device.empty() && unknown.dtype.empty());
    layer.attributes = {{"device", "device"}, {"dtype", "fp32_override"}};
    assert(module_state(layer, "weight")->dtype.empty());
    assert(module_state(layer, "weight")->device.empty());
    layer.attributes = {{"device", "'next_device:2'"}, {"dtype", "'float8_future'"}};
    const ValueType future = *module_state(layer, "weight");
    assert(future.device == "next_device:2" && future.dtype == "float8_future");
    layer.attributes = {
        {"device", "selected('cuda')"},
        {"device.target", "cuda"},
        {"dtype", "half_type"},
        {"dtype.target", "torch.float16"}
    };
    const ValueType declared = *module_state(layer, "weight");
    assert(declared.device == "cuda" && declared.dtype == "fp16");
    layer.type = {.dtype = "torch.float32", .device = "cpu"};
    const ValueType actual = *module_state(layer, "weight");
    assert(actual.device == "cpu" && actual.dtype == "fp32");
}

void
state() {
    Member layer{
        .target = "torch.nn.Linear",
        .attributes = {
            {"in_features", "D"},
            {"out_features", "3*D"},
            {"device", "'cuda:1'"},
            {"dtype", "torch.float16"}
        }
    };
    assert(module_state(layer, "weight") == ValueType({Shape{"3*D", "D"}, "fp16", "cuda:1"}));
    assert(module_state(layer, "bias")->shape == Shape({"3*D"}));
    layer.attributes["bias"] = "use_bias";
    assert(!state_present(layer, "bias").has_value());
    assert(state_present(layer, "weight") == true);
    layer.attributes["bias"] = "False";
    assert(!module_state(layer, "bias"));
    assert(!module_state(layer, "running_mean"));

    layer = {
        .target = "torch.nn.modules.conv.ConvTranspose2d",
        .attributes = {
            {"in_channels", "16"},
            {"out_channels", "28"},
            {"groups", "4"},
            {"kernel_size", "(3, 5)"}
        }
    };
    assert(module_state(layer, "weight")->shape == Shape({"16", "7", "3", "5"}));
    assert(module_state(layer, "bias")->shape == Shape({"28"}));
    layer.target = "torch.nn.Conv2d";
    layer.attributes["kernel_size"] = "3";
    assert(module_state(layer, "weight")->shape == Shape({"28", "4", "3", "3"}));

    layer = {
        .target = "torch.nn.LayerNorm",
        .attributes = {{"normalized_shape", "[D, 2 * 4]"}, {"bias", "False"}}
    };
    assert(module_state(layer, "weight")->shape == Shape({"D", "8"}));
    assert(!module_state(layer, "bias"));
    layer.attributes["elementwise_affine"] = "False";
    assert(!module_state(layer, "weight"));
    layer = {.target = "torch.nn.RMSNorm", .attributes = {{"normalized_shape", "D"}}};
    assert(module_state(layer, "weight")->shape == Shape({"D"}));
    assert(!module_state(layer, "bias"));

    layer = {
        .target = "torch.nn.BatchNorm2d",
        .attributes = {{"num_features", "12"}, {"affine", "False"}}
    };
    assert(!module_state(layer, "weight"));
    assert(state_kind(layer, "running_mean") == StateKind::Buffer);
    assert(module_state(layer, "running_var")->shape == Shape({"12"}));
    assert(module_state(layer, "num_batches_tracked")->dtype == "int64");
    assert(module_state(layer, "num_batches_tracked")->shape == Shape{});
    assert(module_effect(layer, false) == Effect::Pure);
    assert(module_effect(layer, true) == Effect::State);
    assert(writes_state(module_op(layer.target), "running_mean", true));
    assert(writes_state(module_op(layer.target), "num_batches_tracked", true));
    assert(!writes_state(module_op(layer.target), "weight", true));
    assert(!writes_state(module_op(layer.target), "running_mean", false));
    layer.target = "torch.nn.InstanceNorm2d";
    assert(!module_state(layer, "running_mean"));
    assert(module_effect(layer, true) == Effect::Pure);

    layer = {
        .target = "torch.nn.Embedding",
        .attributes = {{"num_embeddings", "V"}, {"embedding_dim", "D"}, {"max_norm", "2."}}
    };
    assert(module_state(layer, "weight")->shape == Shape({"V", "D"}));
    assert(module_input(layer) == ModuleInput::Read);
    assert(module_effect(layer, false) == Effect::State);
    assert(writes_state(module_op(layer.target), "weight", false));
    assert(!writes_state(module_op(layer.target), "bias", false));
    layer = {.target = "torch.nn.MultiheadAttention", .attributes = {{"embed_dim", "32"}}};
    assert(module_state(layer, "in_proj_weight")->shape == Shape({"96", "32"}));
    assert(!module_state(layer, "q_proj_weight"));
    layer.attributes["vdim"] = "16";
    assert(!module_state(layer, "in_proj_weight"));
    assert(module_state(layer, "q_proj_weight")->shape == Shape({"32", "32"}));
    assert(module_state(layer, "v_proj_weight")->shape == Shape({"32", "16"}));
    assert(module_state(layer, "out_proj.weight")->shape == Shape({"32", "32"}));
    layer.attributes["bias"] = "False";
    assert(!module_state(layer, "out_proj.bias"));
    assert(!module_state(layer, "in_proj_bias"));
    layer.attributes["vdim"] = "";
    assert(!state_present(layer, "in_proj_weight").has_value());
    assert(!module_state(layer, "v_proj_weight")->shape);
    layer = {
        .target = "torch.nn.LSTMCell",
        .attributes = {{"input_size", "16"}, {"hidden_size", "32"}}
    };
    assert(module_state(layer, "weight_ih")->shape == Shape({"128", "16"}));
    assert(module_state(layer, "weight_hh")->shape == Shape({"128", "32"}));
    layer = {.target = "torch.nn.BCEWithLogitsLoss", .attributes = {{"pos_weight", "weights"}}};
    assert(!module_state(layer, "weight"));
    assert(!state_present(layer, "pos_weight").has_value());
    assert(state_kind(layer, "pos_weight") == StateKind::Buffer);
    layer.attributes["pos_weight"] = "None";
    assert(!module_state(layer, "pos_weight"));
}

void
input_flow() {
    Member dropout{.target = "torch.nn.Dropout", .attributes = {{"inplace", "True"}}};
    assert(module_input(dropout) == ModuleInput::Alias);
    assert(module_input(dropout, true) == ModuleInput::Write);
    assert(module_effect(dropout, true) == Effect::Write);
    assert(module_effect(Member{.target = "torch.nn.Dropout"}, true) == Effect::Random);
    dropout.attributes["p"] = "0.0";
    assert(module_input(dropout, true) == ModuleInput::Alias);
    dropout.attributes["p"] = "p";
    assert(module_input(dropout, true) == ModuleInput::Unknown);

    // A view forwards the borrow. A new allocation absorbs later writes.
    Program program;
    Model& owner = program.models.emplace_back();
    owner.symbol = "Block";
    owner.members = {
        {.name = "seq", .target = "torch.nn.Sequential", .attributes = {{"length", "2"}}},
        {.name = "seq[0]", .target = "torch.nn.Sequential", .attributes = {{"length", "2"}}},
        {.name = "seq[0][0]", .target = "torch.nn.Flatten"},
        {.name = "seq[0][1]", .target = "torch.nn.ReLU", .attributes = {{"inplace", "mutate"}}},
        {.name = "seq[1]", .target = "torch.nn.ReLU", .attributes = {{"inplace", "True"}}},
        {.name = "aliases", .target = "torch.nn.Sequential", .attributes = {{"length", "count"}}},
        {.name = "aliases[*]", .target = "torch.nn.Linear"}
    };
    const Modules modules(program);
    const Member& seq = owner.members.front();
    assert(module_input(modules, owner.symbol, seq) == ModuleInput::Unknown);
    FunctionFacts caller{.bindings = {{"mutate", "True"}, {"count", "4"}}};
    assert(module_input(modules, owner.symbol, seq, false, &caller) == ModuleInput::Write);
    caller.bindings["mutate"] = "False";
    assert(module_input(modules, owner.symbol, seq, false, &caller) == ModuleInput::Read);
    const Member& repeated = owner.members[5];
    assert(module_input(modules, owner.symbol, repeated) == ModuleInput::Alias);
    assert(module_input(modules, owner.symbol, repeated, false, &caller) == ModuleInput::Read);
    caller.bindings["count"] = "0";
    assert(module_input(modules, owner.symbol, repeated, true, &caller) == ModuleInput::Alias);
}
} // namespace

int
main() {
    symbols();
    placement();
    state();
    input_flow();
}
