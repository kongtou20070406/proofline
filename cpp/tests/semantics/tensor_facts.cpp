#include "proofline/semantics/tensor_facts.hpp"

#include <cassert>

namespace {
using namespace proofline::semantics;

TensorFacts
tensor(Shape shape) {
    return {.type = {std::move(shape), "bf16", "cuda"}};
}

TensorFacts
scalar(std::string value) {
    return {.scalar = std::move(value)};
}

TensorFacts
evaluate(std::string op, std::initializer_list<TensorFacts> args, Attributes attrs = {}) {
    return infer_tensor(Term{.op = std::move(op), .attributes = std::move(attrs)}, args);
}
} // namespace

int
main() {
    // Transformer: preserve symbolic leading axes across the projection,
    // tuple decomposition, permutation and independent attention products.
    const auto x = tensor({"B", "S", "512"});
    const auto sizes = evaluate("shape", {x});
    assert(sizes.dimensions == x.type.shape && !sizes.type.shape);
    const auto batch = evaluate("getitem", {sizes}, {{"index", "0"}});
    const auto seq = evaluate("size", {x, scalar("-2")});
    const Member projection{
        .target = "torch.nn.Linear",
        .attributes = {{"in_features", "512"}, {"out_features", "1536"}}
    };
    const auto linear = infer_tensor(Term{.op = "call_module"}, {&x, 1}, &projection);
    assert(linear.flops == "1572864*B*S" && linear.constraints.empty());
    const auto qkv = evaluate("view", {linear, batch, seq, scalar("3"), scalar("8"), scalar("64")});
    assert(qkv.constraints.empty());
    const auto axis_order =
        evaluate("tuple", {scalar("2"), scalar("0"), scalar("3"), scalar("1"), scalar("4")});
    const auto permuted = evaluate("permute", {qkv, axis_order});
    const auto q = evaluate("getitem", {permuted, scalar("0")});
    assert(q.type.shape == Shape({"B", "8", "S", "64"}));
    const auto sdpa = evaluate("scaled_dot_product_attention", {q, q, q});
    assert(sdpa.flops == "2048*B*S*S" && sdpa.type.shape == q.type.shape);
    const auto kv = tensor({"B", "2", "T", "64"});
    const auto gqa = evaluate(
        "scaled_dot_product_attention",
        {q, kv, kv, scalar("True")},
        {{"keywords", "enable_gqa"}}
    );
    assert(gqa.flops == "2048*B*S*T" && gqa.type.shape == q.type.shape && gqa.constraints.empty());
    const auto keyword_gqa = evaluate(
        "scaled_dot_product_attention",
        {kv, scalar("True"), kv, q},
        {{"keywords", "value,enable_gqa,key,query"}}
    );
    assert(keyword_gqa.flops == gqa.flops && keyword_gqa.type == gqa.type);
    const auto transpose = evaluate("transpose", {sdpa, scalar("1"), scalar("2")});
    const auto projected = evaluate("flatten", {transpose, scalar("2")});
    assert(projected.type.shape == x.type.shape);

    const auto addmm = evaluate(
        "addmm",
        {tensor({"4", "8"}), tensor({"S", "8"}), tensor({"M", "4"})},
        {{"keywords", "mat2,input,mat1"}}
    );
    assert(addmm.type.shape == Shape({"M", "8"}) && addmm.flops == "64*M");
    assert(
        addmm.constraints
        == std::vector<std::string>({"broadcastable(S, M)", "broadcast(S, M) == M"})
    );
    const auto baddbmm = evaluate(
        "baddbmm",
        {tensor({"1", "8"}), tensor({"B", "16", "4"}), tensor({"N", "4", "8"})}
    );
    assert(baddbmm.type.shape == Shape({"B", "16", "8"}) && baddbmm.flops == "1024*B");
    assert(baddbmm.constraints == std::vector<std::string>{"B == N"});

    const auto dot = evaluate("matmul", {tensor({"32"}), tensor({"32"})});
    assert(dot.type.shape == Shape{} && dot.flops == "64");
    const auto batched =
        evaluate("matmul", {tensor({"B", "1", "8", "64"}), tensor({"2", "64", "32"})});
    assert(batched.type.shape == Shape({"B", "2", "8", "32"}) && batched.flops == "65536*B");
    const auto conditional = evaluate("matmul", {tensor({"B", "K"}), tensor({"D", "4"})});
    assert(conditional.constraints == std::vector<std::string>{"K == D"});
    const auto empty = evaluate("add", {tensor({"0", "32"}), tensor({"1", "32"})});
    assert(empty.type.shape == Shape({"0", "32"}) && empty.flops == "0");
    const auto keep =
        evaluate("mean", {x, scalar("True"), scalar("-1")}, {{"keywords", "keepdim,dim"}});
    assert(keep.type.shape == Shape({"B", "S", "1"}));
    const auto axes = evaluate("mean", {x}, {{"dim", "(0, -1)"}, {"keepdim", "True"}});
    assert(axes.type.shape == Shape({"1", "S", "1"}));
    const auto sum = evaluate("sum", {x}, {{"dim", "1"}});
    assert(sum.type.shape == Shape({"B", "512"}));
    assert(evaluate("sum", {x}).type.shape == Shape{});
    assert(!evaluate("sum", {x}, {{"trace.input_parents", "[None]"}}).type.shape);
    const auto compare = evaluate("gt", {x, tensor({"1", "512"})});
    assert(
        compare.type.shape == x.type.shape
        && compare.type.dtype == "bool"
        && compare.type.device == "cuda"
    );
    const auto isfinite = evaluate("isfinite", {x});
    assert(isfinite.type == compare.type);
    const auto reshaped = evaluate("reshape", {tensor({"8", "16"})}, {{"shape", "[2, -1]"}});
    assert(reshaped.type.shape == Shape({"2", "64"}));

    const auto image = tensor({"B", "8", "31", "32"});
    const Member deconv{
        .target = "torch.nn.ConvTranspose2d",
        .attributes = {
            {"out_channels", "16"},
            {"kernel_size", "3"},
            {"stride", "2"},
            {"groups", "4"},
            {"padding", "1"},
            {"output_padding", "1"}
        }
    };
    const auto up = infer_tensor(Term{.op = "call_module"}, {&image, 1}, &deconv);
    assert(up.type.shape == Shape({"B", "16", "62", "64"}));
    // 2 * 8 input channels * 31 * 32 * (16 outputs / 4 groups) * 3 * 3.
    assert(up.flops == "571392*B");
    const auto pooled = evaluate(
        "max_pool2d",
        {image, scalar("2"), scalar("3"), scalar("1"), scalar("1"), scalar("True")}
    );
    // A window starting at the first padded cell is not emitted.
    assert(pooled.type.shape == Shape({"B", "8", "11", "11"}));
    const auto reduced = evaluate("adaptive_avg_pool2d", {image, scalar("1")});
    assert(reduced.type.shape == Shape({"B", "8", "1", "1"}));

    const Member conv{
        .target = "torch.nn.Conv2d",
        .attributes = {
            {"in_channels", "8"},
            {"out_channels", "16"},
            {"kernel_size", "3"},
            {"stride", "2"},
            {"padding", "1"},
            {"groups", "2"}
        }
    };
    const auto feature = infer_tensor(Term{.op = "call_module"}, {&image, 1}, &conv);
    assert(feature.type.shape == Shape({"B", "16", "16", "16"}) && feature.flops == "294912*B");
    assert(feature.constraints.empty());

    const auto direct = evaluate(
        "conv2d",
        {image, tensor({"16", "4", "3", "3"})},
        {{"stride", "2"}, {"padding", "1"}, {"groups", "2"}}
    );
    assert(direct.type.shape == feature.type.shape && direct.flops == feature.flops);
    const auto transposed = evaluate(
        "conv_transpose2d",
        {image, tensor({"8", "4", "3", "3"})},
        {{"stride", "2"}, {"padding", "1"}, {"groups", "4"}, {"output_padding", "1"}}
    );
    assert(transposed.type.shape == up.type.shape && transposed.flops == up.flops);
    const auto vector = tensor({"8"});
    assert(evaluate("matmul", {vector, tensor({"8", "17"})}).type.shape == Shape({"17"}));
    assert(evaluate("linear", {vector, tensor({"17", "8"})}).type.shape == Shape({"17"}));
    const auto reversed =
        evaluate("linear", {tensor({"17", "8"}), vector}, {{"keywords", "weight,input"}});
    assert(reversed.type.shape == Shape({"17"}));
    const auto broadcast =
        evaluate("add", {tensor({"2", "8"}), vector}, {{"keywords", "other,input"}});
    assert(broadcast.type.shape == Shape({"2", "8"}));
    const auto ids = evaluate("arange", {scalar("8"), scalar("-3"), scalar("-3")});
    assert(ids.type.shape == Shape({"4"}) && ids.type.dtype == "int64");
    const auto words = evaluate("embedding", {ids, tensor({"10", "7"})});
    assert(words.type.shape == Shape({"4", "7"}) && words.type.dtype == "bf16");
    const auto fields = evaluate("list", {scalar("2"), scalar("3")});
    assert(!evaluate("list", {fields}).dimensions);
    assert(evaluate("cat", {words, words}, {{"dim", "-1"}}).type.shape == Shape({"4", "14"}));
    assert(evaluate("stack", {words, words}, {{"dim", "-1"}}).type.shape == Shape({"4", "7", "2"}));
    const auto tail = evaluate(
        "slice",
        {words},
        {{"dim", "-1"}, {"start", "-3"}, {"end", "9223372036854775807"}}
    );
    assert(tail.type.shape == Shape({"4", "3"}));

    const auto opaque = evaluate("call", {x});
    assert(!opaque.type.shape && opaque.flops.empty());
    const auto branches = evaluate("phi", {scalar("dynamic"), x, feature});
    assert(!branches.type.shape);
    assert(evaluate("phi", {scalar("True"), x, feature}).type == x.type);
    const auto unequal = evaluate("eq", {scalar("2"), scalar("1")});
    const auto choice = evaluate("phi", {unequal, x, feature});
    assert(choice.type == feature.type && choice.flops.empty());
    const Term observed{
        .op = "relu",
        .type = {Shape{"8", "32", "512"}, "fp32", "cpu", "contiguous"}
    };
    const auto matched = infer_tensor(observed, {&x, 1});
    assert(matched.type == observed.type);
    assert((matched.constraints == std::vector<std::string>{"8 == B", "32 == S"}));
}
