#include "../../src/transformation/graph_fusion_kernels.hpp"

#include <cassert>

namespace {
using namespace proofline;
namespace fusion = transformation::graph_fusion;
using kernels::KernelFamily;
using kernels::Op;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;

Term
term(Id id, std::string op, Ids inputs = {}, semantics::Attributes attrs = {}) {
    Term result;
    result.id = id;
    result.op = std::move(op);
    result.inputs = std::move(inputs);
    result.attributes = std::move(attrs);
    return result;
}

std::optional<fusion::Kernel>
lower(const std::vector<Term>& graph, const Ids& members) {
    fusion::Terms table;
    for (const Term& instruction : graph)
        table.emplace(instruction.id, &instruction);
    return fusion::lower(table, members.back(), members);
}

void
activations() {
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "constant", {}, {{"kind", "str"}, {"value", "'tanh'"}}),
        term(3, "gelu", {2, 1}, {{"keywords", "approximate,input"}})
    };
    const auto gelu = [&]() {
        const auto result = lower(ops, {3});
        assert(result && result->inputs == Ids{1});
        assert(result->program.program.size() == 1);
        return result->program.program.front().op;
    };
    assert(gelu() == Op::GeluTanh);
    ops.back() = term(3, "gelu", {1}, {{"approximate", "tanh"}});
    assert(gelu() == Op::GeluTanh);
    ops.back().attributes = {{"trace.input_parents", "[1]"}, {"trace.approximate", "tanh"}};
    assert(gelu() == Op::GeluTanh);
    ops.back().attributes.clear();
    assert(gelu() == Op::Gelu);
    ops.back().attributes.emplace("approximate", "custom");
    assert(!lower(ops, {3}));
    ops.back() = term(3, "gelu", {1, 2});
    ops[1] = term(2, "argument");
    assert(!lower(ops, {3}));
}

void
products() {
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "parameter"),
        term(3, "parameter"),
        term(4, "view", {2}, {{"name", "T"}}),
        term(5, "addmm", {4, 3, 1}, {{"keywords", "mat2,input,mat1"}}),
        term(6, "relu", {5})
    };
    const auto product = lower(ops, {5, 6});
    assert(product && product->inputs == Ids({1, 2, 3}));
    assert(product->program.transpose_b && product->program.bias && product->rank == 2);
    ops[4].attributes.emplace("alpha", "0.5");
    assert(!lower(ops, {5, 6}));
    ops.front().type.shape = {"512"};
    ops[4] = term(5, "linear", {1, 4});
    const auto vector = lower(ops, {5, 6});
    assert(vector && vector->inputs == Ids({1, 2}));
    assert(!vector->program.transpose_b && !vector->program.bias && !vector->rank);
    ops[4] = term(5, "matmul", {1, 2}, {{"overload", "mm"}});
    assert(!lower(ops, {5, 6}));
}

void
rectangular_products() {
    // Same logical weight, two physical orientations. The prepared
    // snapshot still reads the original [N,K] type from the shared graph.
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "parameter"),
        term(3, "linear", {1, 2}),
        term(4, "gelu", {3}, {{"approximate", "tanh"}})
    };
    ops[0].type.shape = {"4", "128", "128"};
    ops[1].type.shape = {"512", "128"};
    auto product = lower(ops, {3, 4});
    assert(product);
    fusion::Terms table;
    for (const Term& instruction : ops)
        table.emplace(instruction.id, &instruction);
    const fusion::Options options{};
    fusion::schedule_product(*product, table, options);
    const auto& program = product->program;
    const auto& matrix = program.matrix;
    assert(matrix.depth == 16 && matrix.columns == 64);
    product->prepared_weight = 2;
    product->program.transpose_b = false;
    fusion::schedule_product(*product, table, options);
    assert(matrix.depth == 32 && matrix.columns == 64);
    const kernels::LaunchShape shape{4, 128, 128};
    const auto guard = kernels::plan_kernel(program, options.backend, "fp32", "numerical", shape);
    assert(guard.supported && guard.block == 32 && guard.warps == 4);
    const std::string source = kernels::emit_tiled_gemm(program, "panel");
    assert(source.contains("triton.cdiv(n, 64)"));
    assert(source.contains("tl.cdiv(k, 32)"));
    assert(source.contains("tl.full((BLOCK, 64)"));
    // The logical N axis now narrows; the prepared product must read
    // N from the source shape rather than the physical buffer's order.
    ops[1].type.shape = {"13", "128"};
    fusion::schedule_product(*product, table, options);
    assert(matrix.columns == 16 && matrix.depth == 32);
    table.erase(2);
    fusion::schedule_product(*product, table, options);
    assert(!matrix.buckets.empty());
}

void
normalizations() {
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "argument"),
        term(3, "parameter"),
        term(4, "parameter"),
        term(5, "constant", {}, {{"kind", "int"}, {"value", "3"}}),
        term(6, "constant", {}, {{"kind", "int"}, {"value", "0x101"}, {"decoded", "257"}}),
        term(7, "tuple", {5, 6}),
        term(8, "member"),
        term(9, "add", {1, 2}),
        term(10, "layer_norm", {9, 7, 4, 8, 3}, {{"keywords", "bias,eps,weight"}})
    };
    ops[0].type.shape = {"B", "3", "257"};
    ops[8].type = ops[0].type;
    const auto live = lower(ops, {9, 10});
    assert(live && live->inputs == Ids({1, 2, 3, 4}) && live->width == 771);
    assert(live->program.family == KernelFamily::LayerNorm && live->live_epsilon == 8);
    assert(live->program.weighted() && live->program.shifted() && !live->program.epsilon);
    ops.back() =
        term(10, "layer_norm", {9, 4}, {{"normalized_shape", "[3, 257]"}, {"keywords", "bias"}});
    const auto shifted = lower(ops, {9, 10});
    assert(shifted && shifted->inputs == Ids({1, 2, 4}) && shifted->width == 771);
    assert(!shifted->program.weighted() && shifted->program.shifted());
    assert(shifted->program.epsilon == 1e-5);
    ops.back() = term(10, "rms_norm", {9, 3}, {{"normalized_shape", "(3, 257)"}});
    const auto scaled = lower(ops, {9, 10});
    assert(scaled && scaled->program.weighted() && !scaled->program.shifted());
    assert(scaled->program.epsilon == std::numeric_limits<float>::epsilon());
    ops.back().attributes["normalized_shape"] = "771";
    assert(!lower(ops, {9, 10}));
    ops.back().attributes = {{"normalized_shape", "hidden"}, {"normalized_rank", "1"}};
    const auto symbolic = lower(ops, {9, 10});
    assert(symbolic && !symbolic->width && symbolic->program.weighted());
    ops.back().attributes = {{"normalized_shape", "[rows, 257]"}, {"normalized_rank", "2"}};
    const auto partial = lower(ops, {9, 10});
    assert(partial && partial->program.normalized_shape == std::vector<std::size_t>({3, 257}));
}

void
row_domains() {
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "argument"),
        term(3, "add", {1, 2}),
        term(4, "shape", {2}),
        term(5, "constant", {}, {{"kind", "int"}, {"value", "2"}}),
        term(6, "neg", {5}),
        term(7, "slice", {6}, {{"lower", "0"}}),
        term(8, "getitem", {4, 7}),
        term(9, "layer_norm", {3, 8})
    };
    ops[0].type.shape = {"1", "3", "7"};
    ops[1].type.shape = {"B", "3", "7"};
    ops[2].type = ops[1].type;
    const auto full = lower(ops, {3, 9});
    assert(full && full->inputs == Ids({2, 1}) && full->width == 21);
    // The size comes from operand 2. A standalone cut of 9 has no such
    // external port. It cannot infer the expression from an example shape.
    assert(!lower(ops, {9}));
    ops[3].inputs = {3};
    const auto direct = lower(ops, {9});
    assert(direct && direct->width == 21);
    ops[8] = term(9, "softmax", {3, 5});
    const auto positive = lower(ops, {3, 9});
    assert(positive && positive->rank == 3);
    ops[8].attributes["dtype"] = "float64";
    assert(!lower(ops, {3, 9}));
}

void
canonical_operands() {
    std::vector<Term> ops{
        term(1, "argument"),
        term(2, "argument"),
        term(3, "gt", {1, 2}),
        term(4, "where", {1, 3, 2})
    };
    ops.back().receiver = "x";
    const auto method = lower(ops, {3, 4});
    ops.back() = term(4, "where", {3, 1, 2});
    const auto function = lower(ops, {3, 4});
    assert(method && function && method->inputs == function->inputs);
    assert(method->program.program.back().inputs == function->program.program.back().inputs);
}
} // namespace

int
main() {
    activations();
    products();
    rectangular_products();
    normalizations();
    row_domains();
    canonical_operands();
}
