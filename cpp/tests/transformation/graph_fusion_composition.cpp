#include "../../src/transformation/graph_fusion_composition.hpp"
#include "../../src/transformation/invocation_price.hpp"
#include "../../src/transformation/projection_cost.hpp"

#include <array>
#include <cassert>
#include <cmath>

namespace {

using namespace proofline;
namespace fusion = transformation::graph_fusion;
namespace machine = transformation::machine;
using semantics::Id;
using semantics::Term;

Term
op(Id id, std::string name, std::vector<Id> inputs, semantics::Shape shape) {
    Term result;
    result.id = id;
    result.op = std::move(name);
    result.inputs = std::move(inputs);
    result.type = {std::move(shape), "fp32", {}, {}};
    return result;
}

void
projection_charges() {
    const auto vector = machine::projection_matrix({semantics::Shape{"768"}});
    assert(vector && vector->rows == 1 && vector->cols == 768);
    assert(!machine::contraction_matrix({semantics::Shape{"768"}}));
    const auto batched = machine::contraction_matrix({semantics::Shape{"2", "8", "96", "32"}});
    assert(batched && batched->batch == 16 && batched->rows == 96 && batched->cols == 32);
    const auto& half = machine::nominal("bf16");
    const std::array<std::size_t, 3> widths{28, 12, 8};
    const auto standalone = machine::price_projections(half, 30, 20, widths, true);
    assert(standalone && standalone->activation_bytes == 30 * 48 * 2);
    assert(standalone->baseline.launches == 3 && standalone->packed.launches == 1);
    assert(standalone->baseline.work == 2 * 30 * 20 * 48);
    assert(standalone->packed.work == standalone->baseline.work);
    assert(standalone->packed.retained_bytes == 21 * 48 * 2);
    assert(standalone->packed.peak_bytes == standalone->packed.retained_bytes);
    assert(standalone->baseline.peak_bytes == 0.);
    assert(standalone->packed.us == 0. && standalone->packed.setup_us == 0.);
    const auto cat = machine::price_projections(half, 30, 20, widths, false, {}, true);
    assert(cat && cat->baseline.peak_bytes == standalone->activation_bytes);
    assert(cat->baseline.launches == 4 && cat->packed.launches == 1);
    assert(cat->packed.retained_bytes == 20 * 48 * 2);
    const std::array<std::size_t, 2> copies{1, 2};
    const auto split = machine::price_projections(half, 30, 20, widths, false, copies);
    assert(split && split->packed.launches == 3);
    assert(split->packed.peak_bytes == split->packed.retained_bytes + 30 * (12 + 8) * 2);

    // Both operand roles and the leading activation shape belong to the
    // mathematical projection, independent of call-site operand order.
    const Term bias = op(0, "argument", {}, {"11"});
    const Term lhs = op(1, "argument", {}, {"7", "5"});
    const Term rhs = op(2, "argument", {}, {"5", "11"});
    Term product = op(3, "addmm", {2, 0, 1}, {"7", "11"});
    product.attributes["keywords"] = "mat2,input,mat1";
    const fusion::Terms terms{{0, &bias}, {1, &lhs}, {2, &rhs}, {3, &product}};
    const auto quote = fusion::Pricing(terms, {}).original({&product.id, 1});
    assert(quote && quote->work == 2 * 7 * 5 * 11);
}

void
external_capture() {
    const Term local = op(0, "argument", {}, {"4", "16"});
    const Term add = op(1, "add", {0, 9}, {"4", "16"});
    const Term out = op(2, "relu", {1}, {"4", "16"});
    const fusion::Terms terms{{0, &local}, {1, &add}, {2, &out}};
    const std::array<Id, 2> members{1, 2};
    const auto kernel = fusion::lower(terms, 2, members);
    assert(kernel);
    const transformation::BoundTypes types(terms, members);
    assert(!types.type(9).shape);
    const fusion::Options options{};
    const fusion::Pricing pricing(terms, options, nullptr, &types);
    assert(!pricing.original(members));
    const auto cost = pricing.sequence({{2, *kernel}});
    assert(cost && cost->launches == 1 && cost->work == 0. && cost->us == 0.);
}

void
rectangular_panels() {
    const std::array<Term, 4> operations{
        op(0, "argument", {}, {"24", "48"}),
        op(1, "argument", {}, {"48", "97"}),
        op(2, "relu", {0}, {"24", "48"}),
        op(3, "mm", {2, 1}, {"24", "97"})
    };
    fusion::Terms terms;
    for (const Term& term : operations)
        terms.emplace(term.id, &term);
    const kernels::KernelProgram prelude{
        kernels::KernelFamily::Pointwise,
        1,
        {{kernels::Op::Relu, {0}}}
    };
    fusion::Kernel kernel{{kernels::KernelFamily::Gemm, 2, {}}, {0, 1}, {2, 3}};
    kernel.program.matrix = {64, 16, 2, {{kernels::Guard::max_elements, 32, 4}}};
    const machine::Target
        hardware{.peak_flops = 20e12, .bandwidth = 600e9, .launch_us = 3., .ktier_model = true};
    const fusion::Options options{
        .numerics = transformation::rewrites::Numerics::Numerical,
        .target = &hardware
    };
    const auto [plain, fused] = fusion::price(terms, options, {3, kernel, prelude});
    assert(plain && fused && fused->launches == 1 && fused->us > 0.);
    // 97 columns require two 64-wide tiles. Only the prelude is rerun;
    // the two stages each hold a 32x16 and a 16x64 FP32 panel.
    assert(fused->work == plain->work + 24 * 48);
    assert(fused->scratch == (32 + 64) * 16 * 2 * 4);
    auto offline = options;
    offline.target = nullptr;
    const auto nominal = fusion::Pricing(terms, offline).emitted({3, kernel, prelude});
    assert(nominal && nominal->us == 0. && nominal->scratch == fused->scratch);
    kernel.program.matrix.columns = 32;
    const auto narrow = fusion::Pricing(terms, options).emitted({3, kernel, prelude});
    assert(narrow && narrow->work == plain->work + 3 * 24 * 48);
    assert(narrow->scratch == (32 + 32) * 16 * 2 * 4);
    // The CUDA scalar path converts the two panels to FP32 as they enter
    // shared memory, independent of the global-memory element width.
    kernel.program.matrix = {};
    offline.backend = kernels::Backend::Cuda;
    const auto full = fusion::Pricing(terms, offline).emitted({3, kernel, prelude});
    offline.dtype = "fp16";
    const auto half = fusion::Pricing(terms, offline).emitted({3, kernel, prelude});
    assert(full && half && full->scratch > 0. && full->scratch == half->scratch);
    assert(full->bytes == 2 * half->bytes);
}

void
predicate_traffic() {
    const semantics::Shape shape{"4", "16"};
    const std::array<Term, 4> operations{
        op(0, "argument", {}, shape),
        op(1, "argument", {}, shape),
        op(2, "gt", {0, 1}, shape),
        op(3, "where", {2, 0, 1}, shape)
    };
    fusion::Terms terms;
    for (const Term& term : operations)
        terms.emplace(term.id, &term);
    const std::array<Id, 2> members{2, 3};
    const auto kernel = fusion::lower(terms, 3, members);
    assert(kernel);
    const auto [plain, fused] = fusion::price(terms, {}, {3, *kernel});
    assert(plain && fused && plain->work == fused->work);
    // The mask costs one byte on both sides of the original launch
    // boundary. A predicate inside the generated program stays local.
    assert(plain->bytes == 64 * (5 * 4 + 2) && plain->peak_bytes == 64);
    assert(fused->bytes == 64 * 3 * 4 && fused->peak_bytes == 0.);
}

void
library_epilogue() {
    const std::array<Term, 4> inputs{
        op(0, "argument", {}, {"8", "16"}),
        op(1, "parameter", {}, {"32", "16"}),
        op(2, "parameter", {}, {"32"}),
        op(3, "linear", {0, 1, 2}, {"8", "32"})
    };
    Term activation = op(4, "gelu", {3}, {"8", "32"});
    activation.attributes["approximate"] = "tanh";
    fusion::Terms terms{{4, &activation}};
    for (const Term& term : inputs)
        terms.emplace(term.id, &term);
    const std::array<Id, 2> members{3, 4};
    auto kernel = fusion::lower(terms, 4, members);
    assert(kernel && kernel->program.bias);
    kernel->implementation = fusion::Implementation::LibraryEpilogue;
    const fusion::Launch launch{4, *kernel};
    const auto [plain, fused] = fusion::price(terms, {}, launch);
    assert(plain && fused && plain->work == fused->work);
    assert(fused->work == 8 * 32 * (2 * 16 + 10));
    assert(fused->bytes == (8 * 16 + 16 * 32 + 32 + 8 * 32) * 4);
    assert(plain->launches == 2 && fused->launches == 1);
    assert(plain->peak_bytes == 8 * 32 * 4 && fused->peak_bytes == 0.);

    // The chosen library owns the launch. An eager Triton wrapper charge
    // would incorrectly demote this alternative against a plain product.
    const machine::Target eager{
        .peak_flops = 20e12,
        .bandwidth = 600e9,
        .launch_us = 3.,
        .ktier_model = true,
        .triton_wrapper_us = 30.,
        .eager = true
    };
    const auto cost = fusion::Pricing(terms, {.target = &eager}).emitted(launch);
    assert(cost && cost->us > 0. && cost->demand && cost->demand->steps.size() == 1);
    assert(cost->demand->steps.front().triton_wrapper_us == 0.);
}

// Price an actual pair of producer schedules against exactly the same
// prelude and output tile. The launch program is already selected here;
// this exercise is independent of the planner's search heuristics.
fusion::Choice
gated(const std::string& rows, const machine::Target* target, bool shared, bool prepare = false) {
    const semantics::Shape input{rows, "16"};
    const semantics::Shape hidden{rows, "32"};
    const std::array<Term, 10> operations{
        op(0, "argument", {}, input),
        op(1, "parameter", {}, {"32", "16"}),
        op(2, "parameter", {}, {"32", "16"}),
        op(3, "parameter", {}, {"32"}),
        op(4, "parameter", {}, {"16", "32"}),
        op(5, "linear", {0, 1}, hidden),
        op(6, "linear", {0, 2, 3}, hidden),
        op(7, "silu", {5}, hidden),
        op(8, "mul", {7, 6}, hidden),
        op(9, "linear", {8, 4}, input)
    };
    fusion::Terms terms;
    semantics::FunctionFacts facts;
    for (const Term& term : operations) {
        terms.emplace(term.id, &term);
        facts.facts[term.id].type = term.type;
    }

    // Two calls share one state, a third call uses a second state.
    const semantics::CallEdge narrow{.bindings = {{"rows", "8"}}};
    const semantics::CallEdge wide{.bindings = {{"rows", "32"}}};
    const std::array<semantics::Invocation, 2> visits{
        {{&narrow, &facts, 2, 1, true}, {&wide, &facts, 1, 1, true}}
    };
    fusion::Options options{
        .numerics = transformation::rewrites::Numerics::Numerical,
        .target = target,
        .frozen = true
    };
    if (shared)
        options.visits = visits;
    const kernels::KernelProgram gate{
        kernels::KernelFamily::Pointwise,
        2,
        {{kernels::Op::Silu, {0}}, {kernels::Op::Mul, {2, 1}}}
    };
    fusion::Kernel down{{kernels::KernelFamily::Gemm, 2, {}, {}, !prepare}, {5, 6, 4}, {7, 8, 9}};
    if (prepare)
        down.prepared_weight = 4;
    const std::vector<fusion::Launch> tile{{9, down, gate}};
    const fusion::ProjectionPack pack{{5, 6}, 0, true};
    const auto price = fusion::Pricing(terms, options).sequence(tile);
    fusion::Choice choice{9, {5, 6, 7, 8, 9}};
    choice.alternatives = {
        {fusion::Strategy::TileRecompute, tile, price, {5, 6}, {}, 2},
        {fusion::Strategy::PackTileRecompute, tile, price, {}, pack}
    };
    if (prepare) {
        choice.alternatives.front().strategy = fusion::Strategy::PrepackTile;
        choice.alternatives.back().strategy = fusion::Strategy::PrepackJoint;
    }
    fusion::price_projection_pack(terms, options, pack, choice);
    return choice;
}

void
composed_charges() {
    const auto single = gated("8", nullptr, false);
    const auto& separate = *single.alternatives.front().cost;
    const auto& packed = *single.alternatives.back().cost;
    constexpr double branch = 8 * 32 * 4;
    constexpr double snapshot = (16 + 1) * 64 * 4;
    // The first activation dies after SiLU, at which point its storage can
    // be reused by the multiply. The tiled result is an exposed output.
    assert(single.original->peak_bytes == 3 * branch);
    assert(separate.peak_bytes == 2 * branch);
    assert(packed.retained_bytes == snapshot && packed.peak_bytes == snapshot + 2 * branch);
    assert(separate.launches == 3 && packed.launches == 2);
    assert(separate.work == packed.work && separate.us == 0. && packed.us == 0.);

    const auto symbolic = gated("rows", nullptr, false);
    const auto& state = symbolic.alternatives.back().cost;
    assert(!symbolic.original && state && !state->peak_bytes);
    assert(state->launches == 2 && state->retained_bytes == snapshot && state->us == 0.);
    const auto open = gated("batch", nullptr, true, true);
    const auto& open_state = open.alternatives.back().cost;
    assert(open_state && !open_state->peak_bytes && open_state->work == 0.);
    assert(open_state->retained_bytes == 2 * (snapshot + 16 * 32 * 4));
    const auto linked = gated("rows", nullptr, true);
    const auto& joint = *linked.alternatives.back().cost;
    assert(joint.work == 2 * packed.work);
    assert(joint.retained_bytes == 2 * snapshot);
    assert(joint.peak_bytes == 2 * snapshot + 2 * 4 * branch);
    constexpr double weight = 16 * 32 * 4;
    const auto prepared = gated("rows", nullptr, true, true);
    const auto& pair = *prepared.alternatives.back().cost;
    assert(pair.retained_bytes == joint.retained_bytes + 2 * weight);
    assert(pair.peak_bytes == *joint.peak_bytes + 2 * weight);
    assert(pair.launches == joint.launches && pair.work == joint.work);
    assert(prepared.alternatives.front().cost->retained_bytes == 2 * weight);
    assert(linked.original->peak_bytes == 3 * 4 * branch);

    const machine::Target
        device{.peak_flops = 20e12, .bandwidth = 600e9, .launch_us = 3., .ktier_model = true};
    const auto priced = gated("8", &device, false);
    const auto repeated = gated("8", &device, true);
    const auto& first = *priced.alternatives.back().cost;
    const auto& mean = *repeated.alternatives.back().cost;
    const auto warm = gated("8", &device, true, true);
    const auto& prepacked = *warm.alternatives.back().cost;
    const auto copy = machine::estimate(device, {.bytes = 2 * weight, .launches = 1});
    assert(std::abs((prepacked.setup_us - mean.setup_us) * 3 - 2 * copy.us) < 1e-8);
    assert(prepacked.retained_bytes == mean.retained_bytes + 2 * weight);
    assert(prepacked.demand && prepacked.demand->steps.size() == mean.demand->steps.size());
    assert(first.setup_us > 0. && first.demand && mean.demand);
    assert(std::abs(mean.setup_us * 3 - first.setup_us * 2) < 1e-8);
    assert(std::abs(mean.us - first.us) < 1e-8);
    assert(mean.retained_bytes == 2 * snapshot);
    auto repeated_step = first;
    machine::scale_execution(repeated_step, 4);
    assert(repeated_step.launches == 4 * first.launches && repeated_step.work == 4 * first.work);
    assert(repeated_step.retained_bytes == first.retained_bytes);
    assert(
        repeated_step.setup_us == first.setup_us && repeated_step.peak_bytes == first.peak_bytes
    );
    const auto calibration = machine::resolved_calibration(device);
    const auto once = proofline::calibration::predict(calibration, *first.demand);
    const auto four = proofline::calibration::predict(calibration, *repeated_step.demand);
    assert(std::abs(four.us - 4. * once.us) < 1e-8);
}

void
matrix_order() {
    // Both alternatives consume the same three operands and publish the
    // same final activation. The library stores the final matrix, while
    // the fused device launch forwards its accumulator directly to ReLU.
    semantics::Function original;
    original.terms = {
        op(0, "argument", {}, {"65", "4"}),
        op(1, "argument", {}, {"4", "256"}),
        op(2, "argument", {}, {"256", "8"}),
        op(3, "mm", {0, 1}, {"65", "256"}),
        op(4, "mm", {3, 2}, {"65", "8"}),
        op(5, "relu", {4}, {"65", "8"})
    };
    using namespace transformation::tensor_ir;
    Function optimized;
    auto& block = optimized.blocks.emplace_back();
    for (const auto& term : original.terms)
        block.instructions.push_back({term});
    const Edit order{Action::Reassociate, {3, 4}, {3, 4}};
    const fusion::Options options{.numerics = transformation::rewrites::Numerics::Numerical};
    const std::array<Id, 3> members{3, 4, 5};
    const kernels::KernelProgram gemm{kernels::KernelFamily::Gemm, 2, {{kernels::Op::Relu, {0}}}};
    fusion::Candidate fused{fusion::Strategy::Fuse, {{5, {gemm, {3, 2}, {4, 5}}}}, {}};
    const transformation::products::Order products{4, 3, {0, 1, 2}, true};
    const semantics::CallEdge edge;
    const semantics::FunctionFacts facts;
    const semantics::Invocation visit{&edge, &facts, 2, 1, true};
    fusion::Options bound = options;
    bound.visits = {&visit, 1};
    const auto shared = fusion::price_shared_tree(optimized, products, members, fused, bound, {});
    block.instructions[3].term = op(3, "mm", {1, 2}, {"4", "8"});
    block.instructions[4].term = op(4, "mm", {0, 3}, {"65", "8"});
    fused.launches.front().kernel.inputs = {0, 3};
    const auto direct = fusion::price_tree(original, optimized, order, members, fused, options, {});
    for (const auto& prices : {direct, shared}) {
        assert(prices && prices->reference && prices->library && prices->device);
        assert(prices->reference->peak_bytes == 65 * (256 + 8) * 4);
        assert(prices->library->peak_bytes == (4 + 65) * 8 * 4);
        assert(prices->device->peak_bytes == 4 * 8 * 4);
        assert(prices->library->work == prices->device->work);
        assert(prices->library->work < prices->reference->work);
        assert(prices->device->launches == 2 && prices->library->launches == 3);
    }

    block.instructions[3].term = original.terms[3];
    block.instructions[4].term = original.terms[4];
    block.instructions[5].term = op(5, "add", {4, 6}, {"65", "8"});
    block.instructions.insert(
        block.instructions.begin() + 3,
        Instruction{op(6, "argument", {}, {"8"})}
    );
    block.instructions.push_back({op(7, "relu", {5}, {"65", "8"})});
    const std::array<Id, 4> extended{3, 4, 5, 7};
    auto& launch = fused.launches.front();
    launch.root = 7;
    launch.kernel.program.input_count = 3;
    launch.kernel.program.bias = true;
    launch.kernel.inputs = {3, 2, 6};
    launch.kernel.members = {4, 5, 7};
    const auto biased = fusion::price_shared_tree(optimized, products, extended, fused, bound, {});
    assert(biased && biased->device && biased->library);
    assert(biased->device->bytes == shared->device->bytes + 8 * 4);
    assert(biased->device->work == biased->library->work);
}

void
bound_shapes_and_lifetimes() {
    // These SSA values include synthetic instructions absent from the
    // source-level fact table. Call-edge bindings still refine their shapes.
    const semantics::Shape shape{"rows", "64"};
    transformation::tensor_ir::Function function;
    auto& block = function.expanded.emplace_back();
    block.instructions = {
        {op(0, "argument", {}, shape)},
        {op(6, "relu", {0}, shape)},
        {op(2, "mul", {6, 0}, shape)},
        {op(8, "silu", {2}, shape)},
        {op(3, "sigmoid", {8}, shape)}
    };
    block.instructions.front().term.attributes["value_kind"] = "tensor";
    fusion::Terms terms;
    for (const auto& inst : block.instructions)
        terms.emplace(inst.term.id, &inst.term);
    const kernels::KernelProgram suffix{
        kernels::KernelFamily::Pointwise,
        1,
        {{kernels::Op::Silu, {0}}, {kernels::Op::Sigmoid, {1}}}
    };
    fusion::Choice choice{3, {6, 2, 8, 3}};
    choice.alternatives.push_back(
        {fusion::Strategy::LibraryConsumers, {{3, {suffix, {2}, {8, 3}}}}, {}, {6, 2}, {}, 2}
    );
    const semantics::FunctionFacts facts;
    const semantics::CallEdge narrow{.bindings = {{"rows", "8"}}};
    const semantics::CallEdge wide{.bindings = {{"rows", "32"}}};
    const semantics::CallEdge unknown;
    std::array<semantics::Invocation, 2> visits{
        {{&narrow, &facts, 2, 1, true}, {&unknown, &facts, 1, 1, true}}
    };
    const fusion::Options options{
        .numerics = transformation::rewrites::Numerics::Numerical,
        .visits = visits
    };
    fusion::price_bound_shapes(terms, options, choice);
    assert(!choice.original && !choice.alternatives[0].cost);
    visits[1].edge = &wide;
    fusion::price_bound_shapes(terms, options, choice);
    constexpr double largest = 32 * 64 * 4;
    assert(choice.original && choice.original->work == 16 * 64 * (1 + 1 + 5 + 4));
    assert(choice.original->bytes == (2 + 3 + 2 + 2) * 16 * 64 * 4);
    assert(choice.original->peak_bytes == 2 * largest);
    assert(choice.alternatives[0].cost && choice.alternatives[0].cost->launches == 3);
    assert(choice.alternatives[0].cost->peak_bytes == 2 * largest);
    const fusion::LocalBindings names{{6, "a"}, {2, "b"}, {8, "c"}};
    const auto host = fusion::BindingStorage(function, names).peaks(choice, options);
    assert(host && host->reference == 3 * largest);
    assert(host->alternatives[0] == 2 * largest);
    const fusion::LocalBindings rebound{{6, "a"}, {2, "a"}, {8, "a"}};
    const auto reuse = fusion::BindingStorage(function, rebound).peaks(choice, options);
    assert(reuse && reuse->reference == 2 * largest);
    assert(choice.original->peak_bytes == 2 * largest);
}

void
multiple_outputs() {
    // Both results share the same four inputs. Two frequencies broadcast
    // over the first axis; varying that axis changes only the dense traffic.
    const semantics::Shape dense{"rows", "32"};
    const semantics::Shape frequency{"1", "32"};
    const std::array<Term, 10> operations{
        op(0, "argument", {}, dense),
        op(1, "argument", {}, dense),
        op(2, "argument", {}, frequency),
        op(3, "argument", {}, frequency),
        op(4, "mul", {0, 2}, dense),
        op(5, "mul", {1, 3}, dense),
        op(6, "sub", {4, 5}, dense),
        op(7, "mul", {0, 3}, dense),
        op(8, "mul", {1, 2}, dense),
        op(9, "add", {7, 8}, dense)
    };
    fusion::Terms terms;
    for (const auto& term : operations)
        terms.emplace(term.id, &term);
    using kernels::Op;
    kernels::KernelProgram pair{
        kernels::KernelFamily::Pointwise,
        4,
        {{Op::Mul, {0, 2}},
         {Op::Mul, {1, 3}},
         {Op::Mul, {0, 3}},
         {Op::Mul, {1, 2}},
         {Op::Sub, {4, 5}},
         {Op::Add, {6, 7}}}
    };
    pair.broadcast_inputs = {2, 3};
    fusion::Choice choice{9, {4, 5, 6, 7, 8, 9}};
    choice.outputs = {6, 9};
    choice.alternatives.push_back(
        {fusion::Strategy::Fuse, {{9, {pair, {0, 1, 2, 3}, choice.members}}}, {}}
    );
    const semantics::FunctionFacts facts;
    const semantics::CallEdge narrow{.bindings = {{"rows", "8"}}};
    const semantics::CallEdge wide{.bindings = {{"rows", "24"}}};
    const std::array<semantics::Invocation, 2> visits{
        {{&narrow, &facts, 1, 1, true}, {&wide, &facts, 1, 1, true}}
    };
    fusion::price_bound_shapes(terms, {.visits = visits}, choice);
    assert(choice.original && choice.original->work == 6 * 16 * 32);
    assert(choice.original->peak_bytes == 2 * 24 * 32 * 4);
    const auto& fused = choice.alternatives.front().cost;
    assert(fused && fused->work == choice.original->work);
    assert(fused->bytes == (4 * 16 + 2) * 32 * 4 && fused->peak_bytes == 0.);
    assert(fused->launches == 1 && choice.original->launches == 6);
}

} // namespace

int
main() {
    projection_charges();
    external_capture();
    rectangular_panels();
    predicate_traffic();
    library_epilogue();
    composed_charges();
    matrix_order();
    bound_shapes_and_lifetimes();
    multiple_outputs();
    return 0;
}
