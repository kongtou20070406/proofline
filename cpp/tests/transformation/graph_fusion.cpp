#include "proofline/transformation/graph_fusion.hpp"

#include <algorithm>
#include <cassert>

namespace {

using namespace proofline;
namespace fusion = transformation::graph_fusion;
namespace ir = transformation::tensor_ir;
namespace machine = transformation::machine;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;
using Policy = transformation::rewrites::Numerics;

Term
op(Id id, std::string name, Ids inputs = {}, semantics::Shape shape = {"128", "64"}) {
    Term result;
    result.id = id;
    result.op = std::move(name);
    result.inputs = std::move(inputs);
    result.type = {std::move(shape), "fp32", "cuda", "strided"};
    return result;
}

std::vector<fusion::Choice>
plan(std::vector<Term> ops, Ids outputs, const fusion::Options& settings) {
    semantics::Function fn;
    fn.symbol = "test.forward";
    fn.terms = std::move(ops);
    fn.outputs = std::move(outputs);
    transformation::rewrites::RewritePolicy policy;
    policy.numerics = settings.numerics;
    return fusion::plan(ir::optimize_function(fn, policy), settings);
}

const fusion::Choice&
find(const std::vector<fusion::Choice>& choices, fusion::Strategy strategy) {
    const auto found = std::ranges::find_if(choices, [&](const auto& choice) {
        return std::ranges::find(choice.alternatives, strategy, &fusion::Candidate::strategy)
               != choice.alternatives.end();
    });
    assert(found != choices.end());
    return *found;
}

void
branched(fusion::Options settings) {
    Term row = op(70, "softmax", {32});
    row.attributes.emplace("dim", "-1");
    const std::vector<Term> body{
        op(4, "argument"),
        op(8, "argument"),
        op(19, "add", {4, 8}),
        op(32, "relu", {19}),
        row,
        op(23, "sigmoid", {32})
    };
    const auto choices = plan(body, {70, 23}, settings);
    const auto& group = find(choices, fusion::Strategy::Recompute);
    assert(group.root == 32 && group.alternatives.size() == 3);
    assert(group.outputs == Ids({70, 23}));
    const auto& material = group.alternatives.front();
    const auto& fused = group.alternatives.back();
    assert(material.strategy == fusion::Strategy::Materialize);
    assert(material.launches.size() == 3 && fused.launches.size() == 2);
    assert(material.cost && fused.cost && group.original);
    assert(fused.cost->bytes < material.cost->bytes);
    assert(fused.cost->work > material.cost->work);
    assert(fused.cost->us < material.cost->us);
    constexpr double tensor = 128. * 64 * 4;
    assert(group.original->peak_bytes == 2 * tensor);
    assert(material.cost->peak_bytes == tensor);
    const auto& mixed = group.alternatives[1];
    assert(mixed.strategy == fusion::Strategy::LibraryConsumers);
    assert(mixed.library.size() == 2 && mixed.launches.size() == 1);
    assert(mixed.cost->peak_bytes == tensor);
    assert(fused.cost->peak_bytes == 0.);
    for (const auto& launch : fused.launches) {
        assert(launch.kernel.inputs == Ids({4, 8}));
        assert(std::ranges::count(launch.kernel.members, 32) == 1);
    }
    // Exposing the shared value or ordering its users around a host effect
    // keeps the producer materialized.
    const auto keep = [](const auto& plans) {
        for (const auto& choice : plans)
            for (const auto& candidate : choice.alternatives)
                assert(candidate.strategy != fusion::Strategy::Recompute);
    };
    keep(plan(body, {32, 70, 23}, settings));
    auto barrier = body;
    Term call = op(42, "call");
    call.effect = semantics::Effect::Opaque;
    barrier.insert(barrier.begin() + 5, call);
    keep(plan(barrier, {70, 23}, settings));

    // On a scarce arithmetic path evaluate once even though it costs another
    // launch. Both alternatives still refer to the same graph.
    auto compute = *settings.target;
    compute.scalar_flops = 1e8;
    settings.target = &compute;
    const auto other = plan(body, {70, 23}, settings);
    const auto& priced = find(other, fusion::Strategy::Recompute);
    assert(priced.alternatives.front().cost->us < priced.alternatives.back().cost->us);
    settings.target = nullptr;
    settings.dtype = "bf16";
    auto bfloat = body;
    for (auto& term : bfloat)
        term.type.dtype = "bf16";
    const auto nominal = plan(bfloat, {70, 23}, settings);
    const auto& unpriced = find(nominal, fusion::Strategy::Recompute);
    assert(unpriced.original && unpriced.original->us == 0.);
    assert(unpriced.original->peak_bytes == tensor);
    assert(unpriced.alternatives.front().cost->peak_bytes == tensor / 2);
    assert(unpriced.alternatives.back().cost->peak_bytes == 0.);
    const auto unknown = fusion::assess(unpriced, compute, "cut");
    assert(unknown.variants[unknown.selected].name == "recompute");
    assert(unknown.variants[unknown.selected].structural_gain > 0.);
    assert(std::ranges::none_of(unknown.variants, [](const auto& variant) {
        return variant.score_us.has_value();
    }));
    compute.measurements["cut"] = {{"original", 20.}, {"materialize", 8.}, {"recompute", 12.}};
    const auto fast = fusion::assess(unpriced, compute, "cut");
    assert(fast.variants[fast.selected].name == "materialize");
    compute.objective = machine::Objective::Memory;
    const auto small = fusion::assess(unpriced, compute, "cut");
    assert(small.variants[small.selected].name == "recompute");
    assert(small.variants[small.selected].score_us == 12.);
}

void
tile_work(fusion::Options settings, int columns) {
    const std::string n = std::to_string(columns);
    const auto body = std::vector<Term>{
        op(0, "argument"),
        op(1, "argument"),
        op(2, "parameter", {}, {"64", n}),
        op(3, "relu", {0}),
        op(4, "mul", {3, 1}),
        op(5, "matmul", {4, 2}, {"128", n}),
        op(6, "relu", {5}, {"128", n})
    };
    const auto choices = plan(body, {6}, settings);
    const auto& group = find(choices, fusion::Strategy::TileRecompute);
    const auto& tile = group.alternatives.back();
    assert(tile.launches.size() == 1 && tile.launches.front().prelude);
    const auto& kernel = tile.launches.front().kernel;
    assert(kernel.inputs == Ids({0, 1, 2}));
    assert(kernel.program.family == kernels::KernelFamily::Gemm);
    assert(kernel.program.program.size() == 1);
    assert(tile.launches.front().prelude->program.size() == 2);
    assert(tile.cost && tile.cost->launches == 1 && group.original);
    // Only the two pointwise operations on the LHS repeat across column tiles.
    constexpr std::int64_t lhs[] = {128, 64};
    const auto guard =
        kernels::plan_kernel(kernel.program, settings.backend, settings.dtype, "numerical", lhs);
    assert(guard.supported && guard.block > 0);
    const auto width = kernel.program.matrix.tile_n(guard.block);
    const auto prefix_passes = (columns + width - 1) / width;
    constexpr double prefix = 2. * 128 * 64;
    const double product_and_relu = (2. * 64 + 1.) * 128 * columns;
    assert(group.original->work == prefix + product_and_relu);
    assert(tile.cost->work == prefix_passes * prefix + product_and_relu);
    assert(group.alternatives.size() == 3);
    const auto& library = group.alternatives[1];
    assert(library.strategy == fusion::Strategy::LibraryGemm);
    assert(library.library == Ids({5, 6}));
    assert(library.launches.size() == 1 && library.cost && library.cost->launches == 3);
    assert(library.cost->peak_bytes == 128. * (64 + columns) * 4);
    assert(group.alternatives.front().cost->peak_bytes == 128. * 64 * 4);
    assert(tile.cost->peak_bytes == 0.);
    auto limited = *settings.target;
    limited.shared_bytes = 1024;
    settings.target = &limited;
    const auto scarce = plan(body, {6}, settings);
    const auto& library_only = find(scarce, fusion::Strategy::LibraryGemm);
    assert(library_only.alternatives.size() == 1);
    assert(fusion::assess(library_only, limited, "narrow").variants.size() == 2);
    settings.backend = kernels::Backend::Cuda;
    for (const auto& choice : plan(body, {6}, settings))
        for (const auto& variant : choice.alternatives)
            assert(variant.strategy != fusion::Strategy::TileRecompute);
}

void
tiles(fusion::Options settings) {
    // Probe exact tiles, tails and multi-tile preludes. The selected
    // output width can differ from both the row and K-panel dimensions.
    for (const int width : {16, 17, 32, 33, 64, 65, 129})
        tile_work(settings, width);
}

void
staging(fusion::Options settings) {
    // Stories260K prefill: eight prompts of length 448, a two-input gate
    // and a 172 -> 64 down projection. K spans several panels.
    const semantics::Shape lhs{"3584", "172"};
    const semantics::Shape output{"3584", "64"};
    auto body = std::vector<Term>{
        op(0, "argument", {}, lhs),
        op(1, "argument", {}, lhs),
        op(2, "parameter", {}, {"172", "64"}),
        op(3, "silu", {0}, lhs),
        op(4, "mul", {3, 1}, lhs),
        op(5, "matmul", {4, 2}, output),
        op(6, "relu", {5}, output)
    };
    auto device = *settings.target;
    settings.target = &device;
    for (const std::string dtype : {"fp32", "fp16", "bf16"}) {
        for (auto& term : body)
            term.type.dtype = dtype;
        settings.dtype = dtype;
        device.element_bytes = dtype == "fp32" ? 4 : 2;
        device.shared_bytes = 0.;
        const auto plans = plan(body, {6}, settings);
        const auto& group = find(plans, fusion::Strategy::TileRecompute);
        const auto& fused = group.alternatives.back();
        const auto& program = fused.launches.front().kernel.program;
        constexpr std::int64_t dims[] = {3584, 172};
        const auto guard =
            kernels::plan_kernel(program, settings.backend, dtype, "numerical", dims);
        const auto& schedule = program.matrix;
        const double panels = (guard.block + schedule.tile_n(guard.block))
                              * schedule.tile_k(guard.block)
                              * std::max<std::size_t>(1, schedule.stages)
                              * device.element_bytes;
        assert(fused.cost && fused.cost->scratch == panels);
        assert(fused.launches.front().prelude->input_count == 2);
        device.shared_bytes = panels - 1;
        const auto constrained = plan(body, {6}, settings);
        const auto& reduced = find(constrained, fusion::Strategy::LibraryGemm);
        assert(reduced.alternatives.size() == 1);
    }
}

void
contract(fusion::Options settings) {
    // Two branches sharing one sink should compute the common prefix once
    // inside one kernel. The operand list must preserve repeated uses.
    const std::vector<Term> diamond{
        op(0, "argument"),
        op(1, "relu", {0}),
        op(2, "square", {1}),
        op(3, "add", {1, 1}),
        op(4, "mul", {2, 3})
    };
    settings.numerics = Policy::Exact;
    const auto choices = plan(diamond, {4}, settings);
    const auto& candidate = find(choices, fusion::Strategy::Fuse).alternatives.front();
    const auto& program = candidate.launches.front().kernel.program;
    assert(program.program.size() == 4 && program.input_count == 1);
    assert(program.program[2].inputs == std::vector<std::size_t>({1, 1}));
    const auto& original = find(choices, fusion::Strategy::Fuse).original;
    assert(original && original->peak_bytes == 3. * 128 * 64 * 4);
    const std::vector<Term>
        gated{op(0, "argument"), op(1, "argument"), op(2, "silu", {0}), op(3, "mul", {2, 1})};
    assert(plan(gated, {3}, settings).empty());
    settings.numerics = Policy::Numerical;
    assert(!plan(gated, {3}, settings).empty());
    auto host = gated;
    for (auto& term : host)
        term.type.device = "cpu";
    const auto host_choices = plan(host, {3}, settings);
    const auto accel_choices = plan(gated, {3}, settings);
    assert(host_choices.size() == accel_choices.size());
    assert(host_choices.front().id == accel_choices.front().id);
    const auto& host_variant = host_choices.front().alternatives.front();
    assert(
        host_variant.port_issue && host_variant.port_issue->kind == fusion::PortIssue::Kind::NonCuda
    );
    assert(!accel_choices.front().alternatives.front().port_issue);
    auto complex = gated;
    for (auto& term : complex)
        term.type.dtype = "complex64";
    const auto other_dtype = plan(complex, {3}, settings);
    const auto& variant = other_dtype.front().alternatives.front();
    assert(variant.port_issue && variant.port_issue->kind == fusion::PortIssue::Kind::Dtype);
    const auto assessed = fusion::assess(other_dtype.front(), *settings.target, "complex");
    assert(!assessed.selected && !assessed.variants.back().legal);
    // An unsupported row direction ends the launch, but leaves the
    // elementwise region before it available for independent fusion.
    auto other_axis = gated;
    other_axis.push_back(op(4, "softmax", {3}));
    other_axis.back().attributes.emplace("dim", "0");
    const auto split = plan(other_axis, {4}, settings);
    assert(find(split, fusion::Strategy::Fuse).root == 3);
}

void
pipeline(fusion::Options settings) {
    settings.target = nullptr;
    std::vector<Term> ops{
        op(0, "argument", {}, {"13", "19"}),
        op(1, "parameter", {}, {"31", "19"}),
        op(2, "parameter", {}, {"23", "31"}),
        op(3, "linear", {0, 1}, {"13", "31"}),
        op(4, "gelu", {3}, {"13", "31"}),
        op(5, "linear", {4, 2}, {"13", "23"}),
        op(6, "relu", {5}, {"13", "23"})
    };
    ops[4].attributes.emplace("approximate", "tanh");
    const auto choices = plan(ops, {6}, settings);
    const auto chain =
        std::ranges::find(choices, fusion::Topology::Pipeline, &fusion::Choice::topology);
    assert(chain != choices.end() && chain->members == Ids({3, 4, 5, 6}));
    assert(chain->id == "test.forward:gpu:6:pipeline");
    assert(chain->alternatives.size() == 3 && chain->original);
    constexpr double hidden = 13. * 31 * 4;
    assert(chain->original->peak_bytes == 2 * hidden);
    const auto& material = chain->alternatives.front();
    assert(material.launches.size() == 2);
    assert(material.launches.front().kernel.program.program.back().op == kernels::Op::GeluTanh);
    const auto& tiled = chain->alternatives.back();
    assert(tiled.strategy == fusion::Strategy::TileRecompute);
    assert(tiled.library == Ids{3} && tiled.library_prefix == 1);
    assert(tiled.launches.front().prelude->program.back().op == kernels::Op::GeluTanh);
    assert(tiled.cost && tiled.cost->peak_bytes == hidden && tiled.cost->launches == 2);
    const auto& library = chain->alternatives[1];
    assert(library.library == Ids({5, 6}) && !library.library_prefix);
    assert(library.cost && library.cost->launches == 3);

    // A residual outside the accumulator must not hide the earlier epilogue.
    ops.push_back(op(7, "argument", {}, {"13", "23"}));
    ops.push_back(op(8, "add", {6, 7}, {"13", "23"}));
    const auto residual = plan(ops, {8}, settings);
    assert(std::ranges::any_of(residual, [](const auto& choice) {
        return choice.members == Ids({5, 6});
    }));
    // Values exported before the next projection must stay materialized.
    const auto shared = plan(ops, {4, 8}, settings);
    assert(std::ranges::none_of(shared, [](const auto& choice) {
        return choice.topology == fusion::Topology::Pipeline;
    }));
}

void
state_pack(fusion::Options settings) {
    settings.frozen = true;
    settings.target = nullptr;
    const std::vector<Term> ops{
        op(0, "argument"),
        op(1, "parameter", {}, {"64", "64"}),
        op(2, "parameter", {}, {"64", "64"}),
        op(3, "parameter", {}, {"64", "64"}),
        op(4, "parameter", {}, {"64"}),
        op(5, "linear", {0, 1, 4}),
        op(6, "silu", {5}),
        op(7, "linear", {0, 2}),
        op(8, "mul", {6, 7}),
        op(9, "linear", {8, 3})
    };
    const auto choices = plan(ops, {9}, settings);
    const auto& tile = find(choices, fusion::Strategy::PackTileRecompute);
    assert(tile.topology == fusion::Topology::Tile);
    assert(tile.members == Ids({5, 7, 6, 8, 9}));
    const auto& combined = *std::ranges::find(
        tile.alternatives,
        fusion::Strategy::PackTileRecompute,
        &fusion::Candidate::strategy
    );
    assert(combined.pack && combined.pack->input == 0 && combined.pack->bias);
    assert(combined.pack->projections == Ids({5, 7}));
    assert(combined.cost && combined.cost->launches == 2);
    const auto prepared = std::ranges::find(
        tile.alternatives,
        fusion::Strategy::PrepackJoint,
        &fusion::Candidate::strategy
    );
    assert(prepared != tile.alternatives.end());
    const auto& product = prepared->launches.front().kernel;
    assert(prepared->pack && product.prepared_weight == 3 && !product.program.transpose_b);
    assert(product.inputs.back() == *product.prepared_weight);
    assert(
        prepared->cost
        && prepared->cost->retained_bytes == combined.cost->retained_bytes + 64 * 64 * 4
    );
    assert(prepared->cost->peak_bytes == *combined.cost->peak_bytes + 64 * 64 * 4);
    for (const auto& candidate : tile.alternatives) {
        if (candidate.pack)
            continue;
        assert(candidate.library_prefix == 2);
        assert(candidate.cost && candidate.cost->launches >= 3);
    }
    const auto no_pack = [](const auto& plans) {
        for (const auto& choice : plans)
            for (const auto& candidate : choice.alternatives)
                assert(!candidate.pack);
    };
    no_pack(plan(ops, {5, 9}, settings));
    settings.frozen = false;
    const auto mutable_state = plan(ops, {9}, settings);
    no_pack(mutable_state);
    for (const auto& cut : mutable_state)
        for (const auto& candidate : cut.alternatives)
            for (const auto& launch : candidate.launches)
                assert(!launch.kernel.prepared_weight);
}

void
port_domains(fusion::Options settings) {
    settings.target = nullptr;
    const std::vector<Term> ops{
        op(0, "argument", {}, {"13"}),
        op(1, "parameter", {}, {"17", "13"}),
        op(2, "linear", {0, 1}, {"17"}),
        op(3, "relu", {2}, {"17"})
    };
    const auto choices = plan(ops, {3}, settings);
    const auto& choice = find(choices, fusion::Strategy::Fuse);
    assert(choice.original && choice.original->work == 2 * 13 * 17 + 17);
    assert(choice.outputs == Ids{3});
    const auto& candidate = choice.alternatives.front();
    assert(candidate.cost && candidate.cost->launches == 1);
    assert(!candidate.port_issue);

    fusion::OperandDomain domain("float32");
    assert(!domain.accept(2, {{}, "fp32", "cuda"}));
    assert(!domain.accept(3, {{}, "torch.float", "cuda:7"}));
    assert(!domain.accept(4, {{}, "", "cuda:?"}));
    const auto peer = domain.accept(5, {{}, "fp32", "cuda:1"});
    assert(peer && peer->kind == fusion::PortIssue::Kind::MixedDevices);
    const auto sparse = domain.accept(6, {{}, "fp32", "", "torch.sparse_coo"});
    assert(sparse && sparse->kind == fusion::PortIssue::Kind::Layout);
}

void
dependencies(fusion::Options settings) {
    settings.target = nullptr;
    Term row = op(9, "softmax", {4});
    row.attributes.emplace("dim", "-1");
    // Both consumers of %4 are pure. A path through an outside product
    // makes [%4,%9,%2] nonconvex; reducing the branches jointly would
    // require %2 before its own input. SSA identity is not program order.
    std::vector<Term> ops{
        op(0, "argument"),
        op(1, "argument"),
        op(3, "parameter", {}, {"64", "64"}),
        op(4, "add", {0, 1}),
        row,
        op(6, "linear", {9, 3}),
        op(2, "add", {4, 6})
    };
    const auto related = plan(ops, {2}, settings);
    assert(std::ranges::none_of(related, [](const auto& cut) {
        return cut.topology == fusion::Topology::Fanout;
    }));
    ops[5].inputs[0] = 0;
    const auto parallel = plan(ops, {9, 2}, settings);
    assert(find(parallel, fusion::Strategy::Recompute).outputs == Ids({9, 2}));

    // A row reduction and a GEMM need different cooperative domains;
    // each can still absorb the activation between them.
    row.inputs = {5};
    const auto competing = plan(
        {op(0, "argument"),
         op(1, "parameter", {}, {"64", "64"}),
         op(4, "linear", {0, 1}),
         op(5, "gelu", {4}),
         row},
        {9},
        settings
    );
    for (const Ids expected : {Ids{4, 5}, Ids{5, 9}})
        assert(std::ranges::any_of(competing, [&](const auto& choice) {
            return choice.members == expected;
        }));
}

void
arithmetic_domains(fusion::Options settings) {
    settings.target = nullptr;
    std::vector<Term> ops{
        op(0, "argument"),
        op(1, "argument"),
        op(2, "add", {0, 1}),
        op(3, "relu", {2}),
        op(4, "argument"),
        op(5, "argument"),
        op(6, "add", {4, 5}),
        op(7, "relu", {6})
    };
    for (auto& term : ops)
        if (term.id >= 4)
            term.type.dtype = "torch.half";
    const auto prices = plan(ops, {3, 7}, settings);
    assert(prices.size() == 2 && prices.front().dtype == "fp32");
    const auto& half = prices.back();
    assert(half.dtype == "fp16");
    assert(half.alternatives.front().launches.front().kernel.dtype == "fp16");
    assert(!half.alternatives.front().port_issue);
    assert(half.original->bytes * 2 == prices.front().original->bytes);
    assert(half.original->peak_bytes == 128 * 64 * 2);
    assert(half.alternatives.front().cost->bytes == 3 * 128 * 64 * 2);
    settings.explicit_dtype = true;
    const auto locked = plan(ops, {3, 7}, settings);
    assert(locked.back().id == half.id);
    assert(locked.back().alternatives.front().port_issue->kind == fusion::PortIssue::Kind::Dtype);
    settings.explicit_dtype = false;
    // Older traces recorded output but not input placement. A device
    // kernel must honor the observed result even with open input types.
    for (auto& term : ops)
        if (term.op == "argument")
            term.type = {};
    ops[2].type.device.clear();
    ops[3].type.device = "cpu";
    ops[6].type.dtype.clear();
    ops[7].type.dtype = "int64";
    const auto trace = plan(ops, {3, 7}, settings);
    assert(trace.front().alternatives.front().port_issue->kind == fusion::PortIssue::Kind::NonCuda);
    assert(trace.back().alternatives.front().port_issue->kind == fusion::PortIssue::Kind::Dtype);
}

void
library_provider(fusion::Options settings) {
    settings.target = nullptr;
    std::vector<Term> terms{
        op(0, "argument"),
        op(1, "parameter", {}, {"64", "64"}),
        op(2, "parameter", {}, {"64"}),
        op(3, "linear", {0, 1, 2}),
        op(4, "gelu", {3})
    };
    const auto library = fusion::Strategy::LibraryEpilogue;
    const auto generated_only = [library](const auto& choices) {
        const auto& region = find(choices, fusion::Strategy::Fuse);
        assert(
            std::ranges::find(region.alternatives, library, &fusion::Candidate::strategy)
            == region.alternatives.end()
        );
    };
    // ATen's CUDA helper implements the tanh approximation, never erf.
    generated_only(plan(terms, {4}, settings));
    terms.back().attributes.emplace("approximate", "tanh");
    const auto choices = plan(terms, {4}, settings);
    const auto& cut = find(choices, library);
    const auto& caller = cut.alternatives.back();
    assert(caller.library_call && caller.launches.size() == 1);
    assert(
        caller.launches.front().kernel.implementation == fusion::Implementation::LibraryEpilogue
    );
    assert(caller.launches.front().kernel.inputs == Ids({0, 1, 2}));
    assert(caller.cost && caller.cost->peak_bytes == 0.);
    assert(caller.cost->launches == 1 && cut.original->launches == 2);
    const auto selected = fusion::assess(cut, {}, "epilogue");
    assert(selected.variants[selected.selected].name == "library_epilogue");
    settings.prefer_generated = true;
    const auto explicit_plans = plan(terms, {4}, settings);
    const auto& explicit_cut = find(explicit_plans, library);
    assert(explicit_cut.id == cut.id);
    const auto custom = fusion::assess(explicit_cut, {}, "epilogue");
    assert(custom.variants[custom.selected].name == "fuse");
    settings.training = true;
    generated_only(plan(terms, {4}, settings));
    settings.training = false;
    for (auto& term : terms)
        term.type.dtype = "bf16";
    generated_only(plan(terms, {4}, settings));
    terms.back().attributes.clear();
    terms.back().op = "relu";
    const auto reduced = plan(terms, {4}, settings);
    assert(find(reduced, library).dtype == "bf16");
}

void
private_shape(fusion::Options settings) {
    settings.target = nullptr;
    const auto dimensions = [](Id id, std::string name, Ids inputs) {
        Term value;
        value.id = id;
        value.op = std::move(name);
        value.inputs = std::move(inputs);
        value.attributes.emplace("value_kind", "dimensions");
        return value;
    };
    Term axis = dimensions(4, "constant", {});
    axis.attributes = {{"value", "-1"}, {"kind", "int"}, {"value_kind", "scalar"}};
    Term range = dimensions(5, "slice", {4});
    range.attributes = {{"lower", "0"}};
    const std::vector<Term> body{
        op(0, "argument"),
        op(1, "argument"),
        op(2, "add", {0, 1}),
        dimensions(3, "shape", {2}),
        axis,
        range,
        dimensions(6, "getitem", {3, 5}),
        op(7, "layer_norm", {2, 6})
    };
    const auto internal = plan(body, {7}, settings);
    const auto& group = find(internal, fusion::Strategy::Fuse);
    assert(group.members == Ids({2, 7}));
    const fusion::Kernel& kernel = group.alternatives.front().launches.front().kernel;
    assert(kernel.inputs == Ids({0, 1}) && kernel.metadata == Ids({3, 6}));
    const auto exposed = plan(body, {6, 7}, settings);
    assert(std::ranges::none_of(exposed, [](const auto& cut) {
        return std::ranges::find(cut.members, 2) != cut.members.end();
    }));
}

void
sfu_approx_planning() {
    const std::vector<Term> body{op(0, "argument"), op(1, "sigmoid", {0})};
    // Exact and algebraic semantics must never admit SFU approximations.
    for (Policy policy : {Policy::Exact, Policy::Algebraic}) {
        fusion::Options strict;
        strict.numerics = policy;
        assert(plan(body, {1}, strict).empty());
    }

    // Numerical semantics admits single-op sigmoid with both exact fuse and
    // zero-SFU Estrin fuse_sfu_fma, but untimed cuts never pick approx blindly.
    {
        fusion::Options untimed;
        untimed.numerics = Policy::Numerical;
        const auto choices = plan(body, {1}, untimed);
        assert(choices.size() == 1);
        const auto& choice = choices.front();
        const auto approx =
            std::ranges::find(choice.alternatives, fusion::Strategy::FuseApprox, &fusion::Candidate::strategy);
        assert(approx != choice.alternatives.end());
        assert(approx->launches.front().kernel.program.approx_sfu);
        const machine::Target unpriced;
        const auto decision = fusion::assess(choice, unpriced, choice.id);
        assert(decision.variants.at(decision.selected).name != "fuse_sfu_fma");
    }

    // Memory-bound target: removing SFU ops cannot beat HBM wall -> keep original.
    {
        machine::Target mem_bound;
        mem_bound.peak_flops = 1e14;
        mem_bound.scalar_flops = 1e14;
        mem_bound.sfu_flops = 1e15;
        mem_bound.bandwidth = 5e11;
        mem_bound.launch_us = 2.;
        mem_bound.sms = 64;
        fusion::Options opts;
        opts.target = &mem_bound;
        opts.numerics = Policy::Numerical;
        const auto choices = plan(body, {1}, opts);
        assert(choices.size() == 1);
        const auto decision = fusion::assess(choices.front(), mem_bound, choices.front().id);
        assert(decision.selected == 0);
    }

    // SFU-bound target: dropping sfu_ops to zero strictly reduces latency and
    // causes the unified physical planner to select fuse_sfu_fma automatically.
    {
        machine::Target sfu_bound;
        sfu_bound.peak_flops = 1e14;
        sfu_bound.scalar_flops = 1e14;
        sfu_bound.sfu_flops = 1e10;
        sfu_bound.bandwidth = 1e13;
        sfu_bound.launch_us = 2.;
        sfu_bound.sms = 64;
        fusion::Options opts;
        opts.target = &sfu_bound;
        opts.numerics = Policy::Numerical;
        const auto choices = plan(body, {1}, opts);
        assert(choices.size() == 1);
        const auto& choice = choices.front();
        const auto approx =
            std::ranges::find(choice.alternatives, fusion::Strategy::FuseApprox, &fusion::Candidate::strategy);
        assert(approx != choice.alternatives.end());
        assert(choice.original && choice.original->sfu_ops > 0.);
        assert(approx->cost && approx->cost->sfu_ops == 0.);
        assert(approx->cost->us < choice.original->us);
        const auto decision = fusion::assess(choice, sfu_bound, choice.id);
        assert(decision.variants.at(decision.selected).name == "fuse_sfu_fma");
    }

    // Calibrated SM75/SM80 (SFU:FP32 = 0.125) vs SM89+ (0.0625) crossover:
    // On 0.125 hardware (high-BW compute-bound), sigmoid's 2 SFU ops cost 16 FLOP-eq
    // < 28 FLOP Estrin -> keep exact; on 0.0625 hardware, 2 SFU ops cost 32 FLOP-eq
    // > 28 FLOP Estrin -> offload to fuse_sfu_fma. Exact erf gelu (~26 scalar ops)
    // beats 20-op Estrin on both ratios when compute-bound.
    {
        auto make_target = [](double ratio) {
            machine::Target t;
            t.peak_flops = 1e14;
            t.scalar_flops = 1e14;
            t.sfu_flops = 1e14 * ratio;
            t.bandwidth = 1e15; // high BW to isolate compute/SFU crossover
            t.launch_us = 2.;
            t.sms = 64;
            return t;
        };
        const machine::Target sm75_like = make_target(0.125);
        const machine::Target sm89_like = make_target(0.0625);

        fusion::Options o75;
        o75.target = &sm75_like;
        o75.numerics = Policy::Numerical;
        const auto c75 = plan(body, {1}, o75);
        assert(c75.size() == 1);
        assert(fusion::assess(c75.front(), sm75_like, c75.front().id).selected == 0);

        fusion::Options o89;
        o89.target = &sm89_like;
        o89.numerics = Policy::Numerical;
        const auto c89 = plan(body, {1}, o89);
        assert(c89.size() == 1);
        const auto d89 = fusion::assess(c89.front(), sm89_like, c89.front().id);
        assert(d89.variants.at(d89.selected).name == "fuse_sfu_fma");

        const std::vector<Term> gelu_body{op(0, "argument"), op(1, "gelu", {0})};
        const auto g75 = plan(gelu_body, {1}, o75);
        assert(g75.size() == 1);
        const auto dg75 = fusion::assess(g75.front(), sm75_like, g75.front().id);
        assert(dg75.variants.at(dg75.selected).name == "fuse_sfu_fma");
    }
}

} // namespace

int
main() {
    machine::Target hardware;
    hardware.peak_flops = 1e13;
    hardware.bandwidth = 4e11;
    hardware.launch_us = 2.;
    hardware.sms = 48;
    fusion::Options settings;
    settings.target = &hardware;
    settings.numerics = Policy::Numerical;
    branched(settings);
    tiles(settings);
    staging(settings);
    contract(settings);
    pipeline(settings);
    state_pack(settings);
    port_domains(settings);
    dependencies(settings);
    private_shape(settings);
    arithmetic_domains(settings);
    library_provider(settings);
    sfu_approx_planning();
}
