#include "proofline/transformation/tensor_ir.hpp"
#include "proofline/semantics/module_path.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::transformation::tensor_ir;
using proofline::semantics::Effect;
using proofline::semantics::Program;
using proofline::semantics::Shape;
using proofline::semantics::Term;
using proofline::transformation::rewrites::Numerics;
using proofline::transformation::rewrites::RewritePolicy;
using Ids = std::vector<Id>;

Function
lower(std::vector<Term> terms, Ids outputs) {
    Program program;
    program.functions.push_back({"Net.forward", "Net", {}, {}, {}, std::move(terms), outputs});
    return optimize(program).functions.at(0);
}

Term
matrix(Id id, std::string op, Ids inputs, Shape shape) {
    Term term{id, std::move(op), std::move(inputs)};
    term.type.shape = std::move(shape);
    term.type.dtype = "float32";
    term.type.device = "cuda:0";
    term.location = {1, static_cast<std::size_t>(id), static_cast<std::size_t>(id + 1)};
    return term;
}

void
reassociate() {
    // The second weight is read after the first product. Replacing the
    // earlier product in situ would create an invalid forward reference.
    Program program;
    program.functions.push_back(
        {"Chain.forward",
         "Chain",
         {},
         {"x"},
         {},
         {matrix(0, "argument", {}, {"256", "16"}),
          matrix(1, "parameter", {}, {"16", "256"}),
          matrix(2, "matmul", {0, 1}, {"256", "256"}),
          matrix(3, "parameter", {}, {"256", "16"}),
          matrix(4, "matmul", {2, 3}, {"256", "16"})},
         {4}}
    );
    assert(optimize(program).functions.front().edits.empty());
    RewritePolicy algebraic;
    algebraic.numerics = Numerics::Algebraic;
    const Module optimized = optimize(program, algebraic);
    const Function& chain = optimized.functions.at(0);
    const Edit& edit = chain.edits.at(0);
    assert(edit.action == Action::Reassociate && edit.before == Ids({4, 2}));
    assert(edit.original_work == 4194304 && edit.replacement_work == 262144);
    const Block& block = chain.blocks.at(0);
    const Instruction& inner = block.instructions.at(3);
    const Instruction& outer = block.instructions.at(4);
    assert(inner.term.id == 5 && inner.term.inputs == Ids({1, 3}));
    assert(inner.term.type.shape == Shape({"16", "16"}));
    assert(inner.origins == Ids({4, 2}) && outer.origins == inner.origins);
    assert(outer.term.id == 4 && outer.term.inputs == Ids({0, 5}));
    assert(outer.term.location == program.functions.front().terms.back().location);
    assert(block.launches.size() == 2 && block.launches[1].dependencies == Ids{5});
    auto& function = program.functions.front();
    assert(function.terms[2].inputs == Ids({0, 1}) && function.terms[4].inputs == Ids({2, 3}));
    function.outputs.push_back(2);
    assert(optimize(program, algebraic).functions.front().edits.empty());
    function.outputs.pop_back();
    function.terms[3].type.shape = Shape{"257", "16"};
    assert(optimize(program, algebraic).functions.front().edits.empty());
    function.terms[3].type.shape = Shape{"N", "16"};
    assert(optimize(program, algebraic).functions.front().edits.empty());
}

void
reuse() {
    const Function reused = lower(
        {{0, "argument"},
         {1, "relu", {0}},
         {2, "neg", {0}},
         {3, "relu", {0}},
         {4, "add", {1, 3}},
         {5, "return", {4}, Effect::Host}},
        {4}
    );
    assert(reused.edits.at(0).action == Action::Erase && reused.edits.at(0).before == Ids{2});
    assert(reused.edits.at(1).action == Action::Reuse && reused.edits.at(1).after == Ids{1});
    const auto& block = reused.blocks.at(0);
    assert(block.instructions.at(1).origins == Ids({1, 3}));
    assert(block.instructions.at(2).term.inputs == Ids({1, 1}));
    assert(block.launches.at(0).members == Ids({1, 4}));

    Term first{1, "gelu", {0}};
    first.attributes["approximate"] = "none";
    Term second{2, "gelu", {0}};
    second.attributes["approximate"] = "tanh";
    assert(lower({{0, "argument"}, first, second, {3, "add", {1, 2}}}, {3}).edits.empty());
    const auto visible =
        lower({{0, "argument"}, {1, "relu", {0}}, {2, "relu", {0}}, {3, "tuple", {1, 2}}}, {3});
    assert(visible.edits.empty());
}

void
operator_identity() {
    Term free{2, "add", {0, 1}};
    free.target = "torch.add";
    Term method{3, "add", {0, 1}};
    method.receiver = "x";
    const Function fused =
        lower({{0, "argument"}, {1, "argument"}, free, method, {4, "add", {2, 3}}}, {4});
    assert(fused.edits.size() == 1 && fused.edits[0].action == Action::Reuse);
    assert(fused.blocks.at(0).instructions.at(2).origins == Ids({2, 3}));
    assert(fused.blocks.at(0).instructions.at(2).term.target == "torch.add");

    // Method form x.where(mask, y) reverses the first two argument roles.
    // The operator name alone is insufficient to identify an expression.
    free.op = method.op = "where";
    free.target = "torch.where";
    free.inputs = method.inputs = {0, 1, 0};
    assert(lower({{0, "argument"}, {1, "argument"}, free, method, {4, "add", {2, 3}}}, {4})
               .edits.empty());
}

void
computation() {
    using namespace proofline::semantics;
    Program program;
    Model base{"Base"};
    base.members = {
        {"layers", "module", "torch.nn.ModuleList", {}, {}, {{"length", "2"}}},
        {"layers[*]", "module", "torch.nn.Sequential", {}, {}, {{"length", "2"}}},
        {"layers[*][0]", "module", "torch.nn.Sequential", {}, {}, {{"length", "2"}}},
        {"layers[*][0][0]",
         "module",
         "torch.nn.Linear",
         {},
         {},
         {{"in_features", "16"}, {"out_features", "32"}}},
        {"layers[*][0][1]", "module", "torch.nn.GELU", {}, {}, {{"approximate", "'tanh'"}}},
        {"layers[*][1]",
         "module",
         "torch.nn.Linear",
         {},
         {},
         {{"in_features", "32"}, {"out_features", "16"}, {"bias", "False"}}}
    };
    program.models = {std::move(base), {"Child", {}, {}, {}, {"Child", "Base"}}};
    Term input = matrix(1, "argument", {}, {"4", "16"});
    Term group = matrix(2, "call_module", {1}, {"4", "16"});
    group.effect = Effect::Opaque;
    group.target = "torch.nn.Sequential.forward";
    group.attributes["member"] = "layers[1]";
    group.receiver = "self.layers[1]";
    program.functions.push_back(
        {"Child.forward",
         "Child",
         {},
         {},
         {},
         {input, group, {3, "return", {2}, Effect::Host}, {19, "neg", {1}}},
         {2}}
    );
    const Modules modules(program);
    const Member* parent = modules.member("Child", "layers[1]");
    assert(parent && modules.leaves("Child", *parent)->size() == 3);
    assert(!modules.member("Child", "layers[2]"));
    const auto optimized = optimize(program);
    const auto& fn = optimized.functions.at(0);
    const auto& call = fn.computation.calls.at(2);
    assert(call.steps.size() == 3 && call.steps.back() == 2 && call.steps.front() > 19);
    assert(call.effect == Effect::Opaque);
    assert(call.containers.size() == 2);
    assert(call.containers[0].begin == 0 && call.containers[0].end == 3);
    assert(call.containers[1].begin == 0 && call.containers[1].end == 2);
    const auto paths = step_paths(call);
    assert(paths == std::vector<std::vector<std::size_t>>({{0, 0}, {0, 1}, {1}}));
    ModuleCall mixed;
    mixed.steps = {1, 2};
    mixed.containers = {
        {"outer", {}, 4, 0, 2},
        {"empty", {}, 0, 0, 0},
        {"inner", {}, 2, 1, 2},
        {"nested_empty", {}, 0, 1, 1},
        {"trailing_empty", {}, 0, 2, 2}
    };
    assert(step_paths(mixed) == std::vector<std::vector<std::size_t>>({{1}, {2, 1}}));
    const ModuleStep& up = fn.computation.steps.at(call.steps[0]);
    const ModuleStep& activation = fn.computation.steps.at(call.steps[1]);
    const ModuleStep& down = fn.computation.steps.at(call.steps[2]);
    assert(up.member == "layers[1][0][0]" && up.receiver == "self.layers[1][0][0]");
    assert(up.inputs.size() == 3 && up.type.shape == Shape({"4", "32"}));
    assert(down.inputs.size() == 2 && down.type.shape == Shape({"4", "16"}));
    assert(activation.ordinal == 1 && activation.op == "gelu");
    assert(std::get<std::string>(activation.observations.at("approximate")) == "tanh");
    assert(activation.inputs == Ids{up.id} && down.inputs[0] == activation.id);
    const StateRead& weight = fn.computation.states.at(up.inputs.at(1));
    assert(weight.implicit && weight.type.shape == Shape({"32", "16"}));
    assert(weight.receiver == "self.layers[1][0][0].weight");
    assert(fn.computation.origin(weight.id) == group.id);
    assert(fn.blocks.at(0).instructions.at(1).term.op == "call_module");
    const auto& block = fn.compute_blocks().at(0);
    assert(block.instructions.size() == 8);
    assert(!block.launches.empty());
    Definitions definitions;
    for (const auto& instruction : block.instructions)
        definitions.emplace(instruction.term.id, &instruction.term);
    const auto projection = state_projection(*definitions.at(up.id), fn.computation, definitions);
    assert(projection && projection->weight == weight.id && projection->input == input.id);
    assert(definitions.at(up.id)->effect == Effect::Pure);
    assert(definitions.at(2)->inputs == down.inputs);
}

void
module_effects() {
    using namespace proofline::semantics;
    Program program;
    Model model{"Net"};
    model.members = {
        {"body", "module", "torch.nn.Sequential", {}, {}, {{"length", "3"}}},
        {"body[0]", "module", "torch.nn.Dropout"},
        {"body[1]", "module", "torch.nn.ReLU", {}, {}, {{"inplace", "True"}}},
        {"body[2]", "module", "torch.nn.Sigmoid"},
        {"table",
         "module",
         "torch.nn.Embedding",
         {},
         {},
         {{"num_embeddings", "8"}, {"embedding_dim", "4"}, {"max_norm", "1.0"}}}
    };
    program.models.push_back(std::move(model));
    Term embedding{2, "call_module", {1}, Effect::Opaque};
    embedding.attributes = {{"member", "table"}};
    embedding.dependencies = {0};
    Term body{3, "call_module", {2}, Effect::Opaque};
    body.attributes = {{"member", "body"}, {"keywords", "input"}};
    program.functions.push_back(
        {"Net.forward", "Net", {}, {}, {}, {{0, "argument"}, {1, "argument"}, embedding, body}, {3}}
    );
    const auto optimized = optimize(program);
    const auto& fn = optimized.functions.front();
    assert(fn.computation.steps.at(2).effect == Effect::State);
    const auto& block = fn.compute_blocks().at(1);
    const Term& weight = block.instructions[0].term;
    const Term& gather = block.instructions[1].term;
    const Term& borrowed = block.instructions[2].term;
    const auto& relu = block.instructions[3];
    assert(weight.op == "parameter" && gather.op == "embedding");
    assert(weight.dependencies == Ids{0} && gather.dependencies == Ids{0});
    assert(gather.writes == Ids{weight.id} && !gather.alias);
    assert(borrowed.op == "dropout" && borrowed.alias == gather.id);
    assert(relu.term.effect == Effect::Write && relu.term.alias == borrowed.id);
    assert(relu.storage == gather.id && relu.version == 1);
    assert(block.instructions[4].input_versions == std::vector<std::size_t>{1});

    program.functions[0].terms.back().attributes["starred"] = "0";
    const auto unpack = optimize(program);
    assert(
        unpack.functions.front().compute_blocks().back().instructions.back().term.op
        == "call_module"
    );
}

void
bindings() {
    using namespace proofline::semantics;
    Program program;
    Model model{"Net"};
    model.members = {
        {"projection",
         "module",
         "torch.nn.Linear",
         {},
         {},
         {{"in_features", "16"}, {"out_features", "32"}, {"bias", "False"}}}
    };
    program.models.push_back(std::move(model));
    Term module{2, "member", {0}};
    module.attributes = {{"name", "projection"}, {"kind", "module"}};
    module.receiver = "self";
    Term weight{3, "attribute", {2}, Effect::Opaque};
    weight.attributes = {{"name", "weight"}};
    Term bias{4, "attribute", {2}, Effect::Opaque};
    bias.attributes = {{"name", "bias"}};
    Term read{6, "parameter", {0}};
    read.receiver = "self";
    read.attributes = {{"name", "layers[1]"}, {"binding", "alias[-1]"}};
    program.functions.push_back(
        {"Net.forward",
         "Net",
         {},
         {},
         {},
         {{0, "argument"},
          {1, "argument"},
          module,
          weight,
          bias,
          {5, "linear", {1, 3, 4}},
          read,
          {7, "return", {5}, Effect::Host}},
         {5},
         {{"local.6", "external"}, {"captured.external", "true"}}}
    );
    const auto optimized = optimize(program);
    const auto& fn = optimized.functions.front();
    const auto& logical = fn.blocks.front();
    assert(logical.outputs == Ids({5, 6}));
    assert(logical.instructions.at(4).term.op == "attribute");
    const auto& computation = fn.computation;
    assert(computation.states.at(3).receiver == "self.projection.weight");
    assert(computation.states.at(4).absent);
    assert(computation.states.at(6).receiver == "alias[-1]");
    Definitions terms;
    for (const auto& instruction : fn.compute_blocks().front().instructions)
        terms.emplace(instruction.term.id, &instruction.term);
    assert(logical.instructions.at(4).term.effect == Effect::Opaque);
    assert(terms.at(3)->op == "parameter" && terms.at(3)->effect == Effect::Pure);
    assert(terms.at(4)->op == "constant" && terms.at(4)->effect == Effect::Pure);
    const auto result = state_projection(*terms.at(5), computation, terms);
    assert(result && result->weight == 3 && !result->bias);
}

void
domains() {
    using namespace proofline::semantics;
    Term data{0, "argument"};
    assert(value_kind(data) == ValueKind::Unknown && is_tensor_operand(data));
    data.type.shape = Shape{};
    assert(value_kind(data) == ValueKind::Tensor && is_tensor_operand(data));
    assert(!is_tensor_operand(Term{1, "item", {0}}));
    Term selector{2, "slice", {0}};
    assert(value_kind(selector) == ValueKind::Aggregate);
    selector.target = "aten.slice.Tensor";
    assert(is_tensor_operand(selector));
    assert(value_kind(Term{3, "size", {0}}) == ValueKind::Dimensions);
    assert(value_kind(Term{4, "size", {0, 1}}) == ValueKind::Scalar);
}

void
order() {
    Term view{1, "view", {0}};
    view.alias = 0;
    Term write{3, "add_", {1}, Effect::Write};
    write.alias = 1;
    const auto mutation = lower(
        {{0, "argument"}, view, {2, "relu", {0}}, write, {4, "relu", {0}}, {5, "add", {2, 4}}},
        {5}
    );
    assert(mutation.edits.empty());
    const auto& ops = mutation.blocks.front().instructions;
    assert(ops[2].input_versions == std::vector<std::size_t>{0});
    assert(ops[3].storage == 0 && ops[3].version == 1);
    assert(ops[4].input_versions == std::vector<std::size_t>{1});
    assert(ops[4].fences == Ids{3});

    Term later{3, "relu", {0}};
    later.dependencies = {2};
    const auto ordered = lower({{0, "argument"}, {2, "relu", {0}}, later}, {3});
    assert(ordered.edits.empty() && ordered.blocks.size() == 2);
    assert(ordered.blocks.front().outputs == Ids({0, 2}));
    const auto& guarded = ordered.blocks.back();
    assert(guarded.arguments == Ids({0, 2}));
    assert(guarded.instructions.front().fences == Ids{2});
    assert(guarded.instructions.front().term.inputs == Ids{0});
    assert(guarded.launches.front().inputs == Ids{0});
    assert(guarded.launches.front().dependencies == Ids{2});

    Term store{4, "gpu.store", {0, 3}, Effect::Write};
    store.writes = {0};
    const auto device = lower(
        {{0, "argument"},
         {1, "gpu.load", {0}, Effect::State},
         {2, "constant"},
         {3, "add", {1, 2}},
         store},
        {}
    );
    assert(device.blocks.at(0).launches.empty());
    assert(device.blocks.at(0).instructions.back().term.writes == Ids{0});
}

void
branches() {
    Program program;
    program.functions.push_back(
        {"Branch.forward",
         "Branch",
         {},
         {"x"},
         {{0, 0, "entry"}, {1, 0, "then", 1}, {2, 0, "else", 1}},
         {{0, "argument"},
          {1, "gt", {0, 0}},
          {2, "relu", {0}, Effect::Pure, {}, 1},
          {3, "relu", {0}, Effect::Pure, {}, 2},
          {4, "phi", {1, 2, 3}}},
         {4}}
    );
    const auto optimized = optimize(program);
    const auto& branch = optimized.functions.at(0);
    assert(branch.edits.empty());
    assert(branch.blocks.size() == 4);
    assert(branch.blocks[1].scope == 1 && branch.blocks[1].arguments == Ids{0});
    assert(branch.blocks[2].scope == 2 && branch.blocks[2].outputs == Ids{3});
    assert(branch.blocks[3].scope == 0 && branch.blocks[3].arguments == Ids({1, 2, 3}));
}

void
inline_helpers() {
    Program program;
    program.functions.push_back(
        {"layers.activation",
         {},
         {1, 0, 40},
         {"x"},
         {},
         {{0, "argument"},
          {1, "relu", {0}, Effect::Pure, {1, 6, 12}},
          {2, "mul", {1, 0}, Effect::Pure, {1, 6, 16}},
          {3, "return", {2}, Effect::Host}},
         {2}}
    );
    Term call{20, "call", {10}, Effect::Opaque, {0, 100, 116}};
    call.target = "layers.activation";
    program.functions.push_back(
        {"model.Net.forward",
         "model.Net",
         {},
         {"x"},
         {},
         {{10, "argument"}, call, {30, "neg", {20}}},
         {30}}
    );
    const Module joint = optimize(program);
    const Function& caller = joint.functions.at(1);
    const auto& site = caller.inlines.at(0);
    assert(site.target == "layers.activation" && site.call == 20);
    assert(site.arguments.at(0).first == 0 && site.arguments.at(0).second == 10);
    assert(site.results.at(1).first == 2 && site.results.at(1).second == 20);
    const Block& block = caller.blocks.at(0);
    assert(block.instructions.at(1).term.location.file == 1);
    assert(block.instructions.at(3).term.op == "neg");
    assert(block.launches.at(0).members == Ids({site.results.at(0).second, 20, 30}));
    assert(joint.functions.size() == 2 && program.functions.at(1).terms.at(1).op == "call");

    Term& source = program.functions.at(1).terms.at(1);
    source.attributes["decorated"] = "true";
    assert(optimize(program).functions.at(1).inlines.empty());
    source.attributes.clear();
    source.op = "call_module";
    assert(optimize(program).functions.at(1).inlines.empty());
    source.op = "call";
    program.functions[0].terms[1].effect = Effect::Random;
    assert(optimize(program).functions.at(1).inlines.empty());
    program.functions[0].terms[1].effect = Effect::Pure;
    program.functions.at(1).terms.pop_back();
    program.functions.at(1).outputs = {20};
    assert(optimize(program).functions.at(1).inlines.empty());

    // The logical call is opaque, but a pointwise module can compose
    // with an inlined activation exactly as a functional pointwise op.
    program.models.push_back({"model.Net", {}, {}, {{"gate", "module", "torch.nn.Sigmoid"}}});
    Term gate{30, "call_module", {20}, Effect::Opaque};
    gate.attributes["member"] = "gate";
    program.functions.at(1).terms.push_back(gate);
    program.functions.at(1).outputs = {30};
    const auto composed = optimize(program);
    const auto& net = composed.functions.at(1);
    assert(net.inlines.size() == 1 && net.inlines[0].call == 20);
    assert(net.compute_blocks().front().launches.at(0).members.back() == 30);
}
} // namespace

int
main() {
    reassociate();
    reuse();
    operator_identity();
    computation();
    module_effects();
    bindings();
    domains();
    order();
    branches();
    inline_helpers();
    try {
        (void)lower({{1, "add", {0, 0}}}, {1});
        assert(false);
    } catch (const std::invalid_argument&) {}
}
