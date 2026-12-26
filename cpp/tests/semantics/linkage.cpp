#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace {
using namespace proofline::semantics;

Term
arg(Id id, std::string name) {
    return {.id = id, .op = "argument", .attributes = {{"name", name}}};
}

Term
child(Id id, Id input, const std::string& field) {
    return {
        .id = id,
        .op = "call_module",
        .inputs = {input},
        .effect = Effect::Opaque,
        .location = {1, 100, 150},
        .attributes = {{"member", field}},
        .target = "layers.Chain.forward",
        .receiver = "self." + field
    };
}

Program
project() {
    Model base{.symbol = "layers.Chain"};
    base.members.push_back(
        {.name = "u",
         .kind = "parameter",
         .type = {Shape{"k", "n"}},
         .attributes = {{"default.k", "1"}, {"default.n", "2"}}}
    );
    Model model{.symbol = "app.Model"};
    model.members.push_back(
        {.name = "chain",
         .kind = "module",
         .target = base.symbol,
         .attributes = {{"arg.0", "16"}, {"kw.n", "4 * 64"}}}
    );
    const Model subclass{
        .symbol = "app.Derived",
        .bases = {model.symbol},
        .mro = {"app.Derived", model.symbol}
    };
    const Function init{
        .symbol = "layers.Chain.__init__",
        .owner = base.symbol,
        .parameters = {"self", "k", "n"}
    };
    const Function compute{
        .symbol = "layers.Chain.forward",
        .owner = base.symbol,
        .location = {0, 180, 215},
        .parameters = {"self", "x"},
        .terms =
            {arg(0, "self"),
             arg(1, "x"),
             {.id = 2, .op = "parameter", .inputs = {0}, .attributes = {{"name", "u"}}},
             {.id = 3, .op = "matmul", .inputs = {1, 2}}},
        .outputs = {3}
    };
    const Function run{
        .symbol = "app.Model.forward",
        .owner = model.symbol,
        .parameters = {"self", "small", "large"},
        .terms =
            {arg(0, "self"),
             arg(1, "small"),
             arg(2, "large"),
             child(3, 1, "chain"),
             child(4, 2, "chain"),
             child(5, 1, "chain")},
        .outputs = {4}
    };
    return {{base, model, subclass}, {init, compute, run}, {{"revision", "test"}}};
}

void
check_calls(const Program& program) {
    const LinkRequest request{
        "Derived",
        {{"0", {Shape{"8", "16"}}}, {"large", {Shape{"256", "16"}}}}
    };
    const Linkage graph = link_program(program, request);
    assert(graph.program.attributes == program.attributes);
    assert(graph.functions.size() == 2 && graph.calls.size() == 3 && graph.roots.size() == 1);
    const auto& root = graph.functions.back();
    assert(root.symbol == "app.Model.forward");
    assert(graph.functions.front().inputs.at("x").shape == Shape({"x_axis0", "16"}));
    assert(root.facts.at(3).type.shape == Shape({"8", "256"}));
    assert(root.facts.at(4).type.shape == Shape({"256", "256"}));
    assert(root.facts.at(5).type.shape == root.facts.at(3).type.shape);
    const auto site = [&](Id id) -> const CallEdge& {
        return *std::ranges::find(graph.calls, id, &CallEdge::site);
    };
    assert(site(3).target == site(4).target && site(3).target == site(5).target);
    assert(site(3).inputs.at("x").shape == Shape({"8", "16"}));
    assert(site(4).inputs.at("x").shape == Shape({"256", "16"}));
    assert(site(4).location == SourceSpan({1, 100, 150}));
    assert(site(4).original_target == "layers.Chain.forward" && site(4).receiver == "self.chain");
    assert(graph.program.functions.front().location == SourceSpan({0, 180, 215}));
    assert(!program.functions.back().terms.back().type.shape);
}

void
check_composition() {
    const Function map{.symbol = "a", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function next{.symbol = "b", .parameters = {"x"}, .terms = {arg(0, "x")}, .outputs = {0}};
    const Function root{
        .symbol = "main",
        .parameters = {"value"},
        .terms =
            {arg(0, "value"),
             {.id = 1, .op = "call", .inputs = {0}, .target = "a"},
             {.id = 2,
              .op = "call",
              .inputs = {1},
              .attributes = {{"keywords", "x"}},
              .target = "b"}},
        .outputs = {2}
    };
    const auto linked =
        link_program({{}, {map, next, root}}, {"main", {{"value", {Shape{"B", "16"}}}}});
    assert(linked.functions.back().facts.at(2).type.shape == Shape({"B", "16"}));
    assert(linked.calls.back().inputs.at("x").shape == Shape({"B", "16"}));
}

void
check_indirect_selection() {
    // Both results arrive after the initial descending walk. Their list
    // remains untyped, but cat reads through it to both changed shapes.
    const Function doubled{
        .symbol = "twice",
        .parameters = {"x"},
        .terms = {arg(4, "x"), {.id = 7, .op = "add", .inputs = {4, 4}}},
        .outputs = {7}
    };
    const Function
        finish{.symbol = "finish", .parameters = {"x"}, .terms = {arg(3, "x")}, .outputs = {3}};
    const Function root{
        .symbol = "main",
        .parameters = {"small", "large"},
        .terms =
            {arg(12, "small"),
             arg(19, "large"),
             {.id = 24, .op = "call", .inputs = {12}, .target = "twice"},
             {.id = 28, .op = "call", .inputs = {19}, .target = "twice"},
             {.id = 31, .op = "list", .inputs = {24, 28}},
             {.id = 40, .op = "cat", .inputs = {31}},
             {.id = 56, .op = "call", .inputs = {40}, .target = "finish"}},
        .outputs = {56}
    };
    const auto linked = link_program(
        {{}, {doubled, finish, root}},
        {"main", {{"small", {Shape{"3", "16"}}}, {"large", {Shape{"5", "16"}}}}}
    );
    assert(linked.functions.size() == 3);
    assert(linked.functions.front().inputs.at("x").shape == Shape({"x_axis0", "16"}));
    assert(linked.calls.back().inputs.at("x").shape == Shape({"8", "16"}));
    assert(linked.functions.back().facts.at(56).type.shape == Shape({"8", "16"}));
}

void
check_inherited_entry() {
    Program program;
    program.models = {
        {.symbol = "a.Base"},
        {.symbol = "derived.Child",
         .members =
             {{.name = "projection",
               .kind = "module",
               .target = "torch.nn.Linear",
               .attributes = {{"in_features", "16"}, {"out_features", "512"}}}},
         .mro = {"derived.Child", "a.Base"}}
    };
    program.functions = {
        {.symbol = "a.Base.forward",
         .owner = "a.Base",
         .parameters = {"self", "x"},
         .terms =
             {arg(0, "self"),
              arg(1, "x"),
              {.id = 2,
               .op = "call_method",
               .inputs = {1},
               .attributes = {{"member", "projection"}},
               .receiver = "self"}},
         .outputs = {2}}
    };
    const auto linked = link_program(program, {"Child.forward", {{"x", {Shape{"B", "16"}}}}});
    assert(linked.roots.front() == "a.Base.forward");
    assert(linked.functions.front().facts.at(2).type.shape == Shape({"B", "512"}));
}

void
check_cycles() {
    const Function a{
        .symbol = "a",
        .terms = {{.id = 0, .op = "call", .target = "b"}},
        .outputs = {0}
    };
    const Function b{
        .symbol = "b",
        .terms = {{.id = 0, .op = "call", .target = "a"}},
        .outputs = {0}
    };
    const Linkage graph = link_program({{}, {a, b}});
    assert(graph.functions.size() == 2 && graph.calls.size() == 2);
    assert(graph.calls.back().recursive && graph.calls.back().target == "a");
    assert(!graph.functions.front().facts.at(0).type.shape);
}

void
check_workload() {
    Program program = project();
    auto& caller = program.functions.back();
    caller.terms = {arg(0, "self"), arg(1, "x"), child(2, 1, "first"), child(3, 2, "second")};
    caller.parameters = {"self", "x"};
    caller.outputs = {3};
    program.models[1].members = {
        {.name = "first",
         .kind = "module",
         .target = "layers.Chain",
         .attributes = {{"arg.0", "in_features"}, {"arg.1", "hidden"}}},
        {.name = "second",
         .kind = "module",
         .target = "layers.Chain",
         .attributes = {{"arg.0", "hidden"}, {"arg.1", "out_features"}}}
    };
    const LinkRequest request{
        .entry = "Model",
        .inputs = {{"x", {Shape{"B", "in_features"}, "torch.float32"}}},
        .bindings = {{"B", "16"}, {"in_features", "12"}, {"hidden", "4"}, {"out_features", "2"}}
    };
    const auto linked = link_program(program, request);
    assert(linked.functions.size() == 2 && linked.calls.size() == 2);
    // Both calls share a body. The second site's shape depends on
    // evaluating the first site with its own constructor arguments.
    assert(linked.calls[0].members.at("u").shape == Shape({"12", "4"}));
    assert(linked.calls[1].members.at("u").shape == Shape({"4", "2"}));
    assert(linked.calls[1].inputs.at("x").shape == Shape({"16", "4"}));
    assert(linked.functions.front().inputs.at("x").shape == Shape({"16", "x_axis1"}));
    assert(
        linked.functions.front().members.at("u").shape == Shape({"state.u_axis0", "state.u_axis1"})
    );
    assert(linked.functions.back().facts.at(3).type.shape == Shape({"16", "2"}));
    assert(linked.functions.back().facts.at(3).type.dtype == "fp32");
    const CallEdge& edge = linked.calls.back();
    const auto standalone =
        link_program(program, {edge.target, edge.inputs, edge.members, edge.bindings});
    assert(standalone.functions.front().facts.at(3).type.shape == Shape({"16", "2"}));
    const auto local = edge_types(linked.functions.front(), edge);
    for (const auto& [id, row] : standalone.functions.front().facts)
        assert(local.at(id) == row.type);
    auto updated = request;
    updated.members = {{"second.u", {Shape{"hidden", "3"}}}};
    const auto alternate = link_program(program, updated);
    assert(alternate.calls[0].members.at("u").shape == Shape({"12", "4"}));
    assert(alternate.functions.back().facts.at(3).type.shape == Shape({"16", "3"}));
    assert(program.models.front().members.front().type.shape == Shape({"k", "n"}));
    assert(!program.functions.back().terms.back().type.shape);
}

void
check_sequential_slots() {
    Program program = project();
    auto& caller = program.functions.back();
    caller.parameters = {"self", "x"};
    caller.terms = {arg(0, "self"), arg(1, "x"), child(2, 1, "block")};
    caller.terms.back().target = "torch.nn.Sequential.forward";
    caller.outputs = {2};
    program.models[1].members = {
        {.name = "block",
         .kind = "module",
         .target = "torch.nn.Sequential",
         .attributes = {{"length", "2"}}},
        {.name = "block[0]",
         .kind = "module",
         .target = "torch.nn.Linear",
         .attributes = {{"in_features", "32"}, {"out_features", "16"}}},
        {.name = "block[1]",
         .kind = "module",
         .target = "torch.nn.Linear",
         .attributes = {{"in_features", "16"}, {"out_features", "8"}}}
    };
    const auto linked = link_program(program, {"Model", {{"x", {Shape{"B", "32"}}}}});
    const auto& summary = linked.functions.back();
    const auto& steps = summary.slots.at(2);
    assert(steps.size() == 2);
    assert(steps[0].type.shape == Shape({"B", "16"}));
    assert(steps[1].type.shape == Shape({"B", "8"}));
    assert(summary.facts.at(2).type == steps.back().type);

    const ValueType partial{std::nullopt, "fp16", "cuda:2"};
    const auto unranked = link_program(program, {"Model", {{"x", partial}}});
    const auto& body = unranked.program.functions.back();
    assert(body.sequence_types.at(2) == std::vector<ValueType>({partial, partial}));
    assert(unranked.functions.back().slots.at(2).empty());
    assert(unranked.functions.back().facts.at(2).type == partial);
}

void
check_container_axes() {
    const std::string path = R"(blocks[*].heads["a]\"b"][2].weight)";
    const std::string axis = "state." + path + "_axis0";
    const FunctionFacts shared{
        .facts = {{1, {.type = {Shape{axis, "2*" + axis, "broadcast(1, " + axis + ")"}}}}},
        .members = {{path, {Shape{axis, "4"}}}}
    };
    const CallEdge first{.members = {{path, {Shape{"7", "4"}}}}};
    const CallEdge second{.members = {{path, {Shape{"12", "4"}}}}};
    assert(edge_types(shared, first).at(1).shape == Shape({"7", "14", "7"}));
    assert(edge_types(shared, second).at(1).shape == Shape({"12", "24", "12"}));
    const Attributes hints{{"state.ffn", "prefix"}, {"width", "4"}, {"state.ffn[2].width", "7"}};
    assert(workload::substitute("width*state.ffn[2].width", hints) == "28");
    assert(workload::substitute("state.ffn[3].width", hints) == "state.ffn[3].width");
    assert(workload::substitute("'width'", hints) == "'width'");
}

void
check_state_names() {
    const auto program = project();
    for (const std::string key : {"u", "self.u", "Chain.u", "layers.Chain.u"}) {
        const auto linked = link_program(
            program,
            {"Chain", {{"x", {Shape{"2", "8"}}}}, {{key, {Shape{"8", "width"}}}}, {{"width", "16"}}}
        );
        assert(linked.functions.front().facts.at(3).type.shape == Shape({"2", "16"}));
        assert(linked.program.models.front().members.front().type.shape == Shape({"8", "16"}));
    }
}

void
check_host_demand() {
    Program program;
    program.functions.push_back(
        {.symbol = "math.rounded",
         .parameters = {"x", "block"},
         .terms =
             {arg(0, "x"),
              arg(1, "block"),
              {.id = 2, .op = "div", .inputs = {0, 1}},
              {.id = 3, .op = "call", .inputs = {2}, .target = "numpy.ceil"},
              {.id = 4, .op = "mul", .inputs = {3, 1}},
              {.id = 5, .op = "call", .inputs = {4}, .target = "builtins.int"}},
         .outputs = {5}}
    );
    const Linkage host = link_program(program);
    const auto& arithmetic = host.program.functions.front().terms;
    assert(host_only(arithmetic.at(2)) && host_only(arithmetic.at(4)));
    assert(is_tensor_operand(arithmetic.at(2)));
    assert(value_kind(arithmetic.at(5)) == ValueKind::Scalar);

    // A scalar tensor or an independent tensor return still needs the
    // ordinary computation. Demand does not alter the original image.
    const Linkage ranked = link_program(program, {"math.rounded", {{"x", {Shape{}}}}});
    assert(!host_only(ranked.program.functions.front().terms.at(2)));
    program.functions.front().outputs.push_back(2);
    const Linkage shared = link_program(program);
    assert(!host_only(shared.program.functions.front().terms.at(2)));
    assert(!host_only(program.functions.front().terms.at(2)));
}

} // namespace

int
main() {
    Program program = project();
    check_calls(program);
    check_composition();
    check_indirect_selection();
    check_inherited_entry();
    check_workload();
    check_state_names();
    check_host_demand();
    check_sequential_slots();
    check_container_axes();
    auto& calls = program.functions.back().terms;
    std::swap(calls[3], calls[4]);
    check_calls(program);
    check_cycles();
    program.models.push_back({.symbol = "other.Model"});
    for (const LinkRequest& request :
         std::vector<LinkRequest>{{"Model"}, {"Missing"}, {"Derived", {{"bad", {}}}}}) {
        try {
            (void)link_program(program, request);
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}
