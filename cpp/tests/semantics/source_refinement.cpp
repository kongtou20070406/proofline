#include "proofline/semantics/linkage.hpp"

#include <cassert>

namespace {
using namespace proofline::semantics;

FunctionFacts
analyze(Function function, const InputTypes& inputs = {}) {
    function.symbol = "f";
    function.parameters = {"x", "y"};
    auto linked = link_program({.functions = {std::move(function)}}, {"f", inputs});
    return std::move(linked.functions.front());
}

void
guarded_shape() {
    const FunctionFacts summary = analyze(
        {.blocks = {{0, 0, "entry"}, {1, 0, "then", 80}, {2, 0, "else", 80}},
         .terms =
             {{.id = 50, .op = "argument", .attributes = {{"name", "x"}}},
              {.id = 51, .op = "argument", .attributes = {{"name", "y"}}},
              {.id = 2, .op = "constant", .attributes = {{"kind", "int"}, {"value", "64"}}},
              {.id = 3, .op = "constant", .attributes = {{"kind", "int"}, {"value", "-1"}}},
              {.id = 4, .op = "size", .inputs = {50, 3}},
              {.id = 80, .op = "eq", .inputs = {4, 2}},
              {.id = 6, .op = "branch", .inputs = {80}},
              {.id = 7, .op = "relu", .inputs = {50}, .block = 1},
              {.id = 8, .op = "relu", .inputs = {51}, .block = 1},
              {.id = 9, .op = "relu", .inputs = {50}, .block = 2},
              {.id = 10, .op = "phi", .inputs = {80, 7, 9}}}},
        {{"x", {Shape{"B", "D"}, "float16", "cuda:1", "strided"}},
         {"y", {Shape{"D", "N"}, "float32", "cpu"}}}
    );
    const auto& source = summary.invariants;
    const auto& linked = summary.refinements;
    assert(source.at_use(7, 50)->axes.at(-1) == "64");
    assert(!source.at_use(7, 50)->rank);
    assert(linked.at_use(7, 50)->type.shape == Shape({"B", "64"}));
    assert(linked.at_use(8, 51)->type.shape == Shape({"64", "N"}));
    assert(linked.at_use(9, 50)->type.shape == Shape({"B", "D"}));
    assert(linked.value(50)->type.shape == Shape({"B", "D"}));
    assert(!linked.value(50)->contiguous);
    assert(linked.value(10)->rank == 2);
    assert(linked.value(10)->type.dtype == "fp16");
    assert(linked.value(10)->type.device == "cuda:1");
    assert(linked.value(10)->type.shape->front() == "B");
    assert(linked.value(10)->type.shape->back() != "64");
}

void
mutation_through_view() {
    const FunctionFacts summary = analyze(
        {.blocks = {{0, 0, "entry"}, {1, 0, "then", 3}, {2, 0, "else", 3}},
         .terms =
             {{.id = 1, .op = "argument", .attributes = {{"name", "x"}}},
              {.id = 2, .op = "detach", .inputs = {1}, .alias = 1},
              {.id = 3, .op = "is_contiguous", .inputs = {1}},
              {.id = 4, .op = "branch", .inputs = {3}},
              {.id = 5, .op = "relu", .inputs = {1}, .block = 1},
              {.id = 6,
               .op = "resize_",
               .inputs = {2},
               .effect = Effect::Write,
               .block = 1,
               .alias = 2},
              {.id = 7, .op = "relu", .inputs = {1}, .block = 1},
              {.id = 8, .op = "relu", .inputs = {1}, .block = 2},
              {.id = 9, .op = "relu", .inputs = {1}}}},
        {{"x", {Shape{"B", "D"}}}}
    );
    const auto& linked = summary.refinements;
    assert(linked.value(2)->storage == 1);
    assert(linked.at_use(5, 1)->contiguous == true);
    assert(!linked.at_use(7, 1)->contiguous && !linked.at_use(7, 1)->rank);
    assert(linked.at_use(8, 1)->contiguous == false);
    assert(linked.at_use(8, 1)->rank == 2);
    assert(!linked.at_use(9, 1)->rank);
}

void
guarded_return() {
    const Function move{
        .symbol = "move",
        .parameters = {"x"},
        .blocks = {{0, 0, "entry"}, {1, 0, "then", 1}, {2, 0, "else", 1}},
        .terms =
            {{.id = 0, .op = "argument", .attributes = {{"name", "x"}}},
             {.id = 1, .op = "is_cuda", .inputs = {0}},
             {.id = 2, .op = "branch", .inputs = {1}},
             {.id = 3, .op = "return", .inputs = {0}, .block = 1},
             {.id = 4, .op = "cuda", .inputs = {0}, .block = 2},
             {.id = 5, .op = "return", .inputs = {4}, .block = 2}},
        .outputs = {0, 4}
    };
    const Function caller{
        .symbol = "caller",
        .parameters = {"x"},
        .terms =
            {{.id = 0, .op = "argument", .attributes = {{"name", "x"}}},
             {.id = 1, .op = "call", .inputs = {0}, .target = "move"},
             {.id = 2, .op = "is_cuda", .inputs = {1}}},
        .outputs = {2}
    };
    const auto linked = link_program({.functions = {move, caller}}, {"caller"});
    assert(linked.functions.size() == 2);
    const auto& result = linked.functions.back();
    assert(result.refinements.value(1)->cuda == true);
    assert(result.facts.at(2).scalar == "True");
}

void
normalization_precision() {
    const FunctionFacts summary = analyze(
        {.terms =
             {{.id = 0, .op = "argument", .attributes = {{"name", "x"}}},
              {.id = 1, .op = "constant", .attributes = {{"kind", "int"}, {"value", "-1"}}},
              {.id = 2, .op = "constant", .attributes = {{"kind", "int"}, {"value", "3"}}},
              {.id = 3, .op = "global", .target = "torch.float32"},
              {.id = 4, .op = "constant", .attributes = {{"kind", "bool"}, {"value", "True"}}},
              {.id = 5,
               .op = "softmax",
               .inputs = {0, 1, 2},
               .target = "torch.nn.functional.softmax"},
              {.id = 6,
               .op = "softmax",
               .inputs = {0, 1, 2, 3},
               .target = "torch.nn.functional.softmax"},
              {.id = 7, .op = "log_softmax", .inputs = {0, 1, 3}, .target = "torch.log_softmax"},
              {.id = 8,
               .op = "softmax",
               .inputs = {0, 1, 4},
               .attributes = {{"half_to_float", "True"}, {"dtype", "torch.float32"}},
               .target = "aten._softmax.default"}}},
        {{"x", {Shape{"B", "D"}, "fp16", "cuda:1"}}}
    );
    assert(summary.facts.at(5).type.dtype == "fp16");
    for (const Id id : {6, 7, 8})
        assert(summary.facts.at(id).type.dtype == "fp32");
}

} // namespace

int
main() {
    guarded_shape();
    mutation_through_view();
    guarded_return();
    normalization_precision();
}
