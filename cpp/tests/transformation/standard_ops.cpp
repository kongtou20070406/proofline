#include "proofline/transformation/graph_fusion.hpp"
#include "proofline/transformation/standard_pattern.hpp"

#include <algorithm>

#include <cassert>

namespace {
using namespace proofline::semantics;
namespace ir = proofline::transformation::tensor_ir;
namespace fusion = proofline::transformation::graph_fusion;
namespace rewrites = proofline::transformation::rewrites;
using ir::is_last_axis_norm;

Term
literal(Id id, const char* type, const char* value) {
    return {.id = id, .op = "constant", .attributes = {{"kind", type}, {"value", value}}};
}

void
row_summary() {
    // The reduction lives in a helper while scaling and casts belong to
    // the caller. The row-demand pass and native op selection share this fact.
    Program program;
    program.models.push_back(
        {.symbol = "Scale",
         .members = {{.name = "gamma", .kind = "parameter", .type = {Shape{"n"}}}}}
    );
    program.functions.push_back(
        {.symbol = "Scale.unit",
         .owner = "Scale",
         .parameters = {"self", "v"},
         .terms =
             {{.id = 0, .op = "argument", .attributes = {{"name", "self"}}},
              {.id = 1, .op = "argument", .attributes = {{"name", "v"}}},
              {2, "square", {1}},
              literal(3, "int", "1"),
              {4, "neg", {3}},
              literal(5, "bool", "True"),
              {.id = 6,
               .op = "mean",
               .inputs = {2, 5, 4},
               .attributes = {{"keywords", "keepdim,dim"}}},
              literal(7, "float", "1e-6"),
              {8, "add", {6, 7}},
              {9, "rsqrt", {8}},
              {10, "mul", {1, 9}},
              {11, "return", {10}, Effect::Host}},
         .outputs = {10}}
    );
    program.functions.push_back(
        {.symbol = "Scale.forward",
         .owner = "Scale",
         .parameters = {"self", "x"},
         .terms =
             {{.id = 0, .op = "argument", .attributes = {{"name", "self"}}},
              {.id = 1, .op = "argument", .attributes = {{"name", "x"}}},
              {2, "float", {1}},
              {.id = 3,
               .op = "call_method",
               .inputs = {2},
               .effect = Effect::Opaque,
               .target = "Scale.unit",
               .receiver = "self"},
              {4, "type_as", {3, 1}},
              {.id = 5, .op = "parameter", .inputs = {0}, .attributes = {{"name", "gamma"}}},
              {6, "mul", {5, 4}},
              {7, "return", {6}, Effect::Host}},
         .outputs = {6}}
    );
    const Modules modules(program);
    const Function& caller = program.functions[1];
    Function& helper = program.functions[0];
    assert(is_last_axis_norm(modules, caller));
    assert(is_last_axis_norm(modules, helper));

    // The caller has no filename, AST, target hardware, or runtime. Its
    // candidate must still include the helper and the learned scale.
    const rewrites::RewritePolicy policy{.numerics = rewrites::Numerics::Numerical};
    const ir::Module module = ir::optimize(program, policy);
    const ir::Function& optimized = module.functions[1];
    const auto choices = fusion::plan(optimized, {.numerics = policy.numerics});
    const auto norm = std::ranges::find_if(choices, [](const auto& choice) {
        return choice.pattern && choice.pattern->op == "rms_norm" && choice.root == 6;
    });
    assert(norm != choices.end());
    assert(norm->members == std::vector<Id>({2, 3, 4, 6}));
    const auto named = std::ranges::find(
        norm->alternatives,
        fusion::Strategy::NamedLibrary,
        &fusion::Candidate::strategy
    );
    assert(named != norm->alternatives.end());
    assert(named->library_call && named->launches.empty() && named->library == std::vector<Id>{6});
    const auto generated =
        std::ranges::find(norm->alternatives, fusion::Strategy::Fuse, &fusion::Candidate::strategy);
    assert(generated != norm->alternatives.end());
    const auto& kernel = generated->launches.front().kernel;
    assert(kernel.inputs == std::vector<Id>({1, 5}));
    assert(kernel.program.epsilon == 1e-6);
    assert(kernel.program.bias);
    assert(!norm->id.empty());
    assert(optimized.patterns.back().absorbed_calls == std::vector<Id>({3}));
    assert(optimized.patterns.back().fp32_only);

    helper.terms[2].type.shape = Shape{"batch", "n"};
    helper.terms[6].inputs.back() = 3; // Positive dim=1 rather than dim=-1.
    assert(ir::last_axis_norm_rank(modules, helper) == 2);
    assert(ir::last_axis_norm_rank(modules, caller) == 2);
    assert(!is_last_axis_norm(modules, caller));
    helper.terms[6].inputs.back() = 4;
    helper.terms[2].type.shape.reset();
    helper.terms[3].attributes["value"] = "2";
    assert(!is_last_axis_norm(modules, caller));
    helper.terms[3].attributes["value"] = "1";
    helper.terms[5].attributes["value"] = "False";
    assert(!is_last_axis_norm(modules, caller));
    helper.terms[5].attributes["value"] = "True";
    helper.terms[2] = {2, "mul", {1, 1}};
    assert(is_last_axis_norm(modules, caller));
    helper.terms[2].inputs[1] = 0;
    assert(!is_last_axis_norm(modules, caller));
    helper.terms[2].inputs[1] = 1;
    program.models.front().members.front().type.shape = Shape{"sequence", "n"};
    assert(!is_last_axis_norm(modules, caller));
    program.models.front().members.front().type.shape = Shape{"n"};
    helper.terms.push_back({12, "callback", {1}, Effect::Opaque});
    assert(!is_last_axis_norm(modules, caller));
}

void
closed_cones() {
    // IDs deliberately differ from execution order. This expression has a
    // diamond-shaped region; naming the exponential leaves one definition.
    Function fn{
        .symbol = "distribution",
        .terms =
            {{.id = 20, .op = "argument", .type = {Shape{"n", "32"}}},
             {.id = 9, .op = "exp", .inputs = {20}, .type = {Shape{"n", "32"}}},
             {.id = 40,
              .op = "sum",
              .inputs = {9},
              .attributes = {{"dim", "-1"}, {"keepdim", "true"}}},
             {6, "div", {9, 40}}},
        .outputs = {6}
    };
    const rewrites::RewritePolicy policy{.numerics = rewrites::Numerics::Numerical};
    auto patterns = [&] { return ir::optimize_function(fn, policy).patterns; };
    const auto result = patterns();
    assert(result.size() == 1);
    assert(result.front().op == "softmax");
    assert(result.front().inputs == std::vector<Id>{20});
    assert(result.front().members == std::vector<Id>({9, 40, 6}));
    assert(ir::optimize_function(fn).patterns.empty());
    fn.outputs.push_back(9);
    assert(patterns().empty());
    fn.outputs.pop_back();
    fn.terms.back().attributes["rounding_mode"] = "floor";
    assert(patterns().empty());
    fn.terms.back().attributes.clear();
    fn.terms[2].attributes["dim"] = "0";
    assert(patterns().empty());
    fn.terms[2].attributes["dim"] = "1";
    assert(patterns().size() == 1);
    assert(patterns().front().rank == 2);
    fn.terms[2].dependencies = {9};
    assert(patterns().empty());
}
} // namespace

int
main() {
    row_summary();
    closed_cones();
}
