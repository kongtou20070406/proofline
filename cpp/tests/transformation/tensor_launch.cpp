#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <cassert>

namespace {
using namespace proofline::transformation::tensor_ir;
using proofline::semantics::Effect;
using proofline::semantics::Region;
using proofline::semantics::Term;
using Values = std::vector<Id>;

std::vector<Launch>
schedule(std::vector<Term> terms, Values outputs) {
    Block block;
    std::vector<proofline::semantics::Instruction> nodes;
    for (const Term& term : terms) {
        block.instructions.push_back({term});
        nodes.push_back({term.id, term.op, term.inputs, term.effect, term.alias});
    }
    return plan_launches(block, Region(std::move(nodes), std::move(outputs)));
}

AddressSpace
placement(const Launch& launch, Id value) {
    const auto item = std::ranges::find(launch.storage, value, &Placement::value);
    assert(item != launch.storage.end());
    return item->space;
}

} // namespace

int
main() {
    // Product reassociation can insert new IDs ahead of older operations.
    // The dependency of the normalization must name the product launch, not
    // its last epilogue value. Internal temporaries stay private to the grid.
    const auto chain = schedule(
        {{1, "argument"},
         {2, "parameter"},
         {42, "matmul", {1, 2}},
         {4, "relu", {42}},
         {5, "softmax", {4}},
         {6, "mul", {5, 1}}},
        {6}
    );
    assert(chain.size() == 2);
    assert(chain[0].mapping == Mapping::Matrix && chain[0].cooperation == Scope::Subgroup);
    assert(chain[0].scratch.size() == 2 && chain[0].scratch[0].space == AddressSpace::Workgroup);
    assert(chain[0].members == Values({42, 4}) && chain[0].inputs == Values({1, 2}));
    assert(chain[0].outputs == Values{4} && chain[0].dependencies.empty());
    assert(placement(chain[0], 42) == AddressSpace::Private);
    assert(placement(chain[0], 4) == AddressSpace::Global);
    assert(chain[1].dependencies == Values{42} && chain[1].cooperation == Scope::Workgroup);
    assert(chain[1].mapping == Mapping::Row && chain[1].members == Values({5, 6}));

    // A previous result escapes as an output even when also reused internally.
    const auto branch = schedule(
        {{3, "argument"}, {0, "constant"}, {4, "add", {3, 0}}, {7, "mul", {4, 4}}},
        {4, 7}
    );
    assert(branch.size() == 1 && branch[0].outputs == Values({4, 7}));
    assert(branch[0].cooperation == Scope::Lane && branch[0].scratch.empty());
    assert(placement(branch[0], 0) == AddressSpace::Constant);
    assert(placement(branch[0], 4) == AddressSpace::Global);

    const auto effects = schedule(
        {{0, "argument"},
         {1, "relu", {0}},
         {2, "call", {}, Effect::Host},
         {3, "add", {1, 0}},
         {4, "scaled_dot_product_attention", {3, 3, 3}}},
        {4}
    );
    assert(effects.size() == 3 && effects[1].dependencies == Values({1, 2}));
    assert(effects[2].mapping == Mapping::Attention && effects[2].dependencies == Values({3, 2}));
    assert(effects[2].inputs == Values{3} && effects[2].scratch.size() == 1);
    Term cpu{1, "relu", {0}};
    cpu.type.device = "cpu";
    const auto host =
        schedule({{0, "argument"}, cpu, {2, "relu", {1}, Effect::Write, {}, 0, 1}}, {2});
    assert(host.size() == 1 && host.front().members == Values{1});
    Term cpu_input{0, "argument"};
    cpu_input.type.device = "cpu";
    assert(schedule({cpu_input, {1, "gt", {0, 0}}}, {1}).size() == 1);
    Term predicate{1, "gt", {0, 0}};
    predicate.attributes["value_kind"] = "scalar";
    assert(schedule({{0, "argument"}, predicate}, {1}).empty());
    Term arg_a{0, "argument"};
    Term arg_b{1, "argument"};
    arg_a.type.device = "cuda:0";
    arg_b.type.device = "cuda:1";
    assert(schedule({arg_a, arg_b, {2, "add", {0, 1}}}, {2}).empty());
    arg_b.type.device = "cuda";
    assert(schedule({arg_a, arg_b, {2, "add", {0, 1}}}, {2}).size() == 1);
    arg_b.type.device = "cpu";
    assert(schedule({arg_a, arg_b, {2, "add", {0, 1}}}, {2}).empty());
    arg_b.type.device = "unknown";
    assert(schedule({arg_a, arg_b, {2, "add", {0, 1}}}, {2}).size() == 1);

    Term kw{3, "addmm", {2, 0, 1}};
    kw.attributes["keywords"] = "mat2,input,mat1";
    const auto keyword = schedule({{0, "argument"}, {1, "argument"}, {2, "argument"}, kw}, {3});
    assert(keyword.size() == 1 && keyword[0].scratch.size() == 2);
    assert(keyword[0].scratch[0].value == 1 && keyword[0].scratch[1].value == 2);

    Term x{1, "relu", {0}};
    Term y{2, "mul", {1, 0}};
    x.type.shape = proofline::semantics::Shape{"B", "1"};
    y.type.shape = proofline::semantics::Shape{"B", "H"};
    assert(schedule({{0, "argument"}, x, y}, {2}).size() == 2);

    // The dependency-only token from another scheduling block cannot become
    // either a tensor operand or scratch storage.
    x.dependencies = {15};
    Block block;
    block.arguments = {0, 15};
    block.instructions.push_back({x});
    const Region captured({{0, "capture", {}}, {15, "capture", {}}, {1, "relu", {0}}}, {1});
    const auto waiting = plan_launches(block, captured);
    assert(waiting.size() == 1 && waiting[0].dependencies == Values{15});
    assert(waiting[0].inputs == Values{0} && waiting[0].storage.size() == 2);
}
