#include "proofline/semantics/operators.hpp"

#include <array>
#include <cassert>

namespace {
using namespace proofline::semantics;

void
identity_and_effects() {
    for (const auto op :
         {"mm", "torch.mm", "aten::mm", "aten.mm.default", "torch.ops.aten.mm.default"}) {
        const auto info = resolve_operator(op);
        assert(info && info->name == "matmul" && info->overload == "mm");
        assert(classify_operator(info->name) == OperatorClass::Product);
    }
    assert(resolve_operator("bmm", OperatorForm::TensorMethod)->overload == "bmm");
    assert(resolve_operator("torch.concat")->name == "cat");
    assert(resolve_operator("torch.true_divide")->name == "div");
    assert(resolve_operator("torch.nn.functional.linear")->name == "linear");
    assert(resolve_operator("torch.ops.aten.add.out")->writes_output);
    assert(resolve_operator("aten::mm.out")->effect == Effect::Write);
    assert(resolve_operator("torch.ops.aten.add_.Tensor")->effect == Effect::Write);
    assert(!resolve_operator("vendor.add"));
    assert(!resolve_operator("torch.ops.vendor.add.Tensor"));
    assert(!resolve_operator("add", OperatorForm::Qualified));
    const auto sdpa = *resolve_operator("torch.nn.functional.scaled_dot_product_attention");
    assert(operator_effect(sdpa, {}, {}, false) == Effect::Pure);
    assert(operator_effect(sdpa, {}, "0e-4", false) == Effect::Pure);
    assert(operator_effect(sdpa, {}, "", false) == Effect::Random);
    assert(operator_effect(sdpa, {}, "0.1", false) == Effect::Random);
    const auto activation = *resolve_operator("torch.nn.functional.silu");
    assert(activation.inplace_slot == 1);
    assert(operator_effect(activation, "False", {}, false) == Effect::Pure);
    assert(operator_effect(activation, "True", {}, false) == Effect::Write);
    assert(operator_effect(activation, "", {}, false) == Effect::Write);
    assert(operator_effect(activation, {}, {}, true) == Effect::Write);
    const auto functional = *resolve_operator("torch.nn.functional.batch_norm");
    const auto dispatch = *resolve_operator("aten::batch_norm");
    assert(operator_effect(functional, {}, {}, false) == Effect::Pure);
    assert(operator_effect(functional, {}, {}, false, "True") == Effect::State);
    assert(operator_effect(functional, {}, {}, false, "") == Effect::State);
    assert(operator_effect(dispatch, {}, {}, false) == Effect::State);
    assert(operator_effect(dispatch, {}, {}, false, "False") == Effect::Pure);
    assert(pointwise_inputs("add") == 2 && pointwise_inputs("gelu") == 1);
    assert(input_prefix("clamp") == 1 && pointwise_inputs("clamp") == 3);
    assert(input_prefix("linear") == 2 && pointwise_inputs("linear") == 0);
}

void
argument_dependent_effects() {
    const Function fn{
        .terms = {
            {.id = 0, .op = "argument"},
            {.id = 1, .op = "constant", .attributes = {{"value", "False"}}},
            {.id = 2, .op = "constant", .attributes = {{"value", "True"}}},
            {.id = 3, .op = "constant", .attributes = {{"value", "-1"}}},
            {.id = 4, .op = "parameter"}
        }
    };
    Term eval{.inputs = {0, 1}, .attributes = {{"keywords", "training"}}};
    identify_operator(eval, "torch.nn.functional.dropout", &fn);
    assert(eval.effect == Effect::Pure && eval.alias == 0);
    Term train{.inputs = {0, 2}, .attributes = {{"keywords", "training"}}};
    identify_operator(train, "torch.nn.functional.dropout", &fn);
    assert(train.effect == Effect::Random && !train.alias);
    Term plain{.inputs = {4, 0}};
    identify_operator(plain, "aten.embedding.default", &fn);
    assert(plain.effect == Effect::Pure && plain.writes.empty());
    Term updates{.inputs = {4, 0}, .attributes = {{"keywords", "weight,input"}, {"max_norm", "2"}}};
    identify_operator(updates, "torch.nn.functional.embedding", &fn);
    assert(
        updates.effect == Effect::State && !updates.alias && updates.writes == std::vector<Id>{4}
    );
    Term promoted{.inputs = {0, 3, 2}};
    identify_operator(promoted, "aten._softmax.default", &fn);
    assert(promoted.op == "softmax" && option(promoted, "dtype") == "torch.float32");
    assert(!option_slot(promoted, "dtype") && option_slot(promoted, "half_to_float") == 2);
    Term dynamic{.inputs = {0, 3, 0}};
    identify_operator(dynamic, "aten._log_softmax.default", &fn);
    assert(dynamic.op == "_log_softmax" && !find_option(dynamic, "dtype"));
}

void
roles() {
    std::array<Id, 6> slots;
    const Term f{.op = "where", .inputs = {2, 1, 3}};
    const Term m{.op = "where", .inputs = {1, 2, 3}, .receiver = "x"};
    assert(bind_operands(f, slots));
    const auto expected = slots;
    assert(bind_operands(m, slots) && slots == expected);
    assert(option_slot(m, "condition") == 1);
    assert(option_slot(f, "condition") == 0);

    const Term linear{
        .op = "linear",
        .inputs = {4, 8, 4},
        .attributes = {{"keywords", "bias,input,weight"}}
    };
    assert(bind_operands(linear, slots));
    assert((slots == std::array<Id, 6>{8, 4, 4, -1, -1, -1}));
    assert(option_slot(linear, "weight") == 2);
    assert(!option_slot(linear, "other"));
    assert(!bind_operands(Term{.op = "linear", .attributes = {{"starred", "true"}}}, slots));
    const Term arange{.op = "arange", .inputs = {3, 5}, .attributes = {{"keywords", "device"}}};
    assert(option_slot(arange, "end") == 0 && !option_slot(arange, "start"));
    assert(bind_operands(arange, slots));
    assert((slots == std::array<Id, 6>{-1, 3, -1, -1, -1, 5}));
    const Term axis{.op = "sum", .inputs = {6, 9}, .attributes = {{"keywords", "axis"}}};
    assert(option_slot(axis, "dim") == 1 && option_slot(axis, "axis") == 1);
    const Term softmax{
        .op = "softmax",
        .inputs = {5, 6, 7, 8},
        .target = "torch.nn.functional.softmax"
    };
    assert(bind_operands(softmax, slots));
    assert((slots == std::array<Id, 6>{5, 6, 8, 7, -1, -1}));
    const Term embedding{.op = "embedding", .inputs = {6, 5}, .target = "aten::embedding"};
    assert(bind_operands(embedding, slots) && slots[0] == 5 && slots[1] == 6);
    assert(data_slot(embedding) == 1 && data_slot(f) == 1 && data_slot(m) == 0);
    const Term norm{.op = "batch_norm", .inputs = {0, 3, 4, 1, 2}, .target = "aten::batch_norm"};
    assert(bind_operands(norm, slots));
    assert((slots == std::array<Id, 6>{0, 1, 2, 3, 4, -1}));
    Term sparse{.op = "native_layer_norm", .inputs = {5, 6}};
    assign_operand_roles(sparse, std::array<std::string, 2>{"input", "bias"});
    project_primary_result(sparse);
    assert(sparse.op == "layer_norm" && option_slot(sparse, "bias") == 1);
    assert(!option_slot(sparse, "weight") && !option_slot(sparse, "normalized_shape"));
}

void
options() {
    const Term x{.id = 4, .op = "argument"};
    const Term mode{
        .id = 5,
        .op = "constant",
        .attributes = {{"kind", "str"}, {"value", "'tanh'"}}
    };
    const std::array<const Term*, 2> args{&x, &mode};
    Term activation{.op = "gelu", .inputs = {4, 5}, .attributes = {{"keywords", "approximate"}}};
    normalize_options(activation, args);
    assert(option(activation, "approximate") == "tanh");
    assert(activation.inputs == std::vector<Id>({4, 5}));
    const Attributes observed{{"trace.input_parents", "(3,)"}, {"trace.softmax_dim", "-1"}};
    assert(option(observed, "dim") == "-1");
    assert(!find_option(observed, "unknown"));
    assert(literal(Term{.op = "constant", .attributes = {{"value", "None"}}}) == "None");
    assert(!literal(x));
}
} // namespace

int
main() {
    identity_and_effects();
    argument_dependent_effects();
    roles();
    options();
}
