#pragma once

#include "proofline/semantics/operators.hpp"

namespace proofline::semantics {

// Rank and value category answer different questions. A rank-zero tensor is
// still device data; an unranked tensor can be a valid polymorphic operand.
enum class ValueKind { Unknown, Tensor, Scalar, Dimensions, Aggregate, Module };

[[nodiscard]] inline ValueKind
value_kind(const Term& term) {
    const std::string_view kind = option(term, "value_kind");
    if (kind == "tensor")
        return ValueKind::Tensor;
    if (kind == "scalar")
        return ValueKind::Scalar;
    if (kind == "dimensions")
        return ValueKind::Dimensions;
    if (kind == "aggregate" || kind == "scalars")
        return ValueKind::Aggregate;
    if (kind == "module")
        return ValueKind::Module;

    const std::string_view op = term.op;
    if (op == "size" || op == "stride")
        return term.inputs.size() == 1 && !find_option(term, "dim") ? ValueKind::Dimensions
                                                                    : ValueKind::Scalar;
    if (op == "constant") {
        const auto literal = option(term, "kind");
        return (literal == "tensor" || (literal.empty() && term.type.shape)) ? ValueKind::Tensor
                                                                             : ValueKind::Scalar;
    }
    if (op == "item"
        || op == "dim"
        || op == "ndim"
        || op == "numel"
        || op == "shape_rank"
        || op == "dtype"
        || op == "device"
        || op == "device_type"
        || op == "layout"
        || op == "is_cuda"
        || op == "is_tensor")
        return ValueKind::Scalar;
    if (op == "shape" || op == "shape_sequence" || op == "shape_indices" || op == "shape_map")
        return ValueKind::Dimensions;
    // A selector describes the axes of a getitem. A dispatched slice is
    // itself the resulting view, with the original tensor at operand zero.
    if (op == "slice")
        return term.target.empty() ? ValueKind::Aggregate : ValueKind::Tensor;
    if (op == "tuple"
        || op == "list"
        || op == "dict"
        || op == "set"
        || op == "split"
        || op == "split_with_sizes"
        || op == "chunk"
        || op == "unbind")
        return ValueKind::Aggregate;
    if (op == "parameter" || op == "buffer" || op == "tensor" || term.type.shape)
        return ValueKind::Tensor;
    if ((op == "member" || op == "attribute" || op == "iterate" || op == "getitem")
        && (term.attributes.contains("module_slot") || option(term, "kind") == "module"))
        return ValueKind::Module;
    return ValueKind::Unknown;
}

[[nodiscard]] inline bool
is_tensor_operand(const Term& term) {
    const ValueKind kind = value_kind(term);
    return kind == ValueKind::Tensor || kind == ValueKind::Unknown;
}

// Host demand is independent of the operand's type. A zero-dimensional
// tensor has tensor identity even when its only use converts it to a scalar.
[[nodiscard]] inline bool
host_only(const Term& term) {
    return option(term, "host_use") == "only";
}

} // namespace proofline::semantics
