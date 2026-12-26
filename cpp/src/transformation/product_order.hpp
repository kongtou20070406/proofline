#pragma once

#include "proofline/compiler.hpp"

#include <algorithm>
#include <functional>

namespace proofline::compiler::detail {

// Keep the same interval recurrence, shape cache and postorder slot scheme
// for arithmetic and latency. Prices include any I/O of the priced kernel.
using Price = std::function<double(Dimension, Dimension, Dimension)>;
[[nodiscard]] std::vector<Edge>
order_products(std::span<const Dimension> dimensions, const Price& price);

// With mixed broadcast prefixes, equal M,K,N triples can have different
// batch multiplicities. Price the operand intervals [i,k) and [k,j) instead.
using IntervalPrice = std::function<double(Index, Index, Index)>;
[[nodiscard]] std::vector<Edge>
order_intervals(std::span<const Dimension> dimensions, const IntervalPrice& price);

[[nodiscard]] double multiply_work(
    const expression::Expression& contraction,
    Dimension m,
    Dimension k,
    Dimension n,
    Dimension batch
);
[[nodiscard]] std::vector<ProductTree> product_forest(std::span<const Product> products);

// A symbolic chain has the same ordered occurrences as a concrete one;
// only its shape and cost depend on the linked workload.
struct ProductLinks {
    std::optional<Index> left, right;
};

[[nodiscard]] std::vector<ProductTree> product_forest(std::span<const ProductLinks> products);

struct ProductSlots {
    Edge inputs;
    std::size_t output;
};

// Named temporaries can evaluate the right subtree first. Replay the
// original topological order, not a traversal of the final expression:
// this affects the set of live intermediates at a given multiplication.
template <class Operand>
std::vector<Edge>
source_steps(
    const std::vector<Operand>& products,
    const ProductTree& tree,
    std::span<ProductSlots> slots
) {
    auto order = tree.members;
    std::ranges::sort(order);
    std::vector<Edge> steps;
    steps.reserve(order.size());
    std::size_t next = 0;
    for (const auto& [id, side] : tree.leaves) {
        auto& [left, right] = slots[id].inputs;
        (side == 0 ? left : right) = next++;
    }
    for (const auto id : order) {
        const auto& op = products[id];
        const auto [left, right] = slots[id].inputs;
        steps.emplace_back(
            op.left ? slots[*op.left].output : left,
            op.right ? slots[*op.right].output : right
        );
        slots[id].output = next++;
    }
    return steps;
}

} // namespace proofline::compiler::detail
