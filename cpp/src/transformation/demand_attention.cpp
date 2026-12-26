#include "demand_attention.hpp"

#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/tensor_facts.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace proofline::transformation::deploy::tail {
namespace {

using semantics::Function;
using semantics::Term;

// Each dimension carries its operand occurrence, including projections
// from shape tuples. Its defining instruction can belong to a prior binding.
struct Dimension {
    const Term* value;
    std::size_t operand;
    std::optional<std::size_t> component;
};

std::vector<Dimension>
dimensions(const Uses& uses, const Term& term) {
    std::vector<Dimension> result;
    if (term.attributes.contains("starred") || term.attributes.contains("unbound_operands"))
        return result;
    const auto data = data_slot(term);
    for (std::size_t i = 0; i < term.inputs.size(); ++i) {
        if (i == data)
            continue;
        const Term& argument = uses.at(term.inputs[i]);
        if (term.inputs.size() == 2 && (argument.op == "tuple" || argument.op == "list")) {
            for (std::size_t j = 0; j < argument.inputs.size(); ++j)
                result.push_back({&uses.at(argument.inputs[j]), i, j});
        } else {
            result.push_back({&argument, i, {}});
        }
    }
    return result;
}

} // namespace

// SDPA produces [..., head, token, width]. The output projection expects
// [..., token, head, width], not an arbitrary regrouping of these values.
bool
swaps_heads(const Function& fn, const Term& term, std::size_t rank) {
    if (rank < 3)
        return false;
    const auto axes = semantics::refinement::permutation(fn, term, rank);
    if (!axes)
        return false;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto expected = i == rank - 3 ? i + 1 : i == rank - 2 ? i - 1 : i;
        if ((*axes)[i] != expected)
            return false;
    }
    return true;
}

namespace {
class AttentionPath {
public:
    AttentionPath(
        const Analysis& analysis,
        const Function& fn,
        const Uses& uses,
        std::size_t rank,
        Flow* flow
    )
        : analysis_(analysis),
          fn_(fn),
          uses_(uses),
          rank_(rank),
          flow_(flow) {}

    std::optional<Id>
    narrow(const Term& root) {
        const Term* current = &root;
        while (current && row_local(analysis_, fn_, *current))
            current = producer(*current, data_slot(*current));
        if (current
            && (current->op == "view" || current->op == "reshape" || current->op == "flatten")) {
            current = merge_heads(*current);
            rank_ = 0; // A proven merge fixes the consumer's token axis.
        }
        if (!current)
            return {};
        if (current->op == "phi" && current->inputs.size() == 3) {
            // A fused-attention branch can rejoin a manual implementation.
            // Retain full inputs on the other branch and crop its result.
            const Term* hot = producer(*current, 1);
            const Term* cold = producer(*current, 2);
            if (!hot || !cold)
                return {};
            if (hot->op != "scaled_dot_product_attention")
                std::swap(hot, cold);
            if (flow_) {
                if (cold->op == "scaled_dot_product_attention")
                    flow_->actions.emplace_back(Query{cold->id, rank_});
                else
                    flow_->actions.emplace_back(Crop{current->id, cold->id, rank_});
            }
            current = hot;
        }
        if (current->op != "scaled_dot_product_attention")
            return {};
        if (flow_)
            flow_->actions.emplace_back(Query{current->id, rank_});
        return current->id;
    }

private:
    const Analysis& analysis_;
    const Function& fn_;
    const Uses& uses_;
    std::size_t rank_;
    Flow* flow_;

    const Term*
    producer(const Term& term, std::size_t operand) const {
        if (term.inputs.size() <= operand)
            return nullptr;
        const Id id = term.inputs[operand];
        return uses_.users(id).size() == 1 ? &uses_.at(id) : nullptr;
    }

    bool
    shape_axis(const Term& extent, int rank, int from_end) const {
        if (extent.inputs.empty())
            return false;
        const Term* owner = &uses_.at(extent.inputs[data_slot(extent)]);
        const Term* axis;
        if (extent.op == "getitem"
            && extent.inputs.size() == 2
            && owner->op == "shape"
            && !owner->inputs.empty()) {
            owner = &uses_.at(owner->inputs.front());
            axis = &uses_.at(extent.inputs[1]);
        } else if (extent.op == "size") {
            axis = option(fn_, extent, 1, "dim");
        } else {
            return false;
        }
        const auto position = integer(fn_, axis);
        if (!position)
            return false;
        if (*position < 0)
            return *position == -from_end;
        if (owner->type.shape)
            return *position == static_cast<int>(owner->type.shape->size()) - from_end;
        if (const auto arity = semantics::integer(attribute(extent, "arity")))
            return *position == *arity - from_end;
        // An older image may lack the unpack arity. Its source is typically
        // either the projection input [..., T, C] or split query [..., H, T, D].
        return *position == rank - from_end - 1 || *position == rank - from_end;
    }

    // Reshaping [B,T,H,D] to [B,T,H*D] preserves the row domain. Grouping
    // tokens as [B,T//2,2*H*D] does not, even with an inferred dimension.
    bool
    sequence_extent(std::span<const Dimension> dims, int rank, bool inferred) const {
        if (!inferred)
            return shape_axis(*dims[dims.size() - 2].value, rank, 2);
        const Term& width = *dims.back().value;
        if (width.op != "mul" || width.inputs.size() != 2)
            return shape_axis(width, rank, 1);
        const Term& first = uses_.at(width.inputs[0]);
        const Term& second = uses_.at(width.inputs[1]);
        return (shape_axis(first, rank, 3) && shape_axis(second, rank, 1))
               || (shape_axis(second, rank, 3) && shape_axis(first, rank, 1));
    }

    const Term*
    merge_heads(const Term& reshape) {
        const auto dims = dimensions(uses_, reshape);
        int rank = static_cast<int>(dims.size()) + 1;
        const Dimension* rows = nullptr;
        if (reshape.op == "flatten") {
            const auto start = integer(fn_, option(fn_, reshape, 1, "start_dim"));
            if (!start
                || (*start < 1 && *start != -2)
                || *start > std::numeric_limits<int>::max() - 2)
                return nullptr;
            rank = *start == -2 ? (rank_ ? static_cast<int>(rank_) + 1 : 4) : *start + 2;
            if (const Term* end = option(fn_, reshape, 2, "end_dim")) {
                const auto dim = integer(fn_, end);
                if (dim != -1 && dim != rank - 1)
                    return nullptr;
            }
        } else {
            if (dims.size() < 2)
                return nullptr;
            rows = &dims[dims.size() - 2];
        }
        if (rank_ && rank_ != static_cast<std::size_t>(rank - 1))
            return nullptr;
        const Term* reorder = producer(reshape, data_slot(reshape));
        if (reorder && reorder->op == "contiguous")
            reorder = producer(*reorder, data_slot(*reorder));
        if (!reorder || !swaps_heads(fn_, *reorder, rank))
            return nullptr;
        const Term* heads = producer(*reorder, data_slot(*reorder));
        if (heads && heads->op == "contiguous")
            heads = producer(*heads, data_slot(*heads));
        if (!heads)
            return nullptr;
        if (heads->type.shape) {
            const auto& before = *heads->type.shape;
            if (before.size() != static_cast<std::size_t>(rank))
                return nullptr;
            if (reshape.type.shape) {
                const auto& after = *reshape.type.shape;
                if (after.size() + 1 != before.size()
                    || before[before.size() - 2] != after[after.size() - 2])
                    return nullptr;
            }
        }
        if (rows) {
            const bool inferred = integer(fn_, rows->value) == -1;
            if ((!heads->type.shape || !reshape.type.shape)
                && !sequence_extent(dims, rank, inferred))
                return nullptr;
            if (!inferred && flow_)
                flow_->actions.emplace_back(Resize{reshape.id, rows->operand, rows->component});
        }
        return heads;
    }
};

} // namespace

std::optional<Id>
attention(
    const Analysis& context,
    const Function& function,
    const Uses& uses,
    const Term& root,
    std::size_t rank,
    Flow* flow
) {
    return AttentionPath(context, function, uses, rank, flow).narrow(root);
}

} // namespace proofline::transformation::deploy::tail
