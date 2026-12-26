#include "proofline/transformation/rewrites.hpp"
#include "machine_chain.hpp"
#include "product_order.hpp"
#include "proofline/transformation/identities.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/projections.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::rewrites {
namespace {
using semantics::Id;
using semantics::Operation;
using Kind = OperationKind;

AlgebraOp
algebra(Kind kind) {
    switch (kind) {
    case Kind::Add:
        return AlgebraOp::Add;
    case Kind::Subtract:
        return AlgebraOp::Subtract;
    case Kind::Multiply:
        return AlgebraOp::Multiply;
    case Kind::Divide:
        return AlgebraOp::Divide;
    case Kind::Linear:
        return AlgebraOp::Affine;
    default:
        return AlgebraOp::Other;
    }
}

bool
same_type(const Operation& a, const Operation& b) {
    return a.shape && a.shape == b.shape && !a.dtype.empty() && a.dtype == b.dtype;
}

bool
matrix(const Operation& op) {
    return op.shape && op.shape->size() == 2 && (*op.shape)[0] >= 0 && (*op.shape)[1] >= 0;
}

struct Value {
    const Operation& op;
    const Traits& traits;
    std::size_t epoch;
    Id result;
    std::vector<Id> inputs;
    std::size_t uses{};
    Constant constant{Constant::Unknown};
    bool consumed{};
    bool escapes{};
};

// This scratch state belongs to a single solve; the original region and
// its source ordinals remain immutable for materialization and diagnostics.
class Planner {
public:
    Planner(
        const semantics::Region& region,
        std::span<const Traits> traits,
        const RewritePolicy& policy,
        const ProductStudy* study = nullptr
    )
        : region_(region),
          policy_(policy),
          study_(study) {
        if (traits.size() != region.operations().size())
            throw std::invalid_argument("provide one rewrite trait per region operation");
        std::size_t index = 0, epoch = 0;
        values_.reserve(traits.size());
        for (const Operation& op : region.operations()) {
            const Traits& facts = traits[index++];
            if (op.barrier) {
                ++epoch;
                plan_.effects.push_back(op.id);
                // An opaque callable can keep references or mutate inputs.
                if (op.effect == semantics::Effect::Opaque
                    || op.effect == semantics::Effect::Write) {
                    for (const Id parent : op.parents)
                        protected_.insert(region.at(parent).storage);
                }
            }
            values_.emplace(op.id, Value{op, facts, epoch, op.id, op.inputs});
        }
        for (const Operation& op : region.operations()) {
            Value& value = at(op.id);
            value.escapes = op.observable || protected_.contains(op.storage);
        }
    }

    RewritePlan
    solve() {
        if (fold(false, policy_).apply)
            fold_pairs();
        substitute_values();
        if (admit(Rule::Reassociate, policy_).apply)
            reassociate();
        if (admit(Rule::Pack, policy_).apply)
            projections();
        return std::move(plan_);
    }

private:
    const semantics::Region& region_;
    const RewritePolicy& policy_;
    const ProductStudy* study_;
    std::unordered_map<Id, Value> values_;
    std::unordered_set<Id> protected_;
    RewritePlan plan_;

    Value&
    at(Id id) {
        return values_.at(id);
    }

    void
    fold_pairs() {
        for (const Operation& op : region_.operations()) {
            Value& norm = at(op.id);
            if (norm.traits.kind != Kind::BatchNorm || op.barrier || op.inputs.size() != 1)
                continue;
            Value& affine = at(op.inputs.front());
            if (affine.op.barrier
                || affine.op.uses != 1
                || affine.escapes
                || affine.epoch != norm.epoch
                || affine.traits.out_features != norm.traits.in_features)
                continue;
            // BatchNorm1d uses axis 1; Linear uses the final dimension. They
            // only necessarily coincide for a matrix.
            if (!(affine.traits.kind == Kind::Convolution
                  || (affine.traits.kind == Kind::Linear && matrix(affine.op))))
                continue;
            norm.consumed = affine.consumed = true;
            plan_.edits.push_back({Action::Fold, {op.id, affine.op.id}, affine.inputs});
        }
    }

    bool
    simplify_value(Value& out) {
        const AlgebraOp op = algebra(out.traits.kind);
        if (op == AlgebraOp::Other || out.inputs.empty() || !out.op.shape || out.escapes)
            return false;
        Value& first = at(out.inputs[0]);
        const bool scalar = out.traits.scalar.has_value();
        const bool affine = op == AlgebraOp::Affine;
        if (out.inputs.size() != (scalar || affine ? 1 : 2))
            return false;
        Value* left = &first;
        Value* right = out.inputs.size() == 2 ? &at(out.inputs[1]) : nullptr;
        if (out.traits.scalar_first)
            std::swap(left, right);
        const auto constant = [&](const Value* operand) {
            if (operand)
                return operand->constant;
            if (out.traits.scalar == 0.)
                return Constant::Zero;
            if (out.traits.scalar == 1.)
                return Constant::One;
            return Constant::Unknown;
        };
        const auto match = [&](const Value* value) {
            return value && !protected_.contains(value->op.storage) && same_type(out.op, value->op);
        };
        const Identity replacement = simplify(
            {op,
             constant(left),
             constant(right),
             match(left),
             match(right),
             left == right,
             out.traits.alpha,
             out.traits.bias}
        );
        if (replacement == Identity::Left || replacement == Identity::Right) {
            out.result = (replacement == Identity::Left ? left : right)->result;
            plan_.edits.push_back({Action::Substitute, {out.op.id}, {out.result}});
        } else if (replacement == Identity::Zero) {
            out.constant = Constant::Zero;
            plan_.edits.push_back({Action::Zero, {out.op.id}, {first.op.id}});
        } else
            return false;
        out.consumed = true;
        return true;
    }

    void
    substitute_values() {
        using Key = std::pair<std::size_t, std::vector<Id>>;
        std::map<Key, Id> expressions;
        for (const Operation& op : region_.operations()) {
            Value& out = at(op.id);
            for (Id& input : out.inputs)
                input = at(input).result;
            if (op.barrier)
                expressions.clear();
            if (out.consumed || op.barrier)
                continue;
            if (!out.escapes) {
                if (out.traits.kind == Kind::Zeros)
                    out.constant = Constant::Zero;
                if (out.traits.kind == Kind::Ones)
                    out.constant = Constant::One;
            }
            if (admit(Rule::Identity, policy_).apply && simplify_value(out))
                continue;
            if (!reuse(out.traits.signature != 0, out.escapes, false, policy_).apply)
                continue;
            const auto [it, inserted] =
                expressions.emplace(Key{out.traits.signature, out.inputs}, op.id);
            if (!inserted) {
                out.result = it->second;
                out.consumed = true;
                plan_.edits.push_back({Action::Reuse, {op.id}, {out.result}});
            }
        }
        // Substitution can turn a once-private product into a shared value.
        for (auto& [id, value] : values_) {
            if (value.result == id)
                for (Id input : value.inputs)
                    ++at(input).uses;
        }
    }

    void
    reassociate() {
        std::vector<compiler::Product> products;
        std::unordered_map<Id, std::size_t> indices;
        std::vector<Id> ids;
        for (const Operation& op : region_.operations()) {
            const Value& value = at(op.id);
            if (value.consumed
                || op.barrier
                || value.traits.kind != Kind::Product
                || value.inputs.size() != 2)
                continue;
            const Value& lhs = at(value.inputs[0]);
            const Value& rhs = at(value.inputs[1]);
            const auto dense = [&](const Operation& operand) {
                if (!study_)
                    return matrix(operand);
                return operand.shape
                       && operand.shape->size() >= 2
                       && std::ranges::all_of(*operand.shape, [](auto axis) { return axis >= 0; });
            };
            if (!dense(lhs.op) || !dense(rhs.op))
                continue;
            const auto& a = *lhs.op.shape;
            const auto& b = *rhs.op.shape;
            if (a.back() != b[b.size() - 2])
                continue;
            const auto child = [&](const Value& operand) -> std::optional<std::size_t> {
                if (operand.uses != 1 || operand.escapes || operand.epoch != value.epoch)
                    return {};
                const auto it = indices.find(operand.op.id);
                if (it == indices.end())
                    return {};
                return it->second;
            };
            indices.emplace(op.id, ids.size());
            ids.push_back(op.id);
            products.push_back(
                {static_cast<std::uint64_t>(a[a.size() - 2]),
                 static_cast<std::uint64_t>(a.back()),
                 static_cast<std::uint64_t>(b.back()),
                 1,
                 child(lhs),
                 child(rhs)}
            );
        }
        const auto forest =
            study_ ? compiler::detail::product_forest(products)
                   : compiler::plan_products(products, policy_.write_cost, policy_.contraction);
        std::vector<compiler::detail::ProductSlots> slots(study_ ? products.size() : 0);
        for (const auto& tree : forest) {
            Edit edit{Action::Reassociate};
            for (std::size_t index : tree.members)
                edit.members.push_back(ids[index]);
            for (const auto& [index, side] : tree.leaves)
                edit.operands.push_back(at(ids[index]).inputs[side]);
            auto choice = study_ ? machine::price_source_chain(
                                       *study_,
                                       policy_,
                                       region_,
                                       edit.members,
                                       edit.operands,
                                       tree.dimensions,
                                       compiler::detail::source_steps(products, tree, slots)
                                   )
                                 : choose_product(tree, policy_);
            if (!choice.verdict.apply)
                continue;
            edit.steps = std::move(choice.candidate.steps);
            edit.original_work = choice.original_work;
            edit.replacement_work = choice.candidate.work;
            edit.original_elements = choice.original_elements;
            edit.replacement_elements = choice.candidate.written_elements;
            plan_.edits.push_back(std::move(edit));
        }
    }

    void
    projections() {
        ProjectionGroups<Id> groups;
        for (const Operation& op : region_.operations()) {
            const Value& v = at(op.id);
            if (v.consumed
                || op.barrier
                || v.traits.kind != Kind::Linear
                || v.inputs.size() != 1
                || protected_.contains(op.storage))
                continue;
            groups.append(
                {v.inputs.front(),
                 {},
                 1,
                 LinearProjection{1, v.traits.in_features},
                 v.epoch,
                 v.traits.placement},
                op.id
            );
        }
        for (const auto& ids : groups.groups()) {
            if (!pack(ids.size(), policy_).apply)
                continue;
            Edit edit{Action::Pack, ids, at(ids.front()).inputs};
            for (const Id id : ids) {
                const Value& value = at(id);
                const auto& users = value.op.users;
                if (value.escapes || std::any_of(users.begin(), users.end(), [&](Id user) {
                        const Value& use = at(user);
                        return use.op.barrier
                               || use.op.storage == value.op.storage
                               || use.traits.kind == Kind::ObserveLayout;
                    }))
                    edit.materialized_outputs.push_back(id);
            }
            plan_.edits.push_back(std::move(edit));
        }
    }
};
} // namespace

RewritePlan
plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy
) {
    return Planner(region, traits, policy).solve();
}

RewritePlan
plan_rewrites(
    const semantics::Region& region,
    std::span<const Traits> traits,
    const RewritePolicy& policy,
    const ProductStudy& study
) {
    return Planner(region, traits, policy, &study).solve();
}
} // namespace proofline::transformation::rewrites
