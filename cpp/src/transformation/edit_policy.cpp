#include "proofline/transformation/edit_policy.hpp"
#include "interval_schedule.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::rewrites {
namespace {
constexpr Verdict eligible{true, "admitted"};
constexpr Verdict disabled{false, "disabled by rewrite policy"};
constexpr Verdict rounding{false, "requires algebraic or numerical semantics"};

bool
enabled(Rule rule, const RewritePolicy& policy) {
    switch (rule) {
    case Rule::Identity:
        return policy.identities;
    case Rule::Reuse:
        return policy.cse;
    case Rule::Reassociate:
        return policy.matrix_chain;
    case Rule::Pack:
        return policy.shared_input;
    case Rule::Fold:
        return policy.eval_batch_norm;
    case Rule::Attention:
        return policy.manual_sdpa;
    }
    return false;
}
} // namespace

Verdict
admit(Rule rule, const RewritePolicy& policy) {
    if (!enabled(rule, policy))
        return disabled;
    if (rule != Rule::Reuse && policy.numerics == Numerics::Exact)
        return rounding;
    return eligible;
}

Verdict
reuse(bool pure, bool observable, bool crosses_effect, const RewritePolicy& policy) {
    if (!pure || crosses_effect)
        return {false, "expression depends on an observable effect"};
    if (observable)
        return {false, "reusing the result may change observable storage"};
    return admit(Rule::Reuse, policy);
}

Verdict
fold(bool training, const RewritePolicy& policy) {
    if (training)
        return {false, "batch normalization uses training statistics"};
    return admit(Rule::Fold, policy);
}

ProductChoice
choose_product(const compiler::ProductTree& tree, const RewritePolicy& policy) {
    Verdict verdict = admit(Rule::Reassociate, policy);
    const double original = tree.original_work + policy.write_cost * tree.original_written_elements;
    const double candidate = tree.plan.work + policy.write_cost * tree.plan.written_elements;
    if (verdict.apply && !(candidate < original)) {
        verdict = {false, "original product already minimizes the configured score"};
    }
    return {
        verdict,
        tree.original_work,
        tree.original_written_elements,
        tree.plan,
        original,
        candidate
    };
}

ProductChoice
plan_chain(
    std::span<const compiler::Edge> shapes,
    std::span<const compiler::Edge> original_steps,
    const RewritePolicy& policy
) {
    const std::size_t n = shapes.size();
    if (n < 3 || original_steps.size() != n - 1)
        return {{false, "a rewrite requires a complete product of three or more matrices"}};

    struct Slot {
        std::size_t start, end;
        std::optional<std::size_t> producer;
    };

    std::vector<Slot> slots;
    slots.reserve(n + original_steps.size());
    for (std::size_t i = 0; i < n; ++i)
        slots.push_back({i, i + 1, {}});
    std::vector<compiler::Product> products;
    products.reserve(original_steps.size());
    for (const auto& [i, j] : original_steps) {
        if (i >= slots.size() || j >= slots.size())
            throw std::invalid_argument("product step uses a future slot");
        const Slot left = slots[i], right = slots[j];
        if (left.end != right.start || shapes[left.end - 1].second != shapes[right.start].first) {
            return {{false, "product step must combine adjacent conformable matrices"}};
        }
        slots.push_back({left.start, right.end, products.size()});
        products.push_back(
            {shapes[left.start].first,
             shapes[right.start].first,
             shapes[right.end - 1].second,
             1,
             left.producer,
             right.producer}
        );
    }
    if (slots.back().start != 0 || slots.back().end != n)
        throw std::invalid_argument("last product slot must cover every operand");
    const auto trees = compiler::plan_products(products, policy.write_cost, policy.contraction);
    return choose_product(trees.front(), policy);
}

std::vector<ChainVariant>
plan_chains(
    std::span<const std::optional<Shape>> operands,
    std::span<const compiler::Edge> original_steps,
    std::span<const ChainSample> samples,
    std::size_t max_variants,
    const RewritePolicy& policy
) {
    std::map<Shape, std::size_t> indices;
    std::vector<ChainVariant> variants;
    const bool profiled =
        std::ranges::any_of(operands, [](const auto& operand) { return !operand; });
    const Shape fixed{};
    for (const ChainSample& sample : samples) {
        if (!std::isfinite(sample.weight) || sample.weight < 0.)
            throw std::invalid_argument("profile shape weight must be nonnegative and finite");
        const Shape& key = profiled ? sample.shape : fixed;
        const auto [it, fresh] = indices.try_emplace(key, variants.size());
        if (fresh)
            variants.push_back({key});
        variants[it->second].weight += sample.weight;
    }

    std::vector<compiler::Edge> dimensions;
    dimensions.reserve(operands.size());
    std::vector<std::size_t> profitable;
    for (std::size_t index = 0; index < variants.size(); ++index) {
        ChainVariant& item = variants[index];
        dimensions.clear();
        for (const auto& operand : operands) {
            const Shape& shape = operand ? *operand : item.shape;
            if (shape.size() != 2)
                break;
            dimensions.emplace_back(shape[0], shape[1]);
        }
        if (dimensions.size() != operands.size()) {
            item.choice.verdict = {
                false,
                "requires conformable 2-D tensors and plain parameter reads"
            };
            continue;
        }
        item.choice = plan_chain(dimensions, original_steps, policy);
        if (!item.choice.verdict.apply)
            continue;
        if (item.weight == 0.) {
            item.choice.verdict = {false, "zero profile weight"};
            continue;
        }
        item.weighted_gain =
            item.weight * (item.choice.original_score - item.choice.candidate_score);
        if (!std::isfinite(item.weighted_gain))
            throw std::overflow_error("weighted matrix-chain gain exceeds double precision range");
        profitable.push_back(index);
    }

    // Each mutually exclusive guard consumes one slot. Maximize expected
    // savings first; order the surviving tests by hit frequency afterwards.
    std::stable_sort(profitable.begin(), profitable.end(), [&](std::size_t a, std::size_t b) {
        return variants[a].weighted_gain > variants[b].weighted_gain;
    });
    for (std::size_t i = max_variants; i < profitable.size(); ++i)
        variants[profitable[i]].choice.verdict = {
            false,
            max_variants == 0 ? "empty specialization budget" : "outside specialization budget"
        };
    std::stable_sort(
        variants.begin(),
        variants.end(),
        [](const ChainVariant& a, const ChainVariant& b) {
            return std::tie(a.choice.verdict.apply, a.weight)
                   > std::tie(b.choice.verdict.apply, b.weight);
        }
    );
    return variants;
}

Verdict
pack(std::size_t count, const RewritePolicy& policy) {
    if (count < std::max<std::size_t>(policy.projection_min_count, 2))
        return {false, "too few compatible projections"};
    return admit(Rule::Pack, policy);
}

ProjectionChoice
plan_projection(const Projection& p, const graph::Machine& machine, const RewritePolicy& policy) {
    ProjectionChoice result{pack(p.widths.size(), policy)};
    if (!result.verdict.apply)
        return result;
    if (p.element_bytes == 0
        || !(machine.throughput > 0)
        || !(machine.bandwidth > 0)
        || !(machine.dispatch_seconds >= 0)) {
        throw std::invalid_argument("invalid projection size or machine rates");
    }
    if (p.training && !p.pack_each_call) {
        result.verdict = {false, "training needs a differentiable pack of the current parameters"};
        return result;
    }
    const double rows = static_cast<double>(p.rows);
    const double cols = static_cast<double>(p.input_width);
    const double bytes = static_cast<double>(p.element_bytes);
    const auto seconds = [&](double work, double traffic) {
        return roofline::evaluate(
                   work,
                   traffic,
                   1,
                   machine.throughput,
                   machine.bandwidth,
                   machine.dispatch_seconds
        )
            .seconds;
    };
    const auto multiply = [&](double width, double& traffic) {
        const double work = policy.contraction.evaluate(
            std::array{rows * cols * width, 1., p.has_bias ? rows * width : 0.}
        );
        const double transferred =
            bytes * (rows * cols + cols * width + rows * width + (p.has_bias ? width : 0.));
        traffic += transferred;
        return seconds(work, transferred);
    };
    const double total_width = std::accumulate(p.widths.begin(), p.widths.end(), 0.);
    for (const std::size_t width : p.widths) {
        result.original_seconds += multiply(static_cast<double>(width), result.original_bytes);
        if (p.copy_outputs) {
            const double moved = 2 * bytes * rows * static_cast<double>(width);
            result.copy_bytes += moved;
            result.packed_seconds += seconds(0, moved);
        }
    }
    result.packed_seconds += multiply(total_width, result.packed_bytes);
    if (p.pack_each_call) {
        // Both directions of each cat count. Packing is not a free view.
        const double weights = 2 * bytes * cols * total_width;
        const double biases = p.has_bias ? 2 * bytes * total_width : 0.;
        result.packing_bytes = weights + biases;
        result.packed_seconds += seconds(0, weights);
        if (p.has_bias)
            result.packed_seconds += seconds(0, biases);
    }
    result.packed_bytes += result.packing_bytes + result.copy_bytes;
    if (!(result.packed_seconds < result.original_seconds)) {
        result.verdict = {false, "packing and output copies erase the modeled latency gain"};
    }
    return result;
}

std::vector<std::size_t>
select_edits(std::span<const Site> sites) {
    const IntervalOrder order(sites);
    return order
        .best<double>([&](std::size_t i, double& gain) {
            gain += sites[i].gain;
            return true;
        })
        .second;
}

} // namespace proofline::transformation::rewrites
