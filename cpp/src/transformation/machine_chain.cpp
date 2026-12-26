#include "machine_chain.hpp"
#include "machine_memory.hpp"
#include "machine_tiles.hpp"
#include "product_order.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace proofline::transformation::machine {
namespace {
using compiler::ChainPlan;
using compiler::Dimension;
using compiler::Edge;
using compiler::Index;
using Steps = std::vector<Edge>;
using Dimensions = std::span<const Dimension>;

// Half-open intervals in the original ordered operands. Uniform batches
// use the ordinary shape cache. A heterogeneous chain needs the number
// of broadcast matrices in every subproduct, including its inputs.
struct Geometry {
    Dimensions dims;
    Dimension uniform{1};
    std::vector<Dimension> batches;

    [[nodiscard]] Dimension
    count(Index i, Index j) const {
        return batches.empty() ? uniform : batches[i * (dims.size() - 1) + j - 1];
    }

    [[nodiscard]] double
    elements(Index i, Index j) const {
        return double(count(i, j)) * dims[i] * dims[j];
    }

    template <class Price>
    [[nodiscard]] auto
    product(Index i, Index k, Index j, const Price& price) const {
        const auto batch = count(i, j);
        // A shared right matrix permits a single GEMM over flattened
        // leading dimensions. No reshape is introduced in the source.
        if (batch > 1
            && count(k, j) == 1
            && dims[i] <= std::numeric_limits<Dimension>::max() / batch)
            return price(batch * dims[i], dims[k], dims[j], 1);
        return price(dims[i], dims[k], dims[j], batch);
    }

    template <class Price>
    [[nodiscard]] Steps
    order(const Price& price, double write_cost = 0.) const {
        if (batches.empty()) {
            return compiler::detail::order_products(
                dims,
                [&](Dimension m, Dimension k, Dimension n) {
                    return price(m, k, n, uniform) + write_cost * double(uniform) * m * n;
                }
            );
        }
        return compiler::detail::order_intervals(dims, [&](Index i, Index k, Index j) {
            return product(i, k, j, price) + write_cost * elements(i, j);
        });
    }

    // Keep interval endpoints (not only a result shape) so permutations
    // of square operands and repeated uses cannot masquerade as an order.
    template <class Price>
    [[nodiscard]] Cost
    evaluate(ChainPlan& plan, const Price& price, double width = 0.) const {
        std::vector<Edge> spans;
        spans.reserve(dims.size() + plan.steps.size());
        for (Index i = 1; i < dims.size(); ++i)
            spans.emplace_back(i - 1, i);
        Cost cost;
        const auto temporary = [&](Index i, Index j) {
            return (j == i + 1 || j - i == dims.size() - 1) ? 0. : width * elements(i, j);
        };
        double live = 0., peak = 0.;
        plan.written_elements = 0.;
        for (const auto& [left, right] : plan.steps) {
            const auto [i, k] = spans.at(left);
            const auto [next, j] = spans.at(right);
            if (k != next)
                throw std::invalid_argument("Product order must preserve adjacent operands");
            const Cost launch = product(i, k, j, price);
            cost = sequence(cost, launch);
            if (width) {
                // Materialize the new tensor before dropping its inputs.
                // Library workspace is live only during this multiplication.
                live += temporary(i, j);
                peak = std::max(peak, live + launch.peak_bytes.value_or(0.));
                live -= temporary(i, k) + temporary(k, j);
            }
            plan.written_elements += elements(i, j);
            spans.emplace_back(i, j);
        }
        if (plan.steps.size() != dims.size() - 2 || spans.back() != Edge{0, dims.size() - 1})
            throw std::invalid_argument("Product order must cover the entire chain");
        plan.work = cost.work;
        if (width)
            cost.peak_bytes = peak;
        return cost;
    }
};

std::optional<Dimension>
volume(Dimensions shape) {
    Dimension count = 1;
    for (const auto d : shape) {
        if (d && count > std::numeric_limits<Dimension>::max() / d)
            return {};
        count *= d;
    }
    return count;
}

template <typename Prefix>
bool
broadcast(Geometry& shape, std::vector<Dimension>& dims, const Prefix& prefix) {
    const Index n = dims.size() - 1;
    const auto first = prefix(0);
    bool shared = true, uniform = true;
    for (Index i = 1; i < n; ++i) {
        const auto batch = prefix(i);
        shared &= batch.empty();
        uniform &= std::ranges::equal(first, batch);
    }
    if (shared || uniform) {
        const std::vector<Dimension> axes(first.begin(), first.end());
        const auto copies = volume(axes);
        if (!copies)
            return false;
        if (shared) {
            if (*copies && dims[0] > std::numeric_limits<Dimension>::max() / *copies)
                return false;
            dims[0] *= *copies;
        } else
            shape.uniform = *copies;
        return true;
    }
    if (n > shape.batches.max_size() / n)
        throw std::length_error("Broadcast product exceeds the addressable interval table");
    shape.batches.resize(n * n);
    // Right-align batch axes, including 0 broadcast against 1. Visit each
    // [i,j) once, irrespective of how many cuts the DP prices inside it.
    std::vector<Dimension> extents;
    for (Index i = 0; i < n; ++i) {
        extents.clear();
        for (Index j = i; j < n; ++j) {
            const auto batch = prefix(j);
            extents.resize(std::max(extents.size(), batch.size()), 1);
            for (Index axis = 0; axis < batch.size(); ++axis) {
                const Dimension next = batch[batch.size() - axis - 1];
                if (extents[axis] == 1)
                    extents[axis] = next;
                else if (next != 1 && extents[axis] != next)
                    return false;
            }
            const auto copies = volume(extents);
            if (!copies)
                return false;
            shape.batches[i * n + j] = *copies;
        }
    }
    return true;
}

ChainChoice
select_chain(
    const Target& target,
    std::string site,
    const Geometry& shape,
    std::span<const Edge> original,
    const ChainPlan& work_optimum,
    std::vector<compiler::ChainPlan>* capture = nullptr,
    bool specialize_batch = true
) {
    const auto dimensions = shape.dims;
    if (dimensions.size() < 3)
        throw std::invalid_argument("Expected at least two matrix operands");
    const std::string generic = site;
    std::string unbatched;
    auto override = target.choices.find(site);
    if (!target.measurements.empty()
        || !target.peak_measurements.empty()
        || !target.choices.empty()) {
        std::string axes;
        for (Index i = 0; i < dimensions.size(); ++i) {
            if (i)
                axes += ',';
            axes += std::to_string(dimensions[i]);
        }
        const auto specialize = [&](const std::string& key) {
            if (const auto it = target.choices.find(key); it != target.choices.end())
                override = it;
            if (target.measurements.contains(key)
                || target.choices.contains(key)
                || target.peak_measurements.contains(key))
                site = key;
        };
        unbatched = generic + '@' + axes;
        specialize(unbatched);
        if (specialize_batch && shape.batches.empty())
            specialize(generic + '@' + std::to_string(shape.uniform) + ',' + axes);
    }
    const Tiles domain = tiles(target);
    const auto price = [&](Dimension m, Dimension k, Dimension n, Dimension batch) {
        return gemm(target, domain, m, k, n, batch);
    };
    std::vector<ChainPlan> plans;
    std::vector<Variant> variants;
    const auto add = [&](std::string name, Steps steps) {
        auto& plan = plans.emplace_back();
        plan.steps = std::move(steps);
        const Cost cost = shape.evaluate(plan, price, target.element_bytes);
        auto& variant = variants.emplace_back(std::move(name), cost);
        if (plans.size() > 1 && plan.steps == plans.front().steps) {
            variant.legal = false;
            variant.reason = "same order as original";
        }
    };
    add("original", {original.begin(), original.end()});
    add("work", work_optimum.steps);
    std::optional<Index> tiled;
    const bool hardware = target.peak_flops > 0. && target.bandwidth > 0.;
    if (hardware) {
        auto ordered = shape.order([&](Dimension m, Dimension k, Dimension n, Dimension batch) {
            return price(m, k, n, batch).us;
        });
        if (ordered == plans[0].steps)
            tiled = 0;
        else if (ordered == plans[1].steps)
            tiled = 1;
        else {
            tiled = plans.size();
            add("tiled", std::move(ordered));
        }
    }
    // Both models can prefer the original. For three operands there is
    // exactly one other tree, and paired observations can still select it.
    if (dimensions.size() == 4 && plans.size() == 2 && !variants[1].legal) {
        if (original.front().first == 0)
            add("alternate", {{1, 2}, {0, 3}});
        else
            add("alternate", {{0, 1}, {3, 2}});
    }
    // Enumerate the nondominated orders only for a memory-aware query.
    // A profile may time these trees even in a later latency-only run.
    const auto frontier = [](std::string_view name) {
        return name == "memory" || name.starts_with("frontier_");
    };
    const auto sampled = [&](const std::string& key) {
        const auto row = target.measurements.find(key);
        return row != target.measurements.end()
               && std::ranges::any_of(row->second, [&](const auto& entry) {
                      return frontier(entry.first);
                  });
    };
    std::optional<Index> memory;
    if (dimensions.size() == 4) {
        const auto& a = variants.front().cost;
        const auto& b = variants.back().cost;
        const bool right =
            b.peak_bytes < a.peak_bytes
            || (b.peak_bytes == a.peak_bytes && (hardware ? b.us < a.us : b.work < a.work));
        memory = right ? variants.size() - 1 : 0;
    } else if (
        target.objective == Objective::Memory
        || target.memory_budget
        || target.peak_measurements.contains(site)
        || target.peak_measurements.contains(unbatched)
        || target.peak_measurements.contains(generic)
        || sampled(site)
        || sampled(unbatched)
        || (generic != site && sampled(generic))
        || (override != target.choices.end() && frontier(override->second))
    ) {
        auto orders = memory_orders(
            dimensions.size() - 1,
            [&](Index i, Index j) { return target.element_bytes * shape.elements(i, j); },
            [&](Index i, Index k, Index j) {
                const Cost step = shape.product(i, k, j, price);
                return std::pair{hardware ? step.us : step.work, step.peak_bytes.value_or(0.)};
            }
        );
        for (Index i = 0; i < orders.size(); ++i) {
            auto& steps = orders[i].steps;
            const auto existing = std::ranges::find(plans, steps, &ChainPlan::steps);
            if (i == 0)
                memory = existing - plans.begin();
            if (existing == plans.end())
                add(i ? "frontier_" + std::to_string(i) : "memory", std::move(steps));
        }
    }
    // A three-factor chain has exactly one alternate syntax. The same
    // measurement key should survive a different target nominating it.
    const auto observe = [&](const auto& table, Index index) -> std::optional<double> {
        auto row = table.find(site);
        if (row == table.end() && !unbatched.empty())
            row = table.find(unbatched);
        if (row == table.end())
            row = table.find(generic);
        if (row == table.end())
            return {};
        const auto& values = row->second;
        if (const auto it = values.find(variants[index].name); it != values.end())
            return it->second;
        if (index
            && dimensions.size() == 4
            && variants[index].legal
            && values.contains("reassociate"))
            return values.at("reassociate");
        if (memory == index && values.contains("memory"))
            return values.at("memory");
        return {};
    };
    for (Index i = 0; i < variants.size(); ++i) {
        variants[i].measured_us = observe(target.measurements, i);
        variants[i].measured_peak_bytes = observe(target.peak_measurements, i);
    }
    std::optional<std::string_view> requested;
    if (override != target.choices.end()) {
        requested = override->second;
        if (dimensions.size() == 4 && (*requested == "reassociate" || *requested == "alternate"))
            requested = variants.back().name;
        else if (*requested == "tiled" && tiled)
            requested = variants[*tiled].name;
        else if (*requested == "memory" && memory)
            requested = variants[*memory].name;
    }
    auto decision = choose(target, std::move(site), std::move(variants), requested);
    const Index selected = decision.selected;
    if (capture && !decision.requested) {
        *capture = std::move(plans);
        return {std::move(decision), (*capture)[selected]};
    }
    return {std::move(decision), std::move(plans[selected])};
}

} // namespace

bool
price_profile_shape(
    const Target& target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left,
    Dimensions axes
) {
    const auto dims = axes.last(4);
    const bool batched = axes.size() == 5;
    const Dimension batch = batched ? axes.front() : 1;
    const Steps original = left ? Steps{{0, 1}, {3, 2}} : Steps{{1, 2}, {0, 3}};
    const auto work = compiler::matrix_chain(dims, policy.write_cost, policy.contraction, batch);
    // A four-axis row applies to any batch. A separate @1,... override
    // must not leak into its price merely because the default batch is 1.
    const auto choice = select_chain(target, site, {dims, batch}, original, work, nullptr, batched);
    return choice.decision.selected != 0;
}

ChainChoice
plan_chain(
    const Target& target,
    std::string site,
    std::span<const compiler::Dimension> dimensions,
    std::span<const compiler::Edge> original_steps,
    const compiler::ChainPlan& work_optimum,
    std::size_t batch
) {
    return select_chain(target, std::move(site), {dimensions, batch}, original_steps, work_optimum);
}

namespace {
template <typename Prefix>
rewrites::ProductChoice
price_products(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    std::span<const semantics::Id> members,
    Dimensions dimensions,
    std::span<const Edge> original,
    const Prefix& prefix
) {
    std::vector<Dimension> dims(dimensions.begin(), dimensions.end());
    Geometry shape{dims};
    if (!broadcast(shape, dims, prefix))
        return {{false, "incompatible batch extents"}};
    const auto work = [&](Dimension m, Dimension k, Dimension n, Dimension batch) {
        return compiler::detail::multiply_work(policy.contraction, m, k, n, batch);
    };
    const auto evaluate = [&](ChainPlan& plan) {
        return shape.evaluate(plan, [&](Dimension m, Dimension k, Dimension n, Dimension batch) {
            return Cost{.work = work(m, k, n, batch)};
        });
    };
    compiler::ProductTree tree;
    ChainPlan baseline;
    baseline.steps.assign(original.begin(), original.end());
    tree.original_work = evaluate(baseline).work;
    tree.original_written_elements = baseline.written_elements;
    if (shape.batches.empty()) {
        tree.plan =
            compiler::matrix_chain(dims, policy.write_cost, policy.contraction, shape.uniform);
    } else {
        tree.plan.steps = shape.order(work, policy.write_cost);
        (void)evaluate(tree.plan);
    }
    auto choice = rewrites::choose_product(tree, policy);
    if (study.target) {
        const std::string site =
            std::string(study.function) + ":" + std::to_string(members.front());
        const bool pressure =
            study.target->objective == Objective::Memory || study.target->memory_budget;
        std::vector<ChainPlan> frontier;
        auto priced = select_chain(
            *study.target,
            site,
            shape,
            original,
            tree.plan,
            pressure && study.orders ? &frontier : nullptr
        );
        if (priced.decision.requested || priced.decision.variants.front().score_us || pressure) {
            choice.verdict.apply = priced.decision.selected != 0;
            choice.candidate = std::move(priced.plan);
            (void)evaluate(choice.candidate);
        } else {
            priced.decision.selected = choice.verdict.apply ? 1 : 0;
        }
        if (!frontier.empty()) {
            study.orders->push_back(
                {{members.begin(), members.end()}, study.decisions.size(), std::move(frontier)}
            );
        }
        study.decisions.push_back(std::move(priced.decision));
    }
    return choice;
}
} // namespace

rewrites::ProductChoice
price_source_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const semantics::Region& region,
    std::span<const semantics::Id> members,
    std::span<const semantics::Id> operands,
    Dimensions dimensions,
    std::span<const Edge> original
) {
    return price_products(study, policy, members, dimensions, original, [&](Index operand) {
        const auto& axes = *region.at(operands[operand]).shape;
        return std::span(axes).first(axes.size() - 2);
    });
}

rewrites::ProductChoice
price_linked_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const products::Tree& tree,
    const products::ShapeKey& shapes
) {
    std::vector<Dimension> dims;
    dims.reserve(shapes.size() + 1);
    for (const auto& shape : shapes) {
        const auto rows = shape[shape.size() - 2];
        if (dims.empty())
            dims.push_back(rows);
        else if (dims.back() != rows)
            return {{false, "incompatible contraction dimensions"}};
        dims.push_back(shape.back());
    }
    return price_products(study, policy, tree.members, dims, tree.original, [&](Index operand) {
        const auto& axes = shapes[operand];
        return std::span(axes).first(axes.size() - 2);
    });
}

} // namespace proofline::transformation::machine
