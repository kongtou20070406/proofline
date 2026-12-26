#include "graph_fusion_composition.hpp"

#include "invocation_price.hpp"
#include "projection_cost.hpp"
#include "proofline/semantics/projection.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {

using machine::Cost;
using machine::InvocationPrice;
using semantics::Term;
using Ids = std::vector<Id>;

std::optional<machine::ProjectionCost>
projection_cost(const Pricing& pricing, const Options& options, const ProjectionPack& pack) {
    const auto input = machine::projection_matrix(pricing.type(pack.input));
    if (!input)
        return {};
    std::vector<std::size_t> widths;
    widths.reserve(pack.projections.size());
    for (const Id id : pack.projections) {
        const auto output = machine::projection_matrix(pricing.type(id));
        if (!output || input->rows != output->rows)
            return {};
        widths.push_back(output->cols);
    }
    const auto& target = options.target ? *options.target : machine::nominal(options.dtype);
    return machine::price_projections(target, input->rows, input->cols, widths, pack.bias);
}

// A packed projection's output has one allocation. It is present while
// the producer writes it and while the tile reads it. Both individual
// prices exclude the interface tensor; account for this edge once.
std::optional<Cost>
packed_tile(const machine::ProjectionCost& producers, const std::optional<Cost>& tile) {
    if (!tile || !tile->work)
        return {};
    Cost composed = machine::sequence(producers.packed, *tile);
    if (composed.peak_bytes)
        *composed.peak_bytes += producers.activation_bytes;
    return composed;
}

// A batch extent may remain open even though every matrix is known.
// Retained state is then exact; the workspace and execution time are not.
std::optional<Cost>
packed_state(
    const Terms& terms,
    const Pricing& pricing,
    const Options& options,
    const ProjectionPack& pack
) {
    double weights = 0., columns = 0.;
    for (const Id id : pack.projections) {
        const auto map = semantics::projection(*terms.at(id), terms);
        if (!map)
            return {};
        const auto matrix = machine::contraction_matrix(pricing.type(map->weight));
        if (!matrix)
            return {};
        weights += double(matrix->rows) * matrix->cols;
        columns += map->transpose ? matrix->cols : matrix->rows;
    }
    const auto& target = options.target ? *options.target : machine::nominal(options.dtype);
    Cost state{.launches = 1};
    machine::price_snapshot(state, target, weights);
    if (pack.bias)
        machine::price_snapshot(state, target, columns);
    return state;
}

bool
concrete(const std::optional<Cost>& cost) {
    return cost && (cost->work || cost->bytes);
}

// Partial pricing of a workload is unusable as a mean. Keep the symbolic
// schedule (including any known storage bound) unless every live call
// contributes to the same alternative.
class Samples {
public:
    void
    add(const std::optional<Cost>& price, const semantics::Invocation& visit) {
        if (concrete(price))
            total_.add(*price, visit.count, visit.owners);
        else
            complete_ = false;
    }

    void
    apply(std::optional<Cost>& price) const {
        if (complete_ && !total_.empty())
            price = total_.mean();
    }

private:
    InvocationPrice total_;
    bool complete_ = true;
};

void
by_invocation(
    const Terms& terms,
    const Options& options,
    Choice& choice,
    const ProjectionPack* pack
) {
    if (options.visits.empty())
        return;
    if (std::ranges::any_of(choice.alternatives, [](const Candidate& candidate) {
            return candidate.cost && candidate.cost->retained_bytes;
        })) {
        // A shared definition can be called more often than it owns
        // physical snapshots. Only preparation and retention change.
        std::size_t visits = 0, owners = 0;
        for (const auto& site : options.visits) {
            visits += site.count;
            owners += site.owners;
        }
        if (visits)
            for (auto& candidate : choice.alternatives)
                if (candidate.cost && candidate.cost->retained_bytes) {
                    InvocationPrice price;
                    price.add(*candidate.cost, visits, owners);
                    candidate.cost = price.mean();
                }
    }
    if (concrete(choice.original)
        && std::ranges::all_of(choice.alternatives, [](const Candidate& candidate) {
               return concrete(candidate.cost);
           }))
        return;
    BoundTypes bound(terms, choice.members);
    Samples reference;
    std::vector<Samples> alternatives(choice.alternatives.size());
    const Pricing pricing(terms, options, nullptr, &bound);
    for (const auto& visit : options.visits) {
        if (!visit.count)
            continue;
        bound.specialize(visit);
        reference.add(pricing.original(choice.members), visit);
        const auto producers = pack ? projection_cost(pricing, options, *pack) : std::nullopt;
        for (std::size_t i = 0; i < alternatives.size(); ++i) {
            const Candidate& candidate = choice.alternatives[i];
            // A single multi-output launch charges each visible write. A
            // multi-launch schedule accounts for its own intermediate edges.
            const bool multi = choice.outputs.size() > 1
                               && candidate.launches.size() == 1
                               && candidate.library.empty();
            auto quote = multi ? pricing.emitted(candidate.launches.front(), choice.outputs)
                               : pricing.mixed(candidate);
            if (candidate.pack)
                quote = producers ? packed_tile(*producers, quote) : std::nullopt;
            alternatives[i].add(quote, visit);
        }
    }
    reference.apply(choice.original);
    for (std::size_t i = 0; i < alternatives.size(); ++i)
        alternatives[i].apply(choice.alternatives[i].cost);
}

} // namespace

void
price_bound_shapes(const Terms& terms, const Options& options, Choice& choice) {
    if (std::ranges::none_of(choice.alternatives, [](const Candidate& candidate) {
            return candidate.pack.has_value();
        }))
        by_invocation(terms, options, choice, nullptr);
}

void
price_projection_pack(
    const Terms& terms,
    const Options& options,
    const ProjectionPack& pack,
    Choice& choice
) {
    const Pricing pricing(terms, options);
    const auto producers = projection_cost(pricing, options, pack);
    const auto state = producers ? std::nullopt : packed_state(terms, pricing, options, pack);
    choice.original = pricing.original(choice.members);
    for (Candidate& candidate : choice.alternatives) {
        if (candidate.pack) {
            if (producers)
                candidate.cost = packed_tile(*producers, candidate.cost);
            else if (state && candidate.cost) {
                const Cost& tile = *candidate.cost;
                candidate.cost = Cost{
                    .setup_us = state->setup_us + tile.setup_us,
                    .launches = state->launches + tile.launches,
                    .retained_bytes = state->retained_bytes + tile.retained_bytes
                };
            } else
                candidate.cost.reset();
        } else {
            // Separate projection outputs can die at different times. A
            // scalar sum of both boundaries' peaks would retain every
            // projection until the end of the consumer program.
            candidate.cost = pricing.mixed(candidate);
        }
    }
    by_invocation(terms, options, choice, &pack);
}

BindingStorage::BindingStorage(const tensor_ir::Function& function, const LocalBindings& locals)
    : locals_(locals) {
    if (locals.empty())
        return;
    for (const auto& block : function.compute_blocks())
        for (const auto& instruction : block.instructions) {
            const Term& term = instruction.term;
            position_.emplace(term.id, terms_.size());
            terms_.emplace(term.id, &term);
        }
}

std::optional<BindingPeaks>
BindingStorage::peaks(const Choice& choice, const Options& options) const {
    if (locals_.empty()
        || std::ranges::none_of(choice.members, [&](Id id) { return locals_.contains(id); }))
        return {};
    // A cut's DFS order can differ from its evaluation order. The latter
    // determines when a second assignment releases the previous result.
    Ids ordered = choice.members;
    std::ranges::sort(ordered, {}, [&](Id id) { return position_.at(id); });
    const auto quote = [&](const BoundTypes* bound) {
        const Pricing pricing(terms_, options, &locals_, bound);
        BindingPeaks peaks{pricing.local_peak(ordered), {}};
        for (const Candidate& candidate : choice.alternatives) {
            if (candidate.library.empty() || !candidate.cost) {
                peaks.alternatives.push_back({});
                continue;
            }
            const auto cost = pricing.mixed(candidate);
            auto temporary = cost ? cost->peak_bytes : std::nullopt;
            if (temporary)
                *temporary += candidate.cost->retained_bytes - cost->retained_bytes;
            peaks.alternatives.push_back(temporary);
        }
        return peaks;
    };
    auto result = quote(nullptr);
    if (result.reference || options.visits.empty())
        return result;
    BoundTypes bound(terms_, ordered);
    const auto merge = [](std::optional<double>& peak, std::optional<double> sample) {
        if (peak && sample)
            peak = std::max(*peak, *sample);
        else
            peak.reset();
    };
    bool first = true;
    for (const auto& visit : options.visits) {
        if (!visit.count)
            continue;
        bound.specialize(visit);
        auto sample = quote(&bound);
        if (first) {
            result = std::move(sample);
            first = false;
        } else {
            merge(result.reference, sample.reference);
            for (std::size_t i = 0; i < result.alternatives.size(); ++i)
                merge(result.alternatives[i], sample.alternatives[i]);
        }
    }
    return result;
}

std::optional<ProductQuotes>
price_tree(
    const semantics::Function& original,
    const tensor_ir::Function& optimized,
    const tensor_ir::Edit& edit,
    std::span<const Id> members,
    const Candidate& candidate,
    const Options& options,
    const LocalBindings& locals
) {
    Terms before, after;
    Ids ordered;
    const std::unordered_set<Id> region(members.begin(), members.end());
    for (const auto& term : original.terms) {
        before.emplace(term.id, &term);
        if (region.contains(term.id))
            ordered.push_back(term.id);
    }
    if (ordered.size() != region.size() || edit.after.empty())
        return {};
    for (const auto& block : optimized.compute_blocks())
        for (const auto& inst : block.instructions)
            after.emplace(inst.term.id, &inst.term);
    const auto products = std::span<const Id>(edit.after).first(edit.after.size() - 1);
    const Pricing updated(after, options);
    ProductQuotes quotes;
    quotes.reference = Pricing(before, options, &locals).original(ordered);
    quotes.device = updated.sequence(candidate.launches, products);
    if (candidate.launches.size() == 1 && quotes.device && quotes.device->work) {
        const auto plain =
            updated.sequence({}, products, candidate.launches.front().kernel.members);
        if (plain && plain->work)
            quotes.library = plain;
    }
    return quotes;
}

std::optional<ProductQuotes>
price_shared_tree(
    const tensor_ir::Function& function,
    const products::Order& order,
    std::span<const Id> members,
    const Candidate& candidate,
    const Options& options,
    const LocalBindings& locals
) {
    if (options.visits.empty()
        || candidate.launches.size() != 1
        || candidate.launches.front().kernel.inputs.size() < 2)
        return {};
    const Id root = order.root, inner = order.inner;
    const std::unordered_set<Id> region(members.begin(), members.end());
    Terms terms;
    Ids ordered;
    for (const auto& block : function.compute_blocks())
        for (const auto& instruction : block.instructions) {
            const Term& term = instruction.term;
            terms.emplace(term.id, &term);
            if (region.contains(term.id))
                ordered.push_back(term.id);
        }
    if (ordered.size() != region.size() || !region.contains(root) || !region.contains(inner))
        return {};
    const auto original = order.terms(terms, false);
    const auto replacement = order.terms(terms, true);
    terms[inner] = &original[0];
    terms[root] = &original[1];
    BoundTypes bound(terms, ordered);
    Terms after = terms;
    after[inner] = &replacement[0];
    after[root] = &replacement[1];
    auto launches = candidate.launches;
    // Reassociation only substitutes the matrix operands. An integrated
    // epilogue keeps its remaining ABI ports (e.g. the column bias).
    std::ranges::copy(replacement[1].inputs, launches.front().kernel.inputs.begin());
    const Pricing baseline(terms, options, &locals, &bound);
    const Pricing updated(after, options, nullptr, &bound);
    InvocationPrice reference, library, device;
    for (const auto& site : options.visits) {
        const auto bindings = semantics::edge_bindings(*site.summary, *site.edge);
        bound.specialize(bindings);
        const auto base = baseline.original(ordered);
        bound.redefine(inner, semantics::workload::specialize(replacement[0].type, bindings));
        const auto& rhs = bound.type(replacement[1].inputs[1]);
        if (!rhs.shape || rhs.shape->size() != 2)
            return {};
        const auto plain = updated.original(ordered);
        const auto fused = updated.sequence(launches, std::span<const Id>(&inner, 1));
        if (!base || !plain || !fused || !fused->work || !std::isfinite(fused->us))
            return {};
        reference.add(*base, site.count);
        library.add(*plain, site.count);
        device.add(*fused, site.count);
    }
    return ProductQuotes{reference.mean(), library.mean(), device.mean()};
}

} // namespace proofline::transformation::graph_fusion
