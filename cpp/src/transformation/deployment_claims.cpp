#include "deployment_claims.hpp"
#include "deployment_selection.hpp"

#include <algorithm>
#include <unordered_map>

namespace proofline::transformation::deploy::detail {

CoverageIndex::CoverageIndex(const Families& families)
    : covered_(families.size()) {
    std::unordered_map<std::string_view, std::unordered_map<Id, Indices>> regions;
    std::vector<std::vector<Id>> cuts;
    cuts.reserve(families.size());
    // Index one mandatory member, rather than forming every pair of
    // regions that read the same activation or parameter.
    for (Index i = 0; i < families.size(); ++i) {
        const Family& family = families[i];
        const std::vector<Id>& cut = cuts.emplace_back(members(family.origins));
        if (!cut.empty())
            regions[family.symbol][cut.back()].push_back(i);
    }
    for (Index i = 0; i < cuts.size(); ++i) {
        if (cuts[i].empty())
            continue;
        const auto& owners = regions.at(families[i].symbol);
        for (const Id id : cuts[i]) {
            const auto group = owners.find(id);
            if (group == owners.end())
                continue;
            for (const Index other : group->second)
                if (other == i
                    || cuts[other].size() == 1
                    || (cuts[other].size() <= cuts[i].size()
                        && std::ranges::includes(cuts[i], cuts[other])))
                    covered_[i].push_back(other);
        }
        std::ranges::sort(covered_[i]);
    }
}

bool
CoverageIndex::covers(Index outer, Index inner) const {
    return std::ranges::binary_search(covered_[outer], inner);
}

namespace {

// A region owns the computations for which it has already accounted.
// In particular a library prefix is part of the quoted schedule: replacing
// its producers independently would charge their savings twice and could
// change their physical layout. Inputs at the cut remain freely reusable.
Exclusions
physical_overlap(
    const Analysis& analysis,
    const Families& families,
    const CoverageIndex& coverage
) {
    std::unordered_map<std::string_view, std::unordered_multimap<Id, Index>> owners;
    std::unordered_multimap<std::string_view, Index> external;
    Exclusions pairs;
    for (Index i = 0; i < families.size(); ++i) {
        const Family& family = families[i];
        // A single library operation can replace an entire subgraph
        // before any device code is involved. A nested reassociation
        // cannot also claim the products removed by that operation.
        if (family.choice_ids.empty()
            && std::ranges::any_of(family.alternatives, &Alternative::library_call))
            for (const Index inner : coverage.covered(i))
                if (i != inner)
                    pairs.emplace_back(std::min(i, inner), std::max(i, inner));
        for (const std::string& id : family.choice_ids) {
            if (const auto* choice = analysis.choice(id)) {
                auto& local = owners[family.symbol];
                for (Id member : choice->members)
                    local.emplace(member, i);
            } else {
                // Standalone SDK clients can supply their own physical IDs.
                const auto [first, end] = external.equal_range(id);
                for (auto it = first; it != end; ++it)
                    if (it->second != i)
                        pairs.emplace_back(it->second, i);
                external.emplace(id, i);
            }
        }
    }
    for (Index i = 0; i < families.size(); ++i) {
        const Family& family = families[i];
        const auto local = owners.find(family.symbol);
        if (local == owners.end())
            continue;
        const auto claim = [&](Id output) {
            const auto [first, end] = local->second.equal_range(output);
            for (auto it = first; it != end; ++it)
                if (const Index other = it->second; other != i)
                    pairs.emplace_back(std::min(i, other), std::max(i, other));
        };
        if (family.choice_ids.empty()) {
            for (Id output : family.origins)
                claim(output);
            continue;
        }
        // Distinct launches may read the same value or share constants.
        // Only a competing definition of an output or internal boundary
        // claims that value, including multi-result cuts and rematerialization.
        for (const std::string& id : family.choice_ids)
            if (const auto* choice = analysis.choice(id)) {
                for (Id output : choice->outputs)
                    claim(output);
                for (const auto& candidate : choice->alternatives) {
                    for (const auto& launch : candidate.launches)
                        claim(launch.root);
                    for (Id output : candidate.library)
                        claim(output);
                }
            }
    }
    std::ranges::sort(pairs);
    const auto duplicate = std::ranges::unique(pairs);
    pairs.erase(duplicate.begin(), duplicate.end());
    return pairs;
}

enum class Priority { Structural, Library, Priced, Observed, Pinned };

Priority
priority(const machine::Decision& decision, bool pressure) {
    if (decision.requested)
        return Priority::Pinned;
    const auto& original = decision.variants.front();
    // A storage-first query may need an untimed alternative with a
    // smaller footprint. The portfolio compares those complete peaks.
    if (pressure)
        return Priority::Structural;
    if (!original.score_us) {
        for (const auto& variant : decision.variants)
            if (variant.legal && variant.prefers_library() && variant.structural_gain > 0.)
                return Priority::Library;
        return Priority::Structural;
    }
    for (const auto& variant : std::span(decision.variants).subspan(1))
        if (variant.legal && variant.score_us)
            return original.measured_us && variant.measured_us ? Priority::Observed
                                                               : Priority::Priced;
    return Priority::Structural;
}

} // namespace

Exclusions
semantic_exclusions(
    const Analysis& analysis,
    const Families& families,
    const CoverageIndex& coverage,
    std::vector<Selection>& selections,
    std::vector<Offer>& offers
) {
    Exclusions pairs = physical_overlap(analysis, families, coverage);
    if (pairs.empty())
        return pairs;

    // A pin to "original" has no edit. Keep its ownership visible even
    // then, otherwise an unpriced nested rewrite can silently bypass it.
    const bool pressure = analysis.target
                          && (analysis.target->objective == machine::Objective::Memory
                              || analysis.target->memory_budget);
    std::vector<Priority> priorities;
    priorities.reserve(selections.size());
    for (const auto& selection : selections)
        priorities.push_back(priority(selection.decision, pressure));
    std::vector<bool> covered(selections.size());
    // A discarded wider cut must not keep reserving its other producers.
    // Resolve the strongest evidence first, independent of discovery order.
    for (Priority level :
         {Priority::Pinned, Priority::Observed, Priority::Priced, Priority::Library})
        for (auto [a, b] : pairs) {
            if (priorities[a] < priorities[b])
                std::swap(a, b);
            if (priorities[a] != level || priorities[b] == level || covered[a] || covered[b])
                continue;
            // A library covers its whole operation, not a larger fusion
            // that also removes work outside that operation.
            if (level == Priority::Library && !coverage.covers(a, b))
                continue;
            covered[b] = true;
            selections[b].reason =
                "covered by higher-priority choice " + selections[a].decision.site;
        }
    std::erase_if(offers, [&](const Offer& offer) { return covered[offer.family]; });
    return pairs;
}

} // namespace proofline::transformation::deploy::detail
