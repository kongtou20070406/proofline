#include "deployment_selection.hpp"
#include "deployment_claims.hpp"
#include "deployment_portfolio.hpp"
#include "deployment_profile.hpp"
#include "train_timeline.hpp"

#include <algorithm>
#include <limits>
#include <tuple>
#include <unordered_map>

namespace proofline::transformation::deploy::detail {

std::vector<Id>
members(std::span<const Id> origins) {
    std::vector<Id> ids(origins.begin(), origins.end());
    std::ranges::sort(ids);
    const auto duplicate = std::ranges::unique(ids);
    ids.erase(duplicate.begin(), duplicate.end());
    return ids;
}

namespace {

using Suffixes = std::map<Index, std::string>;

// Multiple cuts can project to one historical profile key. Index physical
// coverage only when the key is actually shared; the common single-cut
// case then neither copies identifiers nor sorts the member list.
struct Address {
    std::string_view symbol, rule;
    Index file, begin;

    explicit Address(const Family& family)
        : symbol(family.symbol),
          rule(family.rule),
          file(family.anchor.file),
          begin(family.anchor.begin) {}

    bool operator==(const Address&) const = default;
};

struct AddressHash {
    std::size_t
    operator()(const Address& key) const noexcept {
        return (key.file * 65537 + key.begin) * 131 + std::hash<std::string_view>{}(key.symbol);
    }
};

struct Coverage {
    Index end;
    std::optional<std::tuple<Id, Index, Index>> steps;
    std::vector<Id> origins;

    explicit Coverage(const Family& family)
        : end(family.anchor.end) {
        if (!family.alternatives.empty() && family.alternatives.front().slots) {
            const SlotRange& slots = *family.alternatives.front().slots;
            steps.emplace(slots.call, slots.begin, slots.end);
        } else {
            origins = members(family.origins);
        }
    }

    auto operator<=>(const Coverage&) const = default;

    [[nodiscard]] std::string
    suffix() const {
        if (steps)
            return ":seq:"
                   + std::to_string(std::get<1>(*steps))
                   + "-"
                   + std::to_string(std::get<2>(*steps));
        std::string result = ":end:" + std::to_string(end);
        for (const Id id : origins)
            result += ":" + std::to_string(id);
        return result;
    }
};

void
merge(Family& group, Family& family) {
    if (!group.original)
        group.original = family.original;
    for (auto& id : family.choice_ids)
        if (std::ranges::find(group.choice_ids, id) == group.choice_ids.end())
            group.choice_ids.push_back(std::move(id));
    for (auto& alternative : family.alternatives)
        group.alternatives.push_back(std::move(alternative));
}

// Backends may supply alternatives for a semantic region independently.
// In particular a named PyTorch op and a bound GPU launch are choices at
// the same cut, rather than two edits one must apply in pass order.
Suffixes
coalesce(Families& families) {
    std::unordered_map<Address, Index, AddressHash> positions;
    positions.reserve(families.size());
    std::map<Index, std::map<Coverage, Index>> shared;
    Index size = 0;
    for (Family& family : families) {
        const auto existing = positions.find(Address(family));
        if (existing != positions.end()) {
            const Index first = existing->second;
            auto& cuts = shared[first];
            if (cuts.empty())
                cuts.try_emplace(Coverage(families[first]), first);
            const auto [it, fresh] = cuts.try_emplace(Coverage(family), size);
            if (!fresh) {
                merge(families[it->second], family);
                continue;
            }
        }
        // The index borrows only from the settled prefix of the vector.
        if (&family != &families[size])
            families[size] = std::move(family);
        if (existing == positions.end())
            positions.emplace(Address(families[size]), size);
        ++size;
    }
    families.resize(size);
    Suffixes suffixes;
    for (const auto& [first, cuts] : shared)
        if (cuts.size() > 1)
            for (const auto& [cut, index] : cuts)
                suffixes.emplace(index, cut.suffix());
    return suffixes;
}

// A source adapter generally just names a physical decision. Only changed
// lifetimes, unavailable providers, joint regions or more specific evidence
// warrant another arbitration. Never recompute the mathematical cut here.
std::optional<machine::Decision>
project_decision(const Analysis& context, const Family& family, const SourceProfile& profile) {
    const std::string* id = profile.physical_id();
    if (!id || family.time_unknown || profile.source_evidence())
        return {};
    const graph_fusion::Choice* choice = context.choice(*id);
    if (!choice
        || !choice->decision
        || choice->original != family.original
        || choice->alternatives.size() != family.alternatives.size())
        return {};
    for (Index i = 0; i < family.alternatives.size(); ++i) {
        const Alternative& bound = family.alternatives[i];
        const graph_fusion::Candidate& candidate = choice->alternatives[i];
        if (bound.strategy != candidate.strategy
            || bound.cost != candidate.cost
            || bound.edits.empty()
            || bound.time_unknown
            || bound.requested)
            return {};
    }
    machine::Decision result = *choice->decision;
    result.site = profile.site();
    for (Index i = 0; i < family.alternatives.size(); ++i) {
        machine::Variant& variant = result.variants[i + 1];
        variant.physical_name = std::move(variant.name);
        variant.name = family.alternatives[i].name;
        if (variant.reason.empty())
            variant.reason = family.alternatives[i].reason;
    }
    return result;
}

machine::Decision
price(const Analysis& context, const Family& family, std::string_view suffix) {
    const machine::Target fallback;
    const machine::Target& target = context.target ? *context.target : fallback;
    const SourceProfile profile(target, family, suffix);
    if (std::optional<machine::Decision> projection = project_decision(context, family, profile))
        return std::move(*projection);
    std::vector<machine::Variant> variants;
    variants.reserve(family.alternatives.size() + 1);
    variants.emplace_back("original", family.original.value_or(machine::Cost{}));
    auto requested = profile.requested();
    variants.front().modeled = family.original.has_value() && !family.time_unknown;
    for (const auto& choice : family.alternatives) {
        if (!requested && choice.requested)
            requested = choice.name;
        variants.emplace_back(
            choice.name,
            choice.cost.value_or(machine::Cost{}),
            std::nullopt,
            !choice.edits.empty(),
            choice.reason
        );
        // A device launch with a logical footprint but no time quote is
        // different from a true zero-cost elimination of the original.
        variants.back().modeled =
            choice.cost && !choice.time_unknown && (choice.devices.empty() || choice.cost->us > 0.);
        variants.back().set_library(choice.library_call, !context.settings.prefer_generated());
        if (choice.strategy)
            variants.back().physical_name = graph_fusion::name(*choice.strategy);
        if (!family.choice_ids.empty() || !choice.devices.empty() || choice.library_call)
            variants.back().structural_gain = choice.gain;
    }
    profile.observe(variants);
    return machine::choose(target, profile.site(), std::move(variants), requested);
}

// When two plans have the same prefix, paired latency observations can
// order their suffixes. They cannot price the prefix, estimate the whole
// peak or compare suffixes with different input geometry. A slower suffix
// remains legal and visible; only the better one competes for this prefix.
const machine::Variant*
preferred_extension(
    const Analysis& analysis,
    const Family& family,
    const machine::Decision& combined
) {
    if (family.boundary != PhysicalBoundary::Suffix
        || !family.product
        || family.choice_ids.size() != 1
        || !analysis.target
        || !analysis.target->measurements.contains(family.choice_ids.front())
        || machine::has_paired_times(combined.variants))
        return nullptr;
    const auto* choice = analysis.choice(family.choice_ids.front());
    if (!choice || !choice->decision || !machine::has_paired_times(choice->decision->variants))
        return nullptr;
    const machine::Decision& suffix = *choice->decision;
    for (const auto& variant : std::span(combined.variants).subspan(1))
        if (variant.legal
            && (suffix.selected ? variant.physical_name == suffix.variants[suffix.selected].name
                                : variant.physical_name.empty()))
            return &variant;
    return nullptr;
}

// Insertions at an interval boundary precede/follow the replacement.
// Named arguments at one delimiter claim separate slots. Two writers
// of the same slot must still agree on its value.
bool
overlap(const TextEdit& a, const TextEdit& b) {
    if (a.keyword && b.keyword && a.keyword->name != b.keyword->name)
        return false;
    if (a.span == b.span)
        return a.replacement != b.replacement;
    return a.span.begin < b.span.end && b.span.begin < a.span.end;
}

void
connect(std::vector<Offer>& offers, Index a, Index b) {
    if (a == b)
        return;
    offers[a].conflicts.push_back(b);
    offers[b].conflicts.push_back(a);
}

// A deferred container replacement is one source interval but contains
// many independent computation intervals. Sweep each coordinate system
// separately: a long chain has only neighboring step conflicts, even
// when every projected edit has exactly the same Python source span.
struct EditClaim {
    Index owner;
    const TextEdit* edit;
    const Indices* steps{};

    [[nodiscard]] std::span<const Index>
    owners() const {
        if (steps)
            return *steps;
        return {&owner, 1};
    }
};

void
slot_conflicts(Indices& steps, std::vector<Offer>& offers) {
    std::ranges::sort(steps, {}, [&](Index i) { return offers[i].slots->begin; });
    Indices active;
    for (const Index i : steps) {
        const Index start = offers[i].slots->begin;
        std::erase_if(active, [&](Index other) { return offers[other].slots->end <= start; });
        for (const Index other : active)
            connect(offers, i, other);
        active.push_back(i);
    }
}

// A conflict between physical regions with disjoint edits must also
// bypass the interval-only solver. Offers are contiguous by family.
void
semantic_conflicts(
    const Exclusions& exclusions,
    const Families& families,
    std::vector<Offer>& offers
) {
    if (exclusions.empty())
        return;
    Indices offsets(families.size() + 1);
    Index position = 0;
    for (Index i = 0; i < families.size(); ++i) {
        while (position < offers.size() && offers[position].family == i)
            ++position;
        offsets[i + 1] = position;
    }
    for (auto [x, y] : exclusions) {
        const SourceSpan a = families[x].anchor;
        const SourceSpan b = families[y].anchor;
        for (Index i = offsets[x]; i < offsets[x + 1]; ++i) {
            for (Index j = offsets[y]; j < offsets[y + 1]; ++j) {
                connect(offers, i, j);
                const SlotRange* left = offers[i].slots;
                const SlotRange* right = offers[j].slots;
                const bool adjacent =
                    left && right
                        ? left->call == right->call
                              && left->begin < right->end
                              && right->begin < left->end
                        : !left && !right && a.file == b.file && a.begin < b.end && b.begin < a.end;
                if (!adjacent)
                    offers[i].interval = offers[j].interval = false;
            }
        }
    }
}

void
conflicts(const Exclusions& exclusions, const Families& families, std::vector<Offer>& offers) {
    // Use pointers while sorting: the original edit vectors remain
    // immutable through selection, including very large kernel bodies.
    using Invocation = std::tuple<Index, Index, Index, std::string_view, Id>;
    std::map<Invocation, Indices> containers;
    std::vector<EditClaim> ordered;
    ordered.reserve(offers.size());
    for (Index i = 0; i < offers.size(); ++i) {
        Offer& offer = offers[i];
        for (Index j = i; j > 0 && offers[j - 1].family == offer.family; --j)
            connect(offers, i, j - 1);
        const Family& family = families[offer.family];
        const auto& choice = family.alternatives[offer.variant - 1];
        const auto anchor = family.anchor;
        offer.slots = choice.slots ? &*choice.slots : nullptr;
        offer.interval = choice.edits.size() == 1
                         && choice.edits.front().span == anchor
                         && anchor.begin < anchor.end;
        for (const auto& edit : choice.edits) {
            if (offer.slots && edit.span == anchor) {
                Indices& steps = containers
                    [{anchor.file, anchor.begin, anchor.end, family.symbol, offer.slots->call}];
                if (steps.empty())
                    ordered.emplace_back(i, &edit, &steps);
                steps.push_back(i);
            } else {
                ordered.emplace_back(i, &edit);
            }
        }
    }
    semantic_conflicts(exclusions, families, offers);
    for (auto& [key, steps] : containers)
        slot_conflicts(steps, offers);
    std::ranges::sort(ordered, {}, [](const EditClaim& claim) {
        const SourceSpan s = claim.edit->span;
        return std::tuple{s.file, s.begin, s.end, claim.owner};
    });
    std::vector<const EditClaim*> active;
    for (const EditClaim& claim : ordered) {
        const SourceSpan s = claim.edit->span;
        std::erase_if(active, [&](const EditClaim* item) {
            const SourceSpan prior = item->edit->span;
            return prior.file != s.file
                   || prior.end < s.begin
                   || (prior.end == s.begin && prior.begin != prior.end);
        });
        for (const EditClaim* previous : active) {
            const bool same = s == previous->edit->span;
            if ((same && (claim.steps || previous->steps))
                || overlap(*previous->edit, *claim.edit)) {
                for (const Index owner : claim.owners())
                    for (const Index other : previous->owners())
                        connect(offers, owner, other);
            } else if (same && offers[previous->owner].family != offers[claim.owner].family) {
                // Two unrelated bundles can share an identical edit. This
                // component is not an interval-exclusion problem.
                offers[previous->owner].interval = offers[claim.owner].interval = false;
            }
        }
        active.push_back(&claim);
    }
    for (auto& offer : offers) {
        std::ranges::sort(offer.conflicts);
        const auto duplicates = std::ranges::unique(offer.conflicts);
        offer.conflicts.erase(duplicates.begin(), duplicates.end());
    }
}

// Compare observed times only against observations of the original. For
// symbolic sites, the structural gain records how much of the graph is
// replaced. For untimed memory trade-offs use the same ordinal ordering as
// the machine planner; the resulting relative score is not a time estimate.
double
benefit(
    const machine::Decision& decision,
    const Alternative& alternative,
    Index index,
    const machine::Target* target,
    bool pressure
) {
    const auto& base = decision.variants.front();
    const auto& variant = decision.variants[index];
    const double unit = target && target->launch_us > 0 ? target->launch_us : 1.;
    if (!base.score_us && alternative.gain < 0.)
        return alternative.gain;
    if (alternative.saving_us && !base.score_us)
        return *alternative.saving_us / unit;
    if (base.score_us) {
        if (!variant.score_us) {
            double maximum = *base.score_us;
            for (const auto& observed : decision.variants)
                maximum = std::max(maximum, observed.score_us.value_or(0.));
            // An unobserved alternative is useful only when its storage
            // profile beats every feasible timed alternative.
            return (*base.score_us - maximum) / unit - 1.;
        }
        const double saving = *base.score_us - *variant.score_us;
        if (target
            && saving > 0.
            && *variant.score_us
                   >= *base.score_us * (1. - machine::required_gain(*target, base, variant)))
            return 0.;
        return saving / unit;
    }
    if (variant.structural_gain)
        return *variant.structural_gain;
    const auto& ref = base.cost;
    if (pressure && (ref.work || ref.bytes || ref.launches)) {
        const auto rank = [](const machine::Variant& v) {
            return std::tuple{v.cost.work, v.cost.bytes, v.cost.launches};
        };
        double result = 0.;
        for (const auto& v : decision.variants)
            if (v.legal)
                result += double(rank(v) < rank(base)) - double(rank(v) < rank(variant));
        return result;
    }
    return alternative.gain;
}

} // namespace

void
schedule(const Analysis& context, Families& families, Plan& plan) {
    const Suffixes suffixes = coalesce(families);
    const auto* target = context.target;
    const bool pressure =
        target && (target->objective == machine::Objective::Memory || target->memory_budget);
    std::vector<Offer> offers;
    auto& results = plan.decisions;
    results.reserve(families.size());
    Indices preferred;
    for (Index i = 0; i < families.size(); ++i) {
        const Family& family = families[i];
        const auto suffix = suffixes.find(i);
        auto& result = results.emplace_back(
            family.rule,
            family.symbol,
            family.anchor,
            family.origins,
            price(context, family, suffix == suffixes.end() ? std::string_view{} : suffix->second),
            "original has the lowest cost"
        );
        if (family.rule == "activation_checkpoint") {
            result.checkpoints.resize(family.alternatives.size() + 1);
            for (Index j = 0; j < family.alternatives.size(); ++j)
                result.checkpoints[j + 1] = std::move(families[i].alternatives[j].checkpoints);
        }
        auto& decision = result.decision;
        const auto invocations = context.invocations(family.symbol);
        std::size_t calls = 0;
        for (const Invocation& site : invocations)
            calls += std::min(std::numeric_limits<std::size_t>::max() - calls, site.count);
        result.calls = std::max<std::size_t>(1, calls);
        preferred.push_back(decision.selected);
        if (!decision.reason.empty())
            result.reason = decision.reason;
        // A single training region already has a complete machine
        // decision. Every cut installs an alternative to the same body;
        // expanding that fact into a quadratic conflict clique adds no
        // information. Other source families can still overlap the region
        // or compete for a budget and use the joint search below.
        if (families.size() == 1 && family.rule == "activation_checkpoint") {
            const Checkpoint chosen{0, decision.selected};
            const TrainingTimeline timeline(context, families, results);
            (void)timeline.evaluate({&chosen, 1}, plan.storage);
            plan.storage.priced_regions = 1;
            return;
        }
        if (decision.requested) {
            if (decision.selected)
                offers.push_back({i, decision.selected, 0., {}});
            continue;
        }
        const auto* extension = pressure ? nullptr : preferred_extension(context, family, decision);
        if (extension)
            decision.reason = "paired observations for "
                              + family.choice_ids.front()
                              + " prefer "
                              + extension->name
                              + " after the common prefix";
        const auto& base = decision.variants.front();
        const auto reference = machine::peak(base);
        const bool library = !pressure && decision.variants[decision.selected].prefers_library();
        const bool compare_storage =
            pressure && std::ranges::any_of(decision.variants, [](const auto& v) {
                return v.legal && machine::peak(v);
            });
        for (Index j = 1; j < decision.variants.size(); ++j) {
            const auto& variant = decision.variants[j];
            // The one-call provider is already a complete realization of
            // this cut. Keep it ahead of unpriced generated siblings when
            // the portfolio reconciles overlapping source alternatives.
            if (!variant.legal
                || (extension && &variant != extension)
                || (library && !variant.prefers_library()))
                continue;
            const auto bytes = machine::peak(variant);
            if (compare_storage && !bytes)
                continue;
            const auto& implementation = family.alternatives[j - 1];
            // Removing launches alone cannot price a weight snapshot or
            // a request cache. Keep such state as a calibratable
            // option, including for explicit choices and paired profiles.
            if (pressure
                && !bytes
                && implementation.retention != Retention::None
                && !(variant.measured_us && base.measured_us)) {
                result.reason = implementation.retention == Retention::Request
                                    ? "request-local cache; peak storage unknown"
                                    : "extra persistent weights; peak storage unknown";
                continue;
            }
            // A whole-prefix replay may rebuild as much storage as the
            // original, yet release its entire tape for the next region.
            const bool releases_tape =
                family.rule == "activation_checkpoint"
                && variant.cost.saved_activation_bytes
                && base.cost.saved_activation_bytes
                && *variant.cost.saved_activation_bytes < *base.cost.saved_activation_bytes;
            const bool lower =
                pressure && bytes && (!reference || *bytes < *reference || releases_tape);
            const double gain =
                benefit(decision, implementation, j, target, pressure && bytes.has_value());
            if (!lower && gain <= 0.)
                continue;
            // Quotes describe one visit. A persistent cache buys the
            // saving at every use of its receiver, including nested uses.
            offers.push_back({i, j, gain * result.calls, {}});
            if (decision.selected || (!pressure && !base.score_us))
                result.reason = pressure ? "joint storage and latency choice across source regions"
                                         : "another selected region covers this computation";
        }
        decision.selected = 0;
    }
    const CoverageIndex coverage(families);
    const Exclusions exclusions = semantic_exclusions(context, families, coverage, results, offers);
    conflicts(exclusions, families, offers);
    const Portfolio chosen = portfolio(context, families, coverage, offers, results);
    plan.storage = chosen.storage;
    for (Index index : chosen.members) {
        const Offer& offer = offers[index];
        auto& result = results[offer.family];
        auto& decision = result.decision;
        result.retention = families[offer.family].alternatives[offer.variant - 1].retention;
        const auto& winner = decision.variants[offer.variant];
        if (decision.requested)
            continue;
        if (pressure && machine::peak(winner) && preferred[offer.family] != offer.variant)
            result.reason = "joint storage and latency choice across source regions";
        else
            result.reason = decision.reason.empty() ? winner.reason : decision.reason;
        if (result.reason.empty())
            result.reason =
                winner.score_us ? "lower estimated or measured cost" : "selected by graph coverage";
    }
}

} // namespace proofline::transformation::deploy::detail
