#include "deployment_selection.hpp"
#include "deployment_portfolio.hpp"
#include "deployment_profile.hpp"
#include "train_timeline.hpp"

#include <algorithm>
#include <limits>
#include <tuple>

namespace proofline::transformation::deploy::detail {
namespace {

// Backends may supply alternatives for a semantic region independently.
// In particular a named PyTorch op and a bound GPU launch are choices at
// the same cut, rather than two edits one must apply in pass order.
void
coalesce(Families& families) {
    using Key = std::tuple<std::string, std::string, Index, Index, Index>;
    std::map<Key, Index> positions;
    Families result;
    for (Family& family : families) {
        const SourceSpan span = family.anchor;
        const auto [it, fresh] = positions.try_emplace(
            Key{family.symbol, family.rule, span.file, span.begin, span.end},
            result.size()
        );
        if (fresh) {
            result.push_back(std::move(family));
            continue;
        }
        Family& group = result[it->second];
        if (!group.original)
            group.original = family.original;
        if (group.origins.empty())
            group.origins = std::move(family.origins);
        for (auto& alternative : family.alternatives)
            group.alternatives.push_back(std::move(alternative));
    }
    families = std::move(result);
}

machine::Decision
price(const Context& context, const Family& family) {
    std::vector<machine::Variant> variants;
    variants.emplace_back("original", family.original.value_or(machine::Cost{}));
    const machine::Target fallback;
    const machine::Target& target = context.target ? *context.target : fallback;
    const SourceProfile profile(target, family);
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
        variants.back().modeled = choice.cost.has_value() && !choice.time_unknown;
    }
    profile.observe(variants);
    return machine::choose(target, profile.site(), std::move(variants), requested);
}

// Insertions at an interval boundary precede/follow the replacement.
// Two insertions at the same point require a single agreed spelling.
bool
overlap(const TextEdit& a, const TextEdit& b) {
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

void
conflicts(const Families& families, std::vector<Offer>& offers) {
    // Use pointers while sorting: the original edit vectors remain
    // immutable through selection, including very large kernel bodies.
    std::vector<std::pair<Index, const TextEdit*>> ordered;
    for (Index i = 0; i < offers.size(); ++i) {
        Offer& offer = offers[i];
        for (Index j = i; j > 0 && offers[j - 1].family == offer.family; --j)
            connect(offers, i, j - 1);
        const auto& choice = families[offer.family].alternatives[offer.variant - 1];
        const auto anchor = families[offer.family].anchor;
        offer.interval = choice.edits.size() == 1
                         && choice.edits.front().span == anchor
                         && anchor.begin < anchor.end;
        for (const auto& edit : choice.edits)
            ordered.emplace_back(i, &edit);
    }
    std::ranges::sort(ordered, {}, [](const auto& pair) {
        const SourceSpan s = pair.second->span;
        return std::tuple{s.file, s.begin, s.end, pair.first};
    });
    std::vector<std::pair<Index, const TextEdit*>> active;
    for (auto [owner, edit] : ordered) {
        const auto s = edit->span;
        std::erase_if(active, [&](const auto& item) {
            const auto prior = item.second->span;
            return prior.file != s.file
                   || prior.end < s.begin
                   || (prior.end == s.begin && prior.begin != prior.end);
        });
        for (auto [other, previous] : active) {
            if (overlap(*previous, *edit))
                connect(offers, owner, other);
            else if (previous->span == edit->span && offers[other].family != offers[owner].family)
                // Two unrelated bundles can share an identical edit. This
                // component is not an interval-exclusion problem.
                offers[other].interval = offers[owner].interval = false;
        }
        active.emplace_back(owner, edit);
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
        const double min_gain =
            target ? std::max(
                         target->minimum_gain,
                         target->uncertainty_z > 0. ? variant.effective_min_gain.value_or(0.) : 0.
                     )
                   : 0.;
        if (target
            && !base.measured_us
            && saving > 0.
            && saving < min_gain * *base.score_us)
            return 0.;
        return saving / unit;
    }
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
schedule(const Context& context, Families& families, Plan& plan) {
    coalesce(families);
    const auto* target = context.target;
    const bool pressure =
        target && (target->objective == machine::Objective::Memory || target->memory_budget);
    std::vector<Offer> offers;
    auto& results = plan.decisions;
    results.reserve(families.size());
    Indices preferred;
    for (Index i = 0; i < families.size(); ++i) {
        const Family& family = families[i];
        auto& result = results.emplace_back(
            family.rule,
            family.symbol,
            family.anchor,
            family.origins,
            price(context, family),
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
        const auto& base = decision.variants.front();
        const auto reference = machine::peak(base);
        const bool compare_storage =
            pressure && std::ranges::any_of(decision.variants, [](const auto& v) {
                return v.legal && machine::peak(v);
            });
        for (Index j = 1; j < decision.variants.size(); ++j) {
            const auto& variant = decision.variants[j];
            if (!variant.legal)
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
    conflicts(families, offers);
    const Portfolio chosen = portfolio(context, families, offers, results);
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
