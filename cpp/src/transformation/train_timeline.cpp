#include "train_timeline.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>

namespace proofline::transformation::deploy::detail {
namespace {

using Index = std::size_t;
constexpr Index absent = std::numeric_limits<Index>::max();

struct Footprint {
    double saved{}, peak{};
    bool complete{true};

    void
    append(const Footprint& next, Index repeats) {
        // The last visit sees every earlier visit's tape. Repeating a
        // ModuleList or a shared wrapper takes constant time per edge.
        peak = std::max(peak, saved + (repeats - 1) * next.saved + next.peak);
        saved += repeats * next.saved;
        complete &= next.complete;
    }
};

Footprint
visit(const Selection& site, Index index, const ActivationUse* use, bool linked) {
    if (index == absent)
        return {0., 0., false};
    const machine::Variant& option = site.decision.variants[index];
    if (use && !option.measured_peak_bytes) {
        const auto& cost = use->costs.at(index);
        return {cost.saved_activation_bytes.value_or(0.), cost.peak_bytes.value_or(0.)};
    }
    // A site quotes the aggregate of its own invocations. Recover the
    // per-visit workspace when the caller can interleave other regions.
    const double peak =
        std::max(0., machine::peak(option).value_or(0.) - option.cost.retained_bytes);
    const double saved = std::min(peak, option.cost.saved_activation_bytes.value_or(0.));
    const double per_visit = linked ? saved / site.calls : saved;
    return {per_visit, peak - saved + per_visit};
}

Index
visits(const Analysis& context, std::string_view symbol) {
    Index total = 0;
    for (const Invocation& call : context.invocations(symbol))
        total += std::min(call.count, absent - total);
    return std::max(Index{1}, total);
}

} // namespace

TrainingTimeline::TrainingTimeline(
    const Analysis& context,
    const Families& families,
    const std::vector<Selection>& choices
)
    : choices_(choices),
      linked_(context.linked.roots.size() == 1) {
    struct Event {
        Id origin;
        Step step;
        std::size_t ordinal{};
    };

    using Events = std::vector<Event>;
    std::unordered_map<std::string_view, Events> phases;
    for (Index i = 0; i < families.size(); ++i) {
        const auto& family = families[i];
        if (family.rule == "activation_checkpoint") {
            const Id origin = family.origins.empty() ? static_cast<Id>(i) : family.origins.front();
            phases[family.symbol].push_back({origin, {i, 1, true}});
        }
    }
    if (phases.empty())
        return;

    // Locations and numeric IDs can both be out of execution order in
    // a linked image. Call edges and local cuts share the original terms.
    const auto order = [&](std::string_view symbol, Events& events) {
        if (events.size() < 2)
            return;
        std::unordered_map<Id, Id> positions;
        if (const auto* body = context.function(symbol)) {
            positions.reserve(body->terms.size());
            for (const auto& term : body->terms)
                positions.emplace(term.id, static_cast<Id>(positions.size()));
        }
        std::ranges::stable_sort(events, {}, [&](const Event& e) {
            const auto found = positions.find(e.origin);
            return std::pair{found == positions.end() ? e.origin : found->second, e.ordinal};
        });
    };
    const auto publish = [&](const Events& events, bool root) {
        std::vector<Step>& steps = sequences_.emplace_back(std::vector<Step>{}, root).steps;
        steps.reserve(events.size());
        for (const Event& event : events)
            steps.push_back(event.step);
        return sequences_.size() - 1;
    };
    if (!linked_) {
        // A library query lists independent entry points, not a series
        // of calls in one autograd step.
        for (auto& [symbol, events] : phases) {
            order(symbol, events);
            publish(events, true);
        }
        return;
    }
    // The linker emits callees before callers. A caller references the
    // finished summary by index. Only differing edge prices need a
    // separate storage expression; ordinary repeated edges reuse it.
    for (const auto& fn : context.linked.program.functions) {
        const auto where = phases.find(fn.symbol);
        if (where == phases.end())
            continue;
        Events& events = where->second;
        order(fn.symbol, events);
        if (fn.symbol == context.linked.roots.front()) {
            publish(events, true);
            continue;
        }
        const bool varying = std::ranges::any_of(events, [&](const Event& e) {
            return e.step.local && !families[e.step.index].activation_uses.empty();
        });
        Index sequence = absent;
        for (const Invocation& call : context.invocations(fn.symbol)) {
            const auto* edge = call.edge;
            if (varying) {
                for (auto& e : events) {
                    if (!e.step.local)
                        continue;
                    const auto& uses = families[e.step.index].activation_uses;
                    const auto it = std::ranges::find(uses, edge, &ActivationUse::edge);
                    e.step.use = it == uses.end() ? nullptr : &*it;
                }
            }
            if (varying || sequence == absent)
                sequence = publish(events, false);
            const Index repeats = std::max(Index{1}, call.count / visits(context, edge->caller));
            phases[edge->caller].push_back(
                {edge->source_site(), {sequence, repeats, false}, edge->ordinal.value_or(0)}
            );
        }
    }
}

std::vector<TapeRun>
TrainingTimeline::evaluate(std::span<const Checkpoint> plan, Storage& storage) const {
    if (plan.empty())
        return {};
    std::vector<Index> selected(choices_.size(), absent);
    for (auto [family, variant] : plan)
        selected[family] = variant;
    std::vector<Footprint> summaries;
    summaries.reserve(sequences_.size());
    std::vector<TapeRun> runs;
    Index position = 0;
    double peak = 0., saved = 0.;
    for (const Sequence& sequence : sequences_) {
        Footprint aggregate, closed;
        Index begin = position;
        const auto finish = [&]() {
            if (begin < position)
                runs.push_back({begin, position, closed.saved, closed.peak});
        };
        // Closed neighbors can be replaced by one pair. At a hole in a
        // partial solution retain both flanks: an inserted region may
        // change which flank determines the eventual high-water mark.
        for (const Step& step : sequence.steps) {
            const Footprint next =
                step.local ? visit(choices_[step.index], selected[step.index], step.use, linked_)
                           : summaries[step.index];
            aggregate.append(next, step.repeats);
            if (next.complete)
                closed.append(next, step.repeats);
            else {
                finish();
                begin = position + 1;
                closed = {};
            }
            ++position;
        }
        if (!aggregate.complete || sequence.root)
            finish();
        if (sequence.root) {
            peak = std::max(peak, aggregate.peak);
            saved = std::max(saved, aggregate.saved);
        }
        summaries.push_back(aggregate);
    }
    storage.checkpoint_saved_bytes = saved;
    storage.checkpoint_peak_bytes = peak;
    storage.workspace_bytes = std::max(storage.workspace_bytes, peak);
    return runs;
}

} // namespace proofline::transformation::deploy::detail
