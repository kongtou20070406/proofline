#include "invocation_price.hpp"
#include "train_chain.hpp"

#include <algorithm>
#include <iterator>
#include <tuple>

namespace proofline::transformation::train_memory {
namespace {

using deploy::Analysis;
using deploy::Settings;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Id;
using semantics::Invocation;
using semantics::ValueType;

using Frontier = std::vector<Schedule>;
using Visits = std::span<const Invocation>;

bool
repeated(Visits calls) {
    return calls.size() > 1 || (!calls.empty() && calls.front().count > 1);
}

// Device work favors intervals whose last save precedes a costly launch.
// Keeping the full-replay frontier as well makes fewer-checkpoint options
// available for host-bound execution, calibration and saved recipes.
Frontier
candidates(const Settings& settings, std::vector<Block>& blocks) {
    Frontier plans = plan(blocks);
    const bool stops = std::ranges::any_of(blocks, [](const auto& block) {
        return block.replay_prefix.has_value();
    });
    const bool overhead = settings.checkpoint_us > 0. && plans.front().cost.us > 0.;
    if (!stops && !overhead)
        return plans;
    const auto append = [&](const std::vector<Block>& prices) {
        Frontier next = plan(prices);
        plans.insert(
            plans.end(),
            std::make_move_iterator(next.begin() + 1),
            std::make_move_iterator(next.end())
        );
    };
    if (stops) {
        std::vector<Block> full = blocks;
        for (Block& block : full)
            block.replay_prefix.reset();
        append(full);
        if (!settings.checkpoint_early_stop)
            blocks = std::move(full);
    }
    if (overhead) {
        for (Block& block : blocks) {
            if (!block.replay_prefix)
                block.replay_prefix = block.cost;
            block.replay_prefix->us += settings.checkpoint_us;
        }
        append(blocks);
    }
    std::ranges::sort(plans, {}, &Schedule::segments);
    const auto duplicate = std::ranges::unique(plans, {}, &Schedule::segments);
    plans.erase(duplicate.begin(), duplicate.end());
    for (Schedule& plan : std::span(plans).subspan(1)) {
        const auto peak = plan.cost.peak_bytes;
        plan.cost = with_replay(plans.front().cost, blocks, plan.segments);
        plan.cost.peak_bytes = peak;
        plan.cost.saved_activation_bytes = plan.retained_bytes;
    }
    std::ranges::stable_sort(std::span(plans).subspan(1), {}, [](const Schedule& plan) {
        return std::tuple{-plan.cost.peak_bytes.value_or(0.), plan.cost.us, plan.cost.work};
    });
    return plans;
}

struct Quotes {
    Frontier plans;
    std::optional<Schedule> whole;
};

// In isolation the whole interval rebuilds the ordinary peak. Across
// visits it can free the tape for a different block or the next call.
Quotes
quote(const Settings& settings, std::vector<Block>& blocks) {
    Quotes quotes{candidates(settings, blocks)};
    if (!std::ranges::all_of(blocks, &Block::eligible)
        || std::ranges::any_of(quotes.plans, [](const auto& plan) {
               return plan.retained_bytes == 0.;
           }))
        return quotes;
    auto& whole = quotes.whole.emplace();
    whole.segments.push_back({0, blocks.size()});
    whole.cost = with_replay(quotes.plans.front().cost, blocks, whole.segments);
    whole.cost.saved_activation_bytes = 0.;
    return quotes;
}

// Calls share one set of semantic cuts. Their concrete dimensions and
// visit counts can give the same cut different costs.
struct Site {
    Cut cut;
    Visits calls;
    std::vector<Quotes> prices;
};

std::optional<Cut>
compose(Site site, bool later_tape) {
    if ((later_tape || repeated(site.calls))
        && std::ranges::all_of(site.prices, [](const Quotes& prices) {
               return prices.whole.has_value();
           }))
        for (auto& prices : site.prices)
            prices.plans.push_back(std::move(*prices.whole));

    Cut result = std::move(site.cut);
    const bool heterogeneous = site.prices.size() > 1;
    if (heterogeneous)
        result.visits.resize(site.calls.size());
    const Frontier& schedules = site.prices.front().plans;
    for (std::size_t i = 0; i < schedules.size(); ++i) {
        const Schedule& schedule = schedules[i];
        // A shared Python definition can only install one set of cuts.
        // Price matching intervals across edges, not local frontier ranks.
        machine::InvocationPrice price;
        std::vector<const machine::Cost*> costs;
        for (std::size_t j = 0; j < site.calls.size(); ++j) {
            const Invocation& call = site.calls[j];
            const machine::Cost* cost = &schedule.cost;
            if (heterogeneous) {
                const Frontier& plans = site.prices[j].plans;
                const auto match =
                    i < plans.size() && plans[i].segments == schedule.segments
                        ? plans.begin() + i
                        : std::ranges::find(plans, schedule.segments, &Schedule::segments);
                if (match == plans.end())
                    break;
                cost = &match->cost;
                costs.push_back(cost);
            }
            price.add(*cost, call.count, call.owners);
        }
        if (heterogeneous && costs.size() != site.calls.size())
            continue;
        for (std::size_t j = 0; j < costs.size(); ++j)
            result.visits[j].push_back(*costs[j]);
        const machine::Cost aggregate = price.empty() ? schedule.cost : price.mean();
        result.alternatives.push_back(
            {schedule.segments, aggregate, aggregate.saved_activation_bytes.value_or(0.)}
        );
    }
    if (result.alternatives.size() < 2)
        return {};
    return result;
}

std::vector<Site>
discover(
    const Analysis& ctx,
    const ActivationGraph& graph,
    Visits calls,
    const std::map<Id, ValueType>& actuals
) {
    std::vector<Site> sites;
    std::unordered_set<Id> claimed;
    const auto record = [&](Chain chain) {
        Quotes prices = quote(ctx.settings, chain.blocks);
        if (prices.plans.size() < 2 && !(repeated(calls) && prices.whole))
            return;
        claimed.insert(chain.cut.origins.begin(), chain.cut.origins.end());
        Site& site = sites.emplace_back(std::move(chain.cut), calls, std::vector<Quotes>{});
        site.prices.push_back(std::move(prices));
    };
    Chain stack{Cut{graph.function.symbol}};
    ValueType output;
    const auto flush = [&]() {
        if (!stack.blocks.empty()) {
            record(std::move(stack));
            stack = Chain{Cut{graph.function.symbol}};
        }
    };
    for (const StackUse& use : graph.stacks()) {
        const Stack& flow = use.flow;
        ValueType input;
        if (!stack.cut.stacks.empty() && graph.adjacent(stack.cut.stacks.back(), flow))
            input = output;
        else {
            flush();
            if (const auto it = actuals.find(flow.input); it != actuals.end())
                input = it->second;
            else if (
                const auto fact = graph.facts.facts.find(flow.input);
                fact != graph.facts.facts.end()
            )
                input = fact->second.type;
        }
        auto tape = graph.stack(use, input);
        if (!tape) {
            flush();
            continue;
        }
        stack.cut.origins.push_back(flow.site);
        if (!flow.direct())
            stack.cut.origins.push_back(flow.invoke);
        stack.cut.stacks.push_back(flow);
        stack.cut.stacks.back().depth = tape->blocks.size();
        stack.blocks.insert(
            stack.blocks.end(),
            std::make_move_iterator(tape->blocks.begin()),
            std::make_move_iterator(tape->blocks.end())
        );
        output = std::move(tape->output);
    }
    flush();
    for (Chain& region : graph.regions(claimed, actuals))
        record(std::move(region));
    return sites;
}

std::vector<Site>
sites_for(const Analysis& ctx, const Function& fn, const FunctionFacts& facts) {
    // Independent library roots do not constitute a training step.
    const Visits calls = ctx.linked.roots.size() == 1 ? ctx.invocations(fn.symbol) : Visits{};
    // Two instances can have identical inputs yet different hidden widths,
    // dropout rates and state layouts. Keep one definition; specialize only
    // the receiver lookup and prices on edges that actually differ.
    const bool shared = calls.size() < 2
                        || std::ranges::all_of(
                            calls.subspan(1),
                            [&](const Invocation& call) {
                                return call.edge->bindings == calls.front().edge->bindings
                                       && call.edge->members == calls.front().edge->members;
                            }
                        );
    std::optional<ActivationGraph> common;
    if (shared) {
        common.emplace(ctx, fn, facts, facts);
        if (calls.size() < 2 || std::ranges::all_of(calls.subspan(1), [&](const Invocation& call) {
                return call.edge->inputs == calls.front().edge->inputs;
            }))
            return discover(ctx, *common, calls, {});
    }
    const auto project = [&](const Invocation& call) {
        const auto actuals = semantics::edge_types(facts, *call.edge);
        if (common)
            return discover(ctx, *common, calls, actuals);
        const FunctionFacts receiver{
            .bindings = call.edge->bindings,
            .members = call.edge->members
        };
        return discover(ctx, ActivationGraph(ctx, fn, facts, receiver), calls, actuals);
    };
    std::vector<Site> sites = project(calls.front());
    for (const Invocation& call : calls.subspan(1)) {
        auto peers = project(call);
        std::erase_if(sites, [&](Site& site) {
            const auto match = std::ranges::find_if(peers, [&](const Site& peer) {
                return peer.cut.origins == site.cut.origins
                       && peer.cut.stacks == site.cut.stacks
                       && peer.cut.exits == site.cut.exits;
            });
            if (match == peers.end())
                return true;
            site.prices.push_back(std::move(match->prices.front()));
            return false;
        });
    }
    return sites;
}

bool
requested(const machine::Target& target) {
    for (const auto& [key, name] : target.choices)
        if (key == "activation_checkpoint"
            || key.ends_with(":activation_checkpoint")
            || key.contains(":activation_checkpoint:"))
            return true;
    return false;
}

} // namespace

Plans
plan(const Analysis& ctx) {
    if (!ctx.settings.training && (!ctx.target || !requested(*ctx.target)))
        return {};

    std::vector<Site> sites;
    for (const Function& fn : ctx.linked.program.functions) {
        if (fn.symbol.ends_with(".__init__")
            || (!fn.owner.empty() && !fn.symbol.ends_with(".forward")))
            continue;
        for (Site& site : sites_for(ctx, fn, ctx.facts_for(fn)))
            sites.push_back(std::move(site));
    }
    // A whole replay can serve another live tape, but its own children
    // are part of this tape. Retain their plans: only the eventual backend
    // knows whether it can project the containing interval.
    bool later_tape = false;
    if (ctx.linked.roots.size() == 1 && sites.size() > 1) {
        Coverage coverage(ctx.linked);
        coverage.claim(sites.back().cut);
        later_tape =
            std::ranges::any_of(std::span(sites).first(sites.size() - 1), [&](const Site& site) {
                return !coverage.contains(site.cut);
            });
    }
    Plans result;
    for (Site& site : sites)
        if (auto cut = compose(std::move(site), later_tape))
            result.push_back(std::move(*cut));
    return result;
}

} // namespace proofline::transformation::train_memory
