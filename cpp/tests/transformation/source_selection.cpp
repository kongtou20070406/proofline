#include "../../src/transformation/deployment_selection.hpp"
#include "proofline/transformation/deployment.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace proofline::transformation;
using namespace proofline::semantics;
using namespace proofline::semantics::python;

SourceFile
file(std::size_t id, const std::string& module) {
    SourceFile source;
    source.module = module;
    source.path = module + ".py";
    source.text = "a=0\nb=0\nc=0\nd=0\ne=0\n";
    source.tree.add("Module", {id, 0, source.text.size()});
    return source;
}

machine::Cost
cost(double time, double workspace, double snapshot = 0.) {
    machine::Cost result;
    result.us = time;
    result.peak_bytes = workspace + snapshot;
    result.retained_bytes = snapshot;
    return result;
}

deploy::Family
region(std::size_t id, machine::Cost original, machine::Cost implementation) {
    const SourceSpan span{0, 4 * id + 2, 4 * id + 3};
    return {
        "layer" + std::to_string(id),
        "model.run",
        span,
        {{"derived", {{span, "1"}}, {}, 1., implementation}},
        original
    };
}

struct Project {
    const std::array<SourceFile, 2> files{file(0, "model"), file(1, "weights")};
    const Index index = index_project(files);
    Program program;
    Linkage linked;
    tensor_ir::Module module;
    rewrites::RewritePolicy policy;
    deploy::Settings settings;

    deploy::Plan
    apply(deploy::Families choices, const machine::Target& target = {}) const {
        const deploy::Context
            context(files, index, program, linked, module, policy, settings, &target);
        return deploy::select(context, std::move(choices));
    }

    deploy::Plan
    schedule(deploy::Families families, const machine::Target& target = {}) const {
        const deploy::Analysis context(program, linked, module, policy, settings, &target);
        deploy::Plan result;
        deploy::detail::schedule(context, families, result);
        return result;
    }
};

void
bundles(const Project& project) {
    // The pair of disjoint edits collectively saves 7 us. Picking it
    // greedily would preclude two independent improvements worth 8 us.
    auto pair = region(0, cost(10, 32), cost(3, 8));
    pair.alternatives.front().edits.push_back({{1, 2, 3}, "2"});
    auto left = region(0, cost(10, 32), cost(6, 16));
    left.rule = "left";
    left.alternatives.front().edits.front().replacement = "3";
    auto right = region(0, cost(10, 32), cost(6, 16));
    right.rule = "right";
    right.anchor.file = 1;
    right.alternatives.front().edits = {{{1, 2, 3}, "4"}};
    const auto middle = region(1, cost(10, 32), cost(9, 8));
    const deploy::Families graph{pair, left, right, middle};
    const auto result = project.apply(graph);
    assert(result.changes.size() == 3 && result.revisions.size() == 2);
    assert(result.revisions.front().text.starts_with("a=3\nb=1\n"));
    assert(result.revisions.back().text.starts_with("a=4\n"));
    machine::Target target;
    target.choices["layer0"] = "derived";
    const auto pinned = project.apply(graph, target);
    assert(pinned.revisions.front().text.starts_with("a=1\nb=1\n"));
    assert(pinned.revisions.back().text.starts_with("a=2\n"));
    target.choices["right"] = "derived";
    try {
        (void)project.apply(graph, target);
        assert(false);
    } catch (const std::invalid_argument& error) {
        assert(std::string_view(error.what()).contains("Incompatible source choices"));
    }
}

void
same_producer(const Project& project) {
    // Both rewrites emit the same output. In a pure time query the
    // slower streaming implementation is pruned before building edges.
    auto fusion = region(0, cost(10, 48), cost(4, 16, 8));
    auto stream = region(0, cost(10, 72), cost(15, 8));
    stream.rule = "stream";
    stream.alternatives.front().edits.front().replacement = "2";
    const deploy::Families graph{fusion, stream};
    const auto fast = project.apply(graph);
    machine::Target roomy;
    roomy.memory_budget = 256.;
    const auto budgeted = project.apply(graph, roomy);
    assert(fast.revisions.front().text == budgeted.revisions.front().text);
    assert(fast.storage.peak_bytes() == 24.);
    assert(fast.storage.peak_bytes() == budgeted.storage.peak_bytes());
    assert(fast.storage.priced_regions == 1);
    roomy.memory_budget = 8.;
    const auto small = project.apply(graph, roomy);
    assert(small.storage.peak_bytes() == 8.);
    assert(small.revisions.front().text.starts_with("a=2\n"));
}

void
semantic_coverage(const Project& project) {
    // The same instructions become one expression or several statements
    // depending on where the Python author names intermediate results.
    auto fused = region(0, cost(10, 48), cost(4, 16, 8));
    fused.origins = {31, 29, 30, 29};
    auto named = region(1, cost(10, 72), cost(15, 8));
    named.origins = {30, 29};
    auto same = region(2, cost(10, 64), cost(11, 12));
    same.origins = {29, 30, 31};
    const auto fast = project.apply({fused, named, same});
    assert(fast.changes.size() == 1 && fast.storage.priced_regions == 1);
    assert(fast.storage.peak_bytes() == 24.);
    assert(fast.decisions.front().origins == fused.origins);

    // Two slots in one module expression share their source coordinates.
    // Covering one cannot erase the other one's original workspace.
    auto second = region(0, cost(10, 72), cost(15, 8));
    second.origins = {32, 33};
    second.alternatives.front().edits.front().replacement = "2";
    const deploy::Families slots{fused, second};
    const auto first_only = project.apply(slots);
    assert(first_only.decisions.size() == 2 && first_only.storage.priced_regions == 2);
    assert(first_only.storage.peak_bytes() == 80.);
    machine::Target target;
    target.memory_budget = 48;
    const auto second_only = project.apply(slots, target);
    assert(second_only.storage.peak_bytes() == 48.);
    assert(second_only.decisions[0].decision.selected == 0);
    assert(second_only.decisions[1].decision.selected == 1);

    // Sharing a member, or reusing the same IDs in another function,
    // establishes neither equivalence nor full coverage.
    second.origins = {28, 29, 31};
    assert(project.apply({fused, second}).storage.peak_bytes() == 80.);
    second.origins = fused.origins;
    second.symbol = "model.other";
    assert(project.apply({fused, second}).storage.peak_bytes() == 80.);

    // Two source realizations of one physical choice still compete,
    // even when one edits a named assignment and the other its use.
    fused.choice_ids = same.choice_ids = {"model.run:physical:31"};
    same.alternatives.front().cost = cost(2, 12);
    const auto physical = project.schedule({fused, same});
    assert(physical.decisions[0].decision.selected == 0);
    assert(physical.decisions[1].decision.selected == 1);
    assert(physical.storage.peak_bytes() == 12.);
}

void
library_coverage(const Project& project) {
    // Neither offer emits a kernel. The nested reassociation saves
    // arithmetic, but the cached operation also removes both its products.
    deploy::Family whole = region(0, {}, {});
    whole.origins = {2, 4, 5, 6, 8};
    whole.alternatives.front().library_call = true;
    whole.alternatives.front().gain = 4;
    deploy::Family inner = region(1, {}, {});
    inner.origins = {6, 4};
    inner.alternatives.front().gain = 9;
    deploy::Family elsewhere = inner;
    elsewhere.symbol = "model.other";
    elsewhere.anchor = {0, 10, 11};
    elsewhere.alternatives.front().edits.front().span = elsewhere.anchor;
    const deploy::Families graph{inner, whole, elsewhere};
    const deploy::Plan selected = project.schedule(graph);
    assert(!selected.decisions[0].decision.selected);
    assert(selected.decisions[1].decision.selected);
    assert(selected.decisions[2].decision.selected);

    machine::Target pinned;
    pinned.choices["model.run:layer1"] = "derived";
    const deploy::Plan requested = project.schedule(graph, pinned);
    assert(requested.decisions[0].decision.selected);
    assert(!requested.decisions[1].decision.selected);
    assert(requested.decisions[2].decision.selected);
}

void
unpriced_coverage(const Project& project) {
    auto structural = region(0, {}, {});
    structural.origins = {7, 8};
    structural.original.reset();
    structural.alternatives.front().cost.reset();
    auto compact = region(0, cost(10, 72), cost(15, 8));
    compact.rule = "compact";
    compact.origins = {7};
    compact.alternatives.front().edits.front().replacement = "2";
    const deploy::Families graph{structural, compact};
    // The unpriced fusion replaces the original. It is not a measured
    // zero-byte implementation eligible to displace a fitting plan.
    const auto fast = project.apply(graph);
    assert(fast.decisions[0].decision.selected == 1);
    assert(fast.storage.priced_regions == 0 && fast.storage.unpriced_regions == 1);
    machine::Target target;
    target.memory_budget = 8;
    const auto small = project.apply(graph, target);
    assert(small.decisions[1].decision.selected == 1);
    assert(small.storage.peak_bytes() == 8.);
}

void
slot_ranges(const Project& project) {
    // Slot plans defer replacing the common Python call until its selected
    // ranges are known, so their tentative edits can be byte-for-byte equal.
    const auto slot = [](std::size_t begin, double saving) {
        deploy::Family choice = region(0, cost(20, 32), cost(20 - saving, 4));
        choice.alternatives.front().slots = deploy::SlotRange{7, begin, begin + 2};
        const Id first = static_cast<Id>(100 + begin);
        choice.origins = {first, first + 1};
        return choice;
    };
    const deploy::Family a = slot(0, 6);
    const deploy::Family b = slot(2, 5);
    const deploy::Family overlap = slot(1, 10);
    deploy::Family duplicate = slot(0, 4);
    duplicate.rule = "same_slots";
    deploy::Family whole = region(0, cost(20, 16), cost(11, 0));
    whole.origins = {100, 101, 102, 103};
    const auto result = project.schedule({a, b, overlap, duplicate, whole}).decisions;
    assert(result.size() == 5);
    assert(result[0].decision.selected == 1 && result[1].decision.selected == 1);
    for (std::size_t i = 2; i < result.size(); ++i)
        assert(result[i].decision.selected == 0);

    // An old pin targets the entire source site. A qualified choice can
    // override one occurrence while all other slots retain the old pin.
    const auto sites = project.schedule({a, b}).decisions;
    assert(sites.size() == 2 && sites[0].decision.site != sites[1].decision.site);
    machine::Target target;
    target.choices["model.run:layer0:2"] = "original";
    const auto original = project.schedule({a, b}, target).decisions;
    assert(original[0].decision.selected == 0 && original[1].decision.selected == 0);
    target.choices[sites[0].decision.site] = "derived";
    const auto pinned = project.schedule({a, b}, target).decisions;
    assert(pinned[0].decision.selected == 1 && pinned[1].decision.selected == 0);

    // An SDK caller can supply a container contract without an SSA image.
    // Even when the slower site's offer is pruned its workspace survives.
    deploy::Family first = slot(0, 4);
    deploy::Family second = slot(2, -1);
    first.origins.clear();
    second.origins.clear();
    const auto unbound = project.schedule({first, second});
    assert(unbound.storage.priced_regions == 2 && unbound.storage.peak_bytes() == 32.);

    // A long path of overlapping pairs has a linear-size solution,
    // even though all candidates are inside one Python expression.
    constexpr std::size_t n = 2048;
    deploy::Families pairs;
    for (std::size_t i = 1; i < n; ++i)
        pairs.push_back(slot(i - 1, 1));
    for (const int mode : {0, 1, 2}) {
        machine::Target policy;
        if (mode)
            policy.memory_budget = 32.;
        if (mode == 2) {
            // A partially priced project retains the same interval
            // structure even if the final pair is the only concrete one.
            for (std::size_t i = 0; i + 1 < pairs.size(); ++i) {
                pairs[i].original.reset();
                pairs[i].alternatives.front().cost.reset();
            }
        }
        const auto selected = project.schedule(pairs, policy).decisions;
        assert(selected.size() == n - 1);
        for (std::size_t i = 0; i < selected.size(); ++i)
            assert(selected[i].decision.selected == (i % 2 == 0));
    }
}

void
interval_budgets(const Project& project) {
    // Enumerate all plans of a short sequence with nested and crossing
    // windows. An independent snapshot competes for the same capacity.
    constexpr std::size_t n = 8;
    std::mt19937 rng(4381);
    for (int trial = 0; trial < 96; ++trial) {
        std::array<unsigned, n> windows{};
        deploy::Families regions;
        for (std::size_t i = 0; i < n - 1; ++i) {
            const std::size_t length = 1 + rng() % 4;
            windows[i] = ((1u << length) - 1) << i;
            const double before = rng() % 80;
            const double after = rng() % 80;
            const double latency = 1 + rng() % (after < before ? 17 : 9);
            auto cut = region(0, cost(10, before), cost(latency, after));
            if (trial % 4 == 0 && i % 3 == 0)
                cut.original->peak_bytes.reset();
            cut.alternatives.front().slots = deploy::SlotRange{4, i, i + length};
            for (std::size_t j = i; j < i + length; ++j)
                cut.origins.push_back(static_cast<Id>(j + 100));
            regions.push_back(std::move(cut));
        }
        windows.back() = 1u << 12;
        regions.push_back(region(1, cost(10, 4), cost(1, 0, rng() % 30)));
        machine::Target target;
        target.memory_budget = rng() % 100;
        if (trial % 3 == 0)
            target.objective = machine::Objective::Memory;
        const auto plan = project.schedule(regions, target);
        unsigned selected = 0;
        for (std::size_t i = 0; i < n; ++i)
            selected |= static_cast<unsigned>(plan.decisions[i].decision.selected) << i;
        using Rank = std::tuple<unsigned, double, double, double>;
        const auto rank = [&](unsigned mask) -> std::optional<Rank> {
            unsigned occupied = 0, missing = 0;
            double gain = 0., workspace = 0., retained = 0.;
            for (std::size_t i = 0; i < n; ++i) {
                if (mask & (1u << i)) {
                    if (occupied & windows[i])
                        return {};
                    occupied |= windows[i];
                    const machine::Cost& chosen = *regions[i].alternatives.front().cost;
                    retained += chosen.retained_bytes;
                    workspace = std::max(workspace, *chosen.peak_bytes - chosen.retained_bytes);
                    gain += regions[i].original->us - chosen.us;
                } else {
                    bool live = true;
                    for (std::size_t j = 0; j < n; ++j)
                        if ((mask & (1u << j)) && (windows[i] & windows[j]) == windows[i])
                            live = false;
                    if (live) {
                        const std::optional<double> peak = regions[i].original->peak_bytes;
                        if (peak)
                            workspace = std::max(workspace, *peak);
                        else
                            ++missing;
                    }
                }
            }
            const double peak = workspace + retained;
            const double pressure = target.objective == machine::Objective::Memory
                                        ? peak
                                        : std::max(0., peak - *target.memory_budget);
            return Rank{missing, pressure, -gain, peak};
        };
        const std::optional<Rank> actual = rank(selected);
        assert(actual && std::get<3>(*actual) == plan.storage.peak_bytes());
        assert(std::get<0>(*actual) == plan.storage.unpriced_regions);
        for (unsigned mask = 0; mask < (1u << n); ++mask)
            if (const auto candidate = rank(mask))
                assert(*actual <= *candidate);
    }
}

void
budget(const Project& project) {
    // Prepared snapshots and a training tape have distinct lifetimes:
    // a prefix's tape remains live while its suffix replays, not vice versa.
    auto a = cost(2, 15, 2);
    auto b = cost(4, 20, 3);
    a.saved_activation_bytes = 12.;
    b.saved_activation_bytes = 7.;
    assert(machine::sequence(a, b).peak_bytes == 37.);
    assert(machine::sequence(b, a).peak_bytes == 27.);
    assert(machine::sequence(a, b).saved_activation_bytes == 19.);
    // A faster cache needs 12 bytes for *every* call. It becomes usable at
    // 22 bytes only if we also choose a slower, smaller workspace upstream.
    const auto up = region(0, cost(10, 20), cost(14, 10));
    const auto down = region(1, cost(10, 0), cost(1, 0, 12));
    const deploy::Families stack{up, down};
    machine::Target target;
    auto run = [&](double budget) {
        target.memory_budget = budget;
        return project.apply(stack, target);
    };
    assert(project.apply(stack).storage.peak_bytes() == 32);
    assert(run(21).changes.empty());
    const auto joint = run(22);
    assert(joint.changes.size() == 2);
    assert(joint.storage.peak_bytes() == 22 && joint.storage.retained_bytes == 12);
    assert(run(32).changes.size() == 1);
    const auto smallest = run(9);
    assert(smallest.storage.peak_bytes() == 10);
    assert(smallest.decisions[0].decision.selected == 1);
    target.objective = machine::Objective::Memory;
    assert(run(64).storage.peak_bytes() == 10);
    target.choices["layer1"] = "derived";
    assert(run(10).storage.peak_bytes() == 22);
    target.choices.clear();
    target.peak_measurements["layer0"] = {{"original", 2.}, {"derived", 4.}};
    assert(run(64).changes.empty());

    // Measurements alone suffice for a physical choice at an untyped site.
    auto untyped = up;
    untyped.original.reset();
    untyped.alternatives[0].cost.reset();
    target.measurements["layer0"] = {{"original", 100.}, {"derived", 2.}};
    assert(project.apply({untyped}, target).changes.empty());
    target.peak_measurements["model.run:layer0"] = {{"original", 8.}, {"derived", 0.}};
    assert(project.apply({untyped}, target).changes.size() == 1);
    target.peak_measurements.clear();
    target.peak_measurements["layer0"] = {{"derived", 64.}};
    assert(project.apply({untyped}, target).storage.peak_bytes() == 64.);
}

void
replay(const Project& project) {
    // Independent enumeration of complete deployments, including plans
    // that install no snapshots. Local feasibility alone is insufficient.
    std::mt19937 rng(62741);
    for (int example = 0; example < 200; ++example) {
        deploy::Families stack;
        for (std::size_t i = 0; i < 5; ++i) {
            auto f = region(i, cost(10, rng() % 100), cost(1 + rng() % 18, rng() % 80, rng() % 15));
            f.alternatives.push_back(
                {"replay", {{f.anchor, "2"}}, {}, 1., cost(1 + rng() % 18, rng() % 20, rng() % 15)}
            );
            stack.push_back(std::move(f));
        }
        machine::Target target;
        const double budget = rng() % 120;
        target.memory_budget = budget;
        if (example % 4 == 0)
            target.objective = machine::Objective::Memory;
        const auto rank = [&](const auto& selected) {
            double us = 0., snapshots = 0., work = 0.;
            for (std::size_t i = 0; i < stack.size(); ++i) {
                const auto& f = stack[i];
                const std::size_t id = selected(i);
                const auto& value = id ? *f.alternatives[id - 1].cost : *f.original;
                us += value.us;
                snapshots += value.retained_bytes;
                work = std::max(work, *value.peak_bytes - value.retained_bytes);
            }
            const double peak = snapshots + work;
            const double pressure =
                target.objective == machine::Objective::Memory ? peak : std::max(0., peak - budget);
            return std::tuple{pressure, us, peak};
        };
        const auto result = project.apply(stack, target);
        const auto actual =
            rank([&](std::size_t i) { return result.decisions[i].decision.selected; });
        assert(result.storage.peak_bytes() == std::get<2>(actual));
        for (std::size_t n = 0; n < 243; ++n) {
            const auto candidate = rank([&](std::size_t i) {
                constexpr std::array<std::size_t, 5> weights{1, 3, 9, 27, 81};
                return (n / weights[i]) % 3;
            });
            assert(actual <= candidate);
        }
    }
}

void
training_frontiers(const Project& project) {
    // Visit the regions in a different order than the source solver.
    // A lower peak with a larger saved tape need not dominate a prefix;
    // a later operation can bring the earlier saves onto the critical path.
    constexpr std::array<std::size_t, 5> order{3, 0, 4, 1, 2};
    std::mt19937 rng(91452);
    for (std::size_t trial = 0; trial < 240; ++trial) {
        deploy::Families regions;
        const auto memory = [&](double time, double peak) {
            machine::Cost result = cost(time, peak);
            result.saved_activation_bytes = double(rng() % (1 + static_cast<unsigned int>(peak)));
            return result;
        };
        for (std::size_t i = 0; i < order.size(); ++i) {
            auto f = region(i, memory(10, 20 + rng() % 80), memory(13, 5 + rng() % 60));
            f.rule = "activation_checkpoint";
            f.origins = {static_cast<Id>(std::ranges::find(order, i) - order.begin())};
            auto whole = cost(14 + rng() % 10, *f.original->peak_bytes);
            whole.saved_activation_bytes = 0.;
            f.alternatives.push_back({"whole", {{f.anchor, "2"}}, {}, 0., whole});
            regions.push_back(std::move(f));
        }
        machine::Target target;
        const double budget = rng() % 240;
        target.memory_budget = budget;
        if (trial % 3 == 0)
            target.objective = machine::Objective::Memory;
        const auto rank = [&](const auto& selected) {
            double us = 0., saved = 0., peak = 0.;
            for (std::size_t i : order) {
                const auto& f = regions[i];
                const auto id = selected(i);
                const auto& c = id ? *f.alternatives[id - 1].cost : *f.original;
                us += c.us;
                peak = std::max(peak, saved + *c.peak_bytes);
                saved += *c.saved_activation_bytes;
            }
            const double pressure =
                target.objective == machine::Objective::Memory ? peak : std::max(0., peak - budget);
            return std::tuple{pressure, us, peak};
        };
        const auto result = project.apply(regions, target);
        const auto actual =
            rank([&](std::size_t i) { return result.decisions[i].decision.selected; });
        assert(result.storage.peak_bytes() == std::get<2>(actual));
        assert(result.storage.checkpoint_peak_bytes == std::get<2>(actual));
        for (std::size_t n = 0; n < 243; ++n) {
            const auto candidate = rank([&](std::size_t i) {
                constexpr std::array<std::size_t, 5> weights{1, 3, 9, 27, 81};
                return (n / weights[i]) % 3;
            });
            assert(actual <= candidate);
        }
    }
}

void
absorbed_helpers() {
    Project project;
    auto& link = project.linked;
    link.roots = {"model.run"};
    for (const char* symbol : {"weights.leaf", "model.helper", "model.run"}) {
        link.program.functions.emplace_back(symbol);
        link.functions.emplace_back(symbol);
    }
    link.calls = {
        {"model.run", 1, "model.helper"},
        {"model.helper", 1, "weights.leaf"},
        {"weights.leaf", 1, "model.helper", {}, {}, true}
    };
    auto outer = region(0, cost(10, 4), cost(1, 2));
    outer.alternatives.front().absorbed_calls = {1};
    auto helper = region(1, cost(10, 64), cost(1, 16));
    helper.symbol = "model.helper";
    auto leaf = region(2, cost(10, 256), cost(1, 24, 8));
    leaf.symbol = "weights.leaf";
    leaf.alternatives.front().helpers = {{1, "kernel", "launch = 1", "gpu.py"}};
    const deploy::Families graph{outer, helper, leaf};
    const auto fused = project.apply(graph);
    assert(fused.revisions.size() == 1 && fused.changes.size() == 1);
    assert(fused.storage.peak_bytes() == 2 && fused.storage.priced_regions == 1);
    assert(fused.retained_state().model_bytes == 0.);
    for (const auto i : {1, 2}) {
        const auto& site = fused.decisions[i];
        assert(!site.calls && !site.decision.selected && !site.decision.requested);
    }

    // A second use revives the complete chain, including the sidecar.
    // The local term ID in helper is unrelated to the absorbed ID in run.
    link.calls.push_back({"model.run", 2, "model.helper"});
    const auto shared = project.apply(graph);
    assert(shared.revisions.size() == 2 && shared.revisions.back().sidecar == "gpu.py");
    assert(shared.storage.peak_bytes() == 32 && shared.storage.priced_regions == 3);
    assert(shared.retained_state().model_bytes == 8.);
    assert(shared.decisions[1].calls == 1 && shared.decisions[2].calls == 1);
    machine::Target pinned;
    pinned.choices["model.run:layer0"] = "original";
    const auto ordinary = project.apply(graph, pinned);
    assert(ordinary.decisions[1].calls == 2 && ordinary.decisions[2].calls == 2);
}

void
repeated_windows() {
    // A sliding fusion opportunity over adjacent lines forms a long path
    // rather than a clique. Preserve the earlier finishing solution on ties.
    constexpr std::size_t n = 2048;
    std::array<SourceFile, 1> files;
    auto& file = files.front();
    file.path = "long.py";
    file.module = "long";
    deploy::Families regions;
    for (std::size_t i = 0; i < n; ++i) {
        file.text += "x=f(x)\n";
        if (!i)
            continue;
        const SourceSpan span{0, (i - 1) * 7, (i + 1) * 7};
        regions.push_back({"pair", "run", span, {{"merged", {{span, "x=g(x)\n"}}}}});
    }
    file.tree.add("Module", {0, 0, file.text.size()});
    const Index index = index_project(files);
    const Program source;
    const Linkage graph;
    const tensor_ir::Module module;
    const rewrites::RewritePolicy policy;
    const deploy::Settings settings;
    const deploy::Context context(files, index, source, graph, module, policy, settings);
    const auto plan = deploy::select(context, std::move(regions));
    assert(plan.changes.size() == n / 2);
    assert(plan.revisions.front().text.size() == n * 7 / 2);
    assert(plan.revisions.front().text.find('f') == std::string::npos);
}

} // namespace

int
main() {
    const Project project;
    bundles(project);
    same_producer(project);
    semantic_coverage(project);
    library_coverage(project);
    unpriced_coverage(project);
    slot_ranges(project);
    interval_budgets(project);
    budget(project);
    replay(project);
    training_frontiers(project);
    absorbed_helpers();
    repeated_windows();
}
