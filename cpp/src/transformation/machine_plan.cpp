#include "proofline/transformation/machine_plan.hpp"

#include "proofline/resources/architecture.hpp"
#include "proofline/resources/catalog.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::machine {
namespace {

bool
valid(double value) {
    return value >= 0. && std::isfinite(value);
}

} // namespace

Target
from_profile(const resources::ResourceProfile& profile, std::string_view dtype, bool eager) {
    const auto& device = profile.device();
    const auto arch = resources::builtin_architecture(profile);
    const std::string format(semantics::element_name(dtype.empty() ? "fp32" : dtype));
    const auto& aliases = resources::builtin_formats().aliases;
    const auto alias = aliases.find(format);
    const auto& canonical = alias == aliases.end() ? format : alias->second;
    Target target;
    target.peak_flops = profile.peak_flops(format);
    target.bandwidth = profile.bandwidth();
    target.launch_us = (eager ? profile.eager_seconds() : profile.graph_seconds()) * 1e6;
    target.cache_bytes = profile.cache_capacity();
    target.cache_bandwidth = profile.cache_bandwidth();
    target.scalar_flops = device.channels.contains("F_fp32") ? device.channels.at("F_fp32")
                                                             : profile.peak_flops("fp32");
    target.sms = static_cast<std::size_t>(std::max(1., device.sms));
    target.element_bytes = static_cast<std::size_t>(std::ceil(profile.storage_bytes(format)));
    target.limits = arch.carveout.supported && device.register_file_bytes > 0 ? arch.limits(profile)
                                                                              : arch.carveout;
    target.shared_bytes =
        target.limits.smem_per_sm > 0 ? target.limits.smem_per_sm : device.shared_bytes;
    target.atom = arch.isa.lookup(format, canonical).atom;
    target.dram_seconds = arch.est_dram_latency_ns * 1e-9;
    target.memory_hierarchy = profile.memory_hierarchy(false);
    target.q_half_bytes = std::max(0., device.q_half_bytes);
    target.eager = eager;
    return target;
}

bool
uses_ktier(const Target& target) noexcept {
    return target.ktier_model || target.calibration.has_value() || target.explicit_hierarchy;
}

resources::MemoryHierarchy
resolved_hierarchy(const Target& target) {
    if (target.explicit_hierarchy && !target.memory_hierarchy.empty()) {
        resources::MemoryHierarchy hierarchy = target.memory_hierarchy;
        if (target.q_half_bytes > 0.) {
            for (auto& tier : hierarchy.tiers) {
                if (tier.tier_class == resources::TierClass::MainMemory
                    && tier.q_half_bytes <= 0.) {
                    tier.q_half_bytes = target.q_half_bytes;
                }
            }
        }
        return hierarchy;
    }
    double on_chip = target.shared_bytes;
    double cluster_size = 1.;
    double hbm_bytes = 0.;
    for (const auto& tier : target.memory_hierarchy.tiers) {
        if (tier.tier_class == resources::TierClass::OnChipLocal
            && tier.capacity_per_domain_bytes > 0.) {
            on_chip = std::max(on_chip, tier.capacity_per_domain_bytes);
            cluster_size = std::max(cluster_size, tier.peer_group_size);
        } else if (tier.tier_class == resources::TierClass::MainMemory
                   && std::isfinite(tier.capacity_per_domain_bytes)
                   && tier.capacity_per_domain_bytes > 0.) {
            hbm_bytes = tier.capacity_per_domain_bytes;
        }
    }
    const double l2_bw =
        target.cache_bandwidth > 0. ? target.cache_bandwidth : 2.5 * target.bandwidth;
    const double dram_lat = target.dram_seconds > 0. ? target.dram_seconds : 300e-9;
    return resources::MemoryHierarchy::from_legacy_gpu(
        on_chip,
        target.cache_bytes,
        l2_bw,
        hbm_bytes,
        target.bandwidth,
        std::max<std::size_t>(1, target.sms),
        cluster_size,
        0.,
        90e-9,
        dram_lat,
        std::max(0., target.q_half_bytes),
        false
    );
}

calibration::CalibratedProfile
resolved_calibration(const Target& target) {
    if (target.calibration)
        return *target.calibration;
    return calibration::CalibratedProfile{};
}

Cost
estimate(const Target& target, Cost demand) {
    const double rate = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    if (!(rate > 0. && target.bandwidth > 0.))
        return demand;
    if (!uses_ktier(target)) {
        const double active = std::clamp(demand.occupancy, std::numeric_limits<double>::min(), 1.);
        const double execution =
            std::max(demand.work / rate, demand.bytes / target.bandwidth) / active;
        demand.us = target.launch_us * demand.launches + 1e6 * execution;
        return demand;
    }
    if (demand.launches == 0 && demand.work <= 0. && demand.bytes <= 0.) {
        demand.us = 0.;
        demand.log_sigma = 0.;
        demand.demand = calibration::ProgramDemand{};
        return demand;
    }
    const double active = std::clamp(demand.occupancy, std::numeric_limits<double>::min(), 1.);
    const double t_compute_us = 1e6 * (demand.work / (rate * active));
    const double active_units = active * static_cast<double>(std::max<std::size_t>(1, target.sms));
    const auto hierarchy = resolved_hierarchy(target);
    const auto cal = resolved_calibration(target);
    const auto regime = target.eager ? calibration::LaunchRegime::EagerHost
                                     : calibration::LaunchRegime::GraphReplay;
    const calibration::StepDemand step = calibration::step_from_hierarchy(
        hierarchy,
        t_compute_us,
        demand.bytes,
        demand.bytes,
        demand.bytes,
        active_units,
        static_cast<double>(demand.launches),
        target.launch_us,
        0.,
        1.,
        1.,
        0.,
        0.,
        0.,
        regime,
        target.cache_regime
    );
    calibration::ProgramDemand prog;
    prog.steps.push_back(step);
    const calibration::Prediction pred = calibration::predict(cal, prog);
    demand.us = pred.us;
    demand.log_sigma = pred.log_sigma;
    demand.demand = std::move(prog);
    return demand;
}

Cost
sequence(Cost first, const Cost& next) {
    // Workspaces die between steps. Prepared weights coexist throughout;
    // a forward tape stays live during the suffix's forward and backward.
    // Callers account for other tensor edges crossing the boundary.
    const auto empty_cost = [](const Cost& cost) {
        return !cost.launches && !cost.bytes && !cost.work && !cost.us && !cost.setup_us;
    };
    const bool first_empty = empty_cost(first);
    const bool next_empty = empty_cost(next);
    const double first_us = first.us;
    const double first_sigma = first.log_sigma;
    const auto storage = [](const Cost& cost) -> std::optional<double> {
        if (!cost.peak_bytes
            && !cost.launches
            && !cost.bytes
            && !cost.work
            && !cost.us
            && !cost.setup_us)
            return cost.retained_bytes + cost.saved_activation_bytes.value_or(0.);
        return cost.peak_bytes;
    };
    const auto a = storage(first), b = storage(next);
    first.peak_bytes.reset();
    if (a && b)
        first.peak_bytes = std::max(
            *a + next.retained_bytes,
            first.retained_bytes + first.saved_activation_bytes.value_or(0.) + *b
        );
    if (next.saved_activation_bytes)
        first.saved_activation_bytes =
            first.saved_activation_bytes.value_or(0.) + *next.saved_activation_bytes;
    first.retained_bytes += next.retained_bytes;
    first.work += next.work;
    first.bytes += next.bytes;
    first.scratch = std::max(first.scratch, next.scratch);
    first.us += next.us;
    first.setup_us += next.setup_us;
    first.occupancy = std::min(first.occupancy, next.occupancy);
    first.launches += next.launches;
    if (first.demand && next.demand) {
        first.demand->steps.insert(
            first.demand->steps.end(), next.demand->steps.begin(), next.demand->steps.end()
        );
        const double denom = first_us + next.us;
        first.log_sigma =
            denom > 1e-12 ? (first_us * first_sigma + next.us * next.log_sigma) / denom : 0.;
    } else if (first_empty && next.demand) {
        first.demand = next.demand;
        first.log_sigma = next.log_sigma;
    } else if (next_empty && first.demand) {
        // Preserve first's demand when concatenating an empty no-op cost.
    } else {
        first.demand.reset();
        first.log_sigma = 0.;
    }
    return first;
}

Decision
choose(
    const Target& target,
    std::string site,
    std::vector<Variant> variants,
    std::optional<std::string_view> requested
) {
    if (variants.empty())
        throw std::invalid_argument("Expected the original implementation at " + site);
    const auto observations = target.measurements.find(site);
    const auto peaks = target.peak_measurements.find(site);
    double budget = target.shared_bytes;
    if (target.limits.smem_per_cta > 0 && (budget <= 0. || target.limits.smem_per_cta < budget))
        budget = target.limits.smem_per_cta;
    for (Variant& variant : variants) {
        variant.score_us.reset();
        if (observations != target.measurements.end()) {
            const auto time = observations->second.find(variant.name);
            if (time != observations->second.end())
                variant.measured_us = time->second;
        }
        if (peaks != target.peak_measurements.end()) {
            const auto bytes = peaks->second.find(variant.name);
            if (bytes != peaks->second.end())
                variant.measured_peak_bytes = bytes->second;
        }
        if (variant.measured_us && !valid(*variant.measured_us))
            throw std::invalid_argument(site + ": invalid measured latency for " + variant.name);
        variant.feasible.reset();
        if (const auto bytes = peak(variant)) {
            if (!valid(*bytes))
                throw std::invalid_argument(site + ": invalid peak storage for " + variant.name);
            if (target.memory_budget)
                variant.feasible = *bytes <= *target.memory_budget;
        }
        if (variant.legal && budget > 0. && variant.cost.scratch > budget) {
            variant.legal = false;
            variant.reason = "workgroup scratch exceeds the target capacity";
        }
    }
    const bool paired = variants.front().measured_us
                        && std::any_of(variants.begin() + 1, variants.end(), [](const auto& v) {
                               return v.legal && v.measured_us.has_value();
                           });
    const bool modeled = variants.front().modeled && variants.front().cost.us > 0.;
    for (std::size_t i = 0; i < variants.size(); ++i) {
        Variant& variant = variants[i];
        if (!variant.legal)
            continue;
        if (paired && !variant.measured_us) {
            variant.reason = "no paired observation against the measured original";
            continue;
        }
        if (!paired && (!modeled || !variant.modeled))
            continue;
        const double execution = paired ? *variant.measured_us : variant.cost.us;
        const double setup = variant.cost.setup_us / std::max<std::size_t>(1, target.reuse);
        const double score = execution + setup + (i == 0 ? 0. : target.dispatch_us);
        if (!valid(score))
            throw std::invalid_argument(site + ": invalid cost for " + variant.name);
        variant.score_us = score;
    }
    // Arithmetic is a fallback ordering only. Never publish FLOPs as
    // microseconds or compare a partial wall-clock sample to a prediction.
    const auto latency = [](const Variant& v) {
        return v.score_us ? std::tuple{false, *v.score_us, 0., std::size_t{}}
                          : std::tuple{true, v.cost.work, v.cost.bytes, v.cost.launches};
    };
    const bool memory = target.objective == Objective::Memory;
    const bool constrained = target.memory_budget.has_value();
    const auto weight = [](const Variant& v) {
        return peak(v).value_or(std::numeric_limits<double>::infinity());
    };
    const bool fits = constrained && std::ranges::any_of(variants, [](const Variant& v) {
                          return v.legal && v.feasible.value_or(false);
                      });
    const bool minimize_peak = memory || (constrained && !fits);
    const auto better = [&](const Variant& a, const Variant& b) {
        if (!a.legal || !b.legal)
            return a.legal && !b.legal;
        if (minimize_peak && weight(a) != weight(b))
            return weight(a) < weight(b);
        if (fits && a.feasible.value_or(false) != b.feasible.value_or(false))
            return a.feasible.value_or(false);
        return latency(a) < latency(b);
    };
    // Ordering within a price domain turns the 2-D frontier into a
    // decreasing prefix minimum. Equal physical quotes all survive.
    // Repeated checkpoint regions can expose thousands of alternatives.
    const auto domain = [](const Variant& v) {
        return std::pair{v.score_us.has_value(), peak(v).has_value()};
    };
    std::vector<Variant*> ordered;
    ordered.reserve(variants.size());
    for (Variant& item : variants) {
        item.pareto = false;
        if (item.legal)
            ordered.push_back(&item);
    }
    std::ranges::sort(ordered, {}, [&](const Variant* item) {
        return std::tuple{domain(*item), latency(*item), weight(*item)};
    });
    const Variant* best = nullptr;
    for (Variant* item : ordered) {
        if (!best || domain(*item) != domain(*best) || weight(*item) < weight(*best))
            best = item;
        item->pareto = weight(*item) == weight(*best) && latency(*item) == latency(*best);
    }
    std::optional<calibration::DecisionAction> decision_action;
    std::optional<double> decision_paired_sigma;
    std::optional<double> decision_eff_min_gain;
    if (!paired
        && modeled
        && uses_ktier(target)
        && (target.uncertainty_z > 0. || target.calibration.has_value())
        && variants[0].cost.demand
        && !variants[0].cost.demand->steps.empty()
        && variants[0].score_us) {
        const auto cal = resolved_calibration(target);
        const double z = std::max(0., target.uncertainty_z);
        for (std::size_t i = 1; i < variants.size(); ++i) {
            Variant& v = variants[i];
            if (!v.legal
                || !v.modeled
                || !v.score_us
                || !v.cost.demand
                || v.cost.demand->steps.empty())
                continue;
            const auto cmp =
                calibration::compare(cal, *variants[0].cost.demand, *v.cost.demand, z);
            const double ref_s = std::max(*variants[0].score_us, 1e-12);
            const double cand_s = std::max(*v.score_us, 1e-12);
            const double log_margin = std::log(ref_s / cand_s);
            const double margin_req = z * cmp.paired_log_sigma;
            calibration::DecisionAction act = calibration::DecisionAction::ProbeRecommended;
            if (log_margin > margin_req)
                act = calibration::DecisionAction::Accept;
            else if (log_margin < -margin_req)
                act = calibration::DecisionAction::Reject;
            v.action = act;
            v.paired_log_sigma = cmp.paired_log_sigma;
            v.effective_min_gain = cmp.effective_min_gain;
        }
    }

    std::size_t selected = 0;
    if (paired || modeled || memory || constrained)
        selected = std::min_element(variants.begin(), variants.end(), better) - variants.begin();
    if (!paired
        && selected
        && !minimize_peak
        && (!fits || variants[0].feasible.value_or(false))
        && variants[0].score_us
        && variants[selected].score_us) {
        const double unc_gain =
            target.uncertainty_z > 0. ? variants[selected].effective_min_gain.value_or(0.) : 0.;
        const double required_gain = std::max(target.minimum_gain, unc_gain);
        decision_action = variants[selected].action;
        decision_paired_sigma = variants[selected].paired_log_sigma;
        decision_eff_min_gain = variants[selected].effective_min_gain;
        if (!(*variants[selected].score_us < *variants[0].score_us * (1. - required_gain))) {
            if (unc_gain > target.minimum_gain) {
                variants[selected].reason =
                    "modeled savings within calibration uncertainty (probe recommended)";
                decision_action = calibration::DecisionAction::ProbeRecommended;
            } else {
                variants[selected].reason = "modeled savings below the requested minimum gain";
            }
            selected = 0;
        }
    } else if (!paired && !selected && !minimize_peak) {
        std::size_t best_alt = 0;
        for (std::size_t i = 1; i < variants.size(); ++i) {
            if (variants[i].legal && variants[i].action && variants[i].score_us) {
                if (!best_alt || *variants[i].score_us < *variants[best_alt].score_us)
                    best_alt = i;
            }
        }
        if (best_alt) {
            decision_action = variants[best_alt].action;
            decision_paired_sigma = variants[best_alt].paired_log_sigma;
            decision_eff_min_gain = variants[best_alt].effective_min_gain;
        }
    }
    if (!requested) {
        if (const auto it = target.choices.find(site); it != target.choices.end())
            requested = it->second;
    }
    std::string reason;
    if (requested) {
        const auto it = std::ranges::find(variants, *requested, &Variant::name);
        if (it == variants.end()) {
            std::string available;
            for (const auto& variant : variants)
                available += (available.empty() ? "" : ", ") + variant.name;
            throw std::invalid_argument(
                site + ": unknown choice '" + std::string(*requested) + "'; available: " + available
            );
        }
        selected = it->legal ? static_cast<std::size_t>(it - variants.begin()) : 0;
        reason = "explicit choice: " + it->name;
        if (!it->legal)
            reason += " unavailable; retaining original (" + it->reason + ")";
        decision_action = variants[selected].action;
        decision_paired_sigma = variants[selected].paired_log_sigma;
        decision_eff_min_gain = variants[selected].effective_min_gain;
    }
    if ((memory || constrained) && !peak(variants[selected]))
        reason += (reason.empty() ? "" : std::string("; ")) + "peak storage unknown";
    else if (constrained && !variants[selected].feasible.value_or(false))
        reason += requested ? "; memory budget exceeded" : "memory budget unsatisfied; lowest peak";
    else if (!requested && memory)
        reason = "minimum peak storage";
    else if (!requested && constrained)
        reason = "fastest within memory budget";
    Decision out;
    out.site = std::move(site);
    out.variants = std::move(variants);
    out.selected = selected;
    out.requested = requested.has_value();
    out.reason = std::move(reason);
    out.action = decision_action;
    out.paired_log_sigma = decision_paired_sigma;
    out.effective_min_gain = decision_eff_min_gain;
    return out;
}

} // namespace proofline::transformation::machine
