#pragma once

#include "proofline/transformation/machine_plan.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace proofline::transformation::machine {

// Demand is a sequence of resource walls. Scale every wall of each
// step, leaving its per-launch base latency and regime intact.
inline void
scale_demand(Cost& cost, double factor) {
    if (cost.demand)
        for (auto& step : cost.demand->steps) {
            step.t_compute_us *= factor;
            for (double& tier : step.tier_t_us)
                tier *= factor;
            step.t_span_us *= factor;
            step.t_reduction_us *= factor;
            step.launches *= factor;
            step.triton_wrapper_us *= factor;
        }
}

// Sequential visits reuse the same scratch. Only the owner of saved
// activations and prepared state knows how many snapshots coexist.
inline void
scale_execution(Cost& cost, std::size_t visits) {
    cost.work *= visits;
    cost.sfu_ops *= visits;
    cost.bytes *= visits;
    cost.us *= visits;
    cost.launches *= visits;
    scale_demand(cost, static_cast<double>(visits));
}

// One decision per definition. Work, time and traffic are means over
// visits. Distinct receivers own their snapshots; every invocation owns
// its backward tape. Only the local workspace can be reused between calls.
class InvocationPrice {
public:
    void
    add(const Cost& cost, std::size_t visits, std::size_t owners = 0) {
        if (!visits)
            return;
        visits_ += visits;
        launches_ += double(cost.launches) * visits;
        Cost run = cost;
        scale_execution(run, visits);
        run.launches = 0;
        run.setup_us *= owners;
        run.retained_bytes *= owners;
        if (run.peak_bytes)
            *run.peak_bytes += run.retained_bytes
                               - cost.retained_bytes
                               + cost.saved_activation_bytes.value_or(0.) * (visits - 1);
        else
            priced_ = false;
        if (run.saved_activation_bytes)
            *run.saved_activation_bytes *= visits;
        total_ = sequence(std::move(total_), run);
    }

    [[nodiscard]] bool
    empty() const {
        return visits_ == 0.;
    }

    [[nodiscard]] Cost
    mean() const {
        if (empty())
            return {};
        Cost mean = total_;
        mean.work /= visits_;
        mean.sfu_ops /= visits_;
        mean.bytes /= visits_;
        mean.us /= visits_;
        mean.setup_us /= visits_;
        mean.launches = static_cast<std::size_t>(std::round(launches_ / visits_));
        scale_demand(mean, 1. / visits_);
        if (!priced_)
            mean.peak_bytes.reset();
        return mean;
    }

private:
    Cost total_;
    double visits_{}, launches_{};
    bool priced_{true};
};

} // namespace proofline::transformation::machine
