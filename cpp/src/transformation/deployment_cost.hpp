#pragma once

#include "proofline/transformation/machine_plan.hpp"

#include <algorithm>
#include <cmath>

namespace proofline::transformation::deploy {

// One decision per definition. Work, time and traffic are means over
// visits. Distinct receivers own their snapshots; every invocation owns
// its backward tape. Only the local workspace can be reused between calls.
class InvocationPrice {
public:
    void
    add(const machine::Cost& cost, std::size_t visits, std::size_t owners = 0) {
        if (!visits)
            return;
        visits_ += visits;
        launches_ += double(cost.launches) * visits;
        machine::Cost run = cost;
        run.work *= visits;
        run.bytes *= visits;
        run.us *= visits;
        run.launches = 0;
        run.setup_us *= owners;
        run.retained_bytes *= owners;
        if (run.demand) {
            const double factor = static_cast<double>(visits);
            for (auto& step : run.demand->steps) {
                step.t_compute_us *= factor;
                for (double& t : step.tier_t_us)
                    t *= factor;
                step.t_span_us *= factor;
                step.t_reduction_us *= factor;
                step.launches *= factor;
                step.triton_wrapper_us *= factor;
            }
        }
        if (run.peak_bytes)
            *run.peak_bytes += run.retained_bytes
                               - cost.retained_bytes
                               + cost.saved_activation_bytes.value_or(0.) * (visits - 1);
        else
            priced_ = false;
        if (run.saved_activation_bytes)
            *run.saved_activation_bytes *= visits;
        total_ = machine::sequence(total_, run);
    }

    [[nodiscard]] bool
    empty() const {
        return visits_ == 0.;
    }

    [[nodiscard]] machine::Cost
    mean() const {
        if (empty())
            return {};
        machine::Cost mean = total_;
        mean.work /= visits_;
        mean.bytes /= visits_;
        mean.us /= visits_;
        mean.setup_us /= visits_;
        mean.launches = static_cast<std::size_t>(std::round(launches_ / visits_));
        if (mean.demand) {
            for (auto& step : mean.demand->steps) {
                step.t_compute_us /= visits_;
                for (double& t : step.tier_t_us)
                    t /= visits_;
                step.t_span_us /= visits_;
                step.t_reduction_us /= visits_;
                step.launches /= visits_;
                step.triton_wrapper_us /= visits_;
            }
        }
        if (!priced_)
            mean.peak_bytes.reset();
        return mean;
    }

private:
    machine::Cost total_;
    double visits_{}, launches_{};
    bool priced_{true};
};

} // namespace proofline::transformation::deploy
