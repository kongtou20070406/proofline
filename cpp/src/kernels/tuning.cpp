#include "proofline/kernels/tuning.hpp"
#include "proofline/decimal.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace proofline::kernels::tuning {
namespace {
using decimal::round_scaled;

Receipt
advance(Progress& progress, const Observation& sample, const Policy& policy) {
    // Curator-style noise gate: when a 95% CI half-width is provided, skip
    // promotion and reactive mutation if relative noise exceeds policy or the
    // CI overlaps the incumbent.
    const bool high_noise =
        sample.ci_half_width_us > 0.
        && policy.max_rel_noise > 0.
        && (sample.ci_half_width_us / sample.measured_us) > policy.max_rel_noise;
    const bool ci_overlaps_incumbent =
        sample.ci_half_width_us > 0.
        && progress.best_us
        && sample.measured_us < *progress.best_us * 0.995
        && (sample.measured_us + sample.ci_half_width_us >= *progress.best_us);
    const bool noisy_skip =
        sample.parity_passed && !sample.ptx_blocked && (high_noise || ci_overlaps_incumbent);

    // Keep the 0.5% promotion threshold distinct from convergence against
    // the modeled floor: a fast implementation must still pass parity.
    const bool promote = !noisy_skip
                         && sample.parity_passed
                         && !sample.ptx_blocked
                         && (!progress.best_us || sample.measured_us < *progress.best_us * 0.995);
    if (promote) {
        progress.best_us = sample.measured_us;
        progress.winner = sample.key.candidate_id;
        progress.stagnant = 0;
    } else if (!noisy_skip) {
        ++progress.stagnant;
    }
    ++progress.round;
    const double ratio = progress.best_us ? policy.floor_us / *progress.best_us : 0.;
    progress.efficiency = round_scaled(std::min(1., ratio), 1e4);
    if (progress.best_us && ratio >= policy.target_efficiency)
        progress.stop = Stop::NearFloor;
    else if (progress.round >= policy.max_trials)
        progress.stop = Stop::Budget;
    else if (progress.stagnant >= policy.patience)
        progress.stop = Stop::Patience;
    else
        progress.stop = Stop::Running;
    return {progress.round, promote, false, progress.stop, noisy_skip};
}

// A single sort suffices for every leave-one-out fold. Omitting rank i
// moves the median index at most one place, even when values tie.
double
median(std::span<const double> sorted, std::size_t omit) {
    const std::size_t n = sorted.size() - (omit < sorted.size());
    const auto at = [&](std::size_t i) { return sorted[i + (i >= omit)]; };
    return n % 2 ? at(n / 2) : (at(n / 2 - 1) + at(n / 2)) / 2;
}

launch::Sample
physical(const launch::Factors& costs, double measured) {
    return {costs[0], costs[1], costs[2], costs[3], measured};
}
} // namespace

int
lower_registers(int registers, std::span<const int> cliffs) {
    for (const int value : cliffs)
        if (value < registers)
            return value;
    return cliffs.empty() ? registers : cliffs.back();
}

std::vector<Move>
neighbors(Family family, const Knobs& seed, const Ladders& ladders) {
    std::vector<Move> result;
    const bool matrix = family == Family::Products;
    const auto vary = [&](Parameter knob,
                          const std::vector<int>& ladder,
                          int current,
                          std::initializer_list<int> directions) {
        if (ladder.empty())
            return;
        const auto distance = [&](int value) {
            return std::abs(static_cast<long long>(value) - current);
        };
        const auto nearest = std::min_element(ladder.begin(), ladder.end(), [&](int a, int b) {
            return distance(a) < distance(b);
        });
        for (const int step : directions) {
            if ((step < 0 && nearest == ladder.begin())
                || (step > 0 && nearest + 1 == ladder.end()))
                continue;
            result.push_back(
                {knob, *(nearest + step), matrix && knob == Parameter::Splits && step > 0}
            );
        }
    };
    if (family == Family::Other) {
        vary(Parameter::Warps, ladders.warps, seed.warps, {-1, 1});
    } else {
        vary(Parameter::Rows, ladders.tiles, seed.rows, {-1, 1});
        vary(Parameter::Columns, ladders.tiles, seed.columns, {-1, 1});
        vary(Parameter::Stages, ladders.stages, seed.stages, {1, -1});
    }
    if (!seed.persistent)
        result.push_back({Parameter::Persistent, 1, matrix});
    if (matrix)
        vary(Parameter::Splits, ladders.splits, seed.splits, {1, -1});
    else if (family == Family::Attention)
        vary(Parameter::Splits, ladders.splits, seed.splits, {1});
    else if (!seed.fast_math)
        result.push_back({Parameter::FastMath, 1});
    const auto& cliffs = ladders.register_cliffs;
    if (!cliffs.empty()) {
        int next = lower_registers(seed.registers, cliffs);
        if (matrix && next == seed.registers) {
            const auto upper = std::find_if(cliffs.rbegin(), cliffs.rend(), [&](int value) {
                return value > seed.registers;
            });
            if (upper != cliffs.rend())
                next = *upper;
        }
        if (next != seed.registers)
            result.push_back({Parameter::Registers, next});
    }
    return result;
}

Knobs
three_way_merge(
    Family family,
    const Knobs& ancestor,
    const Knobs& left,
    const Knobs& right,
    bool prefer_left
) {
    const auto pick = [prefer_left]<typename T>(T a, T l, T r) -> T {
        if (l == r)
            return l;
        if (l == a)
            return r;
        if (r == a)
            return l;
        return prefer_left ? l : r;
    };
    Knobs merged{
        pick(ancestor.rows, left.rows, right.rows),
        pick(ancestor.columns, left.columns, right.columns),
        pick(ancestor.warps, left.warps, right.warps),
        pick(ancestor.stages, left.stages, right.stages),
        pick(ancestor.splits, left.splits, right.splits),
        pick(ancestor.registers, left.registers, right.registers),
        pick(ancestor.persistent, left.persistent, right.persistent),
        pick(ancestor.fast_math, left.fast_math, right.fast_math),
    };
    // Preserve product mutual exclusion between persistent scheduling and split-K.
    if (family == Family::Products && merged.persistent && merged.splits > 1) {
        if (prefer_left ? left.persistent : right.persistent)
            merged.splits = 1;
        else
            merged.persistent = false;
    }
    return merged;
}

bool
Calibration::use_physical() const {
    return physical_error_pct && (!scalar_error_pct || *physical_error_pct < *scalar_error_pct);
}

Forecast
Calibration::forecast() const {
    return {scale, use_physical() ? std::optional{factors} : std::nullopt};
}

double
Forecast::predict(const Candidate& candidate) const {
    if (physical_factors && candidate.components) {
        const double estimate =
            launch::predict(*physical_factors, physical(*candidate.components, 0));
        if (std::isfinite(estimate) && estimate > 0)
            return round_scaled(estimate, 1e4);
    }
    return round_scaled(candidate.estimated_us * scale, 1e4);
}

TuningSession::TuningSession(
    std::string session_id,
    Policy policy,
    std::span<const Candidate> portfolio,
    std::span<const Observation> history
)
    : id_(std::move(session_id)),
      policy_(policy) {
    if (id_.empty()
        || !std::isfinite(policy.floor_us)
        || policy.floor_us < 0
        || !std::isfinite(policy.target_efficiency)
        || policy.target_efficiency <= 0
        || policy.max_trials == 0
        || policy.patience == 0
        || !std::isfinite(policy.max_rel_noise)
        || policy.max_rel_noise < 0)
        throw std::invalid_argument("Invalid tuning session identity or stopping policy");
    // Validate the solver once, including sessions restored without samples.
    launch::fit({}, policy.solver);
    candidates_.reserve(portfolio.size());
    measured_.reserve(portfolio.size());
    for (const Candidate& candidate : portfolio)
        add(candidate);
    if (!history.empty())
        observe(history);
}

void
TuningSession::add(Candidate candidate) {
    if (candidate.id.empty()
        || candidate.revision.empty()
        || !std::isfinite(candidate.estimated_us)
        || candidate.estimated_us < 0)
        throw std::invalid_argument("Invalid tuning candidate: " + candidate.id);
    if (candidate.components)
        for (const double value : *candidate.components)
            if (!std::isfinite(value) || value < 0)
                throw std::invalid_argument("Invalid timing component for " + candidate.id);
    if (!index_.emplace(candidate.id, candidates_.size()).second)
        throw std::invalid_argument("Duplicate tuning candidate: " + candidate.id);
    candidates_.push_back(std::move(candidate));
    measured_.emplace_back();
}

std::vector<Receipt>
TuningSession::observe(std::span<const Observation> batch) {
    // Stage only new entries. The committed progress and observations remain
    // unchanged if any key in the supplied batch is invalid or conflicting.
    Progress next = progress_;
    std::vector<Receipt> receipts;
    std::vector<Observation> accepted;
    std::vector<Receipt> decisions;
    std::unordered_map<std::size_t, std::size_t> offsets;
    for (const Observation& item : batch) {
        const TrialKey& key = item.key;
        const auto it = index_.find(key.candidate_id);
        if (key.session_id != id_)
            throw std::invalid_argument("Observation belongs to another tuning session");
        if (it == index_.end() || candidates_[it->second].revision != key.revision)
            throw std::invalid_argument(
                "Unknown candidate or stale implementation revision: " + key.candidate_id
            );
        if (!(std::isfinite(item.measured_us) && item.measured_us > 0))
            throw std::invalid_argument(
                "Expected a finite positive measurement for " + key.candidate_id
            );
        if (!std::isfinite(item.ci_half_width_us) || item.ci_half_width_us < 0)
            throw std::invalid_argument(
                "Expected a finite nonnegative CI half-width for " + key.candidate_id
            );
        if (!std::isfinite(item.max_abs_diff) || item.max_abs_diff < 0)
            throw std::invalid_argument(
                "Expected a finite nonnegative max_abs_diff for " + key.candidate_id
            );
        for (const auto& [inst, us] : item.instance_us) {
            if (inst.empty() || !(std::isfinite(us) && us > 0))
                throw std::invalid_argument(
                    "Invalid per-instance measurement for " + key.candidate_id
                );
        }
        const std::size_t i = it->second;
        const auto replay = [&](const Observation& previous, Receipt receipt) {
            if (!(item == previous))
                throw std::invalid_argument("Conflicting observation for " + key.candidate_id);
            receipt.replayed = true;
            receipts.push_back(receipt);
        };
        if (const auto recorded = measured_[i]) {
            replay(observations_[*recorded], decisions_[*recorded]);
        } else if (const auto [pos, fresh] = offsets.emplace(i, accepted.size()); !fresh) {
            replay(accepted[pos->second], decisions[pos->second]);
        } else {
            accepted.push_back(item);
            decisions.push_back(advance(next, item, policy_));
            receipts.push_back(decisions.back());
        }
    }
    if (accepted.empty())
        return receipts;
    observations_.reserve(next.round);
    decisions_.reserve(next.round);
    for (const auto& [i, offset] : offsets)
        measured_[i] = observations_.size() + offset;
    for (Observation& item : accepted)
        observations_.push_back(std::move(item));
    decisions_.insert(decisions_.end(), decisions.begin(), decisions.end());
    progress_ = std::move(next);
    return receipts;
}

Calibration
TuningSession::calibration() const {
    Calibration cal;
    std::vector<launch::Sample> samples;
    for (const Observation& item : observations_) {
        const Candidate& candidate = candidates_[index_.at(item.key.candidate_id)];
        const auto pos = measured_[index_.at(item.key.candidate_id)];
        if (!item.parity_passed || candidate.estimated_us <= 0
            || (pos && decisions_[*pos].noisy_skip))
            continue;
        cal.ratios.push_back(item.measured_us / std::max(candidate.estimated_us, 1e-6));
        if (candidate.components)
            samples.push_back(physical(*candidate.components, item.measured_us));
    }
    if (cal.ratios.empty())
        return cal;
    std::vector<double> sorted = cal.ratios;
    std::sort(sorted.begin(), sorted.end());
    const std::size_t n = sorted.size();
    cal.scale = round_scaled(median(sorted, n), 1e4);
    if (n >= 2) {
        long double total = 0;
        for (std::size_t i = 0; i < n; ++i)
            total += std::abs(median(sorted, i) - sorted[i]) / std::max(sorted[i], 1e-9) * 100;
        cal.scalar_error_pct = round_scaled(static_cast<double>(total / n), 1e2);
    }
    // Both models must be compared on the identical set of observations.
    if (samples.size() == n) {
        cal.factors = launch::fit(samples, policy_.solver).factors;
        for (double& f : cal.factors)
            f = round_scaled(f, 1e4);
        if (n >= 2)
            cal.physical_error_pct =
                round_scaled(launch::leave_one_out(samples, policy_.solver), 1e2);
    }
    for (double& ratio : cal.ratios)
        ratio = round_scaled(ratio, 1e4);
    return cal;
}

Frontier
TuningSession::frontier() const {
    Frontier out;
    struct ValidRow {
        std::size_t obs_idx;
        std::map<std::string, double> inst;
    };
    std::vector<ValidRow> valid;
    std::set<std::string> all_instances;
    bool has_error_objective = false;
    for (std::size_t i = 0; i < observations_.size(); ++i) {
        const Observation& obs = observations_[i];
        if (decisions_[i].noisy_skip) {
            out.noisy_ids.push_back(obs.key.candidate_id);
            continue;
        }
        if (!obs.parity_passed || obs.ptx_blocked)
            continue;
        ValidRow row{i, {}};
        for (const auto& [k, v] : obs.instance_us) {
            row.inst[k] = v;
            all_instances.insert(k);
        }
        if (obs.max_abs_diff > 0.)
            has_error_objective = true;
        valid.push_back(std::move(row));
    }
    if (valid.empty())
        return out;

    if (!all_instances.empty()) {
        for (const std::string& inst : all_instances) {
            const ValidRow* best = nullptr;
            double best_v = 0.;
            for (const ValidRow& row : valid) {
                const auto it = row.inst.find(inst);
                if (it == row.inst.end())
                    continue;
                if (!best || it->second < best_v
                    || (it->second == best_v
                        && observations_[row.obs_idx].measured_us
                               < observations_[best->obs_idx].measured_us)) {
                    best = &row;
                    best_v = it->second;
                }
            }
            if (best)
                out.per_instance.push_back(
                    {inst, observations_[best->obs_idx].key.candidate_id, best_v}
                );
        }
        std::vector<std::size_t> nondom;
        for (std::size_t i = 0; i < valid.size(); ++i) {
            bool dominated = false;
            for (std::size_t j = 0; j < valid.size(); ++j) {
                if (i == j)
                    continue;
                // j dominates i iff j covers every instance of i and is <= on all, < on >=1.
                if (valid[i].inst.empty()) {
                    if (observations_[valid[j].obs_idx].measured_us
                        < observations_[valid[i].obs_idx].measured_us) {
                        dominated = true;
                        break;
                    }
                    continue;
                }
                bool covers = true;
                bool all_le = true;
                bool any_lt = false;
                for (const auto& [k, vi] : valid[i].inst) {
                    const auto it = valid[j].inst.find(k);
                    if (it == valid[j].inst.end()) {
                        covers = false;
                        break;
                    }
                    if (it->second > vi) {
                        all_le = false;
                        break;
                    }
                    if (it->second < vi)
                        any_lt = true;
                }
                if (covers && all_le && any_lt) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated)
                nondom.push_back(valid[i].obs_idx);
        }
        std::sort(nondom.begin(), nondom.end(), [&](std::size_t a, std::size_t b) {
            return observations_[a].measured_us < observations_[b].measured_us;
        });
        for (const std::size_t idx : nondom)
            out.pareto_ids.push_back(observations_[idx].key.candidate_id);
        return out;
    }

    if (has_error_objective) {
        std::vector<std::size_t> nondom;
        for (std::size_t i = 0; i < valid.size(); ++i) {
            const Observation& oi = observations_[valid[i].obs_idx];
            bool dominated = false;
            for (std::size_t j = 0; j < valid.size(); ++j) {
                if (i == j)
                    continue;
                const Observation& oj = observations_[valid[j].obs_idx];
                if (oj.measured_us <= oi.measured_us
                    && oj.max_abs_diff <= oi.max_abs_diff
                    && (oj.measured_us < oi.measured_us
                        || oj.max_abs_diff < oi.max_abs_diff)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated)
                nondom.push_back(valid[i].obs_idx);
        }
        std::sort(nondom.begin(), nondom.end(), [&](std::size_t a, std::size_t b) {
            return observations_[a].measured_us < observations_[b].measured_us;
        });
        for (const std::size_t idx : nondom)
            out.pareto_ids.push_back(observations_[idx].key.candidate_id);
        return out;
    }

    if (progress_.winner)
        out.pareto_ids.push_back(*progress_.winner);
    return out;
}

std::vector<MergePair>
TuningSession::merge_pairs() const {
    const Frontier f = frontier();
    if (f.pareto_ids.size() < 2)
        return {};
    std::unordered_map<std::string, std::vector<std::string>> wins;
    for (const InstanceBest& ib : f.per_instance)
        wins[ib.candidate_id].push_back(ib.instance);

    const auto find_lca = [&](const std::string& a, const std::string& b) -> std::string {
        std::unordered_set<std::string> ancestors;
        std::string cur = a;
        for (std::size_t hops = 0; !cur.empty() && hops <= candidates_.size(); ++hops) {
            ancestors.insert(cur);
            const auto it = index_.find(cur);
            if (it == index_.end())
                break;
            cur = candidates_[it->second].parent_id;
        }
        cur = b;
        for (std::size_t hops = 0; !cur.empty() && hops <= candidates_.size(); ++hops) {
            if (ancestors.contains(cur) && cur != a && cur != b)
                return cur;
            const auto it = index_.find(cur);
            if (it == index_.end())
                break;
            cur = candidates_[it->second].parent_id;
        }
        return "";
    };

    std::vector<MergePair> pairs;
    for (std::size_t i = 0; i < f.pareto_ids.size(); ++i) {
        for (std::size_t j = i + 1; j < f.pareto_ids.size(); ++j) {
            const std::string& left = f.pareto_ids[i];
            const std::string& right = f.pareto_ids[j];
            const auto lw_it = wins.find(left);
            const auto rw_it = wins.find(right);
            std::vector<std::string> lw = lw_it != wins.end() ? lw_it->second : std::vector<std::string>{};
            std::vector<std::string> rw = rw_it != wins.end() ? rw_it->second : std::vector<std::string>{};
            if (!f.per_instance.empty() && (lw.empty() || rw.empty()))
                continue;
            if (f.per_instance.empty()) {
                lw = {"latency"};
                rw = {"accuracy"};
            }
            pairs.push_back({left, right, find_lca(left, right), std::move(lw), std::move(rw)});
        }
    }
    return pairs;
}

Batch
TuningSession::next_batch(std::size_t size, bool preview) const {
    std::vector<Candidate> pending;
    pending.reserve(candidates_.size() - observations_.size());
    for (std::size_t i = 0; i < candidates_.size(); ++i)
        if (!measured_[i])
            pending.push_back(candidates_[i]);
    const bool running = progress_.stop == Stop::Running;
    Forecast forecast;
    if (size && !pending.empty() && (preview || running))
        forecast = calibration().forecast();
    const ProposalWindow window{
        id_,
        progress_.round,
        policy_.max_trials,
        running,
        progress_.winner.has_value(),
        forecast
    };
    return window.rank(pending, size, preview);
}

Batch
ProposalWindow::rank(std::span<const Candidate> pending, std::size_t size, bool preview) const {
    Batch batch;
    batch.pending = pending.size();
    if (!preview)
        size = running && round < limit ? std::min(size, limit - round) : 0;
    if (!size)
        return batch;
    batch.trials.reserve(pending.size());
    for (const Candidate& candidate : pending)
        batch.trials.push_back(
            {{session_id, candidate.id, candidate.revision}, forecast.predict(candidate)}
        );
    std::stable_sort(batch.trials.begin(), batch.trials.end(), [](const Trial& a, const Trial& b) {
        return a.predicted_us < b.predicted_us;
    });
    if (batch.trials.size() > size)
        batch.trials.resize(size);
    if (running && has_winner)
        batch.neighbor_slots = size - batch.trials.size();
    return batch;
}
} // namespace proofline::kernels::tuning
