#pragma once

#include "proofline/launch.hpp"

#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace proofline::kernels::tuning {

struct Policy {
    double floor_us;
    double target_efficiency;
    std::size_t max_trials;
    std::size_t patience;
    launch::Solver solver;
    double max_rel_noise{0.10};
};

enum class Family { Products, Attention, Other };
enum class Parameter { Rows, Columns, Warps, Stages, Persistent, Splits, FastMath, Registers };

struct Knobs {
    int rows, columns, warps, stages, splits, registers;
    bool persistent, fast_math;
};

struct Ladders {
    std::vector<int> tiles, warps, stages, splits, register_cliffs;
};

struct Move {
    Parameter knob;
    int value;
    // Turning on persistence in a product or increasing Split-K changes
    // both settings to preserve their mutual exclusion.
    bool reset_other{};
};

[[nodiscard]] int lower_registers(int registers, std::span<const int> cliffs);

[[nodiscard]] std::vector<Move> neighbors(Family family, const Knobs& seed, const Ladders& ladders);

[[nodiscard]] Knobs three_way_merge(
    Family family,
    const Knobs& ancestor,
    const Knobs& left,
    const Knobs& right,
    bool prefer_left = true
);

struct Candidate {
    std::string id;
    std::string revision;
    double estimated_us;
    std::optional<launch::Factors> components;
    std::string parent_id{};
};

// One observation per candidate revision, including when a worker loses the
// acknowledgement. A distinct repetition is a new candidate ID.
struct TrialKey {
    std::string session_id;
    std::string candidate_id;
    std::string revision;
    bool operator==(const TrialKey&) const = default;
};

struct Trial {
    TrialKey key;
    double predicted_us;
};

struct Observation {
    TrialKey key;
    double measured_us;
    bool parity_passed;
    bool ptx_blocked;
    std::string evidence_id;
    std::vector<std::pair<std::string, double>> instance_us{};
    double ci_half_width_us{};
    double max_abs_diff{};
    bool operator==(const Observation&) const = default;
};

enum class Stop { Running, NearFloor, Budget, Patience };

struct Progress {
    std::size_t round{};
    std::size_t stagnant{};
    std::optional<std::string> winner;
    std::optional<double> best_us;
    double efficiency{};
    Stop stop{Stop::Running};
};

struct Receipt {
    std::size_t round;
    bool promoted;
    bool replayed;
    Stop stop;
    bool noisy_skip{false};
};

struct InstanceBest {
    std::string instance;
    std::string candidate_id;
    double best_us{};
};

struct MergePair {
    std::string left_id;
    std::string right_id;
    std::string ancestor_id;
    std::vector<std::string> left_wins;
    std::vector<std::string> right_wins;
};

struct Frontier {
    std::vector<InstanceBest> per_instance;
    std::vector<std::string> pareto_ids;
    std::vector<std::string> noisy_ids;
};

struct Forecast {
    double scale{1.};
    std::optional<launch::Factors> physical_factors;
    [[nodiscard]] double predict(const Candidate& candidate) const;
};

struct Calibration {
    std::vector<double> ratios;
    double scale{1.0};
    launch::Factors factors{1., 1., 1., 1.};
    std::optional<double> scalar_error_pct;
    std::optional<double> physical_error_pct;

    [[nodiscard]] bool use_physical() const;
    [[nodiscard]] Forecast forecast() const;
};

struct Batch {
    std::vector<Trial> trials;
    std::size_t pending{};
    std::size_t neighbor_slots{};
};

// The read projection of an accepted checkpoint. Ranking pending work is
// independent of the number of completed trials and needs no re-fitting.
struct ProposalWindow {
    std::string session_id;
    std::size_t round, limit;
    bool running, has_winner;
    Forecast forecast;

    [[nodiscard]] Batch
    rank(std::span<const Candidate> pending, std::size_t size, bool preview = false) const;
};

// Single-writer application session. Durable state consists of the policy,
// candidate revisions, and accepted observations in acceptance order. Restoring
// it requires no framework objects, device, code generation or new timings.
class TuningSession {
public:
    TuningSession(
        std::string session_id,
        Policy policy,
        std::span<const Candidate> portfolio,
        std::span<const Observation> history = {}
    );

    void add(Candidate candidate);

    [[nodiscard]] const Progress&
    progress() const {
        return progress_;
    }

    [[nodiscard]] const std::vector<Observation>&
    observations() const {
        return observations_;
    }

    [[nodiscard]] Calibration calibration() const;
    [[nodiscard]] Frontier frontier() const;
    [[nodiscard]] std::vector<MergePair> merge_pairs() const;
    [[nodiscard]] Batch next_batch(std::size_t size, bool preview = false) const;
    // Atomic even with duplicates, stale revisions or an invalid last sample.
    // Previously issued observations are accepted after stopping.
    std::vector<Receipt> observe(std::span<const Observation> batch);

private:
    std::string id_;
    Policy policy_;
    Progress progress_;
    std::vector<Candidate> candidates_;
    std::unordered_map<std::string, std::size_t> index_;
    std::vector<Observation> observations_;
    std::vector<Receipt> decisions_;
    std::vector<std::optional<std::size_t>> measured_;
};
} // namespace proofline::kernels::tuning
