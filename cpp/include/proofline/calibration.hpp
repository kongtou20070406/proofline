#pragma once

#include "proofline/resources/memory_tier.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::calibration {
struct Sample {
    double predicted;
    double observed;
};

struct Constraints {
    double scale_min;
    double scale_max;
    double affine_min;
    double affine_max;
};

struct Fit {
    double scale;
    double offset;
    double train_mape;
    double loo_mape;
};

struct Scores {
    double raw_mape;
    Fit median;
    Fit affine;
};

// Each LOO fold predicts with the same six-decimal coefficients as a saved session.
// Affine fitting minimizes relative squared error (w_i = 1 / observed_i^2) so
// large-latency samples cannot distort microsecond-regime predictions.
[[nodiscard]] Scores cross_validate(std::span<const Sample> samples, Constraints bounds);

struct Candidate {
    std::size_t domain;
    double latency;
    std::optional<double> memory;
};

struct Frontier {
    std::vector<std::size_t> optimal;
    std::vector<std::size_t> dominated;
};

// Points omitted from both sets depend on how the unknown memory values are completed.
[[nodiscard]] Frontier classify(std::span<const Candidate> points);

// --- Phase 2C: Unified K-Tier Physics-Grounded L2 Cost Model & Tri-State Selector ---

enum class LaunchRegime : std::uint8_t {
    GraphReplay,
    EagerHost,
    EagerTritonPython,
};

enum class DecisionAction : std::uint8_t {
    Accept,
    ProbeRecommended,
    Reject,
};

// Per-kernel-launch physical demand decomposed across compute, K-tier memory classes
// (indexed by resources::TierClass: OnChipLocal, SharedCache, MainMemory, HostInterconnect),
// hit-weighted latency span, split-K reduction, and execution-regime launch overhead.
struct StepDemand {
    double t_compute_us{};
    std::array<double, 4> tier_t_us{};
    double t_span_us{};
    double t_reduction_us{};
    double launches{1.0};
    double launch_base_us{1.0};
    double triton_wrapper_us{};
    LaunchRegime regime{LaunchRegime::GraphReplay};
    bool operator==(const StepDemand&) const = default;
};

// Multi-step program evaluated sequentially per launch (never aggregate-before-overlap).
// group_id keys strict Leave-One-Group-Out (LOSO) CV across shape families.
struct ProgramDemand {
    std::string group_id;
    std::vector<StepDemand> steps;
    bool operator==(const ProgramDemand&) const = default;
};

struct FitOptions {
    double reg_lambda{0.03};
    double p_cm{2.0};
    double p_mem{8.0};
    double theta_min{-1.5};
    double theta_max{1.5};
    double span_min{-2.5};
    double span_max{1.5};
    int max_iterations{80};
    double tolerance{1e-7};
    double paired_corr_scale{1.1};
};

// 5-DOF Log-MAP calibrated model:
//   theta = [log a_comp, log a_dram, log a_l2, log a_launch, log a_span]
// shrunk toward physical prior theta_0 = 0 (multipliers = 1.0).
struct CalibratedProfile {
    std::array<double, 5> theta{0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 25> cov{};
    double p_cm{2.0};
    double p_mem{8.0};
    double sigma_res{0.1533};
    double paired_corr_scale{1.1};
    double reg_lambda{0.03};
    std::size_t n_samples{};
    std::size_t n_groups{};
    double train_mape_pct{};
    double group_loo_mape_pct{};
    bool converged{true};
    int iterations{};

    bool operator==(const CalibratedProfile&) const = default;
};

struct Prediction {
    double us{};
    double log_sigma{};
    std::array<double, 5> log_grad{};
};

struct Comparison {
    double pred_speedup{1.0};
    double log_margin{};
    double paired_log_sigma{};
    double effective_min_gain{};
    DecisionAction action{DecisionAction::Reject};
};

// Construct a K-tier StepDemand directly from a unified MemoryHierarchy.
// Applies conservative cumulative capacities, set-associative residency
// h_l = 1 / (1 + (W / M_{<=l})^kappa), active-domain bandwidth scaling,
// profile-calibrated Hockney saturation Q_{1/2}, and hit-weighted latency span.
[[nodiscard]] StepDemand step_from_hierarchy(
    const resources::MemoryHierarchy& hierarchy,
    double t_compute_us,
    double requested_bytes,
    double step_working_set_bytes,
    double program_working_set_bytes,
    double active_units,
    double launches = 1.0,
    double launch_base_us = 1.0,
    double k_steps = 0.0,
    double streams = 1.0,
    double grid_waves = 1.0,
    double hong_kung_outer_bytes = 0.0,
    double t_reduction_us = 0.0,
    double triton_wrapper_us = 0.0,
    LaunchRegime regime = LaunchRegime::GraphReplay,
    resources::CacheRegime cache_regime = resources::CacheRegime::Warm,
    double kappa = 4.0
);

[[nodiscard]] Prediction predict(const CalibratedProfile& model, const ProgramDemand& program);

[[nodiscard]] Comparison compare(
    const CalibratedProfile& model,
    const ProgramDemand& reference,
    const ProgramDemand& candidate,
    double z_threshold = 1.0
);

[[nodiscard]] CalibratedProfile fit_log_map(
    std::span<const ProgramDemand> programs,
    std::span<const double> observed_us,
    const FitOptions& options = {}
);

[[nodiscard]] double group_loo_mape(
    std::span<const ProgramDemand> programs,
    std::span<const double> observed_us,
    const FitOptions& options = {}
);
} // namespace proofline::calibration
