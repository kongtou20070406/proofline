#pragma once

#include "proofline/calibration.hpp"
#include "proofline/compiler.hpp"
#include "proofline/resources/capability.hpp"
#include "proofline/resources/memory_tier.hpp"
#include "proofline/resources/profile.hpp"

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::transformation::machine {

enum class Objective { Latency, Memory };

// Arithmetic varies by region. Bandwidth, topology, measured choices and
// the objective belong to the workload, not to an individual data type.
inline constexpr std::array<std::string_view, 4>
    accelerator_formats{"fp32", "fp16", "bf16", "fp64"};

struct Rate {
    double peak_flops{};
    std::size_t element_bytes{4};
    resources::Atom atom{};

    bool operator==(const Rate&) const = default;
};

// A deployment is a query against the program, never part of symbol identity.
// Rates are in FLOP/s or bytes/s. Observations describe the region per call;
// dispatch and one-off preparation are separate costs of the replacement.
struct Target {
    double peak_flops{}, bandwidth{}, launch_us{}, cache_bytes{}, shared_bytes{}, scalar_flops{},
        sfu_flops{};
    std::size_t sms{}, element_bytes{4}, reuse{1};
    double dispatch_us{};
    std::map<std::string, std::map<std::string, double>> measurements;
    double cache_bandwidth{};
    occupancy::Limits limits{};
    resources::Atom atom{};
    double dram_seconds{};
    double minimum_gain{}; // Fraction of reference latency, for model estimates only.
    std::map<std::string, std::string> choices;
    Objective objective{Objective::Latency};
    std::optional<double> memory_budget;
    std::map<std::string, std::map<std::string, double>> peak_measurements;
    // Sequential eager launches can run behind host submission. Capture
    // is a request setup cost, not one charge per token or model reuse.
    double host_launch_us{};
    std::optional<double> graph_capture_us;
    // Unified K-tier memory hierarchy and optional 5-DOF Log-MAP L2 calibration.
    // Legacy pricing stays untouched unless ktier_model is enabled or calibration
    // / explicit memory tiers are provided.
    resources::MemoryHierarchy memory_hierarchy;
    std::optional<calibration::CalibratedProfile> calibration;
    bool ktier_model{false};
    bool explicit_hierarchy{false};
    resources::CacheRegime cache_regime{resources::CacheRegime::Warm};
    double triton_wrapper_us{};
    double uncertainty_z{};
    double q_half_bytes{};
    bool eager{false};
    std::map<std::string, Rate, std::less<>> formats{};

    bool operator==(const Target&) const = default;
};

// One immutable price book per query. Only hardware rates and calibration
// project to other formats. Site observations and pins stay on the
// borrowed primary target used for selection. A missing rate leaves
// the region open to structural planning with nominal(dtype) storage.
class FormatTargets {
public:
    FormatTargets(const Target* target, std::string_view primary_dtype);
    [[nodiscard]] const Target* resolve(std::string_view dtype) const;

private:
    struct Cache;
    const Target* target_;
    std::string primary_;
    std::shared_ptr<const Cache> cache_;
};

[[nodiscard]] bool uses_ktier(const Target& target) noexcept;
[[nodiscard]] resources::MemoryHierarchy resolved_hierarchy(const Target& target);
[[nodiscard]] calibration::CalibratedProfile resolved_calibration(const Target& target);

[[nodiscard]] Target
from_profile(const resources::ResourceProfile& profile, std::string_view dtype, bool eager = false);

// Logical storage remains known even when the execution rates are open.
[[nodiscard]] const Target& nominal(std::string_view dtype);

// work counts useful arithmetic. Tile padding, wave occupancy and traffic
// determine us. Scratch is the peak per-workgroup fast-memory requirement.
struct Cost {
    double work{}, sfu_ops{}, bytes{}, scratch{}, us{}, setup_us{}, occupancy{1};
    std::size_t launches{};
    std::optional<double> peak_bytes; // Live temporary device storage, excluding common outputs.
    double retained_bytes{};          // New persistent storage already included in peak_bytes.
    // Private forward tape at the boundary with backward, for a training region.
    std::optional<double> saved_activation_bytes{};
    // Optional per-step K-tier physical demand and predictive log-std (populated in K-tier mode).
    std::optional<calibration::ProgramDemand> demand;
    double log_sigma{};
    bool operator==(const Cost&) const = default;
};

[[nodiscard]] Cost estimate(const Target& target, Cost demand);
[[nodiscard]] Cost sequence(Cost first, const Cost& next);
[[nodiscard]] Cost
gemm(const Target& target, std::size_t m, std::size_t k, std::size_t n, std::size_t batch = 1);

// Availability is a property of the implementation; preference is a
// property of the query. A forced provider can still use a library.
enum class Library { None, Available, Preferred };

struct Variant {
    std::string name;
    Cost cost;
    std::optional<double> measured_us;
    bool legal{true};
    std::string reason;
    std::optional<double> score_us;
    bool pareto{};
    std::optional<double> measured_peak_bytes;
    std::optional<bool> feasible;
    bool modeled{true}; // A known zero-cost elimination differs from an unpriced symbolic kernel.
    std::optional<calibration::DecisionAction> action;
    std::optional<double> paired_log_sigma;
    std::optional<double> effective_min_gain;
    // Relative to the reference on this cut only; never a time estimate.
    std::optional<double> structural_gain;
    // Eligible single-call implementations outrank untimed replacements
    // of the very same cut when automatic provider selection is requested.
    Library library{};
    // A published implementation can have an established site-specific
    // name while its strategy is addressed independently of the frontend.
    std::string physical_name{};

    [[nodiscard]] bool
    prefers_library() const {
        return library == Library::Preferred;
    }

    void
    set_library(bool single_call, bool automatic) {
        library = !single_call ? Library::None
                  : automatic  ? Library::Preferred
                               : Library::Available;
    }
};

struct Decision {
    std::string site;
    std::vector<Variant> variants;
    std::size_t selected{};
    bool requested{};
    std::string reason;
    std::optional<calibration::DecisionAction> action;
    std::optional<double> paired_log_sigma;
    std::optional<double> effective_min_gain;
};

// All local and joint latency decisions apply the same calibrated margin.
// Paired device observations bypass model uncertainty.
[[nodiscard]] double
required_gain(const Target&, const Variant& reference, const Variant& replacement);

[[nodiscard]] inline std::optional<double>
peak(const Variant& variant) {
    return variant.measured_peak_bytes ? variant.measured_peak_bytes : variant.cost.peak_bytes;
}

// The first variant is the reference. Keep paired measurements in their
// own comparison domain rather than comparing wall time to a roofline.
[[nodiscard]] bool has_paired_times(std::span<const Variant>);
[[nodiscard]] Decision choose(
    const Target& target,
    std::string site,
    std::vector<Variant> variants,
    std::optional<std::string_view> requested = {}
);

struct ChainChoice {
    Decision decision;
    compiler::ChainPlan plan;
};

// Products name adjacent intervals in the original operand order. The
// optimized plan uses compiler::ChainPlan's executable input/step slots.
[[nodiscard]] ChainChoice plan_chain(
    const Target& target,
    std::string site,
    std::span<const compiler::Dimension> dimensions,
    std::span<const compiler::Edge> original_steps,
    const compiler::ChainPlan& work_optimum,
    std::size_t batch = 1
);

// For two products with constructor-dependent extents, emit a shape-only
// specialization query. left records the original association on ties.
[[nodiscard]] std::string
chain_dispatch(std::string_view name, const Target* target, std::string_view site = {});

} // namespace proofline::transformation::machine
