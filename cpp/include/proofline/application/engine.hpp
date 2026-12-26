#pragma once

#include <proofline/kernels/kernel_catalog.hpp>
#include <proofline/performance/analysis.hpp>
#include <proofline/planning/catalog.hpp>
#include <proofline/resources/catalog.hpp>
#include <proofline/transformation/dispatch_source.hpp>
#include <proofline/transformation/rewrites.hpp>
#include <proofline/transformation/specialization.hpp>

#include <functional>
#include <stdexcept>

namespace proofline {

// Multiple sites may share a shape distribution and an amortization horizon.
// A user profile describes observations, never a proof of runtime applicability.
struct Workload {
    std::vector<transformation::Scenario> scenarios;
    double dispatch_us{};
    double setup_us{};
    std::size_t reuse{1};
    std::size_t max_variants{8};
    std::size_t hot_threshold{4};
};

struct KernelSite {
    std::string name;
    kernels::KernelProgram program;
    std::size_t workload{};
};

struct CompilationRequest {
    std::vector<KernelSite> sites;
    std::vector<Workload> workloads{{}};
    kernels::Backend backend{kernels::Backend::Triton};
    std::string dtype{"fp32"};
    std::string semantics{"exact"};
    transformation::Specialize mode{transformation::Specialize::Aot};
    bool dynamic{true};
    bool autograd{false};
};

struct KernelOptions {
    kernels::Backend backend{kernels::Backend::Triton};
    std::string dtype{"fp32"};
    std::string semantics{"exact"};
    Workload workload;
    transformation::Specialize mode{transformation::Specialize::Aot};
    bool dynamic{true};
    bool autograd{false};
};

struct Compilation {
    std::string target_revision;
    // One entry per site in input order. Even an unprofitable candidate has
    // a decision and a reason; the host retains the reference implementation.
    std::vector<transformation::Portfolio> decisions;
    // One importable helper containing dispatch_<site name> for accepted sites.
    std::string source;
};

class Cancelled : public std::runtime_error {
public:
    Cancelled()
        : std::runtime_error("Compilation cancelled") {}
};

// The callback is invoked at workload boundaries, never per candidate.
using Progress = std::function<bool(std::size_t completed_sites, std::size_t total_sites)>;

// A target-scoped application facade. No mutable global current device, Python
// handle or borrowed tensor survives preparation. Every invocation owns its scratch.
class Engine {
public:
    explicit Engine(std::string_view target);
    explicit Engine(resources::ResourceProfile target);

    [[nodiscard]] const resources::ResourceProfile&
    target() const& noexcept {
        return target_;
    }

    [[nodiscard]] resources::ResourceProfile
    target() && noexcept {
        return std::move(target_);
    }

    [[nodiscard]] kernels::GemmPlanner gemm(std::string_view format = {}) const;

    [[nodiscard]] performance::Analysis analyze(
        const graph::Plan& plan,
        std::string_view format,
        graph::Phase phase = graph::Phase::Forward,
        double sram_ratio = performance::builtin_sram_ratio()
    ) const;

    [[nodiscard]] performance::TraceCheck check(
        const stages::Trace& trace,
        std::string_view format,
        const stages::Policy& policy = performance::builtin_stage_policy(),
        std::optional<std::string> trace_error = {}
    ) const;

    [[nodiscard]] static transformation::rewrites::RewritePlan optimize(
        const semantics::Region& region,
        std::span<const transformation::rewrites::Traits> traits,
        const transformation::rewrites::RewritePolicy& policy = {}
    );

    [[nodiscard]] Compilation
    compile(const CompilationRequest& request, const Progress& progress = {}) const;

    [[nodiscard]] kernels::KernelArtifact
    compile(const kernels::KernelProgram& program, KernelOptions options = {}) const;

    [[nodiscard]] planning::deployment::Fit
    fit(const planning::ModelShape& model,
        planning::deployment::Count devices,
        std::string_view format,
        double hourly_usd,
        planning::deployment::Scenario scenario = planning::deployment::builtin_scenario(),
        std::span<const planning::deployment::Offer> comparisons = {}) const;

private:
    resources::ResourceProfile target_;
};
} // namespace proofline
