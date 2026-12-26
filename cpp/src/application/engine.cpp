#include "proofline/application/engine.hpp"

#include <unordered_set>
#include <utility>

namespace proofline {

Engine::Engine(std::string_view target)
    : Engine(resources::builtin_target(target)) {}

Engine::Engine(resources::ResourceProfile target)
    : target_(std::move(target)) {}

kernels::GemmPlanner
Engine::gemm(std::string_view format) const {
    return kernels::builtin_gemm(target_, format);
}

performance::Analysis
Engine::analyze(
    const graph::Plan& plan,
    std::string_view format,
    graph::Phase phase,
    double sram_ratio
) const {
    return performance::analyze(plan, performance::dag_target(target_, format), phase, sram_ratio);
}

performance::TraceCheck
Engine::check(
    const stages::Trace& trace,
    std::string_view format,
    const stages::Policy& policy,
    std::optional<std::string> trace_error
) const {
    return performance::check(
        trace,
        performance::stage_target(target_, format),
        policy,
        std::move(trace_error)
    );
}

transformation::rewrites::RewritePlan
Engine::optimize(
    const semantics::Region& region,
    std::span<const transformation::rewrites::Traits> traits,
    const transformation::rewrites::RewritePolicy& policy
) {
    return transformation::rewrites::plan_rewrites(region, traits, policy);
}

Compilation
Engine::compile(const CompilationRequest& request, const Progress& progress) const {
    const std::size_t count = request.sites.size();
    std::vector<std::vector<std::size_t>> cohorts(request.workloads.size());
    std::unordered_set<std::string_view> names;
    for (std::size_t i = 0; i < count; ++i) {
        const KernelSite& site = request.sites[i];
        if (!names.emplace(site.name).second)
            throw std::invalid_argument("Duplicate kernel site: " + site.name);
        const std::size_t index = site.workload;
        if (index >= cohorts.size())
            throw std::invalid_argument(
                "Kernel site " + std::to_string(i) + ": unknown workload " + std::to_string(index)
            );
        cohorts[index].push_back(i);
    }

    Compilation result{target_.revision(), {}, {}};
    result.decisions.resize(count);
    std::size_t complete = 0;
    for (std::size_t index = 0; index < cohorts.size(); ++index) {
        const std::vector<std::size_t>& members = cohorts[index];
        if (members.empty())
            continue;
        if (progress && !progress(complete, count))
            throw Cancelled();
        const Workload& work = request.workloads[index];
        const transformation::DispatchPolicy policy{
            request.mode,
            request.dynamic,
            target_.bandwidth(),
            target_.eager_seconds() * 1e6,
            work.dispatch_us,
            work.setup_us,
            work.reuse,
            work.max_variants,
            work.hot_threshold
        };
        std::vector<kernels::KernelSpec> kernels;
        kernels.reserve(members.size());
        for (const std::size_t site : members)
            kernels.push_back(
                kernels::kernel_spec(
                    request.sites[site].program,
                    request.backend,
                    request.dtype,
                    request.semantics
                )
            );
        std::vector<transformation::Portfolio> rows;
        try {
            rows = transformation::plan_specializations(kernels, work.scenarios, policy, &target_);
        } catch (const std::invalid_argument& issue) {
            throw std::invalid_argument("Workload " + std::to_string(index) + ": " + issue.what());
        }
        for (std::size_t i = 0; i < members.size(); ++i) {
            const KernelSite& site = request.sites[members[i]];
            transformation::Portfolio& decision = result.decisions[members[i]];
            decision = std::move(rows[i]);
            if (decision.variants.empty())
                continue;
            if (request.autograd
                && (request.backend != kernels::Backend::Triton
                    || !kernels::supports_autograd(site.program))) {
                decision.variants.clear();
                decision.expected_us = decision.baseline_us;
                decision.reason =
                    "training mode omits forward-only kernel without analytic backward";
                continue;
            }
            const kernels::KernelArtifact fragment = transformation::emit_dispatch_site(
                site.program,
                request.backend,
                request.dtype,
                request.semantics,
                decision,
                request.mode,
                site.name,
                request.autograd
            );
            if (!fragment.guard.supported)
                throw std::logic_error(
                    "Cannot emit selected site " + site.name + ": " + fragment.guard.reason
                );
            if (result.source.empty())
                result.source = kernels::kernel_preamble(request.backend);
            result.source += "\n\n";
            result.source += fragment.source;
        }
        complete += members.size();
    }
    if (progress)
        progress(count, count);
    return result;
}

kernels::KernelArtifact
Engine::compile(const kernels::KernelProgram& program, KernelOptions options) const {
    CompilationRequest request;
    request.sites.push_back({"region", program});
    request.workloads.front() = std::move(options.workload);
    request.mode = options.mode;
    request.dynamic = options.dynamic;
    request.autograd = options.autograd;
    request.backend = options.backend;
    request.dtype = std::move(options.dtype);
    request.semantics = std::move(options.semantics);
    Compilation result = compile(request);
    const transformation::Portfolio& plan = result.decisions.front();
    if (plan.variants.empty()) {
        kernels::Guard declined{};
        declined.reason = plan.reason;
        return {std::move(declined), {}};
    }
    result.source += "\nrun = dispatch_region\n";
    return {plan.variants.front().guard, std::move(result.source)};
}

planning::deployment::Fit
Engine::fit(
    const planning::ModelShape& model,
    planning::deployment::Count devices,
    std::string_view format,
    double hourly_usd,
    planning::deployment::Scenario scenario,
    std::span<const planning::deployment::Offer> comparisons
) const {
    return planning::deployment::fit(
        target_,
        model,
        devices,
        format,
        hourly_usd,
        scenario,
        comparisons
    );
}
} // namespace proofline
