#include "proofline/transformation/specialization.hpp"
#include "proofline/calibration.hpp"
#include "proofline/resources/memory_tier.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace proofline::transformation {
namespace {

void
require_cost(double value, const char* message) {
    if (!(value >= 0. && std::isfinite(value))) {
        throw std::invalid_argument(message);
    }
}

struct Sample {
    kernels::Guard guard;
    double weight{};
    double baseline{};
    double candidate{};
    bool all_observed{true};
};

struct Offer {
    const InputShape* shape;
    const Sample* sample;
    double saving;
};

double
l2_hit_prob(double ws_bytes, double cache_bytes) {
    if (!(cache_bytes > 0.0 && std::isfinite(cache_bytes)) || ws_bytes <= 0.0)
        return 0.0;
    const double r = ws_bytes / cache_bytes;
    const double r2 = r * r;
    return 1.0 / (1.0 + r2 * r2);
}

// Conservative default cold paired log-uncertainty (calibrated empirically on Klee 15-shape
// LOSO-CV: sigma_pair = 0.1685 -> z=1.0 requires >= 15.5% modeled gain over reference).
constexpr double kColdUncertaintyZ = 1.0;
constexpr double kColdPairedLogSigma = 0.1685;

// Without paired timings, price both reference and emitted custom kernels through the
// unified K-tier L2 physics model (L2 residency, smooth L_2 compute-memory overlap,
// schedule/tile/precision efficiency, active-SM L2 throttling, K-loop latency span,
// eager Triton Python wrapper overhead, and conservative uncertainty gating).
Portfolio
select(
    const kernels::KernelSpec& kernel,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    double total_weight,
    const resources::ResourceProfile* target
) {
    Portfolio plan{
        {},
        {},
        {},
        {},
        {},
        policy.hot_threshold,
        policy.mode != Specialize::Aot,
        policy.max_variants
    };
    kernels::Guard generic = kernels::plan_kernel(kernel, {});
    if (!generic.supported) {
        plan.reason = generic.reason;
        return plan;
    }
    const bool is_gemm = kernel.family == "gemm";
    const bool is_triton = kernel.backend == "triton";
    const std::size_t epilogue_ops = static_cast<std::size_t>(
        std::count_if(kernel.ops.begin(), kernel.ops.end(), [](const std::string& op) {
            return op != "constant";
        })
    );
    const std::size_t base_steps = kernel.family == "layernorm"                                 ? 7
                                   : (kernel.family == "rmsnorm" || kernel.family == "softmax") ? 5
                                                                                                : 0;
    const std::size_t steps = std::max<std::size_t>(1, epilogue_ops + base_steps);

    double elem_bytes = target ? target->storage_bytes(kernel.dtype) : 0.;
    if (!(std::isfinite(elem_bytes) && elem_bytes > 0.))
        elem_bytes = kernel.dtype == "fp32" ? 4. : 2.;
    const double peak_flops = target ? target->peak_flops(kernel.dtype) : 0.;
    const double scalar_flops =
        target ? target->peak_flops("fp32") : peak_flops;
    const double l2_bytes = target ? target->cache_capacity() : 0.;
    const double l2_bw =
        (target && target->cache_bandwidth() > 0.) ? target->cache_bandwidth() : 2.5 * policy.bandwidth;
    const double sms = target ? std::max(1.0, target->device().sms) : 1.0;
    const std::string arch = target ? target->device().architecture : std::string{};
    const double q_half = target ? target->device().q_half_bytes : 0.0;

    // Eager Triton Python _Dispatch guard + launcher overhead (absent inside CUDA graphs where launch_us < 5 us).
    const double triton_wrap_us =
        (is_triton && policy.launch_us >= 5.0) ? (0.35 * policy.launch_us) : 0.0;

    // Zero-shot K-tier physical prior (theta = 0, p_cm = 2.0, p_mem = 8.0).
    const calibration::CalibratedProfile cold_model{};
    const double cold_min_gain = 1.0 - std::exp(-kColdUncertaintyZ * kColdPairedLogSigma);

    std::map<InputShape, Sample> samples;
    for (const Scenario& row : scenarios) {
        if (row.weight == 0)
            continue;
        auto [it, inserted] = samples.try_emplace(row.shape);
        Sample& sample = it->second;
        if (inserted)
            sample.guard = kernels::plan_kernel(kernel, row.shape);
        double elements = 1.;
        for (const auto extent : row.shape)
            elements *= static_cast<double>(extent);
        double default_baseline = 0.;
        double default_candidate = 0.;

        if (is_gemm) {
            const double k = static_cast<double>(row.shape.back());
            const double m = k > 0. ? elements / k : 0.;
            const double n = k;
            const double block = static_cast<double>(std::max(16, sample.guard.block));
            const double gemm_flops = 2. * m * n * k;
            const double gemm_bytes = (m * k + k * n + m * n) * elem_bytes;
            const double h_gemm = l2_hit_prob(gemm_bytes, l2_bytes);

            // 1. Reference: vendor library cuBLAS GEMM + separate epilogue ops (with K-tier L2 residency).
            calibration::ProgramDemand ref_prog;
            {
                calibration::StepDemand cublas_step;
                cublas_step.t_compute_us =
                    (std::isfinite(peak_flops) && peak_flops > 0.)
                        ? (gemm_flops / (0.85 * peak_flops)) * 1e6
                        : 0.;
                const double dram_sat =
                    q_half > 0.0 ? (q_half / policy.bandwidth) * 1e6 * (1.0 - h_gemm) : 0.0;
                cublas_step.tier_t_us[1] = (gemm_bytes / l2_bw) * 1e6;
                cublas_step.tier_t_us[2] =
                    dram_sat + (gemm_bytes * (1.0 - h_gemm) / policy.bandwidth) * 1e6;
                cublas_step.launches = 1.0;
                cublas_step.launch_base_us = policy.launch_us;
                ref_prog.steps.push_back(cublas_step);

                const double epi_bytes = 2. * elem_bytes * m * n;
                const double h_epi = l2_hit_prob(epi_bytes, l2_bytes);
                for (std::size_t e = 0; e < epilogue_ops; ++e) {
                    calibration::StepDemand epi_step;
                    epi_step.tier_t_us[1] = (epi_bytes / l2_bw) * 1e6;
                    epi_step.tier_t_us[2] = (epi_bytes * (1.0 - h_epi) / policy.bandwidth) * 1e6;
                    epi_step.launches = 1.0;
                    epi_step.launch_base_us = policy.launch_us;
                    ref_prog.steps.push_back(epi_step);
                }
            }
            default_baseline = calibration::predict(cold_model, ref_prog).us;

            // 2. Candidate: emitted fixed square-tile GEMM (emit_triton.cpp / emit_cuda.cpp):
            //    accounts for wave quantization, tile arithmetic-intensity ratio (block/128),
            //    issue efficiency, input_precision='ieee' / sm70-sm75 FP16 scalar fallback,
            //    uncoalesced transposed-B loads, active-SM L2 throttling, K-loop span, and
            //    eager Triton Python wrapper overhead.
            calibration::ProgramDemand cand_prog;
            {
                const bool sm7x_fp16 =
                    (arch == "sm70" || arch == "sm75") && kernel.dtype == "fp16";
                const bool scalar_fallback =
                    !is_triton || kernel.dtype == "fp32" || sm7x_fp16;
                const double f_cand =
                    (scalar_fallback && std::isfinite(scalar_flops) && scalar_flops > 0.)
                        ? scalar_flops
                        : peak_flops;
                const double rows = std::max(1.0, std::ceil(m / block));
                const double cols = std::max(1.0, std::ceil(n / block));
                const double ctas = rows * cols;
                const double waves = std::max(1.0, std::ceil(ctas / sms));
                const double act_sm = std::clamp(ctas / sms, 1.0 / sms, 1.0);
                const double k_steps = std::max(1.0, std::ceil(k / block));
                const double padded_work = 2.0 * waves * sms * block * block * (k_steps * block);

                const double tile_ai = std::min(1.0, block / 128.0);
                const double issue_eff = block <= 32.0 ? 0.78 : (block <= 64.0 ? 0.94 : 1.0);
                const double uncoal_pen =
                    (sm7x_fp16 && block <= 64.0) ? 4.0 : (k >= 128.0 ? 1.8 : 1.0);

                calibration::StepDemand triton_step;
                triton_step.t_compute_us =
                    (std::isfinite(f_cand) && f_cand > 0.)
                        ? (padded_work / (f_cand * tile_ai * issue_eff)) * 1e6 * uncoal_pen
                        : 0.0;
                const double q_l2_req = (m * k * cols + k * n * rows + m * n) * elem_bytes;
                triton_step.tier_t_us[1] = (q_l2_req / (l2_bw * act_sm)) * 1e6;
                const double dram_sat =
                    q_half > 0.0 ? (q_half / policy.bandwidth) * 1e6 * (1.0 - h_gemm) : 0.0;
                triton_step.tier_t_us[2] =
                    dram_sat + (gemm_bytes * (1.0 - h_gemm) / policy.bandwidth) * 1e6;
                const double tau_eff_us = h_gemm * 0.090 + (1.0 - h_gemm) * 0.300;
                triton_step.t_span_us = k_steps * tau_eff_us / std::max(1.0, ctas / sms);
                triton_step.launches = 1.0;
                triton_step.launch_base_us = policy.launch_us;
                triton_step.triton_wrapper_us = triton_wrap_us;
                cand_prog.steps.push_back(triton_step);
            }
            default_candidate = calibration::predict(cold_model, cand_prog).us;
        } else {
            const double stream_bytes = 2. * elem_bytes * elements;
            const double h_l2 = l2_hit_prob(stream_bytes, l2_bytes);
            calibration::StepDemand op_step;
            op_step.tier_t_us[1] = (stream_bytes / l2_bw) * 1e6;
            op_step.tier_t_us[2] = (stream_bytes * (1.0 - h_l2) / policy.bandwidth) * 1e6;
            op_step.launches = 1.0;
            op_step.launch_base_us = policy.launch_us;

            calibration::ProgramDemand ref_prog;
            ref_prog.steps.assign(steps, op_step);
            default_baseline = calibration::predict(cold_model, ref_prog).us;

            calibration::ProgramDemand cand_prog;
            op_step.triton_wrapper_us = triton_wrap_us;
            cand_prog.steps.push_back(op_step);
            default_candidate = calibration::predict(cold_model, cand_prog).us;
        }

        const double weight = row.weight / total_weight;
        if ((!row.reference_us && !std::isfinite(default_baseline))
            || (!row.kernel_us && !std::isfinite(default_candidate)))
            throw std::invalid_argument("scenario cost exceeds representable range");
        sample.weight += weight;
        sample.baseline += row.reference_us.value_or(default_baseline) * weight;
        sample.candidate += row.kernel_us.value_or(default_candidate) * weight;
        sample.all_observed &= (row.reference_us.has_value() && row.kernel_us.has_value());
    }
    if (!samples.empty()) {
        // Marginal gains are additive for disjoint guards. Rank *net*
        // expected savings; charge the global dispatch cost only once.
        // Unobserved (cold-modeled) replacements must clear the conservative
        // uncertainty margin (z=1.0) so borderline regressions stay on reference.
        std::vector<Offer> offers;
        offers.reserve(samples.size());
        double baseline = 0.;
        const double setup = policy.setup_us / static_cast<double>(policy.reuse);
        double expected = policy.dispatch_us;
        for (const auto& [shape, sample] : samples) {
            baseline += sample.baseline;
            const double saving = sample.baseline - sample.candidate - setup;
            const double required_saving =
                sample.all_observed ? 0.0 : (sample.baseline * cold_min_gain);
            if (sample.guard.supported && saving > required_saving) {
                offers.push_back({&shape, &sample, saving});
            } else {
                expected += sample.baseline;
                plan.excluded_shapes.push_back(shape);
            }
        }
        std::stable_sort(offers.begin(), offers.end(), [](const Offer& a, const Offer& b) {
            if (a.saving != b.saving)
                return a.saving > b.saving;
            return a.sample->weight > b.sample->weight;
        });

        double gain = 0.;
        for (const Offer& offer : offers) {
            if (plan.variants.size() == policy.max_variants) {
                expected += offer.sample->baseline;
                plan.excluded_shapes.push_back(*offer.shape);
                continue;
            }
            plan.variants.push_back({*offer.shape, offer.sample->guard});
            expected += offer.sample->candidate + setup;
            gain += offer.saving;
        }
        plan.baseline_us = baseline;
        plan.expected_us = baseline;
        if (plan.variants.empty() || gain <= policy.dispatch_us) {
            plan.variants.clear();
            if (!policy.max_variants)
                plan.reason = "specialization budget is zero";
            else if (samples.size() == 1 && !samples.begin()->second.guard.supported)
                plan.reason = samples.begin()->second.guard.reason;
            else
                plan.reason = "reference preferred after guard, setup and workload costs";
            return plan;
        }
        plan.expected_us = expected;
    }
    if (samples.empty() && is_gemm) {
        plan.reason = epilogue_ops == 0
                          ? "bare GEMM without timings defers to incumbent cuBLAS"
                          : "unshaped GEMM without timings defers to incumbent cuBLAS";
        return plan;
    }
    if (policy.dynamic && policy.max_variants)
        plan.variants.push_back({{}, std::move(generic)});
    if (plan.variants.empty())
        plan.reason = policy.max_variants ? "static specialization requires example shapes"
                                          : "specialization budget is zero";
    return plan;
}
} // namespace

std::vector<Portfolio>
plan_specializations(
    std::span<const kernels::KernelSpec> kernels,
    std::span<const Scenario> scenarios,
    const DispatchPolicy& policy,
    const resources::ResourceProfile* target
) {
    if (!(std::isfinite(policy.bandwidth) && policy.bandwidth > 0))
        throw std::invalid_argument("bandwidth must be finite and positive");
    require_cost(policy.launch_us, "invalid launch_us");
    require_cost(policy.dispatch_us, "invalid dispatch_us");
    require_cost(policy.setup_us, "invalid setup_us");
    if (!policy.reuse || !policy.hot_threshold)
        throw std::invalid_argument("reuse and hot_threshold must be positive");
    double total_weight = 0.;
    for (const Scenario& row : scenarios) {
        if (row.shape.empty()
            || std::any_of(row.shape.begin(), row.shape.end(), [](auto n) { return n < 0; }))
            throw std::invalid_argument(
                "scenario requires an input shape with nonnegative dimensions"
            );
        require_cost(row.weight, "invalid scenario weight");
        if (row.reference_us)
            require_cost(*row.reference_us, "invalid reference_us");
        if (row.kernel_us)
            require_cost(*row.kernel_us, "invalid kernel_us");
        total_weight += row.weight;
    }
    if (!scenarios.empty() && (!std::isfinite(total_weight) || total_weight <= 0.))
        throw std::invalid_argument("scenario weights must have a finite positive sum");
    std::vector<Portfolio> result;
    result.reserve(kernels.size());
    for (const kernels::KernelSpec& kernel : kernels) {
        Portfolio plan = select(kernel, scenarios, policy, total_weight, target);
        if (target && !plan.variants.empty()) {
            // Precision and opcode family fix the ISA floor for every shape.
            plan.reason = kernels::target_restriction(*target, plan.variants.front().guard);
            if (!plan.reason.empty()) {
                plan.variants.clear();
                plan.expected_us = plan.baseline_us;
            }
        }
        result.push_back(std::move(plan));
    }
    return result;
}
} // namespace proofline::transformation
