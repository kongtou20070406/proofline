#include "machine_tiles.hpp"

#include "proofline/graph.hpp"
#include "proofline/kernels/kernel_catalog.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace proofline::transformation::machine {
namespace {
using occupancy::Count;

// One legal K depth and one allocation per output tile give the chain solver
// a small envelope without running the exhaustive schedule search at each split.
std::optional<Tile>
allocate(
    const Target& target,
    const kernels::GemmPolicy& policy,
    Count m,
    Count n,
    Count k,
    Count stages,
    std::span<const Count> warp_counts,
    std::size_t shared_bytes = 0
) {
    const auto& limits = target.limits;
    // The CUDA scalar tile widens before staging and pads its transposed
    // panel. Off-chip traffic still uses the original dtype.
    const double element = shared_bytes ? sizeof(float) : target.element_bytes;
    const double scratch = shared_bytes ? shared_bytes : (double(m) + n) * k * stages * element;
    const double capacity = target.shared_bytes > 0 ? target.shared_bytes : limits.smem_per_sm;
    if ((capacity > 0 && scratch > capacity)
        || (limits.smem_per_cta > 0 && scratch > limits.smem_per_cta))
        return {};
    const double area = double(m) * n;
    double issue = 1.;
    for (const auto& [bound, rate] : policy.issue_by_area) {
        if (area <= bound) {
            issue = rate;
            break;
        }
    }
    if (stages > 1) {
        for (const auto& [bound, rate] : policy.loop_by_bytes) {
            if (k * element < bound) {
                issue *= rate;
                break;
            }
        }
    }
    Tile tile{double(m), double(n), double(k), issue, scratch, 0., 0., double(stages)};
    if (!limits.supported) {
        tile.resident = capacity > 0 ? std::floor(capacity / scratch) : 1.;
        tile.occupancy = 1.;
        return tile;
    }
    const double fragment =
        (double(m) + n) * std::min(k, policy.registers.fragment_k) * element / sizeof(float);
    for (const Count warps : warp_counts) {
        const Count threads = warps * limits.warp_size;
        const Count registers =
            policy.registers.base
            + static_cast<Count>(std::ceil(area / threads) + std::ceil(fragment / threads));
        const occupancy::Result allocation =
            occupancy::evaluate(limits, {registers, threads, scratch});
        if (allocation.infeasible)
            continue;
        // A lower warp count can put more outstanding panels on one SM.
        const double resident = std::min<double>(
            allocation.resident_ctas,
            std::floor(capacity / allocation.allocated_smem)
        );
        const double active = resident * allocation.warps_per_cta / limits.max_warps;
        if (resident > tile.resident || (resident == tile.resident && active > tile.occupancy)) {
            tile.resident = resident;
            tile.occupancy = active;
        }
    }
    if (tile.resident == 0)
        return {};
    return tile;
}

void
memory(Tiles& result, const Target& target, const kernels::GemmPolicy& policy) {
    result.cache_capacity = target.cache_bytes * policy.locality.capacity_fraction;
    // Same fallback hierarchy as the bundled GEMM schedule catalog.
    result.cache_rate =
        target.cache_bandwidth > 0 ? target.cache_bandwidth : 2.5 * target.bandwidth;
    result.bandwidth_floor = policy.bandwidth_floor;
    result.workspace_limit = target.cache_bytes * policy.workspace_fraction;
}

} // namespace

Tiles
tiles(const Target& target) {
    Tiles result;
    if (!(target.peak_flops > 0 && target.bandwidth > 0 && target.element_bytes))
        return result;
    const auto& policy = kernels::builtin_gemm_policy();
    memory(result, target, policy);

    const Count atom_k = std::max<Count>(1, target.atom.k);
    const auto block =
        std::ranges::find_if(policy.block_k, [atom_k](Count depth) { return depth % atom_k == 0; });
    const Count depth = block == policy.block_k.end() ? atom_k : *block;
    result.depth = depth;
    // At least a warp's worth of full panels per partition amortizes the
    // second launch. A single microtile uses the library's tiny-output path.
    const Count warp = target.limits.warp_size > 0 ? target.limits.warp_size : 32;
    result.split_depth = double(depth) * warp;
    result.max_split_waves = policy.max_split_waves;
    result.splits.assign(policy.split_k.begin(), policy.split_k.end());
    result.short_k.reserve(policy.tiles.size());
    result.long_k.reserve(policy.tiles.size());
    const auto append = [&](Count m, Count n) {
        const auto single = allocate(target, policy, m, n, depth, 1, policy.warps);
        if (!single)
            return;
        result.short_k.push_back(*single);
        result.long_k.push_back(
            allocate(target, policy, m, n, depth, 2, policy.warps).value_or(*single)
        );
        if (result.short_k.size() == 1 || double(m) * n < result.split_output) {
            result.split_output = double(m) * n;
            result.panel_rows = m;
        }
    };
    const Count rows = std::max<Count>(1, target.atom.m);
    const Count cols = std::max<Count>(1, target.atom.n);
    bool aligned = false;
    for (const auto& [m, n] : policy.tiles) {
        if (m % rows == 0 && n % cols == 0) {
            aligned = true;
            append(m, n);
        }
    }
    // A wide systolic array can exceed every GPU tile in the catalog.
    // Its natural issue unit is then one whole array, still subject to scratch.
    if (!aligned)
        append(rows, cols);
    return result;
}

namespace {

enum class Family { Library, FixedScalar, FixedMatrix };

Cost
price(
    const Target& target,
    const Tiles& candidates,
    std::span<const Tile> domain,
    Family family,
    double peak,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch
) {
    if (!m || !n || !batch)
        return {.peak_bytes = 0.};
    const double work = 2. * batch * m * k * n;
    const double scale = double(batch) * target.element_bytes;
    const double a = scale * m * k, b = scale * k * n, c = scale * m * n;
    const double compulsory = a + b + c;
    Cost best{.work = work, .bytes = compulsory, .launches = 1, .peak_bytes = 0.};
    if (!(target.peak_flops > 0 && target.bandwidth > 0 && target.element_bytes))
        return best;
    // GEMV, rank-one updates and the zero-depth fill use a streaming route.
    const double scalar_rate = target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    const bool ktier = uses_ktier(target);
    if (ktier) {
        const auto hierarchy = resolved_hierarchy(target);
        const auto cal = resolved_calibration(target);
        const auto base_regime = target.eager ? calibration::LaunchRegime::EagerHost
                                              : calibration::LaunchRegime::GraphReplay;
        if (family == Family::Library && (m == 1 || n == 1 || k <= 1)) {
            const calibration::StepDemand step = calibration::step_from_hierarchy(
                hierarchy,
                1e6 * (work / scalar_rate),
                compulsory,
                compulsory,
                compulsory,
                0.,
                1.,
                target.launch_us,
                0.,
                1.,
                1.,
                0.,
                0.,
                0.,
                base_regime,
                target.cache_regime
            );
            calibration::ProgramDemand prog;
            prog.steps.push_back(step);
            const calibration::Prediction pred = calibration::predict(cal, prog);
            best.us = pred.us;
            best.log_sigma = pred.log_sigma;
            best.demand = std::move(prog);
            return best;
        }
        const double cache_bound = candidates.cache_capacity > 0
                                       ? graph::gemm_io(
                                             m,
                                             n,
                                             k,
                                             batch,
                                             target.element_bytes,
                                             compulsory,
                                             candidates.cache_capacity
                                         )
                                       : std::numeric_limits<double>::infinity();
        if (domain.empty()) {
            const double requested = c * (2. * k + 1.);
            best.bytes = std::min(requested, cache_bound);
            const calibration::StepDemand step = calibration::step_from_hierarchy(
                hierarchy,
                1e6 * (work / scalar_rate),
                requested,
                compulsory,
                compulsory,
                0.,
                1.,
                target.launch_us,
                0.,
                1.,
                1.,
                best.bytes,
                0.,
                0.,
                base_regime,
                target.cache_regime
            );
            calibration::ProgramDemand prog;
            prog.steps.push_back(step);
            const calibration::Prediction pred = calibration::predict(cal, prog);
            best.us = pred.us;
            best.log_sigma = pred.log_sigma;
            best.demand = std::move(prog);
            return best;
        }

        const double sms = std::max<std::size_t>(1, target.sms);
        const double bytes_per_sm = target.bandwidth * target.dram_seconds / sms;
        const double outputs = double(batch) * m * n;
        const double wrapper_us =
            (family != Family::Library && target.eager) ? target.triton_wrapper_us : 0.;
        const auto kernel_regime = (family != Family::Library && target.eager && wrapper_us > 0.)
                                       ? calibration::LaunchRegime::EagerTritonPython
                                       : base_regime;
        double fastest_us = std::numeric_limits<double>::infinity();
        const auto price_grid_ktier = [&](double split) {
            const double steps = std::ceil(k / (split * candidates.depth));
            const double compute_wave = 2. * sms * steps * candidates.depth / peak;
            double workspace = 0., spill = 0.;
            std::optional<calibration::StepDemand> reduction_step;
            if (split > 1.) {
                workspace =
                    outputs * split * std::max<std::size_t>(sizeof(float), target.element_bytes);
                spill = workspace > candidates.workspace_limit ? workspace : 0.;
                reduction_step = calibration::step_from_hierarchy(
                    hierarchy,
                    1e6 * (outputs * (split - 1.) / scalar_rate),
                    workspace + c,
                    workspace + c,
                    workspace + c,
                    0.,
                    1.,
                    target.launch_us,
                    0.,
                    1.,
                    1.,
                    c + spill,
                    0.,
                    0.,
                    base_regime,
                    target.cache_regime
                );
                calibration::ProgramDemand red_prog;
                red_prog.steps.push_back(*reduction_step);
                if (calibration::predict(cal, red_prog).us >= fastest_us)
                    return;
            }
            for (const Tile& tile : domain) {
                const double rows = std::ceil(m / tile.m), cols = std::ceil(n / tile.n);
                const double grid = batch * rows * cols / sms;
                if (split > 1. && grid > candidates.max_split_waves)
                    continue;
                const double blocks_per_sm = grid * split;
                const double waves = std::ceil(blocks_per_sm);
                const double t_compute_us =
                    1e6 * (compute_wave * waves * tile.m * tile.n / tile.efficiency);
                const double requested = a * cols + b * rows + c;
                const double req_eff = split > 1. ? requested - c + workspace : requested;
                const double dram_hk = std::min(requested, cache_bound);
                const double hk_outer = split > 1. ? std::max(0., dram_hk - c + spill) : dram_hk;
                double fill = 1.;
                if (bytes_per_sm > 0.) {
                    const double panel =
                        (m / rows + n / cols) * std::min<double>(k, tile.k) * target.element_bytes;
                    const double inflight =
                        tile.stages * panel * std::min(blocks_per_sm, tile.resident);
                    fill = std::clamp(
                        inflight / bytes_per_sm,
                        candidates.bandwidth_floor * std::min(1., blocks_per_sm),
                        1.
                    );
                }
                const double streams =
                    family != Family::Library || m <= candidates.panel_rows ? tile.stages : 1.;
                const double active_sms = std::min(sms, batch * rows * cols * split);
                const double step_ws = compulsory + workspace;
                calibration::StepDemand main_step = calibration::step_from_hierarchy(
                    hierarchy,
                    t_compute_us,
                    req_eff,
                    step_ws,
                    step_ws,
                    active_sms,
                    1.,
                    target.launch_us,
                    steps,
                    streams,
                    std::max(1., grid),
                    hk_outer,
                    0.,
                    wrapper_us,
                    kernel_regime,
                    target.cache_regime
                );
                if (fill > 0. && fill < 1. && main_step.tier_t_us[2] > 0.)
                    main_step.tier_t_us[2] /= fill;
                if (family == Family::FixedScalar) {
                    // Fixed scalar-ALU GEMM loops serialize dependent L2 loads, span, and FMAs.
                    main_step.t_compute_us += main_step.t_span_us + main_step.tier_t_us[1];
                    main_step.t_span_us = 0.;
                    main_step.tier_t_us[1] = 0.;
                }
                calibration::ProgramDemand prog;
                prog.steps.push_back(main_step);
                if (reduction_step)
                    prog.steps.push_back(*reduction_step);
                const calibration::Prediction pred = calibration::predict(cal, prog);
                if (pred.us < fastest_us) {
                    fastest_us = pred.us;
                    best.bytes = dram_hk + 2. * spill;
                    best.scratch = tile.scratch;
                    best.occupancy = tile.occupancy * (blocks_per_sm / waves);
                    best.launches = split > 1. ? 2 : 1;
                    best.peak_bytes = workspace;
                    best.us = pred.us;
                    best.log_sigma = pred.log_sigma;
                    best.demand = std::move(prog);
                }
            }
        };
        price_grid_ktier(1.);
        if (double(m) * n > candidates.split_output
            && k >= candidates.split_depth
            && k % static_cast<std::size_t>(candidates.depth) == 0) {
            for (const std::size_t split : candidates.splits)
                if (k >= split * candidates.split_depth)
                    price_grid_ktier(split);
        }
        return best;
    }

    if (family == Family::Library && (m == 1 || n == 1 || k <= 1)) {
        best.us =
            target.launch_us + 1e6 * std::max(work / scalar_rate, compulsory / target.bandwidth);
        return best;
    }

    // The L2 roof charges every CTA request. HBM sees panel reuse up to the
    // fast-memory I/O bound, never more traffic than that tile actually issues.
    const double cache_bound = candidates.cache_capacity > 0
                                   ? graph::gemm_io(
                                         m,
                                         n,
                                         k,
                                         batch,
                                         target.element_bytes,
                                         compulsory,
                                         candidates.cache_capacity
                                     )
                                   : std::numeric_limits<double>::infinity();
    if (domain.empty()) {
        // Independent dot products can still run without shared memory.
        // They issue both input vectors for every output instead of
        // amortizing their reads across an entire thread block.
        const double requested = c * (2. * k + 1.);
        best.bytes = std::min(requested, cache_bound);
        const double seconds = std::max(
            {work / scalar_rate, best.bytes / target.bandwidth, requested / candidates.cache_rate}
        );
        best.us = target.launch_us + 1e6 * seconds;
        return best;
    }

    const double sms = std::max<std::size_t>(1, target.sms);
    const double bytes_per_sm = target.bandwidth * target.dram_seconds / sms;
    const double outputs = double(batch) * m * n;
    double fastest = std::numeric_limits<double>::infinity();
    const auto price_grid = [&](double split) {
        const double steps = std::ceil(k / (split * candidates.depth));
        const double compute_wave = 2. * sms * steps * candidates.depth / peak;
        // A split grid trades serial K panels for a second global reduction.
        // Partial sums consume device storage even if they stay hot in L2.
        double workspace = 0., spill = 0., reduction = 0.;
        if (split > 1.) {
            workspace =
                outputs * split * std::max<std::size_t>(sizeof(float), target.element_bytes);
            spill = workspace > candidates.workspace_limit ? workspace : 0.;
            reduction = target.launch_us * 1e-6
                        + std::max(
                            {outputs * (split - 1.) / scalar_rate,
                             (c + spill) / target.bandwidth,
                             (workspace + c) / candidates.cache_rate}
                        );
            if (reduction >= fastest)
                return;
        }
        for (const Tile& tile : domain) {
            const double rows = std::ceil(m / tile.m), cols = std::ceil(n / tile.n);
            const double grid = batch * rows * cols / sms;
            if (split > 1. && grid > candidates.max_split_waves)
                continue;
            const double blocks_per_sm = grid * split;
            const double waves = std::ceil(blocks_per_sm);
            const double compute = compute_wave * waves * tile.m * tile.n / tile.efficiency;
            if (compute + reduction >= fastest)
                continue;
            const double requested = a * cols + b * rows + c;
            const double l2 =
                (split > 1. ? requested - c + workspace : requested) / candidates.cache_rate;
            if (l2 + reduction >= fastest)
                continue;
            const double dram = std::min(requested, cache_bound);
            double fill = 1., span = 0.;
            if (bytes_per_sm > 0) {
                // Inactive lanes fetch no data. The bandwidth floor describes
                // the active SMs, not an idle device with one CTA in flight.
                const double panel =
                    (m / rows + n / cols) * std::min<double>(k, tile.k) * target.element_bytes;
                const double inflight =
                    tile.stages * panel * std::min(blocks_per_sm, tile.resident);
                fill = std::clamp(
                    inflight / bytes_per_sm,
                    candidates.bandwidth_floor * std::min(1., blocks_per_sm),
                    1.
                );
                // Small-M library kernels stream both panels. Fixed kernels
                // expose their pipeline depth directly in the launch plan.
                const double streams =
                    family != Family::Library || m <= candidates.panel_rows ? tile.stages : 1.;
                span = steps * target.dram_seconds / (streams * std::max(1., grid));
            }
            const double transfer =
                (split > 1. ? dram - c + spill : dram) / (target.bandwidth * fill);
            double execution = std::max({compute, l2, span});
            if (family != Family::Library) {
                // One output CTA owns its full K loop. Only active SMs feed
                // its cache path. Model dependent loads and scalar FMAs in
                // series; the independent matrix engine can overlap L2 use.
                const double feed = l2 / std::min(1., grid);
                execution = family == Family::FixedScalar ? compute + span + feed
                                                          : std::max(compute + span, feed);
            }
            const double seconds = std::max(execution, transfer) + reduction;
            if (seconds < fastest) {
                fastest = seconds;
                best.bytes = dram + 2. * spill;
                best.scratch = tile.scratch;
                best.occupancy = tile.occupancy * (blocks_per_sm / waves);
                best.launches = split > 1. ? 2 : 1;
                best.peak_bytes = workspace;
            }
        }
    };
    price_grid(1.);
    if (double(m) * n > candidates.split_output
        && k >= candidates.split_depth
        && k % static_cast<std::size_t>(candidates.depth) == 0) {
        for (const std::size_t split : candidates.splits)
            if (k >= split * candidates.split_depth)
                price_grid(split);
    }
    best.us = target.launch_us + fastest * 1e6;
    return best;
}

} // namespace

Cost
gemm(
    const Target& target,
    const Tiles& candidates,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t batch
) {
    const auto& domain = k <= candidates.depth ? candidates.short_k : candidates.long_k;
    return price(target, candidates, domain, Family::Library, target.peak_flops, m, k, n, batch);
}

Cost
tiled_gemm(
    const Target& target,
    std::size_t m,
    std::size_t k,
    std::size_t n,
    std::size_t block,
    std::size_t warps,
    std::size_t max_stages,
    bool scalar_alu,
    std::size_t columns,
    std::size_t depth,
    std::size_t shared_bytes
) {
    const auto& policy = kernels::builtin_gemm_policy();
    const Count warp_count = static_cast<Count>(warps);
    const std::size_t panel = depth ? depth : block;
    const std::size_t stages = k ? std::min(max_stages, 1 + (k - 1) / panel) : 1;
    const auto tile = allocate(
        target,
        policy,
        block,
        columns ? columns : block,
        panel,
        stages,
        {&warp_count, 1},
        shared_bytes
    );
    if (!tile)
        return {.us = std::numeric_limits<double>::infinity(), .peak_bytes = 0.};
    Tiles fixed;
    memory(fixed, target, policy);
    fixed.depth = panel;
    const double peak =
        scalar_alu && target.scalar_flops > 0 ? target.scalar_flops : target.peak_flops;
    const Family family = scalar_alu ? Family::FixedScalar : Family::FixedMatrix;
    Cost cost = price(target, fixed, {&*tile, 1}, family, peak, m, k, n, 1);
    // Fixed launch storage is a property of the emitted tile, including
    // when the target supplies storage widths but omits throughputs.
    cost.scratch = tile->scratch;
    return cost;
}

Cost
gemm(const Target& target, std::size_t m, std::size_t k, std::size_t n, std::size_t batch) {
    return gemm(target, tiles(target), m, k, n, batch);
}

} // namespace proofline::transformation::machine
