#include "graph_fusion_cost.hpp"

#include "machine_extent.hpp"
#include "machine_tiles.hpp"
#include "projection_cost.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <ranges>
#include <unordered_set>
#include <utility>

namespace proofline::transformation::graph_fusion {
using kernels::KernelFamily;
using machine::Cost;
using semantics::Term;
using Set = std::unordered_set<Id>;
using Shape = kernels::LaunchShape;

std::optional<Shape>
static_shape(const semantics::ValueType& type) {
    if (!type.shape)
        return {};
    Shape result;
    result.reserve(type.shape->size());
    for (const auto& dimension : *type.shape) {
        const auto extent = machine::axis_extent(dimension);
        if (!extent)
            return {};
        result.push_back(*extent);
    }
    return result;
}

std::optional<Shape>
kernel_shape(const semantics::ValueType& type, KernelFamily family) {
    if (!type.shape)
        return Shape{};
    const auto& axes = *type.shape;
    if (axes.empty()) {
        if (family == KernelFamily::Pointwise)
            return Shape{1};
        return {};
    }
    Shape result;
    result.reserve(axes.size());
    for (const std::string& axis : axes) {
        const auto extent = machine::extent(axis);
        if (axis == "0" || extent > std::numeric_limits<std::int64_t>::max())
            return {};
        result.push_back(static_cast<std::int64_t>(extent));
    }
    if (std::ranges::find(result, 0) == result.end())
        return result;
    // Unknown outer dimensions do not erase the width of a row reduction.
    // Its block size is still known; its launch count and latency are not.
    if ((family == KernelFamily::Softmax
         || family == KernelFamily::RmsNorm
         || family == KernelFamily::LayerNorm)
        && result.back())
        return Shape{result.back()};
    return Shape{};
}

std::optional<Shape>
kernel_shape(const semantics::ValueType& type, const kernels::KernelProgram& program) {
    auto dims = kernel_shape(type, program.family);
    if (!dims
        || !type.shape
        || program.normalized_shape.empty()
        || dims->size() == type.shape->size())
        return dims;
    // An unknown leading extent does not erase any known suffix axis.
    // Carry the entire reduction domain so [B, H, D] reduces H*D rather
    // than D when the operation normalizes the final two axes.
    const auto& suffix = program.normalized_shape;
    if (type.shape->size() < suffix.size())
        return {};
    const std::size_t offset = type.shape->size() - suffix.size();
    Shape domain;
    domain.reserve(suffix.size());
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const auto axis = machine::extent((*type.shape)[offset + i]);
        if (axis && axis != suffix[i])
            return {};
        domain.push_back(static_cast<std::int64_t>(suffix[i]));
    }
    return domain;
}

namespace {
double
elements(std::span<const std::int64_t> shape) {
    double size = 1.;
    for (auto extent : shape)
        size *= static_cast<double>(extent);
    return size;
}

// Pricing follows the chosen arithmetic format, while a materialized mask
// has a one-byte storage contract even in an otherwise FP32 region.
std::size_t
storage_width(const Term& term, const machine::Target& target) {
    if (term.type.dtype == "bool"
        || term.type.dtype == "torch.bool"
        || semantics::is_comparison(term.op))
        return 1;
    return target.element_bytes;
}

// Count scalar instructions in the mathematical expression. In particular
// a sigmoid is not a cheap copy. Transcendental SFU work is priced on the
// separate sfu_ops channel below so SFU throughput changes move cost.
double
scalar_ops(const Terms& terms, const Term& term, bool approx_sfu = false) {
    if (approx_sfu) {
        // Each FP32 FMA performs 2 FLOPs against scalar_flops (FLOP/s).
        if (term.op == "tanh" || term.op == "sigmoid")
            return 28;
        if (term.op == "silu")
            return 22;
        if (term.op == "gelu")
            return semantics::gelu_mode(term, terms) == semantics::GeluMode::Tanh ? 22 : 20;
    }
    if (term.op == "layer_norm")
        return 8;
    if (term.op == "tanh")
        return 6;
    if (term.op == "silu" || term.op == "softmax" || term.op == "rms_norm")
        return 5;
    if (term.op == "sigmoid")
        return 4;
    if (term.op == "gelu") {
        // Exact erf (tl.erf / __nv_erff) lowers to a multi-branch piecewise
        // polynomial plus ex2.approx (~26 FP32 ops + 1 SFU, verified on SM75 PTX);
        // gelu_tanh uses a cubic plus libdevice tanh.
        return semantics::gelu_mode(term, terms) == semantics::GeluMode::Tanh ? 10 : 26;
    }
    return 1;
}

double
sfu_ops(const Terms& terms, const Term& term, bool approx_sfu = false) {
    if (approx_sfu
        && (term.op == "sigmoid"
            || term.op == "silu"
            || term.op == "tanh"
            || term.op == "gelu"))
        return 0;
    // Verified on real CUDA/Triton PTX: sigmoid/silu lower to ex2.approx + div.full,
    // libdevice.tanh lowers to ex2.approx + rcp.approx (2 SFU ops each).
    if (term.op == "softmax"
        || term.op == "sigmoid"
        || term.op == "silu"
        || term.op == "tanh")
        return 2;
    if (term.op == "gelu")
        return semantics::gelu_mode(term, terms) == semantics::GeluMode::Tanh ? 2 : 1;
    if (term.op == "exp"
        || term.op == "log"
        || term.op == "sin"
        || term.op == "cos"
        || term.op == "sqrt"
        || term.op == "rsqrt"
        || term.op == "div"
        || term.op == "layer_norm"
        || term.op == "rms_norm")
        return 1;
    return 0;
}

} // namespace

// At a launch the last-use inputs still coexist with its newly allocated
// destination. Count each allocation once, even for repeated operands.
// A result without any internal use is a common output of this cut;
// a value without a local definition was already live on entry.
std::optional<double>
Pricing::peak(const std::vector<Stage>& schedule) const {
    struct Allocation {
        std::size_t uses{};
        double bytes{};
    };

    std::unordered_map<Id, Allocation> buffers;
    std::unordered_map<std::string_view, Id> local_values;
    buffers.reserve(schedule.size());
    for (const Stage& stage : schedule)
        buffers.try_emplace(stage.result);
    for (const Stage& stage : schedule)
        for (Id input : stage.inputs)
            if (auto slot = buffers.find(input); slot != buffers.end())
                ++slot->second.uses;
    double live{}, high{};
    for (const Stage& stage : schedule) {
        Allocation& out = buffers.at(stage.result);
        if (out.uses) {
            const auto count = size(stage.result);
            if (!count)
                return {};
            out.bytes = *count * storage_width(*terms_.at(stage.result), target_);
            live += out.bytes;
        }
        high = std::max(high, live + stage.workspace);
        for (Id input : stage.inputs)
            if (auto slot = buffers.find(input); slot != buffers.end() && !--slot->second.uses)
                live -= slot->second.bytes;
        // CPython keeps an assigned value after its last tensor use.
        // Rebinding decrefs the prior value only *after* RHS evaluation.
        // Pure SSA and device-local fragments have no such owner.
        if (locals_) {
            const auto binding = locals_->find(stage.result);
            if (binding == locals_->end())
                continue;
            auto [it, fresh] = local_values.try_emplace(binding->second, stage.result);
            if (!fresh) {
                Allocation& previous = buffers.at(it->second);
                if (!--previous.uses)
                    live -= previous.bytes;
                it->second = stage.result;
            }
            ++out.uses;
        }
    }
    return high;
}

std::optional<double>
Pricing::size(Id id) const {
    const auto& dimensions = type(id).shape;
    if (!dimensions)
        return {};
    // A traffic or lifetime query needs only the volume. The launcher
    // materializes the ordered axis vector separately when it needs it.
    double volume = 1.;
    for (const auto& dimension : *dimensions) {
        const auto axis = machine::axis_extent(dimension);
        if (!axis)
            return {};
        volume *= static_cast<double>(*axis);
    }
    return volume;
}

std::optional<Cost>
Pricing::product(const Term& term, std::optional<Tile> tile) const {
    if (term.inputs.size() < 2)
        return {};
    const auto lhs = machine::projection_matrix(type(term.inputs[semantics::data_slot(term)]));
    const auto output = machine::projection_matrix(type(term.id));
    if (!lhs || !output || lhs->rows > kernels::Guard::max_elements)
        return {};
    const auto [m, k] = *lhs;
    const auto n = output->cols;
    if (!tile)
        return machine::gemm(target_, m, k, n);
    const auto& guard = tile->guard;
    const auto& matrix = tile->launch.kernel.program.matrix;
    const bool has_prelude = tile->launch.prelude.has_value();
    const bool cuda = options_.backend == kernels::Backend::Cuda;
    return machine::tiled_gemm(
        target_,
        m,
        k,
        n,
        guard.block,
        guard.warps,
        cuda ? 1 : matrix.pipeline_stages(has_prelude),
        cuda || tile->launch.kernel.effective_dtype(options_.dtype) == "fp32",
        matrix.tile_n(guard.block),
        matrix.tile_k(guard.block),
        cuda ? kernels::cuda_gemm_shared_bytes(guard.block, tile->launch.kernel.program.transpose_b)
             : 0
    );
}

std::optional<double>
Pricing::local_peak(std::span<const Id> members) const {
    std::vector<Stage> schedule;
    schedule.reserve(members.size());
    for (const Id id : members) {
        const Term& term = *terms_.at(id);
        const auto kind = tensor_ir::classify(term);
        if (kind == tensor_ir::Operator::Other)
            continue;
        double workspace{};
        if (kind == tensor_ir::Operator::Product) {
            const auto cost = product(term);
            if (!cost)
                return {};
            workspace = cost->peak_bytes.value_or(0.);
        }
        schedule.push_back({id, term.inputs, workspace});
    }
    return peak(schedule);
}

std::optional<Cost>
Pricing::original(std::span<const Id> members) const {
    const auto& hardware = target_;
    Cost total;
    std::vector<Stage> schedule;
    schedule.reserve(members.size());
    for (const Id id : members) {
        const Term& term = *terms_.at(id);
        const auto kind = tensor_ir::classify(term);
        if (kind == tensor_ir::Operator::Product) {
            const auto matrix = product(term);
            if (!matrix)
                return {};
            schedule.push_back({id, term.inputs, matrix->peak_bytes.value_or(0.)});
            total = machine::sequence(std::move(total), *matrix);
            continue;
        }
        if (kind == tensor_ir::Operator::Other)
            continue;
        schedule.push_back({id, term.inputs});
        const auto writes = size(id);
        if (!writes)
            return {};
        double traffic = *writes * storage_width(term, hardware);
        Set read;
        for (const Id arg : term.inputs) {
            const auto input = terms_.find(arg);
            if (input == terms_.end())
                return {};
            const Term& operand = *input->second;
            if (!semantics::is_tensor_operand(operand) || !read.insert(arg).second)
                continue;
            const auto count = size(arg);
            if (!count)
                return {};
            traffic += *count * storage_width(operand, hardware);
        }
        total = machine::sequence(
            std::move(total),
            machine::estimate(
                hardware,
                {.work = scalar_ops(terms_, term) * *writes,
                 .sfu_ops = sfu_ops(terms_, term) * *writes,
                 .bytes = traffic,
                 .launches = 1}
            )
        );
    }
    total.peak_bytes = peak(schedule);
    return total;
}

std::optional<Cost>
Pricing::emitted(const Launch& launch, std::span<const Id> outputs) const {
    auto cost = execution(launch, outputs);
    if (!cost)
        return {};
    return prepare(std::move(*cost), {&launch, 1});
}

std::optional<Cost>
Pricing::prepare(Cost cost, std::span<const Launch> launches) const {
    for (const auto& launch : launches)
        if (const auto weight = launch.kernel.prepared_weight) {
            const auto count = size(*weight);
            if (!count)
                return {};
            machine::price_snapshot(cost, target_, *count);
        }
    return cost;
}

std::optional<Cost>
Pricing::execution(const Launch& launch, std::span<const Id> outputs) const {
    const auto& hardware = target_;
    const Kernel& kernel = launch.kernel;
    const auto writes = size(launch.root);
    const auto lhs = static_shape(type(kernel.inputs.front()));
    if (!writes || !lhs)
        return {};
    const bool library = kernel.implementation != Implementation::Generated;
    kernels::Guard guard;
    if (!library) {
        guard = kernels::plan_kernel(
            kernel.program,
            options_.backend,
            kernel.effective_dtype(options_.dtype),
            contract(options_.numerics),
            *lhs
        );
        if (!guard.supported)
            return {};
    }
    const Term* matrix{};
    double work{}, prefix_work{}, sfu{}, prefix_sfu{};
    const bool approx = !library && kernel.program.approx_sfu;
    for (const Id id : kernel.members) {
        const Term& term = *terms_.at(id);
        const auto kind = tensor_ir::classify(term);
        if (kind == tensor_ir::Operator::Product) {
            matrix = &term;
            continue;
        }
        if (kind == tensor_ir::Operator::Other)
            continue;
        const auto count = size(id);
        if (!count)
            return {};
        const double instructions = scalar_ops(terms_, term, approx) * *count;
        const double special = sfu_ops(terms_, term, approx) * *count;
        work += instructions;
        sfu += special;
        if (!matrix && launch.prelude) {
            prefix_work += instructions;
            prefix_sfu += special;
        }
    }
    double traffic =
        outputs.empty() ? *writes * storage_width(*terms_.at(launch.root), hardware) : 0.;
    for (const Id output : outputs) {
        const auto count = size(output);
        if (!count)
            return {};
        traffic += *count * storage_width(*terms_.at(output), hardware);
    }
    Set read;
    for (const Id id : kernel.inputs) {
        if (!read.insert(id).second)
            continue;
        const auto count = size(id);
        if (!count)
            return {};
        traffic += *count * storage_width(*terms_.at(id), hardware);
    }
    Cost cost{.work = work, .sfu_ops = sfu, .bytes = traffic, .launches = 1, .peak_bytes = 0.};
    if (!matrix) {
        if (kernel.program.family != KernelFamily::Pointwise)
            cost.scratch = guard.block * sizeof(float);
        cost = machine::estimate(hardware, cost);
        if (machine::uses_ktier(hardware)
            && hardware.eager
            && options_.backend == kernels::Backend::Triton
            && hardware.triton_wrapper_us > 0.
            && cost.demand
            && !cost.demand->steps.empty()) {
            cost.demand->steps.front().triton_wrapper_us += hardware.triton_wrapper_us;
            cost.demand->steps.front().regime = calibration::LaunchRegime::EagerTritonPython;
            const auto pred =
                calibration::predict(machine::resolved_calibration(hardware), *cost.demand);
            cost.us = pred.us;
            cost.log_sigma = pred.log_sigma;
        }
        return cost;
    }
    // Both implementations write the activation directly. A library
    // epilogue inherits the library's matrix schedule (including split-K
    // reduction and workspace), not a generated tile or a Python wrapper.
    const auto matrix_cost = library ? product(*matrix) : product(*matrix, Tile{guard, launch});
    if (!matrix_cost)
        return {};
    cost.launches = matrix_cost->launches;
    cost.peak_bytes = matrix_cost->peak_bytes;
    const bool hierarchical =
        machine::uses_ktier(hardware) && matrix_cost->demand && !matrix_cost->demand->steps.empty();
    // In a split-K library plan the final reduction owns the activation.
    // The contributing matrix panels were charged on the preceding step.
    double prelude_req = matrix_cost->launches > 1 ? *writes * hardware.element_bytes : cost.bytes;
    double prelude_ws = prelude_req;
    double prelude_dram_scale = 1., cache_us{};
    if (launch.prelude) {
        // The prelude inherits the matrix grid. A separate CTA repeats
        // scalar work on each N tile, even if its LHS was retained in L2.
        const double volume = elements(*lhs);
        const double m = volume / static_cast<double>(lhs->back());
        const double n = *writes / m;
        const double columns = std::ceil(n / kernel.program.matrix.tile_n(guard.block));
        if (hardware.sms)
            cost.occupancy = std::min(1., std::ceil(m / guard.block) * columns / hardware.sms);
        cost.work += prefix_work * (columns - 1.);
        cost.sfu_ops += prefix_sfu * (columns - 1.);
        const double prefix_bytes = volume * launch.prelude->input_count * hardware.element_bytes;
        // Sibling CTAs share two tile rows of the input panel. Legacy
        // bandwidth estimates use whole-input residency instead.
        const double row_panel =
            hierarchical ? prefix_bytes * std::min(1., 2. * guard.block / m) : prefix_bytes;
        if (row_panel > hardware.cache_bytes)
            cost.bytes += prefix_bytes * (columns - 1.);
        if (hierarchical) {
            const double h_row = (hardware.cache_regime == resources::CacheRegime::Warm
                                  && hardware.cache_bytes > 0.
                                  && row_panel > 0.)
                                     ? 1. / (1. + std::pow(row_panel / hardware.cache_bytes, 4.))
                                     : 0.;
            prelude_req = std::max(cost.bytes, prefix_bytes * columns);
            prelude_ws = std::max(cost.bytes, prefix_bytes);
            prelude_dram_scale = (1. + (columns - 1.) * (1. - h_row)) / columns;
        } else if (hardware.cache_bandwidth > 0.) {
            cache_us = hardware.launch_us + 1e6 * prefix_bytes * columns / hardware.cache_bandwidth;
        }
    }
    if (hierarchical) {
        const auto hierarchy = machine::resolved_hierarchy(hardware);
        const auto cal = machine::resolved_calibration(hardware);
        const auto regime = hardware.eager ? calibration::LaunchRegime::EagerHost
                                           : calibration::LaunchRegime::GraphReplay;
        const double scalar_rate =
            hardware.scalar_flops > 0 ? hardware.scalar_flops : hardware.peak_flops;
        const double active = std::clamp(cost.occupancy, std::numeric_limits<double>::min(), 1.);
        const double alu_s = scalar_rate > 0. ? cost.work / scalar_rate : 0.;
        const double sfu_s =
            (cost.sfu_ops > 0. && hardware.sfu_flops > 0.) ? cost.sfu_ops / hardware.sfu_flops : 0.;
        const double scalar_comp_us = 1e6 * (std::max(alu_s, sfu_s) / active);
        const double active_units =
            active * static_cast<double>(std::max<std::size_t>(1, hardware.sms));
        calibration::StepDemand scalar_step = calibration::step_from_hierarchy(
            hierarchy,
            scalar_comp_us,
            prelude_req,
            prelude_ws,
            prelude_ws,
            active_units,
            1.,
            hardware.launch_us,
            0.,
            1.,
            1.,
            0.,
            0.,
            0.,
            regime,
            hardware.cache_regime
        );
        scalar_step.tier_t_us[2] *= prelude_dram_scale;
        calibration::ProgramDemand fused = *matrix_cost->demand;
        auto& step = fused.steps.back();
        step.t_compute_us = std::max(step.t_compute_us, scalar_step.t_compute_us);
        for (std::size_t i = 0; i < step.tier_t_us.size(); ++i)
            step.tier_t_us[i] = std::max(step.tier_t_us[i], scalar_step.tier_t_us[i]);
        if (!library
            && hardware.eager
            && options_.backend == kernels::Backend::Triton
            && hardware.triton_wrapper_us > 0.
            && step.triton_wrapper_us <= 0.) {
            step.triton_wrapper_us = hardware.triton_wrapper_us;
            step.regime = calibration::LaunchRegime::EagerTritonPython;
        }
        const calibration::Prediction pred = calibration::predict(cal, fused);
        cost.scratch = matrix_cost->scratch;
        cost.bytes = std::max(cost.bytes, matrix_cost->bytes);
        cost.work += matrix_cost->work;
        cost.occupancy = std::min(cost.occupancy, matrix_cost->occupancy);
        cost.us = pred.us;
        cost.log_sigma = pred.log_sigma;
        cost.demand = std::move(fused);
        return cost;
    }
    cost.scratch = matrix_cost->scratch;
    // Matrix engine and scalar paths are separate resources. Compare
    // their walls, charging only one launch for the fused tile.
    cost.bytes = std::max(cost.bytes, matrix_cost->bytes);
    cost = machine::estimate(hardware, cost);
    cost.us = std::max({cost.us, matrix_cost->us, cache_us});
    cost.work += matrix_cost->work;
    cost.occupancy = std::min(cost.occupancy, matrix_cost->occupancy);
    return cost;
}

std::optional<Cost>
Pricing::sequence(
    const std::vector<Launch>& launches,
    std::span<const Id> before,
    std::span<const Id> after
) const {
    Cost result;
    std::vector<Stage> schedule;
    schedule.reserve(before.size() + launches.size() + after.size());
    bool known = true;
    const auto library = [&](std::span<const Id> members) {
        for (const Id id : members) {
            const Term& term = *terms_.at(id);
            if (tensor_ir::classify(term) == tensor_ir::Operator::Other)
                continue;
            const auto operation = original(std::span<const Id>(&id, 1));
            if (operation)
                result = machine::sequence(std::move(result), *operation);
            else
                known = false;
            schedule.push_back(
                {id, term.inputs, operation ? operation->peak_bytes.value_or(0.) : 0.}
            );
        }
    };
    library(before);
    for (const auto& launch : launches) {
        const auto cost = execution(launch);
        schedule.push_back(
            {launch.root, launch.kernel.inputs, cost ? cost->peak_bytes.value_or(0.) : 0.}
        );
        if (!cost)
            known = false;
        else
            result = machine::sequence(std::move(result), *cost);
    }
    library(after);
    if (!known)
        result = Cost{.launches = schedule.size()};
    result.peak_bytes = peak(schedule);
    return prepare(std::move(result), launches);
}

std::optional<Cost>
Pricing::mixed(const Candidate& candidate) const {
    const std::span<const Id> library(candidate.library);
    return sequence(
        candidate.launches,
        library.first(candidate.library_prefix),
        library.subspan(candidate.library_prefix)
    );
}

std::pair<std::optional<machine::Cost>, std::optional<machine::Cost>>
price(
    const Terms& terms,
    const Options& options,
    const Launch& launch,
    std::span<const Id> outputs
) {
    const Pricing pricing(terms, options);
    return {pricing.original(launch.kernel.members), pricing.emitted(launch, outputs)};
}

} // namespace proofline::transformation::graph_fusion
