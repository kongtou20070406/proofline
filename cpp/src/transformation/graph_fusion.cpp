#include "proofline/transformation/graph_fusion.hpp"

#include "../kernels/emission_internal.hpp"
#include "deployment_cost.hpp"
#include "deployment_profile.hpp"
#include "graph_fusion_kernels.hpp"
#include "graph_fusion_linear.hpp"
#include "graph_fusion_rotary.hpp"
#include "graph_fusion_runtime.hpp"
#include "graph_fusion_source.hpp"
#include "machine_tiles.hpp"
#include "standard_ops.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <map>
#include <ranges>
#include <set>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {

std::string_view
name(Strategy strategy) {
    switch (strategy) {
    case Strategy::Fuse:
        return "fuse";
    case Strategy::Materialize:
        return "materialize";
    case Strategy::Recompute:
        return "recompute";
    case Strategy::TileRecompute:
        return "tile_recompute";
    case Strategy::LibraryGemm:
        return "library_gemm";
    case Strategy::LibraryConsumers:
        return "library_consumers";
    }
    throw std::invalid_argument("Unknown graph fusion strategy");
}

namespace {
using kernels::KernelFamily;
using kernels::KernelProgram;
using machine::Cost;
using semantics::Term;
using Ids = std::vector<Id>;
using Set = std::unordered_set<Id>;
using Shape = kernels::LaunchShape;

enum class Kind { Boundary, Pointwise, Row, Product };

Kind
kind(const Term& term) {
    const auto value = term.attributes.find("value_kind");
    if (term.effect != semantics::Effect::Pure
        || term.alias
        || !term.writes.empty()
        || !term.dependencies.empty()
        || (value != term.attributes.end()
            && (value->second == "scalar" || value->second == "dimensions")))
        return Kind::Boundary;
    if (term.op == "matmul" || term.op == "mm" || term.op == "linear" || term.op == "addmm")
        return Kind::Product;
    if (term.op == "softmax" || term.op == "rms_norm")
        return Kind::Row;
    if (tensor_ir::classify(term.op) == tensor_ir::Operator::Pointwise)
        return Kind::Pointwise;
    return Kind::Boundary;
}

std::optional<Shape>
shape(const Term& term) {
    if (!term.type.shape)
        return {};
    Shape result;
    for (const auto& dimension : *term.type.shape) {
        std::int64_t extent{};
        const auto end = dimension.data() + dimension.size();
        const auto [pos, ec] = std::from_chars(dimension.data(), end, extent);
        if (ec != std::errc{} || pos != end || extent <= 0)
            return {};
        result.push_back(extent);
    }
    return result;
}

double
elements(std::span<const std::int64_t> shape) {
    double size = 1.;
    for (auto extent : shape)
        size *= static_cast<double>(extent);
    return size;
}

// Count scalar instructions in the mathematical expression. In particular
// a sigmoid is not a cheap copy. This is a work proxy, not SFU throughput.
double
scalar_ops(const Term& term) {
    if (term.op == "silu" || term.op == "softmax" || term.op == "rms_norm")
        return 5;
    if (term.op == "sigmoid")
        return 4;
    if (term.op == "gelu")
        return 6;
    return kind(term) == Kind::Boundary ? 0 : 1;
}

// Price the original region and emitted programs against identical tensor
// extents. Symbolic extents still permit masked kernels but supply no timing.
class Pricing {
    const Terms& terms_;
    const Options& options_;
    const LocalBindings* locals_;
    machine::Target nominal_;

    const machine::Target&
    target() const {
        return options_.target ? *options_.target : nominal_;
    }

    struct Stage {
        Id result;
        std::span<const Id> inputs;
        double workspace{};
    };

    // At a launch the last-use inputs still coexist with its newly allocated
    // destination. Count each allocation once, even for repeated operands.
    // A result without any internal use is a common output of this cut;
    // a value without a local definition was already live on entry.
    std::optional<double>
    peak(const std::vector<Stage>& schedule) const {
        struct Allocation {
            std::size_t uses{};
            double bytes{};
        };

        std::unordered_map<Id, Allocation> buffers;
        std::unordered_map<std::string_view, Id> local_values;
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
                const auto& op = terms_.at(stage.result)->op;
                const bool predicate = op == "gt"
                                       || op == "ge"
                                       || op == "lt"
                                       || op == "le"
                                       || op == "eq"
                                       || op == "ne";
                out.bytes = *count * (predicate ? 1 : target().element_bytes);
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
    size(Id id) const {
        const auto dimensions = shape(*terms_.at(id));
        if (!dimensions)
            return {};
        return elements(*dimensions);
    }

    std::optional<Cost>
    product(
        const Term& term,
        const kernels::Guard* guard = nullptr,
        bool has_prelude = false
    ) const {
        if (term.inputs.size() < 2)
            return {};
        const auto lhs = shape(*terms_.at(term.inputs[term.op == "addmm" ? 1 : 0]));
        const auto output = shape(term);
        if (!lhs || lhs->size() < 2 || !output || output->empty())
            return {};
        const double rows = elements(*lhs) / static_cast<double>(lhs->back());
        if (rows > kernels::Guard::max_elements)
            return {};
        const auto m = static_cast<std::size_t>(rows);
        const auto k = static_cast<std::size_t>(lhs->back());
        const auto n = static_cast<std::size_t>(output->back());
        if (!guard)
            return machine::gemm(target(), m, k, n);
        const bool scalar = options_.backend == kernels::Backend::Cuda;
        return machine::tiled_gemm(
            target(),
            m,
            k,
            n,
            guard->block,
            scalar ? guard->block * guard->block / 32 : guard->warps,
            scalar ? 1 : kernels::emission::triton_gemm_stages(has_prelude),
            scalar || options_.dtype == "fp32"
        );
    }

public:
    Pricing(const Terms& terms, const Options& options, const LocalBindings* locals = nullptr)
        : terms_(terms),
          options_(options),
          locals_(locals) {
        nominal_.element_bytes = options.dtype == "fp32" ? 4 : 2;
    }

    std::optional<double>
    local_peak(std::span<const Id> members) const {
        std::vector<Stage> schedule;
        for (const Id id : members) {
            const Term& term = *terms_.at(id);
            if (kind(term) == Kind::Boundary)
                continue;
            double workspace{};
            if (kind(term) == Kind::Product) {
                const auto cost = product(term);
                if (!cost)
                    return {};
                workspace = cost->peak_bytes.value_or(0.);
            }
            schedule.push_back({id, term.inputs, workspace});
        }
        // Instructions of the cut live in one contiguous SSA block. A
        // launch's internal DFS order may differ from Python source order.
        std::ranges::sort(schedule, {}, [&](const Stage& stage) {
            return terms_.at(stage.result);
        });
        return peak(schedule);
    }

    std::optional<Cost>
    original(std::span<const Id> members) const {
        const auto& hardware = target();
        Cost total;
        std::vector<Stage> schedule;
        for (const Id id : members) {
            const Term& term = *terms_.at(id);
            if (kind(term) == Kind::Product) {
                const auto matrix = product(term);
                if (!matrix)
                    return {};
                schedule.push_back({id, term.inputs, matrix->peak_bytes.value_or(0.)});
                total = machine::sequence(total, *matrix);
                continue;
            }
            if (kind(term) == Kind::Boundary)
                continue;
            schedule.push_back({id, term.inputs});
            const auto writes = size(id);
            if (!writes)
                return {};
            double traffic = *writes;
            Set read;
            for (const Id arg : term.inputs) {
                const Term& operand = *terms_.at(arg);
                if (operand.op == "constant"
                    || operand.op == "tuple"
                    || operand.op == "list"
                    || operand.attributes.contains("value_kind")
                    || !read.insert(arg).second)
                    continue;
                const auto count = size(arg);
                if (!count)
                    return {};
                traffic += *count;
            }
            total = machine::sequence(
                total,
                machine::estimate(
                    hardware,
                    {.work = scalar_ops(term) * *writes,
                     .bytes = traffic * hardware.element_bytes,
                     .launches = 1}
                )
            );
        }
        total.peak_bytes = peak(schedule);
        return total;
    }

    std::optional<Cost>
    emitted(const Launch& launch) const {
        const auto& hardware = target();
        const Kernel& kernel = launch.kernel;
        const auto writes = size(launch.root);
        const auto lhs = shape(*terms_.at(kernel.inputs.front()));
        if (!writes || !lhs)
            return {};
        const auto guard = kernels::plan_kernel(
            kernels::kernel_spec(
                kernel.program,
                options_.backend,
                options_.dtype,
                contract(options_.numerics)
            ),
            *lhs
        );
        if (!guard.supported)
            return {};
        const Term* matrix{};
        double work{}, prefix_work{};
        for (const Id id : kernel.members) {
            const Term& term = *terms_.at(id);
            if (kind(term) == Kind::Product) {
                matrix = &term;
                continue;
            }
            if (kind(term) == Kind::Boundary)
                continue;
            const auto count = size(id);
            if (!count)
                return {};
            const double instructions = scalar_ops(term) * *count;
            work += instructions;
            if (!matrix && launch.prelude)
                prefix_work += instructions;
        }
        double traffic = *writes;
        Set read;
        for (const Id id : kernel.inputs) {
            if (!read.insert(id).second)
                continue;
            const auto count = size(id);
            if (!count)
                return {};
            traffic += *count;
        }
        Cost cost{
            .work = work,
            .bytes = traffic * hardware.element_bytes,
            .launches = 1,
            .peak_bytes = 0.
        };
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
        const auto matrix_cost = product(*matrix, &guard, launch.prelude.has_value());
        if (!matrix_cost)
            return {};
        if (machine::uses_ktier(hardware)
            && matrix_cost->demand
            && !matrix_cost->demand->steps.empty()) {
            const auto hierarchy = machine::resolved_hierarchy(hardware);
            const auto cal = machine::resolved_calibration(hardware);
            const auto regime = hardware.eager ? calibration::LaunchRegime::EagerHost
                                               : calibration::LaunchRegime::GraphReplay;
            const double scalar_rate =
                hardware.scalar_flops > 0 ? hardware.scalar_flops : hardware.peak_flops;
            double prelude_req = cost.bytes;
            double prelude_ws = cost.bytes;
            double prelude_dram_scale = 1.;
            if (launch.prelude) {
                const double m = elements(*lhs) / static_cast<double>(lhs->back());
                const double n = *writes / m;
                const double extra = std::ceil(n / guard.block) - 1.;
                if (hardware.sms)
                    cost.occupancy =
                        std::min(1., std::ceil(m / guard.block) * (1. + extra) / hardware.sms);
                cost.work += prefix_work * extra;
                const double prefix_bytes =
                    elements(*lhs) * launch.prelude->input_count * hardware.element_bytes;
                // Compulsory first read of prelude inputs has working set `prefix_bytes`,
                // while sibling N-tile CTAs sharing the same M-row reuse a 2*block row panel
                // in L2 instead of spilling the full matrix on every extra N tile.
                const double row_panel = std::min(
                    prefix_bytes,
                    2. * guard.block * lhs->back() * launch.prelude->input_count
                        * hardware.element_bytes
                );
                const double h_row =
                    (hardware.cache_regime == resources::CacheRegime::Warm
                     && hardware.cache_bytes > 0.
                     && row_panel > 0.)
                        ? 1. / (1. + std::pow(row_panel / hardware.cache_bytes, 4.))
                        : 0.;
                if (row_panel > hardware.cache_bytes)
                    cost.bytes += prefix_bytes * extra;
                prelude_req = std::max(cost.bytes, prefix_bytes * (extra + 1.));
                prelude_ws = std::max(cost.bytes, prefix_bytes);
                if (extra > 0.)
                    prelude_dram_scale = (1. + extra * (1. - h_row)) / (1. + extra);
            }
            const double active =
                std::clamp(cost.occupancy, std::numeric_limits<double>::min(), 1.);
            const double scalar_comp_us =
                scalar_rate > 0. ? 1e6 * (cost.work / (scalar_rate * active)) : 0.;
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
            auto& step = fused.steps.front();
            step.t_compute_us = std::max(step.t_compute_us, scalar_step.t_compute_us);
            for (std::size_t i = 0; i < step.tier_t_us.size(); ++i)
                step.tier_t_us[i] = std::max(step.tier_t_us[i], scalar_step.tier_t_us[i]);
            if (hardware.eager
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
        double cache_us{};
        if (launch.prelude) {
            // A different CTA owns each N tile. Its LHS scalar work repeats
            // even if the corresponding HBM lines are retained in L2.
            const double m = elements(*lhs) / static_cast<double>(lhs->back());
            const double n = *writes / m;
            const double extra = std::ceil(n / guard.block) - 1.;
            // The prelude inherits the matrix grid. A narrow projection
            // cannot drive all SMs as a flat elementwise launch would.
            if (hardware.sms)
                cost.occupancy =
                    std::min(1., std::ceil(m / guard.block) * (1. + extra) / hardware.sms);
            cost.work += prefix_work * extra;
            const double prefix_bytes =
                elements(*lhs) * launch.prelude->input_count * hardware.element_bytes;
            if (prefix_bytes > hardware.cache_bytes)
                cost.bytes += prefix_bytes * extra;
            if (hardware.cache_bandwidth > 0)
                cache_us = hardware.launch_us
                           + 1e6 * prefix_bytes * (extra + 1.) / hardware.cache_bandwidth;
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
    sequence(
        const std::vector<Launch>& launches,
        std::span<const Id> before = {},
        std::span<const Id> after = {}
    ) const {
        Cost result;
        std::vector<Stage> schedule;
        bool known = true;
        const auto library = [&](std::span<const Id> members) {
            for (const Id id : members) {
                const Term& term = *terms_.at(id);
                if (kind(term) == Kind::Boundary)
                    continue;
                const auto operation = original(std::span<const Id>(&id, 1));
                if (operation)
                    result = machine::sequence(result, *operation);
                else
                    known = false;
                schedule.push_back(
                    {id, term.inputs, operation ? operation->peak_bytes.value_or(0.) : 0.}
                );
            }
        };
        library(before);
        for (const auto& launch : launches) {
            schedule.push_back({launch.root, launch.kernel.inputs});
            const auto cost = emitted(launch);
            if (!cost)
                known = false;
            else
                result = machine::sequence(result, *cost);
        }
        library(after);
        if (!known)
            result = Cost{.launches = schedule.size()};
        result.peak_bytes = peak(schedule);
        return result;
    }

    std::optional<Cost>
    mixed(Id root, const Candidate& candidate) const {
        const std::span<const Id> library(candidate.library);
        const std::size_t prefix = candidate.strategy == Strategy::LibraryConsumers
                                           && !library.empty()
                                           && library.front() == root
                                       ? 1
                                       : 0;
        return sequence(candidate.launches, library.first(prefix), library.subspan(prefix));
    }
};

struct Vertex {
    Kind kind{};
    std::size_t epoch{};
    Id group{};
    Ids users{};
    bool exposed{};
};

// Partition a straight-line island in reverse dataflow order. Users of a
// diamond may agree on one launch, even when the producer has several uses.
// Only disagreement creates a materialization boundary worth reconsidering.
class Partition {
    const Terms& terms_;
    const Options& options_;
    Pricing pricing_;
    std::unordered_map<Id, Vertex> vertices_;
    std::map<Id, Ids> groups_;
    std::map<Id, Kernel> programs_;

    bool
    valid(const KernelProgram& program, Id first) const {
        const auto dims = shape(*terms_.at(first));
        return kernels::plan_kernel(
                   kernels::kernel_spec(
                       program,
                       options_.backend,
                       options_.dtype,
                       contract(options_.numerics)
                   ),
                   dims ? std::span<const std::int64_t>(*dims) : std::span<const std::int64_t>{}
        )
            .supported;
    }

    std::optional<Kernel>
    compile(Id root, const Ids& members) const {
        auto program = lower(terms_, root, members);
        if (!program || !valid(program->program, program->inputs.front()))
            return {};
        return program;
    }

    static bool
    join(Kind from, Kind to) {
        return from == Kind::Pointwise ? (to == Kind::Pointwise || to == Kind::Row)
                                       : from == Kind::Product && to == Kind::Pointwise;
    }

    void
    partition(const tensor_ir::Block& block, const Set& rewritten) {
        Set scheduled;
        for (const auto& launch : block.launches)
            scheduled.insert(launch.members.begin(), launch.members.end());
        std::size_t epoch = 0;
        for (const auto& instruction : block.instructions) {
            const Term& term = instruction.term;
            const Id id = term.id;
            if (term.effect != semantics::Effect::Pure || !term.dependencies.empty())
                ++epoch;
            Kind role = kind(term);
            if (rewritten.contains(id) || !scheduled.contains(id))
                role = Kind::Boundary;
            vertices_.emplace(id, Vertex{role, epoch, id});
            for (const Id input : term.inputs) {
                auto parent = vertices_.find(input);
                if (parent == vertices_.end())
                    continue;
                Ids& users = parent->second.users;
                if (users.empty() || users.back() != id)
                    users.push_back(id);
            }
        }
        for (const Id output : block.outputs)
            if (auto vertex = vertices_.find(output); vertex != vertices_.end())
                vertex->second.exposed = true;
        group(block);
        // A non-last-axis reduction or an unsupported scalar mode is a
        // boundary, not a reason to discard the whole surrounding island.
        // Refine only failed groups, then rebuild the partition once.
        bool split = false;
        for (const auto& [root, members] : groups_) {
            if (programs_.contains(root) || members.size() < 2)
                continue;
            for (const Id id : members)
                if (!compile(id, {id})) {
                    vertices_.at(id).kind = Kind::Boundary;
                    split = true;
                }
        }
        if (split)
            group(block);
    }

    void
    group(const tensor_ir::Block& block) {
        groups_.clear();
        programs_.clear();
        for (const auto& item : block.instructions | std::views::reverse) {
            const Id id = item.term.id;
            Vertex& v = vertices_.at(id);
            v.group = id;
            if (v.kind == Kind::Boundary || v.exposed || v.users.empty())
                continue;
            const Id group = vertices_.at(v.users.front()).group;
            if (std::ranges::all_of(v.users, [&](Id out) {
                    const Vertex& next = vertices_.at(out);
                    return next.group == group && next.epoch == v.epoch && join(v.kind, next.kind);
                }))
                v.group = group;
        }
        for (const auto& item : block.instructions) {
            const auto& vertex = vertices_.at(item.term.id);
            if (vertex.kind != Kind::Boundary)
                groups_[vertex.group].push_back(item.term.id);
        }
        for (const auto& [root, members] : groups_) {
            auto program = compile(root, members);
            if (!program && vertices_.at(root).kind == Kind::Pointwise) {
                Ids suffix;
                for (Id id : members)
                    if (vertices_.at(id).kind == Kind::Pointwise)
                        suffix.push_back(id);
                if (suffix.size() < members.size())
                    program = compile(root, suffix);
            }
            if (program)
                programs_.emplace(root, std::move(*program));
        }
    }

    static std::size_t
    count(const Kernel& kernel) {
        return std::ranges::count_if(
                   kernel.program.program,
                   [](const auto& instruction) { return instruction.op != kernels::Op::Constant; }
               )
               + (kernel.program.family != KernelFamily::Pointwise);
    }

    void
    add(Choice& choice, Strategy strategy, std::vector<Launch> launches) const {
        if (launches.empty())
            return;
        auto cost = pricing_.sequence(launches);
        // The fixed tile can exceed a profile's workgroup resources even
        // while the same matrix has a feasible library implementation.
        if (cost && !std::isfinite(cost->us))
            return;
        choice.alternatives.push_back({strategy, std::move(launches), cost});
    }

    std::optional<Choice>
    fanout(Id root, const Kernel& producer) const {
        const Vertex& vertex = vertices_.at(root);
        if (producer.program.family != KernelFamily::Pointwise
            || vertex.exposed
            || vertex.users.size() < 2)
            return {};
        std::set<Id> sinks;
        for (const Id user : vertex.users) {
            const Vertex& next = vertices_.at(user);
            if (next.epoch != vertex.epoch || !join(vertex.kind, next.kind))
                return {};
            sinks.insert(next.group);
        }
        if (sinks.size() < 2)
            return {};
        Choice choice{root, producer.members};
        std::vector<Launch> material, recomputed;
        material.push_back({root, producer});
        for (const Id sink : sinks) {
            const auto match = programs_.find(sink);
            if (match == programs_.end())
                return {};
            const Kernel& consumer = match->second;
            if (consumer.program.family == KernelFamily::Gemm
                || std::ranges::find(consumer.inputs, root) == consumer.inputs.end())
                return {};
            Ids joined = producer.members;
            joined.insert(joined.end(), consumer.members.begin(), consumer.members.end());
            auto combined = compile(sink, joined);
            if (!combined)
                return {};
            choice.members
                .insert(choice.members.end(), consumer.members.begin(), consumer.members.end());
            material.push_back({sink, consumer});
            recomputed.push_back({sink, std::move(*combined)});
        }
        choice.original = pricing_.original(choice.members);
        if (choice.members.size() > material.size()) {
            // Compare against ordinary local fusion on exactly the same
            // live boundary. Pricing those launches as disjoint regions
            // would make their shared tensor disappear from both peaks.
            Candidate mixed{Strategy::LibraryConsumers, {}, {}};
            for (const auto& launch : material) {
                if (launch.kernel.members.size() > 1)
                    mixed.launches.push_back(launch);
                else
                    mixed.library.push_back(launch.root);
            }
            add(choice, Strategy::Materialize, std::move(material));
            if (!mixed.library.empty()) {
                mixed.cost = pricing_.mixed(root, mixed);
                choice.alternatives.push_back(std::move(mixed));
            }
        }
        add(choice, Strategy::Recompute, std::move(recomputed));
        return choice;
    }

    std::optional<Choice>
    tile(Id root, const Kernel& product) const {
        if (options_.backend != kernels::Backend::Triton
            || product.program.family != KernelFamily::Gemm)
            return {};
        const Id left = product.inputs.front();
        const auto found = programs_.find(left);
        if (found == programs_.end() || found->second.program.family != KernelFamily::Pointwise)
            return {};
        const Vertex& edge = vertices_.at(left);
        if (edge.exposed || edge.epoch != vertices_.at(root).epoch || edge.users.size() != 1)
            return {};
        const Kernel& producer = found->second;
        const auto& shape0 = terms_.at(producer.inputs.front())->type.shape;
        if (shape0 && shape0->size() < 2)
            return {};
        Kernel fused = product;
        fused.inputs.erase(fused.inputs.begin());
        fused.inputs.insert(fused.inputs.begin(), producer.inputs.begin(), producer.inputs.end());
        fused.members
            .insert(fused.members.begin(), producer.members.begin(), producer.members.end());
        KernelProgram prefix = producer.program;
        for (auto index : prefix.broadcast_inputs) {
            const auto& shape1 = terms_.at(producer.inputs[index])->type.shape;
            if (shape0 && shape1 && *shape0 != *shape1)
                return {};
        }
        // Known equal extents and unknown dynamic extents share one kernel:
        // the launcher flattens equal leading dimensions before dispatch.
        prefix.broadcast_inputs.clear();
        Choice choice{root, fused.members, pricing_.original(fused.members)};
        if (count(producer) > 1 || count(product) > 1)
            add(choice, Strategy::Materialize, {{left, producer}, {root, product}});
        if (producer.members.size() > 1) {
            std::vector<Launch> launch{{left, producer}};
            const auto cost = pricing_.sequence(launch, {}, product.members);
            choice.alternatives.push_back(
                {Strategy::LibraryGemm, std::move(launch), cost, product.members}
            );
        }
        add(choice, Strategy::TileRecompute, {{root, std::move(fused), std::move(prefix)}});
        if (choice.alternatives.empty())
            return {};
        return choice;
    }

public:
    Partition(const Terms& terms, const Options& options)
        : terms_(terms),
          options_(options),
          pricing_(terms, options) {}

    void
    collect(const tensor_ir::Block& block, const Set& rewritten, std::vector<Choice>& result) {
        if (block.launches.empty())
            return;
        partition(block, rewritten);
        for (const auto& [root, program] : programs_) {
            if (auto choice = fanout(root, program))
                result.push_back(std::move(*choice));
            if (auto choice = tile(root, program))
                result.push_back(std::move(*choice));
            if (count(program) > 1
                || (program.program.family == KernelFamily::Gemm
                    && program.program.bias
                    && program.members.size() > 1)) {
                Choice choice{root, program.members, pricing_.original(program.members)};
                add(choice, Strategy::Fuse, {{root, program}});
                if (!choice.alternatives.empty())
                    result.push_back(std::move(choice));
            }
        }
    }
};

} // namespace

std::pair<std::optional<machine::Cost>, std::optional<machine::Cost>>
price(const Terms& terms, const Options& options, const Launch& launch) {
    const Pricing pricing(terms, options);
    return {pricing.original(launch.kernel.members), pricing.emitted(launch)};
}

std::vector<Choice>
plan(const tensor_ir::Function& function, const Options& options) {
    std::vector<Choice> choices;
    Terms terms;
    Set rewritten;
    // Intermediate products have no printable boundary. The last product
    // retains its identity and can still absorb an epilogue.
    for (const tensor_ir::Edit& edit : function.edits)
        if (edit.action == tensor_ir::Action::Reassociate && !edit.after.empty())
            rewritten.insert(edit.after.begin(), edit.after.end() - 1);
    for (const auto& block : function.blocks) {
        for (const auto& instruction : block.instructions)
            terms.emplace(instruction.term.id, &instruction.term);
        Partition(terms, options).collect(block, rewritten, choices);
    }
    return choices;
}

machine::Decision
assess(const Choice& choice, const machine::Target& target, std::string site) {
    std::vector<machine::Variant> variants;
    variants.reserve(1 + choice.alternatives.size());
    const auto append = [&](std::string label, const std::optional<machine::Cost>& cost) {
        auto& variant = variants.emplace_back(std::move(label), cost.value_or(machine::Cost{}));
        variant.modeled = cost && cost->us > 0.;
    };
    append("original", choice.original);
    for (const auto& candidate : choice.alternatives)
        append(std::string(name(candidate.strategy)), candidate.cost);
    return machine::choose(target, std::move(site), std::move(variants));
}

} // namespace proofline::transformation::graph_fusion

namespace proofline::transformation::deploy {
namespace {
namespace gpu = proofline::transformation::graph_fusion;
using kernels::KernelFamily;

std::string
device(const Context& context) {
    return context.settings.backend == Backend::Cuda ? "cuda" : "triton";
}

std::string
description(gpu::Strategy strategy) {
    switch (strategy) {
    case gpu::Strategy::Fuse:
        return "Fuse the tensor subgraph into one GPU launch";
    case gpu::Strategy::Materialize:
        return "Materialize a shared tensor between fused consumers";
    case gpu::Strategy::Recompute:
        return "Rematerialize a pure producer in each consumer instead of storing its output";
    case gpu::Strategy::TileRecompute:
        return "Recompute pointwise values inside each output-column tile of the matrix product";
    case gpu::Strategy::LibraryGemm:
        return "Fuse the pointwise producer and retain the library matrix product";
    case gpu::Strategy::LibraryConsumers:
        return "Keep singleton operators in the framework and fuse only multi-operation branches";
    }
    throw std::invalid_argument("Unknown GPU implementation");
}

// Each atom in a bundle needs a unique binding. The runtime shares identical
// launch code even when those bindings have different shapes and counters.
std::optional<Alternative>
render(
    const Context& context,
    const gpu::Source& source,
    const gpu::Choice& choice,
    const gpu::Candidate& candidate,
    SourceSpan anchor,
    const Family* tree = nullptr
) {
    const std::string strategy =
        tree ? "reassociate_fuse" : std::string(gpu::name(candidate.strategy));
    const std::string key = strategy + "_" + std::to_string(anchor.begin);
    Alternative result;
    result.name = device(context) + "." + strategy;
    result.cost = candidate.cost;
    result.reason = description(candidate.strategy);
    result.gain = static_cast<double>(choice.members.size())
                  - candidate.launches.size()
                  - candidate.library.size();
    std::vector<gpu::Invocation> calls;
    for (const auto& launch : candidate.launches) {
        const auto& kernel = launch.kernel;
        auto site = gpu::emit_site(
            context,
            anchor.file,
            kernel,
            key + "_" + std::to_string(launch.root),
            launch.prelude ? &*launch.prelude : nullptr
        );
        if (!site)
            return {};
        site->result = launch.root;
        calls.emplace_back(launch.root, kernel.members, kernel.inputs, site);
        if (tree)
            calls.back().product = tree->product;
        result.devices.push_back(std::move(site));
    }
    auto edits = source.render(calls, result.absorbed_calls);
    if (!edits)
        return {};
    result.edits = std::move(*edits);
    if (tree) {
        const auto& order = tree->alternatives.front();
        result.absorbed_calls.insert(
            result.absorbed_calls.end(),
            order.absorbed_calls.begin(),
            order.absorbed_calls.end()
        );
        result.reason = order.reason + "; fuse the final product and its epilogue";
        result.gain += order.gain;
        result.saving_us = order.saving_us;
        for (const auto& edit : order.edits)
            if (edit.span != tree->anchor)
                result.edits.push_back(edit);
        result.helpers.insert(result.helpers.end(), order.helpers.begin(), order.helpers.end());
    }
    return result;
}

// The standalone variant and the fused one must include the same
// epilogue. Its output is common; its input is private to the library arm.
void
compare_ordered(Family& family, const Family& tree, machine::Cost library, machine::Cost device) {
    auto& fused = family.alternatives.front();
    fused.cost = device;
    fused.saving_us.reset();
    auto plain = tree.alternatives.front();
    plain.cost = library;
    plain.saving_us.reset();
    family.alternatives.insert(family.alternatives.begin(), std::move(plain));
    family.product = tree.product;
}

// Price the complete pre-rewrite tree against the *new* inner products
// plus one fused launch. Charging the original outer GEMM here would lose
// the arithmetic and temporary-space benefit that drove reassociation.
void
price_tree(
    Family& family,
    const Family& tree,
    const gpu::Candidate& candidate,
    const gpu::Options& options,
    const gpu::LocalBindings& locals,
    const semantics::Function& original,
    const tensor_ir::Function& optimized,
    const tensor_ir::Edit& edit
) {
    gpu::Terms before, after;
    std::vector<Id> ordered;
    const std::unordered_set<Id> members(family.origins.begin(), family.origins.end());
    for (const auto& term : original.terms) {
        before.emplace(term.id, &term);
        if (members.contains(term.id))
            ordered.push_back(term.id);
    }
    if (ordered.size() != members.size())
        return;
    for (const auto& block : optimized.blocks)
        for (const auto& inst : block.instructions)
            after.emplace(inst.term.id, &inst.term);
    const auto products = std::span<const Id>(edit.after).first(edit.after.size() - 1);
    family.original = gpu::Pricing(before, options, &locals).original(ordered);
    const gpu::Pricing updated(after, options);
    const auto fused = updated.sequence(candidate.launches, products);
    family.alternatives.front().cost = fused;
    if (tree.alternatives.size() == 1 && candidate.launches.size() == 1 && fused) {
        const auto plain =
            updated.sequence({}, products, candidate.launches.front().kernel.members);
        if (plain && plain->work && fused->work)
            compare_ordered(family, tree, *plain, *fused);
    }
}

// Two differently sized calls can both choose the same alternate triple
// even though the joined definition has symbolic extents. Quote the library
// epilogue and the generated kernel on the same live outputs. The ordinary
// matrix saving alone says nothing about the profitability of fusing it.
bool
price_shared_tree(
    const Context& context,
    const tensor_ir::Function& function,
    const Family& tree,
    const gpu::Candidate& candidate,
    const gpu::Options& options,
    const gpu::LocalBindings& locals,
    Family& family
) {
    using semantics::Term;
    const auto visits = context.invocations(function.symbol);
    if (visits.empty()
        || tree.origins.size() != 2
        || tree.alternatives.size() != 1
        || candidate.launches.size() != 1
        || candidate.launches.front().kernel.inputs.size() != 2)
        return false;
    const Id root = tree.origins[0], inner = tree.origins[1];
    std::unordered_set<Id> needed(family.origins.begin(), family.origins.end());
    std::vector<Id> ordered;
    for (const auto& block : function.blocks)
        for (const auto& instruction : block.instructions) {
            const auto& term = instruction.term;
            if (std::ranges::find(family.origins, term.id) != family.origins.end()) {
                ordered.push_back(term.id);
                needed.insert(term.inputs.begin(), term.inputs.end());
            }
        }
    // Only the priced cut and its immediate ports have a local shape view.
    // There is still a single SSA definition and a single emitted function.
    std::unordered_map<Id, Term> ports;
    gpu::Terms before;
    for (const auto& block : function.blocks)
        for (const auto& instruction : block.instructions) {
            const auto& term = instruction.term;
            if (needed.contains(term.id))
                before.emplace(term.id, &ports.emplace(term.id, term).first->second);
        }
    if (ports.size() != needed.size() || !ports.contains(root) || !ports.contains(inner))
        return false;
    const auto& outer_args = ports.at(root).inputs;
    const auto& inner_args = ports.at(inner).inputs;
    if (outer_args.size() != 2 || inner_args.size() != 2)
        return false;
    Term first = ports.at(inner), last = ports.at(root);
    if (outer_args[0] == inner) {
        first.inputs = {inner_args[1], outer_args[1]};
        last.inputs = {inner_args[0], inner};
    } else if (outer_args[1] == inner) {
        first.inputs = {outer_args[0], inner_args[0]};
        last.inputs = {inner, inner_args[1]};
    } else
        return false;
    // The source planner has already resolved any two-argument helper to
    // a pure product. Give its ports the ordinary matrix price here too.
    first.op = last.op = ports.at(inner).op = ports.at(root).op = "matmul";
    gpu::Terms after = before;
    after[inner] = &first;
    after[root] = &last;
    auto launches = candidate.launches;
    launches.front().kernel.inputs = last.inputs;
    InvocationPrice reference, library, device;
    for (const auto& site : visits) {
        const auto facts = semantics::edge_types(*site.summary, *site.edge);
        for (auto& [id, term] : ports)
            if (const auto it = facts.find(id); it != facts.end())
                term.type = it->second;
        const auto& a = ports.at(first.inputs[0]).type;
        const auto& b = ports.at(first.inputs[1]).type;
        const std::array<semantics::TensorFacts, 2> operands{{{a}, {b}}};
        first.type = {};
        first.type = semantics::infer_tensor(first, operands).type;
        last.type = ports.at(root).type;
        const auto& rhs = after.at(last.inputs[1])->type;
        if (!rhs.shape || rhs.shape->size() != 2)
            return false;
        const auto base = gpu::Pricing(before, options, &locals).original(ordered);
        const gpu::Pricing updated(after, options);
        const auto plain = updated.original(ordered);
        const auto fused = updated.sequence(launches, std::span<const Id>(&inner, 1));
        if (!base || !plain || !fused || !fused->work || !std::isfinite(fused->us))
            return false;
        reference.add(*base, site.count);
        library.add(*plain, site.count);
        device.add(*fused, site.count);
    }
    family.original = reference.mean();
    compare_ordered(family, tree, library.mean(), device.mean());
    return true;
}

// Standard operators already own the Python cut (including all deletions).
// Bind an optional device implementation at that very same cut so measured
// variants can choose the library, a generated kernel, or the original.
std::optional<Family>
bind_standard(const Context& context, const StandardOp& op) {
    if (op.requires_module_dispatch
        || op.operands.empty()
        || (op.fp32_only && semantics::element_name(context.settings.dtype) != "fp32"))
        return {};
    if (std::ranges::any_of(op.operands, [](const auto& operand) {
            return operand.find_first_of("([") != std::string::npos;
        }))
        return {};
    gpu::Kernel kernel{{KernelFamily::Pointwise, op.operands.size(), {}}, op.inputs, op.members};
    bool dynamic = false;
    if (op.op == "rms_norm") {
        kernel.program.family = KernelFamily::RmsNorm;
        kernel.program.bias = op.operands.size() == 2;
        kernel.program.epsilon = op.epsilon;
        dynamic = !op.epsilon && !op.epsilon_expression.empty();
    } else if (op.op == "softmax") {
        kernel.program.family = KernelFamily::Softmax;
    } else if (op.op == "hardswish" || op.op == "hardsigmoid" || op.op == "silu") {
        semantics::Term normalized;
        normalized.id = op.root;
        normalized.op = op.op;
        normalized.inputs = op.inputs;
        auto lowered = gpu::lower({{op.root, &normalized}}, op.root, op.members);
        if (!lowered)
            return {};
        kernel.program = std::move(lowered->program);
    } else {
        return {};
    }
    auto family = library_family(context, op, &kernel);
    if (family.alternatives.empty())
        return {};
    auto& variant = family.alternatives.front();
    variant.name = device(context) + "." + op.op;
    if (!detail::offer_device(context, family, variant))
        return {};
    if (context.settings.backend != Backend::Auto) {
        // Break structural ties in favor of a user-requested backend only.
        variant.gain += .25;
    }
    auto site = gpu::emit_site(
        context,
        op.location.file,
        kernel,
        op.op + "_" + std::to_string(op.location.begin),
        nullptr,
        dynamic
    );
    if (!site)
        return {};
    variant.reason = "Bind " + op.op + " to a generated inference kernel";
    site->span = op.location;
    site->result = op.root;
    site->arguments = op.operands;
    // A reference to the author's expression is both smaller and a better
    // downstream graph than another library-version dispatch on a miss.
    site->reference = "(" + op.reference + ")";
    if (dynamic)
        site->arguments.push_back(op.epsilon_expression);
    variant.edits.front().replacement = site->expression(context);
    variant.devices.push_back(std::move(site));
    return family;
}

} // namespace

Families
graph_fusion(const Context& context, std::span<const Family> ssa) {
    Families result;
    const auto& settings = context.settings;
    const bool automatic = settings.backend == Backend::Auto;
    if (settings.training
        || settings.backend == Backend::Torch
        || settings.backend == Backend::Inductor
        || (!settings.vendor.empty() && settings.vendor != "nvidia")
        || (automatic
            && ((!settings.inference && !settings.frozen)
                || !context.target
                || settings.vendor != "nvidia")))
        return result;
    const gpu::Options options{
        settings.backend == Backend::Cuda ? kernels::Backend::Cuda : kernels::Backend::Triton,
        context.policy.numerics,
        std::string(semantics::element_name(settings.dtype)),
        context.target
    };
    std::map<std::string, std::unordered_set<Id>> named;
    std::map<std::string, std::unordered_map<Id, const Family*>> trees;
    for (const Family& family : ssa)
        if (family.product)
            trees[family.symbol].emplace(family.product->root, &family);
    for (const auto& op : recognize_standard(context)) {
        named[op.symbol].insert(op.root);
        if (auto alternative = bind_standard(context, op))
            result.push_back(std::move(*alternative));
    }
    for (const auto& function : context.optimized.functions) {
        const auto* original = context.function(function.symbol);
        if (!original
            || !original->location.known()
            || function.symbol.ends_with(".__init__")
            || original->attributes.contains("kernel"))
            continue;
        if ((automatic || settings.backend == Backend::Triton)
            && (settings.inference || settings.frozen))
            gpu::append_linear(context, *original, function, result);
        gpu::append_rotary(context, *original, function, result);
        std::vector<gpu::Choice> generated;
        if (!context.graph_plans)
            generated = gpu::plan(function, options);
        const auto& choices =
            context.graph_plans ? context.graph_plans->at(function.symbol) : generated;
        if (choices.empty())
            continue;
        gpu::Source source(context, *original, function);
        gpu::Terms definitions;
        if (!source.locals().empty())
            for (const auto& block : function.blocks)
                for (const auto& instruction : block.instructions)
                    definitions.emplace(instruction.term.id, &instruction.term);
        const gpu::Pricing lexical(definitions, options, &source.locals());
        const auto start = result.size();
        std::unordered_set<Id> bundled;
        const auto& products = trees[function.symbol];
        std::unordered_map<Id, const tensor_ir::Edit*> reordered;
        for (const auto& edit : function.edits)
            if (edit.action == tensor_ir::Action::Reassociate && !edit.after.empty())
                reordered.emplace(edit.after.back(), &edit);
        std::unordered_map<Id, SourceSpan> locations;
        for (const auto& term : original->terms)
            locations.emplace(term.id, term.location);
        for (const auto& choice : choices) {
            auto where = locations.find(choice.root);
            if (where == locations.end()
                || !where->second.known()
                || named[function.symbol].contains(choice.root))
                continue;
            const auto strategy = choice.alternatives.back().strategy;
            const Family* tree = nullptr;
            const tensor_ir::Edit* reorder = nullptr;
            for (const Id member : choice.members) {
                if (auto match = products.find(member); match != products.end())
                    tree = match->second;
                if (auto match = reordered.find(member); match != reordered.end())
                    reorder = match->second;
            }
            if (tree || reorder) {
                if (!tree || strategy != gpu::Strategy::Fuse)
                    continue;
                if (context.target) {
                    // A calibration or a pin on the smaller cut keeps its
                    // original measurement boundary and site name.
                    const detail::SourceProfile profile(*context.target, *tree);
                    if (profile.requested() || profile.calibrated())
                        continue;
                }
                const auto& candidate = choice.alternatives.front();
                const auto& kernel = candidate.launches.front().kernel;
                if (kernel.program.family != KernelFamily::Gemm
                    || kernel.program.transpose_b
                    || kernel.inputs[0] == kernel.inputs[1])
                    continue;
                auto combined = render(context, source, choice, candidate, where->second, tree);
                if (!combined)
                    continue;
                Family family{
                    "gpu_product_tree",
                    function.symbol,
                    where->second,
                    {std::move(*combined)},
                    {},
                    choice.members
                };
                for (Id id : tree->origins)
                    if (std::ranges::find(family.origins, id) == family.origins.end())
                        family.origins.push_back(id);
                if (reorder) {
                    const auto& linked = context.linked.program.functions;
                    const auto body =
                        std::ranges::find(linked, function.symbol, &semantics::Function::symbol);
                    if (body != linked.end())
                        price_tree(
                            family,
                            *tree,
                            candidate,
                            options,
                            source.locals(),
                            *body,
                            function,
                            *reorder
                        );
                } else
                    price_shared_tree(
                        context,
                        function,
                        *tree,
                        candidate,
                        options,
                        source.locals(),
                        family
                    );
                if (std::ranges::any_of(family.alternatives, [&](const Alternative& alt) {
                        return detail::offer_device(context, family, alt);
                    }))
                    result.push_back(std::move(family));
                continue;
            }
            const char* rule = strategy == gpu::Strategy::Recompute ? "gpu_fanout"
                               : strategy == gpu::Strategy::Fuse    ? "gpu_fusion"
                                                                    : "gpu_tile";
            Family
                family{rule, function.symbol, where->second, {}, choice.original, choice.members};
            const bool local = std::ranges::any_of(choice.members, [&](Id id) {
                return source.locals().contains(id);
            });
            if (local && family.original)
                family.original->peak_bytes = lexical.local_peak(choice.members);
            for (const auto& candidate : choice.alternatives) {
                if (automatic
                    && !detail::SourceProfile(*context.target, family)
                            .compares(
                                device(context) + "." + std::string(gpu::name(candidate.strategy)),
                                family.original,
                                candidate.cost
                            ))
                    continue;
                if (auto alternative = render(context, source, choice, candidate, family.anchor)) {
                    if (local && !candidate.library.empty())
                        alternative->cost = lexical.mixed(choice.root, candidate);
                    if (candidate.strategy == gpu::Strategy::LibraryGemm
                        || candidate.strategy == gpu::Strategy::LibraryConsumers
                        || candidate.strategy == gpu::Strategy::Materialize)
                        for (const auto& launch : candidate.launches)
                            bundled.insert(launch.root);
                    family.alternatives.push_back(std::move(*alternative));
                }
            }
            if (!family.alternatives.empty())
                result.push_back(std::move(family));
        }
        // Independent local cuts would each omit their shared tensor and
        // bypass pinned choices. The joint alternatives account for it once.
        if (!bundled.empty()) {
            auto duplicate = [&](const Family& family) {
                return family.rule == "gpu_fusion"
                       && !family.origins.empty()
                       && bundled.contains(family.origins.back());
            };
            result.erase(
                std::remove_if(result.begin() + start, result.end(), duplicate),
                result.end()
            );
        }
    }
    return result;
}

} // namespace proofline::transformation::deploy
