#include "proofline/transformation/graph_fusion.hpp"

#include "graph_fusion_composition.hpp"
#include "graph_fusion_cost.hpp"
#include "graph_fusion_patterns.hpp"
#include "projection_cost.hpp"
#include "proofline/foundation/contraction.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/placement.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "structural_gain.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <ranges>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {

Options
Options::for_dtype(std::string_view format) const {
    Options result = *this;
    if (!explicit_dtype && !format.empty()) {
        result.dtype = semantics::element_name(format);
        if (result.dtype != semantics::element_name(dtype))
            result.target = formats ? formats->resolve(result.dtype) : nullptr;
    }
    return result;
}

namespace {

// An observed result is stronger than an input hint: e.g. a promoted
// result and an ancillary integer mask do not define the same ABI.
template <typename Inputs>
std::string
infer_dtype(const Options& options, const semantics::ValueType& result, Inputs&& inputs) {
    const auto arithmetic = [](const semantics::ValueType& type) -> std::string_view {
        const auto format = semantics::element_name(type.dtype);
        return std::ranges::contains(machine::accelerator_formats, format) ? format
                                                                           : std::string_view{};
    };
    if (!options.explicit_dtype) {
        if (const auto format = arithmetic(result); !format.empty())
            return std::string(format);
        for (const auto* input : inputs)
            if (input)
                if (const auto format = arithmetic(*input); !format.empty())
                    return std::string(format);
    }
    return std::string(semantics::element_name(options.dtype));
}

} // namespace

std::string
arithmetic_dtype(
    const Options& options,
    const semantics::ValueType& result,
    std::span<const semantics::ValueType* const> inputs
) {
    return infer_dtype(options, result, inputs);
}

std::string
arithmetic_dtype(
    const Terms& terms,
    const Options& options,
    Id result,
    std::span<const Id> inputs
) {
    const auto type = [&](Id input) -> const semantics::ValueType* {
        const auto it = terms.find(input);
        return it == terms.end() ? nullptr : &it->second->type;
    };
    return infer_dtype(options, terms.at(result)->type, inputs | std::views::transform(type));
}

std::string
PortIssue::reason() const {
    return "Operand %" + std::to_string(operand) + " " + detail;
}

std::optional<PortIssue>
OperandDomain::accept(Id id, const semantics::ValueType& type) {
    using Kind = PortIssue::Kind;
    const auto place = semantics::placement(type.device);
    if (place == semantics::Placement::Cpu || place == semantics::Placement::Other)
        return PortIssue{id, Kind::NonCuda, "is placed on " + type.device};
    if (place == semantics::Placement::Cuda) {
        const auto joined = semantics::common_device(device_, type.device);
        if (!joined)
            return PortIssue{
                id,
                Kind::MixedDevices,
                "is on " + type.device + " rather than " + device_
            };
        if (*joined != device_)
            device_ = *joined;
    }
    const std::string_view dtype = semantics::element_name(type.dtype);
    if (!dtype.empty() && dtype != "?" && dtype != "*" && dtype != "unknown" && dtype != dtype_)
        return PortIssue{id, Kind::Dtype, "uses " + type.dtype + " rather than " + dtype_};
    if (type.layout.contains("sparse") || type.layout.contains("mkldnn"))
        return PortIssue{id, Kind::Layout, "has unsupported layout " + type.layout};
    return {};
}

std::string_view
contract(rewrites::Numerics policy) {
    switch (policy) {
    case rewrites::Numerics::Exact:
        return "exact";
    case rewrites::Numerics::Algebraic:
        return "algebraic";
    case rewrites::Numerics::Numerical:
        return "numerical";
    }
    throw std::invalid_argument("Unknown graph fusion numerics");
}

std::string_view
name(Strategy strategy) {
    switch (strategy) {
    case Strategy::Fuse:
        return "fuse";
    case Strategy::FuseApprox:
        return "fuse_sfu_fma";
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
    case Strategy::PackTileRecompute:
        return "pack_tile_recompute";
    case Strategy::LibraryEpilogue:
        return "library_epilogue";
    case Strategy::NamedLibrary:
        return "named_library";
    case Strategy::PrepackEpilogue:
        return "prepack_epilogue";
    case Strategy::PrepackTile:
        return "prepack_tile";
    case Strategy::PrepackJoint:
        return "prepack_joint";
    }
    throw std::invalid_argument("Unknown graph fusion strategy");
}

namespace {
using kernels::KernelFamily;
using kernels::KernelProgram;
using semantics::Term;
using Ids = std::vector<Id>;
using Set = std::unordered_set<Id>;

std::optional<PortIssue>
workload_mismatch(
    const Terms& terms,
    const Options& options,
    const Choice& choice,
    const Candidate& candidate
) {
    if (candidate.strategy == Strategy::NamedLibrary)
        return {};
    if (!candidate.launches.empty() && std::ranges::all_of(choice.outputs, [&](Id id) {
            return semantics::host_only(*terms.at(id));
        }))
        return PortIssue{
            choice.root,
            PortIssue::Kind::HostValue,
            "is consumed solely by host arithmetic"
        };
    for (const Launch& launch : candidate.launches) {
        OperandDomain domain(launch.kernel.effective_dtype(options.dtype));
        const auto inspect = [&](Id id) -> std::optional<PortIssue> {
            const auto term = terms.find(id);
            if (term == terms.end())
                return {};
            if (!semantics::is_tensor_operand(*term->second))
                return PortIssue{id, PortIssue::Kind::HostValue, "is a non-tensor value"};
            return domain.accept(id, term->second->type);
        };
        for (const Id input : launch.kernel.inputs)
            if (auto issue = inspect(input))
                return issue;
        // A trace can observe the output's device or dtype without any
        // corresponding input metadata. Internal comparisons are predicate
        // slots, not output tensors, so only check actual launch exits.
        if (auto issue = inspect(launch.root))
            return issue;
        if (choice.pattern && choice.outputs.size() > 1)
            for (const Id output : choice.outputs)
                if (auto issue = inspect(output))
                    return issue;
    }
    return {};
}

enum class Kind { Boundary, Pointwise, Row, Product };

Kind
kind(const Term& term) {
    if (!term.dependencies.empty())
        return Kind::Boundary;
    switch (tensor_ir::classify(term)) {
    case tensor_ir::Operator::Product:
        return Kind::Product;
    case tensor_ir::Operator::Reduction:
        return Kind::Row;
    case tensor_ir::Operator::Pointwise:
        return Kind::Pointwise;
    default:
        return Kind::Boundary;
    }
}

struct Vertex {
    Kind kind{};
    std::size_t epoch{};
    Id group{};
    Ids users{};
    bool exposed{};
    std::size_t position{};
};

bool
separate_bias(const Kernel& kernel, const Terms& terms) {
    return kernel.program.family == KernelFamily::Gemm
           && kernel.program.bias
           && std::ranges::any_of(kernel.members, [&](Id id) { return terms.at(id)->op == "add"; });
}

// For untimed cuts, compare the panel traffic of the actual schedule
// against the intermediate it removes. These are requests by thread
// blocks, not predictions of DRAM misses or elapsed time. Only an observed
// or modeled target can price cache reuse and occupancy.
bool
retain_product(const Terms& terms, const Options& options, const Launch& launch) {
    const Kernel& kernel = launch.kernel;
    const KernelProgram& program = kernel.program;
    if (program.family != KernelFamily::Gemm || kernel.implementation != Implementation::Generated)
        return false;
    const std::size_t activations =
        std::ranges::count_if(
            program.program,
            [](const auto& step) { return step.op != kernels::Op::Constant; }
        )
        + separate_bias(kernel, terms);
    if (!activations && !launch.prelude)
        return true;
    const auto& lhs = operand_type(terms, kernel.inputs.front());
    const auto left = machine::projection_matrix(lhs);
    const auto result = machine::projection_matrix(terms.at(launch.root)->type);
    if (!left || !result)
        return kernel.prepared_weight.has_value();
    const double m = left->rows, k = left->cols, n = result->cols;
    const auto shape = static_shape(lhs);
    if (!shape)
        return false;
    const auto guard = kernels::plan_kernel(
        program,
        options.backend,
        kernel.dtype,
        contract(options.numerics),
        *shape
    );
    if (!guard.supported || !guard.block)
        return false;
    const double rows = guard.block, columns = program.matrix.tile_n(guard.block);
    if (kernel.prepared_weight) {
        // A frozen transpose replaces strided gathers with coalesced loads.
        // Charge its read and write against the lifetime of the removed
        // intermediate. Unknown reuse receives credit for one invocation.
        const double reuse = options.target ? std::max<std::size_t>(1, options.target->reuse) : 1;
        const double saved = m * (activations * n + (launch.prelude ? k : 0.));
        return m < rows || saved * reuse < k * n;
    }
    // A dense, coalesced dot has no gather/predication disadvantage.
    // A scalar IEEE transpose, a partial output tile, or a rematerialized
    // left operand must recover its extra panel requests through fusion.
    if (!launch.prelude && !(kernel.dtype == "fp32" && program.transpose_b) && n >= columns)
        return false;
    const double inputs = launch.prelude ? launch.prelude->input_count : 1;
    const double rereads =
        (std::ceil(n / columns) - 1.) * m * k * inputs + (std::ceil(m / rows) - 1.) * k * n;
    const double saved = 2. * m * (activations * n + (launch.prelude ? k : 0.));
    return rereads >= saved;
}

// Partition a straight-line island in reverse dataflow order. Users of a
// diamond may agree on one launch, even when the producer has several uses.
// Only disagreement creates a materialization boundary worth reconsidering.
class Partition {
    // A mathematical program can have either or both providers. In
    // particular, framework projections do not inherit device codegen's
    // precision table, index width or workgroup geometry.
    struct Program {
        Kernel body;
        bool generated;
        std::optional<Strategy> library;
    };

    const Terms& terms_;
    const semantics::Computation& computation_;
    const Options& options_;
    std::unordered_map<Id, Vertex> vertices_;
    std::map<Id, Ids> groups_;
    std::map<Id, Program> programs_;
    std::unordered_map<Id, Ids> metadata_;
    std::optional<fusion::Graph> dependencies_;

    bool
    valid(const KernelProgram& program, Id first, std::string_view dtype) const {
        const auto dims = kernel_shape(operand_type(terms_, first), program);
        return dims
               && kernels::plan_kernel(
                      program,
                      options_.backend,
                      dtype,
                      contract(options_.numerics),
                      *dims
               )
                      .supported;
    }

    std::optional<Program>
    compile(Id root, std::span<const Id> members) const {
        auto program = lower(terms_, root, members);
        if (!program)
            return {};
        program->dtype = arithmetic_dtype(terms_, options_, root, program->inputs);
        const bool generated = valid(program->program, program->inputs.front(), program->dtype);
        std::optional<Strategy> library;
        if (program->program.family == KernelFamily::Gemm) {
            if (options_.numerics != rewrites::Numerics::Exact
                && program->program.program.empty()
                && separate_bias(*program, terms_))
                library = Strategy::NamedLibrary;
            else if (library_epilogue(*program))
                library = Strategy::LibraryEpilogue;
        }
        if (!generated && !library)
            return {};
        if (generated && program->program.family == KernelFamily::Gemm)
            schedule_product(*program, terms_, options_.for_dtype(program->dtype));
        if (const auto it = metadata_.find(root); it != metadata_.end())
            program->metadata = it->second;
        return Program{std::move(*program), generated, library};
    }

    static bool
    join(Kind from, Kind to) {
        return from == Kind::Pointwise ? (to == Kind::Pointwise || to == Kind::Row)
                                       : from == Kind::Product && to == Kind::Pointwise;
    }

    // A row's own bound axis is consumed by lowering. Remove a metadata
    // use of its data operand only if *all* uses of that metadata stay
    // within the same query. A returned shape or another reader still
    // requires the original tensor at the point where its shape is read.
    void
    fold_axes(const Term& row) {
        const auto axis =
            semantics::option_slot(row, row.op == "softmax" ? "dim" : "normalized_shape");
        if (!axis || row.inputs.empty())
            return;
        const Id data = row.inputs[semantics::data_slot(row)];
        const auto producer = vertices_.find(data);
        if (producer == vertices_.end() || producer->second.users.size() < 2)
            return;
        Ids pending{row.inputs[*axis]};
        Set private_reads;
        while (!pending.empty()) {
            const Id id = pending.back();
            pending.pop_back();
            if (id == data || private_reads.contains(id) || !vertices_.contains(id))
                continue;
            const Term& term = *terms_.at(id);
            const auto value = semantics::value_kind(term);
            if (term.inputs.empty()
                || (value != semantics::ValueKind::Scalar
                    && value != semantics::ValueKind::Dimensions)
                || term.effect != semantics::Effect::Pure
                || !term.dependencies.empty()
                || !term.writes.empty())
                continue;
            private_reads.insert(id);
            pending.insert(pending.end(), term.inputs.begin(), term.inputs.end());
        }
        if (private_reads.empty())
            return;
        for (const Id id : private_reads) {
            const auto& v = vertices_.at(id);
            if (v.exposed || std::ranges::any_of(v.users, [&](Id user) {
                    return user != row.id && !private_reads.contains(user);
                }))
                return;
        }
        const auto folded = std::erase_if(producer->second.users, [&](Id user) {
            return private_reads.contains(user);
        });
        if (folded) {
            Ids& metadata = metadata_[row.id];
            metadata.assign(private_reads.begin(), private_reads.end());
            std::ranges::sort(metadata, {}, [&](Id id) { return vertices_.at(id).position; });
        }
    }

    void
    partition(const tensor_ir::Block& block) {
        vertices_.reserve(block.instructions.size());
        std::size_t epoch = 0;
        for (const auto& instruction : block.instructions) {
            const Term& term = instruction.term;
            const Id id = term.id;
            if (term.effect != semantics::Effect::Pure || !term.dependencies.empty())
                ++epoch;
            Vertex& value = vertices_.try_emplace(id).first->second;
            value.epoch = epoch;
            value.position = vertices_.size() - 1;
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
        for (const auto& launch : block.launches)
            for (const Id id : launch.members) {
                const Term& term = *terms_.at(id);
                Vertex& vertex = vertices_.at(id);
                vertex.kind = kind(term);
                if (vertex.kind == Kind::Row)
                    fold_axes(term);
            }
        group(block);
        // A non-last-axis reduction or an unsupported scalar mode is a
        // boundary, not a reason to discard the whole surrounding island.
        // Refine only failed groups, then rebuild the partition once.
        bool split = false;
        for (const auto& [root, members] : groups_) {
            if (programs_.contains(root) || members.size() < 2)
                continue;
            for (const Id id : members)
                if (!compile(id, std::span(&id, 1))) {
                    vertices_.at(id).kind = Kind::Boundary;
                    split = true;
                }
        }
        if (split)
            group(block);
    }

    // A many-input pointwise join may be a legal kernel on its own but
    // cannot always run inside a GEMM accumulator. Preserve each independent
    // matrix arm up to that join, including any locally feasible epilogue.
    // This also exposes the matrix to prelude fusion on the opposite edge.
    void
    product_arm(Id matrix, Id group) {
        Ids path{matrix};
        for (;;) {
            const Vertex& vertex = vertices_.at(path.back());
            if (vertex.exposed || vertex.users.size() != 1)
                break;
            const Id use = vertex.users.front();
            const Vertex& consumer = vertices_.at(use);
            if (consumer.group != group || consumer.kind != Kind::Pointwise)
                break;
            const Term& term = *terms_.at(use);
            const bool joins = std::ranges::any_of(term.inputs, [&](Id operand) {
                const auto input = terms_.find(operand);
                return operand != path.back()
                       && (input == terms_.end() || input->second->op != "constant");
            });
            // A column bias can still be absorbed by the matrix load.
            if (joins && (path.size() > 1 || term.op != "add"))
                break;
            path.push_back(use);
            if (joins)
                break;
        }
        std::optional<Program> best;
        // An unsupported epilogue need not suppress the preceding operations.
        // Query the backend once for a complete arm, then bisect failures.
        std::size_t accepted = 0, rejected = path.size() + 1, n = path.size();
        while (rejected > accepted + 1) {
            auto candidate = compile(path[n - 1], std::span(path).first(n));
            if (candidate) {
                best = std::move(candidate);
                accepted = n;
            } else
                rejected = n;
            n = accepted + (rejected - accepted) / 2;
        }
        if (best)
            programs_.try_emplace(path[accepted - 1], std::move(*best));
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
            if (!program && members.size() > 1) {
                Ids suffix;
                for (Id id : members) {
                    if (vertices_.at(id).kind == Kind::Product)
                        product_arm(id, root);
                    else
                        suffix.push_back(id);
                }
                if (!suffix.empty() && suffix.size() < members.size())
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
    add(Choice& choice,
        Strategy strategy,
        std::vector<Launch> launches,
        Ids library = {},
        std::size_t prefix = 0) const {
        if (launches.empty())
            return;
        Candidate candidate{strategy, std::move(launches), {}, std::move(library)};
        candidate.library_prefix = prefix;
        if (choice.dtype.empty())
            choice.dtype = candidate.launches.front().kernel.dtype;
        const Options local = options_.for_dtype(choice.dtype);
        const Pricing pricing(terms_, local);
        if (choice.alternatives.empty())
            choice.original = pricing.original(choice.members);
        candidate.cost = pricing.mixed(candidate);
        // The fixed tile can exceed a profile's workgroup resources even
        // while the same matrix has a feasible library implementation.
        if (candidate.cost && !std::isfinite(candidate.cost->us))
            return;
        choice.alternatives.push_back(std::move(candidate));
    }

    // A view can reverse the address map, but only a prepared state tensor
    // changes the contiguous dimension. Keep the logical weight port for
    // invalidation and reference execution. A fresh schedule describes the
    // new physical order, including its register and shared-panel footprint.
    void
    add_prepared(Choice& choice, const Launch& source) const {
        const Kernel& program = source.kernel;
        if (!options_.frozen
            || options_.training
            || options_.backend != kernels::Backend::Triton
            || program.program.family != KernelFamily::Gemm
            || !program.program.transpose_b
            || program.dtype != "fp32")
            return;
        const Id weight = program.inputs[program.inputs.size() - 1 - program.program.bias];
        const auto* state = computation_.state(weight);
        if (!state || state->absent)
            return;
        Launch prepared = source;
        Kernel& kernel = prepared.kernel;
        kernel.prepared_weight = weight;
        kernel.program.transpose_b = false;
        schedule_product(
            kernel,
            terms_,
            options_.for_dtype(kernel.dtype),
            source.prelude.has_value()
        );
        add(choice,
            source.prelude ? Strategy::PrepackTile : Strategy::PrepackEpilogue,
            {std::move(prepared)});
    }

    // A jointly scheduled region cannot import one of its own results
    // through an external path. Build this index once, only for blocks
    // with an actual fanout. SSA IDs may differ from execution order.
    const fusion::Graph&
    dependencies(const tensor_ir::Block& block) {
        if (!dependencies_) {
            Ids order;
            std::vector<Ids> parents;
            order.reserve(block.instructions.size());
            parents.reserve(block.instructions.size());
            for (const auto& item : block.instructions) {
                order.push_back(item.term.id);
                auto& edges = parents.emplace_back(item.term.inputs);
                edges.insert(edges.end(), item.fences.begin(), item.fences.end());
            }
            dependencies_.emplace(order, parents);
        }
        return *dependencies_;
    }

    std::optional<Choice>
    fanout(const tensor_ir::Block& block, Id root, const Kernel& producer) {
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
        choice.topology = Topology::Fanout;
        choice.outputs.assign(sinks.begin(), sinks.end());
        std::ranges::sort(choice.outputs, {}, [&](Id id) { return vertices_.at(id).position; });
        std::vector<Launch> material, recomputed;
        material.push_back({root, producer});
        Ids closure;
        for (const Id sink : choice.outputs) {
            const auto match = programs_.find(sink);
            if (match == programs_.end() || !match->second.generated)
                return {};
            const Kernel& consumer = match->second.body;
            if (consumer.program.family == KernelFamily::Gemm
                || std::ranges::find(consumer.inputs, root) == consumer.inputs.end())
                return {};
            Ids joined = producer.members;
            joined.insert(joined.end(), consumer.members.begin(), consumer.members.end());
            auto combined = compile(sink, joined);
            if (!combined || !combined->generated)
                return {};
            closure.insert(
                closure.end(),
                combined->body.metadata.begin(),
                combined->body.metadata.end()
            );
            choice.members
                .insert(choice.members.end(), consumer.members.begin(), consumer.members.end());
            material.push_back({sink, consumer});
            recomputed.push_back({sink, std::move(combined->body)});
        }
        closure.insert(closure.end(), choice.members.begin(), choice.members.end());
        if (!dependencies(block).convex(closure))
            return {};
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
            mixed.library_prefix = !mixed.library.empty() && mixed.library.front() == root;
            add(choice, Strategy::Materialize, std::move(material));
            if (!mixed.library.empty())
                add(choice,
                    mixed.strategy,
                    std::move(mixed.launches),
                    std::move(mixed.library),
                    mixed.library_prefix);
        }
        add(choice, Strategy::Recompute, std::move(recomputed));
        if (choice.alternatives.empty())
            return {};
        return choice;
    }

    // A tile may read the entire channel pack directly in register order.
    // Every projection must be internal to this schedule; an escaping value
    // or a competing user needs a separate materialization decision.
    std::optional<ProjectionPack>
    projection_pack(const Kernel& producer) const {
        if (!options_.frozen || producer.inputs.size() < 2)
            return {};
        if (options_.policy) {
            if (!rewrites::pack(producer.inputs.size(), *options_.policy).apply)
                return {};
        } else {
            const rewrites::RewritePolicy policy{.numerics = options_.numerics};
            if (!rewrites::pack(producer.inputs.size(), policy).apply)
                return {};
        }
        ProjectionPack pack{};
        const Set internal(producer.members.begin(), producer.members.end());
        const Vertex& sink = vertices_.at(producer.members.back());
        for (const Id id : producer.inputs) {
            const auto v = vertices_.find(id);
            if (v == vertices_.end()
                || v->second.kind != Kind::Product
                || v->second.epoch != sink.epoch
                || v->second.exposed
                || !std::ranges::all_of(v->second.users, [&](Id user) {
                       return internal.contains(user);
                   }))
                return {};
            const auto projection =
                semantics::state_projection(*terms_.at(id), computation_, terms_);
            if (!projection)
                return {};
            if (pack.projections.empty())
                pack.input = projection->input;
            else if (projection->input != pack.input)
                return {};
            pack.projections.push_back(id);
            pack.bias |= projection->bias.has_value();
        }
        return pack;
    }

    void
    compose_pack(Choice& choice, const ProjectionPack& pack) const {
        const std::size_t ordinary = choice.alternatives.size();
        choice.alternatives.reserve(ordinary + 2);
        for (std::size_t i = 0; i < ordinary; ++i) {
            Candidate& candidate = choice.alternatives[i];
            if (candidate.strategy == Strategy::TileRecompute
                || candidate.strategy == Strategy::PrepackTile) {
                Candidate& combined = choice.alternatives.emplace_back(candidate);
                combined.strategy = candidate.strategy == Strategy::TileRecompute
                                        ? Strategy::PackTileRecompute
                                        : Strategy::PrepackJoint;
                combined.pack = pack;
            }
            candidate.library.insert(
                candidate.library.begin(),
                pack.projections.begin(),
                pack.projections.end()
            );
            candidate.library_prefix += pack.projections.size();
        }
        choice.members
            .insert(choice.members.begin(), pack.projections.begin(), pack.projections.end());
        price_projection_pack(terms_, options_.for_dtype(choice.dtype), pack, choice);
    }

    std::optional<Launch>
    with_prelude(Id root, const Kernel& product, const Kernel& producer) const {
        const auto& shape0 = operand_type(terms_, producer.inputs.front()).shape;
        if (shape0 && shape0->empty())
            return {};
        Kernel fused = product;
        fused.inputs.erase(fused.inputs.begin());
        fused.inputs.insert(fused.inputs.begin(), producer.inputs.begin(), producer.inputs.end());
        fused.members
            .insert(fused.members.begin(), producer.members.begin(), producer.members.end());
        KernelProgram prefix = producer.program;
        for (const Id input : producer.inputs) {
            const auto& shape1 = operand_type(terms_, input).shape;
            if (shape0 && shape1 && *shape0 != *shape1)
                return {};
        }
        // Known equal extents and unknown dynamic extents share one kernel:
        // the launcher flattens equal leading dimensions before dispatch.
        prefix.broadcast_inputs.clear();
        schedule_product(fused, terms_, options_.for_dtype(fused.dtype), true);
        return Launch{root, std::move(fused), std::move(prefix)};
    }

    // Two products share the activation between them. The producer's
    // epilogue and the consumer's tiled prelude are alternative homes for
    // that same computation. Compare them on the full live boundary.
    std::optional<Choice>
    pipeline(Id root, const Kernel& product, const Kernel& producer) const {
        const auto matrix = std::ranges::find_if(producer.members, [&](Id id) {
            return kind(*terms_.at(id)) == Kind::Product;
        });
        if (matrix == producer.members.end() || matrix + 1 == producer.members.end())
            return {};
        const Id left = product.inputs.front();
        const auto elementwise = compile(left, Ids(matrix + 1, producer.members.end()));
        if (!elementwise
            || !elementwise->generated
            || elementwise->body.program.family != KernelFamily::Pointwise
            || elementwise->body.inputs.size() != 1
            || elementwise->body.inputs.front() != *matrix)
            return {};
        auto fused = with_prelude(root, product, elementwise->body);
        if (!fused)
            return {};
        Choice choice{root, producer.members};
        choice.topology = Topology::Pipeline;
        choice.members.insert(choice.members.end(), product.members.begin(), product.members.end());
        if (count(product) > 1)
            add(choice, Strategy::Materialize, {{left, producer}, {root, product}});
        add(choice, Strategy::LibraryGemm, {{left, producer}}, product.members);
        Ids prior(producer.members.begin(), matrix + 1);
        const std::size_t before = prior.size();
        add(choice, Strategy::TileRecompute, {std::move(*fused)}, std::move(prior), before);
        if (choice.alternatives.empty())
            return {};
        return choice;
    }

    std::optional<Choice>
    tile(Id root, const Kernel& product) const {
        if (options_.backend != kernels::Backend::Triton
            || product.program.family != KernelFamily::Gemm)
            return {};
        const Id left = product.inputs.front();
        const auto found = programs_.find(left);
        if (found == programs_.end() || !found->second.generated)
            return {};
        const Vertex& edge = vertices_.at(left);
        if (edge.exposed || edge.epoch != vertices_.at(root).epoch || edge.users.size() != 1)
            return {};
        const Kernel& producer = found->second.body;
        if (producer.program.family == KernelFamily::Gemm)
            return pipeline(root, product, producer);
        if (producer.program.family != KernelFamily::Pointwise)
            return {};
        auto fused = with_prelude(root, product, producer);
        if (!fused)
            return {};
        Choice choice{root, fused->kernel.members};
        choice.topology = Topology::Tile;
        if (count(producer) > 1 || count(product) > 1)
            add(choice, Strategy::Materialize, {{left, producer}, {root, product}});
        if (producer.members.size() > 1)
            add(choice, Strategy::LibraryGemm, {{left, producer}}, product.members);
        const auto partial = choice.alternatives.size();
        add(choice, Strategy::TileRecompute, {*fused});
        add_prepared(choice, *fused);
        if (choice.alternatives.empty())
            return {};
        if (choice.alternatives.size() > partial)
            if (const auto pack = projection_pack(producer))
                compose_pack(choice, *pack);
        return choice;
    }

    bool
    library_epilogue(const Kernel& kernel) const {
        if (options_.training
            || options_.numerics != rewrites::Numerics::Numerical
            || kernel.inputs.size() != 3
            || !kernels::supports_library_epilogue(kernel.program, kernel.dtype))
            return false;
        // The vendor entry receives two matrix factors and a vector bias.
        // K=0 bypasses the epilogue and unit extents use a separate launch.
        // Symbolic axes are resolved by the same invocation contract at bind time.
        const auto& weight = operand_type(terms_, kernel.inputs[1]).shape;
        const auto& bias = operand_type(terms_, kernel.inputs[2]).shape;
        if (bias && bias->size() != 1)
            return false;
        return !weight
               || (weight->size() == 2 && std::ranges::none_of(*weight, [](const auto& axis) {
                       return axis == "0" || axis == "1";
                   }));
    }

public:
    Partition(const Terms& terms, const semantics::Computation& computation, const Options& options)
        : terms_(terms),
          computation_(computation),
          options_(options) {}

    void
    collect(const tensor_ir::Block& block, std::vector<Choice>& result) {
        if (block.launches.empty())
            return;
        partition(block);
        for (const auto& [root, providers] : programs_) {
            const Kernel& program = providers.body;
            if (providers.generated) {
                if (auto choice = fanout(block, root, program))
                    result.push_back(std::move(*choice));
                if (auto choice = tile(root, program))
                    result.push_back(std::move(*choice));
            }
            const bool fusion_choice = providers.library
                                       || count(program) > 1
                                       || program.program.family == KernelFamily::LayerNorm
                                       || program.program.family == KernelFamily::RmsNorm;
            const bool sfu_approx = options_.numerics == rewrites::Numerics::Numerical
                                    && providers.generated
                                    && kernels::has_sfu_approx_ops(program.program);
            if (fusion_choice || sfu_approx) {
                Choice choice{root, program.members};
                const bool projection = providers.library == Strategy::NamedLibrary;
                if (providers.generated) {
                    if (fusion_choice)
                        add(choice, Strategy::Fuse, {{root, program}});
                    if (sfu_approx) {
                        Kernel approx = program;
                        approx.program.approx_sfu = true;
                        add(choice, Strategy::FuseApprox, {{root, std::move(approx)}});
                    }
                    if (!projection && program.program.family == KernelFamily::Gemm)
                        add_prepared(choice, {root, program});
                }
                if (providers.library) {
                    Kernel library = program;
                    library.implementation =
                        projection ? Implementation::Framework : Implementation::LibraryEpilogue;
                    if (projection)
                        choice.pattern = Pattern{Pattern::Kind::Projection, "linear"};
                    add(choice, *providers.library, {{root, std::move(library)}});
                }
                if (!choice.alternatives.empty())
                    result.push_back(std::move(choice));
            }
        }
    }
};

} // namespace

std::vector<Choice>
plan(const tensor_ir::Function& function, const Options& query) {
    Options options = query;
    std::optional<machine::FormatTargets> formats;
    if (!options.formats && !options.explicit_dtype && options.target)
        options.formats = &formats.emplace(options.target, options.dtype);
    std::vector<Choice> choices;
    Terms terms;
    std::size_t count = 0;
    for (const auto& block : function.compute_blocks())
        count += block.instructions.size();
    terms.reserve(count);
    for (const auto& block : function.compute_blocks()) {
        for (const auto& instruction : block.instructions)
            terms.emplace(instruction.term.id, &instruction.term);
        Partition(terms, function.computation, options).collect(block, choices);
    }
    append_patterns(function, terms, options, choices);
    for (Choice& choice : choices) {
        if (choice.outputs.empty())
            choice.outputs.push_back(choice.root);
        if (choice.dtype.empty())
            choice.dtype = arithmetic_dtype(terms, options, choice.root);
        choice.prefer_generated = options.prefer_generated;
        for (Candidate& candidate : choice.alternatives) {
            if (candidate.strategy == Strategy::LibraryEpilogue
                || (candidate.strategy == Strategy::NamedLibrary && !candidate.launches.empty()))
                candidate.library_call = true;
            candidate.port_issue = workload_mismatch(terms, options, choice, candidate);
            // In an untimed tie, an explicit backend is also a request to
            // emit its supported singleton. Time and storage evidence still
            // compare the actual alternatives on their common boundary.
            if (options.prefer_generated
                && choice.members.size() == 1
                && candidate.strategy == Strategy::Fuse)
                candidate.structural_adjustment = 0.5;
        }
        const bool projection = choice.pattern && choice.pattern->kind == Pattern::Kind::Projection;
        if (!options.visits.empty()
            && (!choice.pattern || choice.pattern->kind != Pattern::Kind::Standard))
            price_bound_shapes(terms, options.for_dtype(choice.dtype), choice);
        if (!options.prefer_generated)
            for (Candidate& candidate : choice.alternatives)
                if ((!candidate.cost || !candidate.cost->us)
                    && std::ranges::any_of(candidate.launches, [&](const Launch& launch) {
                           return retain_product(terms, options, launch);
                       }))
                    candidate.structural_adjustment =
                        -std::max(0., structural_gain(choice, candidate));
        // Never select a numerical SFU approximation structurally without
        // timing evidence showing an SFU wall win (or an explicit pin).
        for (Candidate& candidate : choice.alternatives)
            if (candidate.strategy == Strategy::FuseApprox
                && (!candidate.cost || !candidate.cost->us))
                candidate.structural_adjustment =
                    -std::max(0.25, structural_gain(choice, candidate));
        choice.id = function.symbol + ":gpu:" + std::to_string(choice.root) + ":";
        if (choice.pattern && !projection) {
            choice.id += choice.pattern->op;
            // Output order is observable for a tuple. Two algebraic pairs
            // may have the same last result while their other exits differ.
            if (choice.outputs.size() > 1)
                for (Id output : choice.outputs)
                    choice.id += ":" + std::to_string(output);
        } else if (choice.topology == Topology::Pipeline)
            choice.id += "pipeline";
        else if (choice.topology == Topology::Tile)
            choice.id += name(Strategy::TileRecompute);
        else if (choice.topology == Topology::Fanout)
            choice.id += name(Strategy::Recompute);
        else
            choice.id += name(Strategy::Fuse);
    }
    return choices;
}

double
structural_gain(const Choice& choice, const Candidate& candidate) {
    return candidate.structural_adjustment
           + machine::structural_gain(
               choice.members.size(),
               candidate.launches.size() + candidate.library.size() + candidate.pack.has_value(),
               choice.original,
               candidate.cost
           );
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
    for (const auto& candidate : choice.alternatives) {
        append(std::string(name(candidate.strategy)), candidate.cost);
        variants.back().structural_gain = structural_gain(choice, candidate);
        variants.back().set_library(candidate.library_call, !choice.prefer_generated);
        if (candidate.port_issue) {
            variants.back().legal = false;
            variants.back().reason = candidate.port_issue->reason();
        }
    }
    return machine::choose(target, std::move(site), std::move(variants));
}

} // namespace proofline::transformation::graph_fusion
