#pragma once

#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/linkage.hpp"
#include "proofline/semantics/placement.hpp"
#include "proofline/transformation/decode.hpp"
#include "proofline/transformation/demand.hpp"
#include "proofline/transformation/frozen.hpp"
#include "proofline/transformation/graph_fusion.hpp"
#include "proofline/transformation/products.hpp"
#include "proofline/transformation/spatial.hpp"
#include "proofline/transformation/train_memory.hpp"

#include <memory>
#include <unordered_map>

namespace proofline::transformation::deploy {

using semantics::Id;
using semantics::Invocation;
using semantics::SourceSpan;
using GraphPlans = std::map<std::string, std::vector<graph_fusion::Choice>>;

enum class Backend { Auto, Torch, Inductor, Triton, Cuda };

// How an exported program resolves its execution path. These settings
// affect publication, not semantic identity or workload linkage.
enum class Dispatch { Static, Multiversion, Adaptive };

// Physical planning may describe a CUDA program even when this particular
// publication keeps a CPU or framework realization. The report tells why.
enum class DevicePolicy {
    Portable,
    Direct,
    Framework,
    Training,
    NonCudaPlacement,
    Vendor,
    StaticRequiresTarget
};

struct Settings {
    Backend backend = Backend::Auto;
    bool inference{}, frozen{};
    std::string dtype = "fp32";
    std::string vendor;
    bool training{};
    // Mirror the deployed non-reentrant checkpoint runtime. The optional
    // price is per interval, above the work that reaches the device.
    bool checkpoint_early_stop{true};
    double checkpoint_us{};
    // Missing means the caller supplies the length to generate at runtime.
    std::optional<std::size_t> decode_steps;
    Dispatch dispatch = Dispatch::Multiversion;
    bool instrument_dispatch{};
    bool cuda_graphs{true};
    semantics::Placement placement = semantics::Placement::Unspecified;
    bool explicit_dtype{};

    bool operator==(const Settings&) const = default;

    [[nodiscard]] Settings
    for_program(const semantics::Linkage&, const semantics::InputTypes& members = {}) const;
    [[nodiscard]] kernels::Backend kernel_backend() const;

    [[nodiscard]] bool
    prefer_generated() const {
        return backend == Backend::Triton || backend == Backend::Cuda;
    }

    [[nodiscard]] std::string_view kernel_name() const;
    [[nodiscard]] DevicePolicy device_policy() const;
    [[nodiscard]] bool allows_device_kernels() const;
    [[nodiscard]] bool allows_training_autograd() const;
    [[nodiscard]] bool allows_library_regions() const;
    [[nodiscard]] bool allows_cuda_graphs() const;
};

[[nodiscard]] std::string_view name(Backend);
[[nodiscard]] std::string_view name(Dispatch);
[[nodiscard]] std::string_view name(DevicePolicy);
[[nodiscard]] std::string target_dtype(
    std::string_view requested,
    const semantics::InputTypes& inputs,
    const semantics::InputTypes& members = {}
);

// Read uses of an SSA value in program order. Repeated operands count
// separately; storage aliases and ordering edges are not additional operands.
class DefUse {
public:
    DefUse(const semantics::Function&, const semantics::Definitions&);

    [[nodiscard]] const semantics::Term&
    at(Id id) const {
        return *values.at(id);
    }

    [[nodiscard]] std::span<const semantics::Term* const> users(Id id) const;
    const semantics::Definitions& values;

private:
    std::unordered_map<Id, std::vector<const semantics::Term*>> readers_;
};

// Borrow one set of definitions and linked facts for a workload. Source
// projection consumes the same analysis as IR-only clients. Output storage
// is owned by the caller's Study or, for a standalone query, by the analysis.
struct Analysis {
    const semantics::Program& program;
    const semantics::Linkage& linked;
    const tensor_ir::Module& optimized;
    const rewrites::RewritePolicy& policy;
    const Settings& settings;
    const machine::Target* target;
    machine::FormatTargets formats;
    const GraphPlans* graph_plans{};

    Analysis(
        const semantics::Program&,
        const semantics::Linkage&,
        const tensor_ir::Module&,
        const rewrites::RewritePolicy&,
        const Settings&,
        const machine::Target* = nullptr,
        GraphPlans* output = nullptr
    );

    [[nodiscard]] graph_fusion::Options options(std::string_view symbol = {}) const;
    [[nodiscard]] const semantics::Modules& modules() const;
    // A concrete call must bind constructor expressions from the definition,
    // before workload joins replace varying widths by symbolic state axes.
    [[nodiscard]] const semantics::Modules& declarations() const;
    // Source binders use the definition; workload queries use the linked body.
    // Constructors and uncalled helpers have only their original definition.
    [[nodiscard]] const semantics::Function* function(std::string_view symbol) const;
    [[nodiscard]] const semantics::Function* linked_function(std::string_view symbol) const;
    [[nodiscard]] const semantics::Function& effective_function(const semantics::Function&) const;
    [[nodiscard]] const semantics::FunctionFacts* summary(std::string_view symbol) const;
    // SDK clients can supply a partial set of summaries in any order.
    // Queries over known facts treat an absent summary as an empty set;
    // use summary() when the presence of a linked observation matters.
    [[nodiscard]] const semantics::FunctionFacts& facts_for(const semantics::Function&) const;
    // Both the original and the workload-linked definitions can have the
    // same symbol. The ID index belongs to the particular body being read.
    [[nodiscard]] const semantics::Definitions& definitions(const semantics::Function&) const;
    [[nodiscard]] const DefUse& def_use(const semantics::Function&) const;
    [[nodiscard]] const tensor_ir::Function* tensor_function(std::string_view symbol) const;
    [[nodiscard]] const graph_fusion::Choice* choice(std::string_view id) const;
    [[nodiscard]] const semantics::Member*
    member(std::string_view owner, std::string_view name) const;
    [[nodiscard]] std::span<const Invocation> invocations(std::string_view symbol) const;
    [[nodiscard]] const semantics::Computation&
    computation(const semantics::Function& function) const;
    [[nodiscard]] bool reachable(std::string_view symbol) const;

private:
    struct Facts;
    std::shared_ptr<Facts> facts_;
};

// These proposals carry semantic IDs and objective-specific costs. Source
// emission can compose their realizations but does not recognize them again.
struct WorkloadPlans {
    products::Plans products;
    frozen::Plans weights;
    tail::Plans demand;
    decoding::Requests decode;
    strips::Cuts spatial;
    train_memory::Plans training;
};

[[nodiscard]] WorkloadPlans plan_workload(const Analysis&);

} // namespace proofline::transformation::deploy
