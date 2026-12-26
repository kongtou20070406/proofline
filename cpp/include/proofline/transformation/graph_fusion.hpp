#pragma once

#include "proofline/kernels/emission.hpp"
#include "proofline/semantics/linkage.hpp"
#include "proofline/transformation/machine_plan.hpp"
#include "proofline/transformation/tensor_ir.hpp"

namespace proofline::transformation::graph_fusion {

using semantics::Id;

enum class Implementation { Generated, LibraryEpilogue, Framework };

struct Kernel {
    kernels::KernelProgram program;
    std::vector<Id> inputs, members;
    // Additional axis contracts for explicit normalized_shape and positive
    // dimension arguments. The ordinary launcher validates its own ABI.
    std::optional<std::size_t> width{}, rank{};
    // A runtime scalar has an SSA use but occupies no tensor ABI slot.
    std::optional<Id> live_epsilon{};
    // Shape reads private to this operation can fold into its launch
    // domain. Retain their IDs for projection, not as tensor work.
    std::vector<Id> metadata{};
    Implementation implementation = Implementation::Generated;
    // Resolved arithmetic format at this cut, including internal casts.
    // Standalone callers constructing a kernel can inherit their query.
    std::string dtype{};
    // Frozen RHS stored as contiguous [K,N]. The SSA port remains the
    // original [N,K] state read, shared by preparation and fallback.
    std::optional<Id> prepared_weight{};

    [[nodiscard]] std::string_view
    effective_dtype(std::string_view fallback) const {
        return dtype.empty() ? semantics::element_name(fallback) : std::string_view(dtype);
    }

    [[nodiscard]] bool
    dynamic_epsilon() const {
        return (program.family == kernels::KernelFamily::LayerNorm
                || program.family == kernels::KernelFamily::RmsNorm)
               && !program.epsilon;
    }
};

struct Launch {
    Id root;
    Kernel kernel;
    // A tile-local program computes the left matrix directly into fast
    // storage. Its operands replace the first matrix in kernel.inputs.
    std::optional<kernels::KernelProgram> prelude{};
};

enum class Strategy {
    Fuse,
    FuseApprox,
    Materialize,
    Recompute,
    TileRecompute,
    LibraryGemm,
    LibraryConsumers,
    PackTileRecompute,
    LibraryEpilogue,
    NamedLibrary,
    PrepackEpilogue,
    PrepackTile,
    PrepackJoint
};

// Each member projects the same input. Projections are ordered by the
// prelude's input ports, which also specify the packed channel order.
struct ProjectionPack {
    std::vector<Id> projections;
    Id input;
    bool bias{};
};

// Named operations can cover arbitrary semantic subgraphs.
struct Pattern {
    enum class Kind { Standard, Rotary, Projection };
    Kind kind;
    std::string op;
};

// A region's topology identifies the problem even when a device can
// implement only a subset of its alternative strategies.
enum class Topology { Fusion, Fanout, Tile, Pipeline };

struct PortIssue {
    enum class Kind { NonCuda, MixedDevices, Dtype, Layout, HostValue };
    Id operand;
    Kind kind;
    std::string detail;

    [[nodiscard]] std::string reason() const;
};

// Each launch has one device and one arithmetic format. Plan-time workload
// facts and source-invariant facts use the same test at different lifetimes.
class OperandDomain {
public:
    explicit OperandDomain(std::string_view dtype)
        : dtype_(semantics::element_name(dtype)) {}

    [[nodiscard]] std::optional<PortIssue> accept(Id, const semantics::ValueType&);

private:
    std::string dtype_, device_;
};

struct Candidate {
    Strategy strategy;
    std::vector<Launch> launches;
    std::optional<machine::Cost> cost;
    // Framework operations retained in the same cut as the generated
    // launches. Their work and allocation lifetimes belong to the cut.
    std::vector<Id> library{};
    std::optional<ProjectionPack> pack{};
    // The first library_prefix operations precede the generated schedule;
    // the remaining operations consume its outputs.
    std::size_t library_prefix{};
    std::optional<PortIssue> port_issue{};
    // Relative to nominal launch and traffic savings. A model or paired
    // observation supersedes this structural hardware preference.
    double structural_adjustment{};
    // A single compatible framework entry point covers the entire cut.
    bool library_call{};
};

// All alternatives implement the same observable outputs of the original
// subgraph. Duplicated member IDs in different launches denote real repeated
// work, not additional SSA definitions. Unknown dimensions have no time.
struct Choice {
    Id root;
    std::vector<Id> members;
    std::optional<machine::Cost> original{};
    std::vector<Candidate> alternatives{};
    std::optional<machine::Decision> decision{};
    // Physical identity is shared by every projection of the same cut.
    // It is independent of source offsets, hardware prices and selection.
    std::string id{};
    std::optional<Pattern> pattern{};
    Topology topology = Topology::Fusion;
    // Exits of the cut in physical output order. For a fanout the root is
    // the common producer; only the terminal consumer results escape.
    std::vector<Id> outputs{};
    std::string dtype{};
    bool prefer_generated{};
};

struct Options {
    kernels::Backend backend = kernels::Backend::Triton;
    rewrites::Numerics numerics = rewrites::Numerics::Exact;
    std::string dtype = "fp32";
    const machine::Target* target{};
    const rewrites::RewritePolicy* policy{};
    bool frozen{};
    std::span<const semantics::Invocation> visits{};
    const semantics::Modules* modules{};
    bool prefer_generated{};
    bool explicit_dtype{};
    const machine::FormatTargets* formats{};
    bool training{};

    // Rebind price channels as well as storage width on a dtype transition.
    [[nodiscard]] Options for_dtype(std::string_view) const;
};

[[nodiscard]] std::string_view name(Strategy strategy);
[[nodiscard]] std::string_view contract(rewrites::Numerics policy);
// A hardware-independent ordering when a cut has no timing evidence.
// The unit is eliminated launches; traffic breaks structural ties.
[[nodiscard]] double structural_gain(const Choice&, const Candidate&);
[[nodiscard]] std::vector<Choice>
plan(const tensor_ir::Function& function, const Options& options = {});
// One physical cut, independent of source publication and backend spelling.
[[nodiscard]] machine::Decision
assess(const Choice& choice, const machine::Target& target, std::string site);

} // namespace proofline::transformation::graph_fusion
