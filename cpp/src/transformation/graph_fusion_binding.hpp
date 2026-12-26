#pragma once

#include "graph_fusion_source.hpp"

namespace proofline::transformation::graph_fusion {

using Receivers = std::span<const std::pair<Id, std::string>>;

// Source placement consumes the exact launches chosen for consideration.
// The physical graph and the module-call graph have different value IDs
// only for state slots and operations internal to a composed invocation.
struct Binding {
    const deploy::Context& context;
    const semantics::Function& original;
    const tensor_ir::Function& function;
    const Source& source;
    void capture_receivers(Invocation&) const;
    void observe_omissions(const Invocation&, const BoundRegion&, deploy::Alternative&) const;

    [[nodiscard]] bool place(
        const Choice&,
        const Candidate&,
        semantics::SourceSpan anchor,
        std::string_view strategy,
        const std::optional<deploy::Product>&,
        deploy::Alternative&
    ) const;
};

[[nodiscard]] std::string
relative(const semantics::ModuleCall&, const std::string& path, bool outlined, Receivers = {});
void logical_call(const semantics::Computation&, const Launch&, const ProjectionPack*, Invocation&);
void container_checks(
    std::vector<std::string>&,
    const std::string& alias,
    const std::string& receiver,
    const semantics::Container& group
);
[[nodiscard]] std::optional<deploy::SlotRange>
internal_range(const semantics::Computation&, std::span<const Id> members);
[[nodiscard]] bool bind_continuation(const Binding&, std::span<const Device>, deploy::Alternative&);

// Source-only obligations of a module invocation. Both ordinary physical
// launches and normalized multi-operation patterns use the same contract.
void observe_module_entry(
    DeviceSite&,
    deploy::Alternative&,
    const std::string& owner,
    bool training_autograd = false
);

[[nodiscard]] bool bind_module_guards(
    DeviceSite& site,
    deploy::Alternative&,
    const deploy::Context&,
    const semantics::Function&,
    const tensor_ir::Function&,
    std::span<const Id> members,
    Receivers = {}
);

// Disjoint physical choices can share the source call of one container.
// The selection owns slot intervals; only its winners are materialized.
void realize_sequences(const deploy::Context&, deploy::Families&, deploy::Plan&);

} // namespace proofline::transformation::graph_fusion

namespace proofline::transformation::deploy {
[[nodiscard]] Families implementations(const Context&, std::span<const Family> ssa);
} // namespace proofline::transformation::deploy
