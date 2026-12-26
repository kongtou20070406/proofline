#pragma once

#include "graph_fusion_cost.hpp"
#include "proofline/transformation/products.hpp"

namespace proofline::transformation::graph_fusion {

// A change of association and fusion of the final consumers compete on
// one boundary. Every quote includes the same observable epilogue.
struct ProductQuotes {
    std::optional<machine::Cost> reference, library, device;
};

[[nodiscard]] std::optional<ProductQuotes> price_tree(
    const semantics::Function& original,
    const tensor_ir::Function& optimized,
    const tensor_ir::Edit& edit,
    std::span<const Id> members,
    const Candidate&,
    const Options&,
    const LocalBindings&
);

[[nodiscard]] std::optional<ProductQuotes> price_shared_tree(
    const tensor_ir::Function&,
    const products::Order& order,
    std::span<const Id> members,
    const Candidate&,
    const Options&,
    const LocalBindings&
);

// A single implementation can serve several concrete widths even when
// their joined definition has a symbolic extent.
void price_bound_shapes(const Terms&, const Options&, Choice&);

// Extend all consumer-only quotes by the shared producer schedule,
// accounting for activation storage and per-receiver weight preparation.
void price_projection_pack(const Terms&, const Options&, const ProjectionPack&, Choice&);

// Physical costs already describe the chosen schedules. Projection can
// extend a value's lifetime through a host binding, changing only the peak.
struct BindingPeaks {
    std::optional<double> reference;
    std::vector<std::optional<double>> alternatives;
};

class BindingStorage {
public:
    BindingStorage(const tensor_ir::Function&, const LocalBindings&);
    [[nodiscard]] std::optional<BindingPeaks> peaks(const Choice&, const Options&) const;

private:
    const LocalBindings& locals_;
    Terms terms_;
    std::unordered_map<Id, std::size_t> position_;
};

} // namespace proofline::transformation::graph_fusion
