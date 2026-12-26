#pragma once

#include "proofline/transformation/products.hpp"
#include "proofline/transformation/rewrites.hpp"

namespace proofline::transformation::machine {

// Generic dispatchers can share one target-specific definition per file.
[[nodiscard]] bool chain_has_profile(const Target* target, const std::string& site);

// A concrete observation on (batch, m, k, n, p) overrides the fallback
// rule. An unbounded memory decision instead needs a runtime comparison.
[[nodiscard]] std::optional<products::Predicate> chain_predicate(
    const Target* target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left
);

[[nodiscard]] std::string render_chain_predicate(const products::Predicate&, bool left);

[[nodiscard]] bool price_profile_shape(
    const Target& target,
    const std::string& site,
    const rewrites::RewritePolicy& policy,
    bool left,
    std::span<const compiler::Dimension> axes
);

// Each factor keeps its own leading dimensions. Broadcast multiplicity is
// a property of a *subchain*, not of the entire result or one call context.
[[nodiscard]] rewrites::ProductChoice price_source_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const semantics::Region& region,
    std::span<const semantics::Id> members,
    std::span<const semantics::Id> operands,
    std::span<const compiler::Dimension> dimensions,
    std::span<const compiler::Edge> original
);

// Price the same tree on a linked shape without rebuilding a function,
// re-running rewrites or allocating a second copy of the program.
[[nodiscard]] rewrites::ProductChoice price_linked_chain(
    const rewrites::ProductStudy& study,
    const rewrites::RewritePolicy& policy,
    const products::Tree& tree,
    const products::ShapeKey& shapes
);

} // namespace proofline::transformation::machine
