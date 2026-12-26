#pragma once

#include "graph_fusion_cost.hpp"
#include "graph_fusion_runtime.hpp"

#include <functional>

namespace proofline::transformation::graph_fusion {

struct Invocation {
    semantics::Id root;
    std::vector<semantics::Id> members, inputs;
    Device site;
    // When present, the first two ABI slots belong to the new product,
    // not to the children of the original Python expression.
    std::optional<deploy::Product> product{};
    // Opaque calls covered by the chosen pattern's invocation contract.
    // Ordinary module calls use the shared computation's bindings instead.
    std::vector<semantics::Id> transparent{};
    // Inputs already materialized before the final device call. On a
    // miss continue from these values, not from their producer expressions.
    std::vector<std::pair<semantics::Id, std::string>> retained{};
    // A module receiver may be an indexed access or a descriptor. Bind it
    // once before guards and implicit ports consume the result.
    std::vector<std::pair<semantics::Id, std::string>> receivers{};
    bool outlined{};
    bool defer_receivers{};
};

// Original lexical roots (in source order), with every incoming expression
// evaluated once. Its binding is independent of the selected kernel ABI.
struct BoundRegion {
    // A preceding module hook can change this lookup. Read only once its
    // predecessors have committed to their optimized implementations.
    struct Deferred {
        semantics::Id id;
        std::string name, expression;
    };

    std::vector<Deferred> deferred;
    std::vector<std::string> arguments, references;
    std::vector<std::pair<std::string, std::string>> bindings;
    std::vector<deploy::TextEdit> edits;
    std::vector<semantics::Id> absorbed_calls;
    std::optional<std::string> residual;
    std::vector<std::string> names;
    // The usual destination is the last result. A multi-result binder
    // may use the first when all of the live inputs are already available.
    bool can_advance{};
};

[[nodiscard]] std::string
capture_expression(std::span<const std::pair<std::string, std::string>> bindings, std::string code);
[[nodiscard]] std::string capture_expression(const DeviceSite&, std::string code);
using EmitRegion = std::function<std::optional<std::string>(const Invocation&, BoundRegion&&)>;

// A set of invocations is one graph cut. A private local can disappear
// only when the cut accounts for every one of its original consumers.
class Source {
public:
    Source(const deploy::Context&, const semantics::Function&, const tensor_ir::Function&);

    [[nodiscard]] const LocalBindings& locals() const;
    [[nodiscard]] const semantics::Term* definition(semantics::Id id) const;
    [[nodiscard]] bool mentions(std::string_view name, semantics::SourceSpan range) const;
    [[nodiscard]] bool capture_receiver(semantics::Id call, semantics::Id root) const;

    [[nodiscard]] std::optional<BoundRegion>
    bind(const Invocation&, std::span<const semantics::Id> roots) const;

    [[nodiscard]] std::optional<std::vector<deploy::TextEdit>> render(
        std::span<const Invocation>,
        std::vector<semantics::Id>& absorbed_calls,
        const EmitRegion&
    ) const;

private:
    struct Index;
    std::shared_ptr<const Index> index_;
};

} // namespace proofline::transformation::graph_fusion
