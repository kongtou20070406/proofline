#pragma once

#include "proofline/semantics/python_index.hpp"
#include "proofline/transformation/deployment_choices.hpp"

namespace proofline::transformation::deploy {

using semantics::python::Node;
using semantics::python::SourceFile;

namespace syntax {
class Scope;
}

// Source projection is the sole layer that sees both an analysis and the
// spelling of the program. Semantic and physical passes consume narrower views.
struct Context : Analysis {
    std::span<const SourceFile> files;
    const semantics::python::Index& index;

    Context(
        std::span<const SourceFile>,
        const semantics::python::Index&,
        const semantics::Program&,
        const semantics::Linkage&,
        const tensor_ir::Module&,
        const rewrites::RewritePolicy&,
        const Settings&,
        const machine::Target* = nullptr
    );
    Context(
        std::span<const SourceFile>,
        const semantics::python::Index&,
        const Analysis&,
        const WorkloadPlans* = nullptr
    );
    [[nodiscard]] const WorkloadPlans& plans() const;
    [[nodiscard]] std::string_view text(SourceSpan) const;
    [[nodiscard]] const Node* node(SourceSpan, std::string_view kind = {}) const;
    [[nodiscard]] const Node* parent(const Node*) const;
    [[nodiscard]] const syntax::Scope& scope(const semantics::Function&) const;
    [[nodiscard]] std::string indent(SourceSpan) const;
    // Reserve all names beginning with this file-local identifier prefix.
    // torch_alias() is automatically imported only if an edit uses it.
    [[nodiscard]] std::string prefix(std::size_t file) const;
    [[nodiscard]] std::string torch_alias(std::size_t file) const;
    // A cut can have several implementations. Diagnostics are attached
    // to its physical identity; the final selection takes precedence.
    void unplaced(std::string_view choice_id, std::string reason) const;
    void unplaced(const graph_fusion::Choice& choice, std::string reason) const;
    [[nodiscard]] std::string_view placement_reason(std::string_view choice_id) const;

private:
    struct Lookup;
    std::shared_ptr<Lookup> lookup_;
};

[[nodiscard]] Families ssa_source(const Context&);
[[nodiscard]] Families standard_ops(const Context&);
[[nodiscard]] Families weights(const Context&);
[[nodiscard]] Families demand(const Context&);
[[nodiscard]] Families row_stream(const Context&);
[[nodiscard]] Families decode(const Context&);
[[nodiscard]] Families spatial(const Context&);
[[nodiscard]] Families train_memory(const Context&);
[[nodiscard]] Families graph_fusion(const Context&, std::span<const Family> ssa = {});

// Keep alternatives until cost and overlapping dataflow cuts can be
// considered together. Rendering is deterministic for the same revision.
[[nodiscard]] Plan select(const Context&, Families);
[[nodiscard]] Plan optimize(const Context&);

} // namespace proofline::transformation::deploy
