#pragma once

#include "proofline/semantics/python/syntax.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace proofline::semantics::python {

// Declaration identity is distinct from a module instance or use of the
// declaration. The span includes decorators; node->location starts at def/class.
struct Definition {
    std::string symbol, module, qualname, name;
    std::size_t file;
    const Node* node;
    SourceSpan location;
};

struct ClassDecl : Definition {
    std::vector<std::string> bases;
    // C3 over known declarations; external types are opaque leaves.
    std::vector<std::string> mro;
    bool model{};
    std::string status;
};

struct FunctionDecl : Definition {
    std::string owner; // Empty for a free function.
};

struct Diagnostic {
    std::string kind, message;
    SourceSpan location;
};

// An index borrows its immutable syntax trees for the lifetime of the query.
// Includes non-model declarations: mixins and free helpers can be reachable
// from a model even when they have no torch ancestry themselves.
class Index {
public:
    std::vector<ClassDecl> classes;
    std::vector<FunctionDecl> functions;
    std::vector<Diagnostic> diagnostics;

    // Resolve a name or attribute chain at its use, following static aliases
    // and package re-exports. A runtime value has no static symbol.
    [[nodiscard]] std::string resolve(std::size_t file, const Node& expression) const;
    // An unbound builtin and a dynamically rebound name both lack a static
    // project symbol. Only the former has the builtin's operator contract.
    [[nodiscard]] bool builtin(const Node& expression, std::string_view name) const;
    // Choose a module-global expression for a resolved symbol. A helper
    // defined outside a method cannot use that method's local aliases.
    [[nodiscard]] std::optional<std::string>
    spelling(std::size_t file, std::string_view symbol) const;

private:
    Index() = default;
    struct Bindings;
    std::shared_ptr<const Bindings> bindings_;
    friend Index index_project(std::span<const SourceFile>);
};

[[nodiscard]] Index index_project(std::span<const SourceFile> files);

} // namespace proofline::semantics::python
