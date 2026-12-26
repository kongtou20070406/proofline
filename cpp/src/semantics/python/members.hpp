#pragma once

#include "proofline/semantics/python_index.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <unordered_map>
#include <unordered_set>

namespace proofline::semantics::python {

struct Formal {
    const Node& parameter;
    std::string kind;
    const Node* default_value;
};

[[nodiscard]] std::vector<Formal> formals(const Node& signature);
[[nodiscard]] std::string receiver_name(const Node& method);
[[nodiscard]] std::string member_name(const Node& expression, std::string_view receiver);
[[nodiscard]] std::string slot_key(const Node& key);
[[nodiscard]] std::optional<std::size_t>
slot_index(std::string_view key, std::optional<std::size_t> length);

using Definitions = std::unordered_map<std::string, const FunctionDecl*>;
// Class symbol -> effective constructor/forward identity, including inherited builtins.
using ModelTypes = std::unordered_map<std::string, std::string>;

// Inline and assigned constructor occurrences share one interpretation.
[[nodiscard]] Attributes constructor_attributes(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ModelTypes& model_types,
    const Node& call,
    const std::string& target
);

[[nodiscard]] std::vector<Member> discover_members(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ClassDecl& model,
    const ModelTypes& model_types
);

} // namespace proofline::semantics::python
