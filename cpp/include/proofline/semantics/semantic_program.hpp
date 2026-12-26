#pragma once

#include "proofline/semantics/region.hpp"
#include "proofline/semantics/source_span.hpp"

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace proofline::semantics {

using Attributes = std::map<std::string, std::string, std::less<>>;
using Shape = std::vector<std::string>;

// Absent shape means unknown rank. Empty shape denotes a scalar.
struct ValueType {
    std::optional<Shape> shape;
    std::string dtype, device, layout;
    bool operator==(const ValueType&) const = default;
};

// Normalize element identity, not throughput class (e.g. distinct float8
// encodings may run at the same rate but remain different element types).
[[nodiscard]] std::string_view element_name(std::string_view spelling);

struct Member {
    std::string name, kind, target;
    SourceSpan location;
    ValueType type;
    Attributes attributes;
};

struct Model {
    std::string symbol;
    SourceSpan location;
    std::vector<std::string> bases;
    std::vector<Member> members;
    std::vector<std::string> mro;
    // Components referenced as values, e.g. a layer class passed to a factory.
    std::vector<std::string> components;
};

// A lexical block is a path predicate or loop body, not a statement
// ordering claim about its siblings. Block zero is the function body.
struct Block {
    Id id{};
    Id parent{};
    std::string kind;
    std::optional<Id> condition;
    SourceSpan location;
};

struct Term {
    Id id{};
    std::string op;
    std::vector<Id> inputs;
    Effect effect = Effect::Pure;
    SourceSpan location;
    Id block{};
    std::optional<Id> alias;
    std::vector<Id> writes;
    ValueType type;
    Attributes attributes;
    std::string target, receiver;
    // Ordering-only edges, e.g. hazards in an observed schedule. They
    // constrain movement without changing the operand list or its arity.
    std::vector<Id> dependencies;
};

using Definitions = std::unordered_map<Id, const Term*>;
using SequenceTypes = std::map<Id, std::vector<ValueType>>;

struct Function {
    std::string symbol, owner;
    SourceSpan location;
    std::vector<std::string> parameters;
    std::vector<Block> blocks;
    std::vector<Term> terms;
    std::vector<Id> outputs;
    Attributes attributes;
    // Referenced symbols whose use is not itself a call edge.
    std::vector<std::string> references;
    // Linked projection only: output types in execution order for composites
    // whose custom children use exactly one shared function body each.
    SequenceTypes sequence_types;
};

// The declaration owns source locations. The receiver supplies fields and virtual methods.
[[nodiscard]] const std::string& receiver_type(const Function&);
[[nodiscard]] std::string_view local_binding(const Function&, Id);
// A renderer accounting for every local alias can still encounter a closure
// or reflective read whose lifetime reaches beyond the lexical use set.
[[nodiscard]] bool local_captured(const Function&, std::string_view binding);
[[nodiscard]] bool local_escapes(const Function&, std::string_view binding);
[[nodiscard]] bool local_escapes(const Function&, Id);

struct Program {
    std::vector<Model> models;
    std::vector<Function> functions;
    Attributes attributes;
};

} // namespace proofline::semantics
