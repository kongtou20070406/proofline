#pragma once

#include "proofline/semantics/operators.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace proofline::transformation::tensor_ir {

struct Block;

using Operator = semantics::OperatorClass;
[[nodiscard]] Operator classify(std::string_view op);
// Effects and scalar metadata delimit executable tensor operations.
// Explicit schedule dependencies remain edges, not tensor operands.
[[nodiscard]] Operator classify(const semantics::Term& term);

enum class Mapping { Element, Row, Matrix, Attention };
enum class AddressSpace { Global, Workgroup, Private, Constant };
enum class Scope { Lane, Subgroup, Workgroup };

[[nodiscard]] std::string_view name(Mapping mapping);
[[nodiscard]] std::string_view name(AddressSpace space);
[[nodiscard]] std::string_view name(Scope scope);

struct Placement {
    semantics::Id value;
    AddressSpace space;
};

// A candidate grid, not a measured launch. Members keep SSA order. Inputs and
// outputs identify the data boundary; dependencies name producer anchors or
// reference operation IDs (including effect fences). A collective may stage a
// tile of an operand in scratch while its original remains in global memory.
struct Launch {
    semantics::Id anchor;
    Mapping mapping;
    Scope cooperation;
    std::vector<semantics::Id> members, inputs, outputs, dependencies;
    std::vector<Placement> storage, scratch;
    std::vector<std::string> requirements;
};

// Capture types are supplied by the defining block. A device can be known
// even when a shape transfer has not established the result's rank.
using Devices = std::unordered_map<semantics::Id, std::string_view>;
[[nodiscard]] std::vector<Launch>
plan_launches(const Block& block, const semantics::Region& region, Devices captures = {});

} // namespace proofline::transformation::tensor_ir
