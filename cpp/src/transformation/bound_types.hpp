#pragma once

#include "machine_extent.hpp"
#include "proofline/semantics/linkage.hpp"

namespace proofline::transformation {

// A region may capture a value defined in an enclosing scope. Its SSA
// identity is a valid input even when this body has no type for it.
[[nodiscard]] inline const semantics::ValueType&
operand_type(const semantics::Definitions& terms, semantics::Id id) {
    const auto found = terms.find(id);
    if (found != terms.end())
        return found->second->type;
    static const semantics::ValueType unknown{};
    return unknown;
}

// A workload changes tensor extents, not definitions. Keep only the
// symbolic type slots needed by this region; synthetic state reads and
// internal container results use the same substitution as ordinary values.
class BoundTypes {
public:
    BoundTypes(const semantics::Definitions& terms, std::span<const semantics::Id> members)
        : terms_(terms) {
        const auto add = [&](semantics::Id id) {
            const auto& type = operand_type(terms_, id);
            if (type.shape)
                for (const auto& dimension : *type.shape)
                    if (!machine::extent(dimension)) {
                        values_.try_emplace(id, type);
                        return;
                    }
        };
        for (const auto id : members) {
            const auto found = terms_.find(id);
            if (found == terms_.end())
                continue;
            add(id);
            for (const auto input : found->second->inputs)
                add(input);
        }
    }

    void
    specialize(const semantics::Invocation& visit) {
        if (!values_.empty())
            specialize(semantics::edge_bindings(*visit.summary, *visit.edge));
    }

    void
    specialize(const semantics::Attributes& bindings) {
        for (auto& [id, value] : values_)
            value = semantics::workload::specialize(terms_.at(id)->type, bindings);
    }

    // A rewritten expression may give the same internal slot a different
    // shape. The next specialization always starts from the original type.
    void
    redefine(semantics::Id id, semantics::ValueType result) {
        values_.insert_or_assign(id, std::move(result));
    }

    // Both original and specialized ValueType objects have stable addresses
    // across visits. Reuse an indexed operand list while changing bindings.
    [[nodiscard]] const semantics::ValueType&
    type(semantics::Id id) const {
        const auto found = values_.find(id);
        return found == values_.end() ? operand_type(terms_, id) : found->second;
    }

private:
    const semantics::Definitions& terms_;
    std::unordered_map<semantics::Id, semantics::ValueType> values_;
};

} // namespace proofline::transformation
