#pragma once

#include "proofline/semantics/literals.hpp"

#include <algorithm>
#include <charconv>
#include <span>
#include <stdexcept>
#include <utility>

namespace proofline::semantics::selection {

// Python and spec importers assign dense IDs. Reopened programs can carry
// the producer's original sparse IDs, including through an inline boundary.
[[nodiscard]] inline const Term*
find(const Function& fn, Id id) {
    if (static_cast<std::size_t>(id) < fn.terms.size() && fn.terms[id].id == id)
        return &fn.terms[id];
    const auto it = std::ranges::find(fn.terms, id, &Term::id);
    return it == fn.terms.end() ? nullptr : &*it;
}

[[nodiscard]] inline const Term&
definition(const Function& fn, Id id) {
    if (const Term* term = find(fn, id))
        return *term;
    throw std::invalid_argument("Unknown selection operand in " + fn.symbol);
}

// A child with a field of the same name can be in a different mode.
// Use the actual SSA receiver first; older saved terms also name it directly.
[[nodiscard]] inline bool
owner_member(const Function& fn, const Term& term, std::string_view key) {
    if (fn.owner.empty()
        || fn.parameters.empty()
        || term.op != "member"
        || option(term, "name") != key)
        return false;
    const auto& owner = fn.parameters.front();
    if (term.inputs.empty())
        return term.receiver == owner;
    const auto* receiver = find(fn, term.inputs.front());
    return receiver
           && receiver->op == "argument"
           && option(*receiver, "name") == owner
           && !receiver->attributes.contains("static");
}

// A tuple indexes multiple axes. A list is one advanced index, even for
// a singleton gather; it preserves rank where an integer drops an axis.
[[nodiscard]] inline std::span<const Id>
axes(const Term& index) {
    return index.op == "tuple" ? std::span<const Id>(index.inputs)
                               : std::span<const Id>(&index.id, 1);
}

[[nodiscard]] inline std::span<const Id>
indices(const Function& fn, const Term& item) {
    if (item.op != "getitem" || item.inputs.size() != 2)
        return {};
    return axes(definition(fn, item.inputs[1]));
}

[[nodiscard]] inline bool
ellipsis(const Term& selector) {
    const auto it = selector.attributes.find("kind");
    return selector.op == "constant" && it != selector.attributes.end() && it->second == "ellipsis";
}

[[nodiscard]] inline bool
full_axis(const Term& selector) {
    return ellipsis(selector) || (selector.op == "slice" && selector.inputs.empty());
}

// Only present bounds occupy operand slots (e.g. ::2 has step at index 0).
[[nodiscard]] inline std::optional<std::size_t>
bound_position(const Term& slice, std::string_view key) {
    const auto it = slice.attributes.find(key);
    if (slice.op != "slice" || it == slice.attributes.end())
        return {};
    const std::string& text = it->second;
    const char* end = text.data() + text.size();
    std::size_t offset{};
    const auto [pos, error] = std::from_chars(text.data(), end, offset);
    if (error != std::errc{} || pos != end || offset >= slice.inputs.size())
        return {};
    return offset;
}

[[nodiscard]] inline const Term*
bound(const Function& fn, const Term& slice, std::string_view key) {
    const auto index = bound_position(slice, key);
    return index ? find(fn, slice.inputs[*index]) : nullptr;
}

// Distinguish an integer literal, possibly signed by its own SSA instruction,
// from an expression that happens to have the same value in one workload.
[[nodiscard]] inline std::optional<std::int64_t>
integer64(const Function& fn, const Term* value) {
    bool negative = false;
    while (value && (value->op == "neg" || value->op == "positive") && value->inputs.size() == 1) {
        negative ^= value->op == "neg";
        value = find(fn, value->inputs.front());
    }
    if (!value || value->op != "constant")
        return {};
    return semantics::integer(*value, negative);
}

[[nodiscard]] inline std::optional<int>
integer(const Function& fn, const Term* value) {
    const auto number = integer64(fn, value);
    if (!number || !std::in_range<int>(*number))
        return {};
    return static_cast<int>(*number);
}

// A list-valued SSA definition is an object identity, not proof that its
// slots remain constant. Track any tuples carrying the list to a selector;
// an additional consuming operation could mutate the object through an
// alias. A trailing read is harmless, including a second tensor selection.
[[nodiscard]] inline bool
literal_list(const Function& fn, const Term& list) {
    if (list.op != "list" || local_escapes(fn, list.id))
        return false;
    std::vector<Id> tuples;
    const auto contains = [&](Id id) {
        return id == list.id || std::ranges::find(tuples, id) != tuples.end();
    };
    bool defined = false;
    for (const Term& term : fn.terms) {
        if (!defined) {
            defined = term.id == list.id;
            continue;
        }
        if (std::ranges::any_of(term.writes, contains))
            return false;
        if (!std::ranges::any_of(term.inputs, contains))
            continue;
        if (term.op == "tuple" && !local_escapes(fn, term.id)) {
            tuples.push_back(term.id);
            continue;
        }
        if (term.op == "getitem"
            && term.inputs.size() == 2
            && contains(term.inputs[1])
            && !contains(term.inputs[0]))
            continue;
        // Selecting an integer from the list reads an immutable scalar.
        if (term.op == "getitem" && term.inputs.front() == list.id)
            continue;
        if (term.op == "len" || term.op == "return")
            continue;
        return false;
    }
    return defined;
}

// A list contributes one advanced index even when its size is one. Preserve
// the list's identity so source backends can bind the original occurrence,
// independently of the rank, other selectors and the eventual consumer.
struct IndexLiteral {
    Id source;
    std::size_t position;
    std::vector<std::int64_t> values;
};

[[nodiscard]] inline std::vector<IndexLiteral>
literal_indices(const Function& fn, const Term& item) {
    std::vector<IndexLiteral> result;
    const auto selectors = indices(fn, item);
    for (std::size_t i = 0; i < selectors.size(); ++i) {
        const Id axis = selectors[i];
        const Term& list = definition(fn, axis);
        if (!literal_list(fn, list))
            continue;
        IndexLiteral index{axis, i, {}};
        index.values.reserve(list.inputs.size());
        for (const Id id : list.inputs) {
            const auto value = integer64(fn, find(fn, id));
            if (!value)
                break;
            index.values.push_back(*value);
        }
        if (index.values.size() == list.inputs.size())
            result.push_back(std::move(index));
    }
    return result;
}

} // namespace proofline::semantics::selection
