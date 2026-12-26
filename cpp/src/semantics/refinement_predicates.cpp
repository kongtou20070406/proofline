#include "refinement_predicates.hpp"
#include "proofline/semantics/literals.hpp"

#include <charconv>
#include <utility>

namespace proofline::semantics::refinement {
namespace {

std::string_view
attribute(const Term& term, std::string_view name) {
    const auto it = term.attributes.find(name);
    return it == term.attributes.end() ? std::string_view{} : std::string_view(it->second);
}

bool
property(const Term& term, std::string_view name) {
    // Older saved source programs retained generic Python attributes.
    return term.op == name || (term.op == "attribute" && attribute(term, "name") == name);
}

bool
literal(const Term& term, std::string_view kind) {
    return term.op == "constant" && attribute(term, "kind") == kind;
}

Predicate
read(const Term& observation, Property property, std::string expected, std::int64_t axis = 0) {
    return {observation.inputs.front(), property, std::move(expected), true, axis, observation.id};
}

struct Projections {
    const std::unordered_map<Id, const Term*>& terms;
    const std::map<Id, TensorFacts>& facts;

    const Term&
    input(const Term& term, std::size_t index = 0) const {
        return *terms.at(term.inputs[index]);
    }

    std::optional<std::int64_t>
    integer(const Term& term) const {
        // Prefer a linked integer (e.g. self.width or a caller's argument).
        // A shape symbol denotes an extent, not a constant integer.
        std::string_view text;
        if (literal(term, "int"))
            text = attribute(term, term.attributes.contains("decoded") ? "decoded" : "value");
        else if (term.op == "neg" && term.inputs.size() == 1 && literal(input(term), "int")) {
            const auto value = integer(input(term));
            if (value && *value >= 0)
                return -*value;
        } else if (const auto it = facts.find(term.id); it != facts.end() && it->second.scalar)
            text = *it->second.scalar;
        if (text.empty())
            return {};
        std::int64_t result{};
        const auto end = text.data() + text.size();
        const auto [pos, error] = std::from_chars(text.data(), end, result);
        if (error == std::errc{} && pos == end)
            return result;
        return {};
    }

    std::optional<Predicate>
    boolean(const Term& term) const {
        if (term.inputs.empty() || term.attributes.contains("starred"))
            return {};
        if (property(term, "is_cuda"))
            return read(term, Property::Device, "cuda");
        if (term.op == "is_tensor" || (term.op == "call" && term.target == "torch.is_tensor"))
            return read(term, Property::Tensor, "True");
        // channels_last and contiguous_format are different propositions.
        if (term.op == "is_contiguous"
            && (term.inputs.size() == 1
                || (term.inputs.size() == 2 && input(term, 1).target == "torch.contiguous_format")))
            return read(term, Property::Contiguous, "True");
        return {};
    }

    std::optional<Predicate>
    projection(const Term& term) const {
        if (term.inputs.empty() || term.attributes.contains("starred"))
            return {};
        const Term& base = input(term);
        const bool shape = (base.op == "shape" || base.op == "size") && base.inputs.size() == 1;
        if ((term.op == "dim" || term.op == "ndim") && term.inputs.size() == 1)
            return read(term, Property::Rank, {});
        if (term.op == "shape_rank" && shape)
            return read(base, Property::Rank, {});
        if (term.inputs.size() == 2 && (term.op == "size" || (term.op == "getitem" && shape))) {
            if (const auto index = integer(input(term, 1)))
                return read(term.op == "size" ? term : base, Property::Axis, {}, *index);
        }
        if (term.op == "dtype")
            return read(term, Property::Dtype, {});
        if (term.op == "device")
            return read(term, Property::ExactDevice, {});
        if (term.op == "device_type" && base.op == "device" && base.inputs.size() == 1)
            return read(base, Property::Device, {});
        return {};
    }

    std::optional<Predicate>
    sequence(const Term& lhs, const Term& rhs) const {
        const auto contents = [&](const Term& term) -> const Term& {
            if (term.inputs.size() == 1
                && (term.op == "shape_sequence" || term.target == "torch.Size"))
                return input(term);
            return term;
        };
        const auto shape = [](const Term& term) {
            return (term.op == "shape" || term.op == "size") && term.inputs.size() == 1;
        };
        const Term& left = contents(lhs);
        if (!shape(left))
            return {};
        const Term& right = contents(rhs);
        if (!shape(right) && right.op != "list" && right.op != "tuple")
            return {};
        // torch.Size is a tuple subclass. A list is comparable elementwise
        // only after list(x.shape), not when compared directly to a Size.
        const auto list = [](const Term& term) {
            return term.op == "list" || term.target == "builtins.list";
        };
        if (list(lhs) != list(rhs))
            return read(left, Property::DifferentSequence, {});
        Predicate result = read(left, Property::Shape, {});
        if (shape(right)) {
            result.peer = Peer{right.inputs.front(), 0, right.id};
            return result;
        }
        for (const Id id : right.inputs) {
            const auto dim = integer(*terms.at(id));
            if (!dim || *dim < 0)
                return {};
            result.dimensions.push_back(std::to_string(*dim));
        }
        return result;
    }

    std::optional<Predicate>
    comparison(const Term& lhs, const Term& rhs, bool identity) const {
        if (identity && none(rhs))
            return Predicate{lhs.id, Property::None, "None"};
        if (lhs.inputs.empty() || lhs.attributes.contains("starred"))
            return {};
        if (literal(rhs, "bool")) {
            auto result = boolean(lhs);
            if (result)
                result->equal = attribute(rhs, "value") == "True";
            return result;
        }
        const Term& base = input(lhs);
        if ((lhs.op == "dtype" || property(lhs, "layout"))
            && (rhs.op == "global" || rhs.op == "attribute")
            && rhs.target.starts_with("torch.")) {
            if (lhs.op == "dtype")
                return read(lhs, Property::Dtype, std::string(element_name(rhs.target)));
            return read(lhs, Property::Layout, rhs.target.substr(6));
        }
        const auto left = projection(lhs);
        if (left && (!identity || left->property == Property::Dtype)) {
            if (const auto right = projection(rhs); right && right->property == left->property) {
                Predicate result = *left;
                result.peer = Peer{right->subject, right->axis, right->observation};
                return result;
            }
        }
        if (identity)
            return {};
        if (auto result = sequence(lhs, rhs))
            return result;
        if ((lhs.op == "device_type" || property(lhs, "type"))
            && base.op == "device"
            && base.inputs.size() == 1
            && literal(rhs, "str")) {
            if (const auto decoded = rhs.attributes.find("decoded");
                decoded != rhs.attributes.end())
                return read(base, Property::Device, decoded->second);
            const std::string_view text = attribute(rhs, "value");
            if (text.size() > 2
                && (text.front() == '\'' || text.front() == '"')
                && text.back() == text.front())
                return read(base, Property::Device, std::string(text.substr(1, text.size() - 2)));
            return {};
        }
        if (!left || (left->property != Property::Rank && left->property != Property::Axis))
            return {};
        const auto expected = integer(rhs);
        if (!expected || *expected < 0)
            return {};
        Predicate result = *left;
        result.expected = std::to_string(*expected);
        return result;
    }
};

} // namespace

std::optional<Predicate>
predicate(
    const std::unordered_map<Id, const Term*>& terms,
    const Term& test,
    const std::map<Id, TensorFacts>& facts
) {
    const Projections projections{terms, facts};
    const bool identity = test.op == "is" || test.op == "is_not";
    if (!identity && test.op != "eq" && test.op != "ne")
        return projections.boolean(test);
    if (test.inputs.size() != 2)
        return {};
    const Term& left = projections.input(test);
    const Term& right = projections.input(test, 1);
    auto result = projections.comparison(left, right, identity);
    if (!result)
        result = projections.comparison(right, left, identity);
    if (result && (test.op == "ne" || test.op == "is_not"))
        result->equal = !result->equal;
    return result;
}

} // namespace proofline::semantics::refinement
