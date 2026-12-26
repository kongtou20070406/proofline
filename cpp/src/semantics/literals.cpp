#include "proofline/semantics/literals.hpp"
#include "proofline/foundation/decimal_parse.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>

namespace proofline::semantics {
namespace {
constexpr Id missing = -1;

const Term*
definition(const Definitions& terms, Id id) {
    const auto it = terms.find(id);
    return it == terms.end() ? nullptr : it->second;
}

std::string_view
decimal_text(std::string_view text, std::string& compact) {
    if (text.contains('_')) {
        compact = text;
        std::erase(compact, '_');
        text = compact;
    }
    if (text.starts_with('+'))
        text.remove_prefix(1);
    return text;
}

std::optional<std::int64_t>
integer_value(std::string_view text, bool negate) {
    std::string compact;
    text = decimal_text(text, compact);
    if (text.starts_with('-')) {
        negate = !negate;
        text.remove_prefix(1);
    }
    if (text.empty())
        return {};
    std::uint64_t magnitude{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), magnitude);
    if (error != std::errc{} || end != text.data() + text.size())
        return {};
    constexpr std::uint64_t bound = std::numeric_limits<std::int64_t>::max();
    if (negate && magnitude == bound + 1)
        return std::numeric_limits<std::int64_t>::min();
    if (magnitude > bound)
        return {};
    const auto value = static_cast<std::int64_t>(magnitude);
    return negate ? -value : value;
}
} // namespace

bool
none(const Term& term) {
    if (term.op != "constant")
        return false;
    const std::string_view kind = option(term, "kind");
    // Older images stored a Python literal without its type tag.
    return kind == "NoneType" || (kind.empty() && literal(term) == "None");
}

bool
none(const Definitions& terms, Id id) {
    if (id == missing)
        return true;
    const Term* term = definition(terms, id);
    return term && none(*term);
}

std::optional<std::string_view>
operand(const Definitions& terms, const Term& call, Id id, std::string_view key) {
    if (id == missing)
        return find_option(call, key);
    const Term* term = definition(terms, id);
    return term ? literal(*term) : std::nullopt;
}

std::optional<double>
number(std::string_view text) {
    std::string compact;
    const std::optional<double> value = decimal::parse(decimal_text(text, compact));
    if (value && std::isfinite(*value))
        return value;
    return {};
}

std::optional<bool>
truth(std::string_view text) {
    if (text == "True" || text == "true")
        return true;
    if (text == "False" || text == "false" || text == "None")
        return false;
    if (const auto value = number(text))
        return *value != 0.;
    return {};
}

std::optional<double>
number(const Definitions& terms, Id id) {
    const Term* term = definition(terms, id);
    bool negative = false;
    while (term && (term->op == "neg" || term->op == "positive") && term->inputs.size() == 1) {
        negative ^= term->op == "neg";
        term = definition(terms, term->inputs.front());
    }
    if (!term || term->op != "constant" || option(*term, "kind") == "str")
        return {};
    const std::optional<std::string_view> text = literal(*term);
    if (!text)
        return {};
    const std::optional<double> value = number(*text);
    return negative && value ? -*value : value;
}

std::optional<double>
number(const Definitions& terms, const Term& call, Id id, std::string_view key) {
    return id == missing ? number(option(call, key)) : number(terms, id);
}

std::optional<std::int64_t>
integer(std::string_view text) {
    return integer_value(text, false);
}

std::optional<std::int64_t>
integer(const Term& constant, bool negate) {
    const std::string_view kind = option(constant, "kind");
    if (!kind.empty() && kind != "int")
        return {};
    const std::optional<std::string_view> text = literal(constant);
    return text ? integer_value(*text, negate) : std::nullopt;
}
} // namespace proofline::semantics
