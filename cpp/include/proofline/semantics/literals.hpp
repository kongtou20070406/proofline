#pragma once

#include "proofline/semantics/operators.hpp"

#include <cstdint>

namespace proofline::semantics {

[[nodiscard]] bool none(const Term& term);

// bind_operands uses -1 for an omitted formal. A supplied dynamic value
// remains unknown, even when the schema also specifies a default.
[[nodiscard]] bool none(const Definitions& terms, Id id);
[[nodiscard]] std::optional<std::string_view>
operand(const Definitions& terms, const Term& call, Id id, std::string_view key);

// Finite scalar facts shared by operator, shape and kernel projections.
// Quoted numbers are strings; signed literal expressions are still scalars.
[[nodiscard]] std::optional<double> number(std::string_view text);
[[nodiscard]] std::optional<bool> truth(std::string_view text);
[[nodiscard]] std::optional<double> number(const Definitions& terms, Id id);
[[nodiscard]] std::optional<double>
number(const Definitions& terms, const Term& call, Id id, std::string_view key);

// Indices keep all integer bits, including the negative endpoint represented
// in Python by a unary minus applied to an unsigned magnitude.
[[nodiscard]] std::optional<std::int64_t> integer(std::string_view text);
[[nodiscard]] std::optional<std::int64_t> integer(const Term& constant, bool negate = false);

} // namespace proofline::semantics
