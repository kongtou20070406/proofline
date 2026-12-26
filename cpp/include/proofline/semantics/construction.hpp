#pragma once

#include "proofline/semantics/semantic_program.hpp"

#include <span>

namespace proofline::semantics {

[[nodiscard]] std::span<const std::string_view> constructor_parameters(std::string_view target);

// Normalize supplied constructor options without discarding the spelling
// or imposing local defaults on a symbolic argument.
void normalize_constructor(Attributes&);

// The same decoded key denotes the same slot across different spellings.
[[nodiscard]] std::string quoted_key(std::string_view decoded);

// Recover the actual arguments of a container constructor from its SSA
// edges. Static splats and OrderedDict materialize the same ordered slots.
[[nodiscard]] std::vector<Id> constructor_slots(
    const Term&,
    const Definitions&,
    std::vector<std::string>* registrations = nullptr
);

// Borrow the program for the lifetime of the index. Saved programs from
// before constructor annotations can still follow local factory results.
class Constructors {
public:
    struct Factory {
        const Function* function;
        const Term* result;
    };

    [[nodiscard]] const Factory* factory(std::string_view symbol) const;
    explicit Constructors(const Program&);
    [[nodiscard]] std::string_view target(std::string_view) const;
    [[nodiscard]] std::string_view target(const Term&) const;
    [[nodiscard]] std::optional<std::string_view>
    argument(const Term&, const Definitions&, std::size_t position, std::string_view key) const;
    [[nodiscard]] std::optional<std::string_view>
    argument(const Term&, const Definitions&, std::string_view key) const;

private:
    std::unordered_map<std::string_view, Factory> factories_;
};

} // namespace proofline::semantics
