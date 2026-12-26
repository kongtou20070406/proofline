#pragma once

#include "frozen_internal.hpp"
#include "proofline/transformation/deployment.hpp"

namespace proofline::transformation::deploy::weights_detail {
// Source placement consumes the same immutable choices as the IR report.
[[nodiscard]] Family family(const frozen::Plan&, SourceSpan);
[[nodiscard]] std::optional<Family>
bind(const Context&, const Body&, const frozen::Plan&, const frozen::Fold&);
[[nodiscard]] std::optional<Family>
bind(const Context&, const Body&, const frozen::Plan&, const frozen::Merge&);
[[nodiscard]] std::optional<Family>
bind(const Context&, const Body&, const frozen::Plan&, const frozen::Pack&);

// The caller binds the logical module at its original read. Apply the
// outer invocation guards before looking up the prepared leaf's state.
[[nodiscard]] std::optional<std::string> wrapper_guards(
    const Context&,
    const Body&,
    const frozen::Plan&,
    std::span<std::pair<Id, std::string>> receivers = {}
);

// The launch wrapper has already admitted the raw operand. Prepare its
// transposed dense orientation once, with the same lifetime as other packs.
[[nodiscard]] std::string prepared_matrix(
    const Context&,
    SourceSpan site,
    Id weight_id,
    std::string_view owner,
    std::string_view raw_weight,
    std::vector<Helper>& helpers,
    std::string_view sidecar = {}
);

// A joint producer/consumer can read columns directly from the packed
// matrix. The caller owns the cut and checks the owner and all producers
// before evaluating this unconditional tensor expression in column order.
[[nodiscard]] std::optional<std::string> packed_result(
    const Context&,
    const semantics::Function&,
    std::span<const semantics::Term* const> calls,
    std::vector<Helper>& helpers,
    std::string_view input = {},
    std::vector<std::string>* requirements = nullptr,
    std::span<const std::pair<Id, std::string>> receivers = {}
);

// A joint caller has one entry for the entire region, including its
// producers. Only standalone weight transformations own a local entry.
enum class Entry { Local, Joint };
void instantiate(const Context&, Alternative&, Entry);

} // namespace proofline::transformation::deploy::weights_detail
