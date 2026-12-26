#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

namespace proofline::semantics {

// A public torch class and its implementation path denote one identity.
// The returned spelling belongs to the catalog. Unknown symbols have no
// match, including third-party classes with a familiar unqualified name.
[[nodiscard]] std::string_view module_symbol(std::string_view target);

// The eval-mode module body returns the exact input object. A free dropout
// call has its own training operand, and a view can alias without identity.
[[nodiscard]] bool eval_identity(std::string_view op);

// For a body whose module_effect is State, identify the modified slots
// separately from its caller-owned activation.
[[nodiscard]] bool writes_state(std::string_view op, std::string_view role, bool training);

// Spatial rank excludes the batch and channel axes. Both a module body
// and its equivalent functional operator use this same window geometry.
struct Convolution {
    std::size_t rank;
    bool transposed;
    // Lazy layers have window geometry before they own materialized weights.
    bool lazy{};
};

struct Pooling {
    std::size_t rank;
    bool adaptive;
    bool maximum;
};

[[nodiscard]] std::optional<Convolution> convolution_kind(std::string_view op);
[[nodiscard]] std::optional<Pooling> pooling_kind(std::string_view op);
// The rank-specific BatchNorm classes share one functional operator.
// Retain the constructor constraint when composing them with a convolution.
[[nodiscard]] std::optional<std::size_t> batch_norm_rank(std::string_view target);

} // namespace proofline::semantics
