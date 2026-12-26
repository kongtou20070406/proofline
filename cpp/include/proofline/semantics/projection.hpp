#pragma once

#include "proofline/semantics/computation.hpp"

namespace proofline::semantics {

// Evaluate as linear(input, transpose ? weight.t() : weight, bias).
// The ID of a state projection's weight is the stored tensor, not a view
// recreated at each use. Module dispatch remains on the call's origin.
struct Projection {
    Id input, weight;
    std::optional<Id> bias;
    bool transpose{}, matrix_only{};
};

// Axis operations on the activation and on a weight have different rank
// contracts. A swap of the last axes distributes across a batch; .T does not.
struct MatrixTranspose {
    Id input;
    bool matrix_only;
    // A positive axis names the final pair only at the given rank. Purely
    // negative axes retain their meaning under additional batch dimensions.
    std::optional<std::size_t> rank = {};
};

[[nodiscard]] std::optional<MatrixTranspose> matrix_transpose(const Term&, const Definitions&);
// The mathematical operator is shared, but mm fixes rank two and bmm
// fixes rank three with no broadcasting. Older images can name the
// overload only in the target rather than the normalized attributes.
enum class MatrixForm { Matmul, Mm, Bmm };
[[nodiscard]] std::optional<MatrixForm> matrix_form(const Term&);
[[nodiscard]] bool matrix_product(const Term&);
[[nodiscard]] bool is_projection(const Term&);
[[nodiscard]] bool linear_map(const Term&, const Computation&);

// A projection may itself consume a computed weight. State projections
// additionally require stable parameter or buffer addresses for both ports.
[[nodiscard]] std::optional<Projection> projection(const Term&, const Definitions&);
[[nodiscard]] std::optional<Projection>
projection(const Term&, const Computation&, const Definitions&);
[[nodiscard]] std::optional<Projection>
state_projection(const Term&, const Computation&, const Definitions&);

} // namespace proofline::semantics
