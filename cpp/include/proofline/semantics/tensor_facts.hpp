#pragma once

#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/semantic_program.hpp"

#include <span>

namespace proofline::semantics {

// Keep tensor values, dimension tuples (x.shape) and integer dimensions
// (x.shape[i]) distinct. Quantities are conditional on the constraints;
// an empty work formula is unknown work, not a zero-cost instruction.
struct TensorFacts {
    ValueType type;
    std::optional<Shape> dimensions;
    std::optional<std::string> scalar;
    std::string flops;
    std::vector<std::string> constraints;
};

// Scalars describe one extent; tuple/list syntax separates only at the
// outermost commas, preserving symbolic expressions as single dimensions.
[[nodiscard]] std::optional<Shape> dimension_list(std::string_view value);
[[nodiscard]] std::optional<Shape> spatial_dimensions(std::string_view value, std::size_t rank);

// A functional or traced convolution supplies its kernel geometry through
// the weight operand. Use the same attributes as the corresponding module
// when inferring tensor extents or composing tiled receptive fields.
struct ConvolutionSpec {
    Convolution kind;
    Attributes attributes;
};

[[nodiscard]] std::optional<ConvolutionSpec>
convolution_spec(const Term& term, std::span<const TensorFacts> operands);

// One transfer rule per operation. No binding to a Python object, device
// profile or timing model. A multiply-accumulate counts as two operations.
[[nodiscard]] TensorFacts infer_tensor(
    const Term& term,
    std::span<const TensorFacts> operands,
    const Member* member = nullptr
);

[[nodiscard]] TensorFacts infer_module(const Member& field, const TensorFacts& input);

namespace refinement {
// Projection order for static operators. Caller-supplied tensor facts can
// refine this via the linker's regular symbolic transfer.
[[nodiscard]] std::optional<std::vector<std::size_t>>
permutation(const Function& function, const Term& term, std::size_t rank);
} // namespace refinement

} // namespace proofline::semantics
