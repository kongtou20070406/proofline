#pragma once

#include "emission_internal.hpp"

namespace proofline::kernels::emission {

enum class LibraryMode { Direct, Prepared, Admitted };

// Direct callers own a fixed input domain; admitted regions already
// checked the live operands. Mixed regions cache the prepared call.
[[nodiscard]] std::string library_epilogue(
    const KernelProgram& program,
    const std::string& key,
    LibraryMode mode,
    std::optional<std::size_t> rank = {},
    FixedProduct product = {}
);

} // namespace proofline::kernels::emission
