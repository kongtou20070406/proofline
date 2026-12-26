#pragma once

#include <proofline/kernels/emission.hpp>
#include <proofline/transformation/specialization.hpp>

namespace proofline::transformation {
// Return an independent module with a public run(reference, *inputs).
// A declined portfolio has no source; guard.reason explains the decision.
[[nodiscard]] kernels::KernelArtifact emit_dispatch(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name = "region",
    bool autograd = false
);

// Prefix once with kernels::kernel_preamble(backend) when composing sites.
[[nodiscard]] kernels::KernelArtifact emit_dispatch_site(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name,
    bool autograd = false
);
} // namespace proofline::transformation
