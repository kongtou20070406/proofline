#include "proofline/transformation/dispatch_source.hpp"

#include <stdexcept>

namespace proofline::transformation {

kernels::KernelArtifact
emit_dispatch_site(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name,
    bool autograd
) {
    if (!portfolio.reason.empty()) {
        kernels::KernelArtifact skipped;
        skipped.guard.reason = portfolio.reason;
        return skipped;
    }
    kernels::LaunchDomain domain;
    domain.hot_threshold = portfolio.hot_threshold;
    domain.autograd = autograd;
    switch (mode) {
    case Specialize::Aot:
        domain.admission = kernels::Admission::Fixed;
        break;
    case Specialize::Jit:
        domain.admission = kernels::Admission::OnDemand;
        break;
    case Specialize::Hybrid:
        domain.admission = kernels::Admission::Hybrid;
        break;
    }
    domain.excluded = portfolio.excluded_shapes;
    for (const auto& variant : portfolio.variants) {
        if (variant.shape.empty())
            domain.masked_tails = true;
        else
            domain.shapes.push_back(variant.shape);
    }
    // A hybrid reserves concrete launch slots for all static variants.
    // JIT admits even profiled shapes through the hotness threshold.
    if (portfolio.max_variants < domain.shapes.size())
        throw std::invalid_argument("Launch portfolio exceeds the concrete shape budget");
    domain.capacity =
        portfolio.max_variants - (mode == Specialize::Hybrid ? domain.shapes.size() : 0);
    return kernels::emit_site(program, backend, dtype, semantics, domain, name);
}

kernels::KernelArtifact
emit_dispatch(
    const kernels::KernelProgram& program,
    kernels::Backend backend,
    std::string_view dtype,
    std::string_view semantics,
    const Portfolio& portfolio,
    Specialize mode,
    const std::string& name,
    bool autograd
) {
    kernels::KernelArtifact site =
        emit_dispatch_site(program, backend, dtype, semantics, portfolio, mode, name, autograd);
    if (site.guard.supported)
        site.source = kernels::kernel_preamble(backend)
                      + "\n\n"
                      + site.source
                      + "\nrun = dispatch_"
                      + name
                      + "\n";
    return site;
}
} // namespace proofline::transformation
