#pragma once

#include "proofline/transformation/deployment.hpp"
#include "proofline/transformation/graph_fusion.hpp"
#include "source_text.hpp"

#include <stdexcept>

namespace proofline::transformation::graph_fusion {

struct Companion {
    std::string alias, sidecar;
};

[[nodiscard]] Companion companion(const deploy::Context&, std::size_t file);
[[nodiscard]] std::string loader(const Companion&);

// A source occurrence and its executable have different identities. Keep
// the ports in Python evaluation order until the winning graph is linked.
struct DeviceSite : Companion {
    std::string key;
    Kernel kernel;
    kernels::Guard guard;
    std::optional<kernels::KernelProgram> prelude;
    bool packed{}, rotary{};

    semantics::SourceSpan span;
    std::optional<Id> result;
    std::vector<std::string> arguments;
    std::vector<std::pair<std::string, std::string>> bindings;
    std::string reference, assignment;
    bool reverse{}, captured{};
    // A sole stable receiver may be evaluated lazily when the preceding
    // statement's original module can mutate the caller before a miss.
    bool deferred{};
    std::string choice_id{};
    // Consecutive launches consumed by a single outlined expression use
    // the first launch's key. Only selected expressions install the entry.
    std::string chain{};
    // Ordered preconditions of the original module invocation. Evaluate
    // them at the region boundary, before reading any implicit state.
    std::vector<std::string> module_guards;
    // A prepared operand has model lifetime. The owner is a control
    // argument of the enclosing region, never a kernel or tensor port.
    std::string owner;
    // A non-affine norm with a symbolic last axis has no state tensor
    // whose dimensions can witness the row shape at the region boundary.
    std::string live_suffix;

    [[nodiscard]] std::string entry_arguments() const;
    [[nodiscard]] std::string expression(const deploy::Context&) const;
    [[nodiscard]] std::string original() const;
    [[nodiscard]] std::string fast(std::string result) const;
};

[[nodiscard]] std::string module_conditions(std::span<const std::string> guards);
[[nodiscard]] std::string guarded_hit(
    std::span<const std::string> guards,
    const std::string& result,
    const std::string& call,
    const std::string& newline
);

using Device = std::shared_ptr<DeviceSite>;
[[nodiscard]] Device emit_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude = nullptr
);

// Pack the prelude's P equal-width operands into one [..., P*K] tensor.
// The replacement consumes that tensor, the matrix, then an optional bias.
[[nodiscard]] Device emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
);

[[nodiscard]] Device emit_rotary_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key
);

using deploy::syntax::join;
} // namespace proofline::transformation::graph_fusion
