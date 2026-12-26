#include "graph_fusion_runtime.hpp"

#include "proofline/semantics/source_map.hpp"

namespace proofline::transformation::graph_fusion {
// Names are deterministic across processes and independent of checkout paths.
// The relative path distinguishes module names with case or punctuation.
static std::string
key_for(std::string_view text) {
    return "k" + semantics::source_key(text);
}

Companion
companion(const deploy::Context& context, std::size_t file) {
    const auto alias = context.prefix(file) + "gpu";
    return {alias, alias + "_" + key_for(context.files[file].path) + ".py"};
}

std::string
loader(const Companion& site) {
    const std::string& alias = site.alias;
    const auto module = site.sidecar.substr(0, site.sidecar.size() - 3);
    // Load by location for scripts and importlib consumers, which may have no
    // package or sys.path entry. Triton needs the kernel's real source file.
    return "def "
           + alias
           + R"PY(_load() -> object:
    import importlib.util
    from pathlib import Path
    import sys
    name: str = __name__ + '.)PY"
           + module
           + R"PY('
    path: Path = Path(__file__).with_name(')PY"
           + module
           + R"PY(.py')
    spec = importlib.util.spec_from_file_location(name, path)
    helper = importlib.util.module_from_spec(spec)
    sys.modules[name] = helper
    try:
        spec.loader.exec_module(helper)
    except BaseException:
        del sys.modules[name]
        raise
    return helper

)PY"
           + alias
           + " = "
           + alias
           + "_load()\ndel "
           + alias
           + "_load\n";
}

std::string
DeviceSite::original() const {
    return assignment + reference;
}

std::string
DeviceSite::fast(std::string result) const {
    if (reverse)
        result += "[::-1]";
    return assignment + result;
}

static std::string
predicates(std::span<const std::string> guards, const std::string& newline) {
    const auto continuation = newline + "    ";
    return continuation + "(" + join(guards, ")" + continuation + "and (") + ")";
}

std::string
module_conditions(std::span<const std::string> guards) {
    return guards.empty() ? "True" : predicates(guards, "\n    ") + "\n    ";
}

std::string
guarded_hit(
    std::span<const std::string> guards,
    const std::string& result,
    const std::string& call,
    const std::string& newline
) {
    const auto hit = "(" + result + " := " + call + ") is not None";
    if (guards.empty())
        return hit;
    return "(" + predicates(guards, newline) + newline + "    and " + hit + newline + ")";
}

std::string
DeviceSite::entry_arguments() const {
    return join(arguments)
           + (owner.empty() ? "" : ", " + owner)
           + (live_suffix.empty() ? "" : ", " + live_suffix);
}

std::string
DeviceSite::expression(const deploy::Context& ctx) const {
    const bool direct = ctx.settings.dispatch == deploy::Dispatch::Static;
    const std::string invoke =
        alias + (direct ? ".run_" : ".region_") + key + "(" + entry_arguments() + ")";
    if (direct)
        return fast(invoke);
    // The fallback stays in the caller's lexical scope, rather than a thunk
    // allocated for each successful launch. Only tensors and tuples are hits.
    const std::string out = ctx.prefix(span.file) + "result_" + std::to_string(span.begin);
    return assignment
           + "("
           + out
           + (reverse ? "[::-1]" : "")
           + " if "
           + guarded_hit(module_guards, out, invoke, "\n" + ctx.indent(span))
           + " else "
           + reference
           + ")";
}

namespace {
Device
device_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude,
    bool packed,
    bool rotary = false
) {
    // Pricing uses the workload shape. Generated code additionally needs
    // an open-shape launch table; library providers own that decision.
    kernels::Guard guard;
    if (kernel.implementation == Implementation::Generated) {
        guard = kernels::plan_kernel(
            kernel.program,
            context.settings.kernel_backend(),
            kernel.effective_dtype(context.settings.dtype),
            contract(context.policy.numerics),
            {}
        );
        if (!guard.supported)
            return {};
    }
    auto site = std::make_shared<DeviceSite>();
    static_cast<Companion&>(*site) = companion(context, file);
    site->key = key;
    site->kernel = kernel;
    site->guard = std::move(guard);
    if (prelude)
        site->prelude = *prelude;
    site->packed = packed;
    site->rotary = rotary;
    return site;
}

} // namespace

Device
emit_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram* prelude
) {
    return device_site(context, file, kernel, key, prelude, false);
}

Device
emit_packed_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key,
    const kernels::KernelProgram& prelude
) {
    return device_site(context, file, kernel, key, &prelude, true);
}

Device
emit_rotary_site(
    const deploy::Context& context,
    std::size_t file,
    const Kernel& kernel,
    const std::string& key
) {
    return device_site(context, file, kernel, key, nullptr, false, true);
}

} // namespace proofline::transformation::graph_fusion
