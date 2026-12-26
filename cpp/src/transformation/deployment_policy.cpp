#include "proofline/transformation/deployment_analysis.hpp"
#include "proofline/transformation/deployment_format.hpp"

#include <stdexcept>

namespace proofline::transformation::deploy {
namespace {
using semantics::Placement;

std::optional<DevicePolicy>
incompatible(const Settings& settings) {
    if (settings.placement == Placement::Cpu || settings.placement == Placement::Other)
        return DevicePolicy::NonCudaPlacement;
    const std::string_view vendor = settings.vendor;
    if (!vendor.empty() && vendor != "nvidia" && vendor != "generic" && vendor != "unknown")
        return DevicePolicy::Vendor;
    return {};
}

// Only an entirely host-side input contract fixes placement to the host.
// A CPU length tensor beside an unspecified activation is compatible with
// a device region. The actual ports determine its runtime applicability.
Placement
workload(const semantics::InputTypes& inputs) {
    if (inputs.empty())
        return Placement::Unspecified;
    const Placement first = semantics::placement(inputs.begin()->second.device);
    bool same = true;
    bool portable = false;
    for (const auto& [key, input] : inputs) {
        const Placement place = semantics::placement(input.device);
        same &= place == first;
        portable |= place == Placement::Unspecified || place == Placement::Cuda;
    }
    if (same)
        return first;
    return portable ? Placement::Mixed : Placement::Other;
}

std::string_view
floating_format(std::string_view spelling) {
    const std::string_view dtype = semantics::element_name(spelling);
    return dtype.starts_with("fp")
                   || dtype.starts_with("float")
                   || dtype == "bf16"
                   || dtype == "tf32"
               ? dtype
               : std::string_view{};
}

std::string_view
arithmetic(const semantics::InputTypes& inputs) {
    std::string_view format;
    for (const auto& [key, input] : inputs) {
        const std::string_view dtype = floating_format(input.dtype);
        if (dtype.empty())
            continue;
        if (!format.empty() && format != dtype)
            return "fp32";
        format = dtype;
    }
    return format;
}

std::string
resolve_dtype(
    std::string_view requested,
    const semantics::InputTypes& inputs,
    const semantics::InputTypes& members,
    std::string_view observed
) {
    if (!requested.empty())
        return std::string(semantics::element_name(requested));
    // Index and mask tensors do not set the arithmetic format. A typed
    // embedding table has stronger evidence than a trace-wide default.
    std::string_view format = arithmetic(inputs);
    if (format.empty())
        format = arithmetic(members);
    if (format.empty())
        format = floating_format(observed);
    return format.empty() ? "fp32" : std::string(format);
}

bool
has_cuda_values(const semantics::Linkage& linked) {
    for (const semantics::FunctionFacts& summary : linked.functions)
        for (const auto& [id, fact] : summary.refinements.values)
            if (fact.cuda.value_or(false)
                || semantics::placement(fact.type.device) == Placement::Cuda)
                return true;
    return false;
}
} // namespace

std::string
target_dtype(
    std::string_view requested,
    const semantics::InputTypes& inputs,
    const semantics::InputTypes& members
) {
    return resolve_dtype(requested, inputs, members, {});
}

std::string
target_dtype(
    const semantics::EntrySignature& signature,
    std::string_view requested,
    const semantics::InputTypes& members
) {
    return resolve_dtype(requested, signature.inputs, members, signature.observed_dtype);
}

Settings
Settings::for_program(
    const semantics::Linkage& linked,
    const semantics::InputTypes& members
) const {
    Settings resolved = *this;
    const semantics::EntrySignature signature = semantics::entry_signature(linked);
    resolved.dtype = target_dtype(signature, dtype, members);
    const Placement input = workload(signature.inputs);
    if (placement == Placement::Unspecified || input == Placement::Cpu || input == Placement::Other)
        resolved.placement = input;
    // A data loader may enter on CPU and explicitly transfer a tensor
    // before a compute-heavy region. Only a fixed non-CUDA deployment
    // profile rules out that region irrespective of the program's values.
    if ((input == Placement::Cpu || input == Placement::Other)
        && (placement == Placement::Unspecified || placement == Placement::Cuda)
        && has_cuda_values(linked))
        resolved.placement = Placement::Mixed;
    return resolved;
}

kernels::Backend
Settings::kernel_backend() const {
    return backend == Backend::Cuda ? kernels::Backend::Cuda : kernels::Backend::Triton;
}

std::string_view
Settings::kernel_name() const {
    return name(kernel_backend() == kernels::Backend::Cuda ? Backend::Cuda : Backend::Triton);
}

DevicePolicy
Settings::device_policy() const {
    if (training) {
        if (backend != Backend::Triton)
            return DevicePolicy::Training;
        if (const auto reason = incompatible(*this))
            return *reason;
        return dispatch == Dispatch::Static ? DevicePolicy::Direct : DevicePolicy::Portable;
    }
    if (backend == Backend::Torch || backend == Backend::Inductor)
        return DevicePolicy::Framework;
    if (const auto reason = incompatible(*this))
        return *reason;
    // A direct call unconditionally executes the kernel. A portable
    // multiversion region instead keeps its library/reference implementation
    // for other devices, gradients and hosts lacking the accelerator package.
    if (dispatch != Dispatch::Static)
        return DevicePolicy::Portable;
    if (backend != Backend::Auto || placement == Placement::Cuda || vendor == "nvidia")
        return DevicePolicy::Direct;
    return DevicePolicy::StaticRequiresTarget;
}

bool
Settings::allows_device_kernels() const {
    const DevicePolicy policy = device_policy();
    return policy == DevicePolicy::Portable || policy == DevicePolicy::Direct;
}

bool
Settings::allows_training_autograd() const {
    return training && backend == Backend::Triton && !incompatible(*this);
}

bool
Settings::allows_library_regions() const {
    if (training)
        return false;
    // Framework-only publication uses ordinary public operators. A
    // device-specific library entry has a host implementation, so unlike
    // a generated launch its static form can use an open device domain.
    const DevicePolicy policy = device_policy();
    return policy == DevicePolicy::Portable
           || policy == DevicePolicy::Direct
           || policy == DevicePolicy::StaticRequiresTarget;
}

bool
Settings::allows_cuda_graphs() const {
    return cuda_graphs && !training && backend != Backend::Inductor && !incompatible(*this);
}

std::string_view
name(DevicePolicy policy) {
    switch (policy) {
    case DevicePolicy::Portable:
        return "portable";
    case DevicePolicy::Direct:
        return "direct";
    case DevicePolicy::Framework:
        return "framework";
    case DevicePolicy::Training:
        return "training";
    case DevicePolicy::NonCudaPlacement:
        return "non_cuda_placement";
    case DevicePolicy::Vendor:
        return "unsupported_vendor";
    case DevicePolicy::StaticRequiresTarget:
        return "static_requires_target";
    }
    throw std::invalid_argument("Unknown device policy");
}

} // namespace proofline::transformation::deploy
