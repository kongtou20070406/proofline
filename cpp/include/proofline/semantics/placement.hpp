#pragma once

#include <optional>
#include <string_view>

namespace proofline::semantics {

// A placement describes the workload. It carries neither a hardware
// profile nor any assertion about the machine running the compiler.
// Device ordinals are preserved on ValueType for same-device checks.
enum class Placement { Unspecified, Cpu, Cuda, Other, Mixed };

[[nodiscard]] constexpr std::string_view
name(Placement value) {
    switch (value) {
    case Placement::Cpu:
        return "cpu";
    case Placement::Cuda:
        return "cuda";
    case Placement::Other:
        return "other";
    case Placement::Mixed:
        return "mixed";
    case Placement::Unspecified:
        return "unspecified";
    }
    return "unspecified";
}

[[nodiscard]] constexpr Placement
placement(std::string_view device) {
    const std::string_view type = device.substr(0, device.find(':'));
    if (type.empty() || type == "unknown" || type == "?" || type == "*")
        return Placement::Unspecified;
    if (type == "cuda")
        return Placement::Cuda;
    if (type == "cpu")
        return Placement::Cpu;
    return Placement::Other;
}

// A generic device is compatible with a specified ordinal. Callers
// joining multiple operands retain the most specific known identifier.
[[nodiscard]] constexpr std::optional<std::string_view>
common_device(std::string_view a, std::string_view b) {
    if (a == b || placement(b) == Placement::Unspecified)
        return a;
    if (placement(a) == Placement::Unspecified)
        return b;
    const std::size_t x = a.find(':');
    const std::size_t y = b.find(':');
    if (a.substr(0, x) != b.substr(0, y))
        return {};
    const auto open = [](std::string_view ordinal) {
        return ordinal.empty() || ordinal == "*" || ordinal == "?";
    };
    if (x == a.npos || open(a.substr(x + 1)))
        return b;
    if (y == b.npos || open(b.substr(y + 1)))
        return a;
    return {};
}

[[nodiscard]] constexpr bool
same_device_domain(std::string_view a, std::string_view b) {
    return common_device(a, b).has_value();
}

// Known non-CUDA PyTorch/accelerator device prefixes recognized as concrete
// placements distinct from host CPU and NVIDIA CUDA.
[[nodiscard]] constexpr bool
known_non_cuda_backend(std::string_view type) {
    return type == "meta"
           || type == "xpu"
           || type == "mps"
           || type == "hpu"
           || type == "npu"
           || type == "mlu"
           || type == "musa"
           || type == "tpu"
           || type == "xla"
           || type == "hip"
           || type == "rocm"
           || type == "vulkan"
           || type == "mtia"
           || type == "maia"
           || type == "ipu"
           || type == "dml"
           || type == "sdaa"
           || type == "privateuseone";
}

// Profiles historically store both device identifiers and marketing
// labels in the same field. Only a known identifier constrains execution.
[[nodiscard]] constexpr Placement
device_hint(std::string_view description) {
    const Placement place = placement(description);
    if (place != Placement::Other)
        return place;
    const std::string_view type = description.substr(0, description.find(':'));
    if (known_non_cuda_backend(type))
        return Placement::Other;
    return Placement::Unspecified;
}

} // namespace proofline::semantics
