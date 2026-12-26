#include "proofline/resources/capability.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace proofline::resources {
namespace {
bool
unspecified(const std::string& vendor) {
    return vendor.empty() || vendor == "unknown" || vendor == "generic";
}

std::string
canonical_vendor(const std::string& vendor) {
    if (vendor == "ascend")
        return "huawei";
    if (vendor == "tpu")
        return "google";
    if (vendor == "amd_cpu" || vendor == "intel" || vendor == "x86")
        return "cpu";
    return vendor;
}

void
specialize_mxu(InstructionSet& isa, occupancy::Count side) {
    for (auto& [_, atom] : isa.atoms) {
        std::size_t pos = atom.family.find("{mxu}");
        if (pos == std::string::npos)
            continue;
        const std::string digits = std::to_string(side);
        do {
            atom.family.replace(pos, 5, digits);
            pos = atom.family.find("{mxu}", pos + digits.size());
        } while (pos != std::string::npos);
        atom.m = atom.n = atom.k = side;
    }
}
} // namespace

Instruction
InstructionSet::lookup(const std::string& spelling, const std::string& canonical_format) const {
    const auto alias = aliases.find(spelling);
    const std::string& dtype = alias == aliases.end() ? canonical_format : alias->second;
    if (const auto native = atoms.find(dtype); native != atoms.end()) {
        const std::string& label = native->second.family;
        const bool scalar =
            label.find("scalar") != std::string::npos || label.find("fma.rn.") != std::string::npos;
        return {dtype, native->second, scalar ? Eligibility::Scalar : Eligibility::Native};
    }
    if (const auto order = dequant_order.find(dtype); order != dequant_order.end()) {
        for (const std::string& activation : order->second) {
            if (const auto match = atoms.find(activation); match != atoms.end()) {
                Atom atom = match->second;
                atom.family = "dequant_to_" + activation + " + " + atom.family;
                return {dtype, std::move(atom), Eligibility::Dequantize};
            }
        }
    }
    return {dtype, {"", 1, 1, 1}, atoms.empty() ? Eligibility::Unknown : Eligibility::Unsupported};
}

ArchitectureMatch
match_architecture(const DeviceArchitecture& device, bool listed) {
    const std::string& arch = device.arch;
    const std::string& vendor = device.vendor;
    if (listed && arch != "generic")
        return {arch, std::nullopt};
    if (arch.starts_with("apple_") || vendor == "apple")
        return {"apple", "apple"};
    const std::string canonical = canonical_vendor(vendor);
    if ((device.mxu_dim > 0 && unspecified(vendor))
        || canonical == "google"
        || arch.starts_with("tpu"))
        return {"tpu", "google"};
    if (canonical == "huawei"
        || arch.find("ascend") != std::string::npos
        || arch.find("davinci") != std::string::npos)
        return {"huawei", "huawei"};
    if (canonical == "habana" || arch.starts_with("gaudi"))
        return {"gaudi3", "habana"};
    if (arch.starts_with("xe_"))
        return {"xe_hpc", "intel"};
    if (canonical == "cpu" || arch.starts_with("x86") || arch.starts_with("cpu"))
        return {"cpu", "cpu"};
    return {"generic", vendor};
}

EffectiveArchitecture
ArchitectureMatch::resolve(
    const DeviceArchitecture& device,
    ArchitectureTemplate specification
) const {
    std::string expected = family_vendor.value_or(specification.vendor);
    if (unspecified(expected))
        expected = device.vendor;
    if (!unspecified(device.vendor)
        && canonical_vendor(device.vendor) != expected
        && device.vendor != expected) {
        throw std::invalid_argument(
            "Conflicting device vendor='"
            + device.vendor
            + "' and "
            + expected
            + " arch='"
            + device.arch
            + "', mxu="
            + std::to_string(device.mxu_dim)
        );
    }
    occupancy::Limits limits = specification.physical;
    if (device.smem_per_sm_kb) {
        const double kib = *device.smem_per_sm_kb;
        if (!(kib > 0.0 && std::isfinite(kib)))
            throw std::invalid_argument("smem_per_sm_kb must be finite and positive");
        limits.smem_per_sm = std::min(limits.smem_per_sm, kib * 1024.0);
    }
    limits.smem_per_cta = std::min(limits.smem_per_cta, limits.smem_per_sm);
    if (specification.mxu_min_dim)
        specialize_mxu(specification.isa, std::max(specification.mxu_min_dim, device.mxu_dim));
    return {
        family_vendor ? device.arch : specification.arch,
        std::move(expected),
        limits,
        specification.max_regfile_kb,
        specification.has_cluster_dsm && device.cluster_enabled,
        specification.has_tmem && device.tensor_memory_enabled,
        specification.sfu_fp32_ratio,
        std::move(specification.isa)
    };
}

occupancy::Limits
EffectiveArchitecture::limits(double regfile_per_sm_kb) const {
    const double words = regfile_per_sm_kb * 256.0;
    if (!(regfile_per_sm_kb > 0
          && words < static_cast<double>(std::numeric_limits<occupancy::Count>::max())))
        throw std::invalid_argument("regfile_per_sm_kb must fit a positive register file");
    if (max_regfile_kb && regfile_per_sm_kb > *max_regfile_kb) {
        std::ostringstream error;
        error
            << "regfile_per_sm_kb ("
            << regfile_per_sm_kb
            << ") exceeds "
            << vendor
            << " "
            << arch
            << " physical limit ("
            << *max_regfile_kb
            << " KiB/SM)";
        throw std::invalid_argument(error.str());
    }
    occupancy::Limits resolved = carveout;
    resolved.register_words = static_cast<occupancy::Count>(words);
    return resolved;
}
} // namespace proofline::resources
