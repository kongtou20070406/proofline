#pragma once

#include "proofline/occupancy.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace proofline::resources {

struct Atom {
    std::string family;
    occupancy::Count m, n, k;

    bool operator==(const Atom&) const = default;
};

enum class Eligibility { Native, Scalar, Dequantize, Unknown, Unsupported };

struct Instruction {
    std::string dtype;
    Atom atom;
    Eligibility eligibility;
};

// ISA aliases precede the general format catalog: an instruction can distinguish
// variants (e.g. FP8-FNUZ vs OCP) with identical byte and throughput models.
struct InstructionSet {
    std::unordered_map<std::string, Atom> atoms;
    std::unordered_map<std::string, std::string> aliases;
    std::unordered_map<std::string, std::vector<std::string>> dequant_order;

    [[nodiscard]] Instruction
    lookup(const std::string& spelling, const std::string& canonical_format) const;
};

struct DeviceArchitecture {
    std::string arch;
    std::string vendor;
    bool cluster_enabled;
    std::optional<double> smem_per_sm_kb;
    bool tensor_memory_enabled;
    occupancy::Count mxu_dim;
};

struct ArchitectureTemplate {
    std::string arch;
    std::string vendor;
    occupancy::Limits physical;
    std::optional<double> max_regfile_kb;
    bool has_cluster_dsm;
    bool has_tmem;
    occupancy::Count mxu_min_dim;
    double sfu_fp32_ratio;
    InstructionSet isa;
};

struct EffectiveArchitecture {
    std::string arch;
    std::string vendor;
    occupancy::Limits carveout;
    std::optional<double> max_regfile_kb;
    bool has_cluster_dsm;
    bool has_tmem;
    double sfu_fp32_ratio;
    InstructionSet isa;

    // Checking a register-file override belongs to the occupancy use case;
    // format and instruction queries need no register-file measurement.
    [[nodiscard]] occupancy::Limits limits(double regfile_per_sm_kb) const;
};

// Load only the requested template, so unused rows remain lazy. A family match
// preserves the device's input architecture label in the effective record.
struct ArchitectureMatch {
    std::string key;
    std::optional<std::string> family_vendor;

    [[nodiscard]] EffectiveArchitecture
    resolve(const DeviceArchitecture& device, ArchitectureTemplate specification) const;
};

[[nodiscard]] ArchitectureMatch match_architecture(const DeviceArchitecture& device, bool listed);
} // namespace proofline::resources
