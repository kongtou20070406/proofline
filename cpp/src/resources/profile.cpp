#include "proofline/resources/profile.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace proofline::resources {
namespace {

// Stable, order-independent revision tag for replay diagnostics, not a cache key.
// Encode lengths and binary64 fields explicitly to keep locale/ABI out of the ID.
class Fingerprint {
public:
    void
    append(std::string_view text) {
        word(text.size());
        for (const unsigned char c : text)
            byte(c);
    }

    void
    append(double x) {
        word(std::bit_cast<std::uint64_t>(x));
    }

    [[nodiscard]] std::string
    label() const {
        return "physical-v1:" + std::to_string(value_);
    }

private:
    void
    byte(std::uint8_t octet) {
        value_ ^= octet;
        value_ *= 1099511628211ULL;
    }

    void
    word(std::uint64_t bits) {
        for (int i = 0; i != 8; ++i) {
            byte(static_cast<std::uint8_t>(bits));
            bits >>= 8;
        }
    }

    std::uint64_t value_{14695981039346656037ULL};
};

std::string
physical_revision(const ResourceProfile& profile) {
    const Device& d = profile.device();
    Fingerprint tag;
    tag.append(d.vendor);
    tag.append(d.architecture);
    for (const double quantity :
         {d.bandwidth,
          d.dispatch_seconds,
          d.graph_seconds,
          d.eager_seconds,
          d.cache_capacity,
          d.cache_bandwidth,
          d.vram_bytes,
          d.available_bytes.value_or(-1.),
          d.host_bandwidth,
          d.interconnect_bandwidth,
          double(d.unified_memory),
          d.sms,
          d.cluster_size,
          d.array_width,
          d.sm_sram_bytes,
          d.shared_bytes,
          d.register_file_bytes,
          d.tensor_memory_bytes,
          d.grid_sync_seconds,
          d.cluster_sync_seconds})
        tag.append(quantity);
    const std::map<std::string, double> channels(d.channels.begin(), d.channels.end());
    for (const auto& [key, value] : channels) {
        tag.append(key);
        tag.append(value);
    }
    tag.append("formats");
    for (const auto& [name, rate] : profile.rates()) {
        tag.append(name);
        tag.append(rate.dense);
        tag.append(rate.sparse);
        tag.append(rate.storage_bytes);
    }
    return tag.label();
}
} // namespace

ResourceProfile::ResourceProfile(Device device, const FormatPolicy& policy)
    : device_(std::move(device)) {
    const hardware::Channels& channels = device_.channels;
    if (!channels.contains("F"))
        throw std::invalid_argument("missing base throughput channel F");
    const double base = channels.at("F");
    const auto factor = channels.find("sparse_24_multiplier");
    const double sparse_factor = factor == channels.end() ? 1. : std::max(1., factor->second);
    fallback_ = {base, base * sparse_factor, 2.};
    hardware::Channels dense = policy.plan.evaluate(channels, base);
    for (const auto& [key, value] : device_.overrides) {
        const auto alias = policy.aliases.find(key);
        dense.insert_or_assign(alias == policy.aliases.end() ? key : alias->second, value);
    }
    for (const auto& [name, format] : policy.formats) {
        const double value = dense.contains(name) ? dense.at(name) : base;
        rates_.emplace(
            name,
            Rate{value, format.sparse ? value * sparse_factor : value, format.storage_bytes}
        );
    }
    // A standalone measured profile may advertise an additional channel even
    // when the application has no storage convention for that format yet.
    for (const auto& [key, value] : dense) {
        rates_.try_emplace(key, Rate{value, value * sparse_factor, fallback_.storage_bytes});
    }
    for (const auto& [alias, key] : policy.aliases) {
        if (!rates_.contains(key))
            throw std::invalid_argument("unknown format " + key + " for alias " + alias);
        rates_.insert_or_assign(alias, rates_.at(key));
    }
    revision_ = physical_revision(*this);
}

double
available_bytes(
    double capacity_bytes,
    std::optional<double> wired_limit_bytes,
    double reserve_gib,
    double frac_cap
) noexcept {
    const double cap = capacity_bytes * frac_cap;
    const double available = wired_limit_bytes.value_or(0.);
    const double limit = available > 0 ? std::min(cap, available) : cap;
    return std::max(0., limit - std::max(0., reserve_gib) * 1073741824.);
}

double
ResourceProfile::usable_vram_bytes(double reserve_gib, double frac_cap) const noexcept {
    return available_bytes(device_.vram_bytes, device_.available_bytes, reserve_gib, frac_cap);
}

double
ResourceProfile::spill_bandwidth(double unified_spill_bps) const noexcept {
    const double host = std::max(device_.host_bandwidth, 1.);
    return device_.unified_memory ? std::min(host, unified_spill_bps) : host;
}

double
ResourceProfile::peak_flops(std::string_view format, bool sparse) const {
    const auto match = rates_.find(format);
    const Rate& rate = match == rates_.end() ? fallback_ : match->second;
    return sparse ? rate.sparse : rate.dense;
}

double
ResourceProfile::storage_bytes(std::string_view format) const {
    const auto match = rates_.find(format);
    return match == rates_.end() ? fallback_.storage_bytes : match->second.storage_bytes;
}

double
ResourceProfile::sfu_flops(double fallback_ratio) const {
    const auto rate = device_.channels.find("F_sfu");
    return rate == device_.channels.end() ? peak_flops("fp32") * fallback_ratio : rate->second;
}

bool
ResourceProfile::supports(std::string_view feature) const {
    const auto it = device_.channels.find(std::string(feature));
    return it != device_.channels.end() && it->second != 0.;
}

double
ResourceProfile::sm_onchip_bytes() const noexcept {
    double l1_smem = 0.0;
    if (device_.unified_l1_smem_bytes > 0.0) {
        l1_smem = device_.unified_l1_smem_bytes;
    } else if (device_.vendor == "apple") {
        // Threadgroup memory + per-core L1 data cache (16 KiB conservative floor).
        l1_smem = std::max(device_.shared_bytes, device_.sm_sram_bytes) + 16.0 * 1024.0;
    } else {
        l1_smem = default_unified_l1_smem_bytes(
            device_.architecture, device_.shared_bytes, device_.sm_sram_bytes
        );
    }
    return l1_smem + std::max(0.0, device_.register_file_bytes)
           + std::max(0.0, device_.tensor_memory_bytes);
}

MemoryHierarchy
ResourceProfile::memory_hierarchy(
    bool include_host_spill,
    double unified_spill_bps,
    double usable_fraction
) const {
    if (!device_.memory_tiers.empty()) {
        MemoryHierarchy custom{device_.memory_tiers};
        if (!include_host_spill && !custom.tiers.empty()
            && custom.tiers.back().tier_class == TierClass::HostInterconnect) {
            custom.tiers.pop_back();
        }
        return custom;
    }
    const double usable_mem = usable_vram_bytes(0.0, usable_fraction);
    const double mem_cap = usable_mem > 0.0 ? usable_mem : device_.vram_bytes;
    const auto p_sm = static_cast<std::size_t>(std::max(1.0, std::round(device_.sms)));

    if (device_.vendor == "cpu") {
        const bool is_xeon = device_.architecture.find("amx") != std::string::npos;
        const bool is_epyc = !is_xeon && p_sm >= 8;
        const std::size_t num_ccx = is_epyc ? std::max<std::size_t>(1, p_sm / 8) : 1;
        const double l1d_bytes = (is_xeon ? 48.0 : 32.0) * 1024.0;
        const double l2_bytes =
            std::max(device_.shared_bytes, (is_xeon ? 2048.0 : 1024.0) * 1024.0);
        const double l3_per_ccx =
            device_.cache_capacity > 0.0
                ? device_.cache_capacity / static_cast<double>(num_ccx)
                : 0.0;
        const double reg_bytes =
            device_.register_file_bytes > 0.0 ? device_.register_file_bytes : 16.0 * 1024.0;
        return MemoryHierarchy::from_cpu_cache(
            p_sm,
            reg_bytes,
            l1d_bytes,
            static_cast<double>(p_sm) * 128e9,
            l2_bytes,
            static_cast<double>(p_sm) * 64e9,
            l3_per_ccx,
            device_.cache_bandwidth,
            num_ccx,
            mem_cap,
            device_.bandwidth,
            false,
            false,
            true,
            std::max(0.0, device_.q_half_bytes)
        );
    }

    const double spill_bw =
        include_host_spill && device_.host_bandwidth > 0.0
            ? spill_bandwidth(unified_spill_bps)
            : 0.0;
    const bool is_apple = device_.vendor == "apple";
    const bool is_huawei = device_.vendor == "huawei";
    const bool is_tpu = device_.vendor == "google";
    const bool is_habana = device_.vendor == "habana";
    const double l2_lat = is_apple    ? 45e-9
                          : is_tpu    ? 50e-9
                          : is_habana ? 65e-9
                          : is_huawei ? 70e-9
                                      : 120e-9;
    const double mem_lat = is_apple    ? 160e-9
                           : is_tpu    ? 220e-9
                           : is_huawei ? 260e-9
                           : is_habana ? 270e-9
                                       : 300e-9;
    MemoryHierarchy h = MemoryHierarchy::from_legacy_gpu(
        sm_onchip_bytes(),
        device_.cache_capacity,
        device_.cache_bandwidth,
        mem_cap,
        device_.bandwidth,
        p_sm,
        is_apple ? 1.0 : std::max(1.0, device_.cluster_size),
        spill_bw,
        l2_lat,
        mem_lat,
        std::max(0.0, device_.q_half_bytes),
        include_host_spill
    );
    for (auto& tier : h.tiers) {
        if (tier.tier_class == TierClass::OnChipLocal) {
            if (is_apple)
                tier.level_name = "core_onchip";
            else if (is_huawei)
                tier.level_name = "aicore_ub_l1";
            else if (is_tpu)
                tier.level_name = "vmem";
            else if (is_habana)
                tier.level_name = "tpc_local";
        } else if (tier.tier_class == TierClass::SharedCache) {
            if (is_apple)
                tier.level_name = "l2_slc";
            else if (is_tpu || is_habana)
                tier.level_name = "shared_sram";
        } else if (tier.tier_class == TierClass::MainMemory) {
            if (is_apple)
                tier.level_name = "unified_ram";
        } else if (tier.tier_class == TierClass::HostInterconnect) {
            if (is_apple)
                tier.level_name = "nvme_swap";
        }
    }
    return h;
}
} // namespace proofline::resources
