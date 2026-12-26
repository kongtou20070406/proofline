#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace proofline::resources {

enum class TierClass : std::uint8_t {
    OnChipLocal,      // GPU SM (L1+SMEM+RF+TMEM), CPU L1d / RF, Apple Core (TG+RF+L1)
    SharedCache,      // GPU L2, CPU L2 / L3 (per-CCX), Apple L2/SLC
    MainMemory,       // GPU HBM/GDDR, CPU DRAM, Apple Unified RAM
    HostInterconnect  // PCIe / CXL / NVLink-C2C / NVMe swap
};

enum class CacheRegime : std::uint8_t { Cold, Warm };

// Unified physical storage tier shared by L1 formal lower bounds and L2 calibrated cost models.
// Tiers are ordered strictly innermost (index 0, closest to compute datapaths) to outermost.
struct MemoryTier {
    std::string level_name;
    TierClass tier_class{TierClass::MainMemory};
    double capacity_per_domain_bytes{}; // C_l per domain (0 or inf => unbounded backing store)
    double bandwidth_bps{};             // B_l aggregate port BW crossing into/out of tier l from < l
    std::size_t num_domains{1};         // P_l (N_SM, N_core, N_CCX, or 1)
    bool inclusive_with_inner{false};   // false => conservative sum M_{<=l} = C_l + r*M_{<=l-1}
    double peer_group_size{1.0};        // G_peer (GPU cluster_max_sms, coherent CPU N_CCX, else 1)
    bool persists_across_launches{true};// false for GPU SMEM/RF/TMEM & CPU RF across kernel launches
    bool non_inclusive_storage{false};  // true for RF/SMEM/TMEM never duplicated in inclusive outer caches
    double latency_s{};                 // L2 latency span tau_{lat,l} [s]
    double q_half_bytes{};              // L2 Hockney cold saturation knee Q_{l,1/2} [bytes]
    std::size_t sub_ports_per_domain{1};// L2 active-domain bandwidth scaling ports per domain

    bool operator==(const MemoryTier&) const = default;
};

// Resolved physical interface l >= 1: crossing into tiers[l] from tiers < l.
struct ResolvedInterface {
    std::size_t tier_index{};
    std::string level_name;
    TierClass tier_class{TierClass::MainMemory};
    double bandwidth_bps{};
    double capacity_below_domain{};    // M_{<l}^{domain} = G_peer * M_{<=l-1}
    double effective_domains{};        // P_l^{eff} = ceil(P_{l-1} / G_peer)
    double capacity_below_aggregate{}; // M_{<l}^{agg} = P_{l-1} * M_{<=l-1}
    double domain_capacity_bytes{};    // tiers[l].capacity_per_domain_bytes
    bool persists_below{true};         // tiers[l-1].persists_across_launches
    double latency_s{};
    double q_half_bytes{};
    std::size_t sub_ports_per_domain{1};
};

// Conservative default unified L1+SMEM capacity per SM [bytes] when a preset only records opt-in SMEM.
[[nodiscard]] inline double
default_unified_l1_smem_bytes(std::string_view arch, double shared_bytes, double sm_sram_bytes) noexcept {
    constexpr double kib = 1024.0;
    double hardware_kb = 0.0;
    if (arch == "sm70")
        hardware_kb = 128.0;
    else if (arch == "sm75")
        hardware_kb = 96.0;
    else if (arch == "sm80" || arch == "sm82")
        hardware_kb = 192.0;
    else if (arch == "sm86" || arch == "sm87" || arch == "sm89" || arch == "sm120" || arch == "sm121")
        hardware_kb = 128.0;
    else if (arch == "sm90" || arch == "sm90a" || arch == "sm100" || arch == "sm100a" || arch == "sm103")
        hardware_kb = 256.0;
    return std::max({hardware_kb * kib, shared_bytes, sm_sram_bytes, 0.0});
}

struct MemoryHierarchy {
    std::vector<MemoryTier> tiers;

    bool operator==(const MemoryHierarchy&) const = default;

    [[nodiscard]] bool
    empty() const noexcept {
        return tiers.empty();
    }

    // Lemma 3.1: conservative sound maximum distinct bytes in a single domain across tiers 0..j.
    // Never undercounts non-inclusive register files / SMEM / TMEM or exclusive/NINE caches.
    [[nodiscard]] std::vector<double>
    cumulative_capacities() const {
        std::vector<double> m_le;
        m_le.reserve(tiers.size());
        double prev_m = 0.0;
        double prev_non_inc = 0.0;
        std::size_t prev_p = 1;
        for (std::size_t j = 0; j < tiers.size(); ++j) {
            const MemoryTier& t = tiers[j];
            const std::size_t p = std::max<std::size_t>(1, t.num_domains);
            const double c =
                (std::isfinite(t.capacity_per_domain_bytes) && t.capacity_per_domain_bytes > 0.0)
                    ? t.capacity_per_domain_bytes
                    : std::numeric_limits<double>::infinity();
            const bool is_non_inc =
                t.non_inclusive_storage || t.tier_class == TierClass::OnChipLocal;
            if (j == 0) {
                m_le.push_back(c);
                prev_m = c;
                prev_non_inc = is_non_inc ? c : 0.0;
                prev_p = p;
                continue;
            }
            const double fan_in = std::ceil(static_cast<double>(prev_p) / static_cast<double>(p));
            const double inner_m = fan_in * prev_m;
            const double inner_non_inc = fan_in * prev_non_inc;
            double cur_m = 0.0;
            if (!t.inclusive_with_inner) {
                cur_m = c + inner_m;
            } else {
                cur_m = std::max(c + inner_non_inc, inner_m);
            }
            m_le.push_back(cur_m);
            prev_m = cur_m;
            prev_non_inc = inner_non_inc + (is_non_inc ? c : 0.0);
            prev_p = p;
        }
        return m_le;
    }

    // Interfaces l = 1 .. K-1 (traffic crossing into tier l from inner tiers < l).
    [[nodiscard]] std::vector<ResolvedInterface>
    interfaces(bool allow_peer_bypass = true) const {
        std::vector<ResolvedInterface> out;
        if (tiers.size() < 2)
            return out;
        const std::vector<double> m_le = cumulative_capacities();
        out.reserve(tiers.size() - 1);
        for (std::size_t l = 1; l < tiers.size(); ++l) {
            const MemoryTier& inner = tiers[l - 1];
            const MemoryTier& outer = tiers[l];
            const double p_prev = static_cast<double>(std::max<std::size_t>(1, inner.num_domains));
            const double g_peer =
                allow_peer_bypass
                    ? std::min(p_prev, std::max(1.0, inner.peer_group_size))
                    : 1.0;
            const double p_eff = std::ceil(p_prev / g_peer);
            const double m_below_dom = g_peer * m_le[l - 1];
            const double m_below_agg = p_prev * m_le[l - 1];
            out.push_back(ResolvedInterface{
                .tier_index = l,
                .level_name = outer.level_name,
                .tier_class = outer.tier_class,
                .bandwidth_bps = outer.bandwidth_bps,
                .capacity_below_domain = m_below_dom,
                .effective_domains = p_eff,
                .capacity_below_aggregate = m_below_agg,
                .domain_capacity_bytes = outer.capacity_per_domain_bytes,
                .persists_below = inner.persists_across_launches,
                .latency_s = outer.latency_s,
                .q_half_bytes = outer.q_half_bytes,
                .sub_ports_per_domain = std::max<std::size_t>(1, outer.sub_ports_per_domain)
            });
        }
        return out;
    }

    [[nodiscard]] static MemoryHierarchy
    from_legacy_gpu(
        double on_chip_per_sm_bytes,
        double l2_bytes,
        double l2_bandwidth_bps,
        double hbm_bytes,
        double hbm_bandwidth_bps,
        std::size_t sms,
        double cluster_size = 1.0,
        double host_bandwidth_bps = 0.0,
        double l2_latency_s = 120e-9,
        double hbm_latency_s = 300e-9,
        double hbm_q_half_bytes = 0.0,
        bool include_host_spill = true
    ) {
        MemoryHierarchy h;
        const std::size_t p_sm = std::max<std::size_t>(1, sms);
        if (on_chip_per_sm_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "sm_onchip",
                .tier_class = TierClass::OnChipLocal,
                .capacity_per_domain_bytes = on_chip_per_sm_bytes,
                .bandwidth_bps = 0.0,
                .num_domains = p_sm,
                .inclusive_with_inner = false,
                .peer_group_size = std::max(1.0, cluster_size),
                .persists_across_launches = false,
                .non_inclusive_storage = true,
                .latency_s = 25e-9,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = 1
            });
        }
        if (l2_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "l2",
                .tier_class = TierClass::SharedCache,
                .capacity_per_domain_bytes = l2_bytes,
                .bandwidth_bps = l2_bandwidth_bps,
                .num_domains = 1,
                .inclusive_with_inner = false,
                .peer_group_size = 1.0,
                .persists_across_launches = true,
                .non_inclusive_storage = false,
                .latency_s = l2_latency_s,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = p_sm
            });
        }
        h.tiers.push_back(MemoryTier{
            .level_name = "hbm",
            .tier_class = TierClass::MainMemory,
            .capacity_per_domain_bytes = hbm_bytes > 0.0
                                             ? hbm_bytes
                                             : std::numeric_limits<double>::infinity(),
            .bandwidth_bps = hbm_bandwidth_bps,
            .num_domains = 1,
            .inclusive_with_inner = false,
            .peer_group_size = 1.0,
            .persists_across_launches = true,
            .non_inclusive_storage = false,
            .latency_s = hbm_latency_s,
            .q_half_bytes = hbm_q_half_bytes,
            .sub_ports_per_domain = 1
        });
        if (include_host_spill && host_bandwidth_bps > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "host",
                .tier_class = TierClass::HostInterconnect,
                .capacity_per_domain_bytes = std::numeric_limits<double>::infinity(),
                .bandwidth_bps = host_bandwidth_bps,
                .num_domains = 1,
                .inclusive_with_inner = false,
                .peer_group_size = 1.0,
                .persists_across_launches = true,
                .non_inclusive_storage = false,
                .latency_s = 1.5e-6,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = 1
            });
        }
        return h;
    }

    // Standard 3-level CPU cache hierarchy: RF -> L1d -> L2 -> L3 (per CCX/socket) -> DRAM.
    [[nodiscard]] static MemoryHierarchy
    from_cpu_cache(
        std::size_t cores,
        double regfile_per_core_bytes,
        double l1d_per_core_bytes,
        double l1d_agg_bw_bps,
        double l2_per_core_bytes,
        double l2_agg_bw_bps,
        double l3_per_ccx_bytes,
        double l3_agg_bw_bps,
        std::size_t num_ccx,
        double dram_bytes,
        double dram_bw_bps,
        bool l2_inclusive = false,
        bool l3_inclusive = false,
        bool coherent_l3_bypass = true,
        double dram_q_half_bytes = 0.0
    ) {
        MemoryHierarchy h;
        const std::size_t p_cores = std::max<std::size_t>(1, cores);
        const std::size_t p_ccx = std::max<std::size_t>(1, num_ccx);
        const std::size_t cores_per_ccx = std::max<std::size_t>(1, (p_cores + p_ccx - 1) / p_ccx);
        if (regfile_per_core_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "regfile",
                .tier_class = TierClass::OnChipLocal,
                .capacity_per_domain_bytes = regfile_per_core_bytes,
                .bandwidth_bps = 0.0,
                .num_domains = p_cores,
                .inclusive_with_inner = false,
                .peer_group_size = 1.0,
                .persists_across_launches = false,
                .non_inclusive_storage = true,
                .latency_s = 0.5e-9,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = 1
            });
        }
        if (l1d_per_core_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "l1d",
                .tier_class = TierClass::OnChipLocal,
                .capacity_per_domain_bytes = l1d_per_core_bytes,
                .bandwidth_bps = l1d_agg_bw_bps,
                .num_domains = p_cores,
                .inclusive_with_inner = false,
                .peer_group_size = 1.0,
                .persists_across_launches = true,
                .non_inclusive_storage = false,
                .latency_s = 1.2e-9,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = 1
            });
        }
        if (l2_per_core_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "l2",
                .tier_class = TierClass::SharedCache,
                .capacity_per_domain_bytes = l2_per_core_bytes,
                .bandwidth_bps = l2_agg_bw_bps,
                .num_domains = p_cores,
                .inclusive_with_inner = l2_inclusive,
                .peer_group_size = 1.0,
                .persists_across_launches = true,
                .non_inclusive_storage = false,
                .latency_s = 4.5e-9,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = 1
            });
        }
        if (l3_per_ccx_bytes > 0.0) {
            h.tiers.push_back(MemoryTier{
                .level_name = "l3",
                .tier_class = TierClass::SharedCache,
                .capacity_per_domain_bytes = l3_per_ccx_bytes,
                .bandwidth_bps = l3_agg_bw_bps,
                .num_domains = p_ccx,
                .inclusive_with_inner = l3_inclusive,
                .peer_group_size = coherent_l3_bypass ? static_cast<double>(p_ccx) : 1.0,
                .persists_across_launches = true,
                .non_inclusive_storage = false,
                .latency_s = 16.0e-9,
                .q_half_bytes = 0.0,
                .sub_ports_per_domain = cores_per_ccx
            });
        }
        h.tiers.push_back(MemoryTier{
            .level_name = "dram",
            .tier_class = TierClass::MainMemory,
            .capacity_per_domain_bytes = dram_bytes > 0.0
                                             ? dram_bytes
                                             : std::numeric_limits<double>::infinity(),
            .bandwidth_bps = dram_bw_bps,
            .num_domains = 1,
            .inclusive_with_inner = false,
            .peer_group_size = 1.0,
            .persists_across_launches = true,
            .non_inclusive_storage = false,
            .latency_s = 80.0e-9,
            .q_half_bytes = dram_q_half_bytes,
            .sub_ports_per_domain = 1
        });
        return h;
    }
};

} // namespace proofline::resources
