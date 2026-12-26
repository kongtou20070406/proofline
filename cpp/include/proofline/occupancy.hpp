#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace proofline::occupancy {
using Count = std::int64_t;

// All capacities are physical units (bytes and 32-bit words); the caller
// resolves architecture, carveout and allocation policy before evaluation.
struct Limits {
    Count warp_size;
    Count max_warps;
    Count max_ctas;
    Count max_threads;
    Count max_registers_per_thread;
    Count max_registers_per_cta;
    Count register_words;
    Count partitions;
    Count register_quantum;
    Count smem_quantum;
    Count smem_reservation;
    double smem_per_cta;
    double smem_per_sm;
    bool supported;

    bool operator==(const Limits&) const = default;
};

struct Request {
    Count registers;
    Count threads;
    double smem_bytes;
};

struct Result {
    Count warps_per_cta{};
    Count allocated_smem{};
    Count allocated_registers_per_warp{};
    Count quantized_regs{};
    Count max_by_warps{};
    Count max_by_registers{};
    Count max_by_smem{};
    Count resident_ctas{};
    Count active_warps{};
    Count next_reg_cliff{}; // zero iff reducing register use alone cannot improve residency
    double occupancy_pct{};
    bool threads_exceeded{};
    bool registers_exceeded{};
    bool smem_exceeded{};
    bool infeasible{};
};

[[nodiscard]] Count allocated_registers(Count per_thread, Count warp_size, Count quantum);
[[nodiscard]] Result evaluate(const Limits& limits, const Request& request);

using Limiters = std::array<std::string_view, 4>;
[[nodiscard]] Limiters limiters(const Limits& limits, const Result& result) noexcept;

[[nodiscard]] inline std::string_view
primary_limiter(const Limits& limits, const Result& result) noexcept {
    return limiters(limits, result)[0];
}

struct Inflight {
    double rate;
    double required;
    double ratio;
    bool sufficient;
};

[[nodiscard]] Inflight
inflight(double bytes, double bandwidth, double latency_seconds, Count active_sms);
} // namespace proofline::occupancy
