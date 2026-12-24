#include "proofline/planning/encoding.hpp"

#include <algorithm>
#include <stdexcept>

namespace proofline::planning::deployment {
double
Encoding::weight_bytes(double dense_bytes) const noexcept {
    const double payload =
        sparse && sparse_capable ? 0.5 * dense_bytes + sparse_metadata_bytes : dense_bytes;
    return payload + (group_size ? group_metadata_bytes / group_size : 0.);
}

std::string
Encoding::effective_cache(bool bf16) const {
    return (!explicit_cache && !bf16 && cache_format == "bf16") ? "fp16" : cache_format;
}

bool
Encoding::software(const resources::ResourceProfile& profile) const {
    return !capability.empty() && !profile.supports(capability);
}

double
Encoding::tensor_rate(const resources::ResourceProfile& profile) const {
    if (software(profile) || weight_only) {
        return profile.peak_flops(profile.supports("supports_bf16") ? "bf16" : "fp16", sparse);
    }
    return profile.peak_flops(format, sparse);
}

Offer
Encoding::offer(
    const resources::ResourceProfile& profile,
    Count devices,
    double hourly_usd,
    double reserve_gib
) const {
    const auto& device = profile.device();
    const double weight = weight_bytes(profile.storage_bytes(format));
    const auto cache = effective_cache(profile.supports("supports_bf16"));
    const double link =
        device.interconnect_bandwidth > 0 ? device.interconnect_bandwidth : device.host_bandwidth;
    return {
        {tensor_rate(profile),
         profile.peak_flops("fp32"),
         profile.bandwidth(),
         profile.graph_seconds()},
        {weight,
         activation_bytes,
         profile.storage_bytes(cache),
         head_format.empty() ? weight : profile.storage_bytes(head_format),
         software(profile) ? unpack_cost : 0.,
         head_format.empty(),
         embed_format.empty() ? 0. : profile.storage_bytes(embed_format)},
        devices,
        profile.usable_vram_bytes(reserve_gib),
        link / 1e9,
        hourly_usd
    };
}

std::vector<Generation>
compare_encodings(
    const inference::Architecture& model,
    const inference::Coefficients& costs,
    const inference::Request& request,
    Count batch,
    std::span<const Offer> offers,
    std::size_t baseline
) {
    if (offers.empty())
        return {};
    if (baseline >= offers.size())
        throw std::invalid_argument("baseline must identify a generation offer");
    std::vector<Generation> rows;
    rows.reserve(offers.size());
    for (const Offer& offer : offers) {
        const inference::Plan plan{model, offer.machine, offer.precision, costs, request};
        const inference::Estimate estimate = plan.evaluate(batch);
        const double bytes = estimate.weights_bytes + estimate.kv_retained + estimate.state_bytes;
        rows.push_back({estimate, bytes <= offer.usable_bytes, 1, 1});
    }
    const auto duration = [](double seconds) { return std::max(seconds * 1e3, 1e-12); };
    const inference::Estimate& ref = rows[baseline].estimate;
    for (Generation& row : rows) {
        row.end_to_end_speedup = duration(ref.prefill_time + ref.decode_time)
                                 / duration(row.estimate.prefill_time + row.estimate.decode_time);
        if (request.generated) {
            row.decode_speedup = duration(ref.decode_time) / duration(row.estimate.decode_time);
        }
    }
    return rows;
}
} // namespace proofline::planning::deployment
