#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace proofline::inference {
using Count = std::uint64_t;

enum class Routing { Balanced, Collapsed, Independent };
enum class Limiter { Compute, Memory, Serial, None };

// Size products use floating point throughout: a multi-request fleet can easily
// exceed 64-bit total work even when every individual descriptor fits in 32 bits.
struct Mixer {
    Count layers, global_layers, sliding_layers, window, sparse_budget;
    double width, query_heads, kv_heads, key_width, value_width, decode_width;
    double kv_elements, attention_params, attention_period, state_width, state_elements;
};

struct FeedForward {
    double matrices, dense_width, expert_width, shared_width;
    Count moe_layers, experts, selected, shared;
};

struct Embedding {
    double vocabulary, vision_params, vision_work, lookup_rows;
    bool tied, full_logits;
};

struct Architecture {
    Mixer mixer;
    FeedForward ff;
    Embedding embedding;
    double mixer_params, dense_mlp_params, shared_moe_params, routed_moe_params;
    explicit Architecture(Mixer mixer, FeedForward ff, Embedding embedding);
};

struct Machine {
    double tensor_rate, scalar_rate, bandwidth, launch_seconds;
};

struct Precision {
    double weight_bytes, activation_bytes, kv_bytes, head_bytes;
    double unpack_cost;
    bool unpack_head;
    double embed_bytes{};
};

struct Coefficients {
    double activation_flops, norm_flops, rotary_flops, softmax_flops, scan_flops, state_bytes;
    Count compressed_stride, unpack_rows;
};

struct Request {
    Count prompt, generated, cached, images;
    Routing routing;
};

struct Layer {
    double compute_params, read_params, stored_params, active_width;
};

struct Demand {
    double tensor_flops, scalar_flops, traffic_bytes, stages;
};

struct Estimate {
    double prefill_floor, prefill_time, prefill_flops, prefill_bytes;
    double decode_time, first_time, last_time, decode_flops, decode_bytes;
    double kv_read, kv_write, kv_retained, state_bytes;
    double active_params, stored_params, weights_bytes, step_weights_bytes;
    std::optional<double> kv_equals_weights;
    Limiter prefill_limiter, decode_limiter;
};

// A batch grid is chosen by the caller. The kernel evaluates it in one pass,
// returning raw values before any rounding, ranking or service-level policy.
struct Replica {
    double latency_seconds, seconds_per_token, prefill_fraction;
    Count replicas, prefill_tokens;
};

struct BatchPoint {
    Count batch;
    double ttft_ms, pure_tpot_ms, tpot_ms, throughput;
};

struct Plan {
    Architecture architecture;
    Machine device;
    Precision precision;
    Coefficients costs;
    Request request;

    [[nodiscard]] Estimate evaluate(Count batch) const;
    [[nodiscard]] std::vector<Demand> decode_steps(Count batch) const;
    [[nodiscard]] std::vector<BatchPoint>
    sweep(Replica replica, std::span<const Count> batches) const;
};

[[nodiscard]] Layer layer(const Architecture& model, double tokens, Routing routing);

// For measured packed weights (e.g. GGUF), the frontend already knows the
// exact payload sizes, so these replace the analytical model's layer equations.
struct PackedModel {
    double always_bytes, expert_bytes, selected_fraction, active_params;
    double attention_elements, state_elements, kv_bytes, stages;
    Count sparse_budget;
};

struct PackedResult {
    double prefill_flops, prefill_seconds, decode_seconds, verify_seconds;
};

[[nodiscard]] PackedResult evaluate_packed(
    PackedModel model,
    Machine device,
    Coefficients costs,
    Count prompt,
    Count generated,
    Count batch,
    Count speculative_tokens
);
} // namespace proofline::inference
