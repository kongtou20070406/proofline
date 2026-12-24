#include "proofline/inference.hpp"
#include "proofline/inference_memory.hpp"
#include "proofline/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace proofline::inference {
namespace {

void
check_request(
    const Machine& device,
    Coefficients costs,
    Count prompt,
    Count generated,
    Count batch
) {
    if (!(device.tensor_rate > 0
          && device.scalar_rate > 0
          && device.bandwidth > 0
          && device.launch_seconds >= 0)) {
        throw std::invalid_argument(
            "inference requires positive compute/bandwidth rates and nonnegative launch time"
        );
    }
    if (!prompt || !batch || !costs.compressed_stride || !costs.unpack_rows) {
        throw std::invalid_argument(
            "inference requires positive prompt, batch, compressed stride and unpack rows"
        );
    }
    if (generated > std::numeric_limits<Count>::max() - prompt) {
        throw std::overflow_error("prompt + generated context exceeds the position range");
    }
}

Limiter
bottleneck(double compute, double memory, double serial) {
    if (compute >= memory && compute >= serial) {
        return Limiter::Compute;
    }
    return memory >= serial ? Limiter::Memory : Limiter::Serial;
}

struct Decode {
    Positions positions;
    Demand fixed;
    double tensor_per_pair, scalar_per_pair, kv_unit;
    Count prompt;
    bool include_write;

    [[nodiscard]] Demand
    step(Count index, double& kv_bytes) const {
        const Count previous = prompt + index;
        const double pairs = positions.weighted(positions.attention(previous + 1));
        kv_bytes = kv_unit * positions.weighted(positions.reads(previous + include_write));
        return {
            fixed.tensor_flops + tensor_per_pair * pairs,
            fixed.scalar_flops + scalar_per_pair * pairs,
            fixed.traffic_bytes + kv_bytes,
            fixed.stages
        };
    }
};

struct Trajectory {
    double seconds{}, compute{}, memory{}, serial{}, first{}, last{}, work{}, traffic{}, kv_read{};
};

// Within a fixed attention/window regime each resource cost is affine in
// token index. If the same resource wins at both ends, it wins throughout:
// the difference to every competitor is affine too. Bisect only at changes.
struct Endpoint {
    double seconds, compute, memory, work, traffic, kv_read;
    Limiter limiter;
    bool tensor_bound;
};

struct Integral {
    const Decode& decode;
    const Machine& device;
    Count stride, last_index;
    double serial;
    Trajectory total{};

    [[nodiscard]] Endpoint
    sample(Count index) const {
        double kv_bytes{};
        const Demand step = decode.step(index, kv_bytes);
        const double tensor = step.tensor_flops / device.tensor_rate;
        const double scalar = step.scalar_flops / device.scalar_rate;
        const double compute = std::max(tensor, scalar);
        const double memory = step.traffic_bytes / device.bandwidth;
        return {
            std::max({compute, memory, serial}),
            compute,
            memory,
            step.tensor_flops + step.scalar_flops,
            step.traffic_bytes,
            kv_bytes,
            bottleneck(compute, memory, serial),
            tensor >= scalar
        };
    }

    [[nodiscard]] bool
    affine(Count lo, Count hi) const {
        const Positions& pos = decode.positions;
        const Count a = decode.prompt + lo;
        const Count b = decode.prompt + hi;
        if (pos.sparse_budget) {
            if (a < pos.sparse_budget && b >= pos.sparse_budget) {
                return false;
            }
            // In one residue class, floor((n + k*stride)/stride) advances by k.
            // For short runs split instead when the compression bucket changes.
            if (stride != pos.stride
                && (a + decode.include_write) / pos.stride
                       != (b + decode.include_write) / pos.stride) {
                return false;
            }
        }
        if (!pos.sliding) {
            return true;
        }
        const auto crosses = [&pos](double start, double end) -> bool {
            return start < pos.window && end > pos.window;
        };
        return !crosses(pos.attention(a + 1), pos.attention(b + 1))
               && !crosses(
                   pos.reads(a + decode.include_write),
                   pos.reads(b + decode.include_write)
               );
    }

    void
    accumulate(Count lo, Count length) {
        const Count hi = lo + (length - 1) * stride;
        const Endpoint a = sample(lo);
        const Endpoint b = length > 1 ? sample(hi) : a;
        if (length > 2
            && (a.limiter != b.limiter || a.tensor_bound != b.tensor_bound || !affine(lo, hi))) {
            const Count left = length / 2;
            accumulate(lo, left);
            accumulate(lo + left * stride, length - left);
            return;
        }
        if (!lo) {
            total.first = a.seconds;
        }
        if (hi == last_index) {
            total.last = b.seconds;
        }
        const double pairs = static_cast<double>(length) / 2;
        total.seconds += pairs * (a.seconds + b.seconds);
        total.compute += pairs * (a.compute + b.compute);
        total.memory += pairs * (a.memory + b.memory);
        total.work += pairs * (a.work + b.work);
        total.traffic += pairs * (a.traffic + b.traffic);
        total.kv_read += pairs * (a.kv_read + b.kv_read);
    }
};

Trajectory
integrate(const Decode& decode, const Machine& device, Count generated) {
    if (!generated) {
        return {};
    }
    const Positions& pos = decode.positions;
    const Count stride = pos.sparse_budget && pos.stride <= generated / pos.stride ? pos.stride : 1;
    const double serial = decode.fixed.stages * device.launch_seconds;
    Integral integral{decode, device, stride, generated - 1, serial};
    for (Count i = 0; i < stride; ++i) {
        integral.accumulate(i, 1 + (generated - i - 1) / stride);
    }
    integral.total.serial = serial * generated;
    return integral.total;
}

struct ReplicaWork {
    const Plan& plan;
    const Mixer& mixer;
    const Embedding& embedding;
    const double batch, attention_layers, head, head_delta, state, lookup, kv_unit;
    const Positions positions;
    const Layer decode_layer;
    const double step_weights;

    ReplicaWork(const Plan& source, Count size)
        : plan(source),
          mixer(plan.architecture.mixer),
          embedding(plan.architecture.embedding),
          batch(static_cast<double>(size)),
          attention_layers(mixer.global_layers + mixer.sliding_layers),
          head(embedding.vocabulary * mixer.width),
          head_delta(head * (plan.precision.head_bytes - plan.precision.weight_bytes)),
          state(batch * mixer.state_elements * (mixer.layers - attention_layers)),
          lookup(embedding.lookup_rows * mixer.width * plan.precision.activation_bytes),
          kv_unit(batch * mixer.kv_elements * plan.precision.kv_bytes),
          positions{
              static_cast<double>(mixer.global_layers),
              static_cast<double>(mixer.sliding_layers),
              mixer.window,
              mixer.sparse_budget,
              plan.costs.compressed_stride
          },
          decode_layer(layer(plan.architecture, batch, plan.request.routing)),
          step_weights(weights(decode_layer)) {
        check_request(plan.device, plan.costs, plan.request.prompt, plan.request.generated, size);
        if (plan.request.cached > plan.request.prompt) {
            throw std::invalid_argument("cached tokens exceed the prompt length");
        }
    }

    [[nodiscard]] double
    stages() const {
        return 2.0 * mixer.layers + 1;
    }

    [[nodiscard]] double
    state_bytes() const {
        return state * plan.costs.state_bytes;
    }

    [[nodiscard]] double
    weights(const Layer& usage) const {
        return (mixer.layers * usage.read_params + head) * plan.precision.weight_bytes + head_delta;
    }

    [[nodiscard]] double
    input_bytes(double tokens) const {
        return std::min(head, tokens * mixer.width) * plan.precision.activation_bytes
               + lookup * tokens;
    }

    [[nodiscard]] double
    element_work(double active_width) const {
        return batch
                   * (stages() * plan.costs.norm_flops * mixer.width
                      + attention_layers
                            * plan.costs.rotary_flops
                            * (mixer.query_heads + mixer.kv_heads)
                            * mixer.key_width
                      + mixer.layers * plan.costs.activation_flops * active_width)
               + state * plan.costs.scan_flops;
    }

    [[nodiscard]] Decode
    decode() const {
        const double work = 2 * batch * (mixer.layers * decode_layer.compute_params + head);
        const double traffic = step_weights
                               + input_bytes(batch)
                               + 2 * state_bytes()
                               + kv_unit * attention_layers
                               + batch * embedding.vocabulary * plan.precision.activation_bytes;
        return {
            positions,
            {work, element_work(decode_layer.active_width), traffic, stages()},
            2 * batch * mixer.query_heads * mixer.decode_width,
            plan.costs.softmax_flops * batch * mixer.query_heads,
            kv_unit,
            plan.request.prompt,
            false
        };
    }

    // Unpack cost is charged only on the tensor path where it is exposed.
    // At least the touched expert weights must be unpacked even for a sparse batch.
    [[nodiscard]] double
    unpack(const Layer& usage, double tokens, double logits) const {
        if (plan.precision.unpack_cost == 0) {
            return 0;
        }
        const double tile = static_cast<double>(plan.costs.unpack_rows);
        const double units =
            mixer.layers
                * std::max(usage.read_params, usage.compute_params * std::ceil(tokens / tile))
            + (plan.precision.unpack_head ? head * std::ceil(logits / tile) : 0);
        return units * (2 * tile) * plan.precision.unpack_cost / plan.device.tensor_rate;
    }

    void
    prefill(Estimate& result) const {
        const Request& r = plan.request;
        const double length = static_cast<double>(std::max<Count>(1, r.prompt - r.cached));
        const double tokens = batch * length;
        const double logits = embedding.full_logits ? tokens : batch;
        const Layer usage = layer(plan.architecture, tokens, r.routing);
        const double pairs =
            tokens * mixer.query_heads * positions.weighted(positions.attention(r.prompt));
        const double tensor = 2 * (tokens * mixer.layers * usage.compute_params + logits * head)
                              + batch * r.images * embedding.vision_work
                              + pairs * (mixer.key_width + mixer.value_width);
        const double scalar =
            pairs * (plan.costs.softmax_flops / 2) + length * element_work(usage.active_width);
        const double kv_write = kv_unit * attention_layers * length + state_bytes();
        const double traffic =
            weights(usage)
            + (r.images ? embedding.vision_params * plan.precision.weight_bytes : 0)
            + input_bytes(tokens)
            + kv_write
            + kv_unit * positions.weighted(r.cached)
            + logits * embedding.vocabulary * plan.precision.activation_bytes;
        const Machine& device = plan.device;
        const roofline::Bound floor = roofline::evaluate(
            tensor,
            traffic,
            stages(),
            device.tensor_rate,
            device.bandwidth,
            device.launch_seconds
        );
        const double scalar_time = scalar / device.scalar_rate;
        const double compute = std::max(floor.compute + unpack(usage, tokens, logits), scalar_time);
        result.prefill_floor = std::max(floor.seconds, scalar_time);
        result.prefill_time = std::max({compute, floor.memory, floor.serial});
        result.prefill_limiter = bottleneck(compute, floor.memory, floor.serial);
        result.prefill_flops = tensor + scalar;
        result.prefill_bytes = traffic;
        result.kv_write = kv_write + kv_unit * attention_layers * r.generated;
        result.stored_params = mixer.layers * usage.stored_params
                               + (embedding.tied ? head : 2 * head)
                               + embedding.vision_params;
        const double vocab_delta =
            plan.precision.embed_bytes > 0.
                ? (embedding.tied
                       ? head
                             * (std::max(plan.precision.head_bytes, plan.precision.embed_bytes)
                                - plan.precision.weight_bytes)
                       : head_delta
                             + head * (plan.precision.embed_bytes - plan.precision.weight_bytes))
                : head_delta;
        result.weights_bytes = result.stored_params * plan.precision.weight_bytes + vocab_delta;
    }
};
} // namespace

Architecture::Architecture(Mixer m, FeedForward f, Embedding e)
    : mixer(m),
      ff(f),
      embedding(e) {
    if (m.layers == 0
        || m.global_layers > m.layers
        || m.sliding_layers > m.layers - m.global_layers
        || f.moe_layers > m.layers
        || f.selected > f.experts
        || (f.moe_layers && !f.selected)) {
        throw std::invalid_argument("inconsistent attention layer or expert counts");
    }
    mixer_params = m.attention_params;
    if (m.attention_period > 1 && m.state_width > 0) {
        const double projections = 4 * m.width * m.state_width;
        mixer_params = std::nearbyint(
            (m.attention_params + (m.attention_period - 1) * projections) / m.attention_period
        );
    }
    const double matrix_width = f.matrices * m.width;
    dense_mlp_params = matrix_width * f.dense_width;
    shared_moe_params = m.width * f.experts + f.shared * matrix_width * f.shared_width;
    routed_moe_params = f.experts * matrix_width * f.expert_width;
}

Layer
layer(const Architecture& model, double tokens, Routing routing) {
    const FeedForward& ff = model.ff;
    const double dense = model.mixer_params + model.dense_mlp_params;
    if (!ff.moe_layers) {
        return {dense, dense, dense, ff.dense_width};
    }
    const double k = static_cast<double>(ff.selected);
    const double e = static_cast<double>(ff.experts);
    double touched = std::min(e, k * tokens);
    if (routing == Routing::Collapsed) {
        touched = k;
    } else if (routing == Routing::Independent) {
        touched = e * fraction_read(k / e, tokens);
    }
    const double base = model.mixer_params + model.shared_moe_params;
    const double one_expert = model.routed_moe_params / e;
    const double active_width = k * ff.expert_width + ff.shared * ff.shared_width;
    const double layers = static_cast<double>(model.mixer.layers);
    const auto mix = [layers, &ff](double expert, double nonexpert) -> double {
        return ff.moe_layers == layers
                   ? expert
                   : (ff.moe_layers * expert + (layers - ff.moe_layers) * nonexpert) / layers;
    };
    return {
        std::nearbyint(mix(base + k * one_expert, dense)),
        mix(base + touched * one_expert, dense),
        std::nearbyint(mix(base + model.routed_moe_params, dense)),
        std::nearbyint(mix(active_width, ff.dense_width))
    };
}

Estimate
Plan::evaluate(Count batch) const {
    const ReplicaWork work{*this, batch};
    Estimate result{};
    work.prefill(result);
    const Trajectory totals = integrate(work.decode(), device, request.generated);
    result.decode_time = totals.seconds;
    result.first_time = totals.first;
    result.last_time = totals.last;
    result.decode_flops = totals.work;
    result.decode_bytes = totals.traffic;
    result.kv_read = totals.kv_read;
    result.decode_limiter = request.generated
                                ? bottleneck(totals.compute, totals.memory, totals.serial)
                                : Limiter::None;
    result.kv_retained = work.kv_unit * work.positions.weighted(request.prompt + request.generated);
    result.state_bytes = work.state_bytes();
    result.active_params = work.mixer.layers * work.decode_layer.compute_params + work.head;
    result.step_weights_bytes = work.step_weights;
    const double crossover =
        work.step_weights / std::max(work.kv_unit * work.attention_layers, 1e-12);
    if (!work.mixer.sliding_layers || crossover <= work.mixer.window) {
        result.kv_equals_weights = crossover;
    } else if (work.mixer.global_layers && work.kv_unit > 0) {
        result.kv_equals_weights =
            (work.step_weights / work.kv_unit - work.positions.sliding * work.mixer.window)
            / work.positions.global;
    }
    return result;
}

std::vector<Demand>
Plan::decode_steps(Count batch) const {
    const Decode decode = ReplicaWork{*this, batch}.decode();
    std::vector<Demand> steps;
    steps.reserve(request.generated);
    for (Count i = 0; i < request.generated; ++i) {
        double kv_bytes{};
        steps.push_back(decode.step(i, kv_bytes));
    }
    return steps;
}

std::vector<BatchPoint>
Plan::sweep(Replica replica, std::span<const Count> batches) const {
    const auto prefill_ms = [&](Count batch) -> double {
        Estimate estimate{};
        ReplicaWork{*this, batch}.prefill(estimate);
        const double transfer = replica.seconds_per_token * replica.prefill_tokens * batch;
        return estimate.prefill_time * 1e3 + (replica.latency_seconds + transfer) * 1e3;
    };
    std::vector<BatchPoint> points;
    points.reserve(batches.size());
    if (!request.generated) {
        // A prompt-only batch processes all requests together. There is no
        // decode step to amortize the prompt or collective latency over.
        for (const Count batch : batches) {
            points.push_back({batch, prefill_ms(batch), 0, 0, 0});
        }
        return points;
    }
    const double ttft = prefill_ms(1);
    const double steps = static_cast<double>(request.generated);
    for (const Count batch : batches) {
        const Decode decode = ReplicaWork{*this, batch}.decode();
        const double computation =
            integrate(decode, device, request.generated).seconds * 1e3 / steps;
        const double pure =
            computation + (replica.latency_seconds + replica.seconds_per_token * batch) * 1e3;
        const double tpot = pure + (batch > 1 ? replica.prefill_fraction * ttft / steps : 0);
        const double throughput =
            tpot > 0 ? batch * 1e3 / std::max(tpot, 1e-6) * replica.replicas : 0;
        points.push_back({batch, ttft, pure, tpot, throughput});
    }
    return points;
}

PackedResult
evaluate_packed(
    PackedModel m,
    Machine device,
    Coefficients costs,
    Count prompt,
    Count generated,
    Count batch,
    Count speculative_tokens
) {
    check_request(device, costs, prompt, generated, batch);
    const double b = static_cast<double>(batch);
    const Positions positions{1, 0, 0, m.sparse_budget, costs.compressed_stride};
    const auto weights = [&m](double tokens) -> double {
        return m.always_bytes + m.expert_bytes * fraction_read(m.selected_fraction, tokens);
    };
    const double state = b * m.state_elements * costs.state_bytes;
    const double pre_work = b
                            * prompt
                            * (2 * m.active_params
                               + positions.attention(prompt) * m.attention_elements
                               + m.state_elements * costs.scan_flops);
    const double pre_traffic = weights(b * prompt) + m.kv_bytes * prompt + state;
    const double pre_time = roofline::evaluate(
                                pre_work,
                                pre_traffic,
                                m.stages,
                                device.tensor_rate,
                                device.bandwidth,
                                device.launch_seconds
    )
                                .seconds;
    const Decode decode{
        positions,
        {2 * b * m.active_params, 0, weights(b) + 2 * state, m.stages},
        2 * b * m.attention_elements,
        0,
        m.kv_bytes,
        prompt,
        true
    };
    const double decode_time = integrate(decode, device, generated).seconds;
    double verify_time = 0;
    if (generated && speculative_tokens) {
        const double verify_batch = b * (1.0 + speculative_tokens);
        const Count midpoint = prompt + generated / 2;
        const double length =
            positions.attention(static_cast<double>(midpoint) + 1.0 + speculative_tokens);
        const double cache = length + (m.sparse_budget ? midpoint / costs.compressed_stride : 0);
        const double traffic = weights(verify_batch) + 2 * state + m.kv_bytes * cache;
        const double work = 2 * verify_batch * (m.active_params + m.attention_elements * length);
        verify_time = roofline::evaluate(
                          work,
                          traffic,
                          m.stages,
                          device.tensor_rate,
                          device.bandwidth,
                          device.launch_seconds
        )
                          .seconds;
    }
    return {pre_work, pre_time, decode_time, verify_time};
}
} // namespace proofline::inference
