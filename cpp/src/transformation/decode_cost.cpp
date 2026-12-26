#include "decode_cost.hpp"

#include "decode_graph.hpp"
#include "demand_rows.hpp"
#include "invocation_price.hpp"
#include "machine_extent.hpp"
#include "machine_tiles.hpp"
#include "proofline/graph.hpp"
#include "proofline/semantics/projection.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ranges>
#include <unordered_set>

namespace proofline::transformation::deploy::decoding {
namespace {

using machine::Cost;
using semantics::Function;
using semantics::FunctionFacts;
using semantics::Term;
using Size = std::size_t;
constexpr Size unbounded = std::numeric_limits<Size>::max();

Size
window_size(const FunctionFacts& root, const std::string& window) {
    if (window.empty())
        return unbounded;
    const auto resolve = [&](std::string_view name) {
        return machine::extent(semantics::workload::substitute(name, root.bindings));
    };
    if (const Size direct = resolve(window))
        return direct;
    // A generation method can read self.config.limit even when the
    // constructor received its configuration as a differently named argument.
    for (Size i = window.rfind('.'); i != window.npos; i = window.rfind('.', i - 1)) {
        const auto it = root.bindings.find(window.substr(0, i));
        if (it != root.bindings.end())
            if (const Size bound = resolve(it->second + window.substr(i)))
                return bound;
        if (!i)
            break;
    }
    const auto dot = window.find('.');
    return dot == window.npos ? 0 : resolve(std::string_view(window).substr(dot + 1));
}

Size
visits(const Analysis& context, const Function& fn) {
    Size result = 0;
    for (const Invocation& edge : context.invocations(fn.symbol)) {
        if (!edge.exact || result > unbounded - edge.count)
            return 0;
        result += edge.count;
    }
    return result ? result : 1;
}

struct Geometry {
    Size batch, prompt, heads, groups, key, value, layers;
    // Shared projections still run once per visit. Grouping equal shapes
    // avoids a new GEMM tile search for every layer of a homogeneous stack.
    std::map<std::pair<Size, Size>, Size> projections;
    double peak_width{};

    void
    linear(Size input, Size output, Size count) {
        projections[{input, output}] += count;
        peak_width = std::max(peak_width, double(input) + output);
    }

    [[nodiscard]] double
    kv_bytes(Size length, const machine::Target& target) const {
        return double(batch) * groups * length * (double(key) + value) * target.element_bytes;
    }
};

Size
axis(const Term* term, Size index) {
    if (!term || !term->type.shape || index >= term->type.shape->size())
        return 0;
    return machine::extent((*term->type.shape)[index]);
}

// A rotation preserves its input geometry even when the helper returns an
// untyped tuple. Its correspondence was established by the shared matcher.
std::array<Size, 4>
shape_of(const Function& fn, const Lane& lane) {
    const Term* value = tail::get(fn, lane.raw);
    const Term* projected = tail::get(fn, lane.projection);
    std::array<Size, 4> shape{};
    for (Size i = 0; i < shape.size(); ++i) {
        shape[i] = axis(value, i);
        if (!shape[i])
            shape[i] = axis(projected, i);
    }
    return shape;
}

// A container, a functional call and a direct module may all expose the same
// projection. Charge those computational steps exactly once per invocation;
// their state reads carry the physical orientation of the weight.
bool
projections(const Analysis& analysis, const Function& attention, Geometry& geometry) {
    std::unordered_set<std::string_view> active{attention.symbol};
    for (const Invocation& edge : analysis.invocations(attention.symbol))
        if (edge.edge->caller != analysis.linked.roots.front())
            active.emplace(edge.edge->caller);
    for (const Function& fn : analysis.linked.program.functions | std::views::reverse) {
        if (!active.contains(fn.symbol))
            continue;
        const Size count = visits(analysis, fn);
        const auto* tensor = analysis.tensor_function(fn.symbol);
        if (!count || !tensor)
            return false;
        semantics::Definitions defs;
        for (const auto& block : tensor->compute_blocks()) {
            if (block.scope)
                continue;
            for (const auto& instruction : block.instructions) {
                const Term& term = instruction.term;
                defs.emplace(term.id, &term);
                if (term.op == "call_module" || term.op == "call" || term.op == "call_method")
                    active.emplace(term.target);
                // Gate branches coexist until their pointwise join.
                if (fn.symbol != attention.symbol && term.op == "mul")
                    geometry.peak_width = std::max(geometry.peak_width, 3. * axis(&term, 2));
                const auto map = semantics::projection(term, tensor->computation, defs);
                if (!map)
                    continue;
                const auto source = defs.find(map->input);
                Size input = source == defs.end() ? 0 : axis(source->second, 2);
                Size output = axis(&term, 2);
                const auto weight = defs.find(map->weight);
                if (weight != defs.end()) {
                    if (!input)
                        input = axis(weight->second, map->transpose ? 0 : 1);
                    if (!output)
                        output = axis(weight->second, map->transpose ? 1 : 0);
                }
                if (!input || !output)
                    return false;
                geometry.linear(input, output, count);
            }
        }
    }
    return true;
}

Cost
repeated(Cost op, Size calls) {
    machine::scale_execution(op, calls);
    return op;
}

enum class Path { Recompute, Compact, Graph, GroupedGraph };

class Estimate {
public:
    Estimate(const machine::Target& target, const Geometry& geometry)
        : target_(target),
          shape_(geometry),
          tiles_(machine::tiles(target)),
          token_(linear(geometry.batch)) {}

    // prefill/recompute: queries == visible; decode: one query over
    // the whole prefix, with the original upper-left causal flag removed.
    [[nodiscard]] Cost
    forward(Size queries, Size visible, Path path) const {
        const bool cache = path != Path::Recompute;
        const bool grouped = path == Path::GroupedGraph;
        const bool capture = path == Path::Graph || grouped;
        const auto& s = shape_;
        const Size rows = s.batch * queries;
        const double bytes = target_.element_bytes;
        const double heads = double(s.heads) * s.batch;
        const double q = heads * queries * s.key * bytes;
        const double out = heads * queries * s.value * bytes;
        const double kv = s.kv_bytes(visible, target_);
        const bool repeat = !grouped && s.heads > s.groups && s.groups > 1;
        const double expanded = repeat ? kv * s.heads / s.groups : kv;
        // A growing prefix changes attention, not one-token GEMM shapes.
        Cost result = queries == 1 ? token_ : linear(rows);
        const double peak = s.peak_width * rows * bytes + result.peak_bytes.value_or(0.);
        const bool causal = queries == visible;
        const double positions = causal ? queries * (.5 * (double(queries) + 1.)) : double(visible);
        const double pairs = heads * positions;
        const double tensor = 2. * pairs * (s.key + s.value);
        const double mask = capture ? visible * bytes : 0.;
        double workspace = heads * queries * sizeof(float);
        Cost attention;
        if (grouped && bytes == sizeof(float)) {
            // The numerical FP32 path lowers each KV group into QKᵀ,
            // softmax, PV. Both score arrays overlap, unlike tiled SDPA.
            const Size batch = s.batch * s.groups, group_rows = s.heads / s.groups;
            const auto qk = machine::gemm(target_, tiles_, group_rows, s.key, visible, batch);
            const auto pv = machine::gemm(target_, tiles_, group_rows, visible, s.value, batch);
            // Eager CUDA baddbmm stages the broadcast bias in its destination
            // before GEMM. The softmax then reads logits and writes probabilities.
            const auto normalize = machine::estimate(
                target_,
                {.work = 7. * pairs,
                 .bytes = mask + 4. * pairs * bytes,
                 .launches = 2,
                 .peak_bytes = 0.}
            );
            attention = machine::sequence(machine::sequence(qk, normalize), pv);
            workspace = 2. * pairs * bytes + attention.peak_bytes.value_or(0.);
        } else {
            const double traffic = graph::sdpa_io(
                heads,
                queries,
                visible,
                s.key,
                bytes,
                q + expanded + out,
                std::max(target_.shared_bytes, target_.cache_bytes),
                causal
            );
            attention = machine::estimate(
                target_,
                {.work = (6. + capture) * pairs,
                 .bytes = traffic + mask + workspace,
                 .launches = 1,
                 .peak_bytes = 0.}
            );
            if (target_.peak_flops > 0 && target_.bandwidth > 0)
                attention.us =
                    std::max(attention.us, target_.launch_us + 1e6 * tensor / target_.peak_flops);
            attention.work += tensor;
        }
        const auto copy = [&](double traffic, Size launches) {
            const Cost move = machine::estimate(
                target_,
                {.bytes = traffic, .launches = launches, .peak_bytes = 0.}
            );
            attention = machine::sequence(attention, move);
        };
        if (cache)
            copy(2. * s.kv_bytes(queries, target_), 2);
        // Expand of a singleton KV group is a broadcast view. Flattening
        // multiple replicated groups instead materializes both head arrays.
        if (repeat)
            copy(kv + expanded, 2);
        const bool merge = queries != 1 && s.heads > 1;
        if (merge)
            copy(2. * out, 1);
        result = machine::sequence(result, repeated(attention, s.layers));
        if (capture) {
            // Staging the input, unmasking one column and advancing the
            // device cursor happen once per decode step, outside the layers.
            const double metadata = (2. * s.batch + 3.) * sizeof(std::int64_t) + bytes;
            result = machine::sequence(
                result,
                machine::estimate(target_, {.bytes = metadata, .launches = 3, .peak_bytes = 0.})
            );
        }
        // Matmul workspace dies before SDPA. Each layer's outputs feed
        // the next; only the request's cache persists across all layers.
        const double fresh = cache && !causal ? s.kv_bytes(queries, target_) : kv;
        const double live =
            q + (repeat ? expanded : fresh) + out + std::max(workspace, merge ? out : 0.);
        result.peak_bytes = std::max(peak, live);
        return result;
    }

private:
    const machine::Target& target_;
    const Geometry& shape_;
    const machine::Tiles tiles_;
    const Cost token_;

    [[nodiscard]] Cost
    linear(Size rows) const {
        Cost result;
        for (const auto& [dims, count] : shape_.projections) {
            const auto [in, width] = dims;
            const Cost projection = machine::gemm(target_, tiles_, rows, in, width);
            result = machine::sequence(std::move(result), repeated(projection, count));
        }
        return result;
    }
};

} // namespace

std::optional<CostPair>
price(const Analysis& context, const Request& request) {
    const auto& link = context.linked;
    const auto& attention = request.attention;
    if (link.roots.size() != 1 || !context.settings.decode_steps)
        return {};
    const Size steps = *context.settings.decode_steps;
    if (steps < 2)
        return {};
    const auto* where = context.linked_function(attention.symbol);
    const auto* decoder = context.linked_function(link.roots.front());
    if (!where || !decoder)
        return {};
    const auto query = shape_of(*where, attention.query);
    const auto key = shape_of(*where, attention.key);
    const auto value = shape_of(*where, attention.value);
    Geometry s{query[0], query[1], query[2], key[2], key[3], value[3], visits(context, *where)};
    const Size limit = window_size(context.facts_for(*decoder), request.generation.window);
    if (!s.batch
        || !s.prompt
        || !s.heads
        || !s.groups
        || !s.key
        || !s.value
        || !s.layers
        || !limit
        || s.heads % s.groups
        || query[3] != s.key
        || value[2] != s.groups
        || key[1] != s.prompt
        || value[1] != s.prompt
        || !projections(context, *where, s))
        return {};
    s.prompt = std::min(s.prompt, limit);
    const Size growth = std::min(steps - 1, limit - s.prompt);
    const Size capacity = s.prompt + growth;
    if (capacity > unbounded / s.batch)
        return {};
    const auto& target = tail::hardware(context);
    const Estimate estimate(target, s);
    const auto submit = [&](Cost operation, Size launches) {
        operation.us = std::max(operation.us, target.host_launch_us * launches);
        return operation;
    };
    const auto eager = [&](Cost operation) {
        const auto launches = operation.launches;
        return submit(std::move(operation), launches);
    };
    CostPair costs;
    if (!growth) {
        costs.original =
            repeated(eager(estimate.forward(capacity, capacity, Path::Recompute)), steps);
        costs.cached = costs.original;
        return costs;
    }

    // The first generated token is sampled from prefill. The final sampled
    // token is never run through the model, hence T + steps - 1 slots.
    const double store = s.layers * s.kv_bytes(capacity, target);
    costs.original = eager(estimate.forward(s.prompt, s.prompt, Path::Recompute));
    const Cost prefill = estimate.forward(s.prompt, s.prompt, Path::Compact);
    costs.cached = eager(prefill);
    costs.cached.retained_bytes = store;
    *costs.cached.peak_bytes += store;
    for (Size i = 1; i <= growth; ++i) {
        const Size length = s.prompt + i;
        costs.original = machine::sequence(
            std::move(costs.original),
            eager(estimate.forward(length, length, Path::Recompute))
        );
        costs.cached = machine::sequence(
            std::move(costs.cached),
            eager(estimate.forward(1, length, Path::Compact))
        );
    }

    if (context.settings.allows_cuda_graphs() && growth >= graph_min_growth) {
        // Zero-fill future slots before full-capacity masked graph replay.
        // Capture runs once inside this request, not once per graph launch.
        const double bias = std::ceil(double(capacity) / 8.) * 8. * target.element_bytes;
        // The variable-length graph keeps two cumulative offsets and
        // one growing live length per batch row on device. The shape
        // query assumes CUDA flash support for the requested half type.
        const auto& dtype = context.settings.dtype;
        const bool half = attention.grouped && (dtype == "fp16" || dtype == "bf16");
        const double offsets = half ? (3. * s.batch + 2.) * sizeof(std::int32_t) : 0.;
        const double state = bias + (double(s.batch) + 1.) * sizeof(std::int64_t) + offsets;
        const Cost initialize = machine::estimate(
            target,
            {.bytes = store + state + double(s.prompt) * target.element_bytes,
             .launches = 2 * s.layers + 3 + (half ? 3 : 0),
             .peak_bytes = 0.}
        );
        Cost graph = eager(machine::sequence(prefill, initialize));
        graph.retained_bytes = store + state;
        *graph.peak_bytes += graph.retained_bytes;
        Cost step =
            estimate.forward(1, capacity, attention.grouped ? Path::GroupedGraph : Path::Graph);
        if (half)
            step = machine::sequence(
                std::move(step),
                machine::estimate(
                    target,
                    {.work = double(s.batch),
                     .bytes = 2. * s.batch * sizeof(std::int32_t),
                     .launches = 1,
                     .peak_bytes = 0.}
                )
            );
        graph = machine::sequence(std::move(graph), eager(step));
        // Graph output storage is static. A replay publishes a fresh
        // result to the sampling loop so it can retain earlier logits.
        double logits = 0.;
        if (decoder->outputs.size() == 1) {
            const Term* scores = tail::get(*decoder, decoder->outputs.front());
            logits = double(s.batch) * axis(scores, 2) * target.element_bytes;
        }
        const auto publish =
            machine::estimate(target, {.bytes = 2. * logits, .launches = 1, .peak_bytes = logits});
        graph = machine::sequence(
            std::move(graph),
            repeated(submit(machine::sequence(std::move(step), publish), 3), growth - 1)
        );
        costs.calibrated_graph = target.graph_capture_us.has_value() && target.host_launch_us > 0;
        graph.us += target.graph_capture_us.value_or(0.);
        costs.graph = std::move(graph);
    }
    // Sliding the input window invalidates all previous causal states.
    // The exporter releases them before returning to the original path.
    if (const Size tail = steps - growth - 1) {
        const Cost rest =
            repeated(eager(estimate.forward(capacity, capacity, Path::Recompute)), tail);
        const auto finish = [&](Cost& cost) {
            const double peak = std::max(*cost.peak_bytes, *rest.peak_bytes);
            cost = machine::sequence(std::move(cost), rest);
            cost.peak_bytes = peak;
        };
        finish(costs.original);
        finish(costs.cached);
        if (costs.graph)
            finish(*costs.graph);
    }
    return costs;
}

} // namespace proofline::transformation::deploy::decoding
