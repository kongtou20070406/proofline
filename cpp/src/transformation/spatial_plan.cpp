#include "proofline/transformation/spatial.hpp"

#include <algorithm>
#include <set>

namespace proofline::transformation::deploy::strips {
namespace {

Size
ceil_div(Size n, Size d) {
    return n / d + (n % d != 0);
}

// Composition of integer receptive fields. A strip must start on this
// stride lattice even if the leftmost needed pixel lies between samples.
struct Geometry {
    Size height, stride{1}, before{}, after{};

    void
    convolve(const Window& window, bool reflect) {
        height = window.outputs(height);
        before += stride * (reflect ? std::max(window.before, window.bottom) : window.before);
        after += stride * window.after;
        stride *= window.stride;
    }
};

struct Totals {
    const machine::Target* target;
    machine::Cost cost;
    double peak{};

    void
    charge(Size count, double work, double bytes) {
        machine::Cost op{.work = work, .bytes = bytes, .launches = 1};
        if (target)
            op = machine::estimate(*target, op);
        cost.work += count * work;
        cost.bytes += count * bytes;
        cost.us += count * op.us;
        cost.launches += count;
    }

    // Only the original input and assembled result are common to every
    // implementation. The local result exists until its crop has been copied.
    void
    visit(
        std::span<const Layer> layers,
        Image x,
        Size count,
        Size core,
        Size produced,
        bool split,
        bool sliced
    ) {
        const double bytes = x.element_bytes;
        double input = double(x.batch) * x.channels * x.height * x.width * bytes;
        double live = 0.;
        if (sliced && (x.batch > 1 || x.channels > 1)) {
            // A subview can require a packed convolution input.
            live = input;
            charge(count, 0., 2 * input);
        }
        Size final = layers.size();
        while (final && layers[final - 1].inplace)
            --final;
        for (Size i = 0; i < layers.size(); ++i) {
            const Layer& layer = layers[i];
            const bool temporary = split || i + 1 < final;
            double output = input;
            double work = input / bytes;
            double weights = 0.;
            if (layer.op == Operator::Convolution) {
                const auto& v = layer.vertical;
                const auto& u = layer.horizontal;
                if (layer.padded) {
                    const double padded = bytes
                                          * x.batch
                                          * x.channels
                                          * (x.height + v.before + v.bottom)
                                          * (x.width + u.before + u.bottom);
                    peak = std::max(peak, live + padded);
                    charge(count, 0., input + padded);
                    input = padded;
                    live += padded;
                }
                const double reduction = double(x.channels) / layer.groups * v.kernel * u.kernel;
                weights = reduction * layer.channels * bytes;
                x.channels = layer.channels;
                x.height = v.outputs(x.height);
                x.width = u.outputs(x.width);
                output = bytes * x.batch * x.channels * x.height * x.width;
                work = 2 * (output / bytes) * reduction;
            } else if (layer.op == Operator::Shuffle) {
                // PixelShuffle is a permutation; subsequent pointwise
                // operations still see the same number of elements.
                work = 0.;
            }
            charge(count, work, input + weights + output);
            if (!layer.inplace) {
                const double allocated = temporary ? output : 0.;
                peak = std::max(peak, live + allocated);
                live = allocated;
            }
            input = output;
        }
        if (split)
            charge(count, 0., 2 * (input / produced) * core);
    }

    machine::Cost
    result() {
        cost.peak_bytes = peak;
        return cost;
    }
};

machine::Cost
tiled(
    const machine::Target* target,
    std::span<const Layer> layers,
    const Image& input,
    const Geometry& geometry,
    Size batch,
    Size rows
) {
    Totals total{target};
    const Size n = geometry.height;
    const Size step = rows ? rows : n;
    const Size extra = ceil_div(geometry.before, geometry.stride);
    const auto visit = [&](Size size, Size copies) {
        for (Size start = 0; start < n;) {
            const Size end = std::min(n, start + step);
            const Size first = start > extra ? (start - extra) * geometry.stride : 0;
            const Size last =
                std::min(input.height, (end - 1) * geometry.stride + geometry.after + 1);
            // Equal interior strips have the same prices. Collapse their
            // multiplicity rather than scanning thousands of output rows.
            Size repeat = 1;
            if (start >= extra && end - start == step && last < input.height)
                repeat +=
                    std::min((n - end) / step, (input.height - last) / geometry.stride / step);
            Image x = input;
            x.batch = size;
            x.height = rows ? last - first : input.height;
            Size produced = x.height;
            for (const Layer& layer : layers)
                produced = layer.vertical.outputs(produced);
            total.visit(
                layers,
                x,
                copies * repeat,
                end - start,
                produced,
                true,
                x.height < input.height
            );
            start += repeat * step;
        }
    };
    visit(batch, input.batch / batch);
    if (const Size tail = input.batch % batch)
        visit(tail, 1);
    return total.result();
}

std::set<Size>
cuts(Size n) {
    // Geometric sizes cover memory pressure; balanced halves, thirds,
    // etc. remove a final short launch at common moderate budgets.
    std::set<Size> sizes;
    for (Size k = 1; k < n; k *= 2) {
        sizes.insert(k);
        if (k > n / 2)
            break;
    }
    for (Size parts = 2; parts <= std::min(n, Size{8}); ++parts)
        sizes.insert(ceil_div(n, parts));
    return sizes;
}

} // namespace

Plan
price(const machine::Target* target, std::span<const Layer> layers, const Image& input) {
    Geometry geometry{input.height};
    Size width = input.width;
    for (const Layer& layer : layers) {
        geometry.convolve(layer.vertical, layer.reflect);
        width = layer.horizontal.outputs(width);
        if (!geometry.height || !width)
            return {};
    }
    Totals baseline{target};
    baseline.visit(layers, input, 1, geometry.height, geometry.height, false, false);
    Plan plan{baseline.result(), {}, geometry.stride, geometry.before, geometry.after};
    auto batches = cuts(input.batch);
    batches.insert(input.batch);
    auto strips = cuts(geometry.height);
    strips.insert(0);
    for (Size batch : batches)
        for (Size rows : strips) {
            if (rows == 0 && batch == input.batch)
                continue;
            const auto cost = tiled(target, layers, input, geometry, batch, rows);
            if (cost.peak_bytes < plan.original.peak_bytes)
                plan.options.push_back({batch, rows, cost});
        }
    return plan;
}

} // namespace proofline::transformation::deploy::strips
