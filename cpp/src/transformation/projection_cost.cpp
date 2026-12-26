#include "projection_cost.hpp"

#include "machine_extent.hpp"
#include "machine_tiles.hpp"

#include <algorithm>
#include <limits>

namespace proofline::transformation::machine {

void
price_snapshot(Cost& schedule, const Target& target, double elements) {
    const double bytes = elements * target.element_bytes;
    schedule.setup_us += estimate(target, {.bytes = 2. * bytes, .launches = 1}).us;
    schedule.retained_bytes += bytes;
    if (schedule.peak_bytes)
        *schedule.peak_bytes += bytes;
}

std::optional<ProjectionMatrix>
projection_matrix(const semantics::ValueType& type) {
    if (!type.shape || type.shape->empty())
        return {};
    const auto& shape = *type.shape;
    ProjectionMatrix result{1, extent(shape.back())};
    if (!result.cols)
        return {};
    for (std::size_t i = 0; i + 1 < shape.size(); ++i) {
        const auto n = extent(shape[i]);
        if (!n || result.rows > std::numeric_limits<std::size_t>::max() / n)
            return {};
        result.rows *= n;
    }
    return result;
}

std::optional<BatchedMatrix>
contraction_matrix(const semantics::ValueType& type) {
    const auto flat = projection_matrix(type);
    if (!flat || type.shape->size() < 2)
        return {};
    const auto& axes = *type.shape;
    const std::size_t rows = extent(axes[axes.size() - 2]);
    return BatchedMatrix{flat->rows / rows, rows, flat->cols};
}

std::optional<ProjectionCost>
price_projections(
    const Target& target,
    std::size_t rows,
    std::size_t inner,
    std::span<const std::size_t> widths,
    bool bias,
    std::span<const std::size_t> copies,
    bool concatenated
) {
    if (!rows || !inner || widths.empty())
        return {};
    const auto transfer = [&](double elements) {
        return estimate(target, {.bytes = 2 * elements * target.element_bytes, .launches = 1});
    };
    const auto domain = tiles(target);
    Cost baseline{};
    double transient = 0.;
    std::size_t width = 0;
    const double column_bytes = double(rows) * target.element_bytes;
    for (const auto columns : widths) {
        if (!columns || width > std::numeric_limits<std::size_t>::max() - columns)
            return {};
        width += columns;
        const Cost product = gemm(target, domain, rows, inner, columns);
        baseline = sequence(std::move(baseline), product);
        // The separate outputs are private only when the observable
        // result of the original region is their concatenation.
        const double live = concatenated ? column_bytes * width : 0.;
        transient = std::max(transient, live + product.peak_bytes.value_or(0.));
    }
    if (concatenated)
        baseline = sequence(std::move(baseline), transfer(double(rows) * width));
    baseline.peak_bytes = transient;

    Cost packed = gemm(target, domain, rows, inner, width);
    const double workspace = packed.peak_bytes.value_or(0.);
    double copied = 0.;
    for (const std::size_t i : copies) {
        const double elements = double(rows) * widths[i];
        packed = sequence(std::move(packed), transfer(elements));
        copied += elements * target.element_bytes;
    }
    // Preparation happens once per receiver and is amortized by the
    // caller. A single biased branch requires a full packed bias vector.
    packed.peak_bytes = std::max(workspace, copied);
    price_snapshot(packed, target, double(inner) * width);
    if (bias)
        price_snapshot(packed, target, width);
    return ProjectionCost{std::move(baseline), std::move(packed), column_bytes * width};
}

} // namespace proofline::transformation::machine
