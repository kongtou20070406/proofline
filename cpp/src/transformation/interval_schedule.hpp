#pragma once

#include "proofline/transformation/edit_policy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace proofline::transformation::rewrites {

// Several capacity queries can share the order and predecessor relation.
// The coordinate axis can be a text revision or an ordered invocation.
class IntervalOrder {
public:
    explicit IntervalOrder(std::span<const Site> sites)
        : order_(sites.size()),
          previous_(sites.size()) {
        std::iota(order_.begin(), order_.end(), 0);
        for (const Site& site : sites)
            if (site.end <= site.begin || !std::isfinite(site.gain))
                throw std::invalid_argument("edits require a nonempty source span and finite gain");
        std::stable_sort(order_.begin(), order_.end(), [&](std::size_t left, std::size_t right) {
            const Site& a = sites[left];
            const Site& b = sites[right];
            return std::tie(a.end, a.begin) < std::tie(b.end, b.begin);
        });
        for (std::size_t i = 0; i < order_.size(); ++i) {
            const auto boundary = std::upper_bound(
                order_.begin(),
                order_.begin() + i,
                sites[order_[i]].begin,
                [&](std::size_t value, std::size_t j) { return value < sites[j].end; }
            );
            previous_[i] = static_cast<std::size_t>(boundary - order_.begin());
        }
    }

    // Extend an admissible prefix with one site. Strict improvement keeps
    // the earlier finishing solution and the original request order on ties.
    template <class Score, class Extend>
    [[nodiscard]] std::pair<Score, std::vector<std::size_t>>
    best(Extend extend) const {
        std::vector<Score> prefix(order_.size() + 1);
        for (std::size_t i = 0; i < order_.size(); ++i) {
            Score next = prefix[previous_[i]];
            prefix[i + 1] = extend(order_[i], next) && next > prefix[i] ? next : prefix[i];
        }
        std::vector<std::size_t> selected;
        for (std::size_t k = order_.size(); k > 0;) {
            if (prefix[k] > prefix[k - 1]) {
                selected.push_back(order_[k - 1]);
                k = previous_[k - 1];
            } else {
                --k;
            }
        }
        std::reverse(selected.begin(), selected.end());
        return {prefix.back(), std::move(selected)};
    }

private:
    std::vector<std::size_t> order_, previous_;
};

} // namespace proofline::transformation::rewrites
