#pragma once

#include <compare>
#include <cstdint>
#include <map>
#include <utility>
#include <variant>
#include <vector>

namespace proofline::transformation {

struct LinearProjection {
    std::uint64_t m, k;
    auto operator<=>(const LinearProjection&) const = default;
};

struct PointProjection {
    std::uint64_t h_out, w_out, c_in;
    auto operator<=>(const PointProjection&) const = default;
};

struct ProjectionKey {
    std::int64_t input_root;
    std::vector<std::int64_t> parents;
    std::uint64_t batch;
    std::variant<LinearProjection, PointProjection> shape;
    std::uint64_t epoch{}, placement{};
    // Distinct slices or transposes can have identical extents and storage roots.
    std::uint64_t view{};
    auto operator<=>(const ProjectionKey&) const = default;
};

// Keep first-use order independently of the numeric identity of a root.
// In particular, output split widths are ordered by the original calls.
template <typename Id, typename Key = ProjectionKey>
class ProjectionGroups {
public:
    void
    append(Key key, Id id) {
        const auto [it, fresh] = index_.try_emplace(std::move(key), groups_.size());
        if (fresh)
            groups_.emplace_back();
        groups_[it->second].push_back(id);
    }

    [[nodiscard]] const std::vector<std::vector<Id>>&
    groups() const noexcept {
        return groups_;
    }

private:
    std::map<Key, std::size_t> index_;
    std::vector<std::vector<Id>> groups_;
};

} // namespace proofline::transformation
