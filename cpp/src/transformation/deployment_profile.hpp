#pragma once

#include "proofline/transformation/deployment_choices.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::detail {

// One evidence domain per channel. Exact source sites supersede the
// portable cut ID, which supersedes defaults for a definition or rule.
// Mixing measured times across those domains would lose the paired
// reference and can turn a losing alternative into a winning one.
class SourceProfile {
public:
    SourceProfile(const machine::Target& target, const Family& family, std::string_view suffix = {})
        : target_(target),
          family_(family),
          group_(family.symbol + ":" + family.rule),
          site_(group_ + ":" + std::to_string(family.anchor.begin)) {
        // A single call can own several physical cuts. Preserve profiles
        // keyed by the original source address while allowing slot overrides.
        if (!suffix.empty()) {
            anchor_ = site_;
            site_ += suffix;
        }
        if (family.choice_ids.size() == 1)
            physical_ = &family.choice_ids.front();
    }

    [[nodiscard]] const std::string&
    site() const {
        return site_;
    }

    [[nodiscard]] std::optional<std::string_view>
    requested() const {
        const auto [value, physical] = lookup(target_.choices, physical_);
        if (!value)
            return {};
        if (!physical || *value == "original")
            return *value;
        // The graph query already resolved the requested strategy. A
        // provider can be absent in this projection (e.g. an explicit
        // CPU export). Preserve the reference rather than silently using
        // a different strategy.
        for (const Alternative& alternative : family_.alternatives)
            if (alternative.strategy && graph_fusion::name(*alternative.strategy) == *value)
                return alternative.name;
        return "original";
    }

    [[nodiscard]] const std::string*
    physical_id() const {
        return family_.boundary == PhysicalBoundary::Whole ? physical_ : nullptr;
    }

    [[nodiscard]] bool
    source_evidence() const {
        const auto supplied = [&](const auto& channel) {
            const auto [value, physical] = lookup(channel, physical_id());
            return value && !physical;
        };
        return supplied(target_.choices)
               || supplied(target_.measurements)
               || supplied(target_.peak_measurements);
    }

    [[nodiscard]] bool
    pinned_definition() const {
        return target_.choices.contains(site_)
               || target_.choices.contains(group_)
               || (physical_ && target_.choices.contains(*physical_))
               || (!anchor_.empty() && target_.choices.contains(anchor_));
    }

    [[nodiscard]] bool
    calibrated() const {
        return lookup(target_.measurements, physical_id()).first
               || lookup(target_.peak_measurements, physical_id()).first;
    }

    void
    observe(std::vector<machine::Variant>& variants) const {
        const auto apply = [&](const auto& channel,
                               std::optional<double> machine::Variant::* field) {
            const auto [values, physical] = lookup(channel, physical_id());
            if (!values)
                return;
            for (machine::Variant& variant : variants) {
                const std::string& key = physical && !variant.physical_name.empty()
                                             ? variant.physical_name
                                             : variant.name;
                if (const auto value = values->find(key); value != values->end())
                    variant.*field = value->second;
            }
        };
        apply(target_.measurements, &machine::Variant::measured_us);
        apply(target_.peak_measurements, &machine::Variant::measured_peak_bytes);
    }

private:
    template <class Map>
    [[nodiscard]] std::pair<const typename Map::mapped_type*, bool>
    lookup(const Map& data, const std::string* cut) const {
        if (data.empty())
            return {};
        for (const std::string* key : {&site_, &anchor_, cut, &group_, &family_.rule}) {
            if (!key || key->empty())
                continue;
            if (const auto entry = data.find(*key); entry != data.end())
                return {&entry->second, key == cut};
        }
        return {};
    }

    const machine::Target& target_;
    const Family& family_;
    const std::string* physical_{};
    const std::string group_;
    std::string site_, anchor_;
};

} // namespace proofline::transformation::deploy::detail
