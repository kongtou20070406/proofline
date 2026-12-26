#pragma once

#include "proofline/transformation/deployment_choices.hpp"

namespace proofline::transformation::deploy::detail {

// A run ends at the next undecided checkpoint region of a partial
// deployment. Both coordinates matter: two prefixes can have the same
// peak but leave different amounts of room for the rest of the model.
struct TapeRun {
    std::size_t begin{}, end{};
    double saved{}, peak{};

    [[nodiscard]] bool
    dominates(const TapeRun& other) const {
        return begin == other.begin
               && end == other.end
               && saved <= other.saved
               && peak <= other.peak;
    }
};

struct Checkpoint {
    std::size_t family, variant;
};

// The call DAG gives deployment order independently of file order, source
// conflicts and the order in which the portfolio solver joins components.
// Each node is a storage summary, never a copy of the callee's IR.
class TrainingTimeline {
public:
    TrainingTimeline(const Analysis&, const Families&, const std::vector<Selection>&);
    [[nodiscard]] std::vector<TapeRun> evaluate(std::span<const Checkpoint>, Storage&) const;

private:
    struct Step {
        std::size_t index; // A family when local; otherwise an earlier sequence.
        std::size_t repeats;
        bool local;
        const ActivationUse* use{};
    };

    struct Sequence {
        std::vector<Step> steps;
        bool root;
    };

    const std::vector<Selection>& choices_;
    std::vector<Sequence> sequences_;
    bool linked_{};
};

} // namespace proofline::transformation::deploy::detail
