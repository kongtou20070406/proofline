#include "proofline/kernels/tuning.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>

using namespace proofline::kernels::tuning;

int
main() {
    const Policy policy{10, 0.95, 4, 2, {0.1, 10, 0.001, 1e-8, 20}};
    const std::vector<Candidate> portfolio{
        {"a", "r1", 11, {}},
        {"b", "r1", 10, {}},
        {"c", "r2", 10, {}},
        {"d", "r1", 14, {}},
        {"e", "r1", 15, {}}
    };
    TuningSession session("run", policy, portfolio);
    const Batch first = session.next_batch(12);
    assert(
        first.trials.size() == 4
        && first.pending == 5
        && first.trials.front().key.candidate_id == "b"
    );
    const Observation a{{"run", "a", "r1"}, 22, true, false, "report-1"};
    const Observation b{first.trials.front().key, 12, true, false, "report-2"};
    const Observation fail{first.trials[1].key, 3, false, false, "report-3"};
    const auto accepted = session.observe(std::vector{a, b, b, fail});
    assert(accepted[0].promoted && accepted[1].promoted && accepted[2].replayed);
    assert(!accepted[3].promoted && session.progress().winner == "b");
    assert(session.progress().round == 3 && session.progress().stagnant == 1);
    const Calibration fit = session.calibration();
    assert(fit.scale == 1.6 && fit.scalar_error_pct == 53.33 && !fit.use_physical());
    TuningSession resumed("run", policy, portfolio, session.observations());
    const Batch next = resumed.next_batch(2);
    assert(next.trials.size() == 1 && next.trials.front().predicted_us == 22.4);
    const Observation d{next.trials.front().key, 10.3, true, false, "report-4"};
    for (int kind = 0; kind < 4; ++kind) {
        Observation invalid = b;
        if (kind == 0)
            invalid.key.session_id = "other";
        if (kind == 1)
            invalid.key.revision = "r3";
        if (kind == 2)
            invalid.evidence_id = "changed";
        if (kind == 3)
            invalid.measured_us = 15.;
        try {
            resumed.observe(std::vector{d, invalid});
            assert(false);
        } catch (const std::invalid_argument&) {
            assert(resumed.progress().round == 3);
        }
    }
    const auto recorded = resumed.observe(std::vector{b, d});
    assert(recorded[0].replayed && recorded[0].round == 2);
    assert(recorded[1].stop == Stop::NearFloor && resumed.progress().winner == "d");
    assert(resumed.next_batch(2).trials.empty());
    assert(resumed.next_batch(2, true).trials.size() == 1);
    const auto moves = neighbors(
        Family::Products,
        {32, 64, 4, 2, 1, 128, false, false},
        {{32, 64}, {2, 4}, {1, 2, 3}, {1, 2}, {128, 64}}
    );
    assert(moves.size() == 7);
    assert(moves.front().knob == Parameter::Rows && moves.front().value == 64);
    assert(moves[4].knob == Parameter::Persistent && moves[4].reset_other);
    assert(moves[5].knob == Parameter::Splits && moves[5].reset_other);
    assert(moves.back().knob == Parameter::Registers && moves.back().value == 64);

    // Multi-instance Pareto frontier, common-ancestor 3-way merge, and Curator noise gate.
    {
        const Policy mp{5.0, 0.99, 10, 4, {0.1, 10, 0.001, 1e-8, 20}, 0.10};
        const std::vector<Candidate> mport{
            {"root", "r1", 20.0, {}, ""},
            {"small_fast", "r1", 15.0, {}, "root"},
            {"large_fast", "r1", 15.0, {}, "root"},
            {"dominated", "r1", 25.0, {}, "root"},
            {"noisy", "r1", 10.0, {}, "root"},
        };
        TuningSession ms("multi", mp, mport);
        const auto mrec = ms.observe(std::vector<Observation>{
            {{"multi", "root", "r1"}, 20.0, true, false, "e0", {{"M1", 10.0}, {"M1024", 100.0}}, 0.2, 0.0},
            {{"multi", "small_fast", "r1"}, 18.0, true, false, "e1", {{"M1", 6.0}, {"M1024", 95.0}}, 0.2, 0.0},
            {{"multi", "large_fast", "r1"}, 18.5, true, false, "e2", {{"M1", 9.0}, {"M1024", 70.0}}, 0.2, 0.0},
            {{"multi", "dominated", "r1"}, 25.0, true, false, "e3", {{"M1", 11.0}, {"M1024", 110.0}}, 0.2, 0.0},
            // 20% relative CI half-width triggers noisy_skip (blocked from promotion, no stagnation strike).
            {{"multi", "noisy", "r1"}, 12.0, true, false, "e4", {{"M1", 5.0}, {"M1024", 60.0}}, 2.4, 0.0},
        });
        assert(mrec[0].promoted && !mrec[0].noisy_skip);
        assert(mrec[1].promoted && !mrec[1].noisy_skip);
        assert(!mrec[2].promoted && !mrec[2].noisy_skip);
        assert(!mrec[4].promoted && mrec[4].noisy_skip);
        assert(ms.progress().winner == "small_fast");
        assert(ms.progress().stagnant == 2); // large_fast + dominated; noisy_skip did not add strike

        const Frontier f = ms.frontier();
        assert(f.per_instance.size() == 2);
        assert(f.per_instance[0].instance == "M1" && f.per_instance[0].candidate_id == "small_fast");
        assert(f.per_instance[1].instance == "M1024" && f.per_instance[1].candidate_id == "large_fast");
        assert(f.pareto_ids.size() == 2);
        assert(f.noisy_ids.size() == 1 && f.noisy_ids[0] == "noisy");

        const auto pairs = ms.merge_pairs();
        assert(pairs.size() == 1);
        assert(pairs[0].left_id == "small_fast" && pairs[0].right_id == "large_fast");
        assert(pairs[0].ancestor_id == "root");

        // 3-way Knobs merge keeps disjoint innovations and enforces persistent/split_k mutual exclusion.
        const Knobs anc{128, 128, 4, 2, 1, 128, false, false};
        const Knobs left{64, 128, 4, 2, 2, 64, false, false};   // innovated rows=64, splits=2, regs=64
        const Knobs right{128, 128, 4, 4, 1, 128, true, false}; // innovated stages=4, persistent=true
        const Knobs merged_l = three_way_merge(Family::Products, anc, left, right, true);
        assert(merged_l.rows == 64 && merged_l.stages == 4 && merged_l.registers == 64);
        assert(!merged_l.persistent && merged_l.splits == 2);
        const Knobs merged_r = three_way_merge(Family::Products, anc, left, right, false);
        assert(merged_r.rows == 64 && merged_r.stages == 4 && merged_r.registers == 64);
        assert(merged_r.persistent && merged_r.splits == 1);
    }
    return 0;
}
