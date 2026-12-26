#include "proofline/semantics/region.hpp"

#include <cassert>
#include <stdexcept>

int
main() {
    using namespace proofline::semantics;
    const Region region(
        {
            {.id = 10, .name = "x", .inputs = {}, .storage = 71},
            {32, "dead", {10}, Effect::Pure, 10},
            {2, "read", {10, 10}},
            {19, "write", {10, 2}, Effect::Write, 10},
            {.id = 5, .name = "tied", .inputs = {}, .storage = 71},
            {6, "read again", {5, 10}},
            {12, "rng", {}, Effect::Random},
        },
        {6},
        {"scalar_default=-1"}
    );
    assert(region.at(10).uses == 5);
    assert((region.at(10).users == std::vector<Id>{32, 2, 19, 6}));
    assert((region.at(2).parents == std::vector<Id>{10}));
    assert((region.at(2).input_versions == std::vector<std::size_t>{0, 0}));
    assert((region.at(6).input_versions == std::vector<std::size_t>{1, 1}));
    assert(region.at(5).storage == 10 && region.at(5).version == 1);
    assert(region.at(10).observable && !region.at(10).barrier);
    assert(region.at(19).barrier && region.at(19).version == 1);
    assert(region.at(6).observable && !region.at(2).observable);
    assert((region.live() == std::vector<Id>{10, 2, 19, 5, 6, 12}));
    assert(region.assumptions().front() == "scalar_default=-1");

    // Effects constrain schedule order without increasing data use counts.
    const std::vector<Id> active{10, 32, 2, 19, 5, 6, 12};
    const auto dependencies = region.dependencies(active);
    assert((dependencies[3] == std::vector<Id>{10, 2, 32}));
    assert((dependencies[4] == std::vector<Id>{19}));
    assert((dependencies[5] == std::vector<Id>{5, 10, 19}));
    assert((dependencies[6] == std::vector<Id>{19, 5, 6}));
    const auto analytical = region.dependencies(active, DependencyScope::Dataflow);
    assert((analytical[3] == std::vector<Id>{10, 2}));
    assert(analytical[4].empty());
    assert(analytical[6].empty());
    assert(region.dependencies({}).empty());
    const std::vector<Id> without_writes{32, 2, 5, 6};
    const auto sliced = region.dependencies(without_writes);
    assert(sliced[0].empty() && sliced[2].empty());
    assert((sliced[3] == std::vector<Id>{5}));

    const Region state(
        {{0, "indices", {}},
         {1, "weight", {}},
         {2, "weight_view", {1}, Effect::Pure, 1},
         {.id = 3,
          .name = "embedding",
          .inputs = {0, 1},
          .effect = Effect::State,
          .writes = {1, 2}},
         {4, "consume", {0, 1, 2, 3}}},
        {4}
    );
    assert(state.at(3).version == 0 && state.at(1).observable && state.at(2).observable);
    assert((state.at(4).input_versions == std::vector<std::size_t>{0, 1, 1, 0}));

    for (const std::vector<Instruction>& invalid : std::vector<std::vector<Instruction>>{
             {{0, "x", {}}, {0, "y", {0}}},
             {{0, "x", {1}}, {1, "y", {}}},
             {{0, "x", {}, Effect::Write, 42}},
         }) {
        try {
            const Region rejected(invalid, {});
            assert(false);
        } catch (const std::invalid_argument&) {}
    }
}
