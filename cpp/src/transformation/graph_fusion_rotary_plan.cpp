#include "graph_fusion_cost.hpp"
#include "graph_fusion_patterns.hpp"
#include "proofline/transformation/rotary_pattern.hpp"

#include <algorithm>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
void
append_rotary(
    const tensor_ir::Function& function,
    const Terms& terms,
    const Options& options,
    std::vector<Choice>& result
) {
    using kernels::Op;
    auto patterns = tensor_ir::rotary_patterns(function, terms);
    if (patterns.empty())
        return;
    std::unordered_set<Id> scheduled;
    for (const auto& block : function.compute_blocks())
        for (const auto& launch : block.launches)
            scheduled.insert(launch.members.begin(), launch.members.end());
    // The final two tensor slots are the real and imaginary results, in
    // launch order. Their source order belongs to the output binding.
    kernels::KernelProgram program{
        kernels::KernelFamily::Pointwise,
        4,
        {{Op::Mul, {0, 2}},
         {Op::Mul, {1, 3}},
         {Op::Mul, {0, 3}},
         {Op::Mul, {1, 2}},
         {Op::Sub, {4, 5}},
         {Op::Add, {6, 7}}}
    };
    program.broadcast_inputs = {2, 3};
    for (auto& pattern : patterns) {
        if (!std::ranges::all_of(pattern.members, [&](Id id) { return scheduled.contains(id); }))
            continue;
        const auto geometry = kernel_shape(*terms.at(pattern.inputs[0]), program);
        if (!geometry)
            continue;
        // The data components define one output domain; only the phase
        // ports broadcast. Leave symbolic extents to the launch domain.
        if (!geometry->empty()) {
            const auto compatible = [&](Id id) {
                const auto shape = kernel_shape(*terms.at(id), program);
                return shape && (shape->empty() || *shape == *geometry);
            };
            if (!compatible(pattern.inputs[1]) || !std::ranges::all_of(pattern.outputs, compatible))
                continue;
        }
        const auto dtype =
            arithmetic_dtype(terms, options, pattern.outputs.front(), pattern.inputs);
        const Options local = options.for_dtype(dtype);
        const auto guard = kernels::plan_kernel(
            program,
            local.backend,
            local.dtype,
            contract(local.numerics),
            *geometry
        );
        if (!guard.supported)
            continue;
        Choice choice{pattern.members.back(), std::move(pattern.members)};
        choice.pattern = Pattern{Pattern::Kind::Rotary, "rotary"};
        choice.outputs.assign(pattern.outputs.begin(), pattern.outputs.end());
        choice.dtype = local.dtype;
        Kernel kernel{program, {pattern.inputs.begin(), pattern.inputs.end()}, choice.members};
        kernel.dtype = local.dtype;
        Launch launch{choice.root, std::move(kernel)};
        auto [original, fused] = price(terms, local, launch, choice.outputs);
        choice.original = std::move(original);
        Candidate candidate{Strategy::Fuse, {}, std::move(fused)};
        candidate.launches.push_back(std::move(launch));
        choice.alternatives.push_back(std::move(candidate));
        result.push_back(std::move(choice));
    }
}
} // namespace proofline::transformation::graph_fusion
