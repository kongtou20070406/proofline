#include "graph_fusion_patterns.hpp"
#include "graph_fusion_cost.hpp"
#include "standard_cost.hpp"

#include <algorithm>
#include <unordered_map>

namespace proofline::transformation::graph_fusion {
namespace {

// The tensor projection establishes the mathematical operation and its
// boundary. The physical planner chooses a kernel ABI for that boundary.
std::optional<Kernel>
device_kernel(
    const Terms& terms,
    const tensor_ir::StandardPattern& pattern,
    const Options& options
) {
    if (pattern.fp32_only && semantics::element_name(options.dtype) != "fp32")
        return {};

    Kernel kernel{
        {kernels::KernelFamily::Pointwise, pattern.inputs.size(), {}},
        pattern.inputs,
        pattern.members
    };
    kernel.dtype = options.dtype;
    if (pattern.op == "rms_norm" || pattern.op == "layer_norm") {
        const bool layer = pattern.op == "layer_norm";
        const auto family =
            layer ? kernels::KernelFamily::LayerNorm : kernels::KernelFamily::RmsNorm;
        semantics::Normalization norm{pattern.inputs.front(), pattern.trailing_axes, {}};
        if (pattern.inputs.size() >= 2)
            norm.weight = pattern.inputs[1];
        if (pattern.inputs.size() == 3)
            norm.bias = pattern.inputs[2];
        norm.rank = pattern.rank;
        norm.epsilon = pattern.numeric_epsilon;
        if (!norm.epsilon)
            norm.live_epsilon = pattern.epsilon;
        if (!bind_normalization(kernel, norm, operand_type(terms, norm.input), family))
            return {};
        // A helper's state belongs to a different definition; the caller
        // identifies the live read by (helper call, member), not a local ID.
        if (pattern.inherited_epsilon)
            kernel.program.epsilon.reset();
    } else if (pattern.op == "softmax") {
        kernel.program.family = kernels::KernelFamily::Softmax;
        kernel.rank = pattern.rank;
    } else if (const auto op = kernels::scalar_opcode(pattern.op, pattern.inputs.size())) {
        kernel.program.program.push_back({*op, {0}});
    } else {
        return {};
    }

    return kernel;
}

// A framework call and a generated launch implement the same observable
// exits. Keep the framework implementation even if an accelerator cannot
// represent the row geometry or scalar mode.
std::optional<Choice>
standard(
    const Terms& terms,
    const Terms& reference,
    const tensor_ir::StandardPattern& pattern,
    const Options& defaults
) {
    if (!terms.contains(pattern.root))
        return {};
    // Clamp's saturation derivative and the all-masked SDPA repair have
    // different backward semantics from the original expressions.
    if (defaults.training
        && (pattern.gradient_sensitive
            || (pattern.op == "scaled_dot_product_attention" && pattern.inputs.size() == 4)))
        return {};
    const auto options =
        defaults.for_dtype(arithmetic_dtype(terms, defaults, pattern.root, pattern.inputs));
    Choice choice{pattern.root, pattern.members};
    choice.pattern = Pattern{Pattern::Kind::Standard, pattern.op};
    choice.dtype = options.dtype;
    if (!options.training) {
        if (auto kernel = device_kernel(terms, pattern, options)) {
            choice.alternatives.push_back(
                {Strategy::Fuse, {{pattern.root, std::move(*kernel)}}, {}}
            );
            const Kernel& program = choice.alternatives.back().launches.front().kernel;
            if (!price_standard(terms, reference, pattern, options, &program, choice))
                choice.alternatives.pop_back();
        }
    }
    choice.alternatives.push_back({Strategy::NamedLibrary, {}, {}, {pattern.root}});
    // Masked SDPA also materializes the exclusion correction.
    choice.alternatives.back().library_call =
        pattern.op != "scaled_dot_product_attention" || pattern.inputs.size() != 4;
    if (!price_standard(terms, reference, pattern, options, nullptr, choice))
        choice.alternatives.pop_back();
    if (choice.alternatives.empty())
        return {};
    return choice;
}

void
append_standard(
    const tensor_ir::Function& function,
    const Terms& terms,
    const Options& options,
    std::vector<Choice>& choices
) {
    if (function.patterns.empty() || options.numerics == rewrites::Numerics::Exact)
        return;
    // A named expansion such as x * sigmoid(x) may also have been found by
    // the pointwise partition. Coalesce only the same single-output cut;
    // larger fusions, tiled proposals and fanout choices remain competitors.
    std::unordered_map<Id, std::size_t> fused;
    for (std::size_t i = 0; i < choices.size(); ++i) {
        const Choice& choice = choices[i];
        if (!choice.pattern
            && !choice.alternatives.empty()
            && choice.alternatives.front().strategy == Strategy::Fuse
            && std::ranges::all_of(choice.alternatives, [](const Candidate& alt) {
                   return alt.strategy == Strategy::Fuse || alt.strategy == Strategy::FuseApprox;
               }))
            fused.emplace(choice.root, i);
    }
    const Terms reference = standard_cost::reference_terms(function, options);
    for (const auto& pattern : function.patterns) {
        auto candidate = standard(terms, reference, pattern, options);
        if (!candidate)
            continue;
        const auto existing = fused.find(pattern.root);
        if (existing != fused.end()
            && candidate->alternatives.front().strategy == Strategy::Fuse
            && std::ranges::is_permutation(choices[existing->second].members, pattern.members))
            choices[existing->second] = std::move(*candidate);
        else
            choices.push_back(std::move(*candidate));
    }
}
} // namespace

void
append_patterns(
    const tensor_ir::Function& function,
    const Terms& terms,
    const Options& options,
    std::vector<Choice>& choices
) {
    append_standard(function, terms, options, choices);
    append_rotary(function, terms, options, choices);
}

} // namespace proofline::transformation::graph_fusion
