#include "proofline/transformation/graph_fusion.hpp"

#include "deployment_profile.hpp"
#include "graph_fusion_binding.hpp"
#include "graph_fusion_composition.hpp"
#include "graph_fusion_cost.hpp"
#include "graph_fusion_rotary.hpp"
#include "graph_fusion_runtime.hpp"
#include "graph_fusion_source.hpp"
#include "standard_ops.hpp"

#include <algorithm>
#include <map>

namespace proofline::transformation::deploy {

Alternative
Alternative::realize(const graph_fusion::Choice& choice, const graph_fusion::Candidate& candidate) {
    Alternative result;
    result.strategy = candidate.strategy;
    result.library_call = candidate.library_call;
    result.cost = candidate.cost;
    result.gain = graph_fusion::structural_gain(choice, candidate);
    return result;
}

namespace {
namespace gpu = proofline::transformation::graph_fusion;
using kernels::KernelFamily;

std::string
description(gpu::Strategy strategy) {
    switch (strategy) {
    case gpu::Strategy::Fuse:
        return "Fuse the tensor subgraph into one GPU launch";
    case gpu::Strategy::FuseApprox:
        return "Offload SFU activations to zero-SFU Estrin FP32 FMA polynomials";
    case gpu::Strategy::Materialize:
        return "Materialize a shared tensor between fused consumers";
    case gpu::Strategy::Recompute:
        return "Rematerialize a pure producer in each consumer instead of storing its output";
    case gpu::Strategy::TileRecompute:
        return "Recompute pointwise values inside each output-column tile of the matrix product";
    case gpu::Strategy::PackTileRecompute:
        return "Read packed projection columns directly inside the output tile";
    case gpu::Strategy::LibraryGemm:
        return "Fuse the pointwise producer and retain the library matrix product";
    case gpu::Strategy::LibraryEpilogue:
        return "Bind the product and activation to one framework matrix operation";
    case gpu::Strategy::PrepackEpilogue:
    case gpu::Strategy::PrepackTile:
    case gpu::Strategy::PrepackJoint:
        return "Prepare the stationary right matrix in the layout consumed by the device schedule";
    case gpu::Strategy::NamedLibrary:
        return "Use the framework implementation of the normalized operation";
    case gpu::Strategy::LibraryConsumers:
        return "Keep singleton operators in the framework and fuse only multi-operation branches";
    }
    throw std::invalid_argument("Unknown GPU implementation");
}

// Existing profiles identify module and functional products by different
// labels. They now price the same physical family and use the same binder.
std::string
profile_rule(const gpu::Choice& choice, const semantics::Computation& computation) {
    if (choice.topology == gpu::Topology::Fanout)
        return "gpu_fanout";
    if (choice.topology == gpu::Topology::Pipeline)
        return "gpu_chain";
    for (const auto& candidate : choice.alternatives)
        for (const auto& launch : candidate.launches)
            if (launch.kernel.program.family == KernelFamily::Gemm)
                for (Id input : launch.kernel.inputs)
                    if (const auto* port = computation.state(input); port && port->implicit)
                        return "gpu_linear";
    if (choice.topology == gpu::Topology::Fusion
        && !choice.alternatives.empty()
        && std::ranges::all_of(choice.alternatives, [](const gpu::Candidate& c) {
               return c.strategy == gpu::Strategy::FuseApprox;
           }))
        return "gpu_sfu_approx";
    return choice.topology == gpu::Topology::Fusion ? "gpu_fusion" : "gpu_tile";
}

std::string_view
profile_strategy(std::string_view rule, gpu::Strategy strategy) {
    if (rule == "gpu_product_tree")
        return "reassociate_fuse";
    if (strategy == gpu::Strategy::PackTileRecompute)
        return "packed_linear";
    if (rule == "gpu_linear") {
        if (strategy == gpu::Strategy::TileRecompute)
            return "linear_tile";
        if (strategy == gpu::Strategy::Fuse)
            return "linear_epilogue";
        if (strategy == gpu::Strategy::FuseApprox)
            return "linear_epilogue_sfu_fma";
    }
    return gpu::name(strategy);
}

std::optional<Alternative>
render(
    const gpu::Binding& binding,
    const Family& family,
    const gpu::Choice& choice,
    const gpu::Candidate& candidate,
    const Family* tree = nullptr
) {
    const auto strategy = profile_strategy(family.rule, candidate.strategy);
    const auto& product = tree ? tree->product : family.product;
    Alternative result = Alternative::realize(choice, candidate);
    if (candidate.strategy == gpu::Strategy::NamedLibrary) {
        if (!bind_linear(binding, candidate, family.anchor, product, result))
            return {};
    } else {
        const std::string_view provider =
            candidate.library_call ? "torch" : binding.context.settings.kernel_name();
        result.name = std::string(provider) + "." + std::string(strategy);
        result.reason = description(candidate.strategy);
        if (!binding.place(choice, candidate, family.anchor, strategy, product, result))
            return {};
    }
    if (tree) {
        // The terminal keeps its strategy, but the complete implementation
        // now includes a separate prefix, even for a library epilogue.
        result.library_call = false;
        const auto& order = tree->alternatives.front();
        result.absorbed_calls.insert(
            result.absorbed_calls.end(),
            order.absorbed_calls.begin(),
            order.absorbed_calls.end()
        );
        result.reason = order.reason + "; fuse the final product and its epilogue";
        result.gain += order.gain;
        result.saving_us = order.saving_us;
        for (const auto& edit : order.edits)
            if (edit.span != tree->anchor)
                result.edits.push_back(edit);
        result.helpers.insert(result.helpers.end(), order.helpers.begin(), order.helpers.end());
    }
    return result;
}

// Binding installs the alternatives quoted by the physical model. Only
// a single retained tree can be compared at this extended boundary.
void
bind_tree_quotes(Family& family, const Family& tree, const gpu::ProductQuotes& quotes) {
    family.original = quotes.reference;
    auto& fused = family.alternatives.back();
    fused.cost = quotes.device;
    if (tree.alternatives.size() != 1 || !quotes.library)
        return;
    fused.saving_us.reset();
    if (family.product)
        return;
    auto plain = tree.alternatives.front();
    plain.cost = quotes.library;
    plain.saving_us.reset();
    family.alternatives.insert(family.alternatives.begin(), std::move(plain));
    family.product = tree.product;
}

void
price_tree(
    Family& family,
    const Family& tree,
    const gpu::Candidate& candidate,
    const gpu::Options& options,
    const gpu::LocalBindings& locals,
    const semantics::Function& original,
    const tensor_ir::Function& optimized,
    const tensor_ir::Edit& edit
) {
    if (const auto quotes =
            gpu::price_tree(original, optimized, edit, family.origins, candidate, options, locals))
        bind_tree_quotes(family, tree, *quotes);
}

bool
price_shared_tree(
    const tensor_ir::Function& function,
    const Family& tree,
    const gpu::Candidate& candidate,
    const gpu::Options& options,
    const gpu::LocalBindings& locals,
    Family& family
) {
    if (tree.alternatives.size() != 1 || !tree.product->order)
        return false;
    const auto quotes = gpu::price_shared_tree(
        function,
        *tree.product->order,
        family.origins,
        candidate,
        options,
        locals
    );
    if (!quotes)
        return false;
    bind_tree_quotes(family, tree, *quotes);
    return true;
}

// The public SDK also exposes two filtered queries over this same set.
enum class Projection { All, Named, Regions };

Families
project(const Context& context, std::span<const Family> ssa, Projection view) {
    Families result;
    const Settings& settings = context.settings;
    const bool emit_device = view != Projection::Named && settings.allows_device_kernels();
    const bool emit_library = view != Projection::Named && settings.allows_library_regions();
    if (view == Projection::Regions && !emit_device && !emit_library)
        return result;
    std::map<std::string, std::unordered_map<Id, const Family*>> trees;
    for (const Family& family : ssa)
        if (family.product)
            trees[family.symbol].emplace(family.product->root, &family);
    for (const auto& function : context.optimized.functions) {
        const auto* original = context.function(function.symbol);
        if (!original
            || !original->location.known()
            || function.symbol.ends_with(".__init__")
            || original->attributes.contains("kernel"))
            continue;
        const auto& choices = context.graph_plans->at(function.symbol);
        if (choices.empty())
            continue;
        gpu::Source source(context, *original, function);
        const gpu::Binding binding{context, *original, function, source};
        const gpu::Options nominal = context.options(function.symbol);
        const gpu::BindingStorage storage(function, source.locals());
        const bool library = view != Projection::Regions && context.reachable(function.symbol);
        const auto& products = trees[function.symbol];
        std::unordered_map<Id, const tensor_ir::Edit*> reordered;
        for (const auto& edit : function.edits)
            if (edit.action == tensor_ir::Action::Reassociate && !edit.after.empty())
                reordered.emplace(edit.after.back(), &edit);
        for (const auto& choice : choices) {
            if (choice.alternatives.empty())
                continue;
            if (std::ranges::all_of(choice.alternatives, [](const gpu::Candidate& candidate) {
                    return candidate.port_issue.has_value();
                })) {
                context.unplaced(choice, choice.alternatives.front().port_issue->reason());
                continue;
            }
            if (choice.pattern && choice.pattern->kind == gpu::Pattern::Kind::Standard) {
                if (auto named = bind_standard(binding, choice, library, emit_device))
                    result.push_back(std::move(*named));
                continue;
            }
            if (choice.pattern && choice.pattern->kind == gpu::Pattern::Kind::Rotary) {
                if (emit_device
                    && (!settings.allows_training_autograd()
                        || settings.kernel_backend() == kernels::Backend::Triton))
                    if (auto named = gpu::bind_rotary(context, *original, function, choice, source))
                        result.push_back(std::move(*named));
                continue;
            }
            const auto admitted = [&](const gpu::Candidate& candidate) {
                if (candidate.port_issue || candidate.launches.empty())
                    return false;
                if (candidate.strategy == gpu::Strategy::NamedLibrary)
                    return library;
                if (settings.allows_training_autograd()) {
                    if (candidate.library_call || candidate.pack)
                        return false;
                    return std::ranges::all_of(candidate.launches, [](const gpu::Launch& launch) {
                        return launch.kernel.implementation == gpu::Implementation::Generated
                               && !launch.prelude.has_value()
                               && kernels::supports_autograd(launch.kernel.program);
                    });
                }
                return candidate.library_call ? emit_library : emit_device;
            };
            if (std::ranges::none_of(choice.alternatives, admitted))
                continue;
            const gpu::Options options = nominal.for_dtype(choice.dtype);

            const auto* root = source.definition(function.computation.origin(choice.root));
            if (!root || !root->location.known()) {
                context.unplaced(
                    choice,
                    "The computed result has no lexical output in this definition"
                );
                continue;
            }
            const Family* tree = nullptr;
            const tensor_ir::Edit* reorder = nullptr;
            for (const Id member : choice.members) {
                if (auto match = products.find(member); match != products.end())
                    tree = match->second;
                if (auto match = reordered.find(member); match != reordered.end())
                    reorder = match->second;
            }
            if (tree || reorder) {
                if (!tree || choice.topology != gpu::Topology::Fusion) {
                    context.unplaced(choice, "Reassociated operands need a shared source binding");
                    continue;
                }
                if (context.target) {
                    // A calibration or a pin on the smaller cut keeps its
                    // original measurement boundary and site name.
                    const detail::SourceProfile profile(*context.target, *tree);
                    if (profile.requested() || profile.calibrated()) {
                        context.unplaced(choice, "Preserved the calibrated product-tree boundary");
                        continue;
                    }
                }
                Family family{
                    "gpu_product_tree",
                    function.symbol,
                    root->location,
                    {},
                    {},
                    choice.members
                };
                family.choice_ids = tree->choice_ids;
                family.choice_ids.push_back(choice.id);
                family.boundary = reorder ? PhysicalBoundary::Suffix : PhysicalBoundary::Rebound;
                for (Id id : tree->origins)
                    if (std::ranges::find(family.origins, id) == family.origins.end())
                        family.origins.push_back(id);
                for (const auto& candidate : choice.alternatives) {
                    if (!admitted(candidate))
                        continue;
                    const auto& kernel = candidate.launches.front().kernel;
                    if (kernel.program.family != KernelFamily::Gemm
                        || kernel.program.transpose_b
                        || kernel.inputs[0] == kernel.inputs[1])
                        continue;
                    auto combined = render(binding, family, choice, candidate, tree);
                    if (!combined)
                        continue;
                    // Pricing the terminal product alone understates the
                    // work on a combined boundary. An unpriced tree can
                    // still participate by structural gain.
                    combined->cost.reset();
                    family.alternatives.push_back(std::move(*combined));
                    if (reorder) {
                        if (const semantics::Function* body =
                                context.linked_function(function.symbol))
                            price_tree(
                                family,
                                *tree,
                                candidate,
                                options,
                                source.locals(),
                                *body,
                                function,
                                *reorder
                            );
                    } else
                        price_shared_tree(
                            function,
                            *tree,
                            candidate,
                            options,
                            source.locals(),
                            family
                        );
                }
                if (!family.alternatives.empty())
                    result.push_back(std::move(family));
                continue;
            }
            Family family{
                profile_rule(choice, function.computation),
                function.symbol,
                root->location,
                {},
                choice.original,
                choice.members
            };
            family.choice_ids = {choice.id};
            const auto peaks = storage.peaks(choice, options);
            if (peaks && family.original)
                family.original->peak_bytes = peaks->reference;
            for (std::size_t i = 0; i < choice.alternatives.size(); ++i) {
                const auto& candidate = choice.alternatives[i];
                if (!admitted(candidate))
                    continue;
                if (auto alternative = render(binding, family, choice, candidate)) {
                    if (peaks && !candidate.library.empty() && alternative->cost)
                        alternative->cost->peak_bytes = peaks->alternatives[i];
                    family.alternatives.push_back(std::move(*alternative));
                }
            }
            if (!family.alternatives.empty())
                result.push_back(std::move(family));
        }
    }
    return result;
}

} // namespace

Families
implementations(const Context& ctx, std::span<const Family> ssa) {
    return project(ctx, ssa, Projection::All);
}

Families
graph_fusion(const Context& ctx, std::span<const Family> ssa) {
    return project(ctx, ssa, Projection::Regions);
}

Families
standard_ops(const Context& ctx) {
    return project(ctx, {}, Projection::Named);
}

} // namespace proofline::transformation::deploy
