#include "standard_ops.hpp"

#include "dispatch_specialization.hpp"
#include "graph_fusion_binding.hpp"
#include "machine_extent.hpp"
#include "module_observation.hpp"
#include "standard_cost.hpp"

#include <algorithm>
#include <charconv>

namespace proofline::transformation::deploy {
namespace {
namespace gpu = proofline::transformation::graph_fusion;
using tensor_ir::StandardPattern;

// A library implementation and a device implementation use the same
// lexical boundary: one fallback expression, one ordered set of captures,
// and the same removals of private assignments.
struct Module {
    std::string receiver, expected;
    bool custom{}, read_only{};
};

struct Bound {
    SourceSpan location;
    std::vector<Module> modules;
    gpu::BoundRegion region;
    std::vector<std::pair<Id, std::string>> receivers;
    std::string epsilon, scale;
};

std::string
constant(double value) {
    char text[64];
    const auto rendered = std::to_chars(text, text + sizeof(text), value);
    return {text, rendered.ptr};
}

std::optional<Bound>
bind(
    const Context& ctx,
    const gpu::Source& source,
    SourceSpan scope,
    const StandardPattern& pattern
) {
    const auto* root = source.definition(pattern.root);
    if (!root || !root->location.known())
        return {};
    gpu::Invocation request{pattern.root, pattern.members, pattern.inputs, {}};
    request.transparent = pattern.transparent;
    // A subscript or receiver alias is an observable read on the reference
    // path as well as on the accelerated path. Capture it at most once.
    for (const Id call : pattern.modules)
        if (source.capture_receiver(call, pattern.root))
            request.receivers.emplace_back(
                call,
                ctx.prefix(root->location.file) + "module_" + std::to_string(call)
            );
    if (pattern.epsilon && !pattern.numeric_epsilon)
        request.inputs.push_back(*pattern.epsilon);
    if (pattern.scale)
        request.inputs.push_back(*pattern.scale);
    auto region = source.bind(request, {&pattern.root, 1});
    if (!region)
        return {};
    Bound result{root->location, {}, std::move(*region), std::move(request.receivers)};
    const auto receiver = [&](const semantics::Term& module) -> const std::string& {
        for (const auto& [id, name] : result.receivers)
            if (id == module.id)
                return name;
        return module.receiver;
    };
    for (const Id call : pattern.modules) {
        const auto* op = source.definition(call);
        if (!op || op->receiver.empty())
            return {};
        const bool custom = semantics::module_op(op->target).empty();
        result.modules.push_back(
            {receiver(*op),
             module_type(ctx, scope, op->target, &source),
             custom,
             pattern.mutating_gate == call}
        );
        for (const auto& nested : pattern.children)
            if (nested.parent == call)
                result.modules.push_back(
                    {receiver(*op) + "." + nested.member,
                     module_type(ctx, scope, nested.target, &source),
                     true}
                );
    }
    auto& args = result.region.arguments;
    if (pattern.scale) {
        result.scale = std::move(args.back());
        args.pop_back();
    }
    if (pattern.numeric_epsilon) {
        result.epsilon = constant(*pattern.numeric_epsilon);
    } else if (pattern.epsilon) {
        result.epsilon = std::move(args.back());
        args.pop_back();
    } else if (pattern.inherited_epsilon) {
        const auto* helper = source.definition(pattern.inherited_epsilon->call);
        if (!helper || helper->receiver.empty())
            return {};
        result.epsilon = receiver(*helper) + "." + pattern.inherited_epsilon->name;
    }
    return result;
}

std::string
conditional(
    std::string code,
    std::span<const std::string> guards,
    const std::string& original,
    const std::string& indent
) {
    if (guards.empty())
        return code;
    const std::string newline = "\n" + indent + "    ";
    code = "(" + newline + code + newline + "if (";
    for (std::size_t i = 0; i < guards.size(); ++i)
        code += newline + (i ? "    and " : "    ") + guards[i];
    return code + newline + ")" + newline + "else " + original + "\n" + indent + ")";
}

void
module_contract(
    std::vector<std::string>& guards,
    const std::string& receiver,
    const std::string& expected,
    bool inherited = false
) {
    guards.push_back(
        inherited ? inherited_module(receiver, expected) : "type(" + receiver + ") is " + expected
    );
    guards.push_back("not " + module_observation(receiver));
}

std::optional<std::string>
library_call(
    const Context& ctx,
    const gpu::Source& source,
    const StandardPattern& pattern,
    const Bound& bound
) {
    const auto torch = ctx.torch_alias(bound.location.file);
    const auto& args = bound.region.arguments;
    const auto& x = args.front();
    const std::string indent = ctx.indent(bound.location);
    std::vector<std::string> guards;
    if (pattern.key_rank)
        guards.push_back(args[1] + ".ndim == " + std::to_string(*pattern.key_rank));
    if (pattern.rank && pattern.op != "scaled_dot_product_attention")
        guards.push_back(x + ".ndim == " + std::to_string(*pattern.rank));
    if (pattern.gradient_sensitive && !ctx.settings.inference && !ctx.settings.frozen)
        guards.push_back("not " + torch + ".is_grad_enabled()");
    if (!bound.modules.empty())
        guards.push_back("not " + global_observation(torch));
    for (const Module& module : bound.modules) {
        if (module.expected.empty())
            return {};
        module_contract(guards, module.receiver, module.expected);
        if (module.read_only)
            guards.push_back("not " + module.receiver + ".inplace");
    }
    std::string code = torch + ".nn.functional." + pattern.op + "(";
    if (pattern.op != "scaled_dot_product_attention")
        code += x;
    std::string empty_rows;
    if (pattern.op == "rms_norm" || pattern.op == "layer_norm") {
        const bool layer = pattern.op == "layer_norm";
        const std::string suffix = x + ".shape[-" + std::to_string(pattern.trailing_axes) + ":]";
        const std::string weight = args.size() >= 2 ? args[1] : "None";
        // The helper computes the reduction in float32 and rounds *before*
        // scaling. A mixed-dtype native RMSNorm can instead change output dtype.
        if (!layer)
            guards.push_back("hasattr(" + torch + ".nn.functional, 'rms_norm')");
        if (!pattern.numeric_epsilon)
            guards.push_back("isinstance(" + bound.epsilon + ", (int, float))");
        if (pattern.fp32_only)
            guards.push_back(x + ".dtype == " + torch + ".float32");
        for (std::size_t i = 1; i < args.size(); ++i) {
            if (i == 2 && args[1] == args[2])
                continue;
            const auto* operand = source.definition(pattern.inputs[i]);
            if (!operand || operand->op != "parameter")
                guards.push_back("isinstance(" + args[i] + ", " + torch + ".Tensor)");
            guards.push_back(args[i] + ".dtype == " + x + ".dtype");
            guards.push_back(args[i] + ".shape == " + suffix);
        }
        code += ", " + suffix + ", " + weight;
        if (layer && args.size() == 3)
            code += ", " + args[2];
        code += ", eps=" + bound.epsilon;
    } else if (pattern.op == "softmax") {
        code += ", dim=-1";
    } else if (pattern.op == "scaled_dot_product_attention") {
        std::string mask_arg;
        if (args.size() == 4) {
            if (!ctx.settings.inference && !ctx.settings.frozen)
                guards.push_back("not " + torch + ".is_grad_enabled()");
            // A score bias or exclusion vector broadcasts over all queries.
            // Fused SDPA kernels address both trailing mask dimensions.
            const std::string mask = torch + ".atleast_2d(" + args[3] + ")";
            if (pattern.invert_mask) {
                mask_arg = "~" + mask;
                empty_rows = args[3];
            } else {
                guards.push_back("isinstance(" + args[3] + ", " + torch + ".Tensor)");
                guards.push_back(args[3] + ".dtype == " + x + ".dtype");
                mask_arg = mask;
                empty_rows = torch + ".isneginf(" + args[3] + ")";
            }
        }
        if (pattern.rank) {
            std::string rank = "max(" + x + ".ndim, " + args[1] + ".ndim";
            if (args.size() == 4)
                rank += ", " + args[3] + ".ndim";
            guards.push_back(rank + ") == " + std::to_string(*pattern.rank));
        }
        // SDPA's omitted scale is 1/sqrt(d); an unscaled author expression
        // therefore requires an explicit 1.0.
        std::string scale = "1.0";
        if (pattern.scale) {
            scale = bound.scale;
            const auto* term = source.definition(*pattern.scale);
            if (term->op == "argument" || term->op == "member")
                guards.push_back("isinstance(" + scale + ", (int, float))");
            if (pattern.reciprocal) {
                if (term->op != "constant")
                    guards.push_back(scale + " != 0");
                scale = "1.0 / (" + scale + ")";
            }
        }
        const auto close = "\n" + indent + (guards.empty() ? "" : "    ");
        const auto next = close + "    ";
        const bool multiline = !mask_arg.empty() || pattern.scale;
        if (multiline)
            code += next;
        code += x + ", " + args[1] + ", " + args[2] + ",";
        if (!mask_arg.empty())
            code += next + "attn_mask=" + mask_arg + ",";
        code += (multiline ? next : " ") + "dropout_p=0.0, scale=" + scale;
        if (multiline)
            code += "," + close;
        // Explicit softmax of a fully excluded row yields NaN; SDPA itself
        // returns zeros. For a zero-length key the original contraction
        // is an empty sum, also zero. Neither case needs a host sync.
        if (!empty_rows.empty())
            code += ").masked_fill("
                    + next
                    + empty_rows
                    + ".all(dim=-1, keepdim=True), "
                    + torch
                    + ".nan if "
                    + args[1]
                    + ".shape[-2] else 0.0"
                    + close;
    }
    code += ")";
    return conditional(std::move(code), guards, bound.region.references.front(), indent);
}

const StandardPattern*
pattern_for(const tensor_ir::Function& function, const gpu::Choice& choice) {
    const auto it =
        std::ranges::lower_bound(function.patterns, choice.root, {}, &StandardPattern::root);
    return it != function.patterns.end() && it->root == choice.root ? &*it : nullptr;
}

bool
device_implementation(
    const gpu::Binding& binding,
    const gpu::Choice& choice,
    const gpu::Candidate& candidate,
    const StandardPattern& pattern,
    Bound& bound,
    std::optional<std::string>& library,
    Family& family
) {
    const auto& ctx = binding.context;
    const auto& original = binding.original;
    const auto& function = binding.function;
    const auto unplaced = [&](std::string reason) {
        ctx.unplaced(choice, std::move(reason));
        return false;
    };
    const gpu::Kernel& kernel = candidate.launches.front().kernel;
    const bool dynamic = kernel.dynamic_epsilon();
    auto site = gpu::emit_site(
        ctx,
        bound.location.file,
        kernel,
        pattern.op + "_" + std::to_string(bound.location.begin)
    );
    if (!site)
        return unplaced("The selected backend cannot represent the " + pattern.op + " launch ABI");
    auto& variant = family.alternatives.back();
    variant.name = std::string(ctx.settings.kernel_name()) + "." + pattern.op;
    variant.reason = "Bind " + pattern.op + " to a generated inference kernel";
    if (!price_standard(ctx, original.symbol, pattern, &kernel, family))
        return unplaced("An invocation has incompatible " + pattern.op + " geometry");
    variant.absorbed_calls = pattern.absorbed_calls;
    site->span = bound.location;
    site->result = pattern.root;
    site->choice_id = choice.id;
    // A portable export keeps the same named library improvement on CPU
    // and on shapes outside the selected kernel's execution domain.
    if (ctx.settings.backend == Backend::Auto && pattern.modules.empty() && library)
        site->reference = std::move(*library);
    else
        site->reference = std::move(bound.region.references.front());
    site->arguments = std::move(bound.region.arguments);
    site->bindings = std::move(bound.region.bindings);
    if (dynamic) {
        // A helper's epsilon is a live attribute read at this invocation,
        // unlike a caller argument already bound by the shared renderer.
        site->captured = pattern.inherited_epsilon.has_value();
        site->arguments.push_back(std::move(bound.epsilon));
    }
    if (!gpu::bind_module_guards(
            *site,
            variant,
            ctx,
            original,
            function,
            pattern.members,
            bound.receivers
        ))
        return unplaced("The " + pattern.op + " region needs a live module receiver");
    if (ctx.settings.dispatch != Dispatch::Static) {
        for (const Module& module : bound.modules) {
            if (module.custom) {
                if (original.parameters.empty() || module.expected.empty())
                    return unplaced(
                        "The module type of " + module.receiver + " is outside the lexical scope"
                    );
                gpu::observe_module_entry(
                    *site,
                    variant,
                    original.parameters.front(),
                    ctx.settings.allows_training_autograd()
                );
                site->module_guards.push_back(
                    site->alias + "._pl_module(" + module.receiver + ", " + module.expected + ")"
                );
            }
            if (module.read_only)
                site->module_guards.push_back("not " + module.receiver + ".inplace");
        }
    }
    variant.edits = std::move(bound.region.edits);
    variant.edits.push_back({site->span, gpu::capture_expression(*site, site->expression(ctx))});
    variant.devices.push_back(std::move(site));
    return true;
}

} // namespace

std::optional<Family>
bind_standard(
    const gpu::Binding& binding,
    const gpu::Choice& choice,
    bool include_library,
    bool emit_device
) {
    const auto& ctx = binding.context;
    const auto& original = binding.original;
    const auto& source = binding.source;
    const auto* match = pattern_for(binding.function, choice);
    if (!match) {
        ctx.unplaced(choice, "The named computation belongs to another tensor function");
        return {};
    }
    const auto& pattern = *match;
    auto bound = bind(ctx, source, original.location, pattern);
    if (!bound) {
        ctx.unplaced(
            choice,
            "The original bindings of " + pattern.op + " cannot be moved together"
        );
        return {};
    }
    Family
        family{pattern.op, original.symbol, bound->location, {}, choice.original, choice.members};
    family.choice_ids = {choice.id};
    std::optional<std::string> library;
    const gpu::Candidate* device{};
    for (const auto& candidate : choice.alternatives) {
        if (candidate.port_issue) {
            ctx.unplaced(choice, candidate.port_issue->reason());
            continue;
        }
        if (candidate.strategy == gpu::Strategy::Fuse) {
            if (emit_device
                && (!ctx.settings.allows_training_autograd()
                    || (!candidate.launches.empty()
                        && std::ranges::all_of(candidate.launches, [](const gpu::Launch& launch) {
                               return launch.kernel.implementation == gpu::Implementation::Generated
                                      && !launch.prelude.has_value()
                                      && kernels::supports_autograd(launch.kernel.program);
                           }))))
                device = &candidate;
            continue;
        }
        if (candidate.strategy != gpu::Strategy::NamedLibrary)
            continue;
        library = library_call(ctx, source, pattern, *bound);
        if (!library || !include_library)
            continue;
        Alternative& alternative =
            family.alternatives.emplace_back(Alternative::realize(choice, candidate));
        alternative.name = "torch." + pattern.op;
        alternative.edits = bound->region.edits;
        alternative.edits.push_back(
            {bound->location, gpu::capture_expression(bound->region.bindings, *library)}
        );
        alternative.reason = "Expose " + pattern.op + " to PyTorch and downstream graph fusion";
        alternative.absorbed_calls = pattern.absorbed_calls;
        if (!price_standard(ctx, original.symbol, pattern, nullptr, family)) {
            family.alternatives.pop_back();
            library.reset();
            continue;
        }
    }
    if (device) {
        family.alternatives.push_back(Alternative::realize(choice, *device));
        if (!device_implementation(binding, choice, *device, pattern, *bound, library, family))
            family.alternatives.pop_back();
        else
            // The renderer needs the fallback expression first, but the
            // provider order belongs to the physical choice.
            std::ranges::rotate(family.alternatives, family.alternatives.end() - 1);
    }
    if (family.alternatives.empty())
        return {};
    return family;
}

// A matrix projection and a separate column bias form one framework call.
// The planner owns the projection, operand order, transposition and numerical
// policy. Source placement only observes the domain of the substitution.
bool
bind_linear(
    const gpu::Binding& binding,
    const gpu::Candidate& candidate,
    semantics::SourceSpan anchor,
    const std::optional<Product>& product,
    Alternative& result
) {
    const auto& ctx = binding.context;
    const auto& computation = binding.function.computation;
    const auto& launch = candidate.launches.front();
    const auto& kernel = launch.kernel;
    gpu::Invocation request{computation.origin(launch.root), {}, {}, {}, product};
    gpu::logical_call(computation, launch, nullptr, request);
    binding.capture_receivers(request);
    auto bound = binding.source.bind(request, {&request.root, 1});
    if (!bound)
        return {};
    const std::string torch = ctx.torch_alias(anchor.file);
    std::vector<std::string> guards;
    std::vector<std::string> args;
    std::size_t next = 0;
    for (const Id input : kernel.inputs) {
        const auto* port = computation.state(input);
        if (!port || !port->implicit) {
            args.push_back(bound->arguments[next++]);
            continue;
        }
        // A module parameter is read at the bound receiver, not by reading
        // the user expression a second time. Preserve its dispatch on a miss.
        const auto* call = computation.call(port->origin);
        if (!call || call->steps.size() != 1)
            return {};
        const auto* step = computation.step(call->steps.front());
        if (!step)
            return {};
        const auto relative = [&](const std::string& member) {
            return gpu::relative(*call, member, false, request.receivers);
        };
        guards.push_back("not " + global_observation(torch));
        for (const auto& group : call->containers) {
            const std::string receiver = relative(group.receiver);
            const std::string base = torch + ".nn.Sequential";
            module_contract(guards, receiver, base, !group.implementation.empty());
            if (!group.implementation.empty())
                guards.push_back("type(" + receiver + ").__iter__ is " + base + ".__iter__");
            guards.push_back("len(" + receiver + ") == " + std::to_string(group.size));
        }
        for (const auto& wrapper : step->wrappers) {
            auto guard =
                wrapper_check(ctx, binding.original.location, wrapper, relative(wrapper.receiver));
            if (guard.empty())
                return {};
            guards.push_back(std::move(guard));
        }
        const std::string receiver = relative(step->receiver);
        const auto expected =
            module_type(ctx, binding.original.location, step->target, &binding.source);
        if (expected.empty())
            return {};
        module_contract(guards, receiver, expected, step->attributes.contains("implementation"));
        guards.push_back(receiver + ".bias is None");
        args.push_back(relative(port->receiver));
    }
    // A formerly absent explicit port must remain absent. The captured
    // expression also appears in the original call on the opposite path.
    for (; next < bound->arguments.size(); ++next)
        guards.push_back(bound->arguments[next] + " is None");
    const std::string& x = args[0];
    const std::string& w = args[1];
    const std::string& bias = args[2];
    const detail::PortFacts ports(ctx, binding.original.symbol);
    const auto evidence = [&](std::size_t n) -> semantics::RefinedType {
        auto observed = ports.inspect(kernel, n);
        return ctx.settings.dispatch == Dispatch::Static ? std::move(observed.workload)
                                                         : std::move(observed.invariant);
    };
    const auto activation = evidence(0), matrix = evidence(1), column = evidence(2);
    const auto rank = [](const semantics::RefinedType& value) {
        return value.type.shape ? std::optional{value.type.shape->size()} : value.rank;
    };
    if (kernel.rank && rank(activation) != kernel.rank)
        guards.push_back(x + ".ndim == " + std::to_string(*kernel.rank));
    if (rank(matrix) != 2)
        guards.push_back(w + ".ndim == 2");
    if (column.tensor != true)
        guards.push_back("isinstance(" + bias + ", " + torch + ".Tensor)");
    if (rank(column) != 1)
        guards.push_back(bias + ".ndim == 1");
    const auto axis = kernel.program.transpose_b ? 0u : 1u;
    const auto extent = [](const semantics::ValueType& type, std::size_t i) {
        return type.shape && i < type.shape->size() ? machine::axis_extent((*type.shape)[i])
                                                    : std::nullopt;
    };
    const auto channels = extent(matrix.type, axis);
    if (!channels || channels != extent(column.type, 0))
        guards.push_back(bias + ".shape[0] == " + w + ".shape[" + std::to_string(axis) + "]");
    if (column.type.dtype.empty() || column.type.dtype != activation.type.dtype)
        guards.push_back(bias + ".dtype == " + x + ".dtype");
    // Under mixed precision autocast a separate float32 bias can promote
    // the matrix result back to float32. Linear rounds after the bias.
    // Torch 2.2 has the all-devices query but is_autocast_enabled()
    // accepts no device argument there.
    guards.push_back("not " + torch + "._C._is_any_autocast_enabled()");
    std::string code = torch
                       + ".nn.functional.linear("
                       + x
                       + ", "
                       + w
                       + (kernel.program.transpose_b ? "" : ".t()")
                       + ", "
                       + bias
                       + ")";
    code = conditional(std::move(code), guards, bound->references.front(), ctx.indent(anchor));
    result.name = "torch.linear";
    result.reason = "Combine the matrix projection and its column bias in PyTorch";
    result.edits = std::move(bound->edits);
    result.absorbed_calls = std::move(bound->absorbed_calls);
    result.edits.push_back({anchor, gpu::capture_expression(bound->bindings, std::move(code))});
    return true;
}

} // namespace proofline::transformation::deploy
