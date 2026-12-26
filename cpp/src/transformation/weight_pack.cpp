#include "graph_fusion_source.hpp"
#include "module_observation.hpp"
#include "source_syntax.hpp"
#include "weights.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using semantics::Function;
using semantics::Term;

using Captures = std::span<const std::pair<Id, std::string>>;

const std::string&
captured(Captures captures, Id id, const std::string& fallback) {
    for (const auto& [key, name] : captures)
        if (key == id)
            return name;
    return fallback;
}

// The output layout, transpose pattern and escaping slices are properties
// of the chosen graph cut. Only parameter values and widths belong to the
// receiver. A joint GPU consumer has already checked the complete region.
std::string
request(
    const Context& ctx,
    const Body& body,
    std::span<const ProjectionUse> calls,
    std::string_view input,
    Alternative& plan,
    bool joined,
    const std::vector<std::size_t>& copies,
    Entry entry = Entry::Local,
    Captures receivers = {},
    std::optional<std::size_t> rank = {}
) {
    const bool fixed = ctx.settings.dispatch == Dispatch::Static;
    const auto& first = calls.front();
    const auto& owner = body.function.parameters.front();
    const auto site = first.term->location;
    const auto key = "pack_" + std::to_string(site.begin);
    const auto name = "@P@" + key;
    std::string params, actuals, layers, type_checks, tensors, weights, biases;
    bool explicit_tensors = false, has_bias = false;
    // A standalone pack executes at its first projection. Later aliases
    // may not be bound yet. Address their declared slot on the owner;
    // joint cuts and private alias relocation supply captured receivers.
    const auto address = [&](Id id, const auto& value) {
        const auto& lexical = value.receiver;
        if (entry == Entry::Local
            && !value.member.empty()
            && !value.member.contains("[*]")
            && !lexical.starts_with(owner + ".")) {
            const auto stable = owner + "." + value.member;
            return captured(receivers, id, stable);
        }
        return captured(receivers, id, lexical);
    };
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& item = calls[i];
        const auto n = std::to_string(i);
        const auto bind = [&](const std::string& value, const std::string& param) {
            // Only direct receiver paths are in scope in a cold builder.
            // A local binding (including a dynamic index) travels as an
            // argument and distinguishes the receiver's cached snapshots.
            if (value == "None"
                || (fixed
                    && value.starts_with(owner + ".")
                    && value.find_first_of("[(") == std::string::npos))
                return value;
            actuals += ", " + value;
            params += ", " + param;
            return param;
        };
        std::string weight, bias;
        const semantics::StateRead& read = *body.computation.state(item.ports.weight);
        if (!read.implicit) {
            explicit_tensors = true;
            weight = bind(address(read.id, read), "w" + n);
            bias = item.ports.bias
                       ? bind(
                             address(*item.ports.bias, *body.computation.state(*item.ports.bias)),
                             "b" + n
                         )
                       : "None";
            // A disabled module bias can still be passed explicitly as
            // None. Keep it as a live operand in a reusable snapshot.
            if (!fixed && !item.ports.bias) {
                for (Id id : item.term->inputs)
                    if (const auto* state = body.computation.state(id); state && state->absent)
                        bias = bind(address(id, *state), "b" + n);
            }
        } else {
            const auto& module = *body.computation.step(item.term->id);
            const auto layer = bind(address(item.term->id, module), "layer" + n);
            layers += ", " + layer;
            type_checks +=
                module.attributes.contains("implementation")
                    ? "\n            or not (" + inherited_module(layer, "@P@torch.nn.Linear") + ")"
                    : "\n            or type(" + layer + ") is not @P@torch.nn.Linear";
            weight = layer + ".weight";
            bias = layer + ".bias";
        }
        tensors += weight + ", " + bias + ", ";
        if (!fixed) {
            weight = "tensors[" + std::to_string(i * 2) + "]";
            bias = "tensors[" + std::to_string(i * 2 + 1) + "]";
        }
        if (i) {
            weights += ", ";
            biases += ", ";
        }
        weights += weight + (item.ports.transpose ? ".t()" : "");
        biases += bias;
        if (item.ports.matrix_only)
            rank = 2;
        has_bias |= !fixed || item.ports.bias.has_value();
    }
    const auto build = name + "_build";
    std::string code = "def "
                       + build
                       + "("
                       + (fixed ? owner + params : "tensors, config")
                       + "):\n"
                         "    weights = ("
                       + weights
                       + ")\n";
    if (has_bias) {
        code += "    bias = None\n    biases = (" + biases + ")\n";
        code += R"PY(    if any(b is not None for b in biases):
        bias = @P@torch.cat([b if b is not None else w.new_zeros(w.shape[0])
                             for b, w in zip(biases, weights)])
)PY";
    }
    code += std::string("    return @P@torch.cat(weights), ") + (has_bias ? "bias" : "None");
    if (!joined)
        code += ", tuple(w.shape[0] for w in weights)";
    code += "\n";
    std::string cache_key = "'" + key + "'";
    if (fixed && !params.empty())
        cache_key = "(" + cache_key + params + ")";
    std::string lookup = "@P@cached(owner, " + cache_key + ", " + build;
    if (fixed) {
        lookup += ", x" + params + ")";
    } else {
        lookup += ", tensors, ())";
    }
    code += "\ndef " + name + "(owner, x" + params + "):\n";
    if (!fixed) {
        if (entry == Entry::Local) {
            code += "    if (not @P@eligible(owner"
                    + layers
                    + ")"
                    + type_checks
                    + (rank ? "\n            or x.ndim != " + std::to_string(*rank) : "")
                    + "):\n        return None\n";
        }
        code += "    tensors = (" + tensors + ")\n";
        if (explicit_tensors && entry == Entry::Local) {
            code += "    if (";
            code += "any(w.ndim != 2 for w in tensors[::2])\n"
                    "            or any(b is not None and b.ndim != 1 for b in tensors[1::2])):\n"
                    "        return None\n";
        }
    }
    if (joined) {
        code += "    return @P@torch.nn.functional.linear(x, *" + lookup + ")\n";
    } else {
        code += "    weight, bias, widths = "
                + lookup
                + "\n"
                  "    packed = @P@torch.nn.functional.linear(x, weight, bias)\n";
        if (copies.empty()) {
            code += "    return packed.split(widths, dim=-1)\n";
        } else if (copies.size() == calls.size()) {
            // Return independent, compact tensors. The functional API
            // allocates them, unlike split's views into the packed result.
            code += "    return @P@torch.split_with_sizes_copy(packed, widths, dim=-1)\n";
        } else {
            code += "    parts = packed.split(widths, dim=-1)\n    return (\n";
            for (std::size_t i = 0; i < calls.size(); ++i) {
                code += "        parts[" + std::to_string(i) + "]";
                if (std::ranges::binary_search(copies, i))
                    code += ".clone(memory_format=@P@torch.contiguous_format)";
                code += ",\n";
            }
            code += "    )\n";
        }
    }
    plan.helpers.push_back({site.file, "weights." + key, code});
    return name + "(" + owner + ", " + std::string(input) + actuals + ")";
}

} // namespace

std::optional<Family>
bind(const Context& ctx, const Body& graph, const frozen::Plan& choice, const frozen::Pack& pack) {
    const Function& f = graph.function;
    std::vector<ProjectionUse> calls;
    for (std::size_t i = 0; i < pack.branches.size(); ++i)
        calls.push_back({&graph.at(choice.origins[i]), pack.branches[i]});
    const auto& first = *calls.front().term;
    const Id root = choice.inputs.front();
    const auto& copies = pack.copies;
    Family family = weights_detail::family(choice, first.location);
    Alternative& plan = family.alternatives.front();
    const auto* call = ctx.node(first.location);
    const Node* tuple = ctx.parent(call);
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Term& item = *calls[i].term;
        if (tuple
            && ((tuple->kind != "Tuple" && tuple->kind != "List")
                || tuple->children("elts").size() != calls.size()
                || tuple->children("elts")[i]->location != item.location))
            tuple = nullptr;
    }
    const auto slot = std::to_string(first.location.begin);
    const Term* cat = pack.joined ? &graph.at(choice.root) : nullptr;
    const auto port = std::ranges::find(first.inputs, root);
    if (port == first.inputs.end())
        return {};
    std::string input(syntax::local_operand(ctx, first, port - first.inputs.begin()));
    std::optional<graph_fusion::BoundRegion> binding;
    std::vector<std::pair<Id, std::string>> receivers;
    if (cat && (!tuple || !syntax::contains(cat->location, tuple->location))) {
        // The channel-wise cat may use private intermediate names. Consume
        // their definitions as a single cut only if the projection can
        // account for every occurrence and preserve evaluation order.
        if (const auto* tensor = ctx.tensor_function(f.symbol)) {
            const graph_fusion::Source source(ctx, f, *tensor);
            graph_fusion::Invocation cut{cat->id, family.origins, {root}, {}};
            cut.members.push_back(graph.uses(first.id).front()->id);
            for (const ProjectionUse& item : calls) {
                if (const auto* module = graph.computation.call(item.term->id);
                    module
                    && (module->receiver.find_first_of(".[(") == std::string::npos
                        || source.capture_receiver(item.term->id, cat->id))) {
                    cut.receivers.emplace_back(
                        item.term->id,
                        ctx.prefix(cat->location.file)
                            + "pack_slot_"
                            + std::to_string(item.term->id)
                    );
                }
                for (Id id : item.term->inputs)
                    if (const auto* port = graph.computation.state(id); port && port->absent) {
                        cut.members.push_back(id);
                        cut.transparent.push_back(id);
                    }
                for (Id state : {item.ports.weight, item.ports.bias.value_or(-1)}) {
                    if (state < 0 || !graph.terms.contains(state))
                        continue;
                    cut.members.push_back(state);
                    cut.transparent.push_back(state);
                }
            }
            binding = source.bind(cut, {&cat->id, 1});
            receivers = std::move(cut.receivers);
        }
        if (binding)
            input = binding->arguments.front();
        else
            return {};
    }
    if (input.empty())
        return {};
    const std::string local = "@P@parts_" + slot;
    const auto guards = wrapper_guards(ctx, graph, choice, receivers);
    if (!guards)
        return {};
    auto expression = request(
        ctx,
        graph,
        calls,
        input,
        plan,
        cat != nullptr,
        copies,
        Entry::Local,
        receivers,
        pack.rank
    );
    if (!guards->empty())
        expression = "(" + expression + " if " + *guards + " else None)";
    if (binding) {
        plan.edits = std::move(binding->edits);
        plan.absorbed_calls = std::move(binding->absorbed_calls);
    }
    const bool fixed = ctx.settings.dispatch == Dispatch::Static;
    if (fixed && (cat || (tuple && tuple->kind == "Tuple"))) {
        family.anchor = cat ? cat->location : tuple->location;
        plan.edits.push_back({family.anchor, expression});
    } else if (cat) {
        family.anchor = cat->location;
        const auto indent = ctx.indent(cat->location);
        plan.edits.push_back(
            {cat->location,
             "("
                 + local
                 + " if ("
                 + local
                 + " := "
                 + expression
                 + ") is not None\n"
                 + indent
                 + "    else "
                 + (binding ? binding->references.front() : std::string(ctx.text(cat->location)))
                 + ")"}
        );
    } else if (tuple && tuple->kind == "Tuple") {
        family.anchor = tuple->location;
        const auto indent = ctx.indent(tuple->location);
        plan.edits.push_back(
            {tuple->location,
             "(\n"
                 + indent
                 + "    "
                 + expression
                 + "\n"
                 + indent
                 + "    or ("
                 + std::string(ctx.text(tuple->location))
                 + ")\n"
                 + indent
                 + ")"}
        );
    } else {
        // Bind exactly at the first evaluation, leaving nested consumers,
        // independent statements, comments and the original hook path intact.
        for (std::size_t i = 0; i < calls.size(); ++i) {
            const SourceSpan span = calls[i].term->location;
            const std::string test = i ? local : "(" + local + " := " + expression + ")";
            if (fixed) {
                plan.edits.push_back({span, test + "[" + std::to_string(i) + "]"});
                continue;
            }
            const auto indent = ctx.indent(span);
            plan.edits.push_back(
                {span,
                 "(\n"
                     + indent
                     + "    "
                     + local
                     + "["
                     + std::to_string(i)
                     + "]\n"
                     + indent
                     + "    if "
                     + test
                     + " is not None\n"
                     + indent
                     + "    else "
                     + std::string(ctx.text(span))
                     + "\n"
                     + indent
                     + ")"}
            );
        }
    }
    if (binding && !binding->bindings.empty()) {
        auto& replacement = plan.edits.back().replacement;
        replacement = graph_fusion::capture_expression(binding->bindings, std::move(replacement));
    }
    return family;
}

std::optional<std::string>
packed_result(
    const Context& ctx,
    const Function& f,
    std::span<const Term* const> calls,
    std::vector<Helper>& helpers,
    std::string_view input,
    std::vector<std::string>* requirements,
    Captures receivers
) {
    if (!ctx.settings.frozen
        || f.parameters.empty()
        || calls.empty()
        || !rewrites::pack(calls.size(), ctx.policy).apply)
        return {};
    const Body body(ctx, f);
    std::vector<ProjectionUse> projections;
    projections.reserve(calls.size());
    for (const Term* op : calls) {
        const auto ports = semantics::state_projection(*op, body.computation, body.terms);
        if (!ports
            || (!projections.empty() && ports->input != projections.front().ports.input)
            || op->block != calls.front()->block)
            return {};
        projections.push_back({op, *ports});
    }
    if (input.empty()) {
        const auto& operands = calls.front()->inputs;
        const auto it = std::ranges::find(operands, projections.front().ports.input);
        if (it == operands.end())
            return {};
        input = syntax::local_operand(ctx, *calls.front(), it - operands.begin());
    }
    if (input.empty())
        return {};
    if (requirements && ctx.settings.dispatch != Dispatch::Static) {
        std::string expected;
        bool matrix = false;
        for (const auto& use : projections) {
            const auto& ports = use.ports;
            const auto& weight = *body.computation.state(ports.weight);
            const auto* module = body.computation.step(use.term->id);
            const std::string w =
                module ? captured(receivers, use.term->id, module->receiver) + ".weight"
                       : captured(receivers, weight.id, weight.receiver);
            const std::string width = w + (ports.transpose ? ".shape[1]" : ".shape[0]");
            if (!weight.implicit) {
                requirements->push_back(w + ".ndim == 2");
                for (Id id : use.term->inputs)
                    if (const auto* state = body.computation.state(id); state && state->absent)
                        requirements->push_back(
                            captured(receivers, id, state->receiver) + " is None"
                        );
                if (ports.bias) {
                    const auto& b = captured(
                        receivers,
                        *ports.bias,
                        body.computation.state(*ports.bias)->receiver
                    );
                    requirements->push_back(
                        "("
                        + b
                        + " is None or ("
                        + b
                        + ".ndim == 1 and "
                        + b
                        + ".shape[0] == "
                        + width
                        + "))"
                    );
                }
            }
            matrix |= ports.matrix_only;
            if (expected.empty())
                expected = width;
            else
                requirements->push_back(width + " == " + expected);
            requirements->push_back(
                w
                + (ports.transpose ? ".shape[0]" : ".shape[1]")
                + " == "
                + std::string(input)
                + ".shape[-1]"
            );
        }
        if (matrix)
            requirements->push_back(std::string(input) + ".ndim == 2");
    }
    Alternative binding;
    const auto site = calls.front()->location;
    binding.edits.push_back(
        {site, request(ctx, body, projections, input, binding, true, {}, Entry::Joint, receivers)}
    );
    instantiate(ctx, binding, Entry::Joint);
    for (auto& helper : binding.helpers)
        helpers.push_back(std::move(helper));
    return std::move(binding.edits.front().replacement);
}

} // namespace proofline::transformation::deploy::weights_detail
