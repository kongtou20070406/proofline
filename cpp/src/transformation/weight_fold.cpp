#include "graph_fusion_source.hpp"
#include "weights.hpp"
#include <array>
#include <charconv>

#include <algorithm>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using semantics::Term;
using Pair = frozen::FoldPair;

std::string
preparation(bool transpose) {
    std::string prepare;
    prepare += R"py(    weight, bias, mean, var, gamma, beta, _ = tensors
    scale = @P@torch.rsqrt(var + config[0])
    shift = (-mean if bias is None else bias - mean) * scale
    if gamma is not None:
        scale = scale * gamma
        shift = shift * gamma
    if beta is not None:
        shift = shift + beta
    tail = (1,) * (weight.ndim - 2)
)py";
    if (transpose) {
        prepare += R"py(    groups = config[1]
    grouped = weight.unflatten(0, (groups, -1))
    fused = (grouped * scale.view(groups, 1, -1, *tail)).flatten(0, 1)
)py";
    } else {
        prepare += "    fused = weight * scale.view(-1, 1, *tail)\n";
    }
    prepare += "    return fused.to(weight.dtype), shift.to(weight.dtype if bias is None else "
               "bias.dtype)\n";
    return prepare;
}

// A site knows the normalization axis and the exact operation. Share a
// preparation recipe by orientation, but emit only the selected applications.
std::string
fold_call(
    const Context& context,
    std::vector<Helper>& helpers,
    std::size_t file,
    const Pair& pair,
    unsigned keywords = 0
) {
    const bool fixed = context.settings.dispatch == Dispatch::Static;
    const bool transpose = !pair.transposed.empty();
    const std::string build = transpose ? "fold_transpose_build" : "fold_build";
    const std::string config = transpose ? "(norm.eps, layer.groups)" : "(norm.eps,)";
    const std::string tensors = "(layer.weight, layer.bias, norm.running_mean, norm.running_var,\n"
                                "               norm.weight, norm.bias, norm.num_batches_tracked)";
    std::string prepare = "def @P@" + build;
    if (fixed) {
        prepare += "(norm, layer):\n    tensors = " + tensors + "\n    config = " + config + "\n";
    } else {
        prepare += "(tensors, config):\n";
    }
    prepare += preparation(transpose);
    helpers.push_back({file, "weights." + build, prepare, {}});
    std::string name = "fold_" + std::string(pair.layer.substr(pair.layer.rfind('.') + 1));
    if (!fixed && keywords)
        name += "_" + std::to_string(keywords);
    std::string code = "def @P@" + name + "(layer, norm, x, key):\n";
    if (fixed) {
        code += "    weight, bias = @P@cached(norm, key, @P@" + build + ", x, layer)\n";
    } else {
        // Hooks can distinguish positional and keyword calls.
        const std::string reference = std::string("norm(")
                                      + (keywords & 2 ? "input=" : "")
                                      + (keywords & 1 ? "layer(input=x))" : "layer(x))");
        code += "    if (type(layer) is not @P@"
                + std::string(pair.layer)
                + " or type(norm) is not @P@"
                + std::string(pair.norm)
                + "\n"
                  "            or not @P@eligible(norm, layer, norm) or x.ndim != "
                + std::to_string(pair.rank)
                + "\n"
                  "            or norm.running_mean is None or norm.running_var is None\n"
                  "            or layer."
                + (pair.rank == 2 ? "out_features" : "out_channels")
                + " != norm.num_features):\n"
                  "        return "
                + reference
                + "\n"
                  "    tensors = "
                + tensors
                + "\n"
                  "    weight, bias = @P@cached(norm, key, @P@"
                + build
                + ", tensors, "
                + config
                + ")\n";
    }
    if (transpose) {
        code += "    return @P@torch.nn.functional."
                + std::string(pair.transposed)
                + "(x, weight, bias, layer.stride, layer.padding,\n"
                  "            layer.output_padding, layer.groups, layer.dilation)\n";
    } else if (pair.rank == 2) {
        code += "    return @P@torch.nn.functional.linear(x, weight, bias)\n";
    } else {
        code += "    return layer._conv_forward(x, weight, bias)\n";
    }
    helpers.push_back({file, "weights." + name, code, {}});
    return name;
}

std::optional<Family>
sequential(
    const Context& context,
    const frozen::Plan& plan,
    const frozen::Fold& fold,
    const Term& seq
) {
    const Node* call = context.node(seq.location, "Call");
    if (!call)
        return {};
    const std::string count = std::to_string(fold.count);
    std::string name = "Sequential_" + count;
    std::string body;
    std::vector<Helper> helpers;
    std::size_t position{};
    for (std::size_t i = 0; i < fold.count; ++i) {
        const std::string slot = "modules[" + std::to_string(i) + "]";
        if (position < fold.positions.size() && fold.positions[position] == i) {
            const Pair* pair = &fold.operations[position++];
            const auto operation = fold_call(context, helpers, seq.location.file, *pair);
            name += "_" + std::to_string(i) + "_" + operation;
            body += "        input = @P@"
                    + operation
                    + "("
                    + slot
                    + ", modules["
                    + std::to_string(i + 1)
                    + "], input, 'seq_fold_"
                    + std::to_string(i)
                    + "')\n";
            ++i;
        } else {
            body += "        input = " + slot + "(input)\n";
        }
    }

    // Keep every original registered module and state key, including named
    // OrderedDict entries. Only specialize the forwarding path of the container.
    std::string code = "class @P@"
                       + name
                       + "(@P@torch.nn.Sequential):\n"
                         "    def forward(self, input):\n"
                         "        modules = tuple(self._modules.values())\n";
    if (context.settings.dispatch != Dispatch::Static)
        code += "        if len(modules) != "
                + count
                + ":\n"
                  "            return super().forward(input)\n";
    code += body + "        return input\n";
    helpers.push_back({seq.location.file, "weights.fold." + name, code, {}});
    Family result = family(plan, seq.location);
    auto& variant = result.alternatives.front();
    variant.edits.push_back({call->child("func")->location, "@P@" + name});
    variant.helpers = std::move(helpers);
    return result;
}

std::optional<Family>
functional(
    const Context& context,
    const Body& body,
    const frozen::Plan& plan,
    const Pair& pair,
    const frozen::FoldPorts& ports
) {
    const auto* tensor = context.tensor_function(body.function.symbol);
    if (!tensor || body.function.owner.empty() || body.function.parameters.empty())
        return {};
    const auto span = body.at(plan.root).location;
    const auto& owner = body.function.parameters.front();
    const auto& math = body.computation;
    graph_fusion::Invocation cut{plan.root, plan.origins, plan.inputs, {}};
    cut.transparent = plan.origins;
    for (const auto& [unused, id] : ports.options)
        cut.inputs.push_back(id);
    const auto field = [&](std::optional<Id> id) -> std::string {
        if (!id)
            return "None";
        const auto* value = math.state(*id);
        if (!value->implicit) {
            cut.members.push_back(*id);
            cut.transparent.push_back(*id);
        }
        return owner + "." + value->member;
    };
    std::string omitted;
    for (const Id origin : plan.origins)
        for (const Id operand : body.at(origin).inputs)
            if (const auto* read = math.state(operand); read && read->absent)
                omitted += " and " + field(operand) + " is None";
    const auto* layer = math.step(plan.origins.front());
    const auto* norm = math.step(plan.root);
    const std::string module = layer ? owner + "." + layer->member : "";
    const std::string normalizer = norm ? owner + "." + norm->member : "";
    const bool fixed = context.settings.dispatch == Dispatch::Static;
    const auto weight = field(ports.weight);
    const auto bias = !fixed && layer ? module + ".bias" : field(ports.bias);
    const auto mean = field(ports.mean);
    const auto variance = field(ports.variance);
    const auto scale = !fixed && norm ? normalizer + ".weight" : field(ports.scale);
    const auto shift = !fixed && norm ? normalizer + ".bias" : field(ports.shift);
    const graph_fusion::Source source(context, body.function, *tensor);
    auto binding = source.bind(cut, {&plan.root, 1});
    if (!binding)
        return {};
    const auto& input = binding->arguments.front();
    std::array<char, 64> buffer{};
    const auto format = std::to_chars(buffer.data(), buffer.data() + buffer.size(), ports.epsilon);
    const std::string epsilon = norm ? normalizer + ".eps" : std::string(buffer.data(), format.ptr);
    const std::string groups =
        layer && !pair.transposed.empty() ? module + ".groups" : std::to_string(ports.groups);
    const std::string config = "(" + epsilon + ", " + groups + ")";
    const std::string args = "("
                             + weight
                             + ", "
                             + bias
                             + ", "
                             + mean
                             + ", "
                             + variance
                             + ", "
                             + scale
                             + ", "
                             + shift
                             + ", None)";
    const std::string key = "normalize_" + std::to_string(span.begin);
    const std::string helper = "@P@" + key;
    std::string build = "def " + helper;
    if (fixed)
        build += "(" + owner + "):\n    tensors = " + args + "\n    config = " + config + "\n";
    else
        build += "(tensors, config):\n";
    if (ports.transpose)
        build += "    tensors = (tensors[0].t(), *tensors[1:])\n";
    build += preparation(!pair.transposed.empty());
    const std::string cache = "@P@cached("
                              + owner
                              + ", '"
                              + key
                              + "', "
                              + helper
                              + ", "
                              + (fixed ? input : args + ", " + config)
                              + ")";
    std::string fast;
    if (!module.empty() && pair.rank > 2 && pair.transposed.empty()) {
        fast = module + "._conv_forward(" + input + ", *" + cache + ")";
    } else {
        fast = "@P@torch.nn.functional." + ports.op + "(" + input + ", *" + cache;
        if (!module.empty() && !pair.transposed.empty())
            for (const std::string_view name :
                 {"stride", "padding", "output_padding", "groups", "dilation"})
                fast += ", " + module + "." + std::string(name);
        for (std::size_t i = 0; i < ports.options.size(); ++i)
            fast += ", " + ports.options[i].first + "=" + binding->arguments[i + 1];
        fast += ")";
    }
    if (!fixed) {
        const auto wrappers = wrapper_guards(context, body, plan);
        if (!wrappers)
            return {};
        std::string layers;
        std::string checks = wrappers->empty() ? "" : *wrappers + " and ";
        if (layer) {
            layers += ", " + module;
            checks += "type(" + module + ") is @P@" + pair.layer + " and ";
        }
        if (norm) {
            layers += ", " + normalizer;
            checks += "type(" + normalizer + ") is @P@" + pair.norm + " and ";
        }
        checks += "@P@eligible("
                  + owner
                  + layers
                  + ") and "
                  + input
                  + ".ndim == "
                  + std::to_string(pair.rank)
                  + " and "
                  + mean
                  + " is not None and "
                  + variance
                  + " is not None"
                  + omitted;
        fast = "(" + fast + " if " + checks + " else " + binding->references.front() + ")";
    }
    Family result = family(plan, span);
    auto& variant = result.alternatives.front();
    variant.edits = std::move(binding->edits);
    variant.absorbed_calls = std::move(binding->absorbed_calls);
    variant.edits.push_back({span, graph_fusion::capture_expression(binding->bindings, fast)});
    variant.helpers.push_back({span.file, "weights." + key, std::move(build)});
    return result;
}

std::optional<Family>
direct(
    const Context& context,
    const Body& body,
    const frozen::Plan& plan,
    const Term& layer,
    const Term& norm,
    const Pair& pair
) {
    const auto* tensor = context.tensor_function(body.function.symbol);
    if (!tensor)
        return {};
    graph_fusion::Invocation cut{plan.root, plan.origins, plan.inputs, {}};
    cut.transparent = plan.origins;
    const graph_fusion::Source source(context, body.function, *tensor);
    const auto receiver = [&](const Term& term) {
        const auto* module = body.computation.call(term.id);
        // Straight member paths are pure and are read once by the helper.
        // Capture indexed, aliased or factory-produced receivers in lexical
        // order before moving an assignment to an enclosing expression.
        if (module
            && module->receiver.find_first_of(".[(") != std::string::npos
            && !source.capture_receiver(term.id, norm.id))
            return module->receiver;
        const auto name =
            context.prefix(term.location.file) + "fold_slot_" + std::to_string(term.id);
        cut.receivers.emplace_back(term.id, name);
        return name;
    };
    const auto source_layer = receiver(layer);
    const auto source_norm = receiver(norm);
    auto binding = source.bind(cut, {&norm.id, 1});
    if (!binding)
        return {};
    const unsigned keywords =
        layer.attributes.contains("keywords") + 2 * norm.attributes.contains("keywords");
    Family result = family(plan, norm.location);
    auto& variant = result.alternatives.front();
    const auto operation = fold_call(context, variant.helpers, norm.location.file, pair, keywords);
    const auto call = "@P@"
                      + operation
                      + "("
                      + source_layer
                      + ", "
                      + source_norm
                      + ", "
                      + binding->arguments.front()
                      + ", 'fold_"
                      + std::to_string(layer.location.begin)
                      + "')";
    variant.edits = std::move(binding->edits);
    variant.absorbed_calls = std::move(binding->absorbed_calls);
    variant.edits.push_back(
        {norm.location, graph_fusion::capture_expression(binding->bindings, call)}
    );
    return result;
}

} // namespace

std::optional<Family>
bind(const Context& context, const Body& body, const frozen::Plan& plan, const frozen::Fold& fold) {
    const Term& root = body.at(plan.root);
    if (fold.count)
        return sequential(context, plan, fold, root);
    if (fold.ports)
        return functional(context, body, plan, fold.operations.front(), *fold.ports);
    return direct(
        context,
        body,
        plan,
        body.at(plan.origins.front()),
        root,
        fold.operations.front()
    );
}

} // namespace proofline::transformation::deploy::weights_detail
