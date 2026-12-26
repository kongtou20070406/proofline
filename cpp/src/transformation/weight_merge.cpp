#include "graph_fusion_source.hpp"
#include "weights.hpp"

#include <algorithm>
#include <utility>
#include <variant>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using frozen::Binary;
using frozen::Literal;
using frozen::Negate;
using frozen::Operator;
using frozen::Port;
using frozen::Read;
using frozen::Shift;
using frozen::Transpose;

std::string
tuple(const std::vector<std::string>& values) {
    std::string result = "(";
    for (const auto& value : values) {
        if (result.size() > 1)
            result += " ";
        result += value + ",";
    }
    return result + ")";
}

// Bind the recipe to a static receiver or a live snapshot without changing
// its arithmetic. Registration names are always relative to the owning model.
struct Builder {
    bool fixed;
    const std::string& owner;
    std::vector<std::string> tensors, config, guards, values;
    std::string code;
    std::size_t variables{};

    std::string
    operator()(const Read& read) {
        const std::string name = owner + "." + read.member;
        if (fixed)
            return name;
        if (read.port == Port::Configuration) {
            guards.push_back("type(" + name + ") in (int, float)");
            config.push_back(name);
            return "config[" + std::to_string(config.size() - 1) + "]";
        }
        if (read.port == Port::Matrix)
            guards.push_back(name + ".ndim == 2");
        else if (read.port == Port::Scalar)
            guards.push_back(name + ".ndim <= 1 and " + name + ".numel() == 1");
        const auto it = std::ranges::find(tensors, name);
        const auto index = it - tensors.begin();
        if (it == tensors.end())
            tensors.push_back(name);
        return "tensors[" + std::to_string(index) + "]";
    }

    std::string
    operator()(const Literal& literal) const {
        return literal.number;
    }

    std::string
    operator()(Transpose transpose) const {
        return values.at(transpose.value) + ".T";
    }

    std::string
    operator()(Negate negate) const {
        return "(-" + values.at(negate.value) + ")";
    }

    std::string
    emit(const std::string& expression) {
        const auto name = "v" + std::to_string(variables++);
        code += "    " + name + " = " + expression + "\n";
        return name;
    }

    std::string
    operator()(const Binary& binary) {
        const auto& a = values.at(binary.left);
        const auto& b = values.at(binary.right);
        switch (binary.op) {
        case Operator::Add:
            return emit(a + " + " + b);
        case Operator::Subtract:
            return emit(a + " - " + b);
        case Operator::Product:
            return emit(a + " @ " + b);
        case Operator::Multiply:
            return emit(a + " * " + b);
        case Operator::Divide:
            return emit(a + " / " + b);
        case Operator::ScaleBias:
            return emit("None if " + a + " is None else " + a + " * " + b);
        case Operator::AddBias:
            return emit(
                a
                + " if "
                + b
                + " is None else "
                + b
                + " if "
                + a
                + " is None else "
                + a
                + " + "
                + b
            );
        }
        std::unreachable();
    }

    std::string
    operator()(const Shift& shift) {
        const std::string outer = shift.bias ? values.at(*shift.bias) : "None";
        const auto& inner = values.at(shift.input);
        return emit(
            outer
            + " if "
            + inner
            + " is None else @P@torch.nn.functional.linear("
            + inner
            + ", "
            + values.at(shift.weight)
            + ", "
            + outer
            + ")"
        );
    }
};

std::string
helpers(const frozen::Merge& merge, const std::string& owner, bool fixed, const std::string& key) {
    Builder builder{fixed, owner};
    for (const auto& step : merge.recipe.steps)
        builder.values.push_back(std::visit(builder, step));
    const std::string build = "@P@" + key;
    std::string code = "def " + build + "_build(" + (fixed ? owner : "tensors, config") + "):\n";
    code += builder.code;
    code += "    return "
            + builder.values.at(merge.weight)
            + ", "
            + (merge.bias ? builder.values.at(*merge.bias) : "None")
            + "\n\n";
    if (fixed)
        return code;
    code += "def " + build + "(" + owner + "):\n";
    std::string layers;
    for (const auto& slot : merge.recipe.modules) {
        const std::string module = owner + "." + slot;
        code += "    if type(" + module + ") is not @P@torch.nn.Linear:\n        return None\n";
        layers += ", " + module;
    }
    code += "    if not @P@eligible(" + owner + layers + "):\n        return None\n";
    for (const auto& slot : merge.recipe.absent)
        code += "    if " + owner + "." + slot + " is not None:\n        return None\n";
    for (const auto& check : builder.guards)
        code += "    if not (" + check + "):\n        return None\n";
    code += "    return @P@cached(\n        " + owner + ", '" + key + "', " + build + "_build,\n";
    code += "        " + tuple(builder.tensors) + ", " + tuple(builder.config) + ",\n    )\n";
    return code;
}

} // namespace

std::optional<Family>
bind(
    const Context& context,
    const Body& body,
    const frozen::Plan& plan,
    const frozen::Merge& merge
) {
    const auto& owner = body.function.parameters.front();
    const auto span = body.at(plan.root).location;
    const auto* tensor = context.tensor_function(body.function.symbol);
    if (!span.known() || !tensor)
        return {};
    const graph_fusion::Source source(context, body.function, *tensor);
    graph_fusion::Invocation cut{plan.root, plan.origins, plan.inputs, {}};
    // Stable state reads and constructor-injected layers are guarded by
    // this recipe's entry. Lexical placement handles single evaluation
    // and the ordered original call path when a live module is observed.
    cut.transparent = plan.origins;
    auto binding = source.bind(cut, {&plan.root, 1});
    if (!binding)
        return {};
    const std::string& input = binding->arguments.front();
    const auto site = std::to_string(span.begin);
    const auto key = "affine_" + site + "_" + std::to_string(span.end);
    std::string local = "@P@pair_" + site;
    std::string guard;
    const bool fixed = context.settings.dispatch == Dispatch::Static;
    if (fixed)
        local = "@P@cached(" + owner + ", '" + key + "', @P@" + key + "_build, " + input + ")";
    else {
        const auto wrappers = wrapper_guards(context, body, plan);
        if (!wrappers)
            return {};
        guard = "(" + local + " := @P@" + key + "(" + owner + ")) is not None";
        if (!wrappers->empty())
            guard = *wrappers + " and " + guard;
        if (merge.rank)
            guard = input + ".ndim == " + std::to_string(*merge.rank) + " and " + guard;
    }
    const std::string fast = "@P@torch.nn.functional.linear(" + input + ", *" + local + ")";
    Family result = family(plan, span);
    Alternative& merged = result.alternatives.front();
    auto replacement =
        guard.empty() ? fast
                      : "(" + fast + " if " + guard + " else " + binding->references.front() + ")";
    merged.edits = std::move(binding->edits);
    merged.absorbed_calls = std::move(binding->absorbed_calls);
    merged.edits.push_back(
        {span, graph_fusion::capture_expression(binding->bindings, std::move(replacement))}
    );
    merged.helpers.push_back(
        {span.file, "weights.merge." + key, helpers(merge, owner, fixed, key), {}}
    );
    return result;
}

} // namespace proofline::transformation::deploy::weights_detail
