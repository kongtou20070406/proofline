#include "tensor_views.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::tensor_ir {
namespace {
using semantics::Shape;
using semantics::Term;
using Name = std::string_view;

std::optional<Id>
volume(std::span<const std::string> shape) {
    Id product = 1;
    for (const std::string& extent : shape) {
        const auto n = semantics::integer(extent);
        if (!n || *n < 0 || (*n && product > std::numeric_limits<Id>::max() / *n))
            return {};
        product *= *n;
    }
    return product;
}

// Trace metadata stores either tuple or list spellings. Read strides in
// logical order; storage offsets are in elements, not bytes.
bool
same_strides(Name strides, std::span<const Id> expected) {
    if (strides.size() < 2 || (strides.front() != '(' && strides.front() != '['))
        return false;
    strides = strides.substr(1, strides.size() - 2);
    for (const Id stride : expected) {
        const auto split = strides.find(',');
        Name item = strides.substr(0, split);
        const auto start = item.find_first_not_of(" \t");
        if (start == Name::npos || semantics::integer(item.substr(start)) != stride)
            return false;
        strides = split == Name::npos ? Name{} : strides.substr(split + 1);
    }
    return strides.empty();
}

bool
dense(const Term& term, bool output = false) {
    if (!term.type.shape)
        return false;
    const auto& attrs = term.attributes;
    if (semantics::option(attrs, output ? "out_contiguous" : "contiguous") == "True")
        return true;
    const Name strides = semantics::option(attrs, output ? "out_strides" : "strides");
    if (strides.empty())
        return false;
    const Shape& shape = *term.type.shape;
    std::vector<Id> expected(shape.size());
    Id step = 1;
    for (std::size_t axis = shape.size(); axis-- > 0;) {
        const auto count = semantics::integer(shape[axis]);
        if (!count || *count < 0 || (*count && step > std::numeric_limits<Id>::max() / *count))
            return false;
        expected[axis] = step;
        step *= *count;
    }
    return same_strides(strides, expected);
}

bool
same_start(const Term& producer, const Term& view) {
    const auto before = semantics::find_option(producer, "out_storage_offset");
    const auto after = semantics::find_option(view, "storage_offset");
    return !before || !after || *before == *after;
}

bool
unit(const Term& t, Name key) {
    const auto value = semantics::find_option(t, key);
    return !value || semantics::number(*value) == 1.;
}

// A trace may describe X as [B*T,K] at the kernel ABI and [B,T,K] in
// the model. Reinterpret an external port only when every use agrees, and
// distinguish matrix orientation from a restoration of the batch axes.
struct Matrix {
    std::size_t index;
    Id x, weight;
    std::optional<Id> bias;
    bool transpose{};
    std::optional<std::size_t> restored{};
};

struct Demand {
    Shape shape;
    std::size_t uses{};
};

struct Projection {
    const Block& input;
    std::unordered_map<Id, std::size_t> index, uses, transposes, restored;
    std::unordered_map<Id, Demand> demands;
    std::vector<Matrix> matrices;

    explicit Projection(const Block& block)
        : input(block) {
        for (std::size_t i = 0; i < block.instructions.size(); ++i) {
            const Term& term = block.instructions[i].term;
            index.emplace(term.id, i);
            for (const Id id : term.inputs)
                ++uses[id];
            if (term.alias && std::ranges::find(term.inputs, *term.alias) == term.inputs.end())
                ++uses[*term.alias];
            for (const Id id : term.writes)
                ++uses[id];
            for (const Id id : term.dependencies)
                ++uses[id];
            if (term.op == "trace_view"
                && term.inputs.size() == 1
                && term.alias == term.inputs.front())
                restored.emplace(term.inputs.front(), i);
        }
        for (const Id id : block.outputs)
            ++uses[id];
        for (std::size_t i = 0; i < block.instructions.size(); ++i)
            collect(i);
    }

    const Term&
    get(Id id) const {
        return input.instructions[index.at(id)].term;
    }

    void
    collect(std::size_t position) {
        const Term& op = input.instructions[position].term;
        const bool bias = op.op == "addmm";
        const bool linear = op.op == "linear";
        if ((!bias && !linear && op.op != "matmul")
            || !op.attributes.contains("trace.input_parents")
            || op.effect != semantics::Effect::Pure
            || op.alias
            || !op.writes.empty()
            || !op.dependencies.empty()
            || !op.type.shape
            || op.type.shape->size() != 2)
            return;
        if (bias ? op.inputs.size() != 3 || !unit(op, "alpha") || !unit(op, "beta")
                 : op.inputs.size() != 2 && !(linear && op.inputs.size() == 3))
            return;
        const Id x = op.inputs[bias ? 1 : 0], w = op.inputs[bias ? 2 : 1];
        if (!index.contains(x) || !index.contains(w))
            return;
        const Term& activation = get(x);
        const Term& weight = get(w);
        if (!activation.type.shape
            || activation.type.shape->size() != 2
            || !weight.type.shape
            || weight.type.shape->size() != 2)
            return;
        const Shape& lhs = *activation.type.shape;
        const Shape& rhs = *weight.type.shape;
        const Shape& y = *op.type.shape;
        if (lhs.front() != y.front()
            || rhs[linear ? 1 : 0] != lhs.back()
            || rhs[linear ? 0 : 1] != y.back())
            return;
        Matrix product{position, x, w, {}};
        if (op.inputs.size() == 3) {
            const Id b = op.inputs[bias ? 0 : 2];
            if (!index.contains(b) || get(b).type.shape != Shape{y.back()})
                return;
            product.bias = b;
        }
        const auto k = semantics::integer(lhs.back());
        if (!linear
            && !weight.alias
            && (weight.op == "parameter" || weight.op == "buffer")
            && k
            && same_strides(semantics::option(weight, "strides"), std::array<Id, 2>{1, *k})) {
            product.transpose = true;
            ++transposes[w];
        }
        matrices.push_back(product);
    }

    void
    restore(Matrix& product) {
        const Term& op = input.instructions[product.index].term;
        // A general addmm has a rank-two contract, unlike Linear.
        if (op.op == "addmm" && !product.transpose)
            return;
        const auto output = restored.find(op.id);
        if (output == restored.end() || uses[op.id] != 1)
            return;
        const Term& view = input.instructions[output->second].term;
        const Term& x = get(product.x);
        if (!view.type.shape
            || view.type.shape->size() < 3
            || view.type.shape->back() != op.type.shape->back()
            || !dense(op, true)
            || !dense(view)
            || !same_start(op, view)
            || !dense(x))
            return;
        const auto dims = std::span<const std::string>(*view.type.shape);
        const auto rows = volume(dims.first(dims.size() - 1));
        if (!rows || rows != semantics::integer(x.type.shape->front()))
            return;
        Shape full = *view.type.shape;
        full.back() = x.type.shape->back();
        if (x.op == "trace_view" && x.inputs.size() == 1 && x.alias == x.inputs.front()) {
            const Id source = x.inputs.front();
            if (!index.contains(source)
                || get(source).type.shape != full
                || !dense(get(source), true)
                || !same_start(get(source), x))
                return;
        } else if (x.op != "argument" || x.alias)
            return;
        auto& demand = demands[product.x];
        if (!demand.uses)
            demand.shape = std::move(full);
        else if (demand.shape != full)
            return;
        ++demand.uses;
        product.restored = output->second;
    }

    void
    apply(Function& fn, std::size_t block_index) {
        for (Matrix& product : matrices) {
            product.transpose &= transposes[product.weight] == uses[product.weight];
            restore(product);
        }
        std::unordered_set<Id> removed;
        for (const Matrix& product : matrices) {
            const bool lift = product.restored && demands.at(product.x).uses == uses.at(product.x);
            if (!product.transpose && !lift)
                continue;
            if (fn.expanded.empty())
                fn.expanded = fn.blocks;
            auto& instructions = fn.expanded[block_index].instructions;
            auto& matrix = instructions[product.index];
            if (product.transpose) {
                if (--transposes.at(product.weight) == 0) {
                    auto& weight = instructions[index.at(product.weight)].term;
                    std::ranges::reverse(*weight.type.shape);
                    weight.attributes.erase("strides");
                    weight.attributes["contiguous"] = "True";
                    if (auto state = fn.computation.states.find(product.weight);
                        state != fn.computation.states.end())
                        state->second.type = weight.type;
                }
                matrix.term.op = "linear";
                matrix.term.inputs = {product.x, product.weight};
                if (product.bias)
                    matrix.term.inputs.push_back(*product.bias);
                matrix.term.attributes.erase("overload");
            }
            if (!lift)
                continue;
            auto& port = instructions[index.at(product.x)];
            if (port.term.op == "argument") {
                port.term.type.shape = demands.at(product.x).shape;
                port.term.attributes.erase("strides");
                port.term.attributes["contiguous"] = "True";
            } else {
                removed.insert(product.x);
                matrix.term.inputs.front() = port.term.inputs.front();
                matrix.origins
                    .insert(matrix.origins.begin(), port.origins.begin(), port.origins.end());
            }
            // Keep the product at the original read, not at a possibly
            // distant use. The restoring view supplies the exported ID.
            auto& view = instructions[*product.restored];
            removed.insert(matrix.term.id);
            matrix.origins.insert(matrix.origins.end(), view.origins.begin(), view.origins.end());
            std::swap(matrix.term.id, view.term.id);
            matrix.term.type = view.term.type;
            matrix.term.attributes.erase("overload");
            matrix.term.attributes.erase("trace.out_strides");
            matrix.term.attributes.erase("trace.out_shape");
        }
        if (!removed.empty())
            std::erase_if(fn.expanded[block_index].instructions, [&](const Instruction& i) {
                return removed.contains(i.term.id);
            });
    }
};
} // namespace

void
project_views(Function& function) {
    for (std::size_t i = 0; i < function.blocks.size(); ++i) {
        const auto& instructions = function.compute_blocks()[i].instructions;
        if (std::ranges::any_of(instructions, [](const Instruction& instruction) {
                return instruction.term.attributes.contains("trace.input_parents")
                       && (instruction.term.op == "matmul"
                           || instruction.term.op == "addmm"
                           || instruction.term.op == "linear");
            }))
            Projection(function.compute_blocks()[i]).apply(function, i);
    }
}
} // namespace proofline::transformation::tensor_ir
