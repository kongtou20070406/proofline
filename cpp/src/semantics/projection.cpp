#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/operators.hpp"

#include <array>

namespace proofline::semantics {
namespace {

constexpr Id missing = -1;

const Term*
lookup(const Definitions& terms, Id id) {
    const auto it = terms.find(id);
    return it == terms.end() ? nullptr : it->second;
}

bool
rank(const Definitions& terms, Id id, std::size_t n) {
    const Term* term = lookup(terms, id);
    return !term || !term->type.shape || term->type.shape->size() == n;
}

bool
overload(const Term& term, std::string_view name) {
    if (const auto variant = find_option(term, "overload"))
        return *variant == name;
    if (term.op == name || term.target == name)
        return true;
    // Older images stored the overload on the target alone.
    std::string_view target(term.target);
    if (target.starts_with("torch."))
        target.remove_prefix(6);
    return target == name;
}

} // namespace

std::optional<MatrixTranspose>
matrix_transpose(const Term& term, const Definitions& terms) {
    if (term.effect != Effect::Pure || !term.dependencies.empty() || !term.writes.empty())
        return {};
    if (term.inputs.size() == 1) {
        if (term.op == "view" && option(term, "name") == "mT")
            return MatrixTranspose{term.inputs.front(), false};
        if (term.op == "t" || (term.op == "view" && option(term, "name") == "T"))
            return MatrixTranspose{term.inputs.front(), true, 2};
    }
    if (term.op != "transpose" && term.op != "swapaxes" && term.op != "swapdims")
        return {};
    std::array<Id, 3> args;
    const bool axes = term.op == "swapaxes";
    const std::string_view dim0 = axes ? "axis0" : "dim0";
    const std::string_view dim1 = axes ? "axis1" : "dim1";
    if (!bind_operands(term, args, {"input", dim0, dim1}) || args[0] == missing)
        return {};
    const std::optional<double> i = number(terms, term, args[1], dim0);
    const std::optional<double> j = number(terms, term, args[2], dim1);
    if ((i == -2 && j == -1) || (i == -1 && j == -2))
        return MatrixTranspose{args[0], false};
    const Term* source = lookup(terms, args[0]);
    const auto& shape = source && source->type.shape ? source->type.shape : term.type.shape;
    if (shape) {
        const auto rank = static_cast<double>(shape->size());
        if (rank < 2)
            return {};
        const auto penultimate = [&](std::optional<double> axis) {
            return axis == -2 || axis == rank - 2;
        };
        const auto last = [&](std::optional<double> axis) {
            return axis == -1 || axis == rank - 1;
        };
        if ((penultimate(i) && last(j)) || (penultimate(j) && last(i)))
            return MatrixTranspose{args[0], rank == 2, shape->size()};
        return {};
    }
    if (((i == -2 || i == 0) && (j == -1 || j == 1))
        || ((j == -2 || j == 0) && (i == -1 || i == 1)))
        return MatrixTranspose{args[0], true, 2};
    return {};
}

std::optional<MatrixForm>
matrix_form(const Term& term) {
    if (term.op != "matmul" && term.op != "mm" && term.op != "bmm")
        return {};
    if (overload(term, "bmm"))
        return MatrixForm::Bmm;
    return overload(term, "mm") ? MatrixForm::Mm : MatrixForm::Matmul;
}

bool
matrix_product(const Term& term) {
    const auto form = matrix_form(term);
    return form && *form != MatrixForm::Bmm;
}

bool
is_projection(const Term& term) {
    return term.op == "linear" || term.op == "addmm" || matrix_product(term);
}

bool
linear_map(const Term& term, const Computation& computation) {
    if (term.op == "linear")
        return true;
    const ModuleCall* call = computation.call(term.id);
    if (!call || !call->containers.empty() || call->steps.size() != 1)
        return false;
    const ModuleStep* step = computation.step(call->steps.front());
    return step && step->op == "linear";
}

std::optional<Projection>
projection(const Term& term, const Definitions& terms) {
    if (!is_projection(term)
        || term.effect != Effect::Pure
        || term.alias
        || !term.writes.empty()
        || !term.dependencies.empty())
        return {};
    const bool linear = term.op == "linear";
    const bool addmm = term.op == "addmm";
    const bool matrix_only = addmm || matrix_form(term) == MatrixForm::Mm;
    std::array<Id, 6> args;
    if (!bind_operands(term, args))
        return {};
    const Id input = args[addmm ? 1 : 0];
    const Id weight = args[addmm ? 2 : 1];
    if (input == missing
        || weight == missing
        || !rank(terms, weight, 2)
        || (matrix_only && !rank(terms, input, 2)))
        return {};
    const auto unit = [&](Id id, std::string_view key) {
        return (id == missing && !find_option(term, key)) || number(terms, term, id, key) == 1.;
    };
    if (!unit(addmm ? args[3] : missing, "beta")
        || !unit(addmm ? args[4] : missing, "alpha")
        || (!linear && !none(terms, args[addmm ? 5 : 2])))
        return {};
    const Id bias = addmm ? args[0] : linear ? args[2] : missing;
    if (addmm && none(terms, bias))
        return {};
    Projection result{input, weight, {}, !linear, matrix_only};
    if (!none(terms, bias)) {
        if (!rank(terms, bias, 1))
            return {};
        result.bias = bias;
    }
    return result;
}

std::optional<Projection>
projection(const Term& term, const Computation& computation, const Definitions& terms) {
    if (is_projection(term)) {
        auto result = projection(term, terms);
        if (result && result->bias) {
            const auto* bias = computation.state(*result->bias);
            if (bias && bias->absent)
                result->bias.reset();
        }
        return result;
    }
    // A logical container can finish in a Linear but its argument is the
    // input to the whole sequence. Only its computational steps expose
    // the corresponding intermediate and the actual projection.
    if (!linear_map(term, computation))
        return {};
    const ModuleStep& step = *computation.step(computation.call(term.id)->steps.front());
    if (step.effect != Effect::Pure || (step.inputs.size() != 2 && step.inputs.size() != 3))
        return {};
    Projection result{step.inputs[0], step.inputs[1], {}};
    if (step.inputs.size() == 3)
        result.bias = step.inputs[2];
    return result;
}

std::optional<Projection>
state_projection(const Term& term, const Computation& computation, const Definitions& terms) {
    std::optional<Projection> result = projection(term, computation, terms);
    if (!result || (result->bias && !computation.state(*result->bias)))
        return {};
    // Preserve the address of the underlying storage, not a transient
    // transpose object. This also handles double transposition via a local.
    while (!computation.state(result->weight)) {
        const Term* view = lookup(terms, result->weight);
        if (!view)
            return {};
        const auto swap = matrix_transpose(*view, terms);
        if (!swap)
            return {};
        result->weight = swap->input;
        result->transpose = !result->transpose;
    }
    return result;
}

} // namespace proofline::semantics
