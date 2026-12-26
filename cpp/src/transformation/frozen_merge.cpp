#include "frozen_internal.hpp"
#include "proofline/semantics/operators.hpp"
#include "structural_gain.hpp"

#include <algorithm>
#include <ranges>
#include <unordered_set>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using frozen::AffineRecipe;
using frozen::Binary;
using frozen::Literal;
using frozen::Maybe;
using frozen::Negate;
using frozen::Operator;
using frozen::Port;
using frozen::Read;
using frozen::Shift;
using frozen::Transpose;
using frozen::Value;
using semantics::Function;
using semantics::matrix_product;
using semantics::option;
using semantics::Term;

// A missing weight is the identity input. Bias ownership distinguishes an
// original slot from a new vector retained by the composed snapshot.
enum class Bias { Absent, Borrowed, Fresh };

struct Affine {
    semantics::Id input;
    Maybe weight, bias;
    Bias storage{Bias::Absent};
};

bool
sum(const Term& term) {
    return term.op == "add" || term.op == "sub";
}

// Constructor injection is a run-time specialization, not a declaration
// that the incoming field is Linear. The entry must test the actual layer.
bool
injected(const Body& body, const Term& term) {
    if (body.function.owner.empty()
        || body.function.parameters.empty()
        || term.op != "call_method"
        || !term.target.empty()
        || term.inputs.size() != 1
        || term.receiver != body.function.parameters.front()
        || term.attributes.contains("explicit"))
        return false;
    const auto& owner = semantics::receiver_type(body.function);
    const auto* field = body.analysis.member(owner, option(term, "member"));
    const auto* init = body.analysis.modules().method(owner, "__init__");
    return field
           && field->kind == "field"
           && init
           && std::ranges::contains(init->parameters, option(field->attributes, "value"));
}

bool
candidate(const Body& body, const Term& term) {
    return semantics::is_projection(term)
           || semantics::linear_map(term, body.computation)
           || injected(body, term);
}

struct Match {
    const Body& body;
    const Term& root;
    AffineRecipe recipe;
    std::set<Id> origins, frozen_products, frozen_pointwise;
    std::map<Id, bool> compositions;
    std::map<Id, bool> pointwise;
    std::set<Id> bias_products, bias_scales, bias_sums;
    std::size_t products{}, branches{};
    std::optional<std::size_t> rank;

    bool
    require_rank(std::optional<std::size_t> required) {
        if (!required)
            return true;
        if (rank && rank != required)
            return false;
        rank = required;
        return true;
    }

    Match(const Body& body, const Term& root)
        : body(body),
          root(root) {}

    const Term&
    arg(const Term& term, std::size_t i = 0) const {
        return body.at(term.inputs[i]);
    }

    bool
    scalar(const Term& term) const {
        if (term.op == "constant")
            return option(term, "kind") == "int" || option(term, "kind") == "float";
        if (term.op == "member" && option(term, "kind") == "field")
            return true;
        if (const auto* read = body.computation.state(term.id)) {
            const auto& shape = read->type.shape;
            return !read->member.empty()
                   && !read->member.contains("[*]")
                   && (!shape || shape->empty() || (shape->size() == 1 && shape->front() == "1"));
        }
        if (term.op == "neg" && term.inputs.size() == 1)
            return scalar(arg(term));
        if (term.op == "div" || term.op == "mul") {
            if (const auto pair = semantics::binary_operands(body.terms, term))
                return scalar(body.at(pair->front())) && scalar(body.at(pair->back()));
        }
        return false;
    }

    Value
    factor(const Term& term) {
        origins.insert(term.id);
        if (term.op == "constant")
            return recipe.emit(Literal{std::string(option(term, "value"))});
        if (term.op == "member" && option(term, "kind") == "field")
            return recipe.emit(Read{std::string(option(term, "name")), Port::Configuration});
        if (const auto* read = body.computation.state(term.id))
            return recipe.emit(Read{read->member, read->type.shape ? Port::State : Port::Scalar});
        if (term.op == "neg")
            return recipe.emit(Negate{factor(arg(term))});
        const auto pair = *semantics::binary_operands(body.terms, term);
        const auto op = term.op == "div" ? Operator::Divide : Operator::Multiply;
        return recipe.emit(Binary{op, factor(body.at(pair.front())), factor(body.at(pair.back()))});
    }

    Maybe
    slot(Id id, Port role) {
        const auto* state = body.computation.state(id);
        if (!state || state->member.empty() || state->member.contains("[*]"))
            return {};
        if (!state->implicit) {
            origins.insert(id);
            const Term& value = body.at(id);
            if (value.op == "attribute" && value.inputs.size() == 1)
                origins.insert(value.inputs.front());
        }
        if (role == Port::Matrix && state->type.shape && state->type.shape->size() != 2)
            return {};
        return recipe.emit(Read{state->member, state->type.shape ? Port::State : role});
    }

    Maybe
    weight(const Term& term, bool transposed) {
        if (!origins.insert(term.id).second
            && !term.inputs.empty()
            && !body.computation.state(term.id))
            return {};
        if (const auto swap = semantics::matrix_transpose(term, body.terms))
            return weight(body.at(swap->input), !transposed);
        if (matrix_product(term) || sum(term)) {
            const auto pair = semantics::binary_operands(body.terms, term);
            if (!pair)
                return {};
            const bool product = matrix_product(term);
            const bool flip = product && transposed;
            const auto a = weight(body.at((*pair)[flip]), transposed);
            const auto b = weight(body.at((*pair)[!flip]), transposed);
            if (!a || !b)
                return {};
            if (product) {
                ++products;
                frozen_products.insert(term.id);
            } else
                frozen_pointwise.insert(term.id);
            const auto op = product            ? Operator::Product
                            : term.op == "add" ? Operator::Add
                                               : Operator::Subtract;
            return recipe.emit(Binary{op, *a, *b});
        }
        if (term.op == "mul") {
            const auto pair = semantics::binary_operands(body.terms, term);
            if (!pair)
                return {};
            const bool first = scalar(body.at(pair->front()));
            if (!first && !scalar(body.at(pair->back())))
                return {};
            const auto w = weight(body.at((*pair)[first]), transposed);
            if (!w)
                return {};
            frozen_pointwise.insert(term.id);
            return recipe.emit(Binary{Operator::Multiply, *w, factor(body.at((*pair)[!first]))});
        }
        const auto member = slot(term.id, Port::Matrix);
        if (!member || !transposed)
            return member;
        return recipe.emit(Transpose{*member});
    }

    std::optional<Affine>
    operand(const Term& term, Id input, bool transposed) {
        const Term& value = body.at(input);
        if (!transposed
            && value.op != "member"
            && !body.computation.state(value.id)
            && (value.op == "argument"
                || value.block != root.block
                || body.uses(value.id).size() > 1
                || (!candidate(body, value) && !sum(value) && value.op != "mul"))) {
            const auto it = std::ranges::find(term.inputs, input);
            if (it == term.inputs.end())
                return {};
            return Affine{input, {}, {}};
        }
        return read(value, transposed);
    }

    std::optional<Affine>
    read(const Term& term, bool transposed = false) {
        if (term.attributes.contains("starred")
            || term.attributes.contains("unbound_operands")
            || term.effect == semantics::Effect::Write
            || term.block != root.block
            || !origins.insert(term.id).second)
            return {};
        if (const auto swap = semantics::matrix_transpose(term, body.terms)) {
            if (!require_rank(swap->rank))
                return {};
            return operand(term, swap->input, !transposed);
        }
        if (term.op == "mul") {
            const auto pair = semantics::binary_operands(body.terms, term);
            if (!pair)
                return {};
            const bool first = scalar(body.at(pair->front()));
            if (!first && !scalar(body.at(pair->back())))
                return {};
            auto projection = read(body.at((*pair)[first]), transposed);
            if (!projection || !projection->weight)
                return {};
            const auto s = factor(body.at((*pair)[!first]));
            pointwise.emplace(term.id, transposed);
            projection->weight = recipe.emit(Binary{Operator::Multiply, *projection->weight, s});
            projection->bias = recipe.scale_bias(projection->bias, s);
            if (projection->storage != Bias::Absent) {
                bias_scales.insert(term.id);
                projection->storage = Bias::Fresh;
            }
            return projection;
        }
        if (sum(term)) {
            const auto pair = semantics::binary_operands(body.terms, term);
            if (!pair)
                return {};
            auto a = read(body.at(pair->front()), transposed);
            auto b = read(body.at(pair->back()), transposed);
            if (!a || !b || !a->weight || !b->weight || a->input != b->input)
                return {};
            ++branches;
            pointwise.emplace(term.id, transposed);
            const Operator op = term.op == "add" ? Operator::Add : Operator::Subtract;
            a->weight = recipe.emit(Binary{op, *a->weight, *b->weight});
            if (term.op == "sub" && b->bias) {
                b->bias = recipe.scale_bias(b->bias, recipe.emit(Literal{"-1"}));
                if (b->storage != Bias::Absent) {
                    bias_scales.insert(term.id);
                    b->storage = Bias::Fresh;
                }
            }
            a->bias = recipe.add_bias(a->bias, b->bias);
            if (a->storage == Bias::Absent)
                a->storage = b->storage;
            else if (b->storage != Bias::Absent) {
                bias_sums.insert(term.id);
                a->storage = Bias::Fresh;
            }
            return a;
        }
        Maybe w, b;
        Id input;
        if (transposed) {
            // (W @ X.mT).mT is the same map as X @ W.mT. The activation
            // can be batched here, so only the left-hand slot is a matrix.
            if (!matrix_product(term))
                return {};
            const auto pair = semantics::binary_operands(body.terms, term);
            if (!pair)
                return {};
            w = weight(body.at(pair->front()), false);
            input = pair->back();
        } else if (const auto ports = semantics::projection(term, body.computation, body.terms)) {
            input = ports->input;
            if (ports->matrix_only && !require_rank(2))
                return {};
            if (const auto* module = body.computation.step(term.id)) {
                if (module->member.empty() || module->member.contains("[*]"))
                    return {};
                recipe.modules.insert(module->member);
                w = slot(ports->weight, Port::State);
            } else {
                w = weight(body.at(ports->weight), ports->transpose);
            }
            if (ports->bias) {
                b = slot(*ports->bias, Port::State);
                if (!b)
                    return {};
            } else if (const auto* module = body.computation.step(term.id)) {
                recipe.absent.insert(module->member + ".bias");
            } else {
                for (Id operand : term.inputs)
                    if (const auto* state = body.computation.state(operand);
                        state && state->absent) {
                        origins.insert(operand);
                        recipe.absent.insert(state->member);
                    }
            }
        } else if (injected(body, term) && body.analysis.settings.dispatch != Dispatch::Static) {
            const std::string module(option(term, "member"));
            recipe.modules.insert(module);
            input = term.inputs.front();
            w = recipe.emit(Read{module + ".weight"});
            b = recipe.emit(Read{module + ".bias"});
        } else
            return {};
        if (!w)
            return {};
        Bias storage = b ? Bias::Borrowed : Bias::Absent;
        ++products;
        auto inner = operand(term, input, transposed);
        if (!inner)
            return {};
        if (inner->weight) {
            // If y = A x + a and z = B y + b, then the merged bias is B a + b.
            compositions.emplace(term.id, transposed);
            if (inner->storage != Bias::Absent) {
                bias_products.insert(term.id);
                storage = Bias::Fresh;
            }
            if (inner->bias)
                b = recipe.emit(Shift{*inner->bias, *w, b});
            w = recipe.emit(Binary{Operator::Product, *w, *inner->weight});
        }
        inner->weight = w;
        inner->bias = b;
        inner->storage = storage;
        return inner;
    }
};

// A transpose keeps the operand's storage alive until its last consumer.
// Charge a fresh output before releasing inputs, excluding the common
// returned value and pre-existing parameters from the temporary budget.
struct LiveStorage {
    std::unordered_map<Id, Id> last;
    std::unordered_map<Id, double> release;
    double live{}, peak{};

    explicit LiveStorage(const Match& match) {
        for (const Id id : match.origins | std::views::reverse) {
            const auto& term = *match.body.terms.at(id);
            const bool view = term.alias.has_value();
            const Id until = view ? std::max(last[id], id) : id;
            for (const Id arg : term.inputs)
                last[arg] = std::max(last[arg], until);
        }
    }

    void
    evaluate(Id id, double allocation, const machine::Cost& cost) {
        live += allocation;
        peak = std::max(peak, live + cost.peak_bytes.value_or(0.));
        release[last[id]] += allocation;
        live -= release[id];
    }
};

// Price the original products in their actual orientation. The merged
// weight is a *one-time* product; the machine selector amortizes it over
// the deployment's expected reuse rather than charging it per activation.
std::optional<Estimate>
estimate(const Match& match, const Affine& form, const Actuals& actuals) {
    const auto& terms = match.body.terms;
    const auto shape = [&](const Term& term) { return matrix(term, actuals); };
    const auto input = shape(*terms.at(form.input)), output = shape(match.root);
    if (!input || !output || input->rows != output->rows)
        return {};
    const Analysis& analysis = match.body.analysis;
    const auto& target =
        analysis.target ? *analysis.target : machine::nominal(analysis.settings.dtype);
    machine::Cost old, setup;
    const auto product_cost =
        [&](std::size_t rows, std::size_t k, std::size_t cols, std::size_t batch = 1) {
            return machine::gemm(target, rows, k, cols, batch);
        };
    const auto elementwise = [&](std::size_t rows, std::size_t columns, bool add) {
        const double count = static_cast<double>(rows) * columns;
        return machine::estimate(
            target,
            {.work = count, .bytes = (add ? 3. : 2.) * count * target.element_bytes, .launches = 1}
        );
    };
    LiveStorage storage(match);
    const auto evaluate = [&](Id id, Matrix result, const machine::Cost& op) {
        old = machine::sequence(old, op);
        const double n = id == match.root.id ? 0. : static_cast<double>(result.rows) * result.cols;
        storage.evaluate(id, n * target.element_bytes, op);
    };
    for (const Id id : match.origins) {
        const auto& term = *terms.at(id);
        if (match.frozen_pointwise.contains(id) || match.pointwise.contains(id)) {
            const auto y = shape(term);
            if (!y)
                return {};
            const auto operation = elementwise(y->rows, y->cols, sum(term));
            evaluate(id, *y, operation);
            const auto pos = match.pointwise.find(id);
            if (pos == match.pointwise.end())
                setup = machine::sequence(setup, operation);
            else {
                const auto channels = pos->second ? y->rows : y->cols;
                setup = machine::sequence(setup, elementwise(input->cols, channels, sum(term)));
                if (match.bias_scales.contains(id))
                    setup = machine::sequence(setup, elementwise(1, channels, false));
                if (match.bias_sums.contains(id))
                    setup = machine::sequence(setup, elementwise(1, channels, true));
            }
            continue;
        }
        if (!candidate(match.body, term))
            continue;
        const auto x = shape(match.arg(term, semantics::data_slot(term))), y = shape(term);
        if (!x || !y)
            return {};
        // A left-hand weight in W @ X.mT broadcasts over X's leading
        // dimensions. For X @ W.mT those axes are already in x->rows.
        const auto batch = matrix_product(term) && y->rows > x->rows ? y->rows / x->rows : 1;
        const auto original = product_cost(x->rows, x->cols, y->cols, batch);
        evaluate(id, *y, original);
        if (match.frozen_products.contains(id))
            setup = machine::sequence(setup, original);
        else if (const auto it = match.compositions.find(id); it != match.compositions.end()) {
            const auto channels = it->second ? x->rows : y->cols;
            setup = machine::sequence(setup, product_cost(channels, x->cols, input->cols));
            if (match.bias_products.contains(id))
                setup = machine::sequence(setup, product_cost(1, x->cols, channels));
        }
    }
    machine::Cost merged = product_cost(input->rows, input->cols, output->cols);
    merged.setup_us = setup.us;
    old.peak_bytes = storage.peak;
    // Reusing an original bias (e.g. W_base + B @ A) is a reference,
    // while a composed or scaled bias occupies its own cached vector.
    const double width = static_cast<double>(input->cols) + (form.storage == Bias::Fresh);
    merged.retained_bytes = width * output->cols * target.element_bytes;
    merged.peak_bytes = merged.retained_bytes + merged.peak_bytes.value_or(0.);
    return Estimate{old, merged};
}

std::optional<frozen::Plan>
propose(Match& match) {
    auto form = match.read(match.root);
    if (!form || !form->weight || (match.products < 2 && match.frozen_pointwise.empty()))
        return {};
    frozen::Plan plan;
    plan.symbol = match.body.function.symbol;
    plan.root = match.root.id;
    plan.inputs = {form->input};
    plan.rule =
        match.branches > 0 && (!match.compositions.empty() || !match.frozen_products.empty())
            ? "lora_merge"
            : "affine_merge";
    plan.implementation = "cached_linear";
    plan.origins.assign(match.origins.begin(), match.origins.end());
    if (!match.body.composable(plan.origins))
        return {};
    for (const Id output : match.body.function.outputs)
        if (output != match.root.id && match.origins.contains(output))
            return {};
    plan.reason = "Fold frozen affine weights and biases once; retain the live path for training";
    for (const auto& step : match.recipe.steps)
        if (const auto* read = std::get_if<Read>(&step))
            plan.state.push_back(read->member);
    for (const Id id : plan.origins) {
        const Term& term = match.body.at(id);
        const auto* step = match.body.computation.step(id);
        plan.operations.push_back(step ? step->op : term.op);
    }
    if (match.root.type.shape && !match.root.type.shape->empty())
        plan.channels.push_back(match.root.type.shape->back());
    const auto costs =
        per_invocation(match.body.analysis, plan.symbol, plan, [&](const Actuals& actuals) {
            return estimate(match, *form, actuals);
        });
    if (costs) {
        plan.original = costs->baseline;
        plan.cost = costs->cached;
    }
    const auto launches = match.products + match.pointwise.size() + match.frozen_pointwise.size();
    plan.gain = machine::structural_gain(launches, 1., plan.original, plan.cost);
    plan.recipe = frozen::Merge{std::move(match.recipe), *form->weight, form->bias, match.rank};
    return plan;
}

} // namespace

void
merge(const Analysis& context, Bodies& bodies, frozen::Plans& plans) {
    for (const auto& original : context.program.functions) {
        if (original.symbol.ends_with(".__init__") || !context.reachable(original.symbol))
            continue;
        const Body& body = bodies.get(original);
        std::unordered_set<Id> covered;
        for (const Term& term : body.function.terms | std::views::reverse) {
            if (covered.contains(term.id) || (!sum(term) && !candidate(body, term)))
                continue;
            Match match(body, term);
            if (auto plan = propose(match)) {
                covered.insert(match.origins.begin(), match.origins.end());
                plans.push_back(std::move(*plan));
            }
        }
    }
}

} // namespace proofline::transformation::deploy::weights_detail
