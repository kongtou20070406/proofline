#include "proofline/transformation/products.hpp"

#include "bound_types.hpp"
#include "invocation_price.hpp"
#include "machine_chain.hpp"
#include "product_order.hpp"
#include "product_price.hpp"
#include "proofline/transformation/deployment_analysis.hpp"
#include "tensor_projection.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation::products {

bool
always_alternate(const Predicate& predicate) {
    return predicate.fallback == Rule::Alternate
           && std::ranges::all_of(predicate.overrides, [](const auto& row) { return row.second; });
}

std::array<semantics::Term, 2>
Order::terms(const semantics::Definitions& definitions, bool alternate) const {
    // Both calls denote binary products, including calls to a summarized
    // pure leaf. Keep identity on the original terms, never mutate them.
    std::array<semantics::Term, 2> result{*definitions.at(inner), *definitions.at(root)};
    for (auto& term : result) {
        term.op = "matmul";
        term.effect = semantics::Effect::Pure;
    }
    if (alternate) {
        const auto first = first_operands(), last = last_operands();
        result[0].inputs.assign(first.begin(), first.end());
        result[1].inputs.assign(last.begin(), last.end());
        const std::array<semantics::TensorFacts, 2> factors{
            semantics::TensorFacts{definitions.at(first[0])->type},
            semantics::TensorFacts{definitions.at(first[1])->type}
        };
        result[0].type = semantics::infer_tensor(semantics::Term{.op = "matmul"}, factors).type;
    }
    return result;
}

namespace {
using semantics::Id;
using semantics::MatrixForm;
using semantics::Term;
using semantics::ValueType;

// Cost evidence belongs to a deployment offer, not the identity of the
// defining function. A shared definition can save work on several edges.
struct Saving {
    double before{}, after{};
    std::optional<double> saved_us{0.};
    double observations{};
    bool requested{};
    machine::InvocationPrice reference, replacement;

    static void
    observe(machine::InvocationPrice& price, const machine::Variant& variant, std::size_t visits) {
        machine::Cost cost = variant.cost;
        cost.peak_bytes = machine::peak(variant);
        // Leave cost.us unpriced: the IR decision already paired observations,
        // dispatch and hardware estimates. Publish the difference once
        // instead of charging overhead again during joint selection.
        cost.us = 0.;
        price.add(cost, visits);
    }

    Quote
    result(const machine::Target* target) const {
        const auto baseline = reference.mean(), selected = replacement.mean();
        Quote out{gain(target, baseline, selected)};
        if (saved_us && observations)
            out.saving_us = *saved_us / observations;
        out.requested = requested;
        if (baseline.peak_bytes && selected.peak_bytes) {
            out.original = baseline;
            out.cost = selected;
        }
        return out;
    }

    void
    observe(const machine::Decision& decision, std::size_t index, std::size_t calls = 1) {
        const auto& base = decision.variants.front();
        const auto& candidate = decision.variants[index];
        requested |= decision.requested;
        observe(reference, base, calls);
        observe(replacement, candidate, calls);
        observations += calls;
        if (saved_us && base.score_us && candidate.score_us)
            *saved_us += (*base.score_us - *candidate.score_us) * calls;
        else
            saved_us.reset();
    }

    double
    gain(
        const machine::Target* target,
        const machine::Cost& baseline,
        const machine::Cost& selected
    ) const {
        if (target
            && (target->objective == machine::Objective::Memory || target->memory_budget)
            && baseline.peak_bytes
            && selected.peak_bytes
            && *baseline.peak_bytes > *selected.peak_bytes)
            return 1 + std::log2((1 + *baseline.peak_bytes) / (1 + *selected.peak_bytes));
        if (saved_us && *saved_us > 0 && observations)
            return *saved_us
                   / observations
                   / (target && target->launch_us > 0 ? target->launch_us : 1.);
        // In the absence of a machine price, retain one unit for the
        // structural edit plus one for each halving of arithmetic work.
        // This keeps an epilogue-only offer from burying a much bigger win.
        return before > after && after > 0 ? 1 + std::log2(before / after) : 1;
    }
};

} // namespace

Quote
quote(const machine::Decision& decision, std::size_t index, const machine::Target* target) {
    const auto& base = decision.variants.front();
    const auto& candidate = decision.variants.at(index);
    Saving saving{base.cost.work, candidate.cost.work};
    saving.observe(decision, index);
    Quote result = saving.result(target);
    // A lower peak can still win a joint storage budget. Keep unobserved
    // options and latency gains below the selected margin out of a pure
    // latency competition even when the ordinal score would favor them.
    if (!base.score_us || !target)
        return result;
    if (!candidate.score_us) {
        const auto rank = [](const machine::Variant& v) {
            return std::tuple{v.cost.work, v.cost.bytes, v.cost.launches};
        };
        const double unit = target->launch_us > 0 ? target->launch_us : 1.;
        double loss = 0., ordinal = 1.;
        for (const auto& other : decision.variants) {
            if (other.score_us)
                loss = std::max(loss, (*other.score_us - *base.score_us) / unit);
            else if (other.legal && rank(other) < rank(candidate))
                ++ordinal;
        }
        result.gain = -loss - ordinal;
    } else if (
        target->objective == machine::Objective::Latency
        && !(base.measured_us && candidate.measured_us)
        && *base.score_us > 0.
        && *candidate.score_us <= *base.score_us
        && *candidate.score_us
               >= *base.score_us * (1. - machine::required_gain(*target, base, candidate))
    ) {
        const double gain = (*base.score_us - *candidate.score_us) / *base.score_us;
        result.gain = -(1. + machine::required_gain(*target, base, candidate) - gain);
    }
    return result;
}

Quote
quote(const tensor_ir::Function& body, const tensor_ir::Edit& edit, const machine::Target* target) {
    const auto key = body.symbol + ":" + std::to_string(edit.before.front());
    for (const auto& decision : body.decisions)
        if (decision.selected && (decision.site == key || decision.site.starts_with(key + "@")))
            return quote(decision, decision.selected, target);
    return Saving{edit.original_work, edit.replacement_work}.result(target);
}

namespace {
using deploy::Analysis;
using deploy::Dispatch;
using semantics::Invocation;

std::optional<MatrixForm>
matrix(const Analysis& analysis, const Term& term) {
    if (term.inputs.size() != 2 || term.alias || !term.writes.empty() || !term.dependencies.empty())
        return {};
    if (term.effect == semantics::Effect::Pure)
        if (const auto form = semantics::matrix_form(term))
            return form;
    // The inliner can withdraw its trial when shapes are symbolic. A pure
    // leaf that is itself one ordered product still has a useful summary.
    if (!tensor_ir::detail::direct(term))
        return {};
    const auto* fn = analysis.function(term.target);
    if (!fn || fn->parameters.size() != 2 || !tensor_ir::detail::leaf(*fn))
        return {};
    std::vector<Id> parameters;
    std::optional<MatrixForm> product;
    for (const Term& op : fn->terms) {
        if (op.op == "argument")
            parameters.push_back(op.id);
        else if (op.op != "return") {
            if (op.id != fn->outputs.front() || parameters.size() != 2 || op.inputs != parameters)
                return {};
            product = semantics::matrix_form(op);
        }
    }
    return product;
}

bool
concrete(const ValueType& type, Axes& axes) {
    if (!type.shape || type.shape->size() < 2)
        return false;
    axes.clear();
    for (const auto& text : *type.shape) {
        compiler::Dimension n{};
        const auto end = text.data() + text.size();
        const auto [pos, error] = std::from_chars(text.data(), end, n);
        if (pos != end || error != std::errc{})
            return false;
        axes.push_back(n);
    }
    return true;
}

struct Environments {
    std::span<const Invocation> visits;
    std::vector<semantics::Attributes> bindings;

    void
    bind() {
        if (!bindings.empty())
            return;
        bindings.reserve(visits.size());
        for (const auto& visit : visits)
            bindings.push_back(semantics::edge_bindings(*visit.summary, *visit.edge));
    }
};

// Each use has one input type, specialized on ordinary invocation edges.
// No effect, callee identity or decision of an unrelated region is revisited.
std::optional<Plan>
resolve(
    const Analysis& analysis,
    const semantics::Function& fn,
    const semantics::Definitions& terms,
    Tree tree,
    std::span<const Id> users,
    MatrixForm form,
    Environments& edges,
    bool& open
) {
    const auto* summary = analysis.summary(fn.symbol);
    const auto* target = analysis.target;
    Plan result{
        fn.symbol,
        fn.symbol + ":" + std::to_string(tree.members.front()),
        std::move(tree),
        form,
        true
    };
    const Tree& order = result.tree;
    if (target) {
        const auto pin = target->choices.find(result.site);
        if (pin != target->choices.end() && pin->second == "original") {
            const auto prefix = result.site + "@";
            const auto override = target->choices.lower_bound(prefix);
            if (override == target->choices.end() || !override->first.starts_with(prefix))
                return {};
        }
    }
    const auto& members = order.members;
    for (Id id : members) {
        const auto& term = *terms.at(id);
        if (!tensor_ir::detail::product_types(
                terms.at(term.inputs[0])->type,
                terms.at(term.inputs[1])->type,
                term.type
            ))
            return {};
        if (term.op == "call")
            result.absorbed_calls.push_back(id);
    }
    ShapeKey shapes(order.inputs.size());
    bool symbolic = false;
    const auto rank_ok = [&](std::size_t rank) {
        return form == MatrixForm::Mm ? rank == 2 : form == MatrixForm::Bmm ? rank == 3 : rank >= 2;
    };
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        const Id id = order.inputs[i];
        const auto& type = terms.at(id)->type;
        const auto* known = summary ? summary->invariants.at_use(users[i], id) : nullptr;
        if ((known && known->rank && !rank_ok(*known->rank))
            || (type.shape && !rank_ok(type.shape->size())))
            return {};
        result.rank_two &= known && known->rank == 2;
        symbolic |= !concrete(type, shapes[i]);
    }
    if (!symbolic)
        return {};
    Saving saving;
    BoundTypes types(terms, members);
    std::map<Steps, std::vector<ShapeKey>> hits;
    std::map<ShapeKey, std::size_t> workload;
    bool unresolved = false;
    bool kept = false;
    const auto visit = [&](const Invocation* call, std::size_t edge) {
        if (call)
            types.specialize(edges.bindings[edge]);
        for (std::size_t i = 0; i < shapes.size(); ++i) {
            const Id id = order.inputs[i];
            const auto& term = *terms.at(id);
            if (concrete(types.type(id), shapes[i]))
                continue;
            if (call && term.op == "argument" && term.attributes.contains("name")) {
                const auto& inputs = call->edge->inputs;
                const auto found = inputs.find(term.attributes.at("name"));
                if (found != inputs.end() && concrete(found->second, shapes[i]))
                    continue;
            }
            const auto* use = summary ? summary->refinements.at_use(users[i], id) : nullptr;
            if (!use || !concrete(use->type, shapes[i])) {
                unresolved = true;
                return;
            }
        }
        if (!std::ranges::all_of(shapes, [&](const Axes& shape) {
                return rank_ok(shape.size());
            })) {
            kept = true;
            return;
        }
        auto& visits = workload[shapes];
        const std::size_t limit = std::numeric_limits<std::size_t>::max();
        visits += std::min(limit - visits, call ? call->count : std::size_t{1});
    };
    edges.bind();
    if (edges.visits.empty())
        visit(nullptr, 0);
    for (std::size_t i = 0; i < edges.visits.size(); ++i)
        visit(&edges.visits[i], i);
    // Equal signatures use one interval solve, even if they arise on
    // different edges. Every visit (including source-order hits) counts
    // towards the time and peak of the published selector.
    for (const auto& [signature, visits] : workload) {
        std::vector<machine::Decision> decisions;
        const auto priced = machine::price_linked_chain(
            {target, fn.symbol, decisions},
            analysis.policy,
            order,
            signature
        );
        if (priced.verdict.apply)
            hits[priced.candidate.steps].push_back(signature);
        else
            kept = true;
        saving.before += priced.original_work * visits;
        saving.after +=
            (priced.verdict.apply ? priced.candidate.work : priced.original_work) * visits;
        if (!decisions.empty())
            saving.observe(decisions.front(), decisions.front().selected, visits);
        else
            saving.saved_us.reset();
    }
    result.quote = saving.result(target);
    if (!unresolved && !kept && hits.size() == 1) {
        result.selection = Fixed{hits.begin()->first};
        return result;
    }
    if (!unresolved && hits.empty())
        return {};
    const auto dispatch = analysis.settings.dispatch;
    if (dispatch == Dispatch::Multiversion && !hits.empty()) {
        Linked linked;
        for (auto& [steps, keys] : hits)
            linked.groups.push_back({steps, std::move(keys)});
        if (unresolved)
            result.quote = Quote{result.quote.gain};
        result.selection = std::move(linked);
        return result;
    }
    const auto rotation = order.rotation();
    if (!rotation) {
        open = unresolved || dispatch == Dispatch::Adaptive;
        return {};
    }
    if (dispatch != Dispatch::Adaptive && hits.empty()) {
        auto predicate =
            machine::chain_predicate(target, result.site, analysis.policy, rotation->left);
        if (predicate) {
            if (predicate->fallback == Rule::Original
                && std::ranges::none_of(predicate->overrides, [](const auto& row) {
                       return row.second;
                   }))
                return {};
            if (always_alternate(*predicate) && (form != MatrixForm::Matmul || result.rank_two)) {
                result.selection =
                    Fixed{rotation->left ? Steps{{1, 2}, {0, 3}} : Steps{{0, 1}, {3, 2}}};
                return result;
            }
            result.selection = std::move(*predicate);
        } else
            result.selection = Adaptive{};
    } else
        result.selection = Adaptive{};
    if (dispatch == Dispatch::Static)
        return {};
    // Runtime selection can make a different choice than the finite
    // sample. Keep its ranking evidence separate from a complete price.
    result.quote = Quote{saving.before == 0. ? 1.5 : result.quote.gain};
    return result;
}
} // namespace

Plans
plan(const Analysis& analysis) {
    Plans plans;
    if (!rewrites::admit(rewrites::Rule::Reassociate, analysis.policy).apply)
        return plans;
    for (const auto& fn : analysis.linked.program.functions) {
        const auto* ssa = analysis.tensor_function(fn.symbol);
        if (!ssa)
            continue;
        const auto& terms = analysis.definitions(fn);
        std::unordered_set<Id> settled;
        for (const auto& edit : ssa->edits)
            if (edit.action == tensor_ir::Action::Reassociate)
                settled.insert(edit.before.begin(), edit.before.end());
        for (const auto& family : ssa->product_orders)
            settled.insert(family.members.begin(), family.members.end());
        std::unordered_map<Id, std::size_t> uses;
        for (const auto& block : ssa->blocks) {
            for (const auto& instruction : block.instructions)
                for (Id input : instruction.term.inputs)
                    ++uses[input];
            // Escaping results are uses as well, even in a block with
            // hundreds of independent chains exposed as separate outputs.
            for (Id id : block.outputs)
                ++uses[id];
        }
        Environments edges{analysis.invocations(fn.symbol)};
        for (const auto& block : ssa->blocks) {
            using compiler::detail::ProductLinks;
            std::unordered_map<Id, std::size_t> available;
            std::vector<ProductLinks> topology;
            std::vector<Id> ids;
            std::vector<MatrixForm> forms;
            const auto prior = [&](Id input) -> std::optional<std::size_t> {
                const auto it = available.find(input);
                return it == available.end() ? std::nullopt : std::optional(it->second);
            };
            for (const auto& instruction : block.instructions) {
                const auto& term = instruction.term;
                const auto form = matrix(analysis, term);
                if (!form) {
                    if (term.effect != semantics::Effect::Pure || !term.dependencies.empty())
                        available.clear();
                    continue;
                }
                if (settled.contains(term.id)
                    || !terms.contains(term.id)
                    || terms.at(term.id)->inputs != term.inputs)
                    continue;
                topology.push_back({prior(term.inputs[0]), prior(term.inputs[1])});
                ids.push_back(term.id);
                forms.push_back(*form);
                if (uses[term.id] == 1)
                    available.emplace(term.id, ids.size() - 1);
            }
            if (topology.size() < 2)
                continue;
            std::vector<compiler::detail::ProductSlots> slots(topology.size());
            for (const auto& group : compiler::detail::product_forest(topology)) {
                Tree tree;
                std::vector<Id> users;
                MatrixForm form = forms[group.root];
                for (std::size_t member : group.members) {
                    tree.members.push_back(ids[member]);
                    if (forms[member] != form)
                        form = MatrixForm::Matmul;
                }
                for (const auto& [id, side] : group.leaves) {
                    users.push_back(ids[id]);
                    tree.inputs.push_back(terms.at(ids[id])->inputs[side]);
                }
                tree.original = compiler::detail::source_steps(topology, group, slots);
                bool open = false;
                if (auto candidate =
                        resolve(analysis, fn, terms, std::move(tree), users, form, edges, open)) {
                    plans.push_back(std::move(*candidate));
                    continue;
                }
                // A finite domain supports the complete interval solver.
                // For unbound shapes, keep constant-time binary rotations
                // instead of exporting a cubic solver into the hot path.
                if (!open)
                    continue;
                const auto rotate = [&](std::size_t index, bool left) {
                    const auto& link = topology[index];
                    const auto branch = left ? link.left : link.right;
                    if (!branch)
                        return;
                    const auto child = *branch;
                    const Id root = ids[index], inner = ids[child];
                    const auto& term = *terms.at(root);
                    const auto& nested = terms.at(inner)->inputs;
                    Tree pair =
                        left
                            ? Tree{{root, inner}, {nested[0], nested[1], term.inputs[1]}, {{0, 1}, {3, 2}}}
                            : Tree{
                                  {root, inner},
                                  {term.inputs[0], nested[0], nested[1]},
                                  {{1, 2}, {0, 3}}
                              };
                    const std::array reads =
                        left ? std::array{inner, inner, root} : std::array{root, inner, inner};
                    const auto shared =
                        forms[index] == forms[child] ? forms[index] : MatrixForm::Matmul;
                    if (auto candidate = resolve(
                            analysis,
                            fn,
                            terms,
                            std::move(pair),
                            reads,
                            shared,
                            edges,
                            open
                        ))
                        plans.push_back(std::move(*candidate));
                };
                // Every internal edge is a possible rotation. The sibling
                // remains one input slot even when it is itself a product.
                for (std::size_t index : group.members) {
                    rotate(index, true);
                    rotate(index, false);
                }
            }
        }
    }
    return plans;
}

} // namespace proofline::transformation::products
