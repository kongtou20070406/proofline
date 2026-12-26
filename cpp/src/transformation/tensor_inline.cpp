#include "proofline/transformation/tensor_ir.hpp"
#include "tensor_projection.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::tensor_ir {
namespace detail {
using semantics::Effect;
using semantics::Term;

// Inline tensor leaves, not module dispatch. A helper still has one body
// in the semantic program. Its expansion is local to the replacement IR.
bool
leaf(const semantics::Function& function) {
    if (!function.owner.empty()
        || function.outputs.size() != 1
        || function.blocks.size() > 1
        || function.attributes.contains("decorated")
        || function.attributes.contains("async"))
        return false;
    bool result = false;
    for (const Term& term : function.terms) {
        if (term.op == "return")
            continue;
        if (term.effect != Effect::Pure || term.alias || !term.dependencies.empty())
            return false;
        if (term.op == "argument") {
            const auto arg = term.attributes.find("kind");
            if (arg != term.attributes.end()
                && arg->second != "args"
                && arg->second != "posonlyargs")
                return false;
        } else if (classify(term.op) != Operator::Other) {
            result |= term.id == function.outputs.front();
        } else if (term.op != "constant")
            return false;
    }
    return result;
}

bool
direct(const Term& call) {
    return call.op == "call"
           && call.dependencies.empty()
           && call.attributes.empty()
           && !call.alias
           && call.writes.empty()
           && (call.effect == Effect::Pure || call.effect == Effect::Opaque);
}
} // namespace detail

namespace {
using semantics::Term;
using Helpers = std::unordered_map<std::string, const semantics::Function*>;
using Sites = std::unordered_set<Id>;

struct Expansion {
    semantics::Function body;
    std::vector<InlineSite> sites;
};

Expansion
expand(const semantics::Function& fn, const Helpers& helpers, const Sites& selected) {
    Expansion result;
    result.body.symbol = fn.symbol;
    result.body.attributes = fn.attributes;
    result.body.outputs = fn.outputs;
    result.body.blocks = fn.blocks;
    std::unordered_set<Id> declared;
    for (const Term& term : fn.terms)
        declared.insert(term.id);
    Id fresh = 0;
    for (const Term& call : fn.terms) {
        if (!selected.contains(call.id)) {
            result.body.terms.push_back(call);
            continue;
        }
        const semantics::Function& callee = *helpers.at(call.target);
        InlineSite& site = result.sites.emplace_back();
        site.call = call.id;
        site.target = call.target;
        site.requirements = {"same_static_callee", "pure_tensor_dispatch"};
        std::unordered_map<Id, Id> values;
        for (const Term& original : callee.terms) {
            if (original.op == "argument") {
                const Id argument = call.inputs.at(site.arguments.size());
                values.emplace(original.id, argument);
                site.arguments.emplace_back(original.id, argument);
                continue;
            }
            if (original.op == "return")
                continue;
            Term& clone = result.body.terms.emplace_back(original);
            clone.block = call.block;
            if (original.id == callee.outputs.front()) {
                clone.id = call.id;
                if (call.type.shape)
                    clone.type = call.type;
            } else {
                while (declared.contains(fresh))
                    ++fresh;
                clone.id = fresh++;
            }
            for (Id& input : clone.inputs)
                input = values.at(input);
            values.emplace(original.id, clone.id);
            site.results.emplace_back(original.id, clone.id);
        }
    }
    return result;
}

// Reuse, reassociation and fusion all merge provenance. Require a group
// spanning a former call boundary rather than counting a shorter call graph
// as a hardware improvement.
Sites
joint(const Function& function, const std::vector<InlineSite>& sites) {
    Sites profitable;
    std::unordered_map<Id, Id> owner;
    for (const InlineSite& site : sites)
        for (const auto& pair : site.results)
            owner.emplace(pair.second, site.call);
    const auto source = [&](Id id) -> std::optional<Id> {
        if (const auto found = owner.find(id); found != owner.end())
            return found->second;
        return {};
    };
    const auto mark = [&](const std::vector<Id>& ids) {
        const auto first = source(ids.front());
        for (const Id id : ids) {
            const auto next = source(id);
            if (next != first) {
                if (first)
                    profitable.insert(*first);
                if (next)
                    profitable.insert(*next);
            }
        }
    };
    for (const Block& block : function.blocks) {
        for (const Instruction& instruction : block.instructions) {
            mark(instruction.origins);
            if (const auto parent = source(instruction.origins.front()))
                owner.emplace(instruction.term.id, *parent);
        }
    }
    // A module call and a functional operator admit the same joint
    // schedule. Its synthetic state reads belong to the caller, even when
    // the adjacent activation came from an imported helper.
    for (const Block& block : function.compute_blocks())
        for (const Launch& launch : block.launches)
            mark(launch.members);
    // A prepared weight elsewhere can make a slower, smaller tree the
    // first order fitting a joint budget. Keep that cross-helper proposal
    // materializable even if this local decision favored the source.
    for (const auto& family : function.product_orders) {
        const auto& decision = function.decisions.at(family.decision);
        const auto base = machine::peak(decision.variants.front());
        if (std::ranges::any_of(decision.variants, [&](const auto& variant) {
                return variant.legal && variant.pareto && machine::peak(variant) < base;
            }))
            mark(family.members);
    }
    return profitable;
}

Function
optimize_calls(
    const semantics::Modules& modules,
    const semantics::Function& function,
    const Helpers& helpers,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
) {
    Sites selected;
    for (const Term& term : function.terms) {
        if (!detail::direct(term))
            continue;
        const auto it = helpers.find(term.target);
        if (it != helpers.end() && it->second->parameters.size() == term.inputs.size())
            selected.insert(term.id);
    }
    const auto project = [&](const semantics::Function& body) {
        Function result = detail::lower(body, policy, target);
        detail::project(modules, function, result);
        return result;
    };
    if (selected.empty())
        return project(function);
    // A refusal to reorder can be precisely why an inline is withdrawn.
    // Keep that observation even when the restored call now hides the
    // product. The final body owns the decision for any site still visible.
    std::vector<machine::Decision> withdrawn;
    const auto finish = [&](Function result) {
        std::unordered_set<std::string> seen;
        for (const auto& decision : result.decisions)
            seen.insert(decision.site);
        for (auto& decision : withdrawn)
            if (seen.insert(decision.site).second)
                result.decisions.push_back(std::move(decision));
        return result;
    };
    // Restoring a call restores its effect fence. Re-solve only when at
    // least one expansion was withdrawn; the active set strictly shrinks.
    while (!selected.empty()) {
        Expansion expansion = expand(function, helpers, selected);
        Function trial = project(expansion.body);
        selected = joint(trial, expansion.sites);
        if (selected.size() == expansion.sites.size()) {
            trial.inlines = std::move(expansion.sites);
            return finish(std::move(trial));
        }
        for (auto& decision : trial.decisions)
            if (!decision.selected)
                withdrawn.push_back(std::move(decision));
    }
    return finish(project(function));
}
} // namespace

Module
optimize(const semantics::Program& program, const rewrites::RewritePolicy& policy) {
    return optimize(program, policy, nullptr);
}

Module
optimize(
    const semantics::Program& program,
    const rewrites::RewritePolicy& policy,
    const machine::Target* target
) {
    Helpers helpers;
    for (const auto& function : program.functions)
        if (detail::leaf(function))
            helpers.emplace(function.symbol, &function);
    Module result;
    result.functions.reserve(program.functions.size());
    const semantics::Modules modules(program);
    for (const auto& function : program.functions)
        result.functions.emplace_back(optimize_calls(modules, function, helpers, policy, target));
    identify_patterns(modules, policy, result);
    return result;
}

} // namespace proofline::transformation::tensor_ir
