#include "machine_chain.hpp"
#include "product_price.hpp"
#include "source_syntax.hpp"
#include "source_text.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace proofline::transformation::deploy {
namespace {

using semantics::Effect;
using semantics::Term;
using tensor_ir::Action;
using tensor_ir::Edit;
using tensor_ir::InlineSite;
using Ids = std::vector<Id>;

using syntax::assigned;
using syntax::contains;
using syntax::expression;
using syntax::operands;
using syntax::splice;

bool
tensor_expression(const Term& term) {
    // Sharing a folded literal such as -1 in several slices adds host work
    // without removing a single tensor operation.
    const auto kind = term.attributes.find("value_kind");
    return (kind == term.attributes.end() || kind->second != "scalar")
           && tensor_ir::classify(term.op) != tensor_ir::Operator::Other;
}

// A location on an expanded operation still belongs to the helper. Anchor
// its replacement at the caller; a second user can keep the original helper.
struct Definition {
    const Term* term{};
    const InlineSite* site{};
    std::vector<Id> inputs;
    std::vector<const Node*> uses;
};

using Leaves = std::vector<std::string>;

void
publish(Family& family, const products::Quote& price) {
    auto& candidate = family.alternatives.back();
    candidate.gain = price.gain;
    candidate.saving_us = price.saving_us;
    candidate.requested = price.requested;
    if (price.original)
        family.original = price.original;
    candidate.cost = price.cost;
}

class Body {
public:
    Body(const Context& ctx, const semantics::Function& source, const tensor_ir::Function& ssa)
        : ctx_(ctx),
          source_(source),
          ssa_(ssa),
          prefix_(ctx.prefix(source.location.file)),
          original_(ctx.definitions(source)) {
        definitions_.reserve(source.terms.size());
        for (const Term& term : source.terms) {
            definitions_.emplace(term.id, Definition{&term, nullptr, term.inputs, {}});
        }
        for (const auto& site : ssa.inlines)
            expand(site);
        for (const auto& [id, def] : definitions_)
            for (Id input : def.inputs)
                ++uses_[input];
    }

    void propose(Families& out, std::span<const products::Plan> plans);

private:
    const Context& ctx_;
    const semantics::Function& source_;
    const tensor_ir::Function& ssa_;
    const std::string prefix_;
    const semantics::Definitions& original_;
    std::unordered_map<Id, Definition> definitions_;
    std::unordered_map<Id, std::size_t> uses_;

    void expand(const InlineSite& site);
    const Node* occurrence(Id parent, std::size_t index);
    const Node* anchor(Id id) const;
    bool single_load(
        const Node& name,
        const Node* expected,
        const std::unordered_set<const Node*>& removed = {}
    );
    void erase(const Edit& change, Families& out);
    void reuse(Id target, const Ids& duplicates, Families& out);
    void inline_call(const InlineSite& site, Families& out);

    struct Substitution {
        std::unordered_map<Id, std::string> replacements;
        std::unordered_map<Id, std::string> capture;
        std::unordered_map<const Node*, std::string> parameters;
        std::unordered_map<Id, std::string> bindings;
    };

    void bind(const InlineSite& site, Substitution& values, std::span<const Id> consumed = {});
    std::string render(Id id, Substitution& values);
    std::string operand(Id id, std::size_t index, Substitution& values);
    bool
    collect(Id id, const Ids& members, Leaves& leaves, Alternative& result, Substitution& values);
    void reassociate(
        const Ids& members,
        Families& out,
        const Edit* selected,
        const rewrites::ProductOrders* orders
    );
    void dynamic(Families& out, const products::Plan& plan);
};

void
Body::expand(const InlineSite& site) {
    const auto* call = ctx_.node(original_.at(site.call)->location, "Call");
    if (!call)
        return;
    const auto args = call->children("args");
    std::unordered_map<Id, Id> values;
    std::unordered_map<Id, const Node*> formal;
    for (std::size_t i = 0; i < site.arguments.size(); ++i) {
        const auto [parameter, operand] = site.arguments[i];
        values[parameter] = operand;
        formal[parameter] = args[i];
    }
    for (const auto& [old, id] : site.results)
        values[old] = id;
    for (const Term& term : ctx_.function(site.target)->terms) {
        if (term.op == "argument" || term.op == "return")
            continue;
        Definition def{&term, &site, {}, operands(ctx_.node(term.location), term)};
        for (Id input : term.inputs) {
            if (formal.contains(input) && def.inputs.size() < def.uses.size())
                def.uses[def.inputs.size()] = formal.at(input);
            def.inputs.push_back(values.at(input));
        }
        definitions_.insert_or_assign(values.at(term.id), std::move(def));
    }
}

const Node*
Body::occurrence(Id parent, std::size_t index) {
    Definition& def = definitions_.at(parent);
    if (def.uses.empty())
        def.uses = operands(ctx_.node(def.term->location), *def.term);
    return index < def.uses.size() ? def.uses[index] : nullptr;
}

const Node*
Body::anchor(Id id) const {
    const Definition& def = definitions_.at(id);
    return ctx_.node(def.site ? original_.at(def.site->call)->location : def.term->location);
}

bool
Body::single_load(
    const Node& name,
    const Node* expected,
    const std::unordered_set<const Node*>& removed
) {
    if (semantics::local_captured(source_, name.text("id")))
        return false;
    const auto* stmt = ctx_.parent(&name);
    auto stop = source_.location.end;
    if (expected) {
        // A straight-line consumer can replace this same local. Later
        // loads then belong to the result, not the private intermediate.
        const Node* consumer = expected;
        while (consumer && ctx_.parent(consumer) != ctx_.parent(stmt))
            consumer = ctx_.parent(consumer);
        const auto* target = assigned(consumer);
        if (target && target->kind == "Name" && target->text("id") == name.text("id"))
            stop = consumer->location.end;
    }
    for (const Node* use : ctx_.scope(source_).occurrences(name.text("id"))) {
        if (use->location.begin < stmt->location.end
            || use->location.begin >= stop
            || use == expected
            || use->child("ctx")->kind == "Store")
            continue;
        const Node* parent = use;
        while (parent && !removed.contains(parent))
            parent = ctx_.parent(parent);
        if (!parent)
            return false;
    }
    return true;
}

void
Body::erase(const Edit& change, Families& out) {
    // Visit consumers first. The deletions are a single offer, since
    // keeping a consumer after deleting its binding would introduce a
    // reference to an unbound name.
    Alternative alt{"elide"};
    std::unordered_set<const Node*> removed;
    Ids origins;
    SourceSpan anchor;
    for (auto cursor = change.before.rbegin(); cursor != change.before.rend(); ++cursor) {
        const Id id = *cursor;
        const auto it = original_.find(id);
        if (it == original_.end() || !tensor_expression(*it->second))
            continue;
        const Node* value = ctx_.node(it->second->location);
        const Node* stmt = value ? ctx_.parent(value) : nullptr;
        if (!stmt || stmt->child("value") != value)
            continue;
        if (stmt->kind != "Expr") {
            const Node* name = assigned(stmt);
            if (!name || name->kind != "Name" || !single_load(*name, nullptr, removed))
                continue;
        }
        // A dead outer tensor op can still contain a live RNG draw or call.
        if (std::ranges::any_of(source_.terms, [&](const Term& child) {
                return child.effect != Effect::Pure && contains(value->location, child.location);
            }))
            continue;
        removed.insert(stmt);
        for (const Term& term : source_.terms)
            if (contains(value->location, term.location) && ctx_.function(term.target))
                alt.absorbed_calls.push_back(term.id);
        anchor = stmt->location;
        origins.push_back(id);
        alt.edits.push_back(syntax::remove(ctx_, *stmt));
    }
    if (origins.empty())
        return;
    alt.reason = "Unused pure tensor expressions";
    alt.gain = static_cast<double>(origins.size());
    out.push_back({"erase", source_.symbol, anchor, {std::move(alt)}, {}, std::move(origins)});
}

std::string
Body::operand(Id id, std::size_t index, Substitution& values) {
    const auto& def = definitions_.at(id);
    const auto input = def.inputs[index];
    if (def.site && definitions_.at(input).site == def.site)
        return render(input, values);
    const auto* use = occurrence(id, index);
    if (const auto it = values.parameters.find(use); it != values.parameters.end())
        return it->second;
    return expression(ctx_, use);
}

void
Body::bind(const InlineSite& site, Substitution& values, std::span<const Id> consumed) {
    auto [slot, fresh] = values.bindings.try_emplace(site.call);
    if (!fresh)
        return;
    // Expanded matrix factors already account for absorbed actuals. Binding
    // one again would evaluate the very product the optimizer removed.
    const auto args = anchor(site.call)->children("args");
    for (std::size_t i = 0; i < args.size(); ++i) {
        const auto* arg = args[i];
        const Id id = site.arguments[i].second;
        if (arg->kind == "Name"
            || arg->kind == "Constant"
            || std::ranges::find(consumed, id) != consumed.end())
            continue;
        const auto& term = *original_.at(id);
        if (uses_[id] == 1
            && (term.op == "parameter" || term.op == "member")
            && term.effect == Effect::Pure)
            continue;
        // A formal may be used twice, out of order or not at all. Bind
        // complex actuals once in Python's original evaluation order.
        std::string local = prefix_ + "arg_" + std::to_string(arg->location.begin);
        values.parameters.emplace(arg, local);
        slot->second += "(" + local + " := " + expression(ctx_, arg) + "), ";
    }
}

std::string
Body::render(Id id, Substitution& values) {
    if (const auto it = values.replacements.find(id); it != values.replacements.end())
        return it->second;
    const auto& def = definitions_.at(id);
    const auto* site = def.site;
    const auto* node = ctx_.node(def.term->location);
    if (!node)
        return {};
    std::string result;
    if (!site)
        result = expression(ctx_, node);
    else {
        if (site->call == id)
            bind(*site, values);
        const auto syntax = operands(node, *def.term);
        if (syntax.size() != def.inputs.size())
            return {};
        std::vector<TextEdit> edits;
        for (std::size_t i = 0; i < syntax.size(); ++i) {
            if (!syntax[i])
                return {};
            edits.push_back({syntax[i]->location, operand(id, i, values)});
        }
        if (node->kind == "Call" && def.term->target.starts_with("torch.")) {
            // A helper's imports may be private to its defining module.
            const auto* callee = node->child("func");
            edits.push_back(
                {callee->location,
                 ctx_.torch_alias(source_.location.file) + def.term->target.substr(5)}
            );
        }
        result = splice(ctx_, node->location, std::move(edits));
        if (result.empty())
            return {};
        if (site->call == id && !values.bindings.at(id).empty())
            result = "(" + values.bindings.at(id) + result + ")[-1]";
        else if (node->kind != "Call" && node->kind != "Constant")
            result = "(" + result + ")";
        if (site->call != id && uses_[id] > 1)
            values.capture.try_emplace(id, prefix_ + "term_" + std::to_string(id));
    }
    if (const auto it = values.capture.find(id); it != values.capture.end()) {
        values.replacements[id] = it->second;
        return "(" + it->second + " := " + result + ")";
    }
    return result;
}

void
Body::reuse(Id target, const Ids& duplicates, Families& out) {
    if (!tensor_expression(*definitions_.at(target).term))
        return;
    const Node* first = anchor(target);
    if (!first)
        return;
    const auto root = [&](Id id) {
        const auto* site = definitions_.at(id).site;
        return site ? site->call : id;
    };
    const Node* stmt = ctx_.parent(first);
    const Node* binding = assigned(stmt);
    const bool named = root(target) == target
                       && binding
                       && binding->kind == "Name"
                       && stmt->child("value") == first
                       && std::ranges::all_of(duplicates, [&](Id id) {
                              const auto* use = anchor(id);
                              return use
                                     && ctx_.scope(source_).stable(
                                         *binding,
                                         first->location.end,
                                         use->location.begin
                                     );
                          });
    const std::string name = named ? std::string(ctx_.text(binding->location))
                                   : prefix_ + "value_" + std::to_string(target);
    Substitution values;
    std::set<Id> roots;
    if (!named) {
        values.capture[target] = name;
        roots.insert(root(target));
    }
    for (Id id : duplicates) {
        values.replacements[id] = name;
        roots.insert(root(id));
    }
    Alternative alt{"shared"};
    // Nested CSEs compete for the same source span. Sharing sin(relu(x))
    // also removes a relu launch; sharing just relu(x) retains both sins.
    alt.gain = 0;
    for (Id id : duplicates) {
        const auto span = definitions_.at(id).term->location;
        const auto count = std::ranges::count_if(source_.terms, [&](const Term& term) {
            return contains(span, term.location) && tensor_expression(term);
        });
        alt.gain += std::max(1., static_cast<double>(count));
    }
    alt.reason = "Reuse the dominating value in the same effect epoch";
    for (const Id id : roots) {
        const auto* origin = anchor(id);
        std::string replacement = render(id, values);
        if (!origin || replacement.empty())
            return;
        if (const auto* site = definitions_.at(id).site)
            alt.absorbed_calls.push_back(site->call);
        alt.edits.push_back({origin->location, std::move(replacement)});
    }
    if (!named && !values.replacements.contains(target))
        return;
    Ids origins{target};
    origins.insert(origins.end(), duplicates.begin(), duplicates.end());
    out.push_back(
        {"reuse", source_.symbol, first->location, {std::move(alt)}, {}, std::move(origins)}
    );
}

void
Body::inline_call(const InlineSite& site, Families& out) {
    const auto* call = anchor(site.call);
    if (!call)
        return;
    Substitution values;
    std::string value = render(site.call, values);
    if (value.empty() || value == ctx_.text(call->location))
        return;
    Alternative alt{"expanded", {{call->location, std::move(value)}}};
    alt.gain = 0.1;
    alt.reason = "Expose a pure tensor helper to its caller's fusion region";
    alt.absorbed_calls.push_back(site.call);
    out.push_back({"inline", source_.symbol, call->location, {std::move(alt)}, {}, {site.call}});
}

// A chain may span local assignments, not just nested calls. Remove a
// private binding only if its operands can still be read at the new use.
// Otherwise the same statement saves the operands rather than their product.
bool
Body::collect(
    Id id,
    const Ids& members,
    Leaves& leaves,
    Alternative& result,
    Substitution& values
) {
    const auto& def = definitions_.at(id);
    const Node* outer = anchor(id);
    if (!outer || def.inputs.size() != 2)
        return false;
    const auto initial = leaves.size();
    if (def.site)
        bind(*def.site, values, members);
    for (std::size_t i = 0; i < 2; ++i) {
        const Id child = def.inputs[i];
        const Node* use = occurrence(id, i);
        if (!use)
            return false;
        if (std::ranges::find(members, child) == members.end()) {
            std::string value = operand(id, i, values);
            if (value.empty())
                return false;
            leaves.push_back(std::move(value));
            continue;
        }
        const auto start = leaves.size();
        if (!collect(child, members, leaves, result, values))
            return false;
        const Node* inner = anchor(child);
        if (contains(outer->location, inner->location))
            continue;
        const Node* stmt = ctx_.parent(inner);
        const Node* target = assigned(stmt);
        if (!target
            || target->kind != "Name"
            || stmt->child("value") != inner
            || use->kind != "Name"
            || use->text("id") != target->text("id")
            || !single_load(*target, use))
            return false;
        const bool movable = ctx_.scope(source_).movable(inner->location, use->location.begin);
        if (movable)
            result.edits.push_back(syntax::remove(ctx_, *stmt));
        else {
            std::string tuple = "(";
            for (std::size_t j = start; j < leaves.size(); ++j) {
                if (j != start)
                    tuple += ", ";
                tuple += leaves[j];
                leaves[j] = expression(ctx_, use) + "[" + std::to_string(j - start) + "]";
            }
            result.edits.push_back({inner->location, tuple + ")"});
        }
    }
    if (def.site && def.site->call == id && !values.bindings.at(id).empty()) {
        auto& first = leaves[initial];
        first = "(" + values.bindings.at(id) + first + ")[-1]";
    }
    return true;
}

std::string
multiply(std::string_view function, const std::string& lhs, const std::string& rhs) {
    if (function.empty())
        return "(" + lhs + " @ " + rhs + ")";
    return std::string(function) + "(" + lhs + ", " + rhs + ")";
}

void
Body::reassociate(
    const Ids& members,
    Families& out,
    const Edit* selected,
    const rewrites::ProductOrders* orders
) {
    const Id root = members.front();
    const auto& def = definitions_.at(root);
    const Node* origin = anchor(root);
    Alternative common{"product_tree"};
    Leaves leaves;
    Substitution values;
    if (!origin || !collect(root, members, leaves, common, values))
        return;
    std::string function;
    if (!def.site
        && origin->kind == "Call"
        && (def.term->target == "torch.matmul"
            || ((def.term->target == "torch.mm" || def.term->target == "torch.bmm")
                && std::ranges::all_of(members, [&](Id id) {
                       return definitions_.at(id).term->target == def.term->target;
                   }))))
        function = ctx_.text(origin->child("func")->location);

    // Every tree contracts the same ordered occurrences (including aliases).
    // Source captures and removals are shared. Only the product slots differ.
    Family family{"reassociate", source_.symbol, origin->location, {}, {}, members};
    for (const Id id : members)
        if (const auto* site = definitions_.at(id).site)
            common.absorbed_calls.push_back(site->call);
    const auto append = [&](const std::vector<compiler::Edge>& steps,
                            const products::Quote& price,
                            const machine::Variant* extra) {
        if (steps.empty() || leaves.size() != steps.size() + 1)
            return;
        std::vector<std::string> slots;
        slots.reserve(leaves.size() + steps.size());
        slots.insert(slots.end(), leaves.begin(), leaves.end());
        for (const auto& [left, right] : steps)
            slots.push_back(multiply(function, slots.at(left), slots.at(right)));
        std::string replacement = std::move(slots.back());
        if (def.site && def.site->call != root) {
            Substitution bindings = values;
            bindings.replacements[root] = std::move(replacement);
            replacement = render(def.site->call, bindings);
        }
        if (replacement.empty())
            return;
        Alternative& alt = family.alternatives.emplace_back(common);
        if (extra)
            alt.name += "." + extra->name;
        alt.edits.push_back({origin->location, std::move(replacement)});
        alt.reason = extra ? "Trade product latency for temporary storage"
                           : "Materialize the ordered matrix tree selected by tensor SSA";
        publish(family, price);
        // Only the local winner has materialized SSA tensor IDs and shapes.
        // GPU epilogue fusion consumes this spelling and the first offer.
        if (!extra && (!def.site || def.site->call == root)) {
            const auto [left, right] = steps.back();
            family.product = Product{root, std::move(slots[left]), std::move(slots[right])};
        }
    };
    if (selected) {
        append(selected->products, products::quote(ssa_, *selected, ctx_.target), nullptr);
        if (family.alternatives.empty())
            return;
    }
    if (orders) {
        const auto& decision = ssa_.decisions.at(orders->decision);
        for (std::size_t i = 1; i < decision.variants.size(); ++i) {
            const auto& candidate = decision.variants[i];
            if (i != decision.selected && candidate.legal)
                append(
                    orders->plans.at(i).steps,
                    products::quote(decision, i, ctx_.target),
                    &candidate
                );
        }
    }
    if (!family.alternatives.empty())
        out.push_back(std::move(family));
}

std::string
shape_key(const products::ShapeKey& shapes) {
    std::string key;
    for (const auto& shape : shapes) {
        key += key.empty() ? "((" : ", (";
        bool first = true;
        for (const auto axis : shape)
            key += (std::exchange(first, false) ? "" : ", ") + std::to_string(axis);
        key += ")";
    }
    return key + ")";
}

std::string
evaluate(std::string_view function, Leaves slots, const products::Steps& steps) {
    slots.reserve(slots.size() + steps.size());
    for (const auto& [left, right] : steps)
        slots.push_back(multiply(function, slots.at(left), slots.at(right)));
    return std::move(slots.back());
}

void
Body::dynamic(Families& out, const products::Plan& plan) {
    const auto& site = plan.site;
    const auto& tree = plan.tree;
    const auto order = tree.rotation();
    const auto* fixed = std::get_if<products::Fixed>(&plan.selection);
    const bool mm = plan.form == semantics::MatrixForm::Mm;
    const bool bmm = plan.form == semantics::MatrixForm::Bmm;
    const bool matrices = plan.rank_two;
    // Implicit computation slots may have no independent lexical binding.
    // Their physical plans still belong in the source-independent report.
    if (!original_.contains(tree.members.front())
        || !std::ranges::all_of(tree.members, [&](Id id) { return definitions_.contains(id); }))
        return;
    const auto& t = *original_.at(tree.members.front());
    const auto span = t.location;
    Alternative alt{"shape_dispatch"};
    Leaves factors;
    Substitution values;
    if (!collect(t.id, tree.members, factors, alt, values) || factors.size() != tree.inputs.size())
        return;
    alt.absorbed_calls = plan.absorbed_calls;
    alt.gain = plan.quote.gain;
    std::string function;
    if (mm || bmm || t.target == "torch.matmul") {
        const std::string suffix = mm ? ".mm" : bmm ? ".bmm" : ".matmul";
        if (fixed && t.target == "torch" + suffix && anchor(t.id)->kind == "Call")
            function = ctx_.text(anchor(t.id)->child("func")->location);
        else
            function = ctx_.torch_alias(span.file) + suffix;
    }
    if (fixed) {
        alt.name = "product_tree";
        alt.edits.push_back({span, evaluate(function, factors, fixed->steps)});
        alt.reason = "A single matrix tree covers the operand domain";
    } else if (const auto* table = std::get_if<products::Linked>(&plan.selection)) {
        const std::string name = prefix_ + "chain_" + std::to_string(span.begin);
        Leaves args, shapes;
        for (std::size_t n = 0; n < factors.size(); ++n) {
            args.push_back(order ? std::string(1, char('a' + n)) : "x" + std::to_string(n));
            shapes.push_back(args.back() + ".shape");
        }
        const std::string key = "(" + syntax::join(shapes) + ")";
        const std::string parameters = "(" + syntax::join(args) + ")";
        const std::string lookup = name + "_order";
        const bool multiple = table->groups.size() > 1;
        std::string code;
        if (multiple) {
            // A direct table of callables keeps dispatch independent of
            // the number of schedules. The source order is the miss path.
            const auto body = [&](const std::string& label, const products::Steps& steps) {
                return "def "
                       + label
                       + parameters
                       + ":\n    return "
                       + evaluate(function, args, steps)
                       + "\n\n";
            };
            const std::string fallback = name + "_original";
            code += body(fallback, tree.original);
            for (std::size_t i = 0; i < table->groups.size(); ++i)
                code += body(name + "_" + std::to_string(i), table->groups[i].steps);
            code += lookup + " = {\n";
            for (std::size_t i = 0; i < table->groups.size(); ++i)
                for (const auto& shape : table->groups[i].shapes)
                    code +=
                        "    " + shape_key(shape) + ": " + name + "_" + std::to_string(i) + ",\n";
            code += "}.get\n\ndef "
                    + name
                    + parameters
                    + ":\n    return "
                    + lookup
                    + "("
                    + key
                    + ", "
                    + fallback
                    + ")"
                    + parameters
                    + "\n";
        } else {
            const auto& group = table->groups.front();
            code += "def " + name + parameters + ":\n";
            if (group.shapes.size() == 1)
                code += "    if " + key + " == " + shape_key(group.shapes.front());
            else {
                // CPython interns a constant membership set as a frozenset.
                code += "    if " + key + " in {\n";
                for (const auto& shape : group.shapes)
                    code += "        " + shape_key(shape) + ",\n";
                code += "    }";
            }
            code += ":\n        return " + evaluate(function, args, group.steps) + "\n";
            code += "    return " + evaluate(function, args, tree.original) + "\n";
        }
        alt.helpers.push_back({span.file, name, std::move(code)});
        alt.edits.push_back({span, name + "(" + syntax::join(factors) + ")"});
        alt.reason = "Select a precomputed product tree by linked operand shapes";
    } else {
        const bool left = order->left;
        const auto emit =
            [&](bool assoc, const std::string& a, const std::string& b, const std::string& c) {
                return assoc ? multiply(function, multiply(function, a, b), c)
                             : multiply(function, a, multiply(function, b, c));
            };
        std::optional<std::string> predicate;
        const auto* rule = std::get_if<products::Predicate>(&plan.selection);
        const bool unconditional = rule && products::always_alternate(*rule);
        if (rule)
            predicate = machine::render_chain_predicate(*rule, left);
        // The deployment writer interns helpers by file and name.
        // All unprofiled triples share the machine query, including
        // opposite source associations and different operators.
        std::string domain = prefix_ + "chain";
        if (machine::chain_has_profile(ctx_.target, site))
            domain += "_" + std::to_string(span.begin);
        const std::string selector = domain + "_left";
        if (!predicate)
            alt.helpers.push_back(
                {span.file, selector, machine::chain_dispatch(selector, ctx_.target, site)}
            );
        const std::string name = domain
                                 + (matrices && !mm ? "_2d" : "")
                                 + (mm                 ? "_mm"
                                    : bmm              ? "_bmm"
                                    : function.empty() ? "_at"
                                                       : "_matmul")
                                 + (left ? "_lr" : "_rl");
        std::string code = "def " + name + "(a, b, c):\n";
        const std::string original = emit(left, "a", "b", "c");
        // Shared weights collapse leading dimensions into GEMM
        // rows. Distinct per-batch weights increase the batch
        // count instead; conflating these changes the best tree.
        if (!mm && !bmm && !matrices) {
            code += "    if a.ndim < 2 or b.ndim < 2 or c.ndim < 2:\n"
                    "        return "
                    + original
                    + "\n";
            if (unconditional)
                code += "    if not (b.ndim == c.ndim == 2 or "
                        "a.shape[:-2] == b.shape[:-2] == c.shape[:-2]):\n";
            else
                code += "    m, batch = a.shape[-2], 1\n"
                        "    for extent in a.shape[:-2]:\n"
                        "        batch *= extent\n"
                        "    if b.ndim == c.ndim == 2:\n"
                        "        m, batch = m * batch, 1\n"
                        "    elif a.shape[:-2] != b.shape[:-2] or a.shape[:-2] != "
                        "c.shape[:-2]:\n";
            code += "        return " + original + "\n";
        }
        if (unconditional) {
            code += "    return " + emit(!left, "a", "b", "c") + "\n";
        } else {
            if (mm || bmm || matrices)
                code += bmm ? "    m, batch = a.shape[-2], a.shape[0]\n"
                            : "    m, batch = a.shape[-2], 1\n";
            code += "    k, n, p = a.shape[-1], b.shape[-1], c.shape[-1]\n";
            const std::string test = predicate ? *predicate
                                               : (left ? "not " : "")
                                                     + selector
                                                     + "(m, k, n, p, "
                                                     + (left ? "True" : "False")
                                                     + ", batch)";
            code += "    if "
                    + test
                    + ":\n        return "
                    + emit(!left, "a", "b", "c")
                    + "\n    return "
                    + original
                    + "\n";
        }
        alt.helpers.push_back({span.file, name, std::move(code)});
        alt.edits.push_back({span, name + "(" + syntax::join(factors) + ")"});
        alt.reason = "Select the matrix association from varying operand shapes";
    }
    out.push_back(
        {fixed ? "reassociate" : "dynamic_reassociate",
         source_.symbol,
         span,
         {std::move(alt)},
         {},
         tree.members}
    );
    publish(out.back(), plan.quote);
    if (fixed && order) {
        out.back().product =
            order->left
                ? Product{t.id, factors[0], multiply(function, factors[1], factors[2]), order}
                : Product{t.id, multiply(function, factors[0], factors[1]), factors[2], order};
    }
}

void
Body::propose(Families& out, std::span<const products::Plan> plans) {
    std::map<Id, Ids> reuse_groups;
    std::unordered_map<Id, const rewrites::ProductOrders*> orders;
    std::unordered_set<Id> optional_expansions;
    for (const auto& family : ssa_.product_orders) {
        if (ssa_.decisions.at(family.decision).selected)
            orders.emplace(family.members.front(), &family);
        else {
            // This helper was expanded to price an optional product tree.
            // Keeping the original must also keep the original helper call.
            for (const Id member : family.members)
                if (const auto* site = definitions_.at(member).site)
                    optional_expansions.insert(site->call);
            reassociate(family.members, out, nullptr, &family);
        }
    }
    for (const Edit& edit : ssa_.edits) {
        switch (edit.action) {
        case Action::Erase:
            erase(edit, out);
            break;
        case Action::Reuse:
            reuse_groups[edit.after.front()].push_back(edit.before.front());
            break;
        case Action::Reassociate: {
            const auto plan = orders.find(edit.before.front());
            reassociate(edit.before, out, &edit, plan == orders.end() ? nullptr : plan->second);
            break;
        }
        }
    }
    for (const auto& [target, duplicates] : reuse_groups)
        reuse(target, duplicates, out);
    for (const auto& site : ssa_.inlines)
        if (!optional_expansions.contains(site.call))
            inline_call(site, out);
    for (const auto& plan : plans)
        dynamic(out, plan);
}

} // namespace

Families
ssa_source(const Context& ctx) {
    Families out;
    std::unordered_map<std::string_view, std::span<const products::Plan>> plans;
    // The planner emits each definition's choices contiguously in SSA order.
    auto remaining = std::span(ctx.plans().products);
    while (!remaining.empty()) {
        const auto& symbol = remaining.front().symbol;
        const auto next = std::ranges::find_if(remaining, [&](const auto& plan) {
            return plan.symbol != symbol;
        });
        const auto count = static_cast<std::size_t>(next - remaining.begin());
        plans.emplace(symbol, remaining.first(count));
        remaining = remaining.subspan(count);
    }
    for (const auto& ssa : ctx.optimized.functions) {
        if (ssa.edits.empty()
            && ssa.product_orders.empty()
            && ssa.inlines.empty()
            && !plans.contains(ssa.symbol))
            continue;
        const semantics::Function* fn = ctx.linked_function(ssa.symbol);
        if (!fn || !fn->location.known() || !ctx.node(fn->location))
            continue;
        const auto group = plans.find(ssa.symbol);
        Body(ctx, *fn, ssa)
            .propose(out, group == plans.end() ? std::span<const products::Plan>{} : group->second);
    }
    return out;
}

} // namespace proofline::transformation::deploy
