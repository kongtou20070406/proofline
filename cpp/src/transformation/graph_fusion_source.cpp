#include "graph_fusion_source.hpp"
#include "deferred_receiver.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <map>
#include <ranges>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
namespace {
using deploy::Context;
using deploy::Node;
using deploy::TextEdit;
using semantics::Effect;
using semantics::Id;
using semantics::SourceSpan;
using semantics::Term;
namespace syntax = deploy::syntax;

using Ids = std::unordered_set<Id>;
using Nodes = std::unordered_set<const Node*>;

struct Cut {
    struct Assignment {
        Id id;
        const Node* statement;
    };

    std::map<std::size_t, Assignment> removed;
    Ids covered;
    Nodes pinned;
    using Bindings = std::map<std::size_t, std::pair<std::string, std::string>>;
    std::unordered_map<const Node*, Bindings> kept;
    Nodes reads;
    std::vector<TextEdit> edits;

    // Only the producer *inside* the cut can be repeated. For example, when
    // h = relu((x @ w) + b) feeds two launches, the expensive x @ w is an
    // incoming edge. Keep its evaluation at h's original statement.
    bool
    retain(const Node* operand, const std::string& name, const std::string& value) {
        auto it = removed.upper_bound(operand->location.begin);
        if (it == removed.begin())
            return false;
        const auto* statement = std::prev(it)->second.statement;
        if (pinned.contains(statement) || !syntax::contains(statement->location, operand->location))
            return false;
        kept[statement].try_emplace(operand->location.begin, name, value);
        return true;
    }

    void
    materialize(const Context& ctx) {
        for (auto cursor = removed.begin(); cursor != removed.end();) {
            const Node* statement = (cursor++)->second.statement;
            if (pinned.contains(statement))
                continue;
            if (const auto found = kept.find(statement); found != kept.end()) {
                std::string names, values;
                for (const auto& [unused, binding] : found->second) {
                    if (!names.empty()) {
                        names += ", ";
                        values += ", ";
                    }
                    names += binding.first;
                    values += binding.second;
                }
                edits.push_back({statement->location, names + " = " + values});
                continue;
            }
            // Contiguous private aliases on one line form one deletion.
            // Preserve a suite placeholder only if the entire body is gone.
            const Node* last = statement;
            while (cursor != removed.end()) {
                const Node* next = cursor->second.statement;
                const auto gap =
                    ctx.text({last->location.file, last->location.end, next->location.begin});
                if (pinned.contains(next)
                    || kept.contains(next)
                    || gap.find_first_not_of(" ;\t\f") != gap.npos)
                    break;
                last = next;
                ++cursor;
            }
            edits.push_back(syntax::remove(ctx, *statement, last));
        }
    }

    // A materialized boundary may itself be a kernel embedded directly in
    // this operand. Compose from the leaves up, so the outer reference uses
    // the already evaluated child, not a second copy of its Python source.
    std::string
    capture(const Context& ctx, const Node* operand) {
        std::vector<TextEdit> nested;
        std::erase_if(edits, [&](const TextEdit& edit) {
            if (!syntax::contains(operand->location, edit.span))
                return false;
            nested.push_back(edit);
            return true;
        });
        if (nested.empty())
            return syntax::expression(ctx, operand);
        const auto text = syntax::splice(ctx, operand->location, std::move(nested));
        return text.empty() ? std::string{} : "(" + text + ")";
    }
};

struct Fragment {
    const Term* value;
    std::vector<TextEdit> substitutions;
    std::vector<TextEdit> retained;
    std::vector<std::pair<SourceSpan, const Fragment*>> locals;
    std::size_t uses{};
    std::string spelling;
    bool observable{};
};

struct Operand {
    Fragment* fragment;
    Id id;
    const Node* use;
    const std::string* replacement{};
    const std::string* receiver{};
    const Node* declaration{};
};

// Keep the evaluation order of the Python operands, even if a kernel
// consumes them in a different order. A nontrivial boundary such as
// self.proj(x) must execute once before either implementation can use it.
struct Call {
    std::map<std::size_t, Fragment> fragments;
    std::vector<Operand> operands;
    Nodes bindings;
    Ids visited;
};

using syntax::load;

template <typename Visitor>
void
walk(const Node& node, const Visitor& visit) {
    visit(node);
    for (const auto& field : node.fields)
        for (const Node* child : field.children())
            if (child)
                walk(*child, visit);
}

} // namespace

struct Source::Index {
    const Context& ctx;
    const semantics::Function& function;
    const semantics::Computation& computation;
    std::string prefix;
    const deploy::DefUse& flow;
    const semantics::Definitions& original;
    const syntax::Scope& scope;

    Index(const Context& context, const semantics::Function& fn, const tensor_ir::Function& ssa)
        : ctx(context),
          function(fn),
          computation(ssa.computation),
          prefix(ctx.prefix(fn.location.file)),
          flow(ctx.def_use(fn)),
          original(flow.values),
          scope(ctx.scope(fn)) {}

    Id
    canonical(Id id) const {
        const auto it = scope.aliases.find(id);
        return it == scope.aliases.end() ? id : it->second;
    }

    const Node*
    receiver(const Term& term) const {
        const Node* call = ctx.node(term.location, "Call");
        const Node* callee = call ? call->child("func") : nullptr;
        if (callee && term.attributes.contains("explicit"))
            return callee->child("value");
        return callee;
    }

    // An AST alias such as "other = hidden" produces no separate SSA term.
    // Account for those reads too, before eliminating a producer shared by
    // two or more launches. A later simple assignment starts a new binding.
    bool
    private_to_cut(Id id, const Node& statement, const Cut& cut) const {
        // A join or loop-carried edge may read this binding without an
        // explicit Name token at the semantic use.
        for (const Term* user : flow.users(id))
            if (!cut.covered.contains(user->id))
                return false;
        const std::string_view name = syntax::assigned(&statement)->text("id");
        const auto occurrences = scope.occurrences(name);
        if (occurrences.empty() || semantics::local_captured(function, name))
            return false;
        const Node* suite = ctx.parent(&statement);
        auto stop = std::string_view::npos;
        auto use =
            std::ranges::lower_bound(occurrences, statement.location.end, {}, [](const Node* n) {
                return n->location.begin;
            });
        for (; use != occurrences.end() && (*use)->location.begin < stop; ++use) {
            const Node* n = *use;
            if (load(*n)) {
                if (!cut.reads.contains(n))
                    return false;
                continue;
            }
            const auto* owner = ctx.parent(n);
            if (owner && (owner->kind == "AugAssign" || owner->kind == "Delete"))
                return false;
            if (syntax::assigned(owner) == n && ctx.parent(owner) == suite)
                stop = std::min(stop, owner->location.end);
        }
        return true;
    }

    // Bare "b = a" aliases have no operation of their own. Follow the
    // reaching assignments back to the SSA definition and remove the whole
    // private chain. For x = f(x) the RHS precedes the lexical store to x.
    bool
    bind_local(const Node* read, Id id, const Node* definition, Call& call, Cut& cut) const {
        const Node* suite = ctx.parent(definition);
        while (read && read->kind == "Name") {
            cut.reads.insert(read);
            const Node* target = scope.reaching_store(*read);
            if (!target || target->location.begin < definition->location.begin)
                return false;
            const Node* assignment = ctx.parent(target);
            if (!assignment
                || syntax::assigned(assignment) != target
                || ctx.parent(assignment) != suite)
                return false;
            call.bindings.insert(target);
            cut.removed.try_emplace(assignment->location.begin, id, assignment);
            if (assignment == definition)
                return true;
            read = assignment->child("value");
        }
        return false;
    }

    // Two output assignments can be interleaved with independent work. If
    // an early result is already consumed there, move the pair to its first
    // occurrence only when both expressions read the same live-ins there.
    bool
    can_advance(SourceSpan first, const Call& call, const Cut& cut) const {
        const Node* expression = ctx.node(first);
        const Node* statement = expression ? ctx.parent(expression) : nullptr;
        const auto begin = syntax::assigned(statement) ? statement->location.begin : first.begin;
        for (const auto& [owner, unused] : cut.kept)
            if (owner->location.begin >= begin)
                return false;
        for (const auto& [offset, fragment] : call.fragments) {
            if (offset <= first.begin)
                continue;
            const Node* value = ctx.node(fragment.value->location);
            if (!value)
                return false;
            bool available = true;
            walk(*value, [&](const Node& n) {
                if (n.kind == "NamedExpr"
                    || (n.kind == "Name"
                        && load(n)
                        && !cut.reads.contains(&n)
                        && !scope.stable(n, begin, n.location.begin, call.bindings)))
                    available = false;
            });
            if (!available)
                return false;
        }
        return true;
    }

    // In 'a = first(x); layer = self.second; return f(a, layer(x))',
    // layer is a private binding for a declared slot. The fast path can
    // borrow the slot as a port. A hook on first may replace that slot,
    // so the reference has to read it after first, in definition order.
    bool
    receiver_alias(const Term& term, Call& call, Cut& cut) const {
        if (term.effect != Effect::Pure || !term.attributes.contains("module_slot"))
            return false;
        const auto name = semantics::local_binding(function, term.id);
        const Node* value = ctx.node(term.location);
        const Node* assignment = value ? ctx.parent(value) : nullptr;
        const Node* target = syntax::assigned(assignment);
        if (name.empty()
            || !target
            || target->kind != "Name"
            || assignment->child("value") != value)
            return false;
        bool used = false;
        for (auto& operand : call.operands) {
            const Node* use = operand.use;
            if (!operand.receiver
                || use->kind != "Name"
                || use->text("id") != name
                || use->location.begin <= assignment->location.end
                || !scope.stable(*use, assignment->location.end, use->location.begin))
                continue;
            auto& fragment = call.fragments[term.location.begin];
            fragment.value = &term;
            fragment.observable = true;
            operand.fragment->locals.emplace_back(use->location, &fragment);
            operand.declaration = value;
            cut.reads.insert(use);
            used = true;
        }
        if (used) {
            call.bindings.insert(target);
            cut.removed.try_emplace(assignment->location.begin, term.id, assignment);
        }
        return used;
    }

    // A hook can mutate an incoming tensor. Even pure work between the
    // module call and its consumer must see the mutation on a reference
    // run. Keep the fused result at the invocation and read it later.
    bool
    placement(Call& call, Cut& cut, const Term& last, const Node*& pin) const {
        const auto first = std::ranges::find_if(call.fragments, [](const auto& entry) {
            return entry.second.observable;
        });
        if (first == call.fragments.end() || first->first >= last.location.begin)
            return true;
        const Term* producer = first->second.value;
        // Terms in the original definition are in evaluation order. Skip
        // the private fragments (and their constants/metadata) as a unit.
        for (const Term* item = producer + 1; item < &last; ++item) {
            if (item->location.begin < producer->location.end
                || item->location.end > last.location.begin)
                continue;
            const auto next = call.fragments.upper_bound(item->location.begin);
            if (next != call.fragments.begin()
                && syntax::contains(std::prev(next)->second.value->location, item->location))
                continue;
            if (receiver_alias(*item, call, cut))
                continue;
            // A second observed call beyond this point would cross the
            // intervening work in either direction.
            if (std::ranges::any_of(
                    std::ranges::subrange(next, call.fragments.end()),
                    [](const auto& entry) { return entry.second.observable; }
                )
                || !can_advance(producer->location, call, cut))
                return false;
            const Node* value = ctx.node(producer->location);
            pin = value ? ctx.parent(value) : nullptr;
            return pin
                   && cut.removed.contains(pin->location.begin)
                   && cut.pinned.insert(pin).second;
        }
        return true;
    }

    // The last lexical result bounds movement for a multi-output region.
    // A covered invocation is guarded by the caller. Incoming reads are
    // handled separately as ordered operands, not new pure operations.
    bool
    movable(SourceSpan root, const Call& call, const Cut& cut) const {
        const std::size_t begin = call.fragments.begin()->first;
        const auto operand_offset = [](const Operand& op) { return op.use->location.begin; };
        auto effect = std::ranges::lower_bound(scope.effects, begin, {}, [](const Term* term) {
            return term->location.begin;
        });
        for (; effect != scope.effects.end() && (*effect)->location.begin < root.begin; ++effect) {
            const SourceSpan span = (*effect)->location;
            if (call.visited.contains((*effect)->id)
                || scope.inlined.contains((*effect)->id)
                || syntax::contains(span, root))
                continue;
            const auto next =
                std::ranges::upper_bound(call.operands, span.begin, {}, operand_offset);
            if (next == call.operands.begin()
                || !syntax::contains(std::prev(next)->use->location, span))
                return false;
        }
        Nodes ports;
        for (const Operand& operand : call.operands)
            ports.insert(operand.use);
        for (const auto& [offset, fragment] : call.fragments) {
            if (offset >= root.begin)
                break;
            const Node* value = ctx.node(fragment.value->location);
            if (!value)
                return false;
            std::vector<const Node*> pending{value};
            while (!pending.empty()) {
                const Node* n = pending.back();
                pending.pop_back();
                if (ports.contains(n) || cut.reads.contains(n))
                    continue;
                if (n->kind == "NamedExpr"
                    || (n->kind == "Name"
                        && load(*n)
                        && !scope.stable(*n, n->location.end, root.begin, call.bindings)))
                    return false;
                for (const auto& field : n->fields)
                    for (const Node* child : field.children())
                        if (child)
                            pending.push_back(child);
            }
        }
        return true;
    }

    // Traverse the original call syntax at use sites. Inlined operations
    // still name their helper file; projecting the cut back to the caller
    // preserves the original Python call in the reference implementation.
    bool
    collect(const Invocation& request, std::span<const Id> roots, Call& call, Cut& cut) const {
        Ids inputs;
        for (const Id input : request.inputs)
            inputs.insert(canonical(input));
        Ids members;
        for (Id id : request.members) {
            const auto it = scope.inlined.find(id);
            members.insert(canonical(it == scope.inlined.end() ? id : it->second));
        }

        struct Visit {
            const Term* term;
            Fragment* fragment;
        };

        std::vector<Visit> pending;
        for (Id id : roots) {
            const auto found = original.find(id);
            if (found == original.end() || !found->second->location.known())
                return false;
            const Term* root = found->second;
            auto& first = call.fragments[root->location.begin];
            first.value = root;
            pending.push_back({root, &first});
        }
        const Id block = pending.front().term->block;
        while (!pending.empty()) {
            const auto [term, fragment] = pending.back();
            pending.pop_back();
            if (!call.visited.insert(term->id).second)
                continue;
            cut.covered.insert(term->id);
            if (term->block != block)
                return false;
            fragment->observable |= term->effect != Effect::Pure;
            // A joint implementation can supply state directly through
            // its snapshot. The reference keeps the original slot read.
            if (!request.retained.empty() && computation.state(term->id))
                continue;
            if (term->effect != Effect::Pure
                && !scope.inlined.contains(term->id)
                && !(
                    members.contains(canonical(term->id))
                    && (computation.call(term->id)
                        || std::ranges::find(request.transparent, term->id)
                               != request.transparent.end())
                ))
                return false;
            for (const auto& [id, name] : request.retained)
                if (term->id == id)
                    fragment->retained.push_back({term->location, name});
            const Node* expression = ctx.node(term->location);
            for (const auto& [id, name] : request.receivers) {
                if (term->id != id)
                    continue;
                const Node* use = receiver(*term);
                if (!use || !use->location.known())
                    return false;
                call.operands.push_back({fragment, id, use, nullptr, &name});
            }
            const auto operands = syntax::operands(expression, *term);
            if (operands.size() != term->inputs.size())
                return false;
            // Reassociation rewires these edges in SSA. Keep the original
            // spelling of the matrix operator and its epilogue, but evaluate
            // the new operands once for both the launch and its fallback.
            if (request.product && request.product->root == term->id) {
                if (operands.size() != 2 || request.inputs.size() < 2)
                    return false;
                for (std::size_t i = 0; i < 2; ++i) {
                    const auto& text = i == 0 ? request.product->left : request.product->right;
                    if (!operands[i] || text.empty())
                        return false;
                    call.operands.push_back(
                        {fragment, canonical(request.inputs[i]), operands[i], &text}
                    );
                }
                continue;
            }
            for (std::size_t i = 0; i < operands.size(); ++i) {
                const Node* use = operands[i];
                const Id id = canonical(term->inputs[i]);
                if (!use || !use->location.known())
                    return false;
                if (inputs.contains(id)) {
                    call.operands.push_back({fragment, id, use});
                    continue;
                }
                const auto found = original.find(term->inputs[i]);
                if (found == original.end())
                    return false;
                const Term* child = found->second;
                if (use->kind == "Name") {
                    if (!members.contains(id))
                        continue;
                    const Node* value = ctx.node(child->location);
                    const Node* statement = value ? ctx.parent(value) : nullptr;
                    const Node* target = syntax::assigned(statement);
                    if (!target
                        || target->kind != "Name"
                        || statement->child("value") != value
                        || statement->location.end > use->location.begin
                        || !bind_local(use, child->id, statement, call, cut))
                        return false;
                    auto& moved = call.fragments[child->location.begin];
                    moved.value = child;
                    ++moved.uses;
                    fragment->locals.emplace_back(use->location, &moved);
                    pending.push_back({child, &moved});
                } else if (child->op != "constant") {
                    // This includes transparent views (e.g. W.T) and
                    // last-axis metadata (e.g. (x.shape[-1],)).
                    if (child->location != use->location)
                        return false;
                    pending.push_back({child, fragment});
                }
            }
        }
        std::ranges::sort(call.operands, {}, [](const Operand& op) {
            return op.use->location.begin;
        });
        return !request.product || call.visited.contains(request.product->root);
    }

    // Bind once in lexical order, then assemble ABI slots in input order.
    // In particular a keyword call can spell weight before its tensor and
    // two different local spellings can denote the same SSA value.
    bool
    arguments(
        const Invocation& request,
        Call& call,
        Cut& cut,
        SourceSpan last,
        BoundRegion& out
    ) const {
        std::unordered_map<Id, std::string> arguments;
        auto first_call_end = std::string_view::npos;
        if (request.defer_receivers && request.site)
            for (const auto& [id, unused] : request.receivers)
                if (const auto item = original.find(id); item != original.end())
                    first_call_end = std::min(first_call_end, item->second->location.end);
        for (const auto& [fragment, id, use, replacement, receiver, declaration] : call.operands) {
            if (receiver) {
                const Node* read = declaration ? declaration : use;
                std::string value = cut.capture(ctx, read);
                if (value.empty())
                    return false;
                if (first_call_end <= read->location.begin) {
                    // A callable enclosing a nested invocation is loaded
                    // before its arguments. Only a *completed* call may
                    // have run a hook before this particular lookup.
                    bool available = true;
                    walk(*read, [&](const Node& n) {
                        if (n.kind == "Name"
                            && load(n)
                            && !scope.stable(n, n.location.end, last.begin, call.bindings))
                            available = false;
                    });
                    if (!available)
                        return false;
                    const auto fallback =
                        deferred_receiver::reference(*request.site, *receiver, value);
                    Fragment& owner =
                        declaration ? call.fragments.at(read->location.begin) : *fragment;
                    owner.substitutions.push_back({read->location, fallback});
                    out.deferred.push_back({id, *receiver, std::move(value)});
                    continue;
                }
                if (!cut.retain(use, *receiver, value))
                    out.bindings.emplace_back(*receiver, std::move(value));
                if (!declaration)
                    fragment->substitutions.push_back({use->location, *receiver});
                continue;
            }
            const bool local = !replacement && use->kind == "Name";
            if (local && scope.stable(*use, use->location.end, last.begin, call.bindings)) {
                arguments.try_emplace(id, ctx.text(use->location));
                continue;
            }
            auto [it, fresh] = arguments.try_emplace(id, prefix + "operand_" + std::to_string(id));
            if (fresh) {
                std::string value = replacement ? "(" + *replacement + ")" : cut.capture(ctx, use);
                if (value.empty())
                    return false;
                if (replacement || !cut.retain(use, it->second, value)) {
                    // A loaded name was rebound after this read. Only a
                    // capture at the original statement can still read it.
                    if (local)
                        return false;
                    out.bindings.emplace_back(it->second, std::move(value));
                }
            }
            fragment->substitutions.push_back({use->location, it->second});
        }
        for (const Id input : request.inputs) {
            const auto it = arguments.find(canonical(input));
            if (it == arguments.end())
                return false;
            out.arguments.push_back(it->second);
        }
        return true;
    }

    // Outlined regions can use local imports and aliases as well as tensor
    // operands. Resolve these before substituting the internal expressions:
    // only names that still appear free cross the function boundary.
    void
    outline(const Call& call, const Cut& cut, BoundRegion& result) const {
        std::unordered_set<std::string_view> seen;
        const auto append = [&](std::string_view name) {
            if (seen.insert(name).second)
                result.names.emplace_back(name);
        };
        for (const auto& argument : result.arguments)
            append(argument);
        for (const Operand& operand : call.operands) {
            if (!operand.receiver)
                continue;
            if (std::ranges::find(result.deferred, operand.id, &BoundRegion::Deferred::id)
                == result.deferred.end())
                append(*operand.receiver);
            else
                walk(operand.declaration ? *operand.declaration : *operand.use, [&](const Node& n) {
                    if (n.kind == "Name" && load(n))
                        append(n.text("id"));
                });
        }
        for (const auto& [unused, fragment] : call.fragments) {
            const Node* value = ctx.node(fragment.value->location);
            walk(*value, [&](const Node& n) {
                if (n.kind != "Name" || !load(n) || cut.reads.contains(&n))
                    return;
                for (const auto& edit : fragment.substitutions)
                    if (syntax::contains(edit.span, n.location))
                        return;
                append(n.text("id"));
            });
        }
    }

    std::vector<std::string>
    references(Call& call, std::span<const Id> roots, bool residual) const {
        // Inline single-use locals. Bind a repeated use once to keep a
        // diamond linear, and sink long chains in batches to leave room
        // for the original caller in CPython's nesting limit.
        std::vector<std::string> result;
        std::string reference;
        for (auto& [unused, fragment] : call.fragments) {
            const Term& term = *fragment.value;
            std::vector<TextEdit> edits =
                residual ? fragment.substitutions : std::move(fragment.substitutions);
            for (const auto& [span, dependency] : fragment.locals)
                edits.push_back({span, dependency->spelling});
            if (residual)
                for (const auto& retained : fragment.retained) {
                    std::erase_if(edits, [&](const TextEdit& edit) {
                        return syntax::contains(retained.span, edit.span);
                    });
                    edits.push_back(retained);
                }
            const auto source = syntax::splice(ctx, term.location, std::move(edits));
            if (source.empty())
                return {};
            if (!roots.empty() && term.id == roots.front()) {
                result.emplace_back(
                    reference.empty() ? "(" + source + ")"
                                      : "(" + reference + "(" + source + "))[-1]"
                );
                reference.clear();
                roots = roots.subspan(1);
                continue;
            }
            const auto openings = std::ranges::count_if(source, [](char c) {
                return c == '(' || c == '[' || c == '{';
            });
            // A guard miss runs the actual modules, including hooks. A
            // later expression can consume two locals in the opposite order
            // from their definitions; preserve the original call order.
            if (!fragment.observable && fragment.uses == 1 && openings < 64) {
                fragment.spelling = "(" + source + ")";
            } else {
                fragment.spelling = prefix + "local_" + std::to_string(term.id);
                reference += "(" + fragment.spelling + " := (" + source + ")), ";
            }
        }
        if (!roots.empty())
            return {};
        return result;
    }

    std::optional<BoundRegion>
    bind(const Invocation& request, std::span<const Id> roots, Cut& cut, const Node*& pin) const {
        const auto unplaced = [&](const char* reason) -> std::optional<BoundRegion> {
            if (request.site)
                ctx.unplaced(request.site->choice_id, reason);
            return {};
        };
        Call call;
        if (roots.empty() || !collect(request, roots, call, cut))
            return unplaced("A source operand has no matching use in the projected region");
        const Term& last = *original.at(roots.back());
        BoundRegion result;
        if (!movable(last.location, call, cut))
            return unplaced("An intervening effect or local rebind separates the source uses");
        if (roots.size() == 1 && !placement(call, cut, last, pin))
            return unplaced("The observed calls require distinct lexical execution points");
        if (!arguments(request, call, cut, pin ? pin->location : last.location, result))
            return unplaced("The source operands are unavailable together at the launch");
        result.can_advance =
            roots.size() == 1 || can_advance(original.at(roots.front())->location, call, cut);
        if (request.outlined || !request.retained.empty())
            outline(call, cut, result);
        if (!request.retained.empty()) {
            for (const auto& [id, unused] : request.retained)
                if (!call.visited.contains(id))
                    return unplaced("A retained projection has no use in the source region");
            std::vector<std::string> residual = references(call, roots, true);
            if (residual.size() != 1)
                return unplaced("The source continuation needs one result of the retained cut");
            result.residual = std::move(residual.front());
        }
        result.references = references(call, roots, false);
        if (result.references.empty())
            return unplaced("The source uses overlap while constructing the reference expression");
        return result;
    }

    std::string_view
    finish(Cut& cut, std::vector<Id>& absorbed_calls) const {
        for (const auto& [unused, binding] : cut.removed) {
            const auto [id, statement] = binding;
            if (!private_to_cut(id, *statement, cut))
                return "A removed local remains visible to a reader outside this region";
        }
        cut.materialize(ctx);
        std::ranges::sort(cut.edits, {}, [](const TextEdit& edit) { return edit.span.begin; });
        for (std::size_t i = 1; i < cut.edits.size(); ++i)
            if (cut.edits[i - 1].span.end > cut.edits[i].span.begin)
                return "The selected launch sites require overlapping source edits";
        // A materialized boundary is still evaluated by the caller. Only the
        // expanded terms visited inside the selected launches are consumed.
        for (const Id id : cut.covered)
            if (const auto it = scope.inlined.find(id); it != scope.inlined.end())
                absorbed_calls.push_back(it->second);
        return {};
    }
};

Source::Source(
    const Context& ctx,
    const semantics::Function& original,
    const tensor_ir::Function& ssa
)
    : index_(std::make_shared<Index>(ctx, original, ssa)) {}

const LocalBindings&
Source::locals() const {
    return index_->scope.locals;
}

const Term*
Source::definition(Id id) const {
    const auto it = index_->original.find(id);
    return it == index_->original.end() ? nullptr : it->second;
}

bool
Source::mentions(std::string_view name, SourceSpan range) const {
    return range.file == index_->function.location.file && index_->scope.mentions(name, range);
}

bool
Source::capture_receiver(Id call, Id root) const {
    const Term* term = definition(call);
    const Term* destination = definition(root);
    const Node* use = term ? index_->receiver(*term) : nullptr;
    if (!use || !destination)
        return true;
    // A subscript or descriptor chain can execute arbitrary code. Other
    // receivers need a saved reference when the intervening suite rebinds
    // their base name before the selected launch.
    const Node* base = use->kind == "Attribute" ? use->child("value") : use;
    if (!base
        || base->kind != "Name"
        || !index_->scope.stable(*base, use->location.end, destination->location.begin))
        return true;
    // Python loads the callable before evaluating its arguments. A hook on
    // an input producer can replace the callee on the same owner.
    const auto nested = std::ranges::lower_bound(
        index_->scope.effects,
        use->location.end,
        {},
        [](const Term* value) { return value->location.begin; }
    );
    return nested != index_->scope.effects.end()
           && syntax::contains(term->location, (*nested)->location);
}

std::optional<BoundRegion>
Source::bind(const Invocation& request, std::span<const Id> roots) const {
    Cut cut;
    const Node* pin = nullptr;
    auto bound = index_->bind(request, roots, cut, pin);
    if (!bound)
        return {};
    if (pin) {
        if (request.site)
            index_->ctx.unplaced(
                request.site->choice_id,
                "A module invocation must stay at the earlier assignment"
            );
        return {};
    }
    if (const auto reason = index_->finish(cut, bound->absorbed_calls); !reason.empty()) {
        if (request.site)
            index_->ctx.unplaced(request.site->choice_id, std::string(reason));
        return {};
    }
    bound->edits = std::move(cut.edits);
    return bound;
}

std::optional<std::vector<TextEdit>>
Source::render(
    std::span<const Invocation> calls,
    std::vector<Id>& absorbed_calls,
    const EmitRegion& emit
) const {
    Cut cut;
    std::vector<const Invocation*> order;
    for (const auto& call : calls) {
        if (!index_->original.contains(call.root)) {
            index_->ctx.unplaced(call.site->choice_id, "The launch result has no lexical origin");
            return {};
        }
        order.push_back(&call);
    }
    // Definitions precede uses in the original term vector, even when a
    // larger nested expression feeds a much shorter statement downstream.
    std::ranges::sort(order, {}, [&](const Invocation* call) {
        return index_->original.at(call->root);
    });
    for (const auto* call : order) {
        const Node* pin = nullptr;
        auto bound = index_->bind(*call, std::array{call->root}, cut, pin);
        if (!bound)
            return {};
        const SourceSpan root = index_->original.at(call->root)->location;
        call->site->span = pin ? pin->location : root;
        auto code = emit(*call, std::move(*bound));
        if (!code)
            return {};
        if (pin) {
            call->site->captured = true;
            const std::string name = index_->prefix + "value_" + std::to_string(call->root);
            cut.edits.push_back({root, name});
            *code = name + " = " + *code;
        }
        cut.edits.push_back({call->site->span, std::move(*code)});
    }
    if (const auto reason = index_->finish(cut, absorbed_calls); !reason.empty()) {
        if (!calls.empty())
            index_->ctx.unplaced(calls.front().site->choice_id, std::string(reason));
        return {};
    }
    return std::move(cut.edits);
}

} // namespace proofline::transformation::graph_fusion
