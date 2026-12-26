#include "deployment_calls.hpp"
#include "deployment_profile.hpp"
#include "deployment_selection.hpp"
#include "proofline/transformation/deployment.hpp"
#include "source_syntax.hpp"

#include <algorithm>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace proofline::transformation::deploy {
void
detail::prune_absorbed(
    const Analysis& context,
    const Families& families,
    std::vector<Selection>& choices
) {
    const auto& link = context.linked;
    if (link.calls.empty() || link.roots.size() == link.program.functions.size())
        return;
    // Term IDs are local to a definition. The source cut records which
    // calls it replaces, rather than treating every nested operand as dead.
    std::unordered_map<std::string_view, std::unordered_set<Id>> absorbed;
    for (std::size_t i = 0; i < families.size(); ++i) {
        const auto& family = families[i];
        const auto selected = choices[i].decision.selected;
        if (!selected)
            continue;
        const auto& calls = family.alternatives[selected - 1].absorbed_calls;
        if (!calls.empty())
            absorbed[family.symbol].insert(calls.begin(), calls.end());
    }
    if (absorbed.empty())
        return;

    Outgoing outgoing = outgoing_calls(link);
    for (const auto& [symbol, calls] : absorbed)
        std::erase_if(outgoing[symbol], [&](const auto* edge) {
            return calls.contains(edge->site) || calls.contains(edge->source_site());
        });

    // A site-specific experiment keeps that definition as an entry point.
    // A rule-wide preference still applies only to reachable uses.
    std::vector<std::string_view> work(link.roots.begin(), link.roots.end());
    if (context.target && !context.target->choices.empty())
        for (std::size_t i = 0; i < families.size(); ++i)
            if (context.target->choices.contains(choices[i].decision.site)
                || SourceProfile(*context.target, families[i]).pinned_definition())
                work.push_back(families[i].symbol);
    std::unordered_set<std::string_view> live;
    while (!work.empty()) {
        const auto symbol = work.back();
        work.pop_back();
        if (!live.insert(symbol).second)
            continue;
        if (const auto it = outgoing.find(symbol); it != outgoing.end())
            for (const auto* edge : it->second)
                work.push_back(edge->target);
    }
    std::erase_if(outgoing, [&](const auto& pair) { return !live.contains(pair.first); });
    const auto invocations = collect_invocations(context, outgoing);
    // Include only definitions discovered by the linker. The source
    // closure also contains factories and constructors without call edges.
    std::unordered_map<std::string_view, std::size_t> counts;
    for (const auto& fn : link.program.functions) {
        auto& calls = counts[fn.symbol];
        if (!live.contains(fn.symbol))
            continue;
        if (const auto it = invocations.find(fn.symbol); it != invocations.end())
            for (const auto& site : it->second)
                calls += std::min(std::numeric_limits<std::size_t>::max() - calls, site.count);
        calls = std::max<std::size_t>(1, calls);
    }
    for (auto& choice : choices) {
        const auto it = counts.find(choice.symbol);
        if (it == counts.end())
            continue;
        choice.calls = it->second;
        if (choice.calls)
            continue;
        choice.decision.selected = 0;
        choice.reason = "All optimized calls absorbed by caller; retain Python body for fallback";
        choice.decision.reason = choice.reason;
    }
}

struct Context::Lookup {
    std::optional<WorkloadPlans> standalone;
    const WorkloadPlans* plans;
    std::unordered_multimap<SourceSpan, const Node*, semantics::SourceSpanHash> nodes;
    std::unordered_map<const Node*, const Node*> parents;
    std::unordered_map<SourceSpan, syntax::Scope, semantics::SourceSpanHash> scopes;
    std::vector<std::string> prefixes;
    std::unordered_map<std::string_view, std::string> unavailable;

    void
    visit(const Node& root) {
        // Reverse traversal keeps the most specific expression first when
        // a statement and its value have identical coordinates.
        std::vector<const Node*> stack{&root};
        while (!stack.empty()) {
            const Node* node = stack.back();
            stack.pop_back();
            if (node->location.known()) {
                nodes.emplace(node->location, node);
                if (node->decorator_prefix)
                    nodes.emplace(node->decorated(), node);
            }
            for (const auto& field : node->fields)
                for (const Node* child : field.children()) {
                    if (!child || (!child->location.known() && child->fields.empty()))
                        continue;
                    parents.emplace(child, node);
                    stack.push_back(child);
                }
        }
    }
};

Context::Context(
    std::span<const SourceFile> sources,
    const semantics::python::Index& symbols,
    const semantics::Program& original,
    const semantics::Linkage& facts,
    const tensor_ir::Module& module,
    const rewrites::RewritePolicy& numerics,
    const Settings& options,
    const machine::Target* machine
)
    : Context(sources, symbols, Analysis(original, facts, module, numerics, options, machine)) {}

Context::Context(
    std::span<const SourceFile> sources,
    const semantics::python::Index& symbols,
    const Analysis& analysis,
    const WorkloadPlans* plans
)
    : Analysis(analysis),
      files(sources),
      index(symbols),
      lookup_(std::make_shared<Lookup>()) {
    lookup_->plans = plans ? plans : &lookup_->standalone.emplace(plan_workload(analysis));
    std::size_t count = 0;
    for (const auto& file : files)
        count += file.tree.size();
    lookup_->nodes.reserve(count);
    lookup_->parents.reserve(count);
    for (const auto& file : files) {
        if (file.tree.size())
            lookup_->visit(file.tree.root());
        std::string reserved = "_proofline_";
        for (std::size_t ordinal = 1; file.text.contains(reserved); ++ordinal)
            reserved = "_proofline" + std::to_string(ordinal) + "_";
        lookup_->prefixes.push_back(std::move(reserved));
    }
}

const WorkloadPlans&
Context::plans() const {
    return *lookup_->plans;
}

const syntax::Scope&
Context::scope(const semantics::Function& body) const {
    // Both the linked and the original function observe the same Python
    // statements. The source definition, not the current query, owns them.
    const semantics::Function* declaration = function(body.symbol);
    return lookup_->scopes.try_emplace(body.location, *this, declaration ? *declaration : body)
        .first->second;
}

void
Context::unplaced(std::string_view id, std::string reason) const {
    if (const graph_fusion::Choice* physical = choice(id))
        lookup_->unavailable.try_emplace(physical->id, std::move(reason));
}

void
Context::unplaced(const graph_fusion::Choice& physical, std::string reason) const {
    unplaced(physical.id, std::move(reason));
}

std::string_view
Context::placement_reason(std::string_view id) const {
    const auto it = lookup_->unavailable.find(id);
    return it == lookup_->unavailable.end() ? std::string_view{} : std::string_view(it->second);
}

std::string_view
Context::text(SourceSpan span) const {
    if (span.file >= files.size())
        return {};
    return files[span.file].slice(span);
}

const Node*
Context::node(SourceSpan span, std::string_view kind) const {
    const auto [first, end] = lookup_->nodes.equal_range(span);
    const Node* fallback = nullptr;
    for (auto it = first; it != end; ++it) {
        const Node* result = it->second;
        if (!kind.empty()) {
            if (kind == result->kind)
                return result;
        } else if (result->kind == "Module" || result->kind == "Expr") {
            fallback = result;
        } else {
            return result;
        }
    }
    return fallback;
}

const Node*
Context::parent(const Node* node) const {
    const auto it = lookup_->parents.find(node);
    return it == lookup_->parents.end() ? nullptr : it->second;
}

std::string
Context::indent(SourceSpan span) const {
    if (span.file >= files.size())
        return {};
    const std::string& source = files[span.file].text;
    const auto prefix = std::string_view(source).substr(0, span.begin);
    const std::size_t start = prefix.find_last_of("\r\n") + 1;
    const auto line = prefix.substr(start);
    return std::string(line.substr(0, line.find_first_not_of(" \t\f")));
}

std::string
Context::prefix(std::size_t file) const {
    return lookup_->prefixes.at(file);
}

std::string
Context::torch_alias(std::size_t file) const {
    return prefix(file) + "torch";
}

} // namespace proofline::transformation::deploy
