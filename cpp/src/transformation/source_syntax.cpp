#include "source_syntax.hpp"

namespace proofline::transformation::deploy::syntax {

namespace {
std::size_t
offset(const Node* node) {
    return node->location.begin;
}

// All targets consume the old bindings while evaluating the RHS, even in
// a swap, a starred unpack or a chain of assignments.
std::size_t
write_position(const Context& context, const Node* name) {
    const Node* owner = context.parent(name);
    while (owner && (owner->kind == "Tuple" || owner->kind == "List" || owner->kind == "Starred"))
        owner = context.parent(owner);
    if (owner
        && (owner->kind == "Assign"
            || owner->kind == "AnnAssign"
            || owner->kind == "NamedExpr"
            || owner->kind == "AugAssign"))
        return owner->location.end;
    if (owner && (owner->kind == "For" || owner->kind == "AsyncFor"))
        return owner->child("iter")->location.end;
    return offset(name);
}
} // namespace

Scope::Scope(const Context& context, const semantics::Function& definition) {
    if (const tensor_ir::Function* tensor = context.tensor_function(definition.symbol)) {
        for (const tensor_ir::InlineSite& site : tensor->inlines)
            for (const auto& [unused, id] : site.results)
                inlined.emplace(id, site.call);
        for (const tensor_ir::Edit& edit : tensor->edits)
            if (edit.action == tensor_ir::Action::Reuse)
                for (Id id : edit.before)
                    aliases[id] = edit.after.front();
    }
    for (const Term& term : definition.terms) {
        const std::string_view local = semantics::local_binding(definition, term.id);
        if (!local.empty())
            locals.emplace(term.id, local);
        if (term.effect != semantics::Effect::Pure)
            effects.push_back(&term);
    }
    std::ranges::sort(effects, {}, [](const Term* term) { return term->location.begin; });
    const Node* root = context.node(definition.location);
    if (!root)
        return;
    std::vector<const Node*> pending{root};
    while (!pending.empty()) {
        const Node* node = pending.back();
        pending.pop_back();
        if (node->kind == "Name") {
            names_.push_back(node);
            continue;
        }
        for (const auto& field : node->fields)
            for (const Node* child : field.children())
                if (child)
                    pending.push_back(child);
    }
    std::ranges::sort(names_, {}, offset);
    for (const Node* name : names_) {
        Occurrences& events = bindings_[name->text("id")];
        events.ordered.push_back(name);
        if (load(*name))
            continue;
        events.stores.push_back({write_position(context, name), name});
    }
    for (auto& [unused, events] : bindings_)
        std::ranges::sort(events.stores, {}, &Store::position);
}

std::span<const Node* const>
Scope::occurrences(std::string_view name) const {
    const auto it = bindings_.find(name);
    if (it == bindings_.end())
        return {};
    return it->second.ordered;
}

bool
Scope::mentions(std::string_view name, SourceSpan range) const {
    const auto uses = occurrences(name);
    const auto first = std::ranges::lower_bound(uses, range.begin, {}, offset);
    return first != uses.end() && offset(*first) < range.end;
}

const Node*
Scope::reaching_store(const Node& read) const {
    const auto it = bindings_.find(read.text("id"));
    if (it == bindings_.end())
        return nullptr;
    const auto& stores = it->second.stores;
    const auto next = std::ranges::upper_bound(stores, read.location.begin, {}, &Store::position);
    return next == stores.begin() ? nullptr : std::prev(next)->name;
}

bool
Scope::stable(
    const Node& name,
    std::size_t after,
    std::size_t through,
    const std::unordered_set<const Node*>& removed
) const {
    if (after >= through)
        return true;
    const auto it = bindings_.find(name.text("id"));
    if (it == bindings_.end())
        return false;
    const auto& stores = it->second.stores;
    auto next = std::ranges::upper_bound(stores, after, {}, &Store::position);
    for (; next != stores.end() && next->position <= through; ++next)
        if (!removed.contains(next->name))
            return false;
    return true;
}

bool
Scope::movable(SourceSpan expression, std::size_t through) const {
    auto name = std::ranges::lower_bound(names_, expression.begin, {}, offset);
    for (; name != names_.end() && offset(*name) < expression.end; ++name)
        if (!stable(**name, expression.end, through))
            return false;
    auto effect = std::ranges::lower_bound(effects, expression.begin, {}, [](const Term* term) {
        return term->location.begin;
    });
    for (; effect != effects.end() && (*effect)->location.begin < expression.end; ++effect)
        if (contains(expression, (*effect)->location))
            return false;
    return true;
}

bool
keyword(
    const Context& ctx,
    const Node& node,
    const std::string& name,
    const std::string& value,
    Alternative& plan
) {
    const bool formal = node.kind == "FunctionDef" || node.kind == "AsyncFunctionDef";
    const Node* args = formal ? node.child("args") : &node;
    if (!args || !node.location.known())
        return false;
    const auto file = node.location.file;
    const auto& text = ctx.files[file].text;
    const std::string pair = name + "=" + value;
    const bool marker = formal && !args->child("vararg") && !args->first("kwonlyargs");
    const auto insert =
        [&](std::size_t offset, const std::string& before, const std::string& after) {
            // The entire edit is an insertion. Never claim the final operand,
            // which may itself be replaced by an independently selected cut.
            const std::string separator = before.empty() && after.empty() ? ", " : before;
            const auto insertion =
                std::make_shared<const KeywordInsertion>(name, separator + pair + after);
            plan.edits.push_back(
                {{file, offset, offset}, before + (marker ? "*, " : "") + pair + after, insertion}
            );
            return true;
        };
    if (formal && args->first("kwonlyargs"))
        return insert(args->first("kwonlyargs")->location.begin, "", ", ");
    std::size_t after = node.location.begin;
    const Node* first = nullptr;
    for (const auto key :
         {"posonlyargs", "args", "defaults", "vararg", "keywords", "kwonlyargs", "kw_defaults"})
        for (const auto* child : args->children(key))
            if (child && child->location.known()) {
                if (!first)
                    first = child;
                after = std::max(after, child->location.end);
            }

    // CPython's arguments node has no location. Starting after the final
    // expression avoids scanning nested calls, annotations and literals;
    // only parentheses, comments and separators can remain here.
    const Node* stop = node.child("returns") ? node.child("returns") : node.first("body");
    const std::size_t end = formal && stop ? stop->location.begin : node.location.end;
    const Node* kwargs = formal ? args->child("kwarg") : nullptr;
    if (!formal && !first)
        after = node.location.end - 1;
    std::size_t close = 0;
    char previous = 0, delimiter = 0;
    for (std::size_t i = after; i < end; ++i) {
        const char ch = text[i];
        if (ch == '#') {
            while (i < end && text[i] != '\n' && text[i] != '\r')
                ++i;
        } else if (ch == '*' && kwargs && i + 1 < end && text[i + 1] == '*') {
            return insert(i, "", ", ");
        } else if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' && ch != '\\') {
            if (ch == ')') {
                close = i;
                delimiter = previous;
            }
            previous = ch;
        }
    }
    if (!close)
        return false;
    if (!first)
        return insert(close, "", "");
    if (delimiter != ',')
        return insert(close, ", ", "");
    const std::string margin = ctx.indent({file, close, close});
    if (margin.size() != close - (text.find_last_of("\r\n", close) + 1))
        return insert(close, " ", ",");
    const std::string deep = ctx.indent(first->location);
    const std::string extra = deep.size() > margin.size() ? deep.substr(margin.size()) : "    ";
    return insert(close, extra, ",\n" + margin);
}

TextEdit
remove(const Context& ctx, const Node& statement, const Node* through) {
    // Keep trailing comments outside the AST span. A one-line suite or an
    // otherwise empty branch still needs a statement after dead code removal.
    SourceSpan span = statement.location;
    if (through)
        span.end = through->location.end;
    const auto& text = ctx.files[span.file].text;
    const auto begin = text.find_last_of("\n\r", span.begin);
    const auto start = begin == std::string::npos ? 0 : begin + 1;
    auto rest = text.find_first_not_of(" \t\f", span.end);
    if (rest != std::string::npos && text[rest] == ';') {
        rest = text.find_first_not_of(" \t\f", rest + 1);
        // Another statement survives on this physical line. Its own
        // removal, if any, is responsible for a nonempty suite.
        if (rest != std::string::npos
            && text[rest] != '\n'
            && text[rest] != '\r'
            && text[rest] != '#')
            return {{span.file, span.begin, rest}, ""};
    }
    if (text.find_first_not_of(" \t\f", start) != span.begin)
        return {span, "pass"};
    const auto* parent = ctx.parent(&statement);
    if (!parent || std::ranges::none_of(parent->fields, [&](const auto& field) {
            const auto siblings = field.children();
            return siblings.size() > 1
                   && std::ranges::find(siblings, &statement) != siblings.end()
                   && std::ranges::any_of(siblings, [](const auto* item) {
                          return item
                                 && item->kind != "Assign"
                                 && item->kind != "Expr"
                                 && item->kind != "AnnAssign";
                      });
        }))
        return {span, "pass"};
    if (rest != std::string::npos && text[rest] == '#')
        return {{span.file, span.begin, rest}, ""};
    span.begin = start;
    span.end = rest == std::string::npos ? text.size() : rest + 1;
    if (rest != std::string::npos
        && text[rest] == '\r'
        && span.end < text.size()
        && text[span.end] == '\n')
        ++span.end;
    return {span, ""};
}

} // namespace proofline::transformation::deploy::syntax
