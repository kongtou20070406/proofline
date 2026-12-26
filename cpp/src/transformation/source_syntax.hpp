#pragma once

#include "proofline/semantics/python/arguments.hpp"
#include "proofline/transformation/deployment.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::deploy::syntax {
using semantics::Term;

[[nodiscard]] inline bool
load(const Node& name) {
    const Node* context = name.child("ctx");
    return context && context->kind == "Load";
}

// These are lexical facts, not another operator graph. Each definition
// has one scope shared by expression, weight and device implementations.
class Scope {
public:
    Scope(const Context&, const semantics::Function&);

    [[nodiscard]] std::span<const Node* const> occurrences(std::string_view) const;
    [[nodiscard]] bool mentions(std::string_view, SourceSpan) const;
    [[nodiscard]] const Node* reaching_store(const Node& read) const;
    [[nodiscard]] bool stable(
        const Node& name,
        std::size_t after,
        std::size_t through,
        const std::unordered_set<const Node*>& removed = {}
    ) const;
    [[nodiscard]] bool movable(SourceSpan expression, std::size_t through) const;

    std::unordered_map<Id, std::string_view> locals;
    std::unordered_map<Id, Id> aliases, inlined;
    std::vector<const Term*> effects;

private:
    struct Store {
        std::size_t position;
        const Node* name;
    };

    struct Occurrences {
        std::vector<const Node*> ordered;
        std::vector<Store> stores;
    };

    std::unordered_map<std::string_view, Occurrences> bindings_;
    std::vector<const Node*> names_;
};

// Thread a new keyword through a definition or a call. The edit retains
// its identity until publication, where all winning keywords compose.
[[nodiscard]] bool keyword(
    const Context&,
    const Node&,
    const std::string& name,
    const std::string& value,
    Alternative&
);

[[nodiscard]] inline bool
keyword(
    const Context& ctx,
    const Node* node,
    const std::string& name,
    const std::string& value,
    Alternative& plan
) {
    return node && keyword(ctx, *node, name, value, plan);
}

inline bool
contains(SourceSpan outer, SourceSpan inner) {
    return outer.file == inner.file && outer.begin <= inner.begin && inner.end <= outer.end;
}

// Source locations on SSA values identify definitions. In Python the use
// can be a different name, a repeated reference, or a keyword argument.
// Retain the syntax of each occurrence rather than replaying its producer.
inline std::vector<const Node*>
operands(const Node* n, const Term& t) {
    if (!n)
        return {};
    if (n->kind == "BinOp")
        return {n->child("left"), n->child("right")};
    if (n->kind == "UnaryOp")
        return {n->child("operand")};
    if (n->kind == "Compare")
        return {n->child("left"), n->child("comparators")};
    if (n->kind == "Attribute")
        return {n->child("value")};
    if (n->kind == "Subscript")
        return {n->child("value"), n->child("slice")};
    if (n->kind == "Tuple" || n->kind == "List" || n->kind == "Set") {
        const auto elements = n->children("elts");
        return {elements.begin(), elements.end()};
    }
    if (n->kind == "Slice") {
        std::vector<const Node*> bounds;
        for (auto key : {"lower", "upper", "step"})
            if (const Node* value = n->child(key))
                bounds.push_back(value);
        return bounds;
    }
    if (n->kind == "Return" || n->kind == "Expr" || n->kind == "Assign" || n->kind == "AnnAssign")
        return {n->child("value")};
    if (n->kind != "Call")
        return {};
    const auto args = n->children("args"), keys = n->children("keywords");
    std::vector<const Node*> result;
    if (t.inputs.size() == args.size() + keys.size() + 1)
        result.push_back(n->child("func")->child("value"));
    result.insert(result.end(), args.begin(), args.end());
    // The frontend binds named PyTorch operands in mathematical order.
    // Recover the corresponding use sites even for mm(mat2=b, input=a).
    for (const Node* kw : keys)
        result.push_back(kw->child("value"));
    if (keys.empty() || t.attributes.contains("starred"))
        return result;
    std::vector<std::string_view> names;
    names.reserve(keys.size());
    for (const Node* kw : keys)
        names.push_back(kw->text("arg"));
    if (!semantics::python::bind_tensor_inputs(t.op, result, names))
        return {};
    return result;
}

// This query returns the spelling at this use, not the term that defined
// the operand. In particular 'alias = x; f(alias)' yields 'alias' for f.
[[nodiscard]] inline const Node*
operand(const Context& ctx, const Term& term, std::size_t position = 0) {
    const auto uses = operands(ctx.node(term.location), term);
    return position < uses.size() ? uses[position] : nullptr;
}

[[nodiscard]] inline std::string_view
local_operand(const Context& ctx, const Term& term, std::size_t position = 0) {
    const Node* use = operand(ctx, term, position);
    return use && use->kind == "Name" ? use->text("id") : std::string_view{};
}

inline const Node*
assigned(const Node* stmt) {
    if (!stmt)
        return nullptr;
    if (stmt->kind == "AnnAssign")
        return stmt->child("target");
    if (stmt->kind == "Assign" && stmt->children("targets").size() == 1)
        return stmt->child("targets");
    return nullptr;
}

inline std::string
expression(const Context& ctx, const Node* n) {
    if (!n || !n->location.known())
        return {};
    std::string text(ctx.text(n->location));
    if (n->kind == "Name"
        || n->kind == "Attribute"
        || n->kind == "Call"
        || n->kind == "Subscript"
        || n->kind == "Constant")
        return text;
    return "(" + text + ")";
}

inline std::string
splice(const Context& ctx, SourceSpan outer, std::vector<TextEdit> edits) {
    std::ranges::sort(edits, {}, [](const TextEdit& edit) { return edit.span.begin; });
    std::string text;
    std::size_t next = outer.begin;
    for (const TextEdit& edit : edits) {
        const SourceSpan span = edit.span;
        if (!contains(outer, span) || span.begin < next || edit.replacement.empty())
            return {};
        text.append(ctx.text({outer.file, next, span.begin}));
        text.append(edit.replacement);
        next = span.end;
    }
    text.append(ctx.text({outer.file, next, outer.end}));
    return text;
}

// Remove a contiguous range of private statements in a single suite.
// A semicolon separating two retained expressions stays with the caller.
[[nodiscard]] TextEdit remove(const Context&, const Node& first, const Node* through = nullptr);

// AST locations end before a trailing comment but include comments inside
// a parenthesized expression. Retain the latter in the replacement, treating
// Python string tokens as opaque (a # in a literal is not a comment).
inline void
preserve_comments(const Context& ctx, TextEdit& edit) {
    const auto text = ctx.text(edit.span);
    if (!text.contains('#'))
        return;
    std::vector<std::string_view> comments;
    std::string_view retained(edit.replacement);
    for (std::size_t i = 0; i < text.size();) {
        const char ch = text[i++];
        if (ch == '#') {
            std::size_t end = text.find_first_of("\r\n", i);
            if (end == text.npos)
                end = text.size();
            const auto comment = text.substr(i - 1, end - i + 1);
            if (const auto found = retained.find(comment); found != retained.npos)
                retained.remove_prefix(found + comment.size());
            else
                comments.push_back(comment);
            i = end;
        } else if (ch == '\'' || ch == '"') {
            const bool triple = i + 1 < text.size() && text[i] == ch && text[i + 1] == ch;
            const auto quote = text.substr(i - 1, triple ? 3 : 1);
            i += triple ? 2 : 0;
            while (i < text.size() && !text.substr(i).starts_with(quote))
                i += text[i] == '\\' ? 2 : 1;
            i += quote.size();
        }
    }
    if (comments.empty())
        return;
    const std::string indent = ctx.indent(edit.span);
    const auto before = std::string_view(ctx.files[edit.span.file].text).substr(0, edit.span.begin);
    const bool standalone = before.size() - (before.find_last_of("\r\n") + 1) == indent.size();
    const auto leading = text.substr(0, text.find_first_not_of(" \t\f"));
    std::string result;
    if (!standalone && !edit.replacement.empty() && edit.replacement != "pass") {
        result = "(\n";
        for (auto comment : comments)
            result += indent + "    " + std::string(comment) + "\n";
        result += indent + "    " + edit.replacement + "\n" + indent + ")";
    } else {
        if (!standalone && edit.replacement == "pass") {
            result = "pass  ";
            edit.replacement.clear();
        }
        for (auto comment : comments) {
            result.append(leading);
            result.append(comment);
            result += "\n" + indent;
        }
        result += edit.replacement;
    }
    edit.replacement = std::move(result);
}

} // namespace proofline::transformation::deploy::syntax
