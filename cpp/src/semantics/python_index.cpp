#include "proofline/semantics/python_index.hpp"
#include "proofline/semantics/python/catalog.hpp"

#include <algorithm>
#include <charconv>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::semantics::python {
namespace {
constexpr std::size_t final = std::numeric_limits<std::size_t>::max();

std::string
join(std::string_view prefix, std::string_view suffix) {
    if (prefix.empty())
        return std::string(suffix);
    if (suffix.empty())
        return std::string(prefix);
    return std::string(prefix).append(".").append(suffix);
}

std::string
import_source(const SourceFile& file, const Node& statement) {
    std::size_t level{};
    const auto text = statement.text("level");
    if (!text.empty())
        std::from_chars(text.data(), text.data() + text.size(), level);
    if (!level)
        return std::string(statement.text("module"));
    std::string_view package = file.module;
    if (file.package)
        --level;
    while (level > 0) {
        --level;
        if (package.empty())
            return {};
        const auto dot = package.rfind('.');
        package = dot == std::string_view::npos ? std::string_view{} : package.substr(0, dot);
    }
    return join(package, statement.text("module"));
}

// A name's meaning depends on when its binding executes. An assignment
// captures its RHS at definition time; a function looks up globals when
// called. Store the distinction rather than flattening each name to its
// last binding. https://docs.python.org/3/reference/executionmodel.html
enum class BindingKind { Definition, Import, RootImport, Alias, Dynamic };

struct Binding {
    std::size_t at;
    BindingKind kind;
    std::string value;
    std::size_t until = final;
};

using Names = std::unordered_set<std::string>;

struct Scope {
    enum Kind { Module, Class, Function } kind;

    std::string symbol;
    const Scope* parent;
    SourceSpan body;
    std::vector<const Scope*> children;
    std::unordered_map<std::string, std::vector<Binding>> names;
    std::vector<Binding> stars;
    std::optional<Names> exports;
    std::size_t until = final;

    const Scope&
    at(std::size_t pos) const {
        const auto it = std::upper_bound(
            children.begin(),
            children.end(),
            pos,
            [](std::size_t offset, const Scope* scope) { return offset < scope->body.begin; }
        );
        if (it != children.begin() && pos < it[-1]->body.end)
            return it[-1]->at(pos);
        return *this;
    }

    void
    bind(std::string_view name, Binding binding) {
        binding.until = until;
        if (name == "*") {
            stars.push_back(std::move(binding));
            return;
        }
        auto& history = names[std::string(name)];
        // A conditional 'import torch._logging' binds the same package as
        // an earlier 'import torch'. That package survives either arm.
        if (!history.empty() && binding.kind == BindingKind::Import) {
            const auto& prior = history.back();
            if (prior.kind == binding.kind
                && prior.value == binding.value
                && (stars.empty() || stars.back().at < prior.at))
                binding.until = std::max(prior.until, binding.until);
        }
        history.push_back(std::move(binding));
    }
};

struct Collector {
    Index& index;
    const SourceFile& file;
    std::deque<Scope>& scopes;
    std::unordered_map<std::string, Scope*>& namespaces;
    Names& declarations;

    static void
    assign(Scope& scope, const Node& target, const Node* value, std::size_t at) {
        if (target.kind == "Tuple" || target.kind == "List") {
            const auto children = target.children("elts");
            const auto values = value ? value->children("elts") : std::span<const Node* const>{};
            for (std::size_t i = 0; i < children.size(); ++i)
                assign(
                    scope,
                    *children[i],
                    values.size() == children.size() ? values[i] : nullptr,
                    at
                );
        } else if (target.kind == "Name") {
            const auto name = target.text("id");
            if (name == "__all__"
                && scope.kind == Scope::Module
                && value
                && (value->kind == "List" || value->kind == "Tuple")) {
                Names names;
                for (const Node* entry : value->children("elts")) {
                    if (entry->text("value_type") != "str")
                        return;
                    names.emplace(entry->text("value"));
                }
                scope.exports = std::move(names);
            }
            const std::string rhs = value ? value->dotted() : "";
            scope.bind(name, {at, rhs.empty() ? BindingKind::Dynamic : BindingKind::Alias, rhs});
        }
    }

    void
    import(Scope& scope, const Node& stmt) const {
        const bool from = stmt.kind == "ImportFrom";
        const std::string prefix = from ? import_source(file, stmt) : "";
        const auto kind = from && prefix.empty() ? BindingKind::RootImport : BindingKind::Import;
        for (const Node* alias : stmt.children("names")) {
            std::string_view name = alias->text("name");
            const auto as = alias->text("asname");
            // import p.q binds p, whereas import p.q as r binds p.q.
            if (!from && as.empty())
                name = name.substr(0, name.find('.'));
            scope.bind(
                as.empty() ? name : as,
                {stmt.location.end, kind, name == "*" ? prefix : join(prefix, name)}
            );
        }
    }

    void
    definition(Scope& parent, const Node& node, const std::string& prefix) {
        const bool cls = node.kind == "ClassDef";
        const std::string name(node.text("name"));
        const std::string qualname = join(prefix, name);
        std::string symbol = join(
            parent.kind == Scope::Function ? join(parent.symbol, "<locals>") : parent.symbol,
            name
        );
        // Keep successive definitions distinct, e.g. class Net(Net): ...
        if (!declarations.insert(symbol).second)
            symbol += "@" + std::to_string(node.location.begin);
        Definition
            def{symbol, file.module, qualname, name, node.location.file, &node, node.decorated()};
        if (cls)
            index.classes.push_back({std::move(def), {}, {}, false, {}});
        else
            index.functions.push_back(
                {std::move(def), parent.kind == Scope::Class ? parent.symbol : ""}
            );
        parent.bind(name, {node.location.end, BindingKind::Definition, symbol});

        // A class suite is not an enclosing lexical scope for its methods.
        SourceSpan body = node.location;
        if (const Node* first = node.first("body"))
            body.begin = first->decorated().begin;
        Scope& inner = scopes.emplace_back(
            Scope{
                cls ? Scope::Class : Scope::Function,
                symbol,
                parent.kind == Scope::Class ? parent.parent : &parent,
                body,
                {},
                {},
                {},
                {}
            }
        );
        parent.children.push_back(&inner);
        if (cls)
            namespaces.emplace(symbol, &inner);
        if (const Node* args = node.child("args")) {
            for (const auto field : {"posonlyargs", "args", "kwonlyargs", "vararg", "kwarg"})
                for (const Node* param : args->children(field))
                    if (param)
                        inner.bind(param->text("arg"), {0, BindingKind::Dynamic, {}});
        }
        statements(inner, node, cls ? qualname : join(qualname, "<locals>"));
    }

    void
    statements(Scope& scope, const Node& suite, const std::string& prefix) {
        for (const std::string_view field : {"body", "handlers", "cases", "orelse", "finalbody"}) {
            const auto body = suite.children(field);
            if (body.empty())
                continue;
            // A branch-local alias is usable inside its arm. At a join we
            // cannot promote the last textual assignment to a global fact.
            const auto prior = scope.until;
            if (suite.kind == "If"
                || suite.kind == "For"
                || suite.kind == "AsyncFor"
                || suite.kind == "While"
                || ((suite.kind == "Try" || suite.kind == "TryStar") && field != "finalbody")
                || suite.kind == "ExceptHandler"
                || suite.kind == "match_case")
                scope.until = body.back()->location.end;
            for (const Node* stmt : body) {
                if (!stmt)
                    continue;
                const auto& kind = stmt->kind;
                if (kind == "ClassDef" || kind == "FunctionDef" || kind == "AsyncFunctionDef") {
                    definition(scope, *stmt, prefix);
                } else if (kind == "Import" || kind == "ImportFrom") {
                    import(scope, *stmt);
                } else if (kind == "Assign" || kind == "Delete") {
                    for (const Node* target : stmt->children("targets"))
                        assign(scope, *target, stmt->child("value"), stmt->location.end);
                } else if (kind == "AnnAssign" || kind == "AugAssign") {
                    if (kind == "AugAssign" || stmt->child("value"))
                        assign(
                            scope,
                            *stmt->child("target"),
                            kind == "AnnAssign" ? stmt->child("value") : nullptr,
                            stmt->location.end
                        );
                } else {
                    if (kind == "For" || kind == "AsyncFor")
                        assign(scope, *stmt->child("target"), nullptr, stmt->location.begin);
                    if (kind == "With" || kind == "AsyncWith")
                        for (const Node* item : stmt->children("items"))
                            if (const Node* target = item->child("optional_vars"))
                                assign(scope, *target, nullptr, stmt->location.begin);
                    statements(scope, *stmt, prefix);
                }
            }
            scope.until = prior;
        }
    }
};

struct Resolution {
    std::string symbol;
    bool dynamic{};
};

struct Resolver {
    const std::unordered_map<std::string, Scope*>& namespaces;
    std::vector<const Binding*> active;

    Resolution
    absolute(std::string path) {
        const auto module = namespaces.find(path);
        if (module != namespaces.end() && module->second->kind == Scope::Module)
            return {std::move(path)};
        for (auto dot = path.rfind('.'); dot != std::string::npos && dot != 0;
             dot = path.rfind('.', dot - 1)) {
            const auto scope = namespaces.find(path.substr(0, dot));
            if (scope == namespaces.end())
                continue;
            const auto name = path.substr(dot + 1, path.find('.', dot + 1) - dot - 1);
            if (auto resolved = lookup(*scope->second, name, final)) {
                if (const auto next = dot + name.size() + 1;
                    next < path.size() && !resolved->symbol.empty()) {
                    // A package can re-export an entire module under an
                    // alias. Resolve its remaining members in that module.
                    const auto member = resolved->symbol + path.substr(next);
                    if (member != path && namespaces.contains(resolved->symbol))
                        return absolute(member);
                    resolved->symbol = member;
                }
                return *resolved;
            }
            break;
        }
        // External imports still have a nominal symbol. Their bodies are
        // opaque unless the host supplied the corresponding source unit.
        return {std::move(path)};
    }

    Resolution
    follow(const Scope& scope, const Binding& binding) {
        if (std::ranges::find(active, &binding) != active.end())
            return {};
        active.push_back(&binding);
        Resolution result;
        switch (binding.kind) {
        case BindingKind::Dynamic:
            result.dynamic = true;
            break;
        case BindingKind::Definition:
            result.symbol = binding.value;
            break;
        case BindingKind::Import:
            result = absolute(binding.value);
            break;
        case BindingKind::RootImport:
            // An explicit root can point at the package itself, giving its
            // __init__.py the empty module name. Preserve 'from . import X'.
            if (const auto root = namespaces.find("");
                root != namespaces.end() && !namespaces.contains(binding.value))
                result = lookup(*root->second, binding.value, final).value_or(Resolution{});
            else
                result = absolute(binding.value);
            break;
        case BindingKind::Alias:
            result = lexical(scope, binding.value, binding.at);
            break;
        }
        active.pop_back();
        return result;
    }

    std::optional<Resolution>
    wildcard(const Binding& star, const std::string& name) {
        if (std::ranges::find(active, &star) != active.end())
            return {};
        const auto source = namespaces.find(star.value);
        if (source == namespaces.end()) {
            const auto path = join(star.value, name);
            if (is_module_type(path) || path == "torch.nn")
                return Resolution{path};
            return {};
        }
        const Scope& scope = *source->second;
        if (scope.exports ? !scope.exports->contains(name) : name.starts_with('_'))
            return {};
        active.push_back(&star);
        auto result = lookup(scope, name, final);
        active.pop_back();
        return result;
    }

    std::optional<Resolution>
    lookup(const Scope& scope, const std::string& name, std::size_t at) {
        const auto found = scope.names.find(name);
        const Binding* visible = nullptr;
        if (found != scope.names.end()) {
            const auto& records = found->second;
            const auto after = std::lower_bound(
                records.begin(),
                records.end(),
                at,
                [](const Binding& b, std::size_t pos) { return b.at < pos; }
            );
            if (after != records.begin())
                visible = &after[-1];
        }
        for (auto it = scope.stars.rbegin(); it != scope.stars.rend(); ++it) {
            if (visible && it->at < visible->at)
                break;
            if (it->at < at) {
                if (auto result = wildcard(*it, name))
                    return it->until < at ? Resolution{{}, true} : *result;
            }
        }
        if (visible)
            return visible->until < at ? Resolution{{}, true} : follow(scope, *visible);
        // Binding anywhere in a function makes a name local throughout.
        if (scope.kind == Scope::Function && found != scope.names.end())
            return Resolution{{}, true};
        return {};
    }

    Resolution
    lexical(const Scope& scope, const std::string& path, std::size_t at) {
        const auto dot = path.find('.');
        const auto first = path.substr(0, dot);
        for (const Scope* current = &scope; current; current = current->parent) {
            if (auto result = lookup(*current, first, at)) {
                if (dot == std::string::npos || result->symbol.empty())
                    return *result;
                return absolute(result->symbol + path.substr(dot));
            }
            if (current->kind == Scope::Function)
                at = final;
        }
        if (first == "object")
            return {"builtins.object"};
        return {};
    }
};

// Merge the already computed parent linearizations and their declaration
// order. https://docs.python.org/3/howto/mro.html
bool
linearize(ClassDecl& cls, std::vector<std::span<const std::string>>& orders) {
    cls.mro.push_back(cls.symbol);
    orders.emplace_back(cls.bases);
    while (true) {
        std::erase_if(orders, [](const auto order) { return order.empty(); });
        if (orders.empty())
            return true;
        if (orders.size() == 1) {
            const auto rest = orders.front();
            cls.mro.insert(cls.mro.end(), rest.begin(), rest.end());
            return true;
        }
        const auto eligible = [&orders](const auto order) {
            return std::ranges::none_of(orders, [&](const auto other) {
                return std::find(other.begin() + 1, other.end(), order.front()) != other.end();
            });
        };
        const auto choice = std::ranges::find_if(orders, eligible);
        if (choice == orders.end())
            return false;
        const auto& next = choice->front();
        cls.mro.push_back(next);
        for (auto& order : orders)
            if (order.front() == next)
                order = order.subspan(1);
    }
}

void
classify(Index& index) {
    auto& classes = index.classes;
    std::unordered_map<std::string, std::size_t> ids;
    for (std::size_t i = 0; i < classes.size(); ++i)
        ids.emplace(classes[i].symbol, i);
    std::vector<std::vector<std::size_t>> derived(classes.size());
    std::vector<std::size_t> awaiting(classes.size());
    std::deque<std::size_t> ready;
    for (std::size_t i = 0; i < classes.size(); ++i) {
        for (const auto& base : classes[i].bases) {
            if (const auto parent = ids.find(base); parent != ids.end()) {
                derived[parent->second].push_back(i);
                ++awaiting[i];
            }
        }
        if (!awaiting[i])
            ready.push_back(i);
    }
    while (!ready.empty()) {
        const auto id = ready.front();
        ready.pop_front();
        auto& cls = classes[id];
        bool model = false;
        std::vector<std::span<const std::string>> orders;
        for (const auto& base : cls.bases) {
            if (const auto parent = ids.find(base); parent != ids.end()) {
                const auto& decl = classes[parent->second];
                if (decl.status == "dynamic_base")
                    cls.status = "dynamic_base";
                else if (decl.status == "unresolved_base" && cls.status.empty())
                    cls.status = "unresolved_base";
                model |= decl.model;
                orders.emplace_back(decl.mro);
            } else {
                model |= is_module_type(base);
                orders.emplace_back(&base, 1);
                if (!base.starts_with("torch.") && base != "builtins.object" && cls.status.empty())
                    cls.status = "unresolved_base";
            }
        }
        if (!linearize(cls, orders)) {
            cls.mro.resize(1);
            cls.status = "unresolved_base";
            model = false;
            index.diagnostics.push_back({"inconsistent_mro", cls.symbol, cls.node->location});
        }
        cls.model = model && cls.status != "dynamic_base";
        if (cls.model)
            cls.status = "static_model";
        else if (cls.status.empty())
            cls.status = "static_other";
        else
            index.diagnostics.push_back(
                {cls.status, cls.symbol + ": " + cls.status, cls.node->location}
            );
        for (const auto child : derived[id])
            if (--awaiting[child] == 0)
                ready.push_back(child);
    }
    for (std::size_t i = 0; i < classes.size(); ++i) {
        if (awaiting[i]) {
            auto& cls = classes[i];
            cls.status = "unresolved_base";
            index.diagnostics.push_back({"inheritance_cycle", cls.symbol, cls.node->location});
        }
    }
}
} // namespace

struct Index::Bindings {
    std::deque<Scope> scopes;
    std::vector<const Scope*> roots;
    std::unordered_map<std::string, Scope*> namespaces;

    Resolution
    resolve(std::size_t file, const Node& expression) const {
        const auto spelling = expression.dotted();
        if (spelling.empty())
            return {{}, true};
        const auto pos = expression.location.begin;
        const Scope& scope = roots.at(file)->at(pos);
        auto result = Resolver{namespaces, {}}.lexical(scope, spelling, pos);
        result.symbol = canonical_symbol(result.symbol);
        return result;
    }
};

std::string
Index::resolve(std::size_t file, const Node& expression) const {
    return bindings_->resolve(file, expression).symbol;
}

bool
Index::builtin(const Node& expression, std::string_view name) const {
    const Resolution resolved = bindings_->resolve(expression.location.file, expression);
    if (resolved.dynamic)
        return false;
    if (resolved.symbol.empty())
        return expression.kind == "Name" && expression.text("id") == name;
    return resolved.symbol.starts_with("builtins.")
           && std::string_view(resolved.symbol).substr(9) == name;
}

std::optional<std::string>
Index::spelling(std::size_t file, std::string_view symbol) const {
    if (symbol.empty() || file >= bindings_->roots.size())
        return {};
    const Scope& scope = *bindings_->roots[file];
    Resolver resolver{bindings_->namespaces, {}};
    const auto denotes = [&](const std::string& path) {
        const auto result = resolver.lexical(scope, path, final);
        return !result.dynamic && canonical_symbol(result.symbol) == symbol;
    };
    const std::string leaf(symbol.substr(symbol.rfind('.') + 1));
    if (denotes(leaf))
        return leaf;
    std::optional<std::string> best;
    for (const auto& [name, history] : scope.names) {
        if (history.empty() || history.back().kind == BindingKind::Dynamic)
            continue;
        const auto binding = resolver.lexical(scope, name, final);
        if (binding.dynamic || binding.symbol.empty())
            continue;
        std::string path = name;
        if (canonical_symbol(binding.symbol) != symbol) {
            if (!symbol.starts_with(binding.symbol + "."))
                continue;
            const auto suffix = symbol.substr(binding.symbol.size());
            if (suffix.find_first_of("@<") != std::string_view::npos)
                continue;
            path += suffix;
            if (!denotes(path))
                continue;
        }
        if (!best || path.size() < best->size() || (path.size() == best->size() && path < *best))
            best = std::move(path);
    }
    return best;
}

Index
index_project(std::span<const SourceFile> files) {
    Index result;
    auto bindings = std::make_shared<Index::Bindings>();
    Names declarations;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto& file = files[i];
        Scope& scope = bindings->scopes.emplace_back(
            Scope{Scope::Module, file.module, nullptr, {i, 0, file.text.size()}, {}, {}, {}, {}}
        );
        bindings->roots.push_back(&scope);
        if (!bindings->namespaces.emplace(file.module, &scope).second)
            throw std::invalid_argument("ambiguous Python module: " + file.module);
        Collector{result, file, bindings->scopes, bindings->namespaces, declarations}
            .statements(scope, file.tree.root(), "");
    }
    for (ClassDecl& cls : result.classes) {
        for (const Node* base : cls.node->children("bases")) {
            auto resolved = bindings->resolve(cls.file, *base);
            if (resolved.dynamic)
                cls.status = "dynamic_base";
            else if (resolved.symbol.empty() && cls.status.empty())
                cls.status = "unresolved_base";
            cls.bases.push_back(
                resolved.symbol.empty() ? std::string(files[cls.file].slice(base->location))
                                        : std::move(resolved.symbol)
            );
        }
    }
    classify(result);
    result.bindings_ = std::move(bindings);
    return result;
}
} // namespace proofline::semantics::python
