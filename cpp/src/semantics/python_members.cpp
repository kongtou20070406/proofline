#include "placement_literals.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/python/catalog.hpp"
#include "python/members.hpp"

#include <algorithm>
#include <charconv>
#include <memory>
#include <string_view>
#include <unordered_map>

namespace proofline::semantics::python {

std::string
receiver_name(const Node& method) {
    if (const Node* signature = method.child("args")) {
        for (const auto field : {"posonlyargs", "args"}) {
            if (const Node* receiver = signature->first(field))
                return std::string(receiver->text("arg"));
        }
    }
    return {};
}

std::string
member_name(const Node& expression, std::string_view receiver) {
    if (expression.kind == "Attribute") {
        const Node* base = expression.child("value");
        if (base && base->kind == "Name" && base->text("id") == receiver)
            return std::string(expression.text("attr"));
        if (base)
            if (const std::string parent = member_name(*base, receiver); !parent.empty())
                return parent + "." + std::string(expression.text("attr"));
    } else if (expression.kind == "Subscript") {
        const std::string key = slot_key(*expression.child("slice"));
        if (!key.empty())
            if (const std::string parent = member_name(*expression.child("value"), receiver);
                !parent.empty())
                return parent + "[" + key + "]";
    }
    return {};
}

// Quote decoded keys rather than source tokens, so d["a"] and d['a'] bind
// the same slot while the call's original spelling survives in its location.
std::string
slot_key(const Node& key) {
    if (key.text("value_type") == "int")
        return std::string(key.text("value"));
    if (key.kind == "UnaryOp" && key.child("operand")->text("value_type") == "int") {
        const std::string_view sign = key.child("op")->kind;
        if (sign == "UAdd" || sign == "USub")
            return (sign == "USub" ? "-" : "") + std::string(key.child("operand")->text("value"));
    }
    if (key.text("value_type") != "str")
        return {};
    return quoted_key(key.text("value"));
}

std::optional<std::size_t>
slot_index(std::string_view key, std::optional<std::size_t> length) {
    const bool relative = key.starts_with('-');
    if (relative)
        key.remove_prefix(1);
    if (key.empty())
        return {};
    std::size_t value{};
    const char* end = key.data() + key.size();
    const auto [last, error] = std::from_chars(key.data(), end, value);
    if (error != std::errc{} || last != end)
        return {};
    if (relative && value != 0) {
        if (!length || value > *length)
            return {};
        value = *length - value;
    }
    if (length && value >= *length)
        return {};
    return value;
}

std::vector<Formal>
formals(const Node& signature) {
    // Python aligns positional defaults to the last N positional slots.
    // Keyword-only defaults instead keep holes for required arguments.
    std::vector<Formal> result;
    const auto defaults = signature.children("defaults");
    const std::size_t count =
        signature.children("posonlyargs").size() + signature.children("args").size();
    std::size_t i = 0;
    for (const std::string key : {"posonlyargs", "args"}) {
        for (const Node* node : signature.children(key)) {
            const std::size_t offset = count - defaults.size();
            result.push_back({*node, key, i < offset ? nullptr : defaults[i - offset]});
            ++i;
        }
    }
    if (const Node* node = signature.child("vararg"))
        result.push_back({*node, "vararg", nullptr});
    i = 0;
    for (const Node* node : signature.children("kwonlyargs"))
        result.push_back({*node, "kwonlyargs", signature.children("kw_defaults")[i++]});
    if (const Node* node = signature.child("kwarg"))
        result.push_back({*node, "kwarg", nullptr});
    return result;
}

namespace {

const Node*
argument(const Node& call, std::size_t position, std::string_view name) {
    const auto args = call.children("args");
    if (position < args.size())
        return args[position];
    for (const Node* keyword : call.children("keywords")) {
        if (keyword->text("arg") == name)
            return keyword->child("value");
    }
    return nullptr;
}

// An initializer denotes one object, possibly a container. Keep its tree
// until it is assigned: a local list, a factory result and a literal have
// the same slot semantics and can be nested in any combination.
struct Object {
    Member value;

    enum Form { Atom, Sequence, Mapping, Ordered } form = Atom;

    std::vector<Object> items;
    std::string key;
    // A comprehension has one symbolic body and its trip count.
    std::string repetitions;

    [[nodiscard]] std::optional<std::size_t>
    find(std::string_view label) const {
        if (form == Atom || label.empty())
            return {};
        if (label.front() == '"') {
            const auto found = std::ranges::find(items, label, &Object::key);
            if (found != items.end())
                return static_cast<std::size_t>(found - items.begin());
        } else if (form == Sequence) {
            const auto first_template = std::ranges::find_if(items, [](const Object& child) {
                return !child.repetitions.empty();
            });
            if (first_template != items.end() && label.front() == '-')
                return {};
            return slot_index(label, static_cast<std::size_t>(first_template - items.begin()));
        }
        return {};
    }

    // Both an OrderedDict and a later module registration replace an existing
    // name in place. Numeric indexing still follows its first insertion.
    void
    put(std::string label, Object item) {
        if (const auto i = find(label)) {
            item.key = items[*i].key;
            items[*i] = std::move(item);
        } else {
            item.key = std::move(label);
            items.push_back(std::move(item));
        }
    }
};

bool
container(std::string_view target) {
    return target == "torch.nn.Sequential"
           || target == "torch.nn.ModuleList"
           || target == "torch.nn.ModuleDict"
           || target == "torch.nn.ParameterList"
           || target == "torch.nn.ParameterDict";
}

class Members {
public:
    Members(
        std::span<const SourceFile> files,
        std::size_t file,
        const Definitions& definitions,
        const Index& index,
        const ModelTypes& model_types
    )
        : files_(files),
          file_(files[file]),
          definitions_(definitions),
          index_(index),
          model_types_(model_types) {}

    std::vector<Member>
    collect(const Node& cls) {
        const Node* init = nullptr;
        for (const Node* stmt : cls.children("body")) {
            if (stmt->kind == "FunctionDef" && stmt->text("name") == "__init__")
                init = stmt;
            else
                inspect(*stmt);
        }
        if (init) {
            receiver_ = receiver_name(*init);
            if (const Node* signature = init->child("args")) {
                for (const auto& formal : formals(*signature))
                    if (formal.default_value)
                        defaults_.emplace(formal.parameter.text("arg"), formal.default_value);
            }
            for (const Node* stmt : init->children("body"))
                inspect(*stmt);
        }
        // A later assignment can replace an entire module tree. Emit only
        // final bindings while keeping the declaration order of outer members.
        std::vector<Member> result;
        result.reserve(fields_.size());
        for (auto& field : fields_)
            result.push_back(std::move(field.value));
        for (std::size_t i = 0; i < fields_.size(); ++i)
            if (container(result[i].target))
                publish(result, i, fields_[i]);
        return result;
    }

    Attributes
    constructor(const Node& call, const std::string& target) const {
        const auto model = model_types_.find(target);
        const std::string& resolved = model == model_types_.end() ? target : model->second;
        if (!is_module_type(resolved))
            return {};
        Attributes attributes{{"constructor", resolved}};
        if (resolved != target)
            attributes["implementation"] = target;
        if (!container(resolved))
            configuration(attributes, call, resolved, true);
        return attributes;
    }

private:
    std::span<const SourceFile> files_;
    const SourceFile& file_;
    const Definitions& definitions_;
    const Index& index_;
    const ModelTypes& model_types_;
    std::string receiver_;
    std::unordered_map<std::string, const Node*> defaults_;
    std::unordered_map<std::string, Object> locals_;
    std::unordered_map<std::string, std::size_t> names_;
    std::vector<Object> fields_;
    std::unordered_set<std::string> active_factories_;

    void
    note_defaults(const Node& node, Attributes& attributes) const {
        // Keep dimensions symbolic even when an example constructor would use defaults.
        if (node.kind == "Name") {
            const std::string name(node.text("id"));
            if (const auto it = defaults_.find(name); it != defaults_.end())
                attributes["default." + name] = file_.slice(it->second->location);
            if (const auto local = locals_.find(name); local != locals_.end()) {
                const auto& attrs = local->second.value.attributes;
                if (attrs.contains("value") && local->second.value.kind == "field")
                    attributes["local." + name] = attrs.at("value");
            }
        } else {
            for (const Field& field : node.fields)
                for (const Node* child : field.children())
                    if (child)
                        note_defaults(*child, attributes);
        }
    }

    std::string
    expression(const Node& node, Attributes& attributes) const {
        // A dimension may be bound once and reused by multiple constructors.
        // Substitute only a known whole scalar, never rewrite arbitrary Python.
        const Member* binding = nullptr;
        if (node.kind == "Name") {
            const auto variable = locals_.find(std::string(node.text("id")));
            if (variable != locals_.end())
                binding = &variable->second.value;
        } else if (node.kind == "Attribute") {
            const auto field = names_.find(member_name(node, receiver_));
            if (field != names_.end())
                binding = &fields_[field->second].value;
        }
        if (binding && binding->kind == "field" && binding->attributes.contains("value")) {
            for (const auto& [key, value] : binding->attributes)
                if (key.starts_with("default.") || key.starts_with("local."))
                    attributes[key] = value;
            return binding->attributes.at("value");
        }
        note_defaults(node, attributes);
        return std::string(file_.slice(node.location));
    }

    void
    arguments(Member& module, const Node& call) const {
        // The linker binds actuals to the defining constructor, which may be
        // inherited from a class outside this module.
        const auto add = [&](const std::string& slot, const Node& value) {
            module.attributes[slot] = expression(value, module.attributes);
            // Wrappers often receive an already constructed layer. Retain
            // its resolved identity alongside the source spelling, so the
            // linker need not parse Python or guess an import alias.
            if (value.kind != "Name" && value.kind != "Attribute" && value.kind != "Call")
                return;
            const Member inner = evaluate(value).value;
            if (inner.kind != "module")
                return;
            module.attributes[slot + ".target"] = inner.target;
            for (const auto& [key, text] : inner.attributes)
                module.attributes[slot + "." + key] = text;
        };
        std::size_t position = 0;
        for (const Node* arg : call.children("args")) {
            if (arg->kind == "Starred")
                module.attributes["dynamic"] = "true";
            add("arg." + std::to_string(position++), *arg);
        }
        for (const Node* keyword : call.children("keywords")) {
            if (keyword->text("arg").empty()) {
                module.attributes["dynamic"] = "true";
                continue;
            }
            add("kw." + std::string(keyword->text("arg")), *keyword->child("value"));
        }
    }

    std::string
    symbol(const Node& value) const {
        if (const Object* prior = lookup(*this, value)) {
            const auto binding = prior->value.attributes.find("symbol");
            return binding == prior->value.attributes.end() ? std::string{} : binding->second;
        }
        return index_.resolve(value.location.file, value);
    }

    std::string
    device(const Node& value) const {
        if (value.text("value_type") == "str")
            return std::string(literal_device(value.text("value")));
        if (const Object* prior = lookup(*this, value)) {
            const auto location = prior->value.attributes.find("device.target");
            if (location != prior->value.attributes.end())
                return location->second;
            const auto literal = prior->value.attributes.find("string");
            if (literal != prior->value.attributes.end())
                return std::string(literal_device(literal->second));
        }
        if (value.kind != "Call" || symbol(*value.child("func")) != "torch.device")
            return {};
        const Node* type = argument(value, 0, "type");
        if (!type)
            type = argument(value, 0, "device");
        if (!type)
            return {};
        std::string result = device(*type);
        if (const Node* index = argument(value, 1, "index");
            index && index->text("value_type") == "int")
            result += ":" + std::string(index->text("value"));
        return std::string(literal_device(result));
    }

    std::string
    dtype(const Node& value) const {
        const std::string resolved = symbol(value);
        if (!resolved.starts_with("torch.") || literal_dtype(resolved).empty())
            return {};
        return resolved;
    }

    void
    configuration(
        Attributes& attributes,
        const Node& call,
        const std::string& target,
        bool literals_only = false
    ) const {
        const auto formals = constructor_parameters(target);
        const auto bind = [&](const std::string& name, const Node& arg) {
            // Constructor SSA retains dynamic values on input edges. On a
            // declaration, keep the expression for workload substitution.
            if (literals_only && arg.kind != "Constant")
                return;
            attributes[name] = expression(arg, attributes);
            if (name == "activation" || name == "dtype" || name == "device") {
                const std::string resolved = name == "device"  ? device(arg)
                                             : name == "dtype" ? dtype(arg)
                                                               : symbol(arg);
                if (!resolved.empty())
                    attributes[name + ".target"] = resolved;
            }
            if (name == "normalized_shape") {
                if (arg.text("value_type") == "int")
                    attributes["normalized_rank"] = "1";
                else if (arg.kind == "Tuple" || arg.kind == "List") {
                    const auto axes = arg.children("elts");
                    if (std::ranges::none_of(axes, [](const Node* n) {
                            return n->kind == "Starred";
                        }))
                        attributes["normalized_rank"] = std::to_string(axes.size());
                }
            }
        };
        std::size_t position = 0;
        for (const Node* value : call.children("args")) {
            if (value->kind == "Starred") {
                attributes["dynamic"] = "true";
                break;
            }
            bind(
                position < formals.size() ? std::string(formals[position])
                                          : "arg." + std::to_string(position),
                *value
            );
            ++position;
        }
        for (const Node* keyword : call.children("keywords")) {
            const std::string name(keyword->text("arg"));
            if (name.empty())
                attributes["dynamic"] = "true";
            else
                bind(name, *keyword->child("value"));
        }
        normalize_constructor(attributes);
    }

    void
    factory(Member& member, const Node& call, const std::string& target) const {
        auto args = call.children("args");
        if (const Node* size = argument(call, 0, "size")) {
            if (size->kind == "List" || size->kind == "Tuple")
                args = size->children("elts");
            else if (args.empty() || target == "torch.full")
                return;
        } else {
            return;
        }
        Shape shape;
        for (const Node* dim : args) {
            if (dim->kind == "Starred")
                return;
            shape.push_back(expression(*dim, member.attributes));
        }
        member.type.shape = std::move(shape);
        for (const Node* kw : call.children("keywords")) {
            const Node& value = *kw->child("value");
            const std::string key(kw->text("arg"));
            if (key == "dtype" || key == "device") {
                member.attributes[key] = expression(value, member.attributes);
                std::string& hint = key == "device" ? member.type.device : member.type.dtype;
                hint = key == "device" ? device(value) : dtype(value);
                if (!hint.empty())
                    member.attributes[key + ".target"] = hint;
            }
        }
    }

    bool
    bind_factory(const Members& caller, const Node& call, const Node& signature) {
        for (const Node* keyword : call.children("keywords"))
            if (keyword->text("arg").empty())
                return false;
        std::size_t position = 0;
        for (const auto& formal : formals(signature)) {
            const std::string name(formal.parameter.text("arg"));
            const Node* actual = argument(call, position++, name);
            if (formal.kind == "vararg"
                || formal.kind == "kwarg"
                || (actual && actual->kind == "Starred"))
                return false;
            // Bind an actual where it was supplied; a default belongs to the
            // factory's lexical scope. Module values keep their descendants.
            const Members& source = actual ? caller : *this;
            const Node* value = actual ? actual : formal.default_value;
            if (!value)
                return false;
            Object item = source.evaluate(*value);
            if (item.value.kind == "field" && !item.value.attributes.contains("value"))
                item.value.attributes["value"] = source.expression(*value, item.value.attributes);
            locals_.emplace(name, std::move(item));
        }
        return true;
    }

    // Only the declaration importer needs the object returned by a helper.
    // Forward calls retain their original target; walking a helper chain at
    // every call site would turn ordinary functional code into quadratic work.
    std::optional<Object>
    module_factory(const Node& call, const std::string& target) const {
        auto fn = definitions_.find(target);
        if (fn == definitions_.end())
            return {};
        const Members* caller = this;
        const Node* actuals = &call;
        std::unique_ptr<Members> frame;
        std::unordered_set<std::string> active = active_factories_;
        while (fn != definitions_.end()) {
            const FunctionDecl& decl = *fn->second;
            const Node& definition = *decl.node;
            if (!decl.owner.empty()
                || !definition.children("decorator_list").empty()
                || !active.insert(fn->first).second)
                return {};
            auto body = definition.children("body");
            if (!body.empty()
                && body.front()->kind == "Expr"
                && body.front()->child("value")->text("value_type") == "str")
                body = body.subspan(1);
            if (body.empty() || body.back()->kind != "Return")
                return {};
            const Node* returned = body.back()->child("value");
            if (!returned || (returned->kind != "Call" && returned->kind != "Name"))
                return {};
            const auto type = returned->kind == "Call"
                                  ? index_.resolve(decl.file, *returned->child("func"))
                                  : std::string{};
            if (returned->kind == "Call"
                && !is_module_type(type)
                && !model_types_.contains(type)
                && !definitions_.contains(type))
                return {};
            auto scope =
                std::make_unique<Members>(files_, decl.file, definitions_, index_, model_types_);
            scope->active_factories_ = std::move(active);
            if (!scope->bind_factory(*caller, *actuals, *definition.child("args")))
                return {};
            // A straight-line builder may bind local children before returning
            // the assembled container. A control-dependent return stays opaque.
            for (const Node* statement : body.first(body.size() - 1)) {
                if (statement->kind != "Assign" && statement->kind != "AnnAssign")
                    return {};
                scope->inspect(*statement);
            }
            fn = definitions_.find(type);
            if (fn == definitions_.end()) {
                Object result = scope->evaluate(*returned);
                if (result.value.kind != "module")
                    return {};
                result.value.attributes["factory"] = target;
                return result;
            }
            active = std::move(scope->active_factories_);
            actuals = returned;
            frame = std::move(scope);
            caller = frame.get();
        }
        return {};
    }

    static std::string
    label(const Node& node) {
        return node.kind == "Attribute" ? quoted_key(node.text("attr"))
                                        : slot_key(*node.child("slice"));
    }

    // Reading a slot and assigning a slot follow the same object path, so
    // replacements are applied before wildcard summaries are derived.
    template <class Environment>
    static auto
    lookup(Environment& scope, const Node& node) -> decltype(&scope.fields_.front()) {
        if (node.kind == "Name") {
            const auto local = scope.locals_.find(std::string(node.text("id")));
            return local == scope.locals_.end() ? nullptr : &local->second;
        }
        if (node.kind != "Attribute" && node.kind != "Subscript")
            return nullptr;
        const auto field = scope.names_.find(member_name(node, scope.receiver_));
        if (field != scope.names_.end())
            return &scope.fields_[field->second];
        if (auto* parent = lookup(scope, *node.child("value")))
            if (const auto index = parent->find(label(node)))
                return &parent->items[*index];
        return nullptr;
    }

    Object
    evaluate(const Node& node) const {
        if (const Object* selected = lookup(*this, node)) {
            Object value = *selected;
            if (const std::string name = member_name(node, receiver_); !name.empty())
                value.value.attributes["alias"] = name;
            return value;
        }
        if (node.kind == "Attribute") {
            if (const Object* parent = lookup(*this, *node.child("value"))) {
                const std::string_view role = node.text("attr");
                if (const auto state = module_state(parent->value, role)) {
                    Object parameter;
                    parameter.value.kind = state_kind(parent->value, role) == StateKind::Buffer
                                               ? "buffer"
                                               : "parameter";
                    parameter.value.type = *state;
                    if (const std::string name = member_name(node, receiver_); !name.empty())
                        parameter.value.attributes["alias"] = name;
                    return parameter;
                }
            }
        }
        if (node.kind == "BinOp") {
            const Node& rhs = *node.child("right");
            if (rhs.kind == "Constant"
                && (rhs.text("value_type") == "float" || rhs.text("value_type") == "int")) {
                Object left = evaluate(*node.child("left"));
                if (left.value.type.shape) {
                    left.value.kind = "field";
                    left.value.attributes.erase("alias");
                    return left;
                }
            }
        }
        Object object;
        Member& result = object.value;
        result.kind = "field";
        if (node.kind != "Call") {
            if (node.kind == "List"
                || node.kind == "Tuple"
                || node.kind == "Dict"
                || node.kind == "ListComp"
                || node.kind == "GeneratorExp")
                elements(object, node);
            // Configuration objects commonly express a missing dimension
            // as "fallback if cfg.width is None else cfg.width". Preserve
            // this choice until the query supplies concrete dimensions.
            if (node.kind == "IfExp") {
                const Node& test = *node.child("test");
                if (test.kind == "Compare"
                    && test.children("ops").size() == 1
                    && test.first("ops")->kind == "Is"
                    && test.first("comparators")->text("value_type") == "NoneType"
                    && test.child("left")->dotted() == node.child("orelse")->dotted()
                    && !test.child("left")->dotted().empty()) {
                    result.attributes["optional"] = test.child("left")->dotted();
                    result.attributes["fallback"] =
                        expression(*node.child("body"), result.attributes);
                }
            }
            if (node.kind == "Constant") {
                result.attributes["value_kind"] = "scalar";
                if (node.text("value_type") == "str")
                    result.attributes["string"] = node.text("value");
            } else if (node.kind == "Name" || node.kind == "Attribute") {
                const std::string binding = symbol(node);
                if (binding.starts_with("torch."))
                    result.attributes["symbol"] = binding;
            }
            result.attributes["value"] = expression(node, result.attributes);
            return object;
        }
        const Node& function = *node.child("func");
        const std::string symbol = index_.resolve(node.location.file, function);
        const auto model = model_types_.find(symbol);
        const std::string& target = model == model_types_.end() ? symbol : model->second;
        if (symbol != target)
            result.attributes["implementation"] = symbol;
        if (target == "torch.nn.Parameter"
            || target == "torch.nn.parameter.Parameter"
            || target == "torch.nn.Buffer"
            || target == "torch.nn.parameter.Buffer") {
            if (const Node* data = argument(node, 0, "data"))
                result = evaluate(*data).value;
            result.kind = target.ends_with(".Buffer") ? "buffer" : "parameter";
        } else if (is_module_type(target) || model_types_.contains(target)) {
            result.kind = "module";
            if (container(target))
                collection(object, node, target);
            else if (model_types_.contains(target))
                arguments(result, node);
            else
                configuration(result.attributes, node, target);
        } else if (target == "torch.device") {
            if (const std::string concrete = device(node); !concrete.empty())
                result.attributes["device.target"] = concrete;
        } else if (target == "collections.OrderedDict") {
            ordered(object, node);
        } else if (node.children("args").size() == 2 && index_.builtin(function, "hasattr")) {
            const Node& attribute = *node.children("args")[1];
            const std::string root = index_.resolve(node.location.file, *node.first("args"));
            if (!root.empty() && attribute.text("value_type") == "str")
                result.attributes["capability"] = root + "." + std::string(attribute.text("value"));
        } else if (
            target == "torch.empty"
            || target == "torch.ones"
            || target == "torch.zeros"
            || target == "torch.randn"
            || target == "torch.rand"
            || target == "torch.full"
        ) {
            factory(result, node, target);
        } else if (function.kind == "Attribute") {
            const auto method = function.text("attr");
            if (method == "triu" || method == "tril" || method == "contiguous")
                return evaluate(*function.child("value"));
        }
        // A separately compiled constructor may become a known model
        // symbol at link time. Preserve its actuals until then.
        if (result.kind == "field" && !target.empty() && !target.starts_with("torch.")) {
            if (auto module = module_factory(node, target))
                return std::move(*module);
            arguments(result, node);
        }
        result.target = target;
        return object;
    }

    Object
    slot(const Node& expr) const {
        Object object = evaluate(expr);
        object.value.location = expr.location;
        return object;
    }

    static void
    extend(Object& sequence, Object extra) {
        if (extra.form == Object::Atom) {
            sequence.form = Object::Atom;
            sequence.items.clear();
            return;
        }
        for (auto& item : extra.items)
            sequence.items.push_back(std::move(item));
        for (auto& [key, value] : extra.value.attributes)
            if (key.starts_with("default.") || key.starts_with("local."))
                sequence.value.attributes.emplace(key, std::move(value));
    }

    std::string
    trip_count(const Node& iter, Attributes& attributes) const {
        if (iter.kind == "Call"
            && index_.builtin(*iter.child("func"), "range")
            && iter.children("args").size() == 1
            && iter.children("keywords").empty())
            return expression(*iter.first("args"), attributes);
        return "?";
    }

    bool
    bind_item(const Node& target, Object item) {
        if (target.kind == "Name") {
            const std::string name(target.text("id"));
            locals_.insert_or_assign(name, std::move(item));
            defaults_.erase(name);
            return true;
        }
        const auto parts = target.children("elts");
        if (parts.empty() || item.form != Object::Sequence || item.items.size() != parts.size())
            return false;
        for (std::size_t i = 0; i < parts.size(); ++i)
            if (!bind_item(*parts[i], std::move(item.items[i])))
                return false;
        return true;
    }

    // A literal iterable carries distinct constructor actuals. Preserve
    // those occurrences; the range case below has just one template.
    bool
    comprehension(Object& result, const Node& generator, const Node& body) const {
        const Node& iterable = *generator.child("iter");
        if (iterable.kind != "List"
            && iterable.kind != "Tuple"
            && iterable.kind != "Name"
            && iterable.kind != "Attribute")
            return false;
        Object source = evaluate(iterable);
        if (source.form != Object::Sequence
            || std::ranges::any_of(source.items, [](const auto& item) {
                   return !item.repetitions.empty();
               }))
            return false;
        const Node& target = *generator.child("target");
        if (target.kind == "Name" && body.kind == "Name" && body.text("id") == target.text("id")) {
            result.items = std::move(source.items);
            return true;
        }
        Members scope(*this);
        for (Object& item : source.items) {
            if (!scope.bind_item(target, std::move(item))) {
                result.items.clear();
                return false;
            }
            result.items.push_back(scope.slot(body));
        }
        return true;
    }

    void
    elements(Object& sequence, const Node& node) const {
        if (node.kind == "ListComp" || node.kind == "GeneratorExp") {
            sequence.form = Object::Sequence;
            const auto generators = node.children("generators");
            const bool single = generators.size() == 1 && generators[0]->children("ifs").empty();
            if (single && comprehension(sequence, *generators[0], *node.child("elt")))
                return;
            Object item = slot(*node.child("elt"));
            item.repetitions =
                single ? trip_count(*generators[0]->child("iter"), sequence.value.attributes) : "?";
            sequence.items.push_back(std::move(item));
            return;
        }
        const bool dict = node.kind == "Dict";
        sequence.form = dict ? Object::Mapping : Object::Sequence;
        const auto values = node.children(dict ? "values" : node.kind == "Call" ? "args" : "elts");
        const auto keys = node.children("keys");
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (dict && (!keys[i] || keys[i]->text("value_type") != "str")) {
                sequence.form = Object::Atom;
                sequence.items.clear();
                return;
            }
            if (!dict && values[i]->kind == "Starred") {
                extend(sequence, evaluate(*values[i]->child("value")));
                if (sequence.form == Object::Atom)
                    return;
                continue;
            }
            Object item = slot(*values[i]);
            if (dict)
                sequence.put(slot_key(*keys[i]), std::move(item));
            else
                sequence.items.push_back(std::move(item));
        }
    }

    void
    ordered(Object& object, const Node& node) const {
        if (node.children("args").size() > 1)
            return;
        object.form = Object::Ordered;
        const Node* arg = node.kind == "Call" ? node.first("args") : &node;
        if (arg) {
            if (arg->kind == "List" || arg->kind == "Tuple") {
                for (const Node* entry : arg->children("elts")) {
                    const auto pair = entry->children("elts");
                    if (pair.size() != 2 || pair[0]->text("value_type") != "str") {
                        object.form = Object::Atom;
                        return;
                    }
                    object.put(slot_key(*pair[0]), slot(*pair[1]));
                }
            } else {
                Object mapping = evaluate(*arg);
                if (mapping.form != Object::Ordered && mapping.form != Object::Mapping) {
                    object.form = Object::Atom;
                    return;
                }
                object.items = std::move(mapping.items);
            }
        }
        for (const Node* keyword : node.children("keywords")) {
            if (keyword->text("arg").empty()) {
                object.form = Object::Atom;
                return;
            }
            object.put(quoted_key(keyword->text("arg")), slot(*keyword->child("value")));
        }
    }

    void
    collection(Object& object, const Node& node, const std::string& target) const {
        if (target == "torch.nn.Sequential") {
            // OrderedDict supplies registration names. Sequence indexing is
            // still by ordinal, including slots accessed through a factory.
            if (node.children("args").size() == 1 && node.first("args")->kind != "Starred") {
                Object item = slot(*node.first("args"));
                object.form = Object::Sequence;
                if (item.form == Object::Ordered)
                    object.items = std::move(item.items);
                else
                    object.items.push_back(std::move(item));
            } else
                elements(object, node);
            return;
        }
        const bool dictionary = target.ends_with("Dict");
        const auto formal = constructor_parameters(target);
        const Node* argument_node = argument(node, 0, formal.empty() ? "" : formal.front());
        if (!argument_node) {
            if (node.children("keywords").empty())
                object.form = dictionary ? Object::Mapping : Object::Sequence;
            return;
        }
        if (dictionary && (argument_node->kind == "Tuple" || argument_node->kind == "List")) {
            ordered(object, *argument_node);
            return;
        }
        Object entries = evaluate(*argument_node);
        if (dictionary ? entries.form != Object::Mapping && entries.form != Object::Ordered
                       : entries.form != Object::Sequence)
            return;
        object.form = entries.form;
        object.items = std::move(entries.items);
        for (auto& [key, value] : entries.value.attributes)
            if (key.starts_with("default.") || key.starts_with("local."))
                object.value.attributes.emplace(key, std::move(value));
    }

    // Only facts shared by every element apply to a symbolic iteration.
    // Intersect descendants as well as root descriptors: sequences with
    // different children can still share an outer definition.
    static bool
    intersect(Object& common, const Object& item) {
        if (common.value.kind != item.value.kind || common.value.target != item.value.target)
            return false;
        // Omitting an option asks for the framework default. A varying option
        // is supplied but unknown, e.g. alternating exact and tanh GELU.
        const auto formals = constructor_parameters(item.value.target);
        for (const std::string_view key : formals) {
            const auto prior = common.value.attributes.find(key);
            const auto next = item.value.attributes.find(key);
            if (prior == common.value.attributes.end() && next == item.value.attributes.end())
                continue;
            if (prior == common.value.attributes.end()
                || next == item.value.attributes.end()
                || prior->second != next->second)
                common.value.attributes[std::string(key)].clear();
        }
        std::erase_if(common.value.attributes, [&](const auto& pair) {
            if (pair.second.empty() && std::ranges::find(formals, pair.first) != formals.end())
                return false;
            const auto it = item.value.attributes.find(pair.first);
            return it == item.value.attributes.end() || it->second != pair.second;
        });
        if (common.form == item.form && common.items.size() == item.items.size()) {
            bool equal = true;
            for (std::size_t i = 0; i < common.items.size(); ++i) {
                Object& left = common.items[i];
                const Object& right = item.items[i];
                if (left.key != right.key
                    || left.repetitions != right.repetitions
                    || !intersect(left, right)) {
                    equal = false;
                    break;
                }
            }
            if (equal)
                return true;
        }
        common.form = Object::Atom;
        common.items.clear();
        return true;
    }

    static void
    publish(
        std::vector<Member>& result,
        std::size_t index,
        const Object& object,
        bool summary = false
    ) {
        if (object.form == Object::Atom)
            return;
        const std::string parent = result[index].name;
        const bool dict = result[index].target.ends_with("Dict");
        const bool parameters = result[index].target.starts_with("torch.nn.Parameter");
        const auto emit = [&](const Object& item, const std::string& key) {
            if (item.value.kind != "module" && !parameters)
                return;
            const std::size_t id = result.size();
            Member& field = result.emplace_back(item.value);
            if (parameters && field.kind != "module")
                field.kind = "parameter";
            field.name = parent + "[" + key + "]";
            field.attributes["container"] = parent;
            field.attributes["item"] = key;
            if (!dict && !item.key.empty() && key != "*") {
                field.attributes["registration"] = item.key;
                result[index].attributes["slot." + item.key] = key;
            }
            if (container(field.target))
                publish(result, id, item, summary || (key == "*" && item.repetitions.empty()));
        };
        bool homogeneous = true;
        std::optional<Object> common;
        std::size_t fixed = 0;
        std::string symbolic;
        for (const auto& item : object.items) {
            const auto run = slot_index(item.repetitions, {});
            if (run == 0)
                continue;
            if (homogeneous) {
                if (item.value.kind != "module" && !parameters)
                    homogeneous = false;
                else if (!common)
                    common = item;
                else
                    homogeneous = intersect(*common, item);
            }
            if (item.repetitions.empty()) {
                if (symbolic.empty())
                    emit(item, dict ? item.key : std::to_string(fixed));
                ++fixed;
            } else if (run && symbolic.empty() && object.items.size() > 1) {
                // A fixed repetition followed by another layer has a known
                // interval, but its body is still a single declaration.
                const std::string first = std::to_string(fixed);
                emit(item, first);
                if (*run > 1)
                    result[index].attributes["run." + first] = item.repetitions;
                fixed += *run;
            } else if (symbolic.empty())
                symbolic = item.repetitions;
            else if (symbolic == "?" || item.repetitions == "?")
                symbolic = "?";
            else
                symbolic = "(" + symbolic + ")+(" + item.repetitions + ")";
        }
        if (symbolic.empty())
            result[index].attributes["length"] = std::to_string(fixed);
        else if (symbolic != "?")
            result[index].attributes["length"] =
                fixed ? std::to_string(fixed) + "+(" + symbolic + ")" : symbolic;
        // A summary is already an intersection. Repeating intersections of
        // fixed descendants at every nesting depth grows exponentially.
        // Comprehension slots are declarations, so always retain them.
        if (homogeneous && common && (!summary || !symbolic.empty()))
            emit(*common, "*");
    }

    void
    assign(const std::string& name, Object object, SourceSpan location) {
        object.value.name = name;
        object.value.location = location;
        const auto [it, fresh] = names_.emplace(name, fields_.size());
        if (fresh)
            fields_.push_back(std::move(object));
        else
            fields_[it->second] = std::move(object);
    }

    static Object
    conditional() {
        Object result;
        result.value.kind = "field";
        result.value.attributes["conditional"] = "true";
        return result;
    }

    void
    bind(const Node& target, const Node* value, SourceSpan at, bool guarded) {
        if (target.kind == "Tuple" || target.kind == "List") {
            const auto destinations = target.children("elts");
            const auto sources = value ? value->children("elts") : std::span<const Node* const>{};
            for (std::size_t i = 0; i < destinations.size(); ++i)
                bind(
                    *destinations[i],
                    sources.size() == destinations.size() ? sources[i] : nullptr,
                    at,
                    guarded
                );
            return;
        }
        Object field;
        if (guarded)
            field = conditional();
        else if (value)
            field = evaluate(*value);
        else
            field.value.kind = "field";
        if (target.kind == "Name") {
            const std::string name(target.text("id"));
            if (receiver_.empty() && active_factories_.empty()) {
                assign(name, std::move(field), at);
            } else {
                locals_[name] = std::move(field);
                defaults_.erase(name);
            }
        } else if (target.kind == "Subscript" || target.kind == "Attribute") {
            if (Object* parent = lookup(*this, *target.child("value"));
                parent && parent->form != Object::Atom) {
                const std::string key = label(target);
                const auto prior = parent->find(key);
                if (prior || (parent->form != Object::Sequence && !key.empty())) {
                    if (!value && prior)
                        parent->items.erase(parent->items.begin() + *prior);
                    else {
                        field.value.location = at;
                        parent->put(key, std::move(field));
                    }
                    return;
                }
                if (target.kind == "Subscript") {
                    parent->form = Object::Atom;
                    parent->items.clear();
                    return;
                }
            }
            if (const std::string name = member_name(target, receiver_); !name.empty())
                assign(name, std::move(field), at);
        }
    }

    void
    inspect(const Node& statement, bool guarded = false, const Node* loop = nullptr) {
        // A constructor branch is not a permanent object binding. Its exact
        // choices remain in the method body; the model summary forgets any
        // earlier candidate that a conditional assignment might overwrite.
        if (statement.kind == "FunctionDef"
            || statement.kind == "AsyncFunctionDef"
            || statement.kind == "ClassDef")
            return;
        for (const auto suite : {"body", "orelse", "handlers", "finalbody", "cases"})
            for (const Node* nested : statement.children(suite))
                inspect(
                    *nested,
                    true,
                    !guarded && statement.kind == "For" && std::string_view(suite) == "body"
                        ? &statement
                        : nullptr
                );
        if (statement.kind == "AugAssign" && statement.child("op")->kind == "Add") {
            Object* list = lookup(*this, *statement.child("target"));
            if (list && list->form == Object::Sequence) {
                if (guarded)
                    list->form = Object::Atom;
                else
                    extend(*list, evaluate(*statement.child("value")));
                return;
            }
        }
        if (statement.kind == "AugAssign"
            || statement.kind == "For"
            || statement.kind == "AsyncFor")
            bind(*statement.child("target"), nullptr, statement.location, guarded);
        if (statement.kind == "Delete")
            for (const Node* target : statement.children("targets"))
                bind(*target, nullptr, statement.location, guarded);
        const Node* value = statement.child("value");
        if (!value)
            return;
        if (statement.kind == "Expr" && value->kind == "Call") {
            const auto& callee = *value->child("func");
            if (callee.kind == "Attribute"
                && (callee.text("attr") == "append" || callee.text("attr") == "extend")) {
                const Node& receiver = *callee.child("value");
                Object* list = lookup(*this, receiver);
                const Node* arg =
                    argument(*value, 0, callee.text("attr") == "append" ? "module" : "modules");
                if (list && list->form == Object::Sequence && arg) {
                    if (callee.text("attr") == "extend") {
                        if (guarded)
                            list->form = Object::Atom;
                        else
                            extend(*list, evaluate(*arg));
                    } else {
                        Object item = slot(*arg);
                        if (guarded)
                            item.repetitions =
                                loop ? trip_count(*loop->child("iter"), list->value.attributes)
                                     : "?";
                        list->items.push_back(std::move(item));
                    }
                }
                return;
            }
            if (callee.kind != "Attribute")
                return;
            const auto fn = callee.text("attr");
            if (fn != "register_buffer"
                && fn != "register_parameter"
                && fn != "add_module"
                && fn != "register_module")
                return;
            const Node& owner = *callee.child("value");
            const bool direct = owner.kind == "Name" && owner.text("id") == receiver_;
            const std::string path = member_name(owner, receiver_);
            const Node* name = argument(*value, 0, "name");
            const bool buffer = fn == "register_buffer";
            const bool parameter = fn == "register_parameter";
            const Node* data = argument(
                *value,
                1,
                buffer      ? "tensor"
                : parameter ? "param"
                            : "module"
            );
            if (name && name->text("value_type") == "str" && data) {
                Object field = evaluate(*data);
                field.value.kind = buffer ? "buffer" : parameter ? "parameter" : "module";
                if (guarded)
                    field = conditional();
                if (!buffer && !parameter) {
                    if (Object* parent = lookup(*this, owner);
                        parent && parent->form != Object::Atom) {
                        field.value.location = statement.location;
                        parent->put(slot_key(*name), std::move(field));
                        return;
                    }
                }
                if (direct || !path.empty()) {
                    std::string child = direct ? "" : path + ".";
                    child += name->text("value");
                    assign(child, std::move(field), statement.location);
                }
            }
            return;
        }
        if (statement.kind == "AnnAssign")
            bind(*statement.child("target"), value, statement.location, guarded);
        else if (statement.kind == "Assign")
            for (const Node* target : statement.children("targets"))
                bind(*target, value, statement.location, guarded);
    }
};

} // namespace

Attributes
constructor_attributes(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ModelTypes& model_types,
    const Node& call,
    const std::string& target
) {
    return Members(files, call.location.file, definitions, index, model_types)
        .constructor(call, target);
}

std::vector<Member>
discover_members(
    std::span<const SourceFile> files,
    const Definitions& definitions,
    const Index& index,
    const ClassDecl& model,
    const ModelTypes& model_types
) {
    return Members(files, model.file, definitions, index, model_types).collect(*model.node);
}

} // namespace proofline::semantics::python
