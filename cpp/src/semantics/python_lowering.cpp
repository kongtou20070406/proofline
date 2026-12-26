#include "proofline/semantics/python_lowering.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/python/arguments.hpp"
#include "proofline/semantics/python/catalog.hpp"
#include "proofline/semantics/python/operators.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "python/members.hpp"

#include <algorithm>
#include <charconv>
#include <ranges>
#include <set>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace proofline::semantics::python {
namespace {
using Values = std::map<std::string, Id, std::less<>>;
using Suite = std::span<const Node* const>;

std::string
operation(const Node& op) {
    static const std::unordered_map<std::string, std::string> ops{
        {"Add", "add"},
        {"Sub", "sub"},
        {"Mult", "mul"},
        {"MatMult", "matmul"},
        {"Div", "div"},
        {"FloorDiv", "floor_divide"},
        {"Mod", "remainder"},
        {"Pow", "pow"},
        {"LShift", "left_shift"},
        {"RShift", "right_shift"},
        {"BitOr", "bitwise_or"},
        {"BitXor", "bitwise_xor"},
        {"BitAnd", "bitwise_and"},
        {"Invert", "invert"},
        {"Not", "not"},
        {"UAdd", "positive"},
        {"USub", "neg"},
        {"Eq", "eq"},
        {"NotEq", "ne"},
        {"Lt", "lt"},
        {"LtE", "le"},
        {"Gt", "gt"},
        {"GtE", "ge"},
        {"Is", "is"},
        {"IsNot", "is_not"},
        {"In", "in"},
        {"NotIn", "not_in"}
    };
    const auto it = ops.find(op.kind);
    return it != ops.end() ? it->second : op.kind;
}

// Functions and their lexical declarations have separate identities from
// bound module objects. Never clone a callee for a particular call site here.
struct Symbols {
    const Index& index;
    Definitions definitions;
    std::span<const SourceFile> files;
    ModelTypes model_types;
    std::optional<Modules> modules;
    std::unordered_map<std::string, const ClassDecl*> classes;

    using Fields = std::unordered_map<std::string_view, const Node*>;
    std::unordered_map<std::string_view, Fields> annotations;

    // The declaration owns its annotation, even when a method in a
    // different source unit is the first reader of the field.
    void
    declare(const ClassDecl& cls) {
        classes[cls.symbol] = &cls;
        Fields fields;
        for (const Node* entry : cls.node->children("body")) {
            if (entry->kind == "AnnAssign" && entry->child("target")->kind == "Name")
                fields[entry->child("target")->text("id")] = entry->child("annotation");
        }
        if (const auto ctor = definitions.find(cls.symbol + ".__init__");
            ctor != definitions.end()) {
            const Node& definition = *ctor->second->node;
            const std::string receiver = receiver_name(definition);
            for (const Node* entry : definition.children("body")) {
                if (entry->kind != "AnnAssign")
                    continue;
                const Node& target = *entry->child("target");
                if (target.kind == "Attribute"
                    && target.child("value")->kind == "Name"
                    && target.child("value")->text("id") == receiver)
                    fields[target.text("attr")] = entry->child("annotation");
            }
        }
        if (!fields.empty())
            annotations[cls.symbol] = std::move(fields);
    }

    [[nodiscard]] const Node*
    field_type(const std::string& owner, std::string_view name) const {
        const auto cls = classes.find(owner);
        if (cls == classes.end())
            return nullptr;
        for (const auto& base : cls->second->mro) {
            const auto parent = annotations.find(base);
            if (parent == annotations.end())
                continue;
            if (const auto entry = parent->second.find(name); entry != parent->second.end())
                return entry->second;
        }
        return nullptr;
    }

    [[nodiscard]] const Node*
    member_type(const std::string& owner, const Member& field) const {
        if (const Node* declared = field_type(owner, field.name))
            return declared;
        const auto actual = field.attributes.find("value");
        if (actual == field.attributes.end())
            return nullptr;
        const auto ctor = definitions.find(method(owner, "__init__"));
        if (ctor == definitions.end())
            return nullptr;
        const Node& args = *ctor->second->node->child("args");
        for (const auto key : {"args", "posonlyargs", "kwonlyargs"})
            for (const Node* param : args.children(key))
                if (param->text("arg") == actual->second)
                    return param->child("annotation");
        return nullptr;
    }

    bool
    kernel(const std::string& symbol) const {
        const auto fn = definitions.find(symbol);
        if (fn == definitions.end())
            return false;
        for (const Node* decorator : fn->second->node->children("decorator_list")) {
            const Node* callee = decorator->kind == "Call" ? decorator->child("func") : decorator;
            const auto target = index.resolve(fn->second->file, *callee);
            if (target == "triton.jit" || target == "triton.runtime.jit.jit")
                return true;
        }
        return false;
    }

    std::string
    method(const std::string& owner, const std::string& name, bool skip_self = false) const {
        if (const auto it = classes.find(owner); it != classes.end()) {
            for (const std::string& base : it->second->mro) {
                if (skip_self && base == owner)
                    continue;
                const std::string symbol = base + "." + name;
                if (definitions.contains(symbol))
                    return symbol;
            }
        }
        return {};
    }

    // A user subclass may be a pure registration of an existing builtin.
    // Preserve its identity independently from the inherited implementation.
    std::string
    implementation(const ClassDecl& cls) const {
        for (const std::string& base : cls.mro) {
            const auto found = classes.find(base);
            if (found == classes.end()) {
                if (base != "torch.nn.Module" && is_module_type(base))
                    return base;
                break;
            }
            const Node& type = *found->second->node;
            if (!type.children("decorator_list").empty()
                || type.children("bases").size() != 1
                || !type.children("keywords").empty())
                break;
            for (const Node* statement : type.children("body")) {
                if (statement->kind == "Pass"
                    || (statement->kind == "Expr" && statement->child("value")->kind == "Constant"))
                    continue;
                // Inherited forward may dispatch through an arbitrary
                // overridable method, including private implementation
                // helpers. Only declaration-only subclasses are transparent.
                if (statement->kind == "AnnAssign" && !statement->child("value"))
                    continue;
                const Node* name =
                    statement->kind == "Assign" && statement->children("targets").size() == 1
                        ? statement->first("targets")
                    : statement->kind == "AnnAssign" ? statement->child("target")
                                                     : nullptr;
                if (name && name->kind == "Name" && statement->child("value")->kind == "Constant") {
                    const auto id = name->text("id");
                    if (!id.starts_with('_')
                        && id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == id.npos)
                        continue;
                }
                return cls.symbol;
            }
        }
        return cls.symbol;
    }

    const Member*
    member(const std::string& owner, std::string_view name) const {
        return modules->member(owner, name);
    }
};

struct Call {
    std::string op = "call";
    std::string target, receiver;
    std::optional<Operator> tensor;
    std::vector<Id> inputs;
    Attributes attributes;
};

class Builder {
public:
    Builder(const SourceFile& file, const FunctionDecl& decl, const Symbols& symbols)
        : file_(file),
          symbols_(symbols),
          definition_(*decl.node) {
        function_.symbol = decl.symbol;
        function_.owner = decl.owner;
        function_.location = decl.location;
        if (decl.owner.empty())
            function_.attributes["python.source"] = file.slice(decl.location);
        std::size_t n = 0;
        for (const Node* decorator : definition_.children("decorator_list")) {
            const Node& reference =
                decorator->kind == "Call" ? *decorator->child("func") : *decorator;
            const std::string symbol = resolve(reference);
            const std::string name = symbol.empty() ? reference.dotted() : symbol;
            function_.attributes["decorated"] = "true";
            function_.attributes["decorator." + std::to_string(n++)] = name;
            if (name == "staticmethod" || name == "builtins.staticmethod")
                function_.attributes["staticmethod"] = "true";
            if (name == "classmethod" || name == "builtins.classmethod")
                function_.attributes["classmethod"] = "true";
        }
        if (decl.node->kind == "AsyncFunctionDef")
            function_.attributes["async"] = "true";
        function_.blocks.push_back({0, 0, "entry", {}, decl.location});
        if (!decl.owner.empty() && !function_.attributes.contains("staticmethod"))
            self_ = receiver_name(definition_);
    }

    Function
    run() {
        parameters(*definition_.child("args"));
        // Falling off the end is a distinct exit, e.g. a guarded return
        // with no else. It must take part in joins of inferred return types.
        if (suite(definition_.children("body"))) {
            const Id none = emit(
                definition_,
                "constant",
                {},
                Effect::Pure,
                {{"kind", "NoneType"}, {"value", "None"}}
            );
            function_.outputs.push_back(none);
            emit(definition_, "return", {none}, Effect::Host, {{"implicit", "true"}});
        }
        for (const Term& value : function_.terms)
            if (value.op == "global" || value.op == "attribute")
                reference(value.target);
        std::ranges::sort(function_.references);
        const auto duplicates = std::ranges::unique(function_.references);
        function_.references.erase(duplicates.begin(), duplicates.end());
        return std::move(function_);
    }

private:
    const SourceFile& file_;
    const Symbols& symbols_;
    const Node& definition_;
    Function function_;
    Id block_{};
    Values locals_;
    std::string self_;
    std::map<std::pair<Id, std::string>, Id> storage_;

    void
    reference(const std::string& target) {
        if (symbols_.model_types.contains(target) || symbols_.definitions.contains(target))
            function_.references.push_back(target);
    }

    std::string
    source(const Node& node) const {
        return std::string(file_.slice(node.location));
    }

    Term&
    term(Id id) {
        return function_.terms[static_cast<std::size_t>(id)];
    }

    Id
    arithmetic(const Node& node, const Node& op, std::vector<Id> inputs) {
        const std::string name = operation(op);
        const Effect effect = name == "in" || name == "not_in" ? Effect::Host : Effect::Pure;
        Attributes attrs;
        // Even with an unranked operand, comparisons of torch.dtype and
        // torch.layout are host predicates, not tensor launch candidates.
        const bool metadata =
            (name == "eq" || name == "ne") && std::ranges::any_of(inputs, [&](Id id) {
                const Term& input = term(id);
                return input.op == "dtype"
                       || input.op == "layout"
                       || input.op == "device"
                       || input.op == "shape"
                       || (input.op == "size" && input.inputs.size() == 1)
                       || input.op == "shape_sequence";
            });
        if (metadata || name == "is" || name == "is_not" || std::ranges::all_of(inputs, [&](Id id) {
                return value_kind(term(id)) == ValueKind::Scalar;
            }))
            attrs["value_kind"] = "scalar";
        return emit(node, name, std::move(inputs), effect, std::move(attrs));
    }

    Id
    emit(
        const Node& node,
        std::string op,
        std::vector<Id> inputs = {},
        Effect effect = Effect::Pure,
        Attributes attrs = {}
    ) {
        const Id id = static_cast<Id>(function_.terms.size());
        Term& result = function_.terms.emplace_back();
        result.id = id;
        result.op = std::move(op);
        result.inputs = std::move(inputs);
        result.effect = effect;
        result.block = block_;
        result.attributes = std::move(attrs);
        result.location = node.location;
        return id;
    }

    Id
    block(const Node& node, Id parent, std::string kind, Id predicate) {
        const Id id = static_cast<Id>(function_.blocks.size());
        function_.blocks.push_back({id, parent, std::move(kind), predicate, node.location});
        return id;
    }

    enum class Annotation { Unknown, None, Tensor, Integer, Scalar, Dimensions, Scalars };

    // Optional[T] preserves T's value domain. A union containing a tensor or
    // a user type does not establish that its values are host-only.
    static Annotation
    common(Annotation left, Annotation right) {
        if (left == Annotation::None || left == right)
            return right;
        if (right == Annotation::None)
            return left;
        if ((left == Annotation::Integer || left == Annotation::Scalar)
            && (right == Annotation::Integer || right == Annotation::Scalar))
            return Annotation::Scalar;
        if ((left == Annotation::Dimensions || left == Annotation::Scalars)
            && (right == Annotation::Dimensions || right == Annotation::Scalars))
            return Annotation::Scalars;
        return Annotation::Unknown;
    }

    Annotation
    annotation_kind(const Node& type) const {
        if (type.kind == "Constant" && type.text("value_type") == "NoneType")
            return Annotation::None;
        if (type.kind == "BinOp" && type.child("op")->kind == "BitOr")
            return common(
                annotation_kind(*type.child("left")),
                annotation_kind(*type.child("right"))
            );
        if (type.kind == "Subscript") {
            const Node& namespace_node = *type.child("value");
            const Node& arg = *type.child("slice");
            std::string symbol = resolve(namespace_node);
            if (symbol.empty() && namespace_node.kind == "Name")
                symbol = namespace_node.text("id");
            if (symbol == "typing.Optional"
                || symbol == "typing.ClassVar"
                || symbol == "typing.Final")
                return annotation_kind(arg);
            if (symbol == "typing.Annotated" && arg.first("elts"))
                return annotation_kind(*arg.first("elts"));
            const bool multi = symbol == "typing.Union";
            const bool series = symbol == "list"
                                || symbol == "tuple"
                                || symbol == "builtins.list"
                                || symbol == "builtins.tuple"
                                || symbol == "typing.List"
                                || symbol == "typing.Tuple"
                                || symbol == "typing.Sequence"
                                || symbol == "collections.abc.Sequence"
                                || symbol.starts_with("torch._jit_internal.BroadcastingList");
            if (!multi && !series)
                return Annotation::Unknown;
            Annotation item = Annotation::None;
            if (arg.kind == "Tuple") {
                for (const Node* entry : arg.children("elts"))
                    if (entry->text("value_type") != "ellipsis")
                        item = common(item, annotation_kind(*entry));
            } else
                item = annotation_kind(arg);
            if (multi)
                return item;
            if (item == Annotation::Integer)
                return Annotation::Dimensions;
            if (item == Annotation::Scalar)
                return Annotation::Scalars;
            return Annotation::Unknown;
        }
        std::string symbol = resolve(type);
        if (symbol.empty() && type.kind == "Name")
            symbol = type.text("id");
        else if (type.text("value_type") == "str")
            symbol = type.text("value");
        if (symbol.starts_with("builtins."))
            symbol.erase(0, 9);
        if (symbol == "torch.Tensor"
            || symbol == "torch.nn.Parameter"
            || symbol == "torch.nn.parameter.Parameter")
            return Annotation::Tensor;
        if (symbol == "int" || symbol == "torch.SymInt")
            return Annotation::Integer;
        if (symbol == "float"
            || symbol == "str"
            || symbol == "bool"
            || symbol == "complex"
            || symbol == "torch.SymFloat"
            || symbol == "torch.SymBool"
            || symbol == "torch.device"
            || symbol == "torch.dtype"
            || symbol == "torch.layout")
            return Annotation::Scalar;
        if (symbol == "torch.Size")
            return Annotation::Dimensions;
        return Annotation::Unknown;
    }

    void
    annotate(Attributes& attrs, const Node& node) const {
        switch (annotation_kind(node)) {
        case Annotation::Tensor:
            attrs["value_kind"] = "tensor";
            break;
        case Annotation::Integer:
        case Annotation::Scalar:
            attrs["value_kind"] = "scalar";
            break;
        case Annotation::Dimensions:
            attrs["value_kind"] = "dimensions";
            break;
        case Annotation::Scalars:
            attrs["value_kind"] = "scalars";
            break;
        case Annotation::Unknown:
        case Annotation::None:
            break;
        }
    }

    void
    parameters(const Node& signature) {
        for (const auto& [arg, kind, value] : formals(signature)) {
            const std::string name(arg.text("arg"));
            Attributes attrs{{"name", name}, {"kind", kind}};
            if (!function_.owner.empty() && self_.empty() && function_.parameters.empty())
                attrs["static"] = "true";
            if (function_.parameters.empty() && symbols_.kernel(function_.symbol))
                attrs["kernel"] = "triton";
            if (const Node* annotation = arg.child("annotation")) {
                attrs["annotation"] = source(*annotation);
                if (const auto target = resolve(*annotation); !target.empty())
                    attrs["annotation_target"] = target;
                annotate(attrs, *annotation);
            }
            if (value)
                attrs["default"] = source(*value);
            function_.parameters.push_back(name);
            locals_[name] = emit(arg, "argument", {}, Effect::Pure, std::move(attrs));
        }
    }

    std::string
    resolve(const Node& node) const {
        return symbols_.index.resolve(node.location.file, node);
    }

    // A module has a stable owner-relative address and a live receiver.
    // They differ for local aliases, iterated templates and negative indexes.
    struct Slot {
        const Member* field{};
        std::string path, receiver, binding;
    };

    std::optional<Slot>
    module(const Node& node, bool include_state = false) const {
        if (self_.empty())
            return {};
        if (node.kind == "Name") {
            const std::string name(node.text("id"));
            const auto found = locals_.find(name);
            if (found == locals_.end())
                return {};
            const Term& local = function_.terms[found->second];
            const auto slot = local.attributes.find("module_slot");
            if (slot == local.attributes.end())
                return {};
            const auto* field = symbols_.member(function_.owner, slot->second);
            if (!field)
                return {};
            const bool iterated = local.op == "iterate" || local.attributes.contains("iteration");
            return Slot{field, slot->second, iterated ? self_ + "." + slot->second : name, name};
        }
        if (node.kind != "Attribute" && node.kind != "Subscript")
            return {};
        const Node& base = *node.child("value");
        const bool direct = base.kind == "Name" && base.text("id") == self_;
        auto item = direct ? std::optional<Slot>(Slot{nullptr, {}, self_, {}}) : module(base);
        if (!item)
            return {};
        const Member* parent = item->field;
        if (node.kind == "Attribute") {
            const std::string name(node.text("attr"));
            item->receiver += "." + name;
            if (!item->binding.empty())
                item->binding += "." + name;
            std::string path = direct ? name : item->path + "." + name;
            item->field = symbols_.member(function_.owner, path);
            if (!item->field && parent && parent->target == "torch.nn.Sequential") {
                const auto registered = parent->attributes.find("slot." + quoted_key(name));
                if (registered != parent->attributes.end()) {
                    path = item->path + "[" + registered->second + "]";
                    item->field = symbols_.member(function_.owner, path);
                }
            }
            if (!item->field && parent && parent->target == "torch.nn.ModuleDict") {
                path = item->path + "[" + quoted_key(name) + "]";
                item->field = symbols_.member(function_.owner, path);
            }
            item->path = std::move(path);
        } else {
            if (!parent)
                return {};
            std::string key = slot_key(*node.child("slice"));
            if (key.empty())
                return {};
            item->receiver += "[" + key + "]";
            if (!item->binding.empty())
                item->binding += "[" + key + "]";
            if (key.front() != '"') {
                const auto size = sequence_size(*parent);
                if (const auto index = slot_index(key, size))
                    key = std::to_string(*index);
                else if (key.front() == '-' && !size)
                    key = "*";
                else
                    return {};
            }
            item->path += "[" + key + "]";
            item->field = symbols_.member(function_.owner, item->path);
        }
        if (!item->field
            || (item->field->kind != "module"
                && !(
                    include_state
                    && (item->field->kind == "parameter" || item->field->kind == "buffer")
                )))
            return {};
        return item;
    }

    // Distinct lexical reads of one state slot retain their occurrence
    // IDs but share a storage version until another binding is installed.
    void
    state(Id value, std::string path, const Member* field) {
        if (field) {
            const auto alias = field->attributes.find("alias");
            if (alias != field->attributes.end() && path.ends_with(field->name))
                path.replace(path.size() - field->name.size(), field->name.size(), alias->second);
        }
        const auto [it, fresh] = storage_.try_emplace(std::pair{block_, std::move(path)}, value);
        if (!fresh)
            term(value).alias = it->second;
    }

    Id
    attribute(const Node& node) {
        const Node& base = *node.child("value");
        const std::string attr(node.text("attr"));
        const Id object = expression(base);
        if (!self_.empty() && base.kind == "Name" && base.text("id") == self_) {
            const Member* field = symbols_.member(function_.owner, attr);
            const bool parameter = field && field->kind == "parameter";
            const Id value = emit(
                node,
                parameter ? "parameter" : "member",
                {object},
                field ? Effect::Pure : Effect::State,
                {{"name", attr}}
            );
            if (field) {
                // Symbolic dimensions belong to the declaration. A linker
                // can bind them to constructor arguments at the read.
                term(value).attributes["kind"] = field->kind;
                if (field->kind == "module")
                    term(value).attributes["module_slot"] = attr;
                if (field->kind == "field") {
                    if (const auto* annotation = symbols_.member_type(function_.owner, *field)) {
                        annotate(term(value).attributes, *annotation);
                        const std::string target = resolve(*annotation);
                        if (!target.empty())
                            term(value).attributes["annotation_target"] = target;
                    }
                    if (const auto kind = field->attributes.find("value_kind");
                        kind != field->attributes.end())
                        term(value).attributes["value_kind"] = kind->second;
                }
                term(value).target = field->target;
                if (parameter || field->kind == "buffer")
                    state(value, attr, field);
            }
            term(value).receiver = self_;
            return value;
        }
        if (auto slot = module(node)) {
            const Id value = emit(
                node,
                "attribute",
                {object},
                Effect::Opaque,
                {{"kind", "module"}, {"name", attr}, {"module_slot", slot->path}}
            );
            term(value).target = slot->field->target;
            term(value).receiver = slot->receiver;
            return value;
        }
        if (const auto owner = module(base)) {
            const auto roles = state_roles(*owner->field);
            const std::string path = owner->path + "." + attr;
            const Member* declared = symbols_.member(function_.owner, path);
            const bool known =
                declared && (declared->kind == "parameter" || declared->kind == "buffer");
            if (known || std::ranges::find(roles, attr) != roles.end()) {
                const bool buffer = known ? declared->kind == "buffer"
                                          : state_kind(*owner->field, attr) == StateKind::Buffer;
                const Id value = emit(
                    node,
                    "attribute",
                    {object},
                    Effect::Opaque,
                    {{"kind", buffer ? "buffer" : "parameter"},
                     {"name", attr},
                     {"member", owner->path}}
                );
                term(value).receiver = owner->binding.empty() ? owner->receiver : owner->binding;
                term(value).target = owner->field->target + "." + attr;
                if (!owner->binding.empty())
                    term(value).attributes["binding"] = owner->binding;
                state(value, path, declared);
                return value;
            }
        }
        if (const auto owner = term(object).attributes.find("annotation_target");
            owner != term(object).attributes.end()) {
            if (const auto* annotation = symbols_.field_type(owner->second, attr)) {
                Attributes attrs{{"name", attr}};
                annotate(attrs, *annotation);
                if (const std::string identity = resolve(*annotation); !identity.empty())
                    attrs["annotation_target"] = identity;
                return emit(node, "attribute", {object}, Effect::Opaque, std::move(attrs));
            }
        }
        if (attr == "is_cuda"
            || attr == "layout"
            || (attr == "type" && term(object).op == "device"))
            return emit(
                node,
                attr == "type" ? "device_type" : attr,
                {object},
                Effect::Pure,
                {{"value_kind", "scalar"}}
            );
        if (attr == "shape" || attr == "dtype" || attr == "device" || attr == "ndim")
            return emit(
                node,
                attr,
                {object},
                Effect::Pure,
                {{"value_kind", attr == "shape" ? "dimensions" : "scalar"}}
            );
        if (attr == "T" || attr == "mT" || attr == "real" || attr == "imag" || attr == "data") {
            const Id value = emit(node, "view", {object}, Effect::Pure, {{"name", attr}});
            term(value).alias = object;
            return value;
        }
        const std::string target = resolve(node);
        const Id value = emit(
            node,
            "attribute",
            {object},
            target.starts_with("torch.") ? Effect::Pure : Effect::Opaque,
            {{"name", attr}}
        );
        term(value).target = target;
        return value;
    }

    // Module call arguments exclude the receiver: the instance slot and
    // resolved definition both matter to the linker. Tensor methods instead
    // normalize with free functions and use the tensor as operand zero.
    void
    module_call(Call& c, const Slot& slot, const std::string& method) const {
        c.op = method == "forward" ? "call_module" : "call_method";
        c.attributes["member"] = slot.path;
        if (!slot.binding.empty())
            c.attributes["binding"] = slot.binding;
        c.receiver = slot.receiver;
        c.target = symbols_.method(slot.field->target, method);
        if (c.target.empty() && !slot.field->target.empty())
            c.target = slot.field->target + "." + method;
    }

    Call
    callee(const Node& node) {
        Call c;
        if (const auto slot = module(node)) {
            module_call(c, *slot, "forward");
            return c;
        }
        // Only a resolved JIT kernel gives executable meaning to the grid.
        // tables[i](x) remains an ordinary higher-order Python operation.
        if (node.kind == "Subscript") {
            const auto target = resolve(*node.child("value"));
            if (symbols_.kernel(target)) {
                c.target = target;
                c.op = "gpu.launch";
                c.attributes["dialect"] = "triton";
                c.inputs.push_back(expression(*node.child("slice")));
                return c;
            }
        }
        c.target = resolve(node);
        if (node.kind == "Name") {
            const auto found = locals_.find(node.text("id"));
            if (found != locals_.end()) {
                const Term& local = term(found->second);
                if (node.text("id") == self_
                    && local.op == "argument"
                    && symbols_.model_types.contains(function_.owner)) {
                    c.op = "call_module";
                    c.target = symbols_.method(function_.owner, "forward");
                    c.receiver = self_;
                    c.attributes["member"] = "forward";
                    return c;
                }
                if ((local.op == "global" || local.op == "attribute") && !local.target.empty())
                    c.target = local.target;
                else {
                    c.target.clear();
                    c.inputs.push_back(found->second);
                    c.attributes["indirect"] = "true";
                }
            }
        } else if (node.kind == "Attribute") {
            const std::string method(node.text("attr"));
            const Node& object = *node.child("value");
            if (!self_.empty() && object.kind == "Name" && object.text("id") == self_) {
                c.op = "call_method";
                c.attributes["member"] = method;
                c.receiver = self_;
                c.target = symbols_.method(function_.owner, method);
                return c;
            }
            if (const auto slot = module(object)) {
                module_call(c, *slot, method);
                c.attributes["explicit"] = "true";
                return c;
            }
            if (object.kind == "Call"
                && object.child("func")->dotted() == "super"
                && object.children("args").empty()
                && !self_.empty()) {
                c.op = "call_method";
                c.target = symbols_.method(function_.owner, method, true);
                c.receiver = self_;
                c.attributes["member"] = method;
                c.attributes["super"] = "true";
                return c;
            }
            if (c.target.empty()) {
                c.receiver = source(object);
                c.tensor = torch_operator(method, true);
                c.inputs.push_back(expression(object));
                if (!c.tensor) {
                    c.op = "call_method";
                    c.attributes["member"] = method;
                }
                return c;
            }
        } else {
            // Higher-order constructors and launch expressions evaluate their
            // callee before the ordinary arguments. Preserve this dependency.
            c.inputs.push_back(expression(node));
            c.attributes["indirect"] = "true";
        }
        c.tensor = torch_operator(c.target, false);
        return c;
    }

    bool
    builtin(const Node& call, std::string_view name) const {
        if (call.kind != "Call")
            return false;
        const Node& fn = *call.child("func");
        return (fn.kind != "Name" || !locals_.contains(fn.text("id")))
               && symbols_.index.builtin(fn, name);
    }

    // Shape comprehensions are vector expressions over axis ordinals,
    // not loops over tensor data. The rank may arrive much later from a
    // calling definition, so preserve operations instead of unrolling here.
    std::optional<Id>
    shape_source(const Node& node) {
        if (node.kind == "Name") {
            const auto arg = locals_.find(node.text("id"));
            if (arg != locals_.end()) {
                const auto& op = term(arg->second).op;
                if (op == "shape" || op == "size" || op == "shape_map")
                    return arg->second;
            }
            return {};
        }
        const bool size = node.kind == "Call"
                          && node.children("args").empty()
                          && node.children("keywords").empty();
        const Node& attr = size ? *node.child("func") : node;
        if (attr.kind != "Attribute" || attr.text("attr") != (size ? "size" : "shape"))
            return {};
        const Node& base = *attr.child("value");
        if (base.kind != "Name" || !locals_.contains(base.text("id")))
            return {};
        return emit(node, "shape", {locals_.at(std::string(base.text("id")))});
    }

    struct AxisVariables {
        std::string_view index, extent;
        Id shape;
        bool by_index;
        std::optional<Id> ordinals;
    };

    std::optional<Id>
    axis_expression(const Node& expr, const AxisVariables& axes) {
        const auto recurse = [&](const Node& child) { return axis_expression(child, axes); };
        const auto map = [&](std::string op, std::vector<Id> inputs) {
            return emit(
                expr,
                "shape_map",
                std::move(inputs),
                Effect::Pure,
                {{"operation", std::move(op)}, {"value_kind", "dimensions"}}
            );
        };
        if (expr.kind == "Name") {
            const auto name = expr.text("id");
            if (axes.ordinals && name == axes.index)
                return axes.ordinals;
            if (axes.ordinals && name == axes.extent)
                return axes.shape;
            if (const auto it = locals_.find(name); it != locals_.end())
                return it->second;
            return {};
        }
        if (expr.kind == "Constant" && expr.text("value_type") == "int")
            return expression(expr);
        if (expr.kind == "Subscript"
            && axes.by_index
            && axes.ordinals
            && expr.child("slice")->text("id") == axes.index) {
            return shape_source(*expr.child("value"));
        }
        if ((expr.kind == "Attribute" && expr.text("attr") == "ndim")
            || (expr.kind == "Call"
                && expr.child("func")->text("attr") == "dim"
                && expr.children("args").empty()
                && expr.children("keywords").empty())) {
            const Node& attr = expr.kind == "Call" ? *expr.child("func") : expr;
            const Node& base = *attr.child("value");
            if (base.kind == "Name" && locals_.contains(base.text("id")))
                return emit(expr, "ndim", {locals_.at(std::string(base.text("id")))});
            return {};
        }
        if (builtin(expr, "len")
            && expr.children("args").size() == 1
            && expr.children("keywords").empty()) {
            if (auto source = shape_source(*expr.first("args")))
                return emit(expr, "shape_rank", {*source});
            return {};
        }
        if (expr.kind == "UnaryOp"
            && (expr.child("op")->kind == "USub" || expr.child("op")->kind == "Not")) {
            if (auto id = recurse(*expr.child("operand")))
                return map(operation(*expr.child("op")), {*id});
            return {};
        }
        if (expr.kind == "BoolOp" || expr.kind == "IfExp") {
            std::vector<Id> operands;
            const auto add = [&](const Node& value) {
                auto id = recurse(value);
                if (id)
                    operands.push_back(*id);
                return id.has_value();
            };
            if (expr.kind == "IfExp") {
                if (add(*expr.child("test"))
                    && add(*expr.child("body"))
                    && add(*expr.child("orelse")))
                    return map("where", std::move(operands));
                return {};
            }
            for (const Node* value : expr.children("values"))
                if (!add(*value))
                    return {};
            return map(expr.child("op")->kind == "And" ? "and" : "or", std::move(operands));
        }
        const bool compare = expr.kind == "Compare" && expr.children("ops").size() == 1;
        if (!compare && expr.kind != "BinOp")
            return {};
        const auto op = operation(compare ? *expr.first("ops") : *expr.child("op"));
        if (!compare && op != "add" && op != "sub" && op != "mul" && op != "floor_divide")
            return {};
        auto left = recurse(*expr.child("left"));
        if (!left)
            return {};
        const Node& right = compare ? *expr.first("comparators") : *expr.child("right");
        if (op == "in" || op == "not_in") {
            std::vector<Id> choices{*left};
            if (right.kind == "Name") {
                const auto id = recurse(right);
                if (!id
                    || (term(*id).op != "tuple" && term(*id).op != "list" && term(*id).op != "set"))
                    return {};
                const auto& items = term(*id).inputs;
                choices.insert(choices.end(), items.begin(), items.end());
                return map(op, std::move(choices));
            }
            if (right.kind != "Tuple" && right.kind != "List" && right.kind != "Set")
                return {};
            for (const Node* item : right.children("elts")) {
                auto id = recurse(*item);
                if (!id)
                    return {};
                choices.push_back(*id);
            }
            return map(op, std::move(choices));
        }
        if (auto id = recurse(right))
            return map(op, {*left, *id});
        return {};
    }

    std::optional<Id>
    lower_shape_comprehension(const Node& node) {
        const auto generators = node.children("generators");
        if (generators.size() != 1
            || !generators.front()->children("ifs").empty()
            || generators.front()->text("is_async") == "1")
            return {};
        const Node& generator = *generators.front();
        const Node& target = *generator.child("target");
        const Node& iter = *generator.child("iter");
        const Node& body = *node.child("elt");
        const auto args = iter.children("args");
        const auto keywords = iter.children("keywords");
        std::string_view index, extent;
        std::optional<Id> dims;
        const Node* start = nullptr;
        const Node* stop = nullptr;
        if (builtin(iter, "enumerate")) {
            const auto pair = target.children("elts");
            if (pair.size() != 2
                || pair[0]->kind != "Name"
                || pair[1]->kind != "Name"
                || args.empty()
                || args.size() + keywords.size() > 2)
                return {};
            index = pair[0]->text("id");
            extent = pair[1]->text("id");
            if (index == extent)
                return {};
            dims = shape_source(*args.front());
            if (!keywords.empty()) {
                if (keywords.front()->text("arg") != "start")
                    return {};
                start = keywords.front()->child("value");
            } else if (args.size() == 2)
                start = args[1];
        } else if (
            builtin(iter, "range")
            && target.kind == "Name"
            && (args.size() == 1 || args.size() == 2)
            && keywords.empty()
            && body.kind == "IfExp"
        ) {
            index = target.text("id");
            stop = args.back();
            if (args.size() == 2)
                start = args.front();
            for (const Node* branch : {body.child("body"), body.child("orelse")})
                if (branch->kind == "Subscript" && branch->child("slice")->text("id") == index) {
                    dims = shape_source(*branch->child("value"));
                    break;
                }
        } else
            return {};
        if (!dims)
            return {};

        AxisVariables axes{index, extent, *dims, stop != nullptr, {}};
        std::vector<Id> inputs{*dims};
        for (const Node* bound : {start, stop})
            if (bound) {
                auto arg = axis_expression(*bound, axes);
                if (!arg)
                    return {};
                inputs.push_back(*arg);
            }
        axes.ordinals = emit(
            iter,
            "shape_indices",
            std::move(inputs),
            Effect::Pure,
            {{"bound", stop ? "range" : "enumerate"}, {"value_kind", "dimensions"}}
        );
        if (auto result = axis_expression(body, axes))
            return emit(
                node,
                "shape_map",
                {*axes.ordinals, *result},
                Effect::Pure,
                {{"operation", "collect"}, {"value_kind", "dimensions"}}
            );
        return {};
    }

    std::optional<Id>
    shape_comprehension(const Node& node) {
        // A failed match emits only provisional pure terms. In particular,
        // never bind the comprehension's private names in the outer scope.
        const auto checkpoint = function_.terms.size();
        auto result = lower_shape_comprehension(node);
        if (!result)
            function_.terms.resize(checkpoint);
        return result;
    }

    Id
    call(const Node& node) {
        const Node& function = *node.child("func");
        Call c = callee(function);
        if (c.target.empty() && function.kind == "Name" && c.op == "call") {
            const auto name = function.text("id");
            static constexpr std::string_view names[]{
                "range",
                "sum",
                "len",
                "enumerate",
                "zip",
                "hasattr",
                "isinstance",
                "vars",
                "locals",
                "eval",
                "exec",
                "int",
                "float",
                "bool",
                "str",
                "complex",
                "list",
                "tuple"
            };
            if (std::ranges::find(names, name) != std::end(names) && builtin(node, name)) {
                c.attributes["callee"] = name;
                c.target = "builtins." + std::string(name);
            }
        }
        const bool sequence = c.target == "builtins.tuple" || c.target == "builtins.list";
        if (node.children("args").size() == 1 && node.children("keywords").empty()) {
            const Node& arg = *node.first("args");
            if (c.target == "builtins.len")
                if (auto shape = shape_source(arg))
                    return emit(
                        node,
                        "shape_rank",
                        {*shape},
                        Effect::Pure,
                        {{"value_kind", "scalar"}}
                    );
            if (sequence && arg.kind == "GeneratorExp") {
                if (auto result = shape_comprehension(arg)) {
                    term(*result).location = node.location;
                    return *result;
                }
            }
        }
        for (const Node* arg : node.children("args")) {
            if (arg->kind == "Starred"
                && c.tensor
                && (c.tensor->name == "view" || c.tensor->name == "reshape")
                && c.inputs.size() == 1
                && node.children("args").size() == 1) {
                // Both x.view(shape) and x.view(*shape) pass the same
                // dimensions. Preserve arbitrary variadic calls as opaque.
                const Node& source = *arg->child("value");
                auto dims = source.kind == "ListComp" || source.kind == "GeneratorExp"
                                ? shape_comprehension(source)
                                : shape_source(source);
                if (dims) {
                    c.inputs.push_back(*dims);
                    continue;
                }
            }
            if (arg->kind == "Starred")
                c.attributes["starred"] = "true";
            c.inputs.push_back(expression(*arg));
        }
        std::vector<std::string> keywords;
        for (const Node* keyword : node.children("keywords")) {
            const std::string key(keyword->text("arg"));
            const Node& value = *keyword->child("value");
            keywords.push_back(key.empty() ? "**" : key);
            c.inputs.push_back(expression(value));
        }
        const bool dynamic =
            c.attributes.contains("starred") || std::ranges::find(keywords, "**") != keywords.end();
        if (dynamic)
            c.attributes["starred"] = "true";
        else if (c.tensor && !bind_tensor_inputs(c.tensor->name, c.inputs, keywords)) {
            c.attributes["unbound_operands"] = "true";
            c.tensor.reset();
        }
        if (!keywords.empty()) {
            auto& names = c.attributes["keywords"];
            for (const auto& name : keywords) {
                if (!names.empty())
                    names += ',';
                names += name;
            }
        }

        Effect effect = Effect::Opaque;
        bool operator_call = false;
        std::vector<Id> writes;
        if (!dynamic
            && keywords.empty()
            && c.inputs.size() == 1
            && (sequence || c.target == "torch.Size")
            && (term(c.inputs.front()).op == "shape"
                || (term(c.inputs.front()).op == "size"
                    && term(c.inputs.front()).inputs.size() == 1)
                || (c.target == "torch.Size"
                    && (term(c.inputs.front()).op == "tuple"
                        || term(c.inputs.front()).op == "list")))) {
            c.op = "shape_sequence";
            c.attributes["value_kind"] = "dimensions";
            effect = Effect::Pure;
        } else if (
            !dynamic
            && keywords.empty()
            && c.inputs.size() == 2
            && c.target == "builtins.isinstance"
            && (term(c.inputs[1]).op == "global" || term(c.inputs[1]).op == "attribute")
            && term(c.inputs[1]).target == "torch.Tensor"
        ) {
            // Preserve the type operand and its source site. Local rebinding of
            // either the builtin or Tensor leaves an ordinary Python call.
            c.op = "is_tensor";
            c.target = "builtins.isinstance";
            c.attributes["value_kind"] = "scalar";
            effect = Effect::Pure;
        } else if (c.tensor) {
            c.op = c.tensor->name;
            operator_call = true;
            if (c.op == "is_tensor"
                || c.op == "is_contiguous"
                || c.op == "item"
                || c.op == "dim"
                || c.op == "numel")
                c.attributes["value_kind"] = "scalar";
            if ((c.op == "size" || c.op == "stride") && !dynamic)
                c.attributes["value_kind"] = c.inputs.size() == 1 ? "dimensions" : "scalar";
        } else if (c.target.starts_with("triton.language.")) {
            const std::string op = c.target.substr(std::string_view("triton.language.").size());
            c.op = "gpu." + op;
            c.attributes["dialect"] = "triton";
            if (op == "load") {
                effect = Effect::State;
            } else if (op == "store" || op.starts_with("atomic_")) {
                effect = Effect::Write;
                if (!node.children("args").empty())
                    writes.push_back(c.inputs.front());
                else {
                    for (std::size_t i = 0; i < keywords.size(); ++i)
                        if (keywords[i] == "pointer")
                            writes.push_back(c.inputs[i]);
                }
            } else if (op == "debug_barrier")
                effect = Effect::Host;
            else if (
                op == "program_id"
                || op == "num_programs"
                || op == "arange"
                || op == "dot"
                || op == "where"
                || op == "sum"
                || op == "max"
                || op == "min"
                || op == "full"
                || op == "exp"
                || op == "trans"
            )
                effect = Effect::Pure;
        } else if (c.target.empty()) {
            c.attributes["callee"] = source(function);
        }
        if (c.target == "builtins.range")
            c.attributes["value_kind"] = "dimensions";
        else if (
            c.target == "builtins.sum"
            && c.inputs.size() == 1
            && (option(term(c.inputs.front()), "value_kind") == "dimensions"
                || option(term(c.inputs.front()), "value_kind") == "scalars")
        )
            c.attributes["value_kind"] = "scalar";
        else if (
            c.target == "builtins.len"
            || c.target == "builtins.int"
            || c.target == "builtins.float"
            || c.target == "builtins.bool"
            || c.target == "builtins.str"
            || c.target == "builtins.complex"
            || c.target == "builtins.hasattr"
            || c.target == "builtins.isinstance"
        )
            c.attributes["value_kind"] = "scalar";
        else if (c.target == "torch.jit.annotate" || c.target == "typing.cast") {
            if (const Node* annotation = node.first("args"))
                annotate(c.attributes, *annotation);
        }
        if (c.target == "builtins.locals"
            || c.target == "builtins.eval"
            || c.target == "builtins.exec"
            || (c.target == "builtins.vars" && c.inputs.empty()))
            function_.attributes["reflective"] = "true";
        if (c.op == "call" && (is_module_type(c.target) || symbols_.model_types.contains(c.target)))
            c.attributes.merge(constructor_attributes(
                symbols_.files,
                symbols_.definitions,
                symbols_.index,
                symbols_.model_types,
                node,
                c.target
            ));
        if (const auto it = symbols_.definitions.find(c.target); it != symbols_.definitions.end()) {
            const FunctionDecl& decl = *it->second;
            if (!decl.node->children("decorator_list").empty())
                c.attributes["decorated"] = "true";
            if (decl.node->kind == "AsyncFunctionDef"
                || decl.symbol.find(".<locals>.") != std::string::npos)
                c.attributes["dynamic"] = "true";
        }
        const Id value =
            emit(node, std::move(c.op), std::move(c.inputs), effect, std::move(c.attributes));
        Term& result = term(value);
        result.writes = std::move(writes);
        result.target = std::move(c.target);
        result.receiver = std::move(c.receiver);
        if (operator_call) {
            apply_operator(*c.tensor, result, &function_);
            if (dynamic) {
                result.effect = Effect::Opaque;
            } else if (result.effect == Effect::Write && result.alias) {
                // A tuple-valued out= writes its elements, not the Python
                // container. Bind formal slots before appending write edges.
                const Term& output = term(*result.alias);
                if (output.op == "tuple" || output.op == "list") {
                    result.writes = output.inputs;
                    result.inputs
                        .insert(result.inputs.end(), result.writes.begin(), result.writes.end());
                    result.alias.reset();
                }
            }
        }
        return value;
    }

    Id
    getitem(const Node& node, Id aggregate, Id index, Attributes attrs) {
        const Term& base = term(aggregate);
        if ((base.op == "shape" || base.op == "size")
            && base.inputs.size() == 1
            && term(index).op != "slice")
            attrs["value_kind"] = "scalar";
        const Id id = emit(node, "getitem", {aggregate, index}, Effect::Pure, std::move(attrs));
        // A singleton list is already a gather. A scalar or a basic slice
        // can still alias the input's storage.
        if (selection::literal_indices(function_, term(id)).empty())
            term(id).alias = aggregate;
        return id;
    }

    Id
    item(const Node& node, Id aggregate, std::size_t offset, std::size_t arity) {
        const std::string index = std::to_string(offset);
        const Id literal =
            emit(node, "constant", {}, Effect::Pure, {{"kind", "int"}, {"value", index}});
        Attributes attrs{{"index", index}, {"arity", std::to_string(arity)}};
        if (const auto& source = term(aggregate); source.op == "iterate"
                                                  && source.attributes.contains("enumerated")
                                                  && offset == 1
                                                  && source.attributes.contains("module_slot")) {
            attrs["module_slot"] = source.attributes.at("module_slot");
            attrs["iteration"] = "true";
        }
        return getitem(node, aggregate, literal, std::move(attrs));
    }

    void
    assign(const Node& node, Id value) {
        if (node.kind == "Name") {
            locals_[std::string(node.text("id"))] = value;
        } else if (node.kind == "Tuple" || node.kind == "List") {
            const Suite targets = node.children("elts");
            const auto star = std::ranges::find_if(targets, [](const Node* elt) {
                return elt->kind == "Starred";
            });
            for (std::size_t i = 0; i < targets.size(); ++i) {
                const Node& slot = *targets[i];
                if (star == targets.end()) {
                    assign(slot, item(slot, value, i, targets.size()));
                } else {
                    const Id part = emit(
                        slot,
                        "unpack",
                        {value},
                        Effect::Pure,
                        {{"index", std::to_string(i)},
                         {"size", std::to_string(targets.size())},
                         {"star", std::to_string(star - targets.begin())}}
                    );
                    term(part).alias = value;
                    assign(slot.kind == "Starred" ? *slot.child("value") : slot, part);
                }
            }
        } else if (node.kind == "Attribute") {
            const Id receiver = expression(*node.child("value"));
            storage_.clear();
            emit(
                node,
                "setattr",
                {receiver, value},
                Effect::State,
                {{"name", std::string(node.text("attr"))}}
            );
        } else if (node.kind == "Subscript") {
            const Id target = expression(*node.child("value"));
            const Id index = expression(*node.child("slice"));
            const Id write = emit(node, "setitem", {target, index, value}, Effect::Write);
            term(write).alias = target;
        }
    }

    bool
    structural(const Node& node) const {
        if (node.kind == "Call"
            && !builtin(node, "range")
            && !builtin(node, "len")
            && !builtin(node, "enumerate"))
            return false;
        if (node.kind == "NamedExpr"
            || node.kind == "Yield"
            || node.kind == "YieldFrom"
            || node.kind == "Await")
            return false;
        for (const auto& field : node.fields)
            for (const Node* child : field.children())
                if (child && !structural(*child))
                    return false;
        return true;
    }

    // A closure can read a name assigned after the function was created.
    // These are properties of the lexical binding, not SSA data edges.
    void
    deferred(const Node& node) {
        if (node.kind == "Name" && node.child("ctx")->kind == "Load")
            function_.attributes["captured." + std::string(node.text("id"))] = "true";
        if (node.kind == "Global" || node.kind == "Nonlocal")
            for (const auto& name : node.strings("names"))
                function_.attributes["captured." + name] = "true";
        for (const auto& field : node.fields)
            for (const Node* child : field.children())
                if (child)
                    deferred(*child);
    }

    // Unknown host code is still represented by its syntax, lexical captures
    // and a barrier. Later reads of names it may bind refer to a new version.
    void
    captures(
        const Node& node,
        std::vector<Id>& reads,
        std::set<std::string>& stores,
        std::unordered_set<Id>* data = nullptr,
        bool metadata = false
    ) {
        if (node.kind == "Name") {
            const auto name = node.text("id");
            if (node.child("ctx")->kind == "Load") {
                if (const auto it = locals_.find(name); it != locals_.end()) {
                    reads.push_back(it->second);
                    if (data && !metadata)
                        data->insert(it->second);
                } else if (data)
                    reference(resolve(node));
            } else {
                stores.emplace(name);
            }
            return;
        }
        if (node.kind == "FunctionDef"
            || node.kind == "AsyncFunctionDef"
            || node.kind == "ClassDef") {
            stores.emplace(node.text("name"));
            if (data)
                deferred(node);
            return;
        }
        if (data
            && (node.kind == "Lambda"
                || node.kind == "GeneratorExp"
                || node.kind == "Global"
                || node.kind == "Nonlocal"))
            deferred(node);
        bool read_metadata = false;
        if (data && node.kind == "Attribute") {
            reference(resolve(node));
            const auto attr = node.text("attr");
            read_metadata =
                attr == "shape" || attr == "ndim" || attr == "device" || attr == "dtype";
        }
        for (const Field& field : node.fields)
            for (const Node* child : field.children())
                if (child)
                    captures(*child, reads, stores, data, read_metadata);
    }

    Id
    opaque(const Node& node) {
        std::vector<Id> inputs;
        std::set<std::string> names;
        std::unordered_set<Id> data;
        captures(node, inputs, names, &data);
        Attributes attrs{{"syntax", node.kind}};
        if (node.kind == "GeneratorExp" || node.kind == "ListComp") {
            const Node& body = *node.child("elt");
            if (body.kind == "Call") {
                const auto method = body.child("func")->text("attr");
                if (method == "numel"
                    || method == "dim"
                    || (method == "size" && body.first("args"))
                    || builtin(body, "len")
                    || builtin(body, "int"))
                    attrs["value_kind"] = "dimensions";
                else if (method == "item" || builtin(body, "float") || builtin(body, "bool"))
                    attrs["value_kind"] = "scalars";
            }
        }
        if (structural(node))
            attrs["structural"] = "true";
        for (const Id input : inputs)
            if (!data.contains(input))
                attrs["metadata." + std::to_string(input)] = "true";
        const Id id = emit(node, "opaque", std::move(inputs), Effect::Opaque, std::move(attrs));
        if (node.kind != "Lambda"
            && node.kind != "GeneratorExp"
            && node.kind != "ListComp"
            && node.kind != "DictComp"
            && node.kind != "SetComp")
            for (const auto& name : names)
                locals_[name] = emit(node, "binding", {id}, Effect::Opaque, {{"name", name}});
        return id;
    }

    Id
    conditional(const Node& node) {
        const Id predicate = expression(*node.child("test"));
        const Id parent = block_;
        emit(node, "branch", {predicate}, Effect::Host);
        const Values before = locals_;
        block_ = block(node, parent, "then", predicate);
        const Id yes = expression(*node.child("body"));
        const Values after = std::exchange(locals_, before);
        block_ = block(node, parent, "else", predicate);
        const Id no = expression(*node.child("orelse"));
        block_ = parent;
        merge(node, predicate, after, locals_);
        return emit(node, "phi", {predicate, yes, no});
    }

    Id
    boolean(const Node& node) {
        const Suite values = node.children("values");
        const bool conjunction = node.child("op")->kind == "And";
        Id first = expression(*values.front());
        const Id parent = block_;
        for (const Node* value : values.subspan(1)) {
            const Values before = locals_;
            emit(node, "branch", {first}, Effect::Host);
            block_ = block(*value, parent, conjunction ? "then" : "else", first);
            const Id next = expression(*value);
            block_ = parent;
            merge(node, first, conjunction ? locals_ : before, conjunction ? before : locals_);
            first = conjunction ? emit(node, "phi", {first, next, first})
                                : emit(node, "phi", {first, first, next});
        }
        return first;
    }

    Id
    expression(const Node& node) {
        const auto& kind = node.kind;
        if (kind == "Name") {
            const std::string name(node.text("id"));
            if (const auto found = locals_.find(name); found != locals_.end())
                return found->second;
            const std::string target = resolve(node);
            const Id id = emit(
                node,
                "global",
                {},
                target.empty() ? Effect::Opaque : Effect::Pure,
                {{"name", name}}
            );
            term(id).target = target;
            return id;
        }
        if (kind == "Constant") {
            Attributes attrs{
                {"value", source(node)},
                {"kind", std::string(node.text("value_type"))}
            };
            // Preserve the original spelling, and reuse CPython's decoded
            // value for e.g. 1_024, 0x40 and concatenated device names.
            const std::string_view value = node.text("value");
            const std::string_view spelling = attrs.at("value");
            if ((attrs.at("kind") == "int" && value != spelling)
                || (attrs.at("kind") == "str"
                    && spelling.size() >= 2
                    && value != spelling.substr(1, spelling.size() - 2)))
                attrs["decoded"] = value;
            return emit(node, "constant", {}, Effect::Pure, std::move(attrs));
        }
        if (kind == "Call")
            return call(node);
        if (kind == "Attribute")
            return attribute(node);
        if (kind == "BinOp")
            return arithmetic(
                node,
                *node.child("op"),
                {expression(*node.child("left")), expression(*node.child("right"))}
            );
        if (kind == "UnaryOp")
            return arithmetic(node, *node.child("op"), {expression(*node.child("operand"))});
        if (kind == "Compare" && node.children("ops").size() == 1) {
            return arithmetic(
                node,
                *node.first("ops"),
                {expression(*node.child("left")), expression(*node.first("comparators"))}
            );
        }
        if (kind == "IfExp")
            return conditional(node);
        if (kind == "BoolOp")
            return boolean(node);
        if (kind == "Subscript") {
            const Id base = expression(*node.child("value"));
            const Node& index = *node.child("slice");
            const Id item = expression(index);
            Attributes attrs;
            if (const auto slot = module(node, true)) {
                if (slot->field->kind != "module") {
                    attrs["kind"] = slot->field->kind;
                    attrs["name"] = slot->path;
                    if (!slot->binding.empty() || slot->receiver != self_ + "." + slot->path)
                        attrs["binding"] = slot->binding.empty() ? slot->receiver : slot->binding;
                    const Id value =
                        emit(node, slot->field->kind, {base, item}, Effect::Pure, std::move(attrs));
                    term(value).receiver = self_;
                    term(value).target = slot->field->target;
                    state(value, slot->path, slot->field);
                    return value;
                }
                attrs["module_slot"] = slot->path;
            }
            if (index.text("value_type") == "int")
                attrs["index"] = index.text("value");
            return getitem(node, base, item, std::move(attrs));
        }
        if (kind == "Slice") {
            std::vector<Id> args;
            Attributes attrs;
            for (const std::string key : {"lower", "upper", "step"}) {
                if (const Node* arg = node.child(key)) {
                    attrs[key] = std::to_string(args.size());
                    args.push_back(expression(*arg));
                }
            }
            return emit(node, "slice", std::move(args), Effect::Pure, std::move(attrs));
        }
        if (kind == "ListComp")
            if (auto result = shape_comprehension(node))
                return *result;
        if (kind == "Tuple" || kind == "List" || kind == "Set") {
            std::vector<Id> args;
            for (const Node* elt : node.children("elts"))
                args.push_back(expression(*elt));
            return emit(
                node,
                kind == "Tuple"  ? "tuple"
                : kind == "List" ? "list"
                                 : "set",
                std::move(args)
            );
        }
        if (kind == "Dict") {
            std::vector<Id> args;
            const Suite keys = node.children("keys");
            const Suite values = node.children("values");
            for (std::size_t i = 0; i < keys.size(); ++i) {
                if (keys[i])
                    args.push_back(expression(*keys[i]));
                const Id value = expression(*values[i]);
                args.push_back(
                    keys[i] ? value : emit(*values[i], "unpack_dict", {value}, Effect::Opaque)
                );
            }
            return emit(node, "dict", std::move(args));
        }
        if (kind == "Starred")
            return emit(node, "unpack_args", {expression(*node.child("value"))}, Effect::Opaque);
        if (kind == "NamedExpr") {
            const Id value = expression(*node.child("value"));
            assign(*node.child("target"), value);
            return value;
        }
        return opaque(node);
    }

    void
    merge(const Node& node, Id predicate, const Values& yes, const Values& no) {
        Values joined;
        const auto lookup = [&](const Values& env, const std::string& name) {
            const auto it = env.find(name);
            return it == env.end() ? emit(node, "unbound", {}, Effect::Pure, {{"name", name}})
                                   : it->second;
        };
        for (const auto* env : {&yes, &no}) {
            for (const auto& [name, unused] : *env) {
                if (joined.contains(name))
                    continue;
                const Id left = lookup(yes, name), right = lookup(no, name);
                joined.emplace(
                    name,
                    left == right ? left
                                  : emit(
                                        node,
                                        "phi",
                                        {predicate, left, right},
                                        Effect::Pure,
                                        {{"name", name}}
                                    )
                );
            }
        }
        locals_ = std::move(joined);
    }

    bool
    branch(const Node& node) {
        const Id predicate = expression(*node.child("test"));
        emit(node, "branch", {predicate}, Effect::Host);
        const Id parent = block_;
        const Values before = locals_;
        block_ = block(node, parent, "then", predicate);
        const bool then_live = suite(node.children("body"));
        const Id after_then = block_;
        Values yes = std::exchange(locals_, before);
        block_ = block(node, parent, "else", predicate);
        const bool else_live = suite(node.children("orelse"));
        // A single surviving arm dominates the entire remaining suite. Keep
        // that guard on subsequent operations, including early-return models.
        if (!then_live)
            return else_live;
        if (!else_live) {
            block_ = after_then;
            locals_ = std::move(yes);
        } else {
            block_ = parent;
            merge(node, predicate, yes, locals_);
        }
        return true;
    }

    void
    loop(const Node& node) {
        const bool iteration = node.kind == "For";
        const Id parent = block_;
        const Id condition = expression(*node.child(iteration ? "iter" : "test"));
        const Id loop =
            emit(node, "loop", {condition}, Effect::Host, {{"kind", iteration ? "for" : "while"}});
        block_ = block(node, parent, iteration ? "for" : "while", condition);
        const Values before = locals_;
        std::set<std::string> stores;
        std::vector<Id> reads;
        for (const Node* stmt : node.children("body"))
            captures(*stmt, reads, stores);
        if (iteration)
            captures(*node.child("target"), reads, stores);
        // Keep values on either side of the loop boundary distinct, including
        // the zero-trip value. Each carry is keyed by its enclosing loop and
        // variable rather than a backwards edge in the region's dataflow DAG.
        for (const auto& name : stores) {
            if (const auto it = before.find(name); it != before.end())
                locals_[name] =
                    emit(node, "loop_arg", {loop, it->second}, Effect::Pure, {{"name", name}});
        }
        if (iteration) {
            const Node& target = *node.child("target");
            const Node& iter = *node.child("iter");
            const bool enumerated = builtin(iter, "enumerate") && iter.first("args");
            const Node& iterable = enumerated ? *iter.first("args") : iter;
            const bool values =
                iterable.kind == "Call" && iterable.child("func")->text("attr") == "values";
            const auto container =
                module(values ? *iterable.child("func")->child("value") : iterable);
            Attributes attributes{{"name", source(target)}};
            if (container
                && (values ? container->field->target == "torch.nn.ModuleDict"
                           : container->field->target == "torch.nn.ModuleList"
                                 || container->field->target == "torch.nn.Sequential")) {
                term(loop).attributes["member"] = container->path;
                const auto length = container->field->attributes.find("length");
                if (length != container->field->attributes.end())
                    term(loop).attributes["trip_count"] = length->second;
                const std::string wildcard = container->path + "[*]";
                if (symbols_.member(function_.owner, wildcard))
                    attributes["module_slot"] = wildcard;
                if (enumerated)
                    attributes["enumerated"] = "true";
            }
            assign(target, emit(target, "iterate", {loop}, Effect::Host, std::move(attributes)));
        }
        suite(node.children("body"));
        block_ = parent;
        for (const auto& name : stores) {
            if (!locals_.contains(name))
                continue;
            const Id initial = before.contains(name)
                                   ? before.at(name)
                                   : emit(node, "unbound", {}, Effect::Pure, {{"name", name}});
            locals_[name] = emit(
                node,
                "loop_result",
                {loop, initial, locals_.at(name)},
                Effect::Pure,
                {{"name", name}}
            );
        }
        if (!node.children("orelse").empty()) {
            block_ = block(node, parent, "loop_else", loop);
            suite(node.children("orelse"));
            block_ = parent;
        }
    }

    bool
    suite(Suite statements) {
        for (const Node* stmt : statements) {
            const std::string& kind = stmt->kind;
            if (kind == "Assign" || kind == "AnnAssign") {
                if (const Node* value = stmt->child("value")) {
                    const Id id = expression(*value);
                    if (kind == "AnnAssign" && term(id).location == value->location)
                        if (const Node* annotation = stmt->child("annotation"))
                            annotate(term(id).attributes, *annotation);
                    const Node* target = kind == "Assign" ? stmt->children("targets").size() == 1
                                                                ? stmt->child("targets")
                                                                : nullptr
                                                          : stmt->child("target");
                    if (target && target->kind == "Name") {
                        if (term(id).location == value->location)
                            function_.attributes["local." + std::to_string(id)] =
                                target->text("id");
                        else if (value->kind == "Name" && target->text("id") != value->text("id"))
                            function_.attributes["aliased." + std::string(value->text("id"))] =
                                "true";
                    }
                    if (kind == "Assign") {
                        for (const Node* target : stmt->children("targets"))
                            assign(*target, id);
                    } else
                        assign(*stmt->child("target"), id);
                }
            } else if (kind == "AugAssign") {
                const Node& target = *stmt->child("target");
                const Id old = expression(target);
                const Id rhs = expression(*stmt->child("value"));
                const Id result =
                    emit(*stmt, operation(*stmt->child("op")) + "_", {old, rhs}, Effect::Write);
                term(result).alias = old;
                if (target.kind == "Name")
                    assign(target, result);
            } else if (kind == "Expr") {
                expression(*stmt->child("value"));
            } else if (kind == "Assert") {
                const Id condition = expression(*stmt->child("test"));
                // The message is lazy; it never runs on the continuation.
                Attributes attrs;
                if (structural(*stmt))
                    attrs["structural"] = "true";
                if (const Node* message = stmt->child("msg"))
                    attrs["message"] = source(*message);
                emit(*stmt, "assert", {condition}, Effect::Host, std::move(attrs));
            } else if (kind == "Return") {
                const Node* value = stmt->child("value");
                const Id result = value ? expression(*value)
                                        : emit(
                                              *stmt,
                                              "constant",
                                              {},
                                              Effect::Pure,
                                              {{"kind", "NoneType"}, {"value", "None"}}
                                          );
                function_.outputs.push_back(result);
                emit(*stmt, "return", {result}, Effect::Host);
                return false;
            } else if (kind == "If") {
                if (!branch(*stmt))
                    return false;
            } else if (kind == "For" || kind == "While") {
                loop(*stmt);
            } else if (kind == "Break" || kind == "Continue") {
                emit(*stmt, kind == "Break" ? "break" : "continue", {}, Effect::Host);
                return false;
            } else if (kind == "With") {
                std::vector<Id> contexts;
                for (const Node* item : stmt->children("items")) {
                    const Node& context = *item->child("context_expr");
                    const Id enter =
                        emit(context, "with_enter", {expression(context)}, Effect::Host);
                    if (const Node* target = item->child("optional_vars"))
                        assign(*target, enter);
                    contexts.push_back(enter);
                }
                const bool live = suite(stmt->children("body"));
                for (auto it = contexts.rbegin(); it != contexts.rend(); ++it)
                    emit(*stmt, "with_exit", {*it}, Effect::Host);
                if (!live)
                    return false;
            } else if (kind != "Pass") {
                opaque(*stmt);
                if (kind == "Raise")
                    return false;
            }
        }
        return true;
    }
};

// A model constructor passed a class (rather than a module instance) can
// instantiate it indirectly. Such edges may live in otherwise unreachable
// factories; harvest them once, independently of forward entry selection.
void
components(Program& program, std::span<const SourceFile> files, const Index& index) {
    if (program.models.size() < 2)
        return;
    std::unordered_map<std::string, Model*> models;
    for (Model& model : program.models)
        models.emplace(model.symbol, &model);
    std::vector<const Node*> pending;
    for (const SourceFile& file : files) {
        if (!file.tree.size())
            continue;
        pending.push_back(&file.tree.root());
        while (!pending.empty()) {
            const Node& n = *pending.back();
            pending.pop_back();
            for (const auto& field : n.fields)
                for (const Node* child : field.children())
                    if (child && !child->fields.empty())
                        pending.push_back(child);
            if (n.kind != "Call" || (!n.first("args") && !n.first("keywords")))
                continue;
            const auto target = models.find(index.resolve(n.location.file, *n.child("func")));
            if (target == models.end())
                continue;
            const auto add = [&](const Node& argument) {
                const std::string symbol = index.resolve(n.location.file, argument);
                if (symbol != target->first && models.contains(symbol))
                    target->second->components.push_back(symbol);
            };
            for (const Node* arg : n.children("args"))
                add(*arg);
            for (const Node* keyword : n.children("keywords"))
                add(*keyword->child("value"));
        }
    }
    for (Model& model : program.models) {
        std::ranges::sort(model.components);
        const auto duplicates = std::ranges::unique(model.components);
        model.components.erase(duplicates.begin(), duplicates.end());
    }
}

} // namespace

Program
lower(std::span<const SourceFile> files, const Index& index, Exports exports) {
    Program program;
    program.attributes["frontend"] = "python";
    program.attributes["source_schema"] = source_schema;
    Symbols symbols{index};
    for (const auto& fn : index.functions)
        symbols.definitions[fn.symbol] = &fn;
    symbols.files = files;
    auto& model_types = symbols.model_types;
    for (const auto& cls : index.classes)
        symbols.declare(cls);
    for (const auto& cls : index.classes)
        if (cls.model)
            model_types.emplace(cls.symbol, symbols.implementation(cls));
    for (const auto& cls : index.classes) {
        if (!cls.model)
            continue;
        auto members = discover_members(files, symbols.definitions, index, cls, model_types);
        program.models.push_back(
            {cls.symbol, cls.location, cls.bases, std::move(members), cls.mro}
        );
    }
    components(program, files, index);
    symbols.modules.emplace(program);

    // Traverse the reachable helper closure, including inherited mixins.
    // Avoid visiting irrelevant training, dataset and host utility functions.
    std::vector<const FunctionDecl*> work;
    std::unordered_set<std::string> queued;
    const auto request = [&](const std::string& symbol) {
        const auto it = symbols.definitions.find(symbol);
        if (it != symbols.definitions.end() && queued.insert(symbol).second)
            work.push_back(it->second);
    };
    for (const auto& fn : index.functions)
        if (model_types.contains(fn.owner)
            || (exports == Exports::Library && fn.owner.empty() && fn.qualname == fn.name))
            request(fn.symbol);
    for (const Model& model : program.models)
        request(symbols.method(model.symbol, "forward"));
    for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& fn = *work[i];
        Function& function =
            program.functions.emplace_back(Builder(files[fn.file], fn, symbols).run());
        for (const Term& term : function.terms)
            if (!term.target.empty())
                request(term.target);
        for (const std::string& reference : function.references)
            request(reference);
    }
    return program;
}

void
enrich(Program& program, std::span<const SourceFile> files, const Index& index) {
    // Old images may have been edited after compilation. Join metadata at
    // the same occurrence, not by vector position, and retain every saved
    // operand, effect, target and explicit option.
    const Program imported = lower(files, index, Exports::Library);
    const Modules definitions(imported);
    for (Model& model : program.models) {
        const Model* original = definitions.model(model.symbol);
        if (!original)
            continue;
        if (model.components.empty())
            model.components = original->components;
        std::unordered_map<std::string, std::size_t> names;
        for (std::size_t i = 0; i < model.members.size(); ++i)
            names.emplace(model.members[i].name, i);
        for (const Member& member : original->members) {
            if (const auto at = names.find(member.name); at != names.end()) {
                Member& saved = model.members[at->second];
                if (saved.location != member.location)
                    continue;
                // Older snapshots stored the helper itself as a field. The
                // occurrence and the full helper identity have to agree.
                const auto ref =
                    member.attributes.find(saved.kind == "field" ? "factory" : "implementation");
                if ((saved.kind == "field" || saved.kind == "module")
                    && member.kind == "module"
                    && ref != member.attributes.end()
                    && ref->second == saved.target) {
                    saved.kind = member.kind;
                    saved.target = member.target;
                }
                if (saved.target == member.target)
                    saved.attributes.insert(member.attributes.begin(), member.attributes.end());
            } else if (
                const auto group = member.attributes.find("container");
                group != member.attributes.end()
            ) {
                const auto parent = names.find(group->second);
                const Member* declaration = definitions.field(model.symbol, group->second);
                if (parent == names.end()
                    || !declaration
                    || model.members[parent->second].target != declaration->target)
                    continue;
                names.emplace(member.name, model.members.size());
                model.members.push_back(member);
            }
        }
    }
    for (Function& fn : program.functions) {
        const Function* original = definitions.function(fn.symbol);
        if (!original)
            continue;
        if (fn.references.empty())
            fn.references = original->references;
        for (const auto& [key, value] : original->attributes)
            if (!key.starts_with("local."))
                fn.attributes.try_emplace(key, value);
        using Occurrence =
            std::tuple<std::size_t, std::size_t, std::size_t, std::string_view, std::string_view>;
        const auto key = [](const Term& term) -> Occurrence {
            return {
                term.location.file,
                term.location.begin,
                term.location.end,
                term.op,
                term.target
            };
        };
        std::map<Occurrence, const Term*> occurrences;
        for (const Term& term : original->terms)
            if (term.location.known())
                occurrences.emplace(key(term), &term);
        for (Term& term : fn.terms) {
            const auto it = occurrences.find(key(term));
            if (it == occurrences.end())
                continue;
            const Term& source = *it->second;
            if (term.receiver.empty())
                term.receiver = source.receiver;
            for (const auto& [name, value] : source.attributes)
                if (!name.starts_with("metadata.") || term.inputs == source.inputs)
                    term.attributes.try_emplace(name, value);
            if (const auto local = local_binding(*original, source.id); !local.empty())
                fn.attributes.try_emplace("local." + std::to_string(term.id), local);
        }
    }
    program.attributes.try_emplace("source_schema", source_schema);
}

} // namespace proofline::semantics::python
