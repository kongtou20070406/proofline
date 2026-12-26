#include "application/source_exchange.hpp"
#include "proofline/semantics/interchange.hpp"
#include "proofline/semantics/operators.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::bindings::source {
using namespace proofline::semantics;
using namespace pybind11::literals;

namespace {
constexpr std::array effects{
    std::pair{"pure", Effect::Pure},
    std::pair{"write", Effect::Write},
    std::pair{"random", Effect::Random},
    std::pair{"state", Effect::State},
    std::pair{"host", Effect::Host},
    std::pair{"opaque", Effect::Opaque}
};
} // namespace

const char*
spelling(Effect effect) {
    for (const auto& [name, value] : effects)
        if (value == effect)
            return name;
    throw std::invalid_argument("Unknown semantic effect");
}

std::string
type_label(std::string_view text) {
    const auto first = text.find_first_not_of(" \t");
    if (first == text.npos)
        return {};
    std::string result(text.substr(first, text.find_last_not_of(" \t") + 1 - first));
    for (char& c : result)
        if (c >= 'A' && c <= 'Z')
            c = static_cast<char>(c - 'A' + 'a');
    return result;
}

std::string
type_label(py::handle value) {
    return value.is_none() ? std::string{} : type_label(py::str(value).cast<std::string>());
}

namespace {
Effect
read_effect(std::string_view text) {
    for (const auto& [name, value] : effects)
        if (text == name)
            return value;
    throw std::invalid_argument("Unknown semantic effect: " + std::string(text));
}

// Saved programs are records. Trace adapters also accept live ComputeDAG
// and OpNode objects without importing Python modules or running a model.
py::object
field(py::handle row, const char* key) {
    if (PyDict_Check(row.ptr())) {
        if (PyObject* value = PyDict_GetItemString(row.ptr(), key))
            return py::reinterpret_borrow<py::object>(value);
        return py::none();
    }
    return py::getattr(row, key, py::none());
}

template <class T>
T
checked(py::handle item, const char* key) {
    try {
        return py::cast<T>(item);
    } catch (const py::cast_error&) {
        throw std::invalid_argument(std::string("Invalid IR field: ") + key);
    }
}

template <class T>
T
required(py::handle row, const char* key) {
    const auto item = field(row, key);
    if (item.is_none())
        throw std::invalid_argument(std::string("Missing IR field: ") + key);
    return checked<T>(item, key);
}

template <class T>
T
optional(py::handle row, const char* key, T fallback = {}) {
    const auto item = field(row, key);
    return item.is_none() ? std::move(fallback) : checked<T>(item, key);
}

using Ids = std::vector<Id>;
using Names = std::vector<std::string>;
using Rows = std::vector<py::dict>;

SourceSpan
read_location(py::dict row) {
    const auto span = field(row, "location");
    if (span.is_none())
        return {};
    return {
        required<std::size_t>(span, "file"),
        required<std::size_t>(span, "begin"),
        required<std::size_t>(span, "end")
    };
}

std::optional<Shape>
read_shape(py::handle shape) {
    if (shape.is_none())
        return std::nullopt;
    Shape result;
    for (py::handle item : checked<std::vector<py::object>>(shape, "shape")) {
        if (item.is_none())
            result.emplace_back("?");
        else if (PyLong_Check(item.ptr()) || PyUnicode_Check(item.ptr()))
            result.emplace_back(py::str(item));
        else
            throw std::invalid_argument("Expected an integer or symbolic shape dimension");
    }
    return result;
}

ValueType
saved_type(py::handle row) {
    if (row.is_none() || PyList_Check(row.ptr()) || PyTuple_Check(row.ptr()))
        return {read_shape(row)};
    return {
        read_shape(field(row, "shape")),
        optional<std::string>(row, "dtype"),
        optional<std::string>(row, "device"),
        optional<std::string>(row, "layout")
    };
}
} // namespace

// Only new inputs are normalized. Historical image labels remain verbatim.
ValueType
read_type(py::handle row) {
    if (row.is_none())
        return {};
    if (PyList_Check(row.ptr()) || PyTuple_Check(row.ptr()))
        return {read_shape(row)};
    if (!py::isinstance<py::dict>(row))
        throw std::invalid_argument("Expected a value type or shape");
    return {
        read_shape(field(row, "shape")),
        type_label(field(row, "dtype")),
        type_label(field(row, "device")),
        type_label(field(row, "layout"))
    };
}

py::dict
value_type(const ValueType& type) {
    return record(
        "shape"_a = type.shape,
        "dtype"_a = type.dtype,
        "device"_a = type.device,
        "layout"_a = type.layout
    );
}

py::dict
block(const Block& b, const Locations& loc) {
    return record(
        "id"_a = b.id,
        "parent"_a = b.parent,
        "kind"_a = b.kind,
        "condition"_a = b.condition,
        "location"_a = loc(b.location)
    );
}

py::dict
term(const Term& t, const Locations& loc) {
    return record(
        "id"_a = t.id,
        "op"_a = t.op,
        "inputs"_a = t.inputs,
        "effect"_a = spelling(t.effect),
        "location"_a = loc(t.location),
        "block"_a = t.block,
        "alias"_a = t.alias,
        "writes"_a = t.writes,
        "type"_a = value_type(t.type),
        "attributes"_a = t.attributes,
        "target"_a = t.target,
        "receiver"_a = t.receiver,
        "dependencies"_a = t.dependencies
    );
}

py::dict
program(const Program& p, const Locations& loc) {
    py::list models, functions;
    for (const Model& model : p.models) {
        py::list members;
        for (const Member& member : model.members)
            members.append(record(
                "name"_a = member.name,
                "kind"_a = member.kind,
                "target"_a = member.target,
                "location"_a = loc(member.location),
                "type"_a = value_type(member.type),
                "attributes"_a = member.attributes
            ));
        models.append(record(
            "symbol"_a = model.symbol,
            "location"_a = loc(model.location),
            "bases"_a = model.bases,
            "members"_a = members,
            "mro"_a = model.mro,
            "components"_a = model.components
        ));
    }
    for (const Function& fn : p.functions) {
        py::list blocks, terms;
        for (const Block& b : fn.blocks)
            blocks.append(block(b, loc));
        for (const Term& t : fn.terms)
            terms.append(term(t, loc));
        functions.append(record(
            "symbol"_a = fn.symbol,
            "owner"_a = fn.owner,
            "location"_a = loc(fn.location),
            "parameters"_a = fn.parameters,
            "attributes"_a = fn.attributes,
            "blocks"_a = blocks,
            "terms"_a = terms,
            "outputs"_a = fn.outputs,
            "references"_a = fn.references
        ));
    }
    return record("models"_a = models, "functions"_a = functions, "attributes"_a = p.attributes);
}

Program
read_program(py::dict doc) {
    Program p;
    p.attributes = optional<Attributes>(doc, "attributes");
    bool legacy =
        option(p.attributes, "frontend") == "python" && !p.attributes.contains("source_schema");
    for (const auto& row : required<Rows>(doc, "models")) {
        Model& m = p.models.emplace_back();
        m.symbol = required<std::string>(row, "symbol");
        m.location = read_location(row);
        m.bases = required<Names>(row, "bases");
        m.mro = required<Names>(row, "mro");
        m.components = optional<Names>(row, "components");
        legacy |= !row.contains("components");
        for (const auto& r : required<Rows>(row, "members"))
            m.members.push_back(
                {required<std::string>(r, "name"),
                 required<std::string>(r, "kind"),
                 optional<std::string>(r, "target"),
                 read_location(r),
                 saved_type(field(r, "type")),
                 optional<Attributes>(r, "attributes")}
            );
    }
    for (const auto& row : required<Rows>(doc, "functions")) {
        Function& fn = p.functions.emplace_back();
        fn.symbol = required<std::string>(row, "symbol");
        fn.owner = optional<std::string>(row, "owner");
        fn.location = read_location(row);
        fn.parameters = required<Names>(row, "parameters");
        fn.references = optional<Names>(row, "references");
        legacy |= !row.contains("references");
        fn.attributes = optional<Attributes>(row, "attributes");
        fn.outputs = required<Ids>(row, "outputs");
        for (const auto& b : required<Rows>(row, "blocks"))
            fn.blocks.push_back(
                {required<Id>(b, "id"),
                 required<Id>(b, "parent"),
                 required<std::string>(b, "kind"),
                 optional<std::optional<Id>>(b, "condition"),
                 read_location(b)}
            );
        // Resolve local value references while decoding. Native producers
        // already build in definition order and need no extra graph walk.
        std::unordered_set<Id> defined;
        const auto operand = [&](Id id) {
            if (!defined.contains(id))
                throw std::invalid_argument(fn.symbol + ": unknown operand %" + std::to_string(id));
        };
        for (const auto& t : required<Rows>(row, "terms")) {
            fn.terms.push_back(
                {required<Id>(t, "id"),
                 required<std::string>(t, "op"),
                 required<Ids>(t, "inputs"),
                 read_effect(required<std::string>(t, "effect")),
                 read_location(t),
                 required<Id>(t, "block"),
                 optional<std::optional<Id>>(t, "alias"),
                 optional<Ids>(t, "writes"),
                 saved_type(field(t, "type")),
                 optional<Attributes>(t, "attributes"),
                 optional<std::string>(t, "target"),
                 optional<std::string>(t, "receiver"),
                 optional<Ids>(t, "dependencies")}
            );
            const Term& term = fn.terms.back();
            for (const Id input : term.inputs)
                operand(input);
            if (term.alias)
                operand(*term.alias);
            for (const Id target : term.writes)
                operand(target);
            for (const Id predecessor : term.dependencies)
                operand(predecessor);
            if (!defined.insert(term.id).second)
                throw std::invalid_argument(
                    fn.symbol + ": duplicate value %" + std::to_string(term.id)
                );
        }
        for (const Id output : fn.outputs)
            operand(output);
    }
    if (legacy)
        upgrade_legacy(p);
    return p;
}

namespace {
// Tensor traces omit non-tensor operands. A scalar in a data slot needs
// a value identity (x + 1 and x + 2 differ); options such as add's alpha
// remain attributes. A spec can use either an explicit SSA constant or the
// same named scalar form as the dispatcher.
template <typename NextId>
void
scalar_operands(Function& fn, Term& term, const py::dict& attrs, NextId next) {
    const auto slots = pointwise_inputs(term.op);
    if (term.effect != Effect::Pure || term.inputs.size() >= slots || attrs.empty())
        return;
    std::size_t position = 0;
    for (const auto key : parameter_names(term).first(slots)) {
        py::object operand = field(attrs, key.data());
        if (key == "input" && operand.is_none())
            operand = field(attrs, "self");
        if (key == "exponent" && operand.is_none())
            operand = field(attrs, "power");
        if (position <= term.inputs.size()
            && (PyLong_Check(operand.ptr()) || PyFloat_Check(operand.ptr()))) {
            const Id fresh = next();
            Term& value = fn.terms.emplace_back();
            value.id = fresh;
            value.op = "constant";
            value.attributes["value"] = py::repr(operand);
            value.attributes["kind"] = PyBool_Check(operand.ptr())    ? "bool"
                                       : PyFloat_Check(operand.ptr()) ? "float"
                                                                      : "int";
            term.inputs.insert(term.inputs.begin() + position, value.id);
        }
        ++position;
    }
}

void
collect(Attributes& attributes, py::dict values, const std::string& prefix) {
    for (const auto& [key, value] : values)
        attributes[prefix + py::cast<std::string>(key)] = py::str(value);
}

Function&
entry(Program& p, py::handle row) {
    Function& fn = p.functions.emplace_back();
    fn.symbol = optional<std::string>(row, "name", "forward");
    fn.blocks.push_back({0, 0, "entry"});
    return fn;
}

void
sinks(Function& fn) {
    std::unordered_set<Id> used;
    for (const Term& t : fn.terms) {
        used.insert(t.inputs.begin(), t.inputs.end());
        used.insert(t.dependencies.begin(), t.dependencies.end());
    }
    for (const Term& t : fn.terms)
        if (!used.contains(t.id))
            fn.outputs.push_back(t.id);
}
} // namespace

Program
read_spec(py::dict spec) {
    Program p;
    collect(p.attributes, optional<py::dict>(spec, "attributes"), "");
    p.attributes["frontend"] = "spec";
    Function& fn = entry(p, spec);
    std::unordered_map<std::string, Id> definitions;
    const auto define = [&](const std::string& name, Term t) {
        t.id = static_cast<Id>(fn.terms.size());
        if (!definitions.emplace(name, t.id).second)
            throw std::invalid_argument("Duplicate value in model spec: " + name);
        // A result label is provenance, not part of expression equality.
        if (t.op == "argument" || t.op == "parameter" || t.op == "buffer")
            t.attributes["name"] = name;
        else
            p.attributes["value." + std::to_string(t.id)] = name;
        fn.terms.push_back(std::move(t));
    };
    const auto lookup = [&](const std::string& name) -> Id {
        const auto it = definitions.find(name);
        if (it == definitions.end())
            throw std::invalid_argument("Unknown or forward reference in model spec: " + name);
        return it->second;
    };
    for (const auto& [key, kind] :
         {std::pair{"inputs", "argument"},
          std::pair{"parameters", "parameter"},
          std::pair{"buffers", "buffer"}}) {
        const auto entries = optional<py::dict>(spec, key);
        for (const auto& [k, type] : entries) {
            const std::string name = checked<std::string>(k, key);
            Term t;
            t.op = kind;
            t.type = read_type(type);
            if (t.op == "argument")
                fn.parameters.push_back(name);
            define(name, std::move(t));
        }
    }
    for (const py::dict& node : required<Rows>(spec, "nodes")) {
        Term t;
        for (const auto& input : optional<Names>(node, "inputs"))
            t.inputs.push_back(lookup(input));
        for (const auto& edge : optional<Names>(node, "dependencies"))
            t.dependencies.push_back(lookup(edge));
        const auto attributes = optional<py::dict>(node, "attributes");
        collect(t.attributes, attributes, "");
        identify_operator(t, required<std::string>(node, "op"), &fn);
        if (node.contains("effect"))
            t.effect = read_effect(required<std::string>(node, "effect"));
        if (node.contains("alias"))
            t.alias = lookup(required<std::string>(node, "alias"));
        else if (
            const auto out = find_option(t, "out");
            out && t.effect == Effect::Write && definitions.contains(std::string(*out))
        )
            t.alias = lookup(std::string(*out));
        for (const auto& target : optional<Names>(node, "writes"))
            t.writes.push_back(lookup(target));
        scalar_operands(fn, t, attributes, [&]() { return static_cast<Id>(fn.terms.size()); });
        t.type = read_type(field(node, "type"));
        define(required<std::string>(node, "name"), std::move(t));
    }
    if (spec.contains("outputs")) {
        for (const std::string& name : required<Names>(spec, "outputs"))
            fn.outputs.push_back(lookup(name));
    } else {
        sinks(fn);
    }
    return p;
}

namespace {
// Tracers can fold a view into an edge. A GEMM consuming a flattened
// [B,S,H] calls for its actual [B*S,H] operand, not its producer's shape.
// Views of one storage (including Q, K and V) stay distinct SSA values.
struct TraceOperands {
    struct Outputs {
        Names roots;
        bool primary_seen{}, other_seen{};

        std::optional<std::size_t>
        use(py::handle root) {
            if (!root.is_none()) {
                const auto it = std::ranges::find(roots, py::str(root).cast<std::string>());
                if (it != roots.end()) {
                    primary_seen |= it == roots.begin();
                    other_seen |= it != roots.begin();
                    return static_cast<std::size_t>(it - roots.begin());
                }
            }
            // A capture with unknown output identity still records the tuple.
            other_seen = true;
            return {};
        }
    };

    Function& fn;
    std::unordered_set<Id> ids;
    std::unordered_map<Id, std::size_t> producers;
    std::unordered_map<std::string, std::vector<std::size_t>> roots;
    std::unordered_map<Id, Outputs> tuples;
    Id fresh{};

    Id
    new_id() {
        while (ids.contains(fresh))
            ++fresh;
        return fresh++;
    }

    void
    observe_outputs(Id id, const py::dict& attrs) {
        if (const py::object roots = field(attrs, "output_root_ids"); !roots.is_none()) {
            Outputs& tuple = tuples[id];
            for (py::handle item : checked<py::sequence>(roots, "output_root_ids"))
                tuple.roots.emplace_back(py::str(item));
        }
    }

    void
    project_outputs(const py::dict& notes) {
        // Graph output IDs describe producing operations. The returned
        // values may be views of their results, or several slots of one
        // tuple. Keep user-supplied output selections authoritative.
        const Rows outputs = optional<Rows>(notes, "model_outputs");
        Ids order;
        std::unordered_set<Id> seen;
        for (const py::dict& output : outputs) {
            const auto id = optional<std::optional<Id>>(output, "node_id");
            if (id && seen.insert(*id).second)
                order.push_back(*id);
        }
        const bool observed = !outputs.empty() && order == fn.outputs;
        if (observed) {
            Ids results;
            for (const py::dict& output : outputs) {
                const auto id = optional<std::optional<Id>>(output, "node_id");
                if (!id)
                    continue;
                py::dict edge;
                for (const auto& [key, property] :
                     {std::pair{"shape", "in_shapes"},
                      std::pair{"strides", "in_strides"},
                      std::pair{"root_id", "operand_root_ids"},
                      std::pair{"storage_offset", "in_storage_offsets"},
                      std::pair{"dtype", "operand_dtypes"}})
                    if (output.contains(key))
                        edge[property] = py::make_tuple(output[key]);
                results.push_back(operand(edge, 0, *id));
            }
            fn.outputs = std::move(results);
        }
        for (const auto& [id, tuple] : tuples) {
            if (!tuple.primary_seen || tuple.other_seen)
                continue;
            if (!observed && std::ranges::find(fn.outputs, id) != fn.outputs.end())
                continue;
            project_primary_result(fn.terms[producers.at(id)]);
        }
    }

    Id
    operand(py::dict attrs, std::size_t slot, std::optional<Id> parent) {
        const auto at = [&](const char* key) -> py::object {
            const auto values = field(attrs, key);
            if (PyTuple_Check(values.ptr()) || PyList_Check(values.ptr())) {
                if (slot < static_cast<std::size_t>(PySequence_Fast_GET_SIZE(values.ptr())))
                    return py::reinterpret_borrow<py::object>(
                        PySequence_Fast_GET_ITEM(values.ptr(), slot)
                    );
            } else if (!values.is_none()) {
                const auto seq = checked<py::sequence>(values, key);
                if (slot < seq.size())
                    return seq[slot];
            }
            return py::none();
        };
        const auto flag = [&](const char* key) -> bool {
            const auto value = at(key);
            return !value.is_none() && checked<bool>(value, key);
        };
        const auto strides = at("in_strides");
        const auto offset = at("in_storage_offsets");
        const auto shape = read_shape(at("in_shapes"));
        Term t;
        if (parent) {
            if (!producers.contains(*parent))
                throw std::invalid_argument(
                    "Unknown or forward trace input: " + std::to_string(*parent)
                );
            const Term& producer = fn.terms[producers.at(*parent)];
            const auto differs = [&](const char* key, py::handle item) {
                const auto it = producer.attributes.find(key);
                return !item.is_none()
                       && it != producer.attributes.end()
                       && it->second != py::str(item).cast<std::string>();
            };
            const auto tuple = tuples.find(*parent);
            const auto index = tuple == tuples.end() ? std::optional<std::size_t>{0}
                                                     : tuple->second.use(at("operand_root_ids"));
            if (index == 0
                && (!shape || shape == producer.type.shape)
                && !differs("trace.out_strides", strides)
                && !differs("trace.out_storage_offset", offset))
                return *parent;
            t.type = producer.type;
            if (index == 0) {
                t.op = "trace_view";
                t.alias = *parent;
            } else {
                t.op = "trace_result";
                if (index)
                    t.attributes.emplace("index", std::to_string(*index));
                t.type.shape.reset();
            }
            t.inputs = {*parent};
        } else {
            t.op = flag("operand_is_param")    ? "parameter"
                   : flag("operand_is_buffer") ? "buffer"
                                               : "argument";
        }
        if (!strides.is_none())
            t.attributes["strides"] = py::str(strides);
        if (!offset.is_none())
            t.attributes["storage_offset"] = py::str(offset);
        if (const auto contiguous = at("in_contiguous"); !contiguous.is_none())
            t.attributes["contiguous"] = py::str(contiguous);
        const auto property = [&](std::string& value, const char* name, const char* alias) {
            auto item = at(name);
            if (item.is_none())
                item = at(alias);
            if (!item.is_none())
                value = type_label(item);
        };
        property(t.type.dtype, "operand_dtypes", "in_dtypes");
        property(t.type.device, "operand_devices", "in_devices");
        property(t.type.layout, "operand_layouts", "in_layouts");
        if (shape)
            t.type.shape = shape;
        const auto observed = at("operand_names");
        if (const auto root = at("operand_root_ids"); !root.is_none()) {
            const std::string key = py::str(root);
            t.attributes["storage_root"] = key;
            if (!parent) {
                auto& views = roots[key];
                // Equal storage alone is insufficient: slices of the same
                // base tensor may refer to different parts of its storage.
                for (const std::size_t index : views) {
                    const Term& value = fn.terms[index];
                    if (shape
                        && !strides.is_none()
                        && !offset.is_none()
                        && value.op == t.op
                        && value.type == t.type
                        && option(value, "strides") == option(t, "strides")
                        && option(value, "storage_offset") == option(t, "storage_offset")
                        && (observed.is_none()
                            || option(value, "name") == py::str(observed).cast<std::string>()))
                        return value.id;
                }
                if (!views.empty())
                    t.alias = fn.terms[views.front()].id;
                views.push_back(fn.terms.size());
            }
        }
        t.id = new_id();
        if (!parent) {
            const std::string name = observed.is_none() ? "external_" + std::to_string(t.id)
                                                        : py::str(observed).cast<std::string>();
            t.attributes["name"] = name;
            if (t.op == "argument")
                fn.parameters.push_back(name);
        }
        fn.terms.push_back(std::move(t));
        return fn.terms.back().id;
    }
};
} // namespace

Program
read_trace(py::object trace) {
    Program p;
    std::string error;
    if (const auto graph = field(trace, "graph"); !graph.is_none())
        trace = graph;
    else if (const auto prefix = field(trace, "prefix"); !prefix.is_none()) {
        error = optional<std::string>(trace, "error", "incomplete trace");
        trace = prefix;
    }
    Function& fn = entry(p, trace);
    const auto notes = optional<py::dict>(trace, "notes");
    if (error.empty())
        error = optional<std::string>(notes, "trace_error");
    if (error.empty() && optional<std::string>(notes, "trace_status") == "partial")
        error = optional<std::string>(notes, "error", "incomplete trace");
    // A trace has a useful observed prefix even if the host stopped at an
    // external operation. Its scope stays on the definition across linking.
    p.attributes["frontend"] = "trace";
    fn.attributes["trace.scope"] = error.empty() ? "sample" : "prefix";
    if (!error.empty())
        fn.attributes["trace.error"] = std::move(error);
    collect(p.attributes, notes, "trace.");
    const py::object dtype = field(trace, "dtype");
    if (!dtype.is_none())
        p.attributes["trace.dtype"] = type_label(dtype);
    else if (notes.contains("dtype"))
        p.attributes["trace.dtype"] = type_label(notes["dtype"]);
    for (const auto* key : {"param_bytes", "input_bytes", "output_bytes"})
        if (const auto value = field(trace, key); !value.is_none())
            p.attributes[std::string("trace.") + key] = py::str(value);
    const auto nodes = required<std::vector<py::object>>(trace, "nodes");
    TraceOperands values{fn};
    for (const auto& row : nodes)
        values.ids.insert(required<Id>(row, "id"));
    for (const auto& row : nodes) {
        const py::dict attrs = optional<py::dict>(row, "attrs");
        const auto parents = optional<Ids>(row, "parents");
        Term t;
        t.id = required<Id>(row, "id");
        const bool operands = attrs.contains("input_parents");
        std::vector<std::optional<Id>> observed;
        if (operands) {
            observed = required<std::vector<std::optional<Id>>>(attrs, "input_parents");
            for (const auto& id : observed) {
                t.inputs.push_back(values.operand(attrs, t.inputs.size(), id));
            }
        }
        // Classify hazards in the trace's ID space. Materializing a folded
        // view above changes the immediate SSA operand but not the data edge.
        for (Id parent : parents)
            if (std::find(observed.begin(), observed.end(), parent) == observed.end())
                t.dependencies.push_back(parent);
        collect(t.attributes, attrs, "trace.");
        identify_operator(t, required<std::string>(row, "name"));
        // A dependency set carries neither operand ordering nor multiplicity.
        // Keep it for liveness, never use it to identify equivalent arithmetic.
        if (!operands) {
            t.attributes["operand_scope"] = "dependencies";
            t.alias.reset();
            t.effect = Effect::Opaque;
        }
        if (operands && !optional<bool>(attrs, "is_inplace"))
            scalar_operands(fn, t, attrs, [&]() { return values.new_id(); });
        if (attrs.contains("operand_roles"))
            assign_operand_roles(t, required<Names>(attrs, "operand_roles"));
        // OpNode records tensor arguments only. Different scalar constants
        // in x+1 and x+2 would otherwise share an expression key.
        if ((t.op == "add" || t.op == "mul" || t.op == "sub" || t.op == "div")
            && t.inputs.size() < 2)
            t.effect = Effect::Opaque;
        if (optional<bool>(attrs, "is_inplace")) {
            t.effect = Effect::Write;
            if (operands && (attrs.contains("write_inputs") || !t.alias)) {
                const auto slots = optional<std::vector<std::size_t>>(attrs, "write_inputs", {0});
                t.alias.reset();
                for (std::size_t i : slots) {
                    if (i >= t.inputs.size())
                        throw std::invalid_argument(
                            "Invalid trace write slot in node " + std::to_string(t.id)
                        );
                    if (slots.size() == 1)
                        t.alias = t.inputs[i];
                    else
                        t.writes.push_back(t.inputs[i]);
                }
            }
        } else if (optional<bool>(attrs, "is_random"))
            t.effect = Effect::Random;
        else if (optional<bool>(attrs, "is_host_sync"))
            t.effect = Effect::Host;
        else if (optional<bool>(attrs, "effectful"))
            t.effect = Effect::Opaque;
        t.type.shape = read_shape(field(attrs, "out_shape"));
        t.type.dtype = type_label(field(attrs, "out_dtype"));
        t.type.device = type_label(field(attrs, "out_device"));
        t.type.layout = type_label(field(attrs, "out_layout"));
        for (const auto* key :
             {"kind",
              "W_fwd",
              "W_bwd_dx",
              "W_bwd_dw",
              "Q_fwd",
              "Q_bwd_store",
              "Q_bwd_remat",
              "Q_hk_fwd",
              "Q_hk_bwd",
              "act_save_bytes",
              "remat_flops",
              "tau_fwd",
              "tau_bwd",
              "requires_grad_in",
              "requires_grad_param"})
            if (const auto value = field(row, key); !value.is_none())
                t.attributes[std::string("trace.") + key] = py::str(value);
        if (optional<bool>(attrs, "model_output"))
            fn.outputs.push_back(t.id);
        values.observe_outputs(t.id, attrs);
        values.producers.emplace(t.id, fn.terms.size());
        fn.terms.push_back(std::move(t));
    }
    if (notes.contains("output_node_ids"))
        fn.outputs = required<Ids>(notes, "output_node_ids");
    else if (fn.outputs.empty())
        sinks(fn);
    values.project_outputs(notes);
    return p;
}

} // namespace proofline::bindings::source
