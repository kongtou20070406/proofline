#include "value_domains.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <deque>
#include <ranges>
#include <unordered_map>

namespace proofline::semantics {
namespace {

// Keep a product's ordered fields separate from the common element obtained
// by iteration. For example enumerate(tensors) yields (scalar, tensor), not
// a pair of unknowns. Shared nodes bound storage by the number of SSA edges.
struct Sequence;

struct Domain {
    ValueKind kind{};
    const Sequence* sequence{};
};

struct Sequence {
    Domain element;
    std::vector<Domain> fields;
};

constexpr Domain scalar{ValueKind::Scalar};
constexpr Domain aggregate{ValueKind::Aggregate};

Domain
common(Domain left, Domain right) {
    if (left.kind != right.kind)
        return {};
    return {left.kind, left.sequence == right.sequence ? left.sequence : nullptr};
}

Domain
element(Domain source) {
    if (source.kind == ValueKind::Dimensions)
        return scalar;
    if (source.sequence)
        return source.sequence->element;
    return {};
}

bool
host_conversion(const Term& term) {
    return term.target == "builtins.int"
           || term.target == "builtins.float"
           || term.target == "builtins.complex"
           || term.target == "builtins.bool"
           || term.target == "builtins.range"
           || term.target.starts_with("math.");
}

bool
arithmetic(const Term& term) {
    return !term.inputs.empty()
           && (pointwise_inputs(term.op) || term.op == "remainder" || term.op == "positive");
}

class Domains {
    std::deque<Sequence> sequences_;
    std::unordered_map<Id, Domain> values_;
    std::unordered_map<std::string_view, Domain> outputs_;
    const Sequence primitives_{scalar, {}};

    Domain
    value(Id id) const {
        const auto it = values_.find(id);
        return it == values_.end() ? Domain{} : it->second;
    }

    Domain
    iterable(Domain item) {
        if (item.kind == ValueKind::Scalar)
            return {ValueKind::Aggregate, &primitives_};
        return {ValueKind::Aggregate, &sequences_.emplace_back(item, std::vector<Domain>{})};
    }

    Domain
    product(std::vector<Domain> fields) {
        if (fields.empty())
            return aggregate;
        Domain item = fields.front();
        for (const Domain field : fields)
            item = common(item, field);
        if (item.kind == ValueKind::Scalar)
            return iterable(scalar);
        return {ValueKind::Aggregate, &sequences_.emplace_back(item, std::move(fields))};
    }

    Domain
    select(const Function& fn, const Term& t, Domain base) {
        const auto* index = selection::find(fn, t.inputs[1]);
        if (index && index->op == "slice")
            return base.kind == ValueKind::Aggregate ? iterable(element(base)) : base;
        if (base.sequence && !base.sequence->fields.empty()) {
            const auto& fields = base.sequence->fields;
            if (auto pos = selection::integer64(fn, index)) {
                if (*pos < 0)
                    *pos += static_cast<std::int64_t>(fields.size());
                if (std::cmp_less(*pos, fields.size()) && *pos >= 0)
                    return fields[*pos];
            }
        }
        return element(base);
    }

    Domain
    infer(const Function& fn, const Term& t) {
        const auto kind = value_kind(t);
        if (kind == ValueKind::Module
            || kind == ValueKind::Tensor
            || kind == ValueKind::Scalar
            || kind == ValueKind::Dimensions)
            return {kind};
        if (option(t, "value_kind") == "scalars")
            return iterable(scalar);
        const auto arg = [&](std::size_t i) {
            return i < t.inputs.size() ? value(t.inputs[i]) : Domain{};
        };
        if (t.op == "list" || t.op == "tuple" || t.op == "set") {
            std::vector<Domain> fields;
            fields.reserve(t.inputs.size());
            for (const Id id : t.inputs)
                fields.push_back(value(id));
            return product(std::move(fields));
        }
        if (t.target == "builtins.zip") {
            std::vector<Domain> fields;
            const auto strict =
                option_slot(t.inputs.size(), t.attributes, std::string_view::npos, "strict");
            for (std::size_t i = 0; i < t.inputs.size(); ++i)
                if (strict != i)
                    fields.push_back(element(arg(i)));
            return iterable(product(std::move(fields)));
        }
        if (t.target == "builtins.enumerate")
            return iterable(product({scalar, element(arg(0))}));
        if (t.target == "builtins.list"
            || t.target == "builtins.tuple"
            || t.target == "builtins.reversed"
            || t.target == "builtins.iter")
            return iterable(element(arg(0)));
        if (t.op == "loop" || t.op == "return")
            return arg(0);
        if (t.op == "iterate" || t.target == "builtins.next")
            return element(arg(0));
        if (t.op == "getitem" && t.inputs.size() == 2)
            return select(fn, t, arg(0));
        if (t.op == "loop_arg")
            return arg(1);
        if ((t.op == "phi" || t.op == "loop_result") && t.inputs.size() == 3) {
            for (std::size_t i : {1, 2}) {
                const auto* alternative = selection::find(fn, t.inputs[i]);
                if (alternative && alternative->op == "unbound")
                    return arg(3 - i);
            }
            return common(arg(1), arg(2));
        }
        if (t.op == "call" || t.op == "call_method" || t.op == "call_module") {
            if (const auto output = outputs_.find(t.target); output != outputs_.end())
                return output->second;
            if (t.target == "builtins.range")
                return {ValueKind::Dimensions};
            if (t.target == "builtins.len"
                || t.target == "builtins.int"
                || t.target == "builtins.float"
                || t.target == "builtins.bool"
                || t.target == "builtins.str"
                || t.target == "builtins.complex"
                || t.target == "builtins.isinstance"
                || t.target == "builtins.hasattr")
                return scalar;
            if (t.target.starts_with("math.")) {
                if (t.target == "math.modf" || t.target == "math.frexp")
                    return iterable(scalar);
                return scalar;
            }
        }
        if (t.op == "is"
            || t.op == "is_not"
            || t.op == "in"
            || t.op == "not_in"
            || t.op == "not"
            || option(t, "syntax") == "JoinedStr")
            return scalar;
        if (arithmetic(t)) {
            bool primitives = true;
            for (const Id input : t.inputs) {
                const ValueKind input_kind = value(input).kind;
                if (input_kind == ValueKind::Tensor)
                    return {ValueKind::Tensor};
                primitives &= input_kind == ValueKind::Scalar;
            }
            if (primitives)
                return scalar;
            if (t.target.starts_with("torch."))
                return {ValueKind::Tensor};
        }
        return {kind};
    }

    // Demand is distinct from type. A host conversion can accept a zero-rank
    // tensor, but pricing untyped arithmetic exclusively feeding such a sink
    // as a device region has no tensor evidence. A single ordinary use wins.
    void
    demand(Function& fn) const {
        std::unordered_map<Id, bool> host;
        host.reserve(fn.terms.size());
        for (const Id result : fn.outputs)
            host.emplace(result, false);
        for (Term& t : std::views::reverse(fn.terms)) {
            bool needed = host_conversion(t);
            if (const auto it = host.find(t.id);
                it != host.end() && it->second && value(t.id).kind == ValueKind::Unknown) {
                if (arithmetic(t)) {
                    t.attributes["host_use"] = "only";
                    needed = true;
                } else if (t.target.starts_with("numpy.") || t.op == "phi") {
                    needed = true;
                }
            }
            for (const Id id : t.inputs)
                if (const auto [it, fresh] = host.emplace(id, needed); !fresh)
                    it->second &= needed;
        }
    }

public:
    void
    apply(Function& fn) {
        values_.clear();
        values_.reserve(fn.terms.size());
        bool conversions = false;
        for (Term& t : fn.terms) {
            conversions |= host_conversion(t);
            const Domain result = infer(fn, t);
            values_.emplace(t.id, result);
            if (result.kind == ValueKind::Scalar && t.op != "constant")
                t.attributes["value_kind"] = "scalar";
            else if (result.kind == ValueKind::Dimensions)
                t.attributes["value_kind"] = "dimensions";
            else if (result.sequence == &primitives_)
                t.attributes["value_kind"] = "scalars";
            else if (result.kind == ValueKind::Aggregate && result.sequence)
                t.attributes["value_kind"] = "aggregate";
        }
        if (conversions)
            demand(fn);
        if (!fn.outputs.empty()) {
            Domain output = value(fn.outputs.front());
            for (const Id id : fn.outputs)
                output = common(output, value(id));
            outputs_.emplace(fn.symbol, output);
        }
    }
};

} // namespace

void
infer_value_domains(Program& program) {
    Domains domains;
    for (Function& fn : program.functions)
        domains.apply(fn);
}

} // namespace proofline::semantics
