#include "proofline/semantics/construction.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/catalog.hpp"
#include "proofline/semantics/computation.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/selection.hpp"

#include <algorithm>

namespace proofline::semantics {
namespace {

// A container consumes the list *at the splat*, not at the list literal.
// Constructor SSA is ordered by local ID. Inline literals have an empty
// interval; for named lists we follow versioned += aliases and the ordered
// mutations before this particular use. Conditional construction requires
// more than one layout and therefore has no single static slot vector.
std::optional<std::vector<Id>>
elements(const Term& items, const Term& use, const Definitions& terms) {
    const Term* root = &items;
    while (root->op == "add_" && root->alias && *root->alias < root->id)
        root = terms.at(*root->alias);
    if (root->op != "list" && root->op != "tuple")
        return {};
    std::vector<Id> result;
    result.reserve(root->inputs.size());
    const auto extend = [&](const Term& source, const Term& end) {
        const auto values = elements(source, end, terms);
        if (!values)
            return false;
        result.insert(result.end(), values->begin(), values->end());
        return true;
    };
    for (const Id input : root->inputs) {
        const Term& value = *terms.at(input);
        if (value.op == "unpack_args") {
            if (value.inputs.size() != 1 || !extend(*terms.at(value.inputs.front()), value))
                return {};
        } else
            result.push_back(input);
    }
    if (root->op == "tuple" || use.id == root->id + 1)
        return result;
    std::vector<const Term*> effects;
    for (const auto& [id, term] : terms)
        if (root->id < id && id < use.id && term->effect != Effect::Pure && !term->inputs.empty())
            effects.push_back(term);
    std::ranges::sort(effects, {}, &Term::id);
    std::vector<Id> aliases{root->id};
    for (const Term* term : effects) {
        const auto alias = [&](Id input) { return std::ranges::contains(aliases, input); };
        if (!std::ranges::any_of(term->inputs, alias))
            continue;
        if (term->op == "unpack_args")
            continue; // An earlier snapshot does not mutate this list.
        if (term->block != use.block || term->inputs.size() != 2 || !alias(term->inputs.front()))
            return {};
        const auto method =
            term->op == "call_method" ? option(*term, "member") : std::string_view{};
        const Id value = term->inputs.back();
        if (method == "append")
            result.push_back(value);
        else if (method == "extend" || term->op == "add_") {
            if (alias(value) || !extend(*terms.at(value), *term))
                return {};
            if (term->op == "add_")
                aliases.push_back(term->id);
        } else
            return {};
    }
    return result;
}

} // namespace

std::vector<Id>
constructor_slots(
    const Term& seq,
    const Definitions& terms,
    std::vector<std::string>* registrations
) {
    std::vector<Id> result;
    if (registrations)
        registrations->clear();
    const auto op = module_op(find_option(seq, "constructor").value_or(seq.target));
    if (op == "module_list" || op == "parameter_list") {
        if (seq.inputs.size() != 1)
            return {};
        return elements(*terms.at(seq.inputs.front()), seq, terms).value_or(std::vector<Id>{});
    }
    // Replacing an OrderedDict key keeps its original position.
    std::unordered_map<std::string_view, std::size_t> keys;
    const auto append = [&](std::string_view name, Id id) {
        const auto [it, fresh] = keys.try_emplace(name, result.size());
        if (fresh) {
            if (registrations)
                registrations->emplace_back(name);
            result.push_back(id);
        } else {
            result[it->second] = id;
        }
    };
    for (const Id input : seq.inputs) {
        const Term& arg = *terms.at(input);
        const bool named = arg.target == "collections.OrderedDict" && seq.inputs.size() == 1;
        if (named && arg.attributes.contains("keywords") && !arg.attributes.contains("starred")) {
            std::string_view names = option(arg, "keywords");
            if (static_cast<std::size_t>(std::ranges::count(names, ',')) + 1 != arg.inputs.size())
                return {};
            for (const Id item : arg.inputs) {
                const auto comma = names.find(',');
                append(names.substr(0, comma), item);
                if (comma != names.npos)
                    names.remove_prefix(comma + 1);
            }
            return result;
        }
        if (!named && arg.op != "unpack_args") {
            result.push_back(input);
            continue;
        }
        if (arg.inputs.size() != 1)
            return {};
        const Term& items = *terms.at(arg.inputs.front());
        if (named && items.op == "dict") {
            for (std::size_t i = 0; i < items.inputs.size(); i += 2) {
                if (i + 1 == items.inputs.size()
                    || terms.at(items.inputs[i + 1])->op == "unpack_dict")
                    return {};
                const auto name = literal(*terms.at(items.inputs[i]));
                if (!name)
                    return {};
                append(*name, items.inputs[i + 1]);
            }
            return result;
        }
        const auto values = elements(items, arg, terms);
        if (!values)
            return {};
        for (Id item : *values) {
            const Term& entry = *terms.at(item);
            if (named) {
                if (entry.op != "tuple" || entry.inputs.size() != 2)
                    return {};
                const auto name = literal(*terms.at(entry.inputs.front()));
                if (!name)
                    return {};
                append(*name, entry.inputs[1]);
            } else
                result.push_back(item);
        }
    }
    return result;
}

Constructors::Constructors(const Program& program) {
    for (const Function& fn : program.functions) {
        if (fn.outputs.size() != 1)
            continue;
        const Term* value = selection::find(fn, fn.outputs.front());
        if (value && value->op == "call")
            factories_.emplace(fn.symbol, Factory{&fn, value});
    }
}

const Constructors::Factory*
Constructors::factory(std::string_view symbol) const {
    const auto it = factories_.find(symbol);
    return it == factories_.end() ? nullptr : &it->second;
}

std::string_view
Constructors::target(std::string_view symbol) const {
    // Local factory chains end in a constructor, an external declaration
    // or a recursive edge. A cycle cannot resolve a concrete layer type.
    for (std::size_t depth = 0; depth <= factories_.size(); ++depth) {
        if (const std::string_view canonical = module_symbol(symbol); !canonical.empty())
            return canonical;
        const auto* declaration = factory(symbol);
        if (!declaration)
            return symbol;
        const Term& result = *declaration->result;
        symbol = find_option(result, "constructor").value_or(result.target);
    }
    return {};
}

std::string_view
Constructors::target(const Term& term) const {
    return target(find_option(term, "constructor").value_or(term.target));
}

std::optional<std::string_view>
Constructors::argument(
    const Term& term,
    const Definitions& terms,
    std::size_t position,
    std::string_view key
) const {
    // A factory's own arguments have a different signature. Bind a
    // forwarded argument to its caller only after finding the inner slot.
    const Term* call = &term;
    std::vector<const Factory*> path;
    while (true) {
        if (const auto bound = find_option(*call, key))
            return bound;
        const auto* declaration = factory(call->target);
        if (!declaration)
            break;
        if (path.size() == factories_.size())
            return {};
        path.push_back(declaration);
        call = declaration->result;
    }
    while (true) {
        const auto index = factory(call->target)
                               ? argument_slot(*call, position, key)
                               : option_slot(call->inputs.size(), call->attributes, position, key);
        if (!index)
            return {};
        const Id id = call->inputs[*index];
        const Term* value =
            path.empty() ? terms.at(id) : selection::find(*path.back()->function, id);
        if (!value)
            return {};
        if (value->op != "argument" || path.empty())
            return literal(*value);
        const Function& owner = *path.back()->function;
        key = option(*value, "name");
        const auto formal = std::ranges::find(owner.parameters, key);
        if (formal == owner.parameters.end())
            return {};
        position = static_cast<std::size_t>(formal - owner.parameters.begin());
        path.pop_back();
        call = path.empty() ? &term : path.back()->result;
    }
}

std::optional<std::string_view>
Constructors::argument(const Term& term, const Definitions& terms, std::string_view key) const {
    const auto names = constructor_parameters(target(term));
    const auto formal = std::ranges::find(names, key);
    if (formal == names.end())
        return find_option(term, key);
    return argument(term, terms, static_cast<std::size_t>(formal - names.begin()), key);
}

} // namespace proofline::semantics
