#include "proofline/transformation/rotary_pattern.hpp"
#include "proofline/semantics/call_arguments.hpp"
#include "proofline/semantics/literals.hpp"
#include "proofline/semantics/selection.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <unordered_map>

namespace proofline::transformation::tensor_ir {
namespace {
using semantics::Definitions;
using semantics::Term;

struct Vertex {
    std::size_t position{}, uses{};
};

using Vertices = std::unordered_map<Id, Vertex>;
using Ports = std::array<Id, 4>;

// Each output is a signed sum of two products. Index products independently
// of the ordering of the operands and of the two terms in an addition.
struct Component {
    Id root;
    std::array<Id, 2> products;
    Ports factors;
};

Ports
key(Id a, Id b, Id c, Id d) {
    if (b < a)
        std::swap(a, b);
    if (d < c)
        std::swap(c, d);
    if (std::pair{a, b} > std::pair{c, d})
        return {c, d, a, b};
    return {a, b, c, d};
}

std::optional<Component>
component(const Term& root, const Definitions& terms) {
    if (root.op != "add" && root.op != "sub")
        return {};
    const auto sum = semantics::binary_operands(terms, root);
    if (!sum)
        return {};
    Component part{root.id, *sum, {}};
    for (std::size_t p = 0; p < 2; ++p) {
        const auto term = terms.find(part.products[p]);
        if (term == terms.end() || term->second->op != "mul")
            return {};
        const auto mul = semantics::binary_operands(terms, *term->second);
        if (!mul)
            return {};
        for (std::size_t j = 0; j < 2; ++j) {
            const Id factor = (*mul)[j];
            const auto it = terms.find(factor);
            // A rotation consumes four tensor addresses and their strides.
            // Literals and host scalars have no such port; a rank-zero
            // tensor still supplies an address and can broadcast normally.
            if (it == terms.end()
                || it->second->op == "constant"
                || !semantics::is_tensor_operand(*it->second))
                return {};
            part.factors[2 * p + j] = factor;
        }
    }
    return part;
}

// The two complex factors commute. Choose the full pair as the iteration
// domain: the other pair may broadcast across batch and head axes.
std::optional<Ports>
ports(const Component& real, const Component& imag, const Definitions& terms) {
    const auto& d = real.factors;
    const auto& i = imag.factors;
    const auto& shape = terms.at(real.root)->type.shape;
    const auto full = [&](Id id) { return shape && shape == terms.at(id)->type.shape; };
    for (std::size_t b : {2u, 3u}) {
        if (key(d[0], d[5 - b], d[b], d[1]) != key(i[0], i[1], i[2], i[3]))
            continue;
        if (full(d[0]) + full(d[b]) < full(d[1]) + full(d[5 - b]))
            return Ports{d[1], d[5 - b], d[0], d[b]};
        return Ports{d[0], d[b], d[1], d[5 - b]};
    }
    return {};
}

void
match(
    const Component& real,
    const Component& imag,
    const Definitions& terms,
    const Vertices& vertices,
    std::vector<RotaryPattern>& result
) {
    const auto inputs = ports(real, imag, terms);
    if (!inputs)
        return;
    RotaryPattern rotation{*inputs, {real.root, imag.root}, {}};
    for (const Component* part : {&real, &imag}) {
        rotation.members
            .insert(rotation.members.end(), part->products.begin(), part->products.end());
        rotation.members.push_back(part->root);
    }
    std::ranges::sort(rotation.members, {}, [&](Id id) { return vertices.at(id).position; });
    result.push_back(std::move(rotation));
}
} // namespace

std::vector<RotaryPattern>
rotary_patterns(const Function& function, const Definitions& terms) {
    std::vector<RotaryPattern> result;
    for (const Block& block : function.compute_blocks()) {
        if (std::ranges::none_of(block.instructions, [](const auto& instruction) {
                return instruction.term.op == "sub";
            }))
            continue;
        Vertices vertices;
        for (std::size_t i = 0; i < block.instructions.size(); ++i) {
            const Term& term = block.instructions[i].term;
            if (term.op == "mul" || term.op == "add" || term.op == "sub")
                vertices.emplace(term.id, Vertex{i});
            for (Id input : term.inputs)
                if (const auto it = vertices.find(input); it != vertices.end())
                    ++it->second.uses;
        }
        for (Id output : block.outputs)
            if (const auto it = vertices.find(output); it != vertices.end())
                ++it->second.uses;
        // Independent rotations can be interleaved. Probe the two possible
        // cross pairings in the current pure island, not the previous line.
        std::map<Ports, Component> real, imag;
        std::size_t begin{};
        for (std::size_t i = 0; i < block.instructions.size(); ++i) {
            const Term& term = block.instructions[i].term;
            if (term.effect != semantics::Effect::Pure || !term.dependencies.empty()) {
                real.clear();
                imag.clear();
                begin = i + 1;
                continue;
            }
            if (term.op != "sub" && term.op != "add")
                continue;
            const auto part = component(term, terms);
            // Both products are internal to this cut. An additional
            // observer would require materializing another output.
            if (!part || std::ranges::any_of(part->products, [&](Id id) {
                    const auto it = vertices.find(id);
                    return it == vertices.end()
                           || it->second.position < begin
                           || it->second.uses != 1;
                }))
                continue;
            const bool diagonal = term.op == "sub";
            auto& opposite = diagonal ? imag : real;
            const auto& [a, b, c, d] = part->factors;
            const auto first = key(a, c, b, d), second = key(a, d, b, c);
            for (const auto& cross : {first, second}) {
                if (const auto it = opposite.find(cross); it != opposite.end())
                    match(
                        diagonal ? *part : it->second,
                        diagonal ? it->second : *part,
                        terms,
                        vertices,
                        result
                    );
                if (first == second)
                    break;
            }
            (diagonal ? real : imag).insert_or_assign(key(a, b, c, d), *part);
        }
    }
    return result;
}

namespace {
namespace select = semantics::selection;
using Pair = std::array<Id, 2>;
using Body = semantics::Function;

const Body*
callee(const semantics::Program& program, const Term& call) {
    if (call.op != "call" && call.op != "call_method")
        return nullptr;
    const auto it = std::ranges::find(program.functions, call.target, &Body::symbol);
    if (it == program.functions.end()
        || it->outputs.size() != 1
        || it->attributes.contains("decorated")
        || it->attributes.contains("async"))
        return nullptr;
    return &*it;
}

const Term*
input(const Body& body, const Term* term, std::size_t n = 0) {
    return term && n < term->inputs.size() ? select::find(body, term->inputs[n]) : nullptr;
}

const Term*
actual(const Body& caller, const Term& call, const Body& body, const Term* argument) {
    if (!argument || argument->op != "argument")
        return nullptr;
    const auto name = semantics::option(*argument, "name");
    const auto names = semantics::parameters(body);
    const auto it = std::ranges::find(names, name);
    if (it == names.end())
        return nullptr;
    const auto index = semantics::argument_slot(call, it - names.begin(), name);
    return index ? input(caller, &call, *index) : nullptr;
}

const Term*
uncast(const Body& body, const Term* term) {
    while (term
           && (term->op == "float"
               || term->op == "half"
               || term->op == "type_as"
               || term->op == "contiguous"
               || term->op == "to"))
        term = input(body, term);
    return term;
}

std::optional<int>
axis(const Body& body, const Term& term, std::string_view key = "dim") {
    const auto slot = semantics::option_slot(term, key);
    return slot ? select::integer(body, input(body, &term, *slot)) : std::nullopt;
}

bool
last_axis(const Body& body, const Term& term, const Term& tensor) {
    const auto dim = axis(body, term);
    return dim == -1
           || (dim && tensor.type.shape && *dim + 1 == static_cast<int>(tensor.type.shape->size()));
}

// Trace the two channels back to a single value without following a
// reduction, sequence permutation or arbitrary data-producing helper.
const Term*
channels(const Body& body, const Term& real, const Term& imag) {
    if (real.op != "getitem" || imag.op != "getitem")
        return nullptr;
    const Term* pair = input(body, &real);
    if (!pair || pair != input(body, &imag))
        return nullptr;
    if (select::integer(body, input(body, &real, 1)) == 0
        && select::integer(body, input(body, &imag, 1)) == 1) {
        const Term* source = input(body, pair);
        if (!source || !last_axis(body, *pair, *source))
            return nullptr;
        if (pair->op == "chunk")
            return uncast(body, source);
        if (pair->op == "unbind" && (source->op == "reshape" || source->op == "view"))
            return uncast(body, input(body, source));
        return nullptr;
    }

    // Alternate columns (..., ::2) and (..., 1::2) carry the same pair.
    const auto strided = [&](const Term& term, int start) {
        const auto axes = select::indices(body, term);
        if (axes.size() < 2)
            return false;
        for (const Id id : axes.first(axes.size() - 1))
            if (!select::full_axis(select::definition(body, id)))
                return false;
        const Term& slice = select::definition(body, axes.back());
        const Term* lower = select::bound(body, slice, "lower");
        return (!lower ? start == 0 : select::integer(body, lower) == start)
               && !select::bound(body, slice, "upper")
               && select::integer(body, select::bound(body, slice, "step")) == 2;
    };
    return strided(real, 0) && strided(imag, 1) ? uncast(body, pair) : nullptr;
}

// A phase can be reshaped by a separate broadcast helper. Follow the
// returned value to its actual input; shape-only operands do not read data.
bool
phase(const semantics::Program& program, const Body& body, const Term* term) {
    while ((term = uncast(body, term))) {
        if (term->op == "argument" || term->op == "member" || term->op == "parameter")
            return true;
        if (term->op == "view"
            || term->op == "reshape"
            || term->op == "unsqueeze"
            || term->op == "cos"
            || term->op == "sin") {
            term = input(body, term);
            continue;
        }
        const auto* helper = callee(program, *term);
        if (!helper)
            return false;
        const Term* result = select::find(*helper, helper->outputs.front());
        if (!result || (result->op != "view" && result->op != "reshape"))
            return false;
        term = actual(body, *term, *helper, input(*helper, result));
    }
    return false;
}

const Term*
rotation_input(
    const semantics::Program& program,
    const Body& body,
    const Definitions& terms,
    const Term* result
) {
    const Term* merged = uncast(body, result);
    if (!merged)
        return nullptr;
    if (merged->op == "flatten") {
        const auto start = axis(body, *merged, "start_dim");
        if (!start || (*start != -2 && *start < 2))
            return nullptr;
    } else if (
        merged->op != "reshape"
        && merged->op != "view"
        && merged->op != "reshape_as"
        && merged->op != "view_as"
    )
        return nullptr;
    const Term* stack = input(body, merged);
    const Term* pair = input(body, stack);
    if (!stack
        || (stack->op != "stack" && stack->op != "cat")
        || !last_axis(body, *stack, *stack)
        || !pair
        || (pair->op != "tuple" && pair->op != "list")
        || pair->inputs.size() != 2)
        return nullptr;
    const Term *re = input(body, pair), *im = input(body, pair, 1);
    if (!re || !im || re->op != "sub" || im->op != "add")
        return nullptr;
    const auto real = component(*re, terms), imag = component(*im, terms);
    if (!real || !imag)
        return nullptr;
    const auto factors = ports(*real, *imag, terms);
    if (!factors)
        return nullptr;
    for (std::size_t i : {0u, 2u}) {
        const Term* data = channels(body, *terms.at((*factors)[i]), *terms.at((*factors)[i + 1]));
        if (data
            && phase(program, body, terms.at((*factors)[2 - i]))
            && phase(program, body, terms.at((*factors)[3 - i])))
            return data;
    }
    return nullptr;
}
} // namespace

std::optional<std::array<Id, 2>>
paired_projection_inputs(const semantics::Program& program, const Body& fn, Id query, Id key) {
    const Body* body = &fn;
    const Term* call{};
    const Term* q = select::find(fn, query);
    const Term* k = select::find(fn, key);
    if (!q || !k)
        return {};
    if (q->op == "getitem" && k->op == "getitem" && input(fn, q) == input(fn, k)) {
        const Term* pair = input(fn, q);
        const auto left = select::integer(fn, input(fn, q, 1));
        const auto right = select::integer(fn, input(fn, k, 1));
        if (!pair || !left || !right || *left < 0 || *right < 0)
            return {};
        if (const auto* helper = callee(program, *pair)) {
            // A returned argument alone says nothing about writes through
            // aliases in the body. Preserve the helper as a stateful call.
            if (std::ranges::any_of(helper->terms, [](const Term& term) {
                    return !term.writes.empty()
                           || term.effect == semantics::Effect::Write
                           || term.effect == semantics::Effect::Random;
                }))
                return {};
            call = pair;
            body = helper;
            pair = select::find(*body, body->outputs.front());
        }
        if (!pair || (pair->op != "tuple" && pair->op != "list"))
            return {};
        q = input(*body, pair, *left);
        k = input(*body, pair, *right);
    }
    Definitions terms;
    terms.reserve(body->terms.size());
    for (const auto& term : body->terms)
        terms.emplace(term.id, &term);
    const auto projected = [&](const Term* result) -> const Term* {
        const Term* data = rotation_input(program, *body, terms, result);
        if (!data) {
            data = uncast(*body, result);
            if (!data
                || (data->op != "argument"
                    && (call || (data->op != "view" && data->op != "reshape"))))
                return nullptr;
        }
        return call ? actual(fn, *call, *body, data) : data;
    };
    const Term *x = projected(q), *y = projected(k);
    if (!x || !y)
        return {};
    return Pair{x->id, y->id};
}
} // namespace proofline::transformation::tensor_ir
