#include "frozen_internal.hpp"
#include "machine_extent.hpp"
#include "proofline/semantics/operators.hpp"
#include "proofline/semantics/placement.hpp"
#include "structural_gain.hpp"

#include "proofline/semantics/literals.hpp"
#include "proofline/transformation/projections.hpp"

#include <algorithm>
#include <array>
#include <unordered_map>

namespace proofline::transformation::deploy::weights_detail {
namespace {
using semantics::Effect;
using semantics::Function;
using semantics::Term;

using semantics::option;

// A slice of a packed projection has gaps between rows. Subdividing just
// the channel axis is a legal view even with those gaps. Flattening across
// the row boundary requires a real contiguous result.
bool
split_features(const Body& graph, const Term& view, Id input) {
    if (view.inputs.size() < 3)
        return false;
    const auto& first = graph.at(view.inputs[1]);
    if (first.op != "getitem" || first.inputs.empty())
        return false;
    const auto& shape = graph.at(first.inputs.front());
    if ((shape.op != "shape" && shape.op != "size")
        || shape.inputs.size() != 1
        || shape.inputs.front() != input)
        return false;
    const auto& source = graph.at(input).type.shape;
    const auto rank = first.attributes.contains("arity") ? machine::extent(option(first, "arity"))
                      : source                           ? source->size()
                                                         : 0;
    if (rank < 2 || view.inputs.size() <= rank)
        return false;
    for (std::size_t i = 0; i + 1 < rank; ++i) {
        const Term& axis = graph.at(view.inputs[i + 1]);
        if (axis.op != "getitem"
            || axis.inputs.empty()
            || axis.inputs.front() != shape.id
            || option(axis, "index") != std::to_string(i))
            return false;
    }
    return true;
}

// Track only observations of the split's storage. A returned alias from a
// private helper continues at its call; an alias returned by the owning
// forward is observable and receives independent, contiguous storage.
enum class Exposure { Local, Returned, Observed };

class Storage {
public:
    explicit Storage(Bodies& bodies)
        : bodies_(bodies) {}

    Exposure
    trace(const Function& function, Id id, Id root) {
        const Body& edges = bodies_.get(function);
        const Term& term = edges.at(id);
        const auto [it, fresh] = memo_.try_emplace(&term, Exposure::Observed);
        if (!fresh)
            return it->second;
        auto& summary = it->second;
        // Spec and observed graphs expose outputs by ID without inserting
        // a Python return instruction. Their public storage still escapes.
        auto exposure =
            std::ranges::contains(function.outputs, id) ? Exposure::Returned : Exposure::Local;
        for (const Term* user : edges.uses(id)) {
            exposure = std::max(exposure, use(function, edges, term, *user, root));
            if (exposure == Exposure::Observed)
                break;
        }
        return summary = exposure;
    }

private:
    Bodies& bodies_;
    std::unordered_map<const Term*, Exposure> memo_;

    Exposure
    use(const Function& function, const Body& edges, const Term& term, const Term& user, Id root) {
        if (user.op == "return")
            return Exposure::Returned;
        if (user.op == "call") {
            const auto* callee = edges.analysis.function(user.target);
            if (!callee
                || user.attributes.contains("keywords")
                || !callee->owner.empty()
                || callee->attributes.contains("decorated"))
                return Exposure::Observed;
            const Function& helper = *callee;
            Exposure result = Exposure::Local;
            for (std::size_t i = 0; i < user.inputs.size(); ++i) {
                if (user.inputs[i] != term.id)
                    continue;
                if (i >= helper.parameters.size()
                    || i >= helper.terms.size()
                    || helper.terms[i].op != "argument")
                    return Exposure::Observed;
                const Id argument = helper.terms[i].id;
                result = std::max(result, trace(helper, argument, argument));
            }
            return result == Exposure::Returned ? trace(function, user.id, root) : result;
        }
        if (user.op == "opaque" && option(user, "metadata." + std::to_string(term.id)) == "true")
            return Exposure::Local;
        if (user.effect != Effect::Pure && user.op != "scaled_dot_product_attention")
            return Exposure::Observed;
        if (!user.writes.empty())
            return Exposure::Observed;
        // A shape query tolerates row gaps. A stride observation or an
        // explicitly addressed view can see the neighboring projection.
        if (user.op == "stride"
            || user.op == "is_contiguous"
            || user.op == "as_strided"
            || user.op == "view_as"
            || user.op == "view_as_complex")
            return Exposure::Observed;
        if (user.op == "view"
            && !user.attributes.contains("name")
            && !split_features(edges, user, root))
            return Exposure::Observed;
        if (user.op == "tuple" || user.op == "list") {
            // A tuple destructuring uses one getitem per slot. Observing
            // one result should not force copies of all its siblings.
            auto result = std::ranges::contains(function.outputs, user.id) ? Exposure::Returned
                                                                           : Exposure::Local;
            for (const Term* next : edges.uses(user.id)) {
                if (next->op != "getitem" || !next->attributes.contains("index"))
                    return trace(function, user.id, root);
                const auto index = option(*next, "index");
                std::size_t position{};
                const auto end = index.data() + index.size();
                const auto [p, ec] = std::from_chars(index.data(), end, position);
                if (ec != std::errc{} || p != end || position >= user.inputs.size())
                    return trace(function, user.id, root);
                if (user.inputs[position] == term.id)
                    result = std::max(result, trace(function, next->id, root));
            }
            return result;
        }
        if (user.op == "phi" || user.alias == term.id)
            return trace(function, user.id, root);
        return Exposure::Local;
    }
};

// Standalone packs and packed kernel preludes use the same physical
// quote. The only extra storage here is the subset of escaping slices.
void
cost(
    const Body& body,
    frozen::Plan& plan,
    const Term& input,
    std::span<const ProjectionUse> calls,
    const std::vector<std::size_t>& copies,
    bool concatenated
) {
    const Analysis& analysis = body.analysis;
    const machine::Target& target =
        analysis.target ? *analysis.target : machine::nominal(analysis.settings.dtype);
    const bool bias = std::ranges::any_of(calls, [](const ProjectionUse& use) {
        return use.ports.bias.has_value();
    });
    const auto estimate = [&](const Actuals& actuals) -> std::optional<Estimate> {
        const auto activation = matrix(input, actuals);
        if (!activation)
            return {};
        const auto [m, k] = *activation;
        std::vector<std::size_t> widths;
        widths.reserve(calls.size());
        for (const auto& use : calls) {
            const auto y = matrix(*use.term, actuals);
            if (!y || y->rows != m)
                return {};
            widths.push_back(y->cols);
        }
        const auto quote =
            machine::price_projections(target, m, k, widths, bias, copies, concatenated);
        if (!quote)
            return {};
        return Estimate{quote->baseline, quote->packed};
    };
    if (const auto sample = per_invocation(analysis, body.function.symbol, plan, estimate)) {
        plan.original = sample->baseline;
        plan.cost = sample->cached;
    }
}

// A channel-wise cat already asks for the packed representation. Preserve
// the matrix directly instead of splitting it into views and copying back.
const Term*
concatenation(const Body& graph, std::span<const ProjectionUse> calls, frozen::Pack& pack) {
    const auto& users = graph.uses(calls.front().term->id);
    if (users.size() != 1)
        return nullptr;
    const Term& aggregate = *users.front();
    if (std::ranges::contains(graph.function.outputs, aggregate.id)
        || (aggregate.op != "tuple" && aggregate.op != "list")
        || aggregate.inputs.size() != calls.size())
        return nullptr;
    for (std::size_t i = 0; i < calls.size(); ++i)
        if (aggregate.inputs[i] != calls[i].term->id
            || std::ranges::contains(graph.function.outputs, aggregate.inputs[i])
            || graph.uses(aggregate.inputs[i]).size() != 1)
            return nullptr;
    const auto& uses = graph.uses(aggregate.id);
    if (uses.size() != 1)
        return nullptr;
    const Term& cat = *uses.front();
    std::array<Id, 2> args;
    if (cat.op != "cat"
        || cat.effect != Effect::Pure
        || !semantics::bind_operands(cat, args)
        || args[0] != aggregate.id)
        return nullptr;
    const auto dim = semantics::number(graph.terms, cat, args[1], "dim");
    if (dim == -1)
        return &cat;
    const auto& shape = graph.at(calls.front().ports.input).type.shape;
    if (!shape || shape->empty() || dim != static_cast<double>(shape->size() - 1))
        return nullptr;
    pack.rank = shape->size();
    return &cat;
}

void
offer(
    Storage& storage,
    const Body& graph,
    std::span<const ProjectionUse> calls,
    frozen::Plans& out
) {
    if (!rewrites::pack(calls.size(), graph.analysis.policy).apply)
        return;
    const Id root = calls.front().ports.input;
    frozen::Pack pack;
    const Term* cat = concatenation(graph, calls, pack);
    pack.joined = cat != nullptr;
    frozen::Plan plan;
    plan.symbol = graph.function.symbol;
    plan.rule = "pack_projections";
    plan.root = cat ? cat->id : calls.front().term->id;
    plan.inputs.push_back(root);
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Term& term = *calls[i].term;
        plan.origins.push_back(term.id);
        plan.operations.push_back("linear");
        const auto& ports = calls[i].ports;
        pack.branches.push_back(ports);
        plan.state.push_back(graph.computation.state(ports.weight)->member);
        if (ports.bias)
            plan.state.push_back(graph.computation.state(*ports.bias)->member);
        plan.channels.push_back(
            term.type.shape && !term.type.shape->empty() ? term.type.shape->back() : std::string{}
        );
        if (!cat && storage.trace(graph.function, term.id, root) != Exposure::Local)
            pack.copies.push_back(i);
    }
    if (cat) {
        plan.origins.push_back(cat->id);
        plan.operations.push_back("cat");
    }
    plan.implementation = cat                   ? "packed_result"
                          : pack.copies.empty() ? "split_views"
                                                : "split_materialized";
    plan.reason =
        std::to_string(calls.size())
        + " shared-input projections; "
        + (cat ? "consume the packed channel axis directly"
               : std::to_string(pack.copies.size()) + " independently materialized outputs");
    cost(graph, plan, graph.at(root), calls, pack.copies, pack.joined);
    plan.gain = machine::structural_gain(
        calls.size() + pack.joined,
        1 + pack.copies.size(),
        plan.original,
        plan.cost
    );
    plan.recipe = std::move(pack);
    out.push_back(std::move(plan));
}

} // namespace

void
pack(const Analysis& ctx, Bodies& bodies, frozen::Plans& out) {
    Storage storage(bodies);
    for (const Function& original : ctx.program.functions) {
        if (original.symbol.ends_with(".__init__") || !ctx.reachable(original.symbol))
            continue;
        const Body& graph = bodies.get(original);

        // The SSA input fixes every leading dimension, including symbolic
        // ones. Only storage placement and intervening effects can split it.
        struct Panel {
            Id input;
            std::uint64_t epoch;
            std::string_view dtype, device;
            auto operator<=>(const Panel&) const = default;
        };

        ProjectionGroups<ProjectionUse, Panel> groups;
        std::uint64_t epoch = 0;
        Id scope = -1;
        for (const Term& term : graph.function.terms) {
            // Sibling arms never execute together. A resumed parent is a
            // new island, even if the child ended with a pure operation.
            if (scope != term.block) {
                ++epoch;
                scope = term.block;
            }
            const auto ports = semantics::state_projection(term, graph.computation, graph.terms);
            if (ports) {
                const auto& type = graph.computation.state(ports->weight)->type;
                const auto& input = graph.at(ports->input).type;
                const auto device = semantics::common_device(input.device, type.device);
                if (device)
                    groups.append(
                        {ports->input,
                         epoch,
                         semantics::element_name(type.dtype.empty() ? input.dtype : type.dtype),
                         *device},
                        {&term, *ports}
                    );
            } else if (
                !term.writes.empty()
                || !term.dependencies.empty()
                || (term.effect != Effect::Pure && !graph.computation.state(term.id))
            )
                ++epoch;
        }
        for (const auto& calls : groups.groups())
            offer(storage, graph, calls, out);
    }
}

} // namespace proofline::transformation::deploy::weights_detail
