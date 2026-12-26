#include "application/source_physical.hpp"
#include "application/source_exchange.hpp"

#include <pybind11/stl.h>

namespace proofline::bindings::source {
using namespace pybind11::literals;
namespace fusion = transformation::graph_fusion;
namespace deploy = transformation::deploy;
namespace decoding = deploy::decoding;
namespace tail = deploy::tail;
namespace strips = deploy::strips;
namespace products = transformation::products;

namespace {

std::string_view
topology(fusion::Topology value) {
    switch (value) {
    case fusion::Topology::Fusion:
        return "fusion";
    case fusion::Topology::Fanout:
        return "fanout";
    case fusion::Topology::Tile:
        return "tile";
    case fusion::Topology::Pipeline:
        return "pipeline";
    }
    throw std::invalid_argument("Unknown cut topology");
}

std::string_view
form(tail::RowForm value) {
    switch (value) {
    case tail::RowForm::Slice:
        return "slice";
    case tail::RowForm::Select:
        return "select";
    case tail::RowForm::Narrow:
        return "narrow";
    case tail::RowForm::Gather:
        return "gather";
    }
    throw std::invalid_argument("Unknown row selection");
}

std::string_view
fallback(products::Rule value) {
    switch (value) {
    case products::Rule::Original:
        return "original";
    case products::Rule::Alternate:
        return "alternate";
    case products::Rule::Improve:
        return "improve";
    case products::Rule::Work:
        return "work";
    case products::Rule::Other:
        return "other";
    }
    throw std::invalid_argument("Unknown product selection");
}

py::dict
selection(const products::Predicate& value) {
    py::list overrides;
    for (const auto& [axes, alternate] : value.overrides)
        overrides.append(record("axes"_a = axes, "alternate"_a = alternate));
    return record(
        "kind"_a = "predicate",
        "fallback"_a = fallback(value.fallback),
        "overrides"_a = overrides
    );
}

py::dict
selection(const products::Linked& value) {
    py::list groups;
    for (const products::Schedule& group : value.groups)
        groups.append(record("steps"_a = group.steps, "shapes"_a = group.shapes));
    return record("kind"_a = "linked", "groups"_a = groups);
}

py::dict
selection(products::Adaptive) {
    return record("kind"_a = "adaptive");
}

py::dict
selection(const products::Fixed& value) {
    return record("kind"_a = "fixed", "steps"_a = value.steps);
}

py::dict
action(const tail::Forward& step) {
    return record(
        "op"_a = "forward",
        "call"_a = step.call,
        "target"_a = step.target,
        "loop"_a = step.loop
    );
}

py::dict
action(const tail::Residual& step) {
    return record(
        "op"_a = "residual",
        "consumer"_a = step.consumer,
        "operand"_a = step.operand,
        "rank"_a = step.rank
    );
}

py::dict
action(const tail::Query& step) {
    return record("op"_a = "query", "call"_a = step.call, "rank"_a = step.rank);
}

py::dict
action(const tail::Resize& step) {
    return record(
        "op"_a = "resize",
        "reshape"_a = step.reshape,
        "operand"_a = step.operand,
        "component"_a = step.component
    );
}

py::dict
action(const tail::Crop& step) {
    return record(
        "op"_a = "crop",
        "join"_a = step.join,
        "other"_a = step.other,
        "rank"_a = step.rank
    );
}

py::dict
frontier(const tail::Frontier& edge) {
    py::list predicates;
    for (const tail::Predicate& condition : edge.predicates)
        predicates.append(record(
            "value"_a = condition.value,
            "literal"_a = condition.literal,
            "inverted"_a = condition.inverted
        ));
    return record(
        "producer"_a = edge.producer,
        "input_rank"_a = edge.input_rank,
        "predicates"_a = predicates
    );
}

py::dict
lane(const decoding::Lane& value) {
    return record(
        "raw"_a = value.raw,
        "user"_a = value.user,
        "projection"_a = value.projection,
        "operand"_a = value.operand
    );
}

} // namespace

std::string_view
placement_status(deploy::PlacementResult::State state) {
    using State = deploy::PlacementResult::State;
    switch (state) {
    case State::Disabled:
        return "disabled";
    case State::Unplaced:
        return "unplaced";
    case State::Offered:
        return "offered";
    case State::Library:
        return "library";
    case State::Installed:
        return "installed";
    }
    throw std::invalid_argument("Unknown source placement");
}

py::list
placements(const std::vector<deploy::PlacementResult>& items) {
    py::list rows;
    for (const deploy::PlacementResult& result : items)
        rows.append(record(
            "choice_id"_a = result.choice_id,
            "status"_a = placement_status(result.state),
            "reason"_a = result.reason
        ));
    return rows;
}

py::dict
computations(const semantics::Computation& graph) {
    py::list calls, steps, states;
    for (const auto& [id, call] : graph.calls) {
        py::list containers;
        for (const semantics::Container& group : call.containers)
            containers.append(record(
                "member"_a = group.member,
                "receiver"_a = group.receiver,
                "implementation"_a = group.implementation,
                "size"_a = group.size,
                "begin"_a = group.begin,
                "end"_a = group.end
            ));
        calls.append(record(
            "origin"_a = id,
            "member"_a = call.member,
            "receiver"_a = call.receiver,
            "target"_a = call.target,
            "effect"_a = spelling(call.effect),
            "inputs"_a = call.inputs,
            "steps"_a = call.steps,
            "containers"_a = containers
        ));
    }
    for (const auto& [id, op] : graph.steps) {
        py::dict step = record(
            "id"_a = id,
            "origin"_a = op.origin,
            "ordinal"_a = op.ordinal,
            "op"_a = op.op,
            "member"_a = op.member,
            "receiver"_a = op.receiver,
            "target"_a = op.target,
            "inputs"_a = op.inputs,
            "type"_a = value_type(op.type),
            "effect"_a = spelling(op.effect),
            "attributes"_a = op.attributes,
            "observations"_a = op.observations
        );
        if (!op.wrappers.empty()) {
            py::list wrappers;
            for (const semantics::Wrapper& wrapper : op.wrappers)
                wrappers.append(record(
                    "member"_a = wrapper.member,
                    "receiver"_a = wrapper.receiver,
                    "target"_a = wrapper.target,
                    "forward"_a = wrapper.forward
                ));
            step["wrappers"] = std::move(wrappers);
        }
        steps.append(std::move(step));
    }
    for (const auto& [id, state] : graph.states)
        states.append(record(
            "id"_a = id,
            "origin"_a = state.origin,
            "member"_a = state.member,
            "receiver"_a = state.receiver,
            "role"_a = state.role,
            "kind"_a = state.kind == semantics::StateKind::Buffer ? "buffer" : "parameter",
            "implicit"_a = state.implicit,
            "absent"_a = state.absent,
            "type"_a = value_type(state.type)
        ));
    return record("calls"_a = calls, "steps"_a = steps, "states"_a = states);
}

py::list
standard_patterns(const std::vector<transformation::tensor_ir::StandardPattern>& patterns) {
    py::list rows;
    for (const auto& pattern : patterns) {
        py::dict row = record(
            "op"_a = pattern.op,
            "root"_a = pattern.root,
            "inputs"_a = pattern.inputs,
            "members"_a = pattern.members,
            "epsilon"_a = pattern.epsilon,
            "scale"_a = pattern.scale,
            "numeric_epsilon"_a = pattern.numeric_epsilon,
            "absorbed_calls"_a = pattern.absorbed_calls,
            "modules"_a = pattern.modules,
            "fp32_only"_a = pattern.fp32_only,
            "trailing_axes"_a = pattern.trailing_axes,
            "rank"_a = pattern.rank,
            "key_rank"_a = pattern.key_rank,
            "gradient_sensitive"_a = pattern.gradient_sensitive
        );
        if (pattern.inherited_epsilon) {
            const auto& inherited = *pattern.inherited_epsilon;
            row["inherited_epsilon"] = record("call"_a = inherited.call, "name"_a = inherited.name);
        }
        rows.append(std::move(row));
    }
    return rows;
}

py::list
gpu_choices(const std::vector<fusion::Choice>& plans) {
    py::list choices;
    for (const auto& plan : plans) {
        py::list alternatives;
        for (const auto& variant : plan.alternatives) {
            py::list launches;
            for (const auto& op : variant.launches) {
                launches.append(record(
                    "root"_a = op.root,
                    "dtype"_a = op.kernel.effective_dtype(plan.dtype),
                    "implementation"_a =
                        op.kernel.implementation == fusion::Implementation::Generated ? "generated"
                                                                                      : "library",
                    "prepared_weight"_a = op.kernel.prepared_weight,
                    "members"_a = op.kernel.members,
                    "inputs"_a = op.kernel.inputs,
                    "epsilon"_a = op.kernel.live_epsilon,
                    "metadata"_a = op.kernel.metadata,
                    "tile_prelude"_a = op.prelude.has_value()
                ));
            }
            py::dict row = record(
                "name"_a = name(variant.strategy),
                "launches"_a = launches,
                "library_call"_a = variant.library_call,
                "library"_a = variant.library,
                "library_prefix"_a = variant.library_prefix
            );
            if (variant.pack) {
                const fusion::ProjectionPack& pack = *variant.pack;
                row["pack"] = record(
                    "input"_a = pack.input,
                    "projections"_a = pack.projections,
                    "bias"_a = pack.bias
                );
            }
            if (variant.port_issue) {
                row["port_issue"] = variant.port_issue->reason();
                row["operand"] = variant.port_issue->operand;
            }
            if (variant.cost)
                row["cost"] = cost(*variant.cost);
            alternatives.append(std::move(row));
        }
        py::dict row = record(
            "id"_a = plan.id,
            "dtype"_a = plan.dtype,
            "topology"_a = topology(plan.topology),
            "outputs"_a = plan.outputs,
            "root"_a = plan.root,
            "members"_a = plan.members,
            "alternatives"_a = alternatives
        );
        if (plan.pattern)
            row["pattern"] = plan.pattern->op;
        if (plan.original)
            row["original"] = cost(*plan.original);
        if (plan.decision)
            row["decision"] = decision(*plan.decision);
        choices.append(std::move(row));
    }
    return choices;
}

py::list
product_plans(const products::Plans& plans) {
    py::list rows;
    for (const products::Plan& plan : plans) {
        const products::Tree& tree = plan.tree;
        const products::Quote& quote = plan.quote;
        const char* op = plan.form == semantics::MatrixForm::Mm    ? "mm"
                         : plan.form == semantics::MatrixForm::Bmm ? "bmm"
                                                                   : "matmul";
        py::dict row = record(
            "symbol"_a = plan.symbol,
            "site"_a = plan.site,
            "root"_a = tree.members.front(),
            "members"_a = tree.members,
            "inputs"_a = tree.inputs,
            "original_steps"_a = tree.original,
            "op"_a = op,
            "rank_two"_a = plan.rank_two,
            "absorbed_calls"_a = plan.absorbed_calls,
            "selection"_a =
                std::visit([](const auto& value) { return selection(value); }, plan.selection),
            "gain"_a = quote.gain,
            "requested"_a = quote.requested,
            "saving_us"_a = quote.saving_us
        );
        if (const auto order = tree.rotation()) {
            row["inner"] = order->inner;
            row["left"] = order->left;
        }
        if (quote.original)
            row["original"] = cost(*quote.original);
        if (quote.cost)
            row["cost"] = cost(*quote.cost);
        rows.append(std::move(row));
    }
    return rows;
}

py::list
weight_choices(const deploy::frozen::Plans& plans) {
    py::list rows;
    for (const deploy::frozen::Plan& plan : plans) {
        py::dict row = record(
            "symbol"_a = plan.symbol,
            "rule"_a = plan.rule,
            "root"_a = plan.root,
            "inputs"_a = plan.inputs,
            "origins"_a = plan.origins,
            "implementation"_a = plan.implementation,
            "operations"_a = plan.operations,
            "channels"_a = plan.channels,
            "state"_a = plan.state,
            "reason"_a = plan.reason,
            "gain"_a = plan.gain
        );
        if (plan.original)
            row["original"] = cost(*plan.original);
        if (plan.cost)
            row["cost"] = cost(*plan.cost);
        rows.append(std::move(row));
    }
    return rows;
}

py::list
row_choices(const tail::Plans& plans) {
    py::list rows;
    for (const tail::Demand& demand : plans.demands) {
        const tail::RowRange& range = demand.rows.range;
        py::dict domain = record(
            "form"_a = form(demand.rows.form),
            "source"_a = range.source,
            "start"_a = range.start,
            "stop"_a = range.stop,
            "step"_a = range.step,
            "count"_a = range.count,
            "parameter"_a = range.parameter,
            "axis"_a = demand.rows.axis,
            "rank"_a = demand.rows.rank
        );
        py::dict propagation;
        for (const auto& [symbol, flow] : demand.propagation) {
            py::list actions;
            for (const tail::Action& step : flow.actions)
                actions.append(std::visit([](const auto& value) { return action(value); }, step));
            propagation[py::str(symbol)] = std::move(actions);
        }
        py::dict row = record(
            "kind"_a = "demand",
            "symbol"_a = demand.symbol,
            "root"_a = demand.item,
            "rows"_a = domain,
            "origins"_a = demand.origins,
            "propagation"_a = propagation
        );
        if (demand.pushdown)
            row["pushdown"] = frontier(*demand.pushdown);
        if (demand.attention)
            row["attention"] = frontier(*demand.attention);
        if (demand.costs) {
            const tail::RowCosts& prices = *demand.costs;
            row["original"] = cost(prices.original);
            if (prices.pushdown)
                row["pushdown_cost"] = cost(*prices.pushdown);
            if (prices.attention)
                row["attention_cost"] = cost(*prices.attention);
        }
        rows.append(std::move(row));
    }
    for (const tail::Stream& stream : plans.streams) {
        py::list options;
        for (const auto& option : stream.alternatives)
            options.append(record("rows"_a = option.rows, "cost"_a = cost(option.cost)));
        rows.append(record(
            "kind"_a = "stream",
            "symbol"_a = stream.symbol,
            "root"_a = stream.output,
            "origins"_a = stream.origins,
            "ranks"_a = std::vector<std::size_t>(stream.ranks.begin(), stream.ranks.end()),
            "original"_a = cost(stream.original),
            "alternatives"_a = options
        ));
    }
    return rows;
}

py::list
decode_choices(const decoding::Requests& requests) {
    py::list rows;
    for (const decoding::Request& request : requests) {
        const decoding::Generation& loop = request.generation;
        const decoding::Attention& op = request.attention;
        py::dict generation = record(
            "symbol"_a = loop.symbol,
            "loop"_a = loop.loop,
            "call"_a = loop.call,
            "iteration_space"_a = loop.steps,
            "sequence"_a = loop.sequence,
            "window"_a = loop.window,
            "selects_last"_a = loop.selects_last
        );
        py::dict attention = record(
            "symbol"_a = op.symbol,
            "call"_a = op.call,
            "query"_a = lane(op.query),
            "key"_a = lane(op.key),
            "value"_a = lane(op.value),
            "predicate"_a = op.predicate,
            "grouped"_a = op.grouped
        );
        py::list positions, alternatives;
        for (const decoding::Position& position : request.positions)
            positions.append(record(
                "source"_a = position.source,
                "kind"_a = position.kind == decoding::Coordinate::Range ? "range" : "table",
                "axis"_a = position.axis
            ));
        for (const decoding::Alternative& option : request.alternatives) {
            py::dict row =
                record("name"_a = name(option.strategy), "time_unknown"_a = option.time_unknown);
            if (option.cost)
                row["cost"] = cost(*option.cost);
            alternatives.append(std::move(row));
        }
        py::dict row = record(
            "symbol"_a = request.symbol,
            "block"_a = request.block,
            "layer"_a = request.layer,
            "invoke"_a = request.invoke,
            "generation"_a = generation,
            "attention"_a = attention,
            "positions"_a = positions,
            "gathers"_a = request.gathers,
            "alternatives"_a = alternatives
        );
        if (request.original)
            row["original"] = cost(*request.original);
        rows.append(std::move(row));
    }
    return rows;
}

py::list
training_choices(const transformation::train_memory::Plans& plans) {
    namespace train = transformation::train_memory;
    py::list rows;
    for (const train::Cut& cut : plans) {
        py::list stacks, schedules, visits;
        for (const train::Stack& stack : cut.stacks)
            stacks.append(record(
                "site"_a = stack.site,
                "invoke"_a = stack.invoke,
                "input"_a = stack.input,
                "incoming"_a = stack.incoming,
                "outgoing"_a = stack.outgoing,
                "depth"_a = stack.depth
            ));
        for (const train::Schedule& schedule : cut.alternatives) {
            py::list segments;
            for (const train::Segment& segment : schedule.segments)
                segments.append(record("begin"_a = segment.begin, "end"_a = segment.end));
            schedules.append(record(
                "segments"_a = segments,
                "cost"_a = cost(schedule.cost),
                "retained_bytes"_a = schedule.retained_bytes
            ));
        }
        for (const auto& prices : cut.visits) {
            py::list alternatives;
            for (const auto& quote : prices)
                alternatives.append(cost(quote));
            visits.append(std::move(alternatives));
        }
        rows.append(record(
            "symbol"_a = cut.symbol,
            "origins"_a = cut.origins,
            "stacks"_a = stacks,
            "exits"_a = cut.exits,
            "alternatives"_a = schedules,
            "visits"_a = visits
        ));
    }
    return rows;
}

py::list
spatial_choices(const strips::Cuts& cuts) {
    py::list rows;
    for (const strips::Cut& cut : cuts) {
        py::list options, convolutions;
        for (const strips::Tile& tile : cut.prices.options)
            options.append(
                record("batch"_a = tile.batch, "rows"_a = tile.rows, "cost"_a = cost(tile.cost))
            );
        for (const strips::Convolution& conv : cut.convolutions)
            convolutions.append(record(
                "member"_a = conv.member,
                "kind"_a = conv.functional ? "functional" : "module"
            ));
        rows.append(record(
            "symbol"_a = cut.symbol,
            "incoming"_a = cut.incoming,
            "outgoing"_a = cut.outgoing,
            "origins"_a = cut.origins,
            "convolutions"_a = convolutions,
            "callees"_a = cut.callees,
            "stride"_a = cut.prices.stride,
            "before"_a = cut.prices.before,
            "after"_a = cut.prices.after,
            "original"_a = cost(cut.prices.original),
            "alternatives"_a = options
        ));
    }
    return rows;
}

} // namespace proofline::bindings::source
