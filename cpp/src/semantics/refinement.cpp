#include "link_workload.hpp"
#include "refinement_flow.hpp"
#include "refinement_transfer.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>

namespace proofline::semantics {

const RefinedType*
Refinements::value(Id id) const {
    const auto found = values.find(id);
    return found == values.end() ? nullptr : &found->second;
}

const RefinedType*
Refinements::at_use(Id user, Id operand) const {
    const auto found = uses.find({user, operand});
    return found == uses.end() ? value(operand) : &found->second;
}

namespace refinement {
namespace {

const RefinedType unknown{};

std::string
axis(Id value, std::size_t index) {
    return "v" + std::to_string(value) + "_axis" + std::to_string(index);
}

std::optional<std::int64_t>
integer(std::string_view text) {
    std::int64_t result{};
    const auto end = text.data() + text.size();
    const auto [pos, error] = std::from_chars(text.data(), end, result);
    if (error == std::errc{} && pos == end)
        return result;
    return {};
}

std::optional<std::size_t>
position(std::int64_t index, std::size_t rank) {
    if (index < 0)
        index += static_cast<std::int64_t>(rank);
    if (index >= 0 && static_cast<std::size_t>(index) < rank)
        return static_cast<std::size_t>(index);
    return {};
}

std::optional<std::string_view>
extent(const RefinedType& value, std::int64_t index) {
    if (value.type.shape)
        if (const auto i = position(index, value.type.shape->size()))
            return (*value.type.shape)[*i];
    if (const auto found = value.axes.find(index); found != value.axes.end())
        return found->second;
    return {};
}

std::string_view
backend(std::string_view device) {
    return device.substr(0, device.find(':'));
}

std::optional<bool>
same_extent(std::optional<std::string_view> left, std::optional<std::string_view> right) {
    if (left && right) {
        if (*left == *right)
            return true;
        if (integer(*left) && integer(*right))
            return false;
    }
    return {};
}

std::optional<bool>
same_shape(const RefinedType& left, const RefinedType& right) {
    if (left.rank && right.rank && left.rank != right.rank)
        return false;
    if (left.type.shape && right.type.shape) {
        if (left.type.shape->size() != right.type.shape->size())
            return false;
        if (*left.type.shape == *right.type.shape)
            return true;
        for (std::size_t i = 0; i < left.type.shape->size(); ++i)
            if (same_extent((*left.type.shape)[i], (*right.type.shape)[i]) == false)
                return false;
    }
    const auto conflicts = [](const RefinedType& src, const RefinedType& dst) {
        for (const auto& [index, size] : src.axes)
            if ((dst.rank && !position(index, *dst.rank))
                || same_extent(size, extent(dst, index)) == false)
                return true;
        return false;
    };
    if (conflicts(left, right) || conflicts(right, left))
        return false;
    return {};
}

std::optional<bool>
same_property(const RefinedType& left, const RefinedType& right, const Predicate& check) {
    if (check.subject == check.peer->subject && check.axis == check.peer->axis)
        return true;
    switch (check.property) {
    case Property::Shape:
        return same_shape(left, right);
    case Property::Axis:
        return same_extent(extent(left, check.axis), extent(right, check.peer->axis));
    case Property::Rank:
        if (left.rank && right.rank)
            return left.rank == right.rank;
        break;
    case Property::Dtype:
        if (!left.type.dtype.empty() && !right.type.dtype.empty())
            return left.type.dtype == right.type.dtype;
        break;
    case Property::Device:
    case Property::ExactDevice: {
        if (left.cuda && right.cuda && left.cuda != right.cuda)
            return false;
        const auto& a = left.type.device;
        const auto& b = right.type.device;
        if (!a.empty() && !b.empty()) {
            if (backend(a) != backend(b))
                return false;
            if (check.property == Property::Device)
                return true;
            // Both CUDA tensors need not have the same ordinal.
            if ((a.contains(':') && b.contains(':')) || (a == "cpu" && b == "cpu"))
                return a == b;
        }
        break;
    }
    default:
        break;
    }
    return {};
}

bool
same_test(const Predicate& a, const Predicate& b) {
    if (a.property != b.property || a.peer.has_value() != b.peer.has_value())
        return false;
    if (!a.peer)
        return a.subject == b.subject
               && a.axis == b.axis
               && a.expected == b.expected
               && a.dimensions == b.dimensions;
    return (a.subject == b.subject
            && a.axis == b.axis
            && a.peer->subject == b.peer->subject
            && a.peer->axis == b.peer->axis)
           || (a.subject == b.peer->subject
               && a.axis == b.peer->axis
               && a.peer->subject == b.subject
               && a.peer->axis == b.axis);
}

// Evaluate the positive proposition. A different symbolic extent is not
// evidence of inequality: a free B could still turn out to be 16.
std::optional<bool>
matches(const RefinedType& value, const Predicate& check) {
    const auto& expected = check.expected;
    switch (check.property) {
    case Property::Rank:
        if (value.rank)
            return std::to_string(*value.rank) == expected;
        if (!value.axes.empty()) {
            const auto rank = static_cast<std::size_t>(*integer(expected));
            for (const auto& [index, size] : value.axes) {
                const auto i = position(index, rank);
                if (!i)
                    return false;
                const auto opposite = index < 0 ? static_cast<std::int64_t>(*i)
                                                : index - static_cast<std::int64_t>(rank);
                if (same_extent(size, extent(value, opposite)) == false)
                    return false;
            }
        }
        break;
    case Property::Axis:
        if (const auto size = extent(value, check.axis); size && integer(*size))
            return *size == expected;
        break;
    case Property::DifferentSequence:
        return false;
    case Property::Shape:
        return same_shape(
            value,
            RefinedType{.type = {check.dimensions}, .rank = check.dimensions.size()}
        );
    case Property::ExactDevice:
        break;
    case Property::Dtype:
        if (!value.type.dtype.empty())
            return value.type.dtype == expected;
        break;
    case Property::Device:
        if (expected == "cuda" && value.cuda)
            return value.cuda;
        if (!value.type.device.empty())
            return backend(value.type.device) == expected;
        break;
    case Property::Layout: {
        std::string_view layout = value.type.layout;
        if (layout.starts_with("torch."))
            layout.remove_prefix(6);
        if (layout == "contiguous" || layout.starts_with("channels_last"))
            layout = "strided";
        if (layout == "strided" || layout.starts_with("sparse"))
            return layout == expected;
        break;
    }
    case Property::Contiguous:
        return value.contiguous;
    case Property::Tensor:
        return value.tensor;
    case Property::None:
        return value.none;
    }
    return {};
}

void
constrain(RefinedType& value, const Predicate& check, bool positive, Attributes& symbols) {
    switch (check.property) {
    case Property::Rank:
        if (positive && !value.type.shape) {
            const auto rank = static_cast<std::size_t>(*integer(check.expected));
            value.rank = rank;
            // Use ATen's dim_bitset_size (WrapDimUtilsMulti.h) for dense
            // expansion. Larger predicates retain their rank and sparse axes.
            if (rank <= 64) {
                Shape shape(rank);
                for (std::size_t i = 0; i < rank; ++i)
                    shape[i] = axis(check.subject, i);
                for (const auto& [index, size] : value.axes)
                    if (const auto i = position(index, rank))
                        shape[*i] = size;
                value.axes.clear();
                value.type.shape = std::move(shape);
            }
        }
        break;
    case Property::Axis:
        if (positive) {
            if (!value.type.shape)
                value.axes[check.axis] = check.expected;
            else if (const auto i = position(check.axis, value.type.shape->size())) {
                std::string& dim = (*value.type.shape)[*i];
                if (!dim.empty() && !integer(dim) && std::ranges::all_of(dim, [](unsigned char ch) {
                        return std::isalnum(ch) || ch == '_';
                    }))
                    symbols[dim] = check.expected;
                dim = check.expected;
            }
        }
        break;
    case Property::Shape:
        if (positive) {
            constrain(
                value,
                {check.subject, Property::Rank, std::to_string(check.dimensions.size())},
                true,
                symbols
            );
            for (std::size_t i = 0; i < check.dimensions.size(); ++i)
                constrain(
                    value,
                    {check.subject,
                     Property::Axis,
                     check.dimensions[i],
                     true,
                     static_cast<std::int64_t>(i)},
                    true,
                    symbols
                );
        }
        break;
    case Property::DifferentSequence:
    case Property::ExactDevice:
        return;
    case Property::Dtype:
        if (positive)
            value.type.dtype = check.expected;
        break;
    case Property::Device:
        if (check.expected == "cuda")
            value.cuda = positive;
        if (positive) {
            if (value.type.device.empty())
                value.type.device = check.expected;
            value.cuda = check.expected == "cuda";
        }
        break;
    case Property::Layout:
        if (positive && value.type.layout.empty())
            value.type.layout = check.expected;
        break;
    case Property::Contiguous:
        value.contiguous = positive;
        value.type.layout = positive ? "contiguous" : "strided";
        value.dense_input_strides = positive ? dense_strides(value.type) : std::nullopt;
        break;
    case Property::Tensor:
        value.tensor = positive;
        if (positive)
            value.none = false;
        break;
    case Property::None:
        value.none = positive;
        if (positive)
            value.tensor = false;
        break;
    }
    if (check.property != Property::None && check.property != Property::Tensor)
        value.none = false;
}

// Send only the property named by a live equality. Sharing dtype says
// nothing about shape, and equal shapes say nothing about storage layout.
void
learn(RefinedType& dst, const RefinedType& src, const Predicate& edge, Attributes& symbols) {
    const auto set_axis = [&](std::int64_t index, std::string_view dimension) {
        const auto previous = extent(dst, index);
        // Concrete values win. Choose one stable name for two symbolic axes
        // so cycles stop changing after the common representative arrives.
        if (previous && (integer(*previous) || (!integer(dimension) && *previous <= dimension)))
            return;
        constrain(
            dst,
            {edge.subject, Property::Axis, std::string(dimension), true, index},
            true,
            symbols
        );
    };
    switch (edge.property) {
    case Property::Shape:
    case Property::Rank:
        if (src.rank && !dst.rank)
            constrain(
                dst,
                {edge.subject, Property::Rank, std::to_string(*src.rank)},
                true,
                symbols
            );
        if (edge.property == Property::Shape) {
            if (src.type.shape)
                for (std::size_t i = 0; i < src.type.shape->size(); ++i)
                    set_axis(static_cast<std::int64_t>(i), (*src.type.shape)[i]);
            for (const auto& [index, dimension] : src.axes)
                set_axis(index, dimension);
        }
        break;
    case Property::Axis:
        if (const auto size = extent(src, edge.peer->axis))
            set_axis(edge.axis, *size);
        break;
    case Property::Dtype:
        if (dst.type.dtype.empty())
            dst.type.dtype = src.type.dtype;
        break;
    case Property::Device:
    case Property::ExactDevice:
        if (!dst.cuda)
            dst.cuda = src.cuda;
        if (dst.type.device.empty())
            dst.type.device = backend(src.type.device);
        if (edge.property == Property::ExactDevice && src.type.device.contains(':'))
            dst.type.device = src.type.device;
        break;
    default:
        break;
    }
    dst.none = false;
}

} // namespace

RefinedType
join(Id result, const RefinedType& left, const RefinedType& right) {
    RefinedType common = left;
    const auto retain = [](auto& value, const auto& other) {
        if (value != other)
            value = {};
    };
    retain(common.rank, right.rank);
    retain(common.tensor, right.tensor);
    retain(common.contiguous, right.contiguous);
    retain(common.none, right.none);
    retain(common.cuda, right.cuda);
    retain(common.storage, right.storage);
    retain(common.dense_input_strides, right.dense_input_strides);
    retain(common.type.dtype, right.type.dtype);
    retain(common.type.layout, right.type.layout);
    if (mixed_view_layouts(left.type.layout, right.type.layout))
        common.type.layout = "strided";
    if (common.type.device != right.type.device) {
        const auto device = backend(left.type.device);
        common.type.device = device == backend(right.type.device) ? std::string(device) : "";
    }
    if (common.type.shape
        && right.type.shape
        && common.type.shape->size() == right.type.shape->size()) {
        for (std::size_t i = 0; i < common.type.shape->size(); ++i)
            if ((*common.type.shape)[i] != (*right.type.shape)[i])
                (*common.type.shape)[i] = axis(result, i);
    } else {
        common.type.shape.reset();
        common.axes.clear();
        const auto remember = [&](std::int64_t index) {
            if (const auto size = extent(left, index); size && size == extent(right, index))
                common.axes.emplace(index, *size);
        };
        for (const auto& [index, _] : left.axes)
            remember(index);
        for (const auto& [index, _] : right.axes)
            remember(index);
        if (left.type.shape && right.type.shape) {
            const auto count = std::min(left.type.shape->size(), right.type.shape->size());
            for (std::size_t i = 0; i < count; ++i) {
                remember(static_cast<std::int64_t>(i));
                remember(-static_cast<std::int64_t>(i) - 1);
            }
        }
    }
    return common;
}

Flow::Flow(
    const Function& function,
    const Table& facts,
    Refinements& output,
    const workload::Aggregates& returned,
    const InputStrides& arguments
)
    : function_(function),
      facts_(facts),
      output_(output),
      returned_(returned),
      arguments_(arguments) {
    output.uses.clear();
    output.unreachable_blocks.clear();
    terms_.reserve(function.terms.size());
    for (const auto& block : function.blocks)
        blocks_[block.id] = &block;
    scoped_ = blocks_.size() > 1;
    for (const auto& term : function.terms) {
        terms_[term.id] = &term;
        if (term.alias) {
            const Id root = storage_.contains(*term.alias) ? storage_.at(*term.alias) : *term.alias;
            storage_[term.id] = root;
            aliases_[root].push_back(term.id);
        }
        scoped_ |= term.effect == Effect::Write || term.op == "assert";
    }
    scopes_.try_emplace(0);
}

bool
Flow::scoped() const {
    return scoped_;
}

const RefinedType&
Flow::lookup(const Scope& scope, Id value) const {
    if (const auto it = scope.overrides.find(value); it != scope.overrides.end())
        return it->second;
    const auto* original = output_.value(value);
    return original ? *original : unknown;
}

std::optional<bool>
Flow::truth(const Scope& scope, Id condition) const {
    if (const auto it = scope.decisions.find(condition); it != scope.decisions.end())
        return it->second;
    const auto found = facts_.find(condition);
    if (found == facts_.end())
        return {};
    const auto& value = found->second.scalar;
    if (value == "True" || value == "1")
        return true;
    if (value == "False" || value == "0")
        return false;
    return {};
}

std::optional<Predicate>
Flow::test(const Scope& scope, const Term& term) const {
    auto check = predicate(terms_, term, facts_);
    if (check && !scope.writes.empty()) {
        // A saved flag, or a cached x.shape, describes the metadata at
        // the read, not the value after a later resize through a view.
        const auto stale = [&](const auto& endpoint) {
            const auto write = scope.writes.find(endpoint.subject);
            return write != scope.writes.end()
                   && terms_.at(endpoint.observation.value_or(term.id)) <= terms_.at(write->second);
        };
        if (stale(*check) || (check->peer && stale(*check->peer)))
            return {};
    }
    return check;
}

std::optional<bool>
Flow::known(const Scope& scope, const Predicate& check) const {
    const auto& left = lookup(scope, check.subject);
    auto answer = check.peer ? same_property(left, lookup(scope, check.peer->subject), check)
                             : matches(left, check);
    if (answer)
        return answer;
    const auto equivalent = [&](const Predicate& p) { return same_test(p, check); };
    if (check.peer && std::ranges::any_of(scope.equalities, equivalent))
        return true;
    if (std::ranges::any_of(scope.excluded, equivalent))
        return false;
    return {};
}

void
Flow::propagate(Scope& scope, Id seed) {
    if (scope.equalities.empty() && scope.excluded.empty())
        return;
    // Visit only relations in this lexical scope. Facts grow monotonically:
    // unknown -> symbolic -> concrete; no enumeration of execution paths.
    std::vector<Id> pending{seed};
    while (!pending.empty()) {
        const Id current = pending.back();
        pending.pop_back();
        for (const auto& negative : scope.excluded) {
            if (negative.subject != current
                && (!negative.peer || negative.peer->subject != current))
                continue;
            const auto& left = lookup(scope, negative.subject);
            const auto match =
                negative.peer ? same_property(left, lookup(scope, negative.peer->subject), negative)
                              : matches(left, negative);
            if (match == true) {
                scope.dead = true;
                return;
            }
        }
        for (const auto& relation : scope.equalities) {
            if (relation.subject != current && relation.peer->subject != current)
                continue;
            if (same_property(
                    lookup(scope, relation.subject),
                    lookup(scope, relation.peer->subject),
                    relation
                )
                == false) {
                scope.dead = true;
                return;
            }
            const auto send = [&](const Predicate& edge) {
                const auto& old = lookup(scope, edge.subject);
                RefinedType updated = old;
                learn(updated, lookup(scope, edge.peer->subject), edge, scope.symbols);
                if (updated != old) {
                    scope.overrides.insert_or_assign(edge.subject, std::move(updated));
                    pending.push_back(edge.subject);
                }
            };
            send(relation);
            Predicate reversed = relation;
            std::swap(reversed.subject, reversed.peer->subject);
            std::swap(reversed.axis, reversed.peer->axis);
            send(reversed);
        }
    }
}

void
Flow::assume(Scope& scope, Id condition, bool expected) {
    if (const auto known = truth(scope, condition); known && *known != expected) {
        scope.dead = true;
        return;
    }
    scope.decisions[condition] = expected;
    const Term& term = *terms_.at(condition);
    if (term.op == "not" && term.inputs.size() == 1) {
        assume(scope, term.inputs.front(), !expected);
        return;
    }
    // Short-circuit and/or are ordinary phis with one arm returning the
    // original condition. Refine both tests only on the edge implying both.
    if (term.op == "phi" && term.inputs.size() == 3) {
        const Id first = term.inputs.front();
        if (const auto selected = truth(scope, first))
            assume(scope, term.inputs[*selected ? 1 : 2], expected);
        else if (term.inputs[expected ? 2 : 1] == first) {
            assume(scope, first, expected);
            assume(scope, term.inputs[expected ? 1 : 2], expected);
        }
        return;
    }
    const auto check = test(scope, term);
    if (!check)
        return;
    const bool positive = check->equal == expected;
    if (const auto answer = known(scope, *check); answer && *answer != positive) {
        scope.dead = true;
        return;
    }
    const auto already = [&](const Predicate& p) { return same_test(p, *check); };
    if (!positive && std::ranges::none_of(scope.excluded, already))
        scope.excluded.push_back(*check);
    if (check->peer) {
        if (!positive || std::ranges::any_of(scope.equalities, already))
            return;
        scope.equalities.push_back(*check);
    } else {
        RefinedType value = lookup(scope, check->subject);
        constrain(value, *check, positive, scope.symbols);
        scope.overrides.insert_or_assign(check->subject, std::move(value));
    }
    propagate(scope, check->subject);
}

Flow::Scope&
Flow::scope(Id block) {
    if (const auto found = scopes_.find(block); found != scopes_.end())
        return found->second;
    if (!blocks_.contains(block))
        return scopes_[block];
    const Block& info = *blocks_.at(block);
    const auto key = std::pair{info.parent, info.condition.value_or(-1)};
    Scope state = starts_.contains(key) ? starts_.at(key) : scope(info.parent);
    if (info.condition && (info.kind == "then" || info.kind == "else")) {
        const bool yes = info.kind == "then";
        assume(state, *info.condition, yes);
        arms_[key][yes ? 0 : 1] = block;
    }
    if (state.dead)
        output_.unreachable_blocks.insert(block);
    return scopes_.emplace(block, std::move(state)).first->second;
}

std::span<const TensorFacts>
Flow::read(const Term& term) {
    Scope& state = scope(term.block);
    operands_.clear();
    arguments_at_use_.clear();
    for (std::size_t i = 0; i < term.inputs.size(); ++i) {
        const Id input = term.inputs[i];
        const Scope* edge = &state;
        std::optional<Scope> implicit;
        if (term.op == "phi"
            && i > 0
            && term.inputs.size() == 3
            && term.inputs[1] != term.inputs[2]) {
            const auto key = std::pair{term.block, term.inputs.front()};
            if (const auto arm = arms_[key][i - 1])
                edge = &scope(*arm);
            else {
                // An identity arm ("x if ... else ...") may emit no terms.
                implicit = starts_.contains(key) ? starts_.at(key) : state;
                assume(*implicit, term.inputs.front(), i == 1);
                edge = &*implicit;
            }
        }
        auto& current = arguments_at_use_.emplace_back(facts_.at(input));
        const auto& local = lookup(*edge, input);
        const auto* original = output_.value(input);
        const auto* value = original ? original : &unknown;
        if (&local != value || !edge->symbols.empty()) {
            RefinedType narrowed = local;
            if (!edge->symbols.empty()) {
                narrowed.type = workload::specialize(std::move(narrowed.type), edge->symbols);
                if (current.scalar)
                    current.scalar = workload::substitute(*current.scalar, edge->symbols);
                if (current.dimensions)
                    for (auto& dim : *current.dimensions)
                        dim = workload::substitute(dim, edge->symbols);
            }
            if (narrowed.contiguous == true && !narrowed.dense_input_strides)
                narrowed.dense_input_strides = dense_strides(narrowed.type);
            if (narrowed != *value)
                value = &output_.uses.insert_or_assign({term.id, input}, std::move(narrowed))
                             .first->second;
        }
        if (const auto known = edge->decisions.find(input); known != edge->decisions.end())
            current.scalar = known->second ? "True" : "False";
        current.type = value->type;
        operands_.push_back(value);
    }
    return arguments_at_use_;
}

void
Flow::invalidate(const Term& term, Id destination) {
    const Id root = storage_.contains(destination) ? storage_.at(destination) : destination;
    // Sibling arms start from the pre-branch snapshot. A write in either
    // live arm reaches its enclosing continuation, never the opposite arm.
    for (Id block = term.block;; block = blocks_.at(block)->parent) {
        Scope& state = scope(block);
        if (state.dead)
            break;
        const auto kill = [&](Id id) {
            if (terms_.at(id) >= terms_.at(term.id))
                return;
            const auto& old = lookup(state, id);
            RefinedType value{.tensor = old.tensor, .none = old.none, .storage = root};
            state.overrides.insert_or_assign(id, std::move(value));
            state.writes[id] = term.id;
            const auto touches = [id](const Predicate& p) {
                return p.subject == id || (p.peer && p.peer->subject == id);
            };
            std::erase_if(state.excluded, touches);
            std::erase_if(state.equalities, touches);
        };
        kill(root);
        if (const auto group = aliases_.find(root); group != aliases_.end())
            for (const auto id : group->second)
                kill(id);
        if (!block || !blocks_.contains(block))
            break;
    }
}

bool
Flow::define(
    const Term& term,
    TensorFacts& result,
    const Member* member,
    const RefinedType* returned
) {
    Scope& state = scope(term.block);
    RefinedType value;
    if (returned) {
        value = *returned;
        value.type = result.type;
        value.storage.reset(); // IDs are local to the callee.
    } else if ((term.op == "phi" || term.op == "loop_result") && operands_.size() == 3) {
        const auto chosen = term.op == "phi" ? truth(state, term.inputs[0]) : std::nullopt;
        value = chosen ? *operands_[*chosen ? 1 : 2] : join(term.id, *operands_[1], *operands_[2]);
    } else {
        std::optional<Strides> selected;
        if (!operands_.empty() && (term.op == "getitem" || term.op == "stack" || term.op == "cat"))
            selected = workload::project_selection(
                function_,
                facts_,
                output_,
                returned_,
                term,
                arguments_at_use_,
                operands_.front()->dense_input_strides,
                result
            );
        value = transfer(term, result, operands_, terms_, output_, member);
        if (term.op == "argument" && term.attributes.contains("name")) {
            const auto arg = arguments_.find(term.attributes.at("name"));
            if (arg != arguments_.end())
                value.dense_input_strides = arg->second;
        } else if (!operands_.empty()) {
            value.dense_input_strides = std::move(selected);
            transfer_strides(value, term, arguments_at_use_, operands_, terms_, member);
        }
    }
    if (!value.dense_input_strides
        && (value.contiguous == true
            || value.type.layout == "channels_last"
            || value.type.layout == "channels_last_3d"))
        value.dense_input_strides = dense_strides(value.type);
    if (term.op == "branch" && !term.inputs.empty()) {
        const auto key = std::pair{term.block, term.inputs.front()};
        starts_[key] = state;
        arms_.erase(key);
    } else if (term.op == "assert" && !term.inputs.empty()) {
        assume(state, term.inputs.front(), true);
    } else if (term.op == "not" && term.inputs.size() == 1) {
        if (const auto known = truth(state, term.inputs.front()))
            result.scalar = *known ? "False" : "True";
    } else if (const auto check = test(state, term)) {
        if (const auto answer = known(state, *check))
            result.scalar = *answer == check->equal ? "True" : "False";
        value = RefinedType{.tensor = false, .none = false};
    }
    if (term.effect == Effect::Write) {
        if (term.alias)
            invalidate(term, *term.alias);
        for (const auto id : term.writes)
            invalidate(term, id);
    }
    if (storage_.contains(term.id))
        value.storage = storage_.at(term.id);
    else if (aliases_.contains(term.id) || value.tensor == true)
        value.storage = term.id;
    result.type = value.type;
    const auto* previous = output_.value(term.id);
    if (value == (previous ? *previous : unknown))
        return false;
    if (value == unknown)
        output_.values.erase(term.id);
    else
        output_.values.insert_or_assign(term.id, std::move(value));
    return true;
}

Refinements
invariants(const Function& function) {
    Table facts;
    Refinements result;
    const workload::Aggregates returns;
    const InputStrides arguments;
    Flow flow(function, facts, result, returns, arguments);
    for (const auto& term : function.terms) {
        const auto operands = flow.read(term);
        // A saved or traced type may describe just one execution. Only the
        // operations themselves and source constants establish invariants.
        std::optional<Term> stripped;
        if (term.type != ValueType{}) {
            stripped = term;
            stripped->type = {};
        }
        const auto& op = stripped ? *stripped : term;
        // A loop's initial argument is a useful first-trip estimate for the
        // workload. A later iteration may instead consume a changed carry.
        TensorFacts value = op.op == "loop_arg" ? TensorFacts{} : infer_tensor(op, operands);
        flow.define(op, value, nullptr);
        facts.emplace_hint(facts.end(), term.id, std::move(value));
    }
    return result;
}

} // namespace refinement
} // namespace proofline::semantics
