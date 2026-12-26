#include "proofline/semantics/region.hpp"
#include "proofline/topology.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace proofline::semantics {
namespace {

struct AliasSet {
    std::size_t version{};
    bool observable{};
};

} // namespace

Region::Region(
    std::vector<Instruction> instructions,
    std::vector<Id> outputs,
    std::vector<std::string> assumptions
)
    : outputs_(std::move(outputs)),
      assumptions_(std::move(assumptions)) {
    const std::size_t n = instructions.size();
    operations_.reserve(n);
    index_.reserve(n);

    // Dense aliases keep arbitrary user IDs and external storage handles
    // in separate namespaces. Publish only the ID of each first producer.
    std::unordered_map<Id, std::size_t> external;
    std::vector<std::size_t> roots(n);
    std::vector<AliasSet> sets(n);

    for (Instruction& instruction : instructions) {
        const Id id = instruction.id;
        const std::size_t position = operations_.size();
        const auto preceding = [&](Id producer) -> std::size_t {
            const auto found = index_.find(producer);
            if (found == index_.end())
                throw std::invalid_argument(
                    "operation "
                    + std::to_string(id)
                    + " references missing or later value "
                    + std::to_string(producer)
                );
            return found->second;
        };
        Operation op{};
        op.id = id;
        op.name = std::move(instruction.name);
        op.inputs = std::move(instruction.inputs);
        op.effect = instruction.effect;
        op.barrier = op.effect != Effect::Pure;
        op.origin = std::move(instruction.origin);
        op.shape = std::move(instruction.shape);
        op.dtype = std::move(instruction.dtype);
        op.parents.reserve(op.inputs.size());
        op.input_versions.reserve(op.inputs.size());
        for (const Id input : op.inputs) {
            const std::size_t producer = preceding(input);
            Operation& parent = operations_[producer];
            ++parent.uses;
            op.input_versions.push_back(sets[roots[producer]].version);
            if (parent.users.empty() || parent.users.back() != id) {
                parent.users.push_back(id);
                op.parents.push_back(input);
            }
        }

        std::size_t root = position;
        if (instruction.alias)
            root = roots[preceding(*instruction.alias)];
        if (instruction.storage) {
            const auto [it, inserted] = external.try_emplace(*instruction.storage, root);
            if (!inserted && instruction.alias && it->second != root)
                throw std::invalid_argument(
                    "conflicting storage for operation " + std::to_string(id)
                );
            root = it->second;
        }

        roots[position] = root;
        AliasSet& state = sets[root];
        if (op.effect == Effect::Write)
            ++state.version;
        if (!instruction.writes.empty()) {
            if (op.effect != Effect::Write && op.effect != Effect::State)
                throw std::invalid_argument("write destinations require a write or state effect");
            // A stateful operation such as embedding renormalization writes
            // its table and produces a fresh result. Only the table changes
            // version. An in-place operation also writes its result storage.
            std::unordered_set<std::size_t> written;
            if (op.effect == Effect::Write)
                written.insert(root);
            for (const Id target : instruction.writes) {
                const std::size_t alias = roots[preceding(target)];
                if (written.insert(alias).second) {
                    ++sets[alias].version;
                    sets[alias].observable = true;
                }
            }
        }
        state.observable |= op.barrier;
        op.version = state.version;
        op.storage = root == position ? id : operations_[root].id;
        if (!index_.emplace(id, position).second)
            throw std::invalid_argument("duplicate operation id " + std::to_string(id));
        operations_.push_back(std::move(op));
    }

    for (const Id output : outputs_) {
        const auto found = index_.find(output);
        if (found == index_.end())
            throw std::invalid_argument("missing output value " + std::to_string(output));
        sets[roots[found->second]].observable = true;
    }
    for (std::size_t i = 0; i < n; ++i)
        operations_[i].observable = sets[roots[i]].observable;
}

const Operation&
Region::at(Id id) const {
    const auto found = index_.find(id);
    if (found == index_.end())
        throw std::out_of_range("unknown operation id " + std::to_string(id));
    return operations_[found->second];
}

std::vector<Id>
Region::live() const {
    // An escaping alias prevents substitution but does not keep a sibling
    // dead view alive. Only actual exits and effects seed reachability.
    std::vector<bool> live(operations_.size(), false);
    for (const Id output : outputs_)
        live[index_.at(output)] = true;
    for (std::size_t i = operations_.size(); i > 0; --i) {
        const Operation& op = operations_[i - 1];
        if (op.barrier)
            live[i - 1] = true;
        if (live[i - 1]) {
            for (const Id parent : op.parents)
                live[index_.at(parent)] = true;
        }
    }
    std::vector<Id> result;
    result.reserve(operations_.size());
    for (std::size_t i = 0; i < operations_.size(); ++i)
        if (live[i])
            result.push_back(operations_[i].id);
    return result;
}

std::vector<std::vector<Id>>
Region::dependencies(std::span<const Id> active, DependencyScope scope) const {
    std::vector<std::vector<Id>> edges(active.size());
    std::vector<bool> included(operations_.size(), false);
    std::vector<std::size_t> last_edge(operations_.size(), active.size());
    std::optional<std::size_t> fence;
    std::optional<std::size_t> previous;
    for (std::size_t i = 0; i < active.size(); ++i) {
        const std::size_t position = index_.at(active[i]);
        if (previous && *previous >= position)
            throw std::invalid_argument("active region must follow program order");
        previous = position;
        const auto depend = [&](Id parent) {
            const std::size_t source = index_.at(parent);
            if (included[source] && last_edge[source] != i) {
                edges[i].push_back(parent);
                last_edge[source] = i;
            }
        };
        const Operation& op = operations_[position];
        for (const Id parent : op.parents)
            depend(parent);
        // A write or opaque effect finishes the preceding segment and starts
        // the next. At most two control edges per active value suffice.
        if (op.barrier && scope == DependencyScope::Execution) {
            for (std::size_t j = fence.value_or(0); j < i; ++j)
                depend(active[j]);
            fence = i;
        } else if (fence) {
            depend(active[*fence]);
        }
        included[position] = true;
    }
    return edges;
}

Region
prepare_region(Capture capture) {
    std::vector<Instruction>& instructions = capture.instructions;
    std::unordered_set<Id> active;
    active.reserve(instructions.size());
    bool ordered = true;
    for (const Instruction& op : instructions) {
        for (const Id parent : op.inputs)
            ordered &= active.contains(parent);
        active.insert(op.id);
    }

    const std::unordered_set<Id> writes(capture.mutations.begin(), capture.mutations.end());
    std::unordered_set<Id> consumed;
    const auto outside = [&](Id id) { return !active.contains(id); };
    for (Instruction& op : instructions) {
        if (writes.contains(op.id))
            op.effect = Effect::Write;
        if (capture.slice)
            std::erase_if(op.inputs, outside);
        if (!capture.outputs)
            consumed.insert(op.inputs.begin(), op.inputs.end());
        // Cost-graph passes can renumber producers without rewriting optional
        // operand metadata. Only an actual input can supply a write alias.
        const auto missing = [&](Id id) {
            return std::find(op.inputs.begin(), op.inputs.end(), id) == op.inputs.end();
        };
        if (op.alias && missing(*op.alias))
            op.alias.reset();
        std::erase_if(op.writes, missing);
    }

    if (!ordered && !capture.slice) {
        // Editable analytical DAGs may be stored in an arbitrary order.
        struct EdgeList {
            Id id;
            const std::vector<Id>& parents;
        };

        std::vector<EdgeList> nodes;
        nodes.reserve(instructions.size());
        for (const Instruction& op : instructions)
            nodes.push_back({op.id, op.inputs});
        std::vector<Instruction> sorted;
        sorted.reserve(instructions.size());
        const topology::Order sorted_order = topology::resolve(nodes);
        for (const std::size_t position : sorted_order.order)
            sorted.push_back(std::move(instructions[position]));
        instructions = std::move(sorted);
    }
    if (capture.outputs) {
        std::unordered_set<Id> seen;
        std::erase_if(*capture.outputs, [&](Id id) {
            return (capture.slice && outside(id)) || !seen.insert(id).second;
        });
    } else {
        capture.outputs.emplace();
        for (const Instruction& op : instructions)
            if (!consumed.contains(op.id))
                capture.outputs->push_back(op.id);
    }
    return Region(
        std::move(instructions),
        std::move(*capture.outputs),
        std::move(capture.assumptions)
    );
}

} // namespace proofline::semantics
