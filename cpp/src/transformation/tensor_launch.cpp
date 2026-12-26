#include "proofline/transformation/tensor_launch.hpp"
#include "proofline/semantics/placement.hpp"
#include "proofline/semantics/value_kind.hpp"
#include "proofline/transformation/fx_partition.hpp"
#include "proofline/transformation/tensor_ir.hpp"

#include <algorithm>
#include <map>
#include <ranges>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace proofline::transformation::tensor_ir {

Operator
classify(std::string_view op) {
    return semantics::classify_operator(op);
}

Operator
classify(const semantics::Term& term) {
    if (term.effect != semantics::Effect::Pure || term.alias || !term.writes.empty())
        return Operator::Other;
    if (!semantics::is_tensor_operand(term) || semantics::host_only(term))
        return Operator::Other;
    return classify(term.op);
}

std::string_view
name(Mapping mapping) {
    switch (mapping) {
    case Mapping::Element:
        return "element";
    case Mapping::Row:
        return "row";
    case Mapping::Matrix:
        return "matrix";
    case Mapping::Attention:
        return "attention";
    }
    throw std::invalid_argument("Unknown GPU launch mapping");
}

std::string_view
name(AddressSpace space) {
    switch (space) {
    case AddressSpace::Global:
        return "global";
    case AddressSpace::Workgroup:
        return "workgroup";
    case AddressSpace::Private:
        return "private";
    case AddressSpace::Constant:
        return "constant";
    }
    throw std::invalid_argument("Unknown GPU address space");
}

std::string_view
name(Scope scope) {
    switch (scope) {
    case Scope::Lane:
        return "lane";
    case Scope::Subgroup:
        return "subgroup";
    case Scope::Workgroup:
        return "workgroup";
    }
    throw std::invalid_argument("Unknown GPU cooperation scope");
}

namespace {

using semantics::Region;
using semantics::Term;

std::optional<Mapping>
mapping(const Term& term, Devices& devices) {
    std::string_view& device = devices.emplace(term.id, term.type.device).first->second;
    const Operator kind = classify(term);
    if (kind == Operator::Other)
        return {};
    for (const Id input : term.inputs) {
        const auto it = devices.find(input);
        if (it == devices.end())
            continue;
        const auto joined = semantics::common_device(device, it->second);
        if (!joined)
            return {};
        device = *joined;
    }
    // Workload placement is not a request to execute during compilation.
    // A consistently placed region admits the same offline schedule from a
    // host example, a meta tensor or a future accelerator deployment.
    switch (kind) {
    case Operator::Pointwise:
        return Mapping::Element;
    case Operator::Product:
        return Mapping::Matrix;
    case Operator::Reduction:
        return Mapping::Row;
    case Operator::Attention:
        return Mapping::Attention;
    case Operator::Other:
        return {};
    }
    return {};
}

FxRole
role(std::optional<Mapping> kind) {
    if (kind == Mapping::Element)
        return FxRole::Pointwise;
    if (kind == Mapping::Matrix)
        return FxRole::Product;
    if (kind == Mapping::Row)
        return FxRole::Reduction;
    // Attention owns its own online reduction. Keep it as a singleton
    // instead of treating its last matrix multiply as an epilogue site.
    return FxRole::Reference;
}

// The partitioner accepts ordinal IDs and compares iteration domains for
// equality. SSA rewrites can introduce a high ID ahead of a surviving low
// one. Intern symbolic domains here; never turn a symbol into a fake extent
// in the source region or in any resource estimate.
std::vector<FxGroup>
partition(
    const Block& block,
    const Region& region,
    const std::vector<std::optional<Mapping>>& mappings
) {
    std::unordered_map<Id, Id> ordinal;
    std::vector<semantics::Instruction> nodes;
    std::vector<Id> outputs;
    std::vector<FxCapability> facts;
    std::map<std::pair<std::optional<semantics::Shape>, std::string>, Id> domains;
    nodes.reserve(region.operations().size());
    for (const auto& op : region.operations()) {
        const Id index = static_cast<Id>(nodes.size());
        ordinal.emplace(op.id, index);
        auto& node = nodes.emplace_back(index, op.name, std::vector<Id>{}, op.effect);
        for (const Id parent : op.inputs)
            node.inputs.push_back(ordinal.at(parent));
        if (op.observable)
            outputs.push_back(index);
    }
    for (const auto& instruction : block.instructions) {
        const Term& term = instruction.term;
        const Id id = ordinal.at(term.id);
        const auto key = std::pair{term.type.shape, term.type.device};
        const Id domain = domains.try_emplace(key, domains.size()).first->second;
        nodes[id].shape = std::vector<Id>{domain};
        facts.push_back({id, role(mappings[facts.size()])});
    }
    return partition_fx(Region(std::move(nodes), std::move(outputs)), facts);
}

void
cooperate(Launch& launch, const Term& anchor) {
    launch.requirements = {
        "gpu_tensor_operands_on_one_device",
        "supported_dtype_and_layout",
        "preserve_numerical_contract"
    };
    if (launch.members.size() > 1)
        launch.requirements.push_back("same_iteration_domain_and_compatible_broadcast");
    if (launch.mapping == Mapping::Element) {
        launch.cooperation = Scope::Lane;
        return;
    }
    launch.cooperation = launch.mapping == Mapping::Matrix ? Scope::Subgroup : Scope::Workgroup;
    launch.requirements.push_back("workgroup_scratch_fits_and_staging_is_synchronized");
    if (launch.mapping == Mapping::Row)
        launch.requirements.push_back("reduction_axes_fit_one_workgroup");
    // The accumulator of a product is private to the participating lanes.
    // Its operands, or the reduction's partials, use shared tile staging.
    const std::size_t count = launch.mapping == Mapping::Attention ? 3
                              : launch.mapping == Mapping::Matrix  ? 2
                                                                   : 1;
    // addmm(input, mat1, mat2) stages the two factors, not the bias.
    const auto names = semantics::parameter_names(anchor);
    const std::size_t offset =
        launch.mapping == Mapping::Matrix && semantics::input_prefix(anchor.op) == 3 ? 1 : 0;
    for (std::size_t i = offset; i < offset + count && i < names.size(); ++i) {
        const auto slot = semantics::option_slot(anchor, names[i]);
        if (!slot)
            continue;
        const Id value = anchor.inputs[*slot];
        if (std::ranges::find(launch.scratch, value, &Placement::value) == launch.scratch.end())
            launch.scratch.push_back({value, AddressSpace::Workgroup});
    }
}

} // namespace

std::vector<Launch>
plan_launches(const Block& block, const semantics::Region& region, Devices devices) {
    std::vector<std::optional<Mapping>> mappings;
    mappings.reserve(block.instructions.size());
    for (const auto& instruction : block.instructions)
        mappings.push_back(mapping(instruction.term, devices));
    if (std::ranges::none_of(mappings, [](const auto& m) { return m.has_value(); }))
        return {};
    const auto ops = region.operations();
    const auto groups = partition(block, region, mappings);
    std::unordered_map<Id, std::size_t> position;
    std::vector<Id> active;
    for (const auto& instruction : block.instructions) {
        position.emplace(instruction.term.id, active.size());
        active.push_back(instruction.term.id);
    }
    const auto predecessors = region.dependencies(active);
    std::unordered_map<Id, Id> producer;
    std::vector<Launch> result;
    for (const FxGroup& group : groups) {
        const auto& anchor = ops[group.anchor];
        const Term& root = block.instructions[position.at(anchor.id)].term;
        const auto kind = mappings[position.at(anchor.id)];
        if (!kind)
            continue;
        Launch& launch = result.emplace_back();
        launch.anchor = anchor.id;
        launch.mapping = *kind;
        for (const Id member : group.members) {
            const Id value = ops[member].id;
            launch.members.push_back(value);
            producer.emplace(value, anchor.id);
        }
        std::unordered_set<Id> external, waits, escaping;
        for (const Id output : group.outputs) {
            escaping.insert(ops[output].id);
            launch.outputs.push_back(ops[output].id);
        }
        const auto depend = [&](Id pred) {
            const Id wait = producer.contains(pred) ? producer.at(pred) : pred;
            if (wait != anchor.id && waits.insert(wait).second)
                launch.dependencies.push_back(wait);
        };
        for (const Id member : launch.members) {
            const std::size_t index = position.at(member);
            const Term& term = block.instructions[index].term;
            for (const Id input : term.inputs) {
                if (producer.contains(input) && producer.at(input) == anchor.id)
                    continue;
                if (external.insert(input).second) {
                    launch.inputs.push_back(input);
                    const bool literal = region.at(input).name == "constant";
                    launch.storage.push_back(
                        {input, literal ? AddressSpace::Constant : AddressSpace::Global}
                    );
                }
            }
            launch.storage.push_back(
                {member, escaping.contains(member) ? AddressSpace::Global : AddressSpace::Private}
            );
            // Explicit schedule edges can cross the block boundary. A token
            // does not occupy a tensor input slot or a GPU address space.
            for (const Id pred : term.dependencies)
                depend(pred);
            for (const Id pred : predecessors[index]) {
                const auto& op = region.at(pred);
                if (!op.barrier
                    && (op.name == "argument" || op.name == "constant" || op.name == "parameter"))
                    continue;
                depend(pred);
            }
        }
        cooperate(launch, root);
    }
    return result;
}

} // namespace proofline::transformation::tensor_ir
