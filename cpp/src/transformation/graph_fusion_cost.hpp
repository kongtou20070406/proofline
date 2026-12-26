#pragma once

#include "bound_types.hpp"
#include "graph_fusion_kernels.hpp"

namespace proofline::transformation::graph_fusion {

// A binding denotes host ownership extending a value's physical lifetime.
// The cost model never inspects the syntax that produced this information.
using LocalBindings = std::unordered_map<Id, std::string_view>;

[[nodiscard]] std::string
arithmetic_dtype(const Terms&, const Options&, Id result, std::span<const Id> inputs = {});
[[nodiscard]] std::string arithmetic_dtype(
    const Options&,
    const semantics::ValueType& result,
    std::span<const semantics::ValueType* const> inputs
);

[[nodiscard]] std::optional<kernels::LaunchShape> static_shape(const semantics::ValueType&);

[[nodiscard]] inline std::optional<kernels::LaunchShape>
static_shape(const semantics::Term& input) {
    return static_shape(input.type);
}

// Feasibility can use less information than timing. An empty launch shape
// requests a dynamic guard; nullopt means the known axes preclude a launch.
[[nodiscard]] std::optional<kernels::LaunchShape>
kernel_shape(const semantics::ValueType&, kernels::KernelFamily);
[[nodiscard]] std::optional<kernels::LaunchShape>
kernel_shape(const semantics::ValueType&, const kernels::KernelProgram&);

[[nodiscard]] inline std::optional<kernels::LaunchShape>
kernel_shape(const semantics::Term& input, kernels::KernelFamily family) {
    return kernel_shape(input.type, family);
}

[[nodiscard]] inline std::optional<kernels::LaunchShape>
kernel_shape(const semantics::Term& input, const kernels::KernelProgram& program) {
    return kernel_shape(input.type, program);
}

// Price reference and generated schedules on the same input/output cut.
// A symbolic extent can supply a launch count, but never a timing sample.
class Pricing {
public:
    Pricing(
        const Terms& terms,
        const Options& options,
        const LocalBindings* locals = nullptr,
        const BoundTypes* bound = nullptr
    )
        : terms_(terms),
          options_(options),
          locals_(locals),
          bound_(bound),
          target_(options.target ? *options.target : machine::nominal(options.dtype)) {}

    [[nodiscard]] const semantics::ValueType&
    type(Id id) const {
        return bound_ ? bound_->type(id) : operand_type(terms_, id);
    }

    [[nodiscard]] std::optional<double> local_peak(std::span<const Id> in_execution_order) const;
    [[nodiscard]] std::optional<machine::Cost> original(std::span<const Id>) const;
    [[nodiscard]] std::optional<machine::Cost>
    emitted(const Launch&, std::span<const Id> outputs = {}) const;
    [[nodiscard]] std::optional<machine::Cost> sequence(
        const std::vector<Launch>& launches,
        std::span<const Id> before = {},
        std::span<const Id> after = {}
    ) const;
    [[nodiscard]] std::optional<machine::Cost> mixed(const Candidate&) const;

private:
    const Terms& terms_;
    const Options& options_;
    const LocalBindings* locals_;
    const BoundTypes* bound_;
    const machine::Target& target_;

    struct Stage {
        Id result;
        std::span<const Id> inputs;
        double workspace{};
    };

    struct Tile {
        const kernels::Guard& guard;
        const Launch& launch;
    };

    [[nodiscard]] std::optional<double> peak(const std::vector<Stage>&) const;
    [[nodiscard]] std::optional<double> size(Id) const;
    [[nodiscard]] std::optional<machine::Cost>
    execution(const Launch&, std::span<const Id> outputs = {}) const;
    [[nodiscard]] std::optional<machine::Cost>
        prepare(machine::Cost, std::span<const Launch>) const;
    [[nodiscard]] std::optional<machine::Cost>
    product(const semantics::Term&, std::optional<Tile> = {}) const;
};

} // namespace proofline::transformation::graph_fusion
