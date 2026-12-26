#include "graph_fusion_kernels.hpp"
#include "bound_types.hpp"
#include "projection_cost.hpp"
#include "proofline/semantics/projection.hpp"
#include "proofline/semantics/value_kind.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace proofline::transformation::graph_fusion {
void
schedule_product(Kernel& kernel, const Terms& terms, const Options& options, bool prelude) {
    kernels::KernelProgram& program = kernel.program;
    if (options.backend != kernels::Backend::Triton
        || program.family != kernels::KernelFamily::Gemm)
        return;
    const Id right = kernel.inputs[kernel.inputs.size() - 1 - program.bias];
    const auto& shape = operand_type(terms, right).shape;
    // The logical operand of a prepared projection is still [N,K]. Its
    // physical snapshot is [K,N] and follows the ordinary row-major path.
    const bool source_transposed = program.transpose_b || kernel.prepared_weight.has_value();
    const std::size_t n =
        shape && shape->size() == 2 ? machine::extent((*shape)[source_transposed ? 0 : 1]) : 0;
    const auto left = machine::projection_matrix(operand_type(terms, kernel.inputs.front()));
    const std::size_t m = left ? left->rows : 0;
    program.matrix = kernels::MatrixSchedule::triton(
        m,
        n,
        kernel.effective_dtype(options.dtype),
        program.transpose_b,
        prelude
    );
}

bool
bind_normalization(
    Kernel& kernel,
    const semantics::Normalization& norm,
    const semantics::ValueType& input,
    kernels::KernelFamily family
) {
    // A live final axis maps directly to a dynamic reduction. For a
    // variable multi-axis suffix use linked widths as a candidate domain:
    // the generated binding checks the entire suffix at entry.
    if (!norm.axes || (input.shape && input.shape->size() < norm.axes))
        return false;
    kernels::KernelProgram& program = kernel.program;
    program.normalized_shape = norm.shape;
    if (program.normalized_shape.empty() && norm.axes > 1) {
        if (!input.shape)
            return false;
        program.normalized_shape.resize(norm.axes);
    }
    for (std::size_t i = 0; i < program.normalized_shape.size(); ++i) {
        if (program.normalized_shape[i])
            continue;
        if (!input.shape)
            return false;
        const auto extent = semantics::integer((*input.shape)[input.shape->size() - norm.axes + i]);
        if (!extent || *extent <= 0)
            return false;
        program.normalized_shape[i] = static_cast<std::size_t>(*extent);
    }
    kernel.rank = norm.rank;
    kernel.width = program.width();
    kernel.live_epsilon = norm.live_epsilon;
    const bool layer = family == kernels::KernelFamily::LayerNorm;
    program.family = family;
    program.weight = layer && norm.weight.has_value();
    program.bias = (layer ? norm.bias : norm.weight).has_value();
    program.epsilon = norm.epsilon;
    // PyTorch reduces FP16/BF16/FP32 RMSNorm in FP32. Resolve the
    // default on the physical program; a live epsilon has its own port.
    if (!norm.live_epsilon && !norm.epsilon)
        program.epsilon = layer ? 1e-5 : std::numeric_limits<float>::epsilon();
    return true;
}

namespace {
using kernels::KernelFamily;
using kernels::Op;
using semantics::Id;
using semantics::Term;
using Ids = std::vector<Id>;
using Name = std::string_view;
constexpr Id missing = -1;

bool
pure(const Term& term) {
    return term.effect == semantics::Effect::Pure
           && !term.alias
           && term.writes.empty()
           && term.dependencies.empty()
           && !term.attributes.contains("starred")
           && !term.attributes.contains("unbound_operands");
}

bool
concrete(Name extent) {
    return !extent.empty() && extent.find_first_not_of("0123456789") == Name::npos;
}

// The launcher indexes a peer by (offset / span) % numel. Its varying
// axes must therefore be one contiguous run, ignoring size-one output
// axes. Unknown extents remain subject to the dynamic span computation.
bool
broadcast(const semantics::Shape& output, const semantics::Shape& peer) {
    if (peer.size() > output.size())
        return false;
    bool varying = false, closed = false;
    for (std::size_t i = 0; i < peer.size(); ++i) {
        const Name extent = output[output.size() - peer.size() + i];
        const Name size = peer[i];
        if (!concrete(size))
            continue;
        if (size == "1") {
            if (varying && concrete(extent) && extent != "1")
                closed = true;
        } else {
            if (closed || (concrete(extent) && extent != size))
                return false;
            varying = true;
        }
    }
    return true;
}

// Only transform SSA result IDs into per-kernel slot numbers after all
// edges entering the cut have been assigned an operand.
struct Step {
    Op op;
    Ids operands;
    std::optional<double> literal{};
};

class Lowering {
    const Terms& terms_;
    std::unordered_set<Id> members_;
    Kernel kernel_{{KernelFamily::Pointwise, 0, {}}, {}, {}};
    std::vector<std::pair<Id, Step>> steps_;
    Id product_ = missing;
    Ids affine_;
    std::optional<Id> row_domain_;

    const Term*
    get(Id id) const {
        const auto it = terms_.find(id);
        return it == terms_.end() ? nullptr : it->second;
    }

    Id
    row(const Term& term) {
        kernels::KernelProgram& program = kernel_.program;
        if (term.op == "softmax") {
            const auto axis = semantics::last_axis(term, terms_);
            if (!axis)
                return missing;
            kernel_.rank = axis->rank;
            program.family = KernelFamily::Softmax;
            return axis->input;
        }
        const auto norm = semantics::normalization(term, terms_);
        if (!norm)
            return missing;
        if (norm->domain && norm->input != *norm->domain)
            row_domain_ = norm->domain;
        const Term* activation = get(row_domain_.value_or(norm->input));
        const KernelFamily family =
            term.op == "layer_norm" ? KernelFamily::LayerNorm : KernelFamily::RmsNorm;
        if (!bind_normalization(
                kernel_,
                *norm,
                activation ? activation->type : semantics::ValueType{},
                family
            ))
            return missing;
        if (norm->weight)
            affine_.push_back(*norm->weight);
        if (norm->bias)
            affine_.push_back(*norm->bias);
        return norm->input;
    }

    std::optional<Step>
    pointwise(const Term& term) const {
        const Name op = term.op;
        const semantics::ParameterNames formals = semantics::parameter_names(term.op);
        if (formals.size() >= 2 && formals[1] == "other") {
            const std::optional<std::array<Id, 2>> inputs =
                semantics::binary_operands(terms_, term);
            const std::optional<Op> opcode = kernels::scalar_opcode(op, 2);
            if (!inputs || !opcode)
                return {};
            return Step{*opcode, {(*inputs)[0], (*inputs)[1]}};
        }
        std::array<Id, 3> args;
        if (!semantics::bind_operands(term, args) || args[0] == missing)
            return {};
        if (op == "where") {
            if (args[1] == missing || args[2] == missing)
                return {};
            return Step{Op::Where, {args[0], args[1], args[2]}};
        }
        if (op == "pow") {
            if (semantics::number(terms_, term, args[1], "exponent") != 2.)
                return {};
            return Step{Op::Square, {args[0]}};
        }
        if (op == "gelu") {
            const auto mode = semantics::gelu_mode(term, terms_);
            if (!mode)
                return {};
            return Step{*mode == semantics::GeluMode::Tanh ? Op::GeluTanh : Op::Gelu, {args[0]}};
        }
        if (formals.size() == 2 && formals[1] == "inplace") {
            const auto inplace = semantics::operand(terms_, term, args[1], "inplace");
            if ((!inplace && args[1] != missing)
                || semantics::operator_effect({}, inplace, {}, false) != semantics::Effect::Pure)
                return {};
        } else if (args[1] != missing)
            return {};
        const std::optional<Op> opcode = kernels::scalar_opcode(op, 1);
        if (!opcode)
            return {};
        return Step{*opcode, {args[0]}};
    }

    bool
    tensor(Id id) const {
        if (id == missing)
            return false;
        const Term* term = get(id);
        if (!term)
            return true; // An enclosing scope can supply an untyped capture.
        return semantics::is_tensor_operand(*term);
    }

    bool
    product(const Term& term, Id result, Id bias = missing) {
        if (kernel_.program.family != KernelFamily::Pointwise || !kernel_.inputs.empty())
            return false;
        const std::optional<semantics::Projection> map = semantics::projection(term, terms_);
        if (!map || !tensor(map->input) || !tensor(map->weight))
            return false;
        if (map->bias) {
            if (bias != missing)
                return false;
            bias = *map->bias;
        }
        kernels::KernelProgram& program = kernel_.program;
        program.family = KernelFamily::Gemm;
        program.transpose_b = !map->transpose;
        if (map->matrix_only)
            kernel_.rank = 2;
        // The GEMM ABI consumes the original storage. Each transposed view
        // toggles the address map, including a view of another transpose.
        Id rhs = map->weight;
        while (const Term* right = get(rhs)) {
            const auto transpose = semantics::matrix_transpose(*right, terms_);
            if (!transpose)
                break;
            kernel_.members.push_back(rhs);
            rhs = transpose->input;
            program.transpose_b = !program.transpose_b;
        }
        if (const Term* b = get(rhs); b && b->type.shape && b->type.shape->size() != 2)
            return false;
        kernel_.inputs = {map->input, rhs};
        if (bias != missing) {
            const Term* b = get(bias);
            if (!tensor(bias) || (b && b->type.shape && b->type.shape->size() != 1))
                return false;
            kernel_.inputs.push_back(bias);
            program.bias = true;
        }
        product_ = result;
        kernel_.members.push_back(term.id);
        if (term.id != result)
            kernel_.members.push_back(result);
        return true;
    }

    // A matrix and its epilogue form a single accumulator stream. All other
    // tensor operands must live outside that GEMM, except a column bias.
    bool
    collect(Id root) {
        struct Frame {
            Id id;
            std::optional<Step> emit{};
        };

        std::vector<Frame> stack{{root}};
        std::unordered_set<Id> visited;
        while (!stack.empty()) {
            auto [id, emit] = std::move(stack.back());
            stack.pop_back();
            if (emit) {
                steps_.emplace_back(id, std::move(*emit));
                kernel_.members.push_back(id);
                continue;
            }
            if (!visited.insert(id).second)
                continue;
            if (const auto literal = semantics::number(terms_, id)) {
                steps_.emplace_back(id, Step{Op::Constant, {}, *literal});
                continue;
            }
            const Term* term = get(id);
            if (!tensor(id))
                return false;
            if (!term
                || !members_.contains(id)
                || term->op == "argument"
                || term->op == "parameter"
                || term->op == "member") {
                if (kernel_.program.family == KernelFamily::Gemm)
                    return false;
                kernel_.inputs.push_back(id);
                continue;
            }
            if (!pure(*term))
                return false;
            if (semantics::is_projection(*term)) {
                if (!product(*term, id))
                    return false;
                continue;
            }
            auto step = pointwise(*term);
            if (!step)
                return false;
            if (step->op == Op::Add && step->operands.size() == 2) {
                const auto& operands = step->operands;
                bool folded = false;
                for (std::size_t i : {0, 1}) {
                    const Id input = operands[i], bias = operands[1 - i];
                    const Term* child = get(input);
                    if (child
                        && semantics::is_projection(*child)
                        && members_.contains(input)
                        && tensor(bias)
                        && !members_.contains(bias)) {
                        if (!product(*child, id, bias))
                            return false;
                        folded = true;
                        break;
                    }
                }
                if (folded)
                    continue;
            }
            const auto position = stack.size();
            stack.push_back({id, std::move(step)});
            for (std::size_t index = stack[position].emit->operands.size(); index > 0; --index)
                stack.push_back({stack[position].emit->operands[index - 1]});
        }
        return true;
    }

    bool
    order_inputs(const Term& root) {
        if (kernel_.inputs.empty())
            return false;
        const auto shape = [&](Id id) -> const semantics::Shape* {
            const Term* term = get(id);
            return term && term->type.shape ? &*term->type.shape : nullptr;
        };
        // The first input defines the output iteration domain. For b + x,
        // choose x as the launch base and remap uses, preserving subtraction
        // and comparisons in their source order as well.
        auto& inputs = kernel_.inputs;
        if (kernel_.program.family != KernelFamily::Gemm) {
            const auto priority = [&](Id id) {
                const auto* dims = shape(id);
                // A learned channel vector can have a known shape even
                // when the activation's batch dimensions are still opaque.
                const Term* operand = get(id);
                const bool vector = operand
                                    && (operand->op == "parameter" || operand->op == "member")
                                    && (!dims || dims->size() <= 1);
                return std::tuple{
                    dims && root.type.shape && *dims == *root.type.shape,
                    !vector,
                    dims ? dims->size() : std::size_t{0},
                    dims ? std::ranges::count_if(*dims, [](const auto& d) { return d != "1"; }) : 0
                };
            };
            // A normalization can name a prelude operand's suffix directly.
            // Its tensor must own the launch domain in this case: a smaller
            // broadcast operand would otherwise describe a different row.
            const auto first = row_domain_ ? std::ranges::find(inputs, *row_domain_)
                                           : std::ranges::max_element(inputs, {}, priority);
            if (first == inputs.end())
                return false;
            std::iter_swap(inputs.begin(), first);
            const auto* full = shape(inputs.front());
            for (std::size_t i = 1; i < inputs.size(); ++i) {
                const auto* other = shape(inputs[i]);
                if (full && other) {
                    if (*full == *other)
                        continue;
                    if (!broadcast(*full, *other))
                        return false;
                }
                kernel_.program.broadcast_inputs.push_back(i);
            }
        }
        if (const auto* dims = shape(inputs.front())) {
            if (kernel_.rank && dims->size() != *kernel_.rank)
                return false;
            if (kernel_.program.family == KernelFamily::Gemm && dims->empty())
                return false;
            const auto& suffix = kernel_.program.normalized_shape;
            if (dims->size() < suffix.size())
                return false;
            for (std::size_t i = 0; i < suffix.size(); ++i) {
                const auto& actual = (*dims)[dims->size() - suffix.size() + i];
                if (concrete(actual) && actual != std::to_string(suffix[i]))
                    return false;
            }
        }
        return true;
    }

public:
    Lowering(const Terms& terms, std::span<const Id> members)
        : terms_(terms),
          members_(members.begin(), members.end()) {}

    std::optional<Kernel>
    lower(Id root) {
        const Term* end = get(root);
        if (!end || !pure(*end))
            return {};
        members_.insert(root);
        const bool reduction =
            end->op == "rms_norm" || end->op == "layer_norm" || end->op == "softmax";
        const Id value = reduction ? row(*end) : root;
        if (value == missing || !collect(value) || !order_inputs(*end))
            return {};
        if (reduction) {
            kernel_.members.push_back(root);
            for (const Id parameter : affine_) {
                if (!tensor(parameter))
                    return {};
                kernel_.inputs.push_back(parameter);
            }
        }
        auto& program = kernel_.program;
        program.input_count = kernel_.inputs.size();
        std::unordered_map<Id, std::size_t> slots;
        if (product_ != missing)
            slots.emplace(product_, 0);
        else
            for (std::size_t i = 0; i < kernel_.inputs.size(); ++i)
                slots.emplace(kernel_.inputs[i], i);
        for (const auto& [id, step] : steps_) {
            std::vector<std::size_t> uses;
            uses.reserve(step.operands.size());
            for (Id input : step.operands) {
                const auto slot = slots.find(input);
                if (slot == slots.end())
                    return {};
                uses.push_back(slot->second);
            }
            slots.emplace(id, program.input_count + program.program.size());
            program.program.emplace_back(step.op, std::move(uses), step.literal);
        }
        // Reuse the native emitter's operand typing (tensor/predicate/scalar,
        // reserved ports, argument count) before advertising the alternative.
        kernels::check_program(program);
        return std::move(kernel_);
    }
};
} // namespace

std::optional<Kernel>
lower(const Terms& terms, Id root, std::span<const Id> members) {
    try {
        return Lowering(terms, members).lower(root);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

} // namespace proofline::transformation::graph_fusion
