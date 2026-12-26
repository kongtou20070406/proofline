#include "dispatch_specialization.hpp"
#include "../kernels/emit_library.hpp"
#include "dispatch_regions.hpp"
#include "machine_extent.hpp"

#include <algorithm>

namespace proofline::transformation::deploy::detail {
using graph_fusion::DeviceSite;
using kernels::KernelFamily;
using kernels::emission::InputMap;
using semantics::RefinedType;
using Number = std::optional<std::int64_t>;

static Number
trailing_axis(const RefinedType& facts, std::size_t offset) {
    const auto& shape = facts.type.shape;
    if (shape && shape->size() >= offset)
        return machine::axis_extent((*shape)[shape->size() - offset]);
    if (const auto it = facts.axes.find(-static_cast<std::int64_t>(offset)); it != facts.axes.end())
        return machine::axis_extent(it->second);
    return {};
}

Number
width(const RefinedType& facts) {
    return trailing_axis(facts, 1);
}

ShapeMatch
row_shape(const RefinedType& facts, std::span<const std::size_t> normalized, bool affine) {
    if (normalized.empty())
        return ShapeMatch::Unknown;
    std::optional<std::size_t> rank = facts.rank;
    if (!rank && facts.type.shape)
        rank = facts.type.shape->size();
    if (rank && (*rank < normalized.size() || (affine && *rank != normalized.size())))
        return ShapeMatch::Incompatible;
    bool proven = rank.has_value();
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        const Number actual = trailing_axis(facts, normalized.size() - i);
        if (actual && *actual != static_cast<std::int64_t>(normalized[i]))
            return ShapeMatch::Incompatible;
        proven &= actual.has_value();
    }
    return proven ? ShapeMatch::Proven : ShapeMatch::Unknown;
}

Number
elements(const RefinedType& facts, bool rows) {
    if (!facts.type.shape)
        return {};
    const auto& shape = *facts.type.shape;
    // Product rows are the product of every leading axis. The empty
    // prefix of a vector denotes one row, just as in Linear and matmul.
    if (rows && shape.empty())
        return {};
    std::int64_t value = 1;
    for (std::size_t n = 0; n < shape.size() - rows; ++n) {
        const auto size = machine::axis_extent(shape[n]);
        if (!size || *size > kernels::Guard::max_elements / value)
            return {};
        value *= *size;
    }
    return value;
}

PortFacts::PortFacts(const Analysis& analysis, std::string_view symbol)
    : summary(analysis.summary(symbol)) {
    if (const auto* function = analysis.tensor_function(symbol))
        computation = &function->computation;
}

Evidence
PortFacts::inspect(const graph_fusion::Kernel& kernel, std::size_t port) const {
    Evidence out;
    if (port >= kernel.inputs.size())
        return out;
    const auto input = kernel.inputs[port];
    const auto read = [&](const semantics::Refinements& facts) {
        for (const Id user : kernel.members) {
            const Id use = computation ? computation->origin(user) : user;
            if (const auto it = facts.uses.find({use, input}); it != facts.uses.end())
                return it->second;
        }
        const auto* value = facts.value(input);
        return value ? *value : RefinedType{};
    };
    if (summary) {
        out.invariant = read(summary->invariants);
        out.workload = read(summary->refinements);
    }
    if (computation) {
        const auto* state = computation->state(input);
        const auto* step = computation->step(input);
        const auto* type = state ? &state->type : step ? &step->type : nullptr;
        if (type) {
            // A replaceable parameter's shape is part of the selected
            // workload, not an unconditional fact about future calls.
            auto& value = out.workload;
            if (!value.type.shape)
                value.type.shape = type->shape;
            if (value.type.dtype.empty())
                value.type.dtype = type->dtype;
            if (value.type.device.empty())
                value.type.device = type->device;
            if (value.type.layout.empty())
                value.type.layout = type->layout;
            if (!value.rank && value.type.shape)
                value.rank = value.type.shape->size();
        }
    }
    return out;
}

Evidence
PortFacts::inspect(const DeviceSite& site, std::size_t port) const {
    Evidence out = inspect(site.kernel, port);
    if (site.packed && port == 0) {
        // Adjacent projections multiply the pitch but preserve the number
        // of rows. The logical panel's other facts do not describe the pack.
        out.packed_rows = elements(out.invariant, true);
        out.invariant = {};
        out.invariant.contiguous = true;
        out.workload.contiguous = true;
        out.workload.dense_input_strides.reset();
    }
    return out;
}

namespace {
bool
reachable(const Context& ctx, const PortFacts& ports, const DeviceSite& site) {
    const bool direct = ctx.settings.dispatch == Dispatch::Static;
    const auto& kernel = site.kernel;
    const auto& program = kernel.program;
    auto reject = [&](std::string reason) {
        ctx.unplaced(site.choice_id, std::move(reason));
        return false;
    };
    if (ports.summary) {
        const auto& scope = direct ? ports.summary->refinements : ports.summary->invariants;
        if (!scope.unreachable_blocks.empty()) {
            const auto* fn = ctx.function(ports.summary->symbol);
            if (fn && std::ranges::any_of(fn->terms, [&](const semantics::Term& t) {
                    return scope.unreachable_blocks.contains(t.block)
                           && std::ranges::any_of(kernel.members, [&](Id id) {
                                  return (ports.computation ? ports.computation->origin(id) : id)
                                         == t.id;
                              });
                }))
                return reject("Source predicates make this region unreachable");
        }
    }
    graph_fusion::OperandDomain domain(kernel.effective_dtype(ctx.settings.dtype));
    for (std::size_t n = 0; n < kernel.inputs.size(); ++n) {
        const auto facts = ports.inspect(site, n);
        const auto& value = direct ? facts.workload : facts.invariant;
        const auto& placement =
            direct || ctx.settings.backend == Backend::Auto ? facts.workload.type : value.type;
        if (const auto issue = domain.accept(kernel.inputs[n], placement))
            return reject(issue->reason());
        const auto excluded = [&](std::string reason) {
            return reject("Operand %" + std::to_string(kernel.inputs[n]) + " " + reason);
        };
        if (value.cuda == false || value.none == true || value.tensor == false)
            return excluded("is outside the device tensor domain");
        if (!direct
            && value.contiguous == false
            && program.family != KernelFamily::Pointwise
            && kernel.prepared_weight != kernel.inputs[n])
            return excluded("has a layout unsupported by the launch");
        if (value.type.shape
            && std::ranges::find(*value.type.shape, "0") != value.type.shape->end())
            return excluded("induces an empty launch grid");
        if (!program.normalized_shape.empty()
            && (n == 0 || n >= program.input_count - program.affine_inputs())
            && row_shape(value, program.normalized_shape, n != 0) == ShapeMatch::Incompatible)
            return excluded("has axes incompatible with the normalized shape");
        if (n == 0) {
            if (value.rank && kernel.rank && value.rank != kernel.rank)
                return excluded("has a different rank than the launch domain");
            if (site.guard.max_width && program.normalized_shape.empty()) {
                if (value.rank == 0)
                    return excluded("is scalar and requires no row reduction");
                // One-block reductions require the whole row. A static
                // program with a free trailing axis keeps the library's
                // general reduction instead of truncating a wide input.
                if (direct && !kernel.width && !width(value) && !width(facts.invariant))
                    return excluded("requires a row width for static rendering");
                if (const auto w = width(value);
                    w
                    && (*w > site.guard.max_width || (kernel.width && *w != Number(*kernel.width))))
                    return excluded("has a row width outside the launch domain");
            }
            if (program.family == KernelFamily::Gemm && value.rank == 0)
                return excluded("is missing the contraction axis");
        }
    }
    return true;
}

Tile
select_tile(const DeviceSite& site, const Evidence& first, const Runtime& runtime) {
    const auto family = site.kernel.program.family;
    const auto size = [&](const RefinedType& facts) -> Number {
        if (family == KernelFamily::Pointwise)
            return elements(facts);
        if (family == KernelFamily::Gemm)
            return elements(facts, true);
        if (const auto flattened = site.kernel.program.width())
            return Number(*flattened);
        return site.kernel.width ? Number(*site.kernel.width) : width(facts);
    };

    const auto fixed = site.packed ? first.packed_rows : size(first.invariant);
    const auto preferred = size(first.workload);
    // A masked GEMM tile remains legal when the row count changes, but
    // decode can use only a fraction of a prefill tile. Bind geometry on
    // the same cold miss that already specializes the executable. A static
    // one-shape contract still emits literal launch arguments.
    const bool row = site.guard.max_width != 0;
    const bool product = family == KernelFamily::Gemm;
    const bool variable = runtime.direct
                              ? runtime.triton && product && (runtime.phased || !preferred)
                              : runtime.adaptive || !preferred || row || product || site.rotary;
    const bool dynamic = !fixed && variable && site.guard.buckets.size() > 1;
    const auto limit = fixed ? fixed : preferred;
    if (limit)
        for (const auto& [bound, block, warps] : site.guard.buckets)
            if (*limit <= bound)
                return {block, warps, dynamic};
    return {site.guard.block, site.guard.warps, dynamic};
}

using Dims = std::vector<std::int64_t>;

std::optional<Dims>
concrete(const RefinedType& value) {
    if (!elements(value))
        return {};
    Dims dims;
    for (const auto& axis : *value.type.shape)
        dims.push_back(*machine::axis_extent(axis));
    return dims;
}

bool
dense(const Dims& shape, const Dims& strides) {
    std::int64_t step = 1;
    for (std::size_t n = shape.size(); n-- > 0;) {
        if (shape[n] > 1 && strides[n] != step)
            return false;
        step *= shape[n];
    }
    return true;
}

Dims
row_major(const Dims& shape) {
    Dims result(shape.size());
    std::int64_t step = 1;
    for (std::size_t n = shape.size(); n-- > 0;) {
        result[n] = step;
        step *= shape[n];
    }
    return result;
}

// Align the logical axes once. A repeated row is an ordinary zero-stride
// axis, so combinations of slicing, permutation and broadcast compose.
std::optional<InputMap>
project(const Dims& output, const Dims& input, const Dims& strides) {
    if (input.size() > output.size() || output.empty())
        return {};
    const auto offset = output.size() - input.size();
    InputMap result{output, Dims(output.size())};
    for (std::size_t n = 0; n < input.size(); ++n) {
        if (input[n] == output[offset + n])
            result.strides[offset + n] = strides[n];
        else if (input[n] != 1)
            return {};
    }
    return result;
}

void
layout(KernelCall& call) {
    const auto& site = call.site();
    if (site.rotary)
        return; // The two outputs already use their own live stride ABI.
    const auto& program = call.program;
    const bool product = program.family == KernelFamily::Gemm;
    const auto full = concrete(call.facts.front().workload);
    for (std::size_t n = 0; n < call.count(); ++n) {
        if (call.prepares(n))
            continue; // Preparation supplies the contiguous matrix consumed by the launcher.
        const auto& facts = call.facts[n].workload;
        const auto dims = concrete(facts);
        const auto& strides = facts.dense_input_strides;
        const bool broadcast =
            std::ranges::find(program.broadcast_inputs, n) != program.broadcast_inputs.end();
        const bool affine = dims && strides && dims->size() == strides->size();
        const bool view = affine ? !dense(*dims, *strides)
                                 : facts.contiguous != true
                                       && (facts.contiguous == false
                                           || facts.type.layout == "strided"
                                           || facts.type.layout.starts_with("channels_last")
                                           || (facts.storage
                                               && n < site.kernel.inputs.size()
                                               && *facts.storage != site.kernel.inputs[n]));
        if (view || broadcast) {
            std::optional<InputMap> index;
            if (affine && product) {
                index = InputMap{*dims, *strides};
            } else if (full && dims && (affine || !view)) {
                index = project(*full, *dims, affine ? *strides : row_major(*dims));
            }
            if (index && !index->shape.empty()) {
                if (call.maps.empty())
                    call.maps.resize(call.count());
                call.maps[n] = std::move(*index);
            } else if (view) {
                // A fixed executable must not reinterpret a dynamic view as
                // dense. Canonicalize just this port at the original call.
                call.materialize.push_back(n);
            }
        }
    }
}

std::optional<kernels::emission::RotaryAxes>
rotary_axes(std::span<const Evidence> facts) {
    const auto& full = facts.front().workload.type.shape;
    if (!full || full->empty())
        return {};
    kernels::emission::RotaryAxes axes{full->size()};
    for (std::size_t n = 0; n < axes.inputs.size(); ++n) {
        const auto& shape = facts[n].workload.type.shape;
        if (!shape || shape->size() > axes.rank)
            return {};
        const auto leading = axes.rank - shape->size();
        for (std::size_t i = 0; i < shape->size(); ++i) {
            const auto& dim = (*shape)[i];
            if (n >= 2 && dim == "1")
                continue;
            if (dim.empty() || dim != (*full)[leading + i])
                return {};
            axes.inputs[n].push_back({leading + i, i});
        }
    }
    return axes;
}

} // namespace

KernelCall::KernelCall(const RegionLaunch& source, const PortFacts& ports, const Runtime& runtime)
    : launch(source),
      program(source.site->kernel.program) {
    const auto* summary = ports.summary;
    for (std::size_t i = 0; i < count(); ++i) {
        auto fact = ports.inspect(site(), i);
        facts.push_back(std::move(fact));
    }
    const auto type = [&](std::size_t i) -> const RefinedType& {
        return runtime.direct ? facts[i].workload : facts[i].invariant;
    };
    if (site().guard.max_width) {
        fixed_width = program.width();
        if (!fixed_width)
            fixed_width = site().kernel.width;
        if (!fixed_width)
            fixed_width = width(facts.front().invariant);
        if (!fixed_width && runtime.direct)
            fixed_width = width(facts.front().workload);
    }
    if (program.family == KernelFamily::Gemm) {
        // The first SSA input denotes one logical panel even if several
        // panels share the packed activation at the actual device boundary.
        product.k = width(type(0));
        const auto& weight = type(right()).type.shape;
        if (weight && weight->size() == 2) {
            if (!product.k)
                product.k = machine::axis_extent((*weight)[raw_transpose() ? 1 : 0]);
            product.n = machine::axis_extent((*weight)[raw_transpose() ? 0 : 1]);
        }
        if (!product.n && summary && site().result) {
            const auto& scope = runtime.direct ? summary->refinements : summary->invariants;
            if (const auto* result = scope.value(*site().result))
                product.n = width(*result);
        }
    }
    if (library())
        return; // Torch accepts the factor shapes directly and owns layout adaptation.
    tile = select_tile(site(), facts.front(), runtime);
    if (!site().rotary && elements(type(0))) {
        std::erase_if(program.broadcast_inputs, [&](std::size_t n) {
            return type(0).type.shape == type(n).type.shape;
        });
    }
    const bool pointwise = program.family == KernelFamily::Pointwise;
    const bool dense_inputs = std::ranges::all_of(facts, [](const auto& item) {
        return item.invariant.contiguous == true;
    });
    strided = site().rotary
              || (!runtime.autograd && pointwise && runtime.triton && !runtime.direct
                  && !dense_inputs);
    if (runtime.direct) {
        if (site().rotary) {
            rotary = rotary_axes(facts);
            strided = !rotary;
        }
        if (!runtime.autograd) {
            layout(*this);
            if (summary && site().result && (pointwise || program.family == KernelFamily::RmsNorm)) {
                const auto* value = summary->refinements.value(*site().result);
                if (value && value->dense_input_strides) {
                    const auto shape = concrete(*value);
                    const auto& strides = *value->dense_input_strides;
                    if (shape && shape->size() == strides.size() && !dense(*shape, strides))
                        output = {*shape, strides};
                }
            }
        }
    }
}

std::string
KernelCall::launcher(
    kernels::Backend backend,
    const std::string& key,
    const Runtime& runtime
) const {
    const bool direct = runtime.direct;
    const auto& source = site();
    using kernels::emission::TritonForm;
    if (library()) {
        using kernels::emission::LibraryMode;
        const auto mode = direct              ? LibraryMode::Direct
                          : runtime.generated ? LibraryMode::Prepared
                                              : LibraryMode::Admitted;
        const auto& shape = (direct ? facts.front().workload : facts.front().invariant).type.shape;
        const std::optional<std::size_t> rank = shape ? std::optional{shape->size()} : std::nullopt;
        return kernels::emission::library_epilogue(program, key, mode, rank, product);
    }
    if (source.rotary) {
        if (runtime.autograd && backend == kernels::Backend::Triton)
            return kernels::emission::rotary_autograd_launcher(program, key, direct, rotary);
        return kernels::emission::rotary_launcher(program, key, backend, direct, rotary);
    }
    if (backend == kernels::Backend::Cuda)
        return kernels::emission::cuda_graph_launcher(
            program,
            key,
            direct,
            fixed_width,
            maps,
            output,
            product,
            source.kernel.dynamic_epsilon()
        );
    if (runtime.autograd) {
        return kernels::emission::triton_autograd(
            program,
            key,
            source.kernel.dynamic_epsilon(),
            direct ? kernels::emission::LaunchMode::Direct
                   : kernels::emission::LaunchMode::Prepared,
            fixed_width
        );
    }
    const auto form = source.packed                                   ? TritonForm::PackedGemm
                      : source.kernel.dynamic_epsilon()               ? TritonForm::DynamicNorm
                      : program.family == kernels::KernelFamily::Gemm ? TritonForm::TiledGemm
                                                                      : TritonForm::Standard;
    return kernels::emission::triton_graph_launcher(
        program,
        key,
        form,
        source.prelude ? &*source.prelude : nullptr,
        direct,
        strided,
        fixed_width,
        maps,
        output,
        strided && !direct,
        product,
        direct && tile.dynamic ? std::span<const kernels::LaunchBucket>(source.guard.buckets)
                               : std::span<const kernels::LaunchBucket>{}
    );
}

bool
KernelCall::broadcast() const {
    return !site().rotary && std::ranges::any_of(program.broadcast_inputs, [&](std::size_t n) {
        return maps.empty() || maps.at(n).shape.empty();
    });
}

void
specialize(const Context& ctx, Families& families) {
    std::erase_if(families, [&](Family& family) {
        if (std::ranges::none_of(family.alternatives, [](const Alternative& a) {
                return !a.devices.empty();
            }))
            return false;
        const PortFacts ports(ctx, family.symbol);
        std::erase_if(family.alternatives, [&](const Alternative& variant) {
            return std::ranges::any_of(variant.devices, [&](const auto& device) {
                return !reachable(ctx, ports, *device);
            });
        });
        return family.alternatives.empty();
    });
}

} // namespace proofline::transformation::deploy::detail
