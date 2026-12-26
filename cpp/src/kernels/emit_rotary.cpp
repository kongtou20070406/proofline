#include "emit_rotary.hpp"
#include "scalar_expression.hpp"

namespace proofline::kernels::emission {
namespace {
// Rank and correspondence of the live strides are compile-time facts.
// Keep only the extents which map a flat offset to an axis. Dimension 0
// is the final quotient, so a change of batch needs no extra parameter.
struct RankedAccess {
    std::string signature, coordinates, parameters;
    std::array<std::string, 4> address;

    RankedAccess(const RotaryAxes& shape, bool cuda) {
        const auto parameter = [&](const std::string& name, const std::string& source) {
            signature += ", int " + name;
            parameters += ", " + source;
            return name;
        };
        std::string current = cuda ? "i" : "offsets";
        for (auto axis = shape.rank; axis-- > 0;) {
            const auto idx = std::to_string(axis);
            const auto coord = "axis" + idx;
            const auto line = [&](const std::string& name, const std::string& value) {
                coordinates += cuda ? "    unsigned long long " + name + " = " + value + ";\n"
                                    : "        " + name + " = " + value + "\n";
            };
            if (axis) {
                const auto dim = cuda ? parameter("d" + idx, "args[0].shape[" + idx + "]")
                                      : "DIMS[" + std::to_string(axis - 1) + "]";
                line(coord, current + " % " + dim);
                const auto quotient = "row" + idx;
                line(quotient, current + (cuda ? " / " : " // ") + dim);
                current = quotient;
            } else {
                line(coord, current);
            }
        }
        for (std::size_t n = 0; n < address.size(); ++n) {
            const auto arg = std::to_string(n);
            std::string& offset = address[n];
            for (const auto& [axis, stride] : shape.inputs[n]) {
                const auto dim = std::to_string(stride);
                const auto scale =
                    cuda ? parameter("s" + arg + "_" + dim, "args[" + arg + "].stride(" + dim + ")")
                         : "STEPS[" + arg + "][" + dim + "]";
                if (!offset.empty())
                    offset += " + ";
                offset += "axis" + std::to_string(axis) + " * " + scale;
            }
            if (offset.empty())
                offset = cuda ? "0" : "offsets * 0";
        }
        if (!cuda)
            signature = ", DIMS: tl.constexpr, STEPS: tl.constexpr";
    }
};

// Multi-result pointwise ABI: store the final two values and round each
// intermediate to its observable element precision. Both emitters consume
// the same ordered instructions as the physical planner.
template <Backend backend>
std::string
pair_program(const KernelProgram& kernel) {
    std::string source;
    const auto first = kernel.program.size() - 2;
    for (std::size_t i = 0; i < kernel.program.size(); ++i) {
        const auto expression = scalar_expression<backend>(kernel.program[i]);
        if (i < first) {
            const auto value = slot(kernel.input_count + i);
            if constexpr (backend == Backend::Cuda)
                source += "    float " + value + " = rounded(" + expression + ");\n";
            else {
                source += "        " + value + " = (" + expression + ")\n";
                source += "        "
                          + value
                          + " = "
                          + triton_cast(value, TritonCast::Round, "out_r")
                          + "\n";
            }
        } else if constexpr (backend == Backend::Cuda) {
            source += std::string(i == first ? "    real" : "    imag")
                      + "[i] = encode("
                      + expression
                      + ");\n";
        } else {
            source += std::string("        tl.store(")
                      + (i == first ? "out_r" : "out_i")
                      + " + offsets, "
                      + triton_cast(expression, TritonCast::Store)
                      + ", mask=mask)\n";
        }
    }
    return source;
}

std::string
cuda_rotary(const KernelProgram& program, bool direct, const std::optional<RankedAccess>& ranked) {
    std::string source = R"PY(
_rotary_KEY = _cuda_storage + r"""
extern "C" __global__ void region(
    const scalar* x0, const scalar* x1, const scalar* x2, const scalar* x3,
    scalar* real, scalar* imag, int size)PY";
    if (ranked)
        source += ranked->signature;
    source += R"PY(
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
)PY";
    if (ranked)
        source += ranked->coordinates;
    for (std::size_t n = 0; n < 4; ++n) {
        const auto idx = std::to_string(n);
        source += std::string("    float ")
                  + slot(n)
                  + " = decode(x"
                  + idx
                  + "["
                  + (ranked ? ranked->address[n] : "INDEX" + idx)
                  + "]);\n";
    }
    source += pair_program<Backend::Cuda>(program);
    source += R"PY(}
"""


def _launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int)PY";
    if (!ranked)
        source += ",\n                layout: tuple[_Layout, ...]";
    source += direct ? ") -> tuple[torch.Tensor, torch.Tensor]:\n" : ") -> _CudaPrepared:\n";
    source += "    source: str = _rotary_KEY\n";
    if (!ranked)
        source += R"PY(    for port, (step, run, period, rowstep, wrap) in enumerate(layout):
        row: str = f"(i / {period}u)"
        if wrap:
            row = f"({row} % {wrap}u)"
        address: str = f"{row} * {rowstep}ull + (i % {run}u) * {step}ull"
        source = source.replace("INDEX" + str(port), address)
)PY";
    source += "    size: int = args[0].numel()\n";
    if (direct)
        return source
               + "    real: torch.Tensor = args[0].new_empty(args[0].shape)\n"
               + "    dims = (size"
               + (ranked ? ranked->parameters : "")
               + ",)\n"
               + R"PY(    imag: torch.Tensor = _cuda_run(source, (*args, real), tuple(real.shape), dims,
                                   (size + block - 1) // block, block)
    return real, imag
)PY";
    return source + R"PY(    return _cuda_prepare(source, args, tuple(args[0].shape), (size,),
                         (size + block - 1) // block, block, outputs=2)
)PY";
}

std::string
triton_rotary(
    const KernelProgram& program,
    bool direct,
    const std::optional<RankedAccess>& ranked
) {
    std::string source = R"(    @triton.jit
    def _kernel_KEY(x0, x1, x2, x3, out_r, out_i, size)";
    source += ranked ? ranked->signature : ", LAYOUT: tl.constexpr";
    source += R"(, BLOCK: tl.constexpr):
        simulate_bf16: tl.constexpr = _triton_interpret and out_r.dtype.element_ty == tl.bfloat16
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
)";
    if (ranked)
        source += ranked->coordinates;
    for (int i = 0; i < 4; ++i) {
        const std::string index = std::to_string(i);
        if (!ranked)
            source += triton_offset(index, "        ");
        const auto address = ranked ? ranked->address[i] : "offset_" + index;
        source += "        v"
                  + index
                  + " = tl.load(x"
                  + index
                  + " + "
                  + address
                  + ", mask=mask, other=0.)\n";
        const std::string value = "v" + index;
        source += "        " + value + " = " + triton_cast(value, TritonCast::Load) + "\n";
    }
    source += pair_program<Backend::Triton>(program);
    source = triton_definition(
        std::move(source),
        direct ? LaunchMode::Direct : LaunchMode::Prepared,
        "KEY"
    );
    if (direct)
        source += "\n_bound_KEY: dict = {}\n";
    source += R"(

def _launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int)";
    if (!ranked)
        source += ",\n                layout: tuple[_Layout, ...]";
    source += ") -> ";
    source += direct ? "tuple[torch.Tensor, torch.Tensor]:\n"
                     : "tuple[tuple[torch.Tensor, torch.Tensor], Callable[[tuple[torch.Tensor, "
                       "...]], tuple[torch.Tensor, torch.Tensor]]]:\n";
    if (direct) {
        if (ranked)
            source += "    steps = (args[0].stride(), args[1].stride(), args[2].stride(), "
                      "args[3].stride())\n";
        source += triton_direct_lookup(
            "KEY",
            4,
            ranked ? ", block, warps, steps" : ", block, warps, layout"
        );
        if (ranked)
            source += "    dims = tuple(args[0].shape[1:])\n";
    }
    source += R"(    size: int = args[0].numel()
    grid: tuple[int] = (triton.cdiv(size, block),)
    out_r: torch.Tensor = torch.empty_like(args[0], memory_format=torch.contiguous_format)
    out_i: torch.Tensor = torch.empty_like(out_r)
)";
    const std::string parameters = ranked ? ", dims, steps" : ", layout";
    source += "    compiled = _kernel_KEY[grid](*args, out_r, out_i, size"
              + parameters
              + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n"
                "    run = _triton_runner(compiled, grid[0], args[0].device.index)\n"
                "    if run is None:\n";
    source += direct ? "        return out_r, out_i\n"
                     : "        return (out_r, out_i), lambda values: _launch_KEY(values, block, "
                       "warps, layout)[0]\n";
    source += R"(
    def warmed(args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        r: torch.Tensor = torch.empty_like(args[0], memory_format=torch.contiguous_format)
        i: torch.Tensor = torch.empty_like(r)
        run(args[0], args[1], args[2], args[3], r, i, size)"
              + parameters
              + R"(, block)
        return r, i

)";
    return source
           + (direct ? "    _retain(_bound_KEY, signature, warmed)\n    return out_r, out_i\n"
                     : "    return (out_r, out_i), warmed\n");
}
} // namespace

std::string
rotary_launcher(
    const KernelProgram& program,
    const std::string& shared_key,
    Backend backend,
    bool direct,
    const std::optional<RotaryAxes>& axes
) {
    std::optional<RankedAccess> ranked;
    if (direct && axes)
        ranked.emplace(*axes, backend == Backend::Cuda);
    std::string source = backend == Backend::Cuda ? cuda_rotary(program, direct, ranked)
                                                  : triton_rotary(program, direct, ranked);
    for (auto pos = source.find("KEY"); pos != source.npos;
         pos = source.find("KEY", pos + shared_key.size()))
        source.replace(pos, 3, shared_key);
    return source;
}

} // namespace proofline::kernels::emission
