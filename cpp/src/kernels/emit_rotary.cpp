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

struct RotaryGradTerm {
    bool imag{};
    bool negate{};
    std::size_t factor{};
};

std::string
dedent_four(std::string_view lines) {
    std::string result;
    result.reserve(lines.size());
    while (!lines.empty()) {
        if (lines.starts_with("    "))
            lines.remove_prefix(4);
        const auto end = lines.find('\n');
        if (end == lines.npos) {
            result += lines;
            break;
        }
        result += lines.substr(0, end + 1);
        lines.remove_prefix(end + 1);
    }
    return result;
}

std::string
triton_rotary_autograd(
    const KernelProgram& program,
    bool direct,
    const std::optional<RankedAccess>& ranked
) {
    if (program.input_count != 4 || program.program.size() < 2)
        throw std::invalid_argument("Rotary autograd requires a 4-input 2-output program");

    // Derive exact symbolic VJP terms directly from the 2-output program
    // so every sign convention and operand ordering is handled identically.
    std::array<std::vector<RotaryGradTerm>, 4> terms{};
    const std::size_t first = program.program.size() - 2;
    for (std::size_t out_idx = 0; out_idx < 2; ++out_idx) {
        const Instruction& sum = program.program[first + out_idx];
        if (sum.op != Op::Add && sum.op != Op::Sub)
            throw std::invalid_argument("Rotary autograd expects Add/Sub output instructions");
        for (std::size_t branch = 0; branch < 2; ++branch) {
            const bool neg = sum.op == Op::Sub && branch == 1;
            const std::size_t prod_slot = sum.inputs.at(branch);
            if (prod_slot < program.input_count)
                throw std::invalid_argument("Rotary autograd expects Mul product terms");
            const Instruction& mul = program.program.at(prod_slot - program.input_count);
            if (mul.op != Op::Mul)
                throw std::invalid_argument("Rotary autograd expects Mul product terms");
            const std::size_t a = mul.inputs.at(0);
            const std::size_t b = mul.inputs.at(1);
            if (a >= 4 || b >= 4)
                throw std::invalid_argument("Rotary autograd expects direct input factors");
            terms[a].push_back({out_idx == 1, neg, b});
            terms[b].push_back({out_idx == 1, neg, a});
        }
    }

    // Port q only needs to be saved in ctx and loaded in backward if at least
    // one output port p whose gradient reads q requires grad. For standard
    // RoPE with frozen cos/sin, x0 and x1 are neither saved nor loaded!
    std::array<std::array<bool, 4>, 4> port_reads{};
    for (std::size_t p = 0; p < 4; ++p)
        for (const auto& t : terms[p])
            port_reads[t.factor][p] = true;

    const auto load_cond = [&](std::size_t q, std::string_view prefix) {
        std::string cond;
        for (std::size_t p = 0; p < 4; ++p) {
            if (!port_reads[q][p])
                continue;
            if (!cond.empty())
                cond += " or ";
            cond += std::string(prefix) + std::to_string(p);
        }
        return cond.empty() ? std::string("False") : cond;
    };

    const std::string addr_params = ranked ? ranked->signature : ", LAYOUT: tl.constexpr";

    // 1. Forward Triton kernel
    std::string kernels = R"(    @triton.jit
    def _fwd_rotary_KEY(x0, x1, x2, x3, out_r, out_i, size)" + addr_params
                          + R"(, BLOCK: tl.constexpr):
        simulate_bf16: tl.constexpr = _triton_interpret and out_r.dtype.element_ty == tl.bfloat16
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
)";
    if (ranked)
        kernels += ranked->coordinates;
    for (int i = 0; i < 4; ++i) {
        const std::string index = std::to_string(i);
        if (!ranked)
            kernels += triton_offset(index, "        ");
        const auto address = ranked ? ranked->address[i] : "offset_" + index;
        kernels += "        v" + index + " = tl.load(x" + index + " + " + address
                   + ", mask=mask, other=0.)\n";
        kernels += "        v" + index + " = " + triton_cast("v" + index, TritonCast::Load) + "\n";
    }
    kernels += pair_program<Backend::Triton>(program);

    // 2. Analytic backward Triton kernel
    kernels += R"(
    @triton.jit
    def _bwd_rotary_KEY(
        x0, x1, x2, x3, dr_ptr, di_ptr, dx0, dx1, dx2, dx3, size)"
               + addr_params
               + R"(,
        HAS_DR: tl.constexpr, HAS_DI: tl.constexpr,
        LOAD_0: tl.constexpr, LOAD_1: tl.constexpr, LOAD_2: tl.constexpr, LOAD_3: tl.constexpr,
        NEED_0: tl.constexpr, NEED_1: tl.constexpr, NEED_2: tl.constexpr, NEED_3: tl.constexpr,
        BCAST_0: tl.constexpr, BCAST_1: tl.constexpr, BCAST_2: tl.constexpr, BCAST_3: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        simulate_bf16: tl.constexpr = _triton_interpret and dr_ptr.dtype.element_ty == tl.bfloat16
        offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < size
        if HAS_DR:
            dr = tl.load(dr_ptr + offsets, mask=mask, other=0.0)
            dr = )" + triton_cast("dr", TritonCast::Load, "dr_ptr") + R"(
        else:
            dr = tl.full((BLOCK,), 0.0, tl.float32)
        if HAS_DI:
            di = tl.load(di_ptr + offsets, mask=mask, other=0.0)
            di = )" + triton_cast("di", TritonCast::Load, "dr_ptr") + R"(
        else:
            di = tl.full((BLOCK,), 0.0, tl.float32)
)";
    if (ranked)
        kernels += ranked->coordinates;
    for (int q = 0; q < 4; ++q) {
        const std::string idx = std::to_string(q);
        kernels += "        if LOAD_" + idx + ":\n";
        if (!ranked)
            kernels += triton_offset(idx, "            ");
        const auto address = ranked ? ranked->address[q] : "offset_" + idx;
        kernels += "            v" + idx + " = tl.load(x" + idx + " + " + address
                   + ", mask=mask, other=0.0)\n"
                     "            v" + idx + " = "
                   + triton_cast("v" + idx, TritonCast::Load, "dr_ptr") + "\n";
    }
    for (std::size_t p = 0; p < 4; ++p) {
        const std::string idx = std::to_string(p);
        kernels += "        if NEED_" + idx + ":\n";
        std::string expr;
        for (const auto& t : terms[p]) {
            const std::string g_in = t.imag ? "di" : "dr";
            const std::string piece = g_in + " * v" + std::to_string(t.factor);
            if (expr.empty())
                expr = t.negate ? ("-(" + piece + ")") : piece;
            else
                expr += (t.negate ? " - " : " + ") + piece;
        }
        if (expr.empty())
            expr = "tl.full((BLOCK,), 0.0, tl.float32)";
        kernels += "            g" + idx + " = " + expr + "\n"
                   "            if BCAST_" + idx + ":\n"
                   "                tl.store(dx" + idx + " + offsets, g" + idx + ", mask=mask)\n"
                   "            else:\n"
                   "                tl.store(dx" + idx + " + offsets, "
                   + triton_cast("g" + idx, TritonCast::Store, "dr_ptr") + ", mask=mask)\n";
    }

    kernels += "\n    if _triton_interpret:\n"
               "        _fwd_rotary_KEY = _SimulatedGrid(_fwd_rotary_KEY)\n"
               "        _bwd_rotary_KEY = _SimulatedGrid(_bwd_rotary_KEY)\n";

    std::string source =
        direct ? dedent_four(kernels)
               : "@_triton_definitions.append\ndef _define_KEY() -> None:\n"
                 "    global _fwd_rotary_KEY, _bwd_rotary_KEY\n"
                     + kernels;

    // 3. Forward-only fast path & autograd.Function wrapper
    const std::string layout_param = ranked ? "" : ", layout: tuple[_Layout, ...]";
    const std::string layout_arg = ranked ? "" : ", layout";
    const std::string geom_pass = ranked ? ", dims, steps" : ", layout";

    source += "\n\ndef _reduce_rotary_KEY(grad_full: torch.Tensor, target_shape: tuple[int, ...], target_dtype: torch.dtype) -> torch.Tensor:\n"
              "    if grad_full.shape == target_shape:\n"
              "        return grad_full.to(target_dtype)\n"
              "    lead: int = grad_full.ndim - len(target_shape)\n"
              "    dims: tuple[int, ...] = tuple(range(lead)) + tuple(\n"
              "        lead + i for i, s in enumerate(target_shape) if s == 1 and grad_full.shape[lead + i] != 1\n"
              "    )\n"
              "    reduced: torch.Tensor = grad_full.sum(dim=dims, keepdim=True) if dims else grad_full\n"
              "    return reduced.reshape(target_shape).to(target_dtype)\n";

    source += "\n\ndef _fwd_launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int"
              + layout_param + ") -> tuple[torch.Tensor, torch.Tensor]:\n"
              "    size: int = args[0].numel()\n"
              "    grid: tuple[int] = (triton.cdiv(size, block),)\n";
    if (ranked) {
        source += "    dims = tuple(args[0].shape[1:])\n"
                  "    steps = (args[0].stride(), args[1].stride(), args[2].stride(), args[3].stride())\n";
    }
    source += "    out_r: torch.Tensor = torch.empty_like(args[0], memory_format=torch.contiguous_format)\n"
              "    out_i: torch.Tensor = torch.empty_like(out_r)\n"
              "    _fwd_rotary_KEY[grid](*args, out_r, out_i, size" + geom_pass
              + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n"
              "    return out_r, out_i\n";

    source += "\n\nclass _RotaryAutograd_KEY(torch.autograd.Function):\n"
              "    @staticmethod\n"
              "    def forward(ctx, x0, x1, x2, x3, block: int, warps: int" + layout_param + "):\n"
              "        size: int = x0.numel()\n"
              "        grid: tuple[int] = (triton.cdiv(size, block),)\n";
    if (ranked) {
        source += "        dims = tuple(x0.shape[1:])\n"
                  "        steps = (x0.stride(), x1.stride(), x2.stride(), x3.stride())\n";
    }
    source += "        out_r: torch.Tensor = torch.empty_like(x0, memory_format=torch.contiguous_format)\n"
              "        out_i: torch.Tensor = torch.empty_like(out_r)\n"
              "        _fwd_rotary_KEY[grid](x0, x1, x2, x3, out_r, out_i, size" + geom_pass
              + ", BLOCK=block, num_warps=warps, enable_fp_fusion=False)\n";
    for (std::size_t q = 0; q < 4; ++q) {
        const std::string idx = std::to_string(q);
        std::string req_cond;
        for (std::size_t p = 0; p < 4; ++p) {
            if (!port_reads[q][p])
                continue;
            if (!req_cond.empty())
                req_cond += " or ";
            req_cond += "x" + std::to_string(p) + ".requires_grad";
        }
        source += "        s" + idx + " = x" + idx + " if ("
                  + (req_cond.empty() ? std::string("False") : req_cond) + ") else None\n";
    }
    source += "        ctx.save_for_backward(s0, s1, s2, s3)\n"
              "        ctx.block = block\n"
              "        ctx.warps = warps\n"
              "        ctx.out_shape = x0.shape\n"
              "        ctx.out_dtype = x0.dtype\n"
              "        ctx.in_shapes = (x0.shape, x1.shape, x2.shape, x3.shape)\n"
              "        ctx.in_dtypes = (x0.dtype, x1.dtype, x2.dtype, x3.dtype)\n";
    if (ranked)
        source += "        ctx.dims = dims\n";
    else {
        source += "        ctx.layout = layout\n"
                  "        ctx.in_strides = (x0.stride(), x1.stride(), x2.stride(), x3.stride())\n";
    }
    source += "        return out_r, out_i\n\n"
              "    @staticmethod\n"
              "    def backward(ctx, grad_r, grad_i):\n"
              "        needs = ctx.needs_input_grad\n"
              "        has_dr: bool = grad_r is not None\n"
              "        has_di: bool = grad_i is not None\n"
              "        if (not has_dr and not has_di) or not any(needs[:4]):\n"
              "            return (None, None, None, None, None, None"
              + std::string(ranked ? ")\n" : ", None)\n")
              + "        s0, s1, s2, s3 = ctx.saved_tensors\n"
                "        out_dtype = ctx.out_dtype\n"
                "        dr = grad_r.contiguous() if has_dr else None\n"
                "        if dr is not None and dr.dtype != out_dtype:\n"
                "            dr = dr.to(out_dtype)\n"
                "        di = grad_i.contiguous() if has_di else None\n"
                "        if di is not None and di.dtype != out_dtype:\n"
                "            di = di.to(out_dtype)\n"
                "        ref_g = dr if dr is not None else di\n"
                "        out_shape = ctx.out_shape\n"
                "        in_shapes = ctx.in_shapes\n"
                "        in_dtypes = ctx.in_dtypes\n"
                "        need_0, need_1, need_2, need_3 = bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3])\n"
                "        load_0: bool = " + load_cond(0, "need_") + "\n"
                "        load_1: bool = " + load_cond(1, "need_") + "\n"
                "        load_2: bool = " + load_cond(2, "need_") + "\n"
                "        load_3: bool = " + load_cond(3, "need_") + "\n";
    if (ranked) {
        // Recompute live strides from unpacked saved tensors so saved_tensors_hooks
        // re-striding / CPU offload never causes stale-stride OOB loads.
        source += "        bwd_steps = (\n"
                  "            s0.stride() if s0 is not None else (0,) * len(in_shapes[0]),\n"
                  "            s1.stride() if s1 is not None else (0,) * len(in_shapes[1]),\n"
                  "            s2.stride() if s2 is not None else (0,) * len(in_shapes[2]),\n"
                  "            s3.stride() if s3 is not None else (0,) * len(in_shapes[3]),\n"
                  "        )\n";
    } else {
        source += "        bwd_layout = ctx.layout\n"
                  "        in_strides = ctx.in_strides\n"
                  "        if ((s0 is not None and s0.stride() != in_strides[0])\n"
                  "                or (s1 is not None and s1.stride() != in_strides[1])\n"
                  "                or (s2 is not None and s2.stride() != in_strides[2])\n"
                  "                or (s3 is not None and s3.stride() != in_strides[3])):\n"
                  "            s0 = s0.contiguous() if s0 is not None else None\n"
                  "            s1 = s1.contiguous() if s1 is not None else None\n"
                  "            s2 = s2.contiguous() if s2 is not None else None\n"
                  "            s3 = s3.contiguous() if s3 is not None else None\n"
                  "            bwd_layout = (\n"
                  "                _mapping(out_shape, s0.shape, s0.stride()) if s0 is not None else bwd_layout[0],\n"
                  "                _mapping(out_shape, s1.shape, s1.stride()) if s1 is not None else bwd_layout[1],\n"
                  "                _mapping(out_shape, s2.shape, s2.stride()) if s2 is not None else bwd_layout[2],\n"
                  "                _mapping(out_shape, s3.shape, s3.stride()) if s3 is not None else bwd_layout[3],\n"
                  "            )\n";
    }
    source += "        bcast_0: bool = in_shapes[0] != out_shape\n"
              "        bcast_1: bool = in_shapes[1] != out_shape\n"
              "        bcast_2: bool = in_shapes[2] != out_shape\n"
              "        bcast_3: bool = in_shapes[3] != out_shape\n"
              "        dx0_raw = torch.empty(out_shape, device=ref_g.device, dtype=torch.float32 if bcast_0 else out_dtype) if need_0 else None\n"
              "        dx1_raw = torch.empty(out_shape, device=ref_g.device, dtype=torch.float32 if bcast_1 else out_dtype) if need_1 else None\n"
              "        dx2_raw = torch.empty(out_shape, device=ref_g.device, dtype=torch.float32 if bcast_2 else out_dtype) if need_2 else None\n"
              "        dx3_raw = torch.empty(out_shape, device=ref_g.device, dtype=torch.float32 if bcast_3 else out_dtype) if need_3 else None\n"
              "        size: int = ref_g.numel()\n"
              "        block: int = ctx.block\n"
              "        warps: int = ctx.warps\n"
              "        grid: tuple[int] = (triton.cdiv(size, block),)\n";
    const std::string bwd_call =
        "_bwd_rotary_KEY[grid]("
        "s0 if s0 is not None else ref_g, s1 if s1 is not None else ref_g, "
        "s2 if s2 is not None else ref_g, s3 if s3 is not None else ref_g, "
        "dr if has_dr else ref_g, di if has_di else ref_g, "
        "dx0_raw if need_0 else ref_g, dx1_raw if need_1 else ref_g, "
        "dx2_raw if need_2 else ref_g, dx3_raw if need_3 else ref_g, size"
        + std::string(ranked ? ", ctx.dims, bwd_steps" : ", bwd_layout")
        + ", HAS_DR=has_dr, HAS_DI=has_di, "
          "LOAD_0=load_0, LOAD_1=load_1, LOAD_2=load_2, LOAD_3=load_3, "
          "NEED_0=need_0, NEED_1=need_1, NEED_2=need_2, NEED_3=need_3, "
          "BCAST_0=bcast_0, BCAST_1=bcast_1, BCAST_2=bcast_2, BCAST_3=bcast_3, "
          "BLOCK=block, num_warps=warps, enable_fp_fusion=False)";
    source += "        if ref_g.is_cuda:\n"
              "            with torch.cuda.device(ref_g.device):\n"
              "                " + bwd_call + "\n"
              "        else:\n"
              "            " + bwd_call + "\n"
              "        dx0 = (_reduce_rotary_KEY(dx0_raw, in_shapes[0], in_dtypes[0]) if bcast_0 else dx0_raw) if need_0 else None\n"
              "        dx1 = (_reduce_rotary_KEY(dx1_raw, in_shapes[1], in_dtypes[1]) if bcast_1 else dx1_raw) if need_1 else None\n"
              "        dx2 = (_reduce_rotary_KEY(dx2_raw, in_shapes[2], in_dtypes[2]) if bcast_2 else dx2_raw) if need_2 else None\n"
              "        dx3 = (_reduce_rotary_KEY(dx3_raw, in_shapes[3], in_dtypes[3]) if bcast_3 else dx3_raw) if need_3 else None\n"
              "        return (dx0, dx1, dx2, dx3, None, None"
              + std::string(ranked ? ")\n" : ", None)\n");

    source += "\n\ndef _run_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int"
              + layout_param + ") -> tuple[torch.Tensor, torch.Tensor]:\n"
              "    if torch.is_grad_enabled() and any(t.requires_grad for t in args):\n"
              "        return _RotaryAutograd_KEY.apply(*args, block, warps" + layout_arg + ")\n"
              "    return _fwd_launch_KEY(args, block, warps" + layout_arg + ")\n";

    source += "\n\ndef _launch_KEY(args: tuple[torch.Tensor, ...], block: int, warps: int"
              + layout_param + ") -> ";
    if (direct) {
        source += "tuple[torch.Tensor, torch.Tensor]:\n"
                  "    return _run_KEY(args, block, warps" + layout_arg + ")\n";
    } else {
        source += "tuple[tuple[torch.Tensor, torch.Tensor], Callable[[tuple[torch.Tensor, ...]], tuple[torch.Tensor, torch.Tensor]]]:\n"
                  "    out = _run_KEY(args, block, warps" + layout_arg + ")\n"
                  "    return out, lambda values: _run_KEY(values, block, warps" + layout_arg + ")\n";
    }
    return source;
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

std::string
rotary_autograd_launcher(
    const KernelProgram& program,
    const std::string& shared_key,
    bool direct,
    const std::optional<RotaryAxes>& axes
) {
    std::optional<RankedAccess> ranked;
    if (direct && axes)
        ranked.emplace(*axes, false);
    std::string source = triton_rotary_autograd(program, direct, ranked);
    for (auto pos = source.find("KEY"); pos != source.npos;
         pos = source.find("KEY", pos + shared_key.size()))
        source.replace(pos, 3, shared_key);
    return source;
}

} // namespace proofline::kernels::emission
