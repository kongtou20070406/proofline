#include "emission_internal.hpp"
#include "scalar_expression.hpp"
#include "sfu_approx_emit.hpp"

#include <algorithm>

namespace proofline::kernels::emission {

std::string
cuda_prelude(bool reductions) {
    // Header-free NVRTC kernels also run on hosts with a runtime-only CUDA install.
    std::string source = R"CUDA(
_cuda_storage: str = r"""
#if PRECISION == 32
using scalar = float;
__device__ float decode(float x) { return x; }
__device__ float encode(float x) { return x; }
#define EPS 1.1920928955078125e-7f
#elif PRECISION == 16
using scalar = unsigned short;
__device__ float decode(scalar x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
}
__device__ scalar encode(float x) {
    scalar y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
#define EPS 0.0009765625f
#else
using scalar = unsigned short;
__device__ float decode(scalar x) { return __uint_as_float((unsigned)x << 16); }
__device__ scalar encode(float x) {
    scalar y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
#define EPS 0.0078125f
#endif
__device__ float rounded(float x) { return decode(encode(x)); }
"""
)CUDA";
    if (reductions)
        source += cuda_graph_reduction();
    return source;
}

std::string
cuda_graph_reduction() {
    return R"CUDA(_cuda_reduction: str = r"""
template<bool Max, int Pass=0>
__device__ float reduce(float x) {
    __shared__ float partial[32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float t = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, t) : x + t;
    }
    if ((tid & 31) == 0) partial[tid / 32] = x;
    __syncthreads();
    if (tid < 32) {
        x = tid < blockDim.x / 32 ? partial[tid] : (Max ? -__int_as_float(0x7f800000) : 0.f);
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            float t = __shfl_down_sync(0xffffffff, x, d);
            x = Max ? fmaxf(x, t) : x + t;
        }
        if (tid == 0) partial[0] = x;
    }
    __syncthreads();
    return partial[0];
}
"""
)CUDA";
}

namespace {

std::string
values(const KernelProgram& kernel, const std::string& indent, const Addressing& addressing) {
    // Round at each eager-visible scalar operation. A GEMM epilogue receives
    // the product in slot zero. Normalization consumes affine parameters last.
    const std::string sep = ";\n" + indent;
    std::string code;
    if (kernel.family == KernelFamily::Gemm) {
        const std::string bias =
            addressing.mapped(2) ? addressing.offset(2, Backend::Cuda, "col") : "col";
        code = kernel.bias ? "float v0 = rounded(acc[s] + decode(x2[" + bias + "]))"
                           : "float v0 = rounded(acc[s])";
        code += sep;
    } else {
        const std::size_t inputs = kernel.input_count - kernel.affine_inputs();
        for (std::size_t i = 0; i < inputs; ++i) {
            const std::string id = std::to_string(i);
            const auto& broadcasts = kernel.broadcast_inputs;
            const std::string index = addressing.mapped(i)
                                          ? addressing.offset(i, Backend::Cuda, "idx")
                                      : std::ranges::find(broadcasts, i) == broadcasts.end()
                                          ? "idx"
                                          : "(idx / span_" + id + ") % n_" + id;
            code += "float v" + id + " = decode(x" + id + "[" + index + "])" + sep;
        }
    }
    std::size_t slot = kernel.input_count;
    for (const Instruction& ins : kernel.program) {
        const std::size_t idx = slot++;
        const std::string id = std::to_string(idx);
        const sfu_approx::Plan* approx =
            kernel.approx_sfu ? sfu_approx::lookup(ins.op) : nullptr;
        const std::string expr =
            approx ? sfu_approx::emit_cuda(
                         *approx,
                         "v" + std::to_string(ins.inputs.at(0)),
                         "_a" + id + "_",
                         code,
                         sep
                     )
                   : scalar_expression<Backend::Cuda>(ins);
        if (comparison(ins.op))
            code += "bool v" + id + " = " + expr + sep;
        else
            code += "float v" + id + " = rounded(" + expr + ")" + sep;
    }
    return code + "float value = v" + std::to_string(kernel.program.empty() ? 0 : slot - 1) + ";";
}

std::string
signature(const KernelProgram& kernel, const std::string& dims) {
    std::string code = "\nextern \"C\" __global__ void region(";
    for (std::size_t i = 0; i < kernel.input_count; ++i)
        code += "const scalar* x" + std::to_string(i) + ", ";
    return code + "scalar* out" + dims + ") {";
}

struct Region {
    std::string body;
    std::string setup;
    std::string arguments;
};

// Keep C++ parameters and host-side scalar arguments in the same order.
// The dispatcher checks the broadcast domain before computing these spans.
struct Broadcast {
    std::string parameters;
    std::string arguments;

    Broadcast(const KernelProgram& kernel, const Addressing& addressing) {
        for (const std::size_t index : kernel.broadcast_inputs) {
            if (addressing.mapped(index))
                continue;
            const std::string id = std::to_string(index);
            parameters += ", int span_" + id + ", int n_" + id;
            arguments += " _span(args[0], args[" + id + "]), args[" + id + "].numel(),";
        }
    }
};

Region
pointwise(const KernelProgram& kernel, const Addressing& addressing) {
    const Broadcast broadcast(kernel, addressing);
    const bool mapped = !addressing.shape.empty();
    const std::string size = mapped ? std::to_string(addressing.elements) : "n";
    return {
        signature(kernel, (mapped ? "" : ", int n") + broadcast.parameters)
            + R"CUDA(
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= )CUDA"
            + size
            + R"CUDA() return;
    )CUDA"
            + values(kernel, "    ", addressing)
            + "\n    out["
            + addressing.store_offset(Backend::Cuda, "idx")
            + R"CUDA(] = encode(value);
}
)CUDA",
        mapped ? "" : "    n: int = x.numel()\n",
        (mapped ? addressing.shape + ", (" : "tuple(x.shape), (n,")
            + broadcast.arguments
            + "), ("
            + size
            + " + block - 1) // block, block)"
    };
}

Region
reduction(
    const KernelProgram& kernel,
    std::optional<std::size_t> fixed_width,
    const Addressing& addressing,
    bool dynamic_epsilon
) {
    const Broadcast broadcast(kernel, addressing);
    const bool mapped = !addressing.shape.empty();
    fixed_width = addressing.row_width(kernel, fixed_width);
    const bool softmax = kernel.family == KernelFamily::Softmax;
    const bool centered = kernel.family == KernelFamily::LayerNorm;
    const std::string initial = softmax ? "-__int_as_float(0x7f800000)" : "0.f";
    std::string setup;
    std::string update;
    std::string post;
    if (softmax) {
        update = "acc = fmaxf(acc, value);";
        post = R"CUDA(float maximum = reduce<true>(acc);
    float total = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        row[j] = expf(row[j] - maximum);
        total += row[j];
    }
    float inv = 1.f / reduce<false>(total);)CUDA";
    } else {
        const std::string epsilon = dynamic_epsilon  ? "epsilon"
                                    : kernel.epsilon ? scalar(*kernel.epsilon) + "f"
                                    : centered       ? "1e-5f"
                                                     : "EPS";
        if (centered) {
            // Shift before summation for rows with a large common offset.
            // Load the first element directly, or reuse the prefix result
            // from shared memory rather than recomputing a fused expression.
            if (kernel.program.empty()) {
                const std::string start =
                    addressing.mapped(0) ? addressing.offset(0, Backend::Cuda, "start") : "start";
                setup = "    float anchor = decode(x0[" + start + "]);\n";
                update = "row[j] -= anchor;\n        acc += row[j];";
            } else {
                post = R"CUDA(__syncthreads();
    float anchor = row[0];
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        acc += row[j] - anchor;
    )CUDA";
            }
            // Reuse the row in shared memory. Distinct reduce specializations
            // keep a fast warp from overwriting the first pass's partial[0]
            // while another warp is still loading the mean.
            post += R"CUDA(float mean = reduce<false>(acc) / width;
    acc = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        )CUDA";
            post +=
                kernel.program.empty() ? "row[j] -= mean;" : "row[j] = (row[j] - anchor) - mean;";
            post += R"CUDA(
        acc += row[j] * row[j];
    }
    )CUDA";
        } else {
            update = "acc += value * value;";
        }
        const std::string sum = centered ? "reduce<false, 1>(acc)" : "reduce<false>(acc)";
        post += "float inv = rsqrtf(" + sum + " / width + " + epsilon + ");";
    }
    const auto affine = [&](std::size_t port) -> std::string {
        const std::string index =
            addressing.mapped(port) ? addressing.offset(port, Backend::Cuda, "(start + j)") : "j";
        return "decode(x" + std::to_string(port) + "[" + index + "])";
    };
    std::string output = "row[j] * inv";
    if (kernel.weighted())
        output += " * " + affine(kernel.input_count - kernel.affine_inputs());
    if (kernel.shifted())
        output += " + " + affine(kernel.input_count - 1);
    // At most 8192 floats in the single-block plan. NVRTC can allocate
    // this row statically and drop both the width slot and dynamic scratch.
    const std::string width = fixed_width ? std::to_string(*fixed_width) : "width";
    const std::string storage =
        fixed_width ? "\n    constexpr int width = " + width + ";\n    __shared__ float row[width];"
                    : "\n    extern __shared__ float row[];";
    return {
        signature(
            kernel,
            (fixed_width ? "" : ", int width")
                + broadcast.parameters
                + (dynamic_epsilon ? ", float epsilon" : "")
        )
            + storage
            + "\n    unsigned start = blockIdx.x * width;\n"
            + setup
            + "    float acc = "
            + initial
            + R"CUDA(;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        unsigned idx = start + j;
        )CUDA"
            + values(kernel, "        ", addressing)
            + "\n        row[j] = value;"
            + (update.empty() ? "" : "\n        " + update)
            + R"CUDA(
    }
    )CUDA"
            + post
            + R"CUDA(
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        out[)CUDA"
            + addressing.store_offset(Backend::Cuda, "(start + j)")
            + "] = encode("
            + output
            + R"CUDA();
}
)CUDA",
        fixed_width ? "" : "    width: int = x.shape[-1]\n",
        (mapped ? addressing.shape : "tuple(x.shape)")
            + ", ("
            + (fixed_width ? "" : "width,")
            + broadcast.arguments
            + "), "
            + (mapped ? std::to_string(addressing.elements / *fixed_width)
                      : "x.numel() // " + width)
            + ",\n                     32 * warps"
            + (fixed_width ? "" : ", shared_bytes=width * 4")
            + (dynamic_epsilon ? ", scalar=float(args[-1])" : "")
            + ")"
    };
}

// The contiguous physical axis can differ from both the logical tile
// columns and the last axis of a transposed view. Load along the cheaper
// stride; the shared tile, not the global memory transaction, transposes.
bool
column_major(const Addressing& addressing, std::size_t port, bool transpose) {
    if (!addressing.mapped(port))
        return transpose;
    const InputMap& map = addressing.ports[port];
    for (std::size_t i = map.shape.size() - 1; i > 0; --i) {
        if (map.shape[i - 1] > 1)
            return transpose ? map.strides.back() < map.strides[i - 1]
                             : map.strides[i - 1] < map.strides.back();
    }
    return transpose;
}

Region
gemm(const KernelProgram& kernel, const Addressing& addressing, FixedProduct product) {
    // Flatten tile coordinates to avoid grid-y overflow for tall matrices.
    const bool transpose_a_tile = column_major(addressing, 0, false);
    const bool transpose_b_tile = column_major(addressing, 1, kernel.transpose_b);
    const std::string a_col = transpose_a_tile ? "(base + y)" : "(base + tx)";
    const std::string b_col = transpose_b_tile ? "b_col" : "col";
    const std::string a_index = addressing.mapped(0)
                                    ? addressing.matrix(0, Backend::Cuda, "row", a_col)
                                    : "row*k + base + tx";
    std::string b_index = kernel.transpose_b ? "b_col * k + b_row" : "b_row * n + col";
    if (addressing.mapped(1))
        b_index = addressing.matrix(
            1,
            Backend::Cuda,
            kernel.transpose_b ? b_col : "b_row",
            kernel.transpose_b ? "b_row" : b_col
        );
    // At TILE=32 a transposed write steps by 33 banks. At TILE=16,
    // stride 18 visits all even banks for the first half-warp and all
    // odd ones for the second. Leave ordinary row stores contiguous.
    const auto pitch = [](bool transpose_tile) -> std::string {
        return transpose_tile ? "TILE + " + std::to_string(cuda_gemm_bank_words) + "/TILE" : "TILE";
    };
    const std::string a_load =
        transpose_a_tile
            ? "unsigned row = first + tx;\n            a[tx][y] = row < m && base + y < k"
            : "unsigned row = first + y;\n            a[y][tx] = row < m && base + tx < k";
    const std::string b_load =
        transpose_b_tile
            ? "unsigned b_row = base + tx, b_col = first_col + y;\n"
              "            b[tx][y] = b_row < k && b_col < n"
            : "unsigned b_row = base + y;\n            b[y][tx] = b_row < k && col < n";
    const std::string dim = kernel.transpose_b ? "0" : "1";
    const std::string n = product.n ? std::to_string(*product.n) : "n";
    const std::string k = product.k ? std::to_string(*product.k) : "k";
    std::string parameters = ", int m";
    std::string arguments = "(m";
    std::string constants;
    if (product.n)
        constants += "\n    constexpr int n = " + n + ";";
    else {
        parameters += ", int n";
        arguments += ", n";
    }
    if (product.k)
        constants += "\n    constexpr int k = " + k + ";";
    else {
        parameters += ", int k";
        arguments += ", k";
    }
    arguments += product.n && product.k ? ",)" : ")";
    std::string setup;
    if (!product.k)
        setup += "    k: int = x.shape[-1]\n";
    setup += "    m: int = x.numel() // " + k + "\n";
    if (!product.n)
        setup += "    n: int = args[1].shape[" + dim + "]\n";
    return {
        signature(kernel, parameters)
            + constants
            + "\n    __shared__ float a[TILE]["
            + pitch(transpose_a_tile)
            + "];"
            + "\n    __shared__ float b[TILE]["
            + pitch(transpose_b_tile)
            + "];"
            + R"CUDA(
    unsigned tiles_n = (n + TILE - 1u) / TILE;
    unsigned first = blockIdx.x / tiles_n * TILE;
    unsigned tx = threadIdx.x % TILE;
    unsigned ty = threadIdx.x / TILE;
    unsigned first_col = blockIdx.x % tiles_n * TILE;
    unsigned col = first_col + tx;
    float acc[TILE/8] = {};
    for (unsigned base = 0; base < k; base += TILE) {
        #pragma unroll
        for (int s = 0; s < TILE/8; ++s) {
            unsigned y = ty + 8*s;
            )CUDA"
            + a_load
            + " ? decode(x0["
            + a_index
            + R"CUDA(]) : 0.f;
            )CUDA"
            + b_load
            + " ? decode(x1["
            + b_index
            + R"CUDA(]) : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < TILE; ++t)
            #pragma unroll
            for (int s = 0; s < TILE/8; ++s)
                acc[s] = fmaf(a[ty + 8*s][t], b[t][tx], acc[s]);
        __syncthreads();
    }
    #pragma unroll
    for (int s = 0; s < TILE/8; ++s) {
        unsigned row = first + ty + 8*s;
        if (row < m && col < n) {
            )CUDA"
            + values(kernel, "            ", addressing)
            + R"CUDA(
            out[row*n + col] = encode(value);
        }
    }
}
)CUDA",
        setup + "    grid: int = ((m + block - 1) // block) * ((" + n + " + block - 1) // block)\n",
        "(*x.shape[:-1], " + n + "), " + arguments + ", grid, 8 * block, tile=block)"
    };
}

std::string
launcher(
    const KernelProgram& kernel,
    const std::string& key,
    LaunchMode mode,
    std::optional<std::size_t> fixed_width,
    const Addressing& addressing,
    FixedProduct product,
    bool dynamic_epsilon
) {
    const bool prepared = mode == LaunchMode::Prepared;
    const bool row = kernel.family == KernelFamily::Softmax
                     || kernel.family == KernelFamily::RmsNorm
                     || kernel.family == KernelFamily::LayerNorm;
    const Region region = row ? reduction(kernel, fixed_width, addressing, dynamic_epsilon)
                          : kernel.family == KernelFamily::Gemm ? gemm(kernel, addressing, product)
                                                                : pointwise(kernel, addressing);
    const std::string name = "_cuda_" + key;
    const std::string prelude = row ? "_cuda_storage + _cuda_reduction" : "_cuda_storage";
    // The CUDA driver sees a flat allocation. The kernel writes the final
    // physical order, so only the result metadata changes at the boundary.
    const bool permuted = !addressing.strides.empty() && kernel.family != KernelFamily::Gemm;
    const std::string view =
        permuted ? ".as_strided(" + addressing.shape + ", " + addressing.strides + ")" : "";
    std::string call = prepared ? "_cuda_prepare(source, " : "_cuda_run(source, ";
    call += (dynamic_epsilon ? "args[:-1], " : "args, ") + region.arguments;
    if (prepared && permuted)
        call = "    out, run = "
               + call
               + "\n    return out"
               + view
               + ", lambda values: run(values)"
               + view
               + "\n";
    else
        call = "    return " + call + view + "\n";
    return "\n"
           + name
           + ": str = "
           + prelude
           + " + r\"\"\""
           + region.body
           + "\"\"\"\n\n\n"
           + "def _launch_"
           + key
           + "(args: "
           + launch_arguments(kernel.input_count, dynamic_epsilon)
           + ", block: int, warps: int) -> "
           + (prepared ? "_CudaPrepared" : "torch.Tensor")
           + ":\n    source: str = "
           + name
           + (addressing.shape.empty() || kernel.family == KernelFamily::Gemm
                  ? "\n    x: torch.Tensor = args[0]\n"
                  : "\n")
           + region.setup
           + call;
}

} // namespace

std::string
cuda(const KernelProgram& kernel, const std::string& key) {
    return launcher(kernel, key, LaunchMode::Legacy, {}, Addressing({}), {}, false);
}

std::string
cuda_graph_launcher(
    const KernelProgram& kernel,
    const std::string& key,
    bool direct,
    std::optional<std::size_t> fixed_width,
    std::span<const InputMap> addressing,
    const InputMap& output,
    FixedProduct product,
    bool dynamic_epsilon
) {
    return launcher(
        kernel,
        key,
        direct ? LaunchMode::Direct : LaunchMode::Prepared,
        fixed_width,
        Addressing(addressing, output),
        product,
        dynamic_epsilon
    );
}

std::string
cuda_graph_runtime() {
    return R"PY(
_CudaOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]
_CudaPrepared = tuple[_CudaOutput, Callable[[tuple[torch.Tensor | float, ...]], _CudaOutput]]


def _cuda_context() -> int:
    return int(_cuda_value(_cuda_driver().cuCtxGetCurrent(), "current context"))


def _cuda_stream_handle(index: int) -> int:
    return torch.cuda.current_stream(index).cuda_stream


_cuda_stream = getattr(torch._C, "_cuda_getCurrentRawStream", _cuda_stream_handle)


class _CudaParams(_cuda_threading.local):
    # cuLaunchKernel copies its parameters before returning, but the binding
    # can release the GIL during the call. Each thread owns its pointer slots.
    def __init__(self, count: int, dims: tuple[int, ...], live: bool) -> None:
        self.pointers = (_cuda_ct.c_void_p * count)()
        self.scalars = (_cuda_ct.c_int * len(dims))(*dims)
        self.params = (_cuda_ct.c_void_p * (count + len(dims) + live))(
            *(_cuda_ct.addressof(self.pointers) + i * _cuda_ct.sizeof(_cuda_ct.c_void_p)
              for i in range(count)),
            *(_cuda_ct.addressof(self.scalars) + j * _cuda_ct.sizeof(_cuda_ct.c_int)
              for j in range(len(dims))),
        )
        value = _cuda_ct.c_float() if live else None
        if live:
            self.params[-1] = _cuda_ct.addressof(value)
        self.packet = self.pointers, _cuda_ct.addressof(self.params), value


def _cuda_prepare(
    source: str, args: tuple[torch.Tensor, ...], shape: tuple[int, ...],
    dims: tuple[int, ...], grid: int, threads: int, tile: int = 0, shared_bytes: int = 0,
    *, outputs: int = 1, scalar: float | None = None,
) -> _CudaPrepared:
    # The first call compiles, loads and executes exactly once. The enclosing
    # site owns the device scope and specializes by context, dtype and shapes.
    x: torch.Tensor = args[0]
    paired: bool = outputs == 2
    # _cuda_run supplies the last pointer. For a paired region, insert the
    # first destination immediately before it, preserving the device ABI.
    cold: tuple[torch.Tensor, ...] = (*args, x.new_empty(shape)) if paired else args
    out: torch.Tensor = _cuda_run(source, cold, shape, dims, grid, threads, tile, shared_bytes,
                                  scalar=scalar)
    device: int = x.get_device()
    function: Any = _cuda_functions[_cuda_context(), source, x.dtype, tile][1]
    driver: _CudaModule = _cuda_driver()
    launch: Any = driver.cuLaunchKernel
    stream: Any = driver.CUstream
    ports: range = range(len(args))
    params: _CudaParams = _CudaParams(len(cold) + 1, dims, scalar is not None)

    def warmed(inputs: tuple[torch.Tensor | float, ...]) -> _CudaOutput:
        if paired:
            first: torch.Tensor = inputs[0].new_empty(shape)
        result: torch.Tensor = inputs[0].new_empty(shape)
        current: Any = stream(_cuda_stream(device))
        pointers, address, value = params.packet
        for i in ports:
            pointers[i] = inputs[i].data_ptr()
        if value is not None:
            value.value = inputs[-1]
        if paired:
            pointers[-2] = first.data_ptr()
        pointers[-1] = result.data_ptr()
        status = launch(function, grid, 1, 1, threads, 1, 1, shared_bytes, current, address, 0)
        if status[0] != 0:
            _cuda_value(status, "launch region")
        return (first, result) if paired else result

    return ((cold[-1], out) if paired else out), warmed
)PY";
}

} // namespace proofline::kernels::emission
