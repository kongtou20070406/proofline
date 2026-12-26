#include "emit_library.hpp"

#include <stdexcept>

namespace proofline::kernels {

std::string_view
library_epilogue_symbol(const KernelProgram& program) {
    if (program.family != KernelFamily::Gemm
        || !program.bias
        || program.input_count != 3
        || program.program.size() != 1)
        return {};
    const Instruction& activation = program.program.front();
    if (activation.inputs.size() != 1
        || activation.inputs.front() != 0
        || (activation.op != Op::GeluTanh && activation.op != Op::Relu))
        return {};
    return "torch._addmm_activation";
}

bool
supports_library_epilogue(const KernelProgram& program, std::string_view dtype) {
    if (library_epilogue_symbol(program).empty())
        return false;
    // The CUDA provider exposes the tanh approximation, never erf-GELU.
    // Reduced-precision GELU rounds at a different point than the two
    // eager calls. ReLU commutes with the conversion to storage precision.
    if (program.program.front().op == Op::GeluTanh)
        return dtype == "fp32";
    return dtype == "fp32" || dtype == "fp16" || dtype == "bf16";
}

namespace emission {
std::string
library_epilogue(
    const KernelProgram& program,
    const std::string& key,
    LibraryMode mode,
    std::optional<std::size_t> rank,
    FixedProduct product
) {
    if (library_epilogue_symbol(program).empty())
        throw std::invalid_argument("Expected a biased GEMM with a supported library epilogue");
    const bool gelu = program.program.front().op == Op::GeluTanh;
    const std::string rhs = program.transpose_b ? "w.t()" : "w";
    const bool prepared = mode == LibraryMode::Prepared;
    const std::string activation = gelu ? ", use_gelu=True)" : ")";
    std::string source = "\ndef _launch_" + key + "(args: tuple[torch.Tensor, ...])";
    if (prepared) {
        source += " -> tuple[torch.Tensor, Callable[[tuple[torch.Tensor, ...]], torch.Tensor]]:\n";
        if (rank != 2)
            source += "    x, w, _ = args\n";
    } else
        source += " -> torch.Tensor:\n    x, w, b = args\n";
    if (mode == LibraryMode::Direct) {
        // ATen's CPU implementation computes erf-GELU, its CUDA empty-K
        // shortcut returns the unactivated bias, and both AutocastCUDA
        // dispatch and the derivative belong to the public operators.
        const std::string weight = program.transpose_b ? "w" : "w.t()";
        const std::string linear = "torch.nn.functional.linear(x, " + weight + ", b)";
        const std::string fallback =
            gelu ? "torch.nn.functional.gelu(" + linear + ", approximate='tanh')"
                 : "torch.relu(" + linear + ")";
        source += "    if (_addmm_activation is None or not x.is_cuda or not x.numel()\n"
                  "            or torch.is_grad_enabled() or torch.is_autocast_enabled()):\n"
                  "        return "
                  + fallback
                  + "\n";
    }
    const auto emit = [&](const std::string& indent, const std::string& expression) -> void {
        // The cached callable closes over geometry, never tensor values.
        if (prepared)
            source += indent
                      + "def run(values: tuple[torch.Tensor, ...]) -> torch.Tensor:\n"
                      + indent
                      + "    x, w, b = values\n"
                      + indent
                      + "    return "
                      + expression
                      + "\n"
                      + indent
                      + "return run(args), run\n";
        else
            source += indent + "return " + expression + "\n";
    };
    if (!rank)
        source += "    if x.ndim == 2:\n";
    if (!rank || rank == 2)
        emit(rank ? "    " : "        ", "_addmm_activation(b, x, " + rhs + activation);
    if (rank != 2) {
        const std::string columns = product.n             ? std::to_string(*product.n)
                                    : program.transpose_b ? "w.shape[0]"
                                                          : "w.shape[1]";
        const std::string width = product.k ? std::to_string(*product.k) : "k";
        if (!product.k)
            source += "    k = x.shape[-1]\n";
        source += "    shape = (*x.shape[:-1], " + columns + ")\n";
        emit(
            "    ",
            "_addmm_activation(b, x.reshape(-1, "
                + width
                + "), "
                + rhs
                + activation
                + ".view(shape)"
        );
    }
    return source;
}
} // namespace emission
} // namespace proofline::kernels
