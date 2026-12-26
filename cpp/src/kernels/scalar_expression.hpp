#pragma once

#include "emission_internal.hpp"

#include <stdexcept>

namespace proofline::kernels::emission {

[[nodiscard]] inline std::string
slot(std::size_t index) {
    return "v" + std::to_string(index);
}

// One instruction computes in FP32. Its caller rounds the result to the
// tensor type, including in GEMM prologues and epilogues. Keep activation
// formulas here so that selecting a backend never changes the math mode.
// The Triton interpreter needs a different implementation of tanh itself.
template <Backend backend, class Tanh>
[[nodiscard]] std::string
scalar_expression(const Instruction& instruction, const Tanh& tanh) {
    constexpr bool cuda = backend == Backend::Cuda;
    if (instruction.op == Op::Constant) {
        const std::string value = scalar(instruction.literal.value());
        return cuda ? value + "f" : "tl.full((), " + value + ", tl.float32)";
    }

    const std::string x = slot(instruction.inputs.at(0));
    const auto literal = [](const char* value) -> std::string {
        return cuda ? std::string(value) + "f" : value;
    };
    const auto group = [](const std::string& value) -> std::string {
        return cuda ? "(" + value + ")" : value;
    };
    const auto binary = [&](const char* token) -> std::string {
        return group(x + " " + token + " " + slot(instruction.inputs.at(1)));
    };
    const auto unary = [&](const char* device, const char* triton) -> std::string {
        return std::string(cuda ? device : triton) + "(" + x + ")";
    };
    const auto select = [](const std::string& predicate,
                           const std::string& yes,
                           const std::string& no) -> std::string {
        return cuda ? "(" + predicate + " ? " + yes + " : " + no + ")"
                    : "tl.where(" + predicate + ", " + yes + ", " + no + ")";
    };
    switch (instruction.op) {
    case Op::Add:
        return binary("+");
    case Op::Sub:
        return binary("-");
    case Op::Mul:
        return binary("*");
    case Op::Div:
        return binary("/");
    case Op::Gt:
        return binary(">");
    case Op::Ge:
        return binary(">=");
    case Op::Lt:
        return binary("<");
    case Op::Le:
        return binary("<=");
    case Op::Eq:
        return binary("==");
    case Op::Ne:
        return binary("!=");
    case Op::Neg:
        // Triton lowers unary minus to 0 - x, which maps +0 to +0.
        return cuda ? "(-" + x + ")" : "-1.0 * " + x;
    case Op::Abs:
        return unary("fabsf", "tl.abs");
    case Op::Square:
        return group(x + " * " + x);
    case Op::Sqrt:
        return unary("sqrtf", "tl.sqrt_rn");
    case Op::Rsqrt:
        return unary("rsqrtf", "tl.rsqrt");
    case Op::Exp:
        return unary("expf", "tl.exp");
    case Op::Log:
        return unary("logf", "tl.log");
    case Op::Sin:
        return unary("sinf", "tl.sin");
    case Op::Cos:
        return unary("cosf", "tl.cos");
    case Op::Tanh:
        return tanh(x);
    case Op::Sigmoid:
        return cuda ? "(1.0f / (1.0f + expf(-" + x + ")))" : "tl.sigmoid(" + x + ")";
    case Op::Silu:
        return cuda ? "(" + x + " / (1.0f + expf(-" + x + ")))" : x + " * tl.sigmoid(" + x + ")";
    case Op::Gelu:
    case Op::GeluTanh: {
        std::string centered_cdf;
        if (instruction.op == Op::GeluTanh) {
            const std::string cube = "(" + x + " * " + x + " * " + x + ")";
            centered_cdf = tanh(
                literal("0.7978845608028654")
                + " * ("
                + x
                + " + "
                + literal("0.044715")
                + " * "
                + cube
                + ")"
            );
        } else {
            centered_cdf = std::string(cuda ? "erff(" : "tl.erf(")
                           + x
                           + " * "
                           + literal("0.7071067811865476")
                           + ")";
        }
        return group(
            literal("0.5") + " * " + x + " * (" + literal("1.0") + " + " + centered_cdf + ")"
        );
    }
    case Op::Relu:
    case Op::Relu6:
    case Op::Hardsigmoid:
    case Op::Hardswish: {
        const std::string zero = literal("0.0");
        const std::string six = literal("6.0");
        const bool shifted = instruction.op == Op::Hardswish || instruction.op == Op::Hardsigmoid;
        const std::string z = shifted ? x + " + " + literal("3.0") : x;
        // PyTorch CUDA chooses +0 for ReLU and ReLU6 at -0. A comparison
        // also preserves NaN instead of clamping it to a numeric endpoint.
        const std::string lower = select(z + " <= " + zero, zero, z);
        if (instruction.op == Op::Relu)
            return lower;
        const std::string clipped = select(z + " > " + six, six, lower);
        if (instruction.op == Op::Relu6)
            return clipped;
        // Multiply by the clipped value before scaling, as in CUDA opmath.
        const std::string scale = literal("0.16666666666666666");
        return group((instruction.op == Op::Hardswish ? x + " * " : "") + clipped + " * " + scale);
    }
    case Op::Maximum:
    case Op::Minimum: {
        const std::string y = slot(instruction.inputs.at(1));
        // IEEE maximum/minimum take +0/-0 respectively when the operands
        // differ only by a zero sign. CUDA fmaxf/fminf ignore a lone NaN.
        const bool maximum = instruction.op == Op::Maximum;
        const std::string operands = x + ", " + y;
        if (cuda) {
            const std::string value = (maximum ? "fmaxf(" : "fminf(") + operands + ")";
            return select("isnan(" + x + ")", x, select("isnan(" + y + ")", y, value));
        }
        return (maximum ? "tl.maximum(" : "tl.minimum(")
               + operands
               + ", propagate_nan=tl.PropagateNan.ALL)";
    }
    case Op::Where:
        return select(x, slot(instruction.inputs.at(1)), slot(instruction.inputs.at(2)));
    case Op::Constant:
        break;
    }
    throw std::invalid_argument("Unknown scalar instruction");
}

template <Backend backend>
[[nodiscard]] std::string
native_tanh(const std::string& x) {
    return (backend == Backend::Cuda ? "tanhf(" : "tl.extra.cuda.libdevice.tanh(") + x + ")";
}

template <Backend backend>
[[nodiscard]] std::string
scalar_expression(const Instruction& instruction) {
    return scalar_expression<backend>(instruction, native_tanh<backend>);
}
} // namespace proofline::kernels::emission
