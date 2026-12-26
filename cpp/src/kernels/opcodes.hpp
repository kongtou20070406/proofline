#pragma once

#include <proofline/kernels/emission.hpp>

#include <algorithm>
#include <array>
#include <string_view>

namespace proofline::kernels::operations {
inline constexpr std::array<std::string_view, 5>
    families{"pointwise", "softmax", "rmsnorm", "gemm", "layernorm"};
inline constexpr std::array<std::string_view, 2> backends{"triton", "cuda"};

enum class Semantics { Exact, Algebraic, Numerical };

struct Signature {
    Op op;
    std::string_view name;
    std::size_t arity;
    Semantics requires_policy;
    bool predicate{};
};

// Exact pointwise emitters round between operations and disable FMA
// contraction. Division and transcendental approximations need opt-in.
// The same row defines the host spelling and typed SSA operand contract.
inline constexpr std::array<Signature, static_cast<std::size_t>(Op::Relu6) + 1> table{{
    {Op::Constant, "constant", 0, Semantics::Exact},
    {Op::Add, "add", 2, Semantics::Exact},
    {Op::Sub, "sub", 2, Semantics::Exact},
    {Op::Mul, "mul", 2, Semantics::Exact},
    {Op::Div, "div", 2, Semantics::Numerical},
    {Op::Neg, "neg", 1, Semantics::Exact},
    {Op::Abs, "abs", 1, Semantics::Exact},
    {Op::Square, "square", 1, Semantics::Exact},
    {Op::Sqrt, "sqrt", 1, Semantics::Exact},
    {Op::Rsqrt, "rsqrt", 1, Semantics::Numerical},
    {Op::Relu, "relu", 1, Semantics::Exact},
    {Op::Silu, "silu", 1, Semantics::Numerical},
    {Op::Gelu, "gelu", 1, Semantics::Numerical},
    {Op::Sigmoid, "sigmoid", 1, Semantics::Numerical},
    {Op::Tanh, "tanh", 1, Semantics::Numerical},
    {Op::Exp, "exp", 1, Semantics::Numerical},
    {Op::Log, "log", 1, Semantics::Numerical},
    {Op::Sin, "sin", 1, Semantics::Numerical},
    {Op::Cos, "cos", 1, Semantics::Numerical},
    {Op::Maximum, "maximum", 2, Semantics::Exact},
    {Op::Minimum, "minimum", 2, Semantics::Exact},
    {Op::Gt, "gt", 2, Semantics::Exact, true},
    {Op::Ge, "ge", 2, Semantics::Exact, true},
    {Op::Lt, "lt", 2, Semantics::Exact, true},
    {Op::Le, "le", 2, Semantics::Exact, true},
    {Op::Eq, "eq", 2, Semantics::Exact, true},
    {Op::Ne, "ne", 2, Semantics::Exact, true},
    {Op::Where, "where", 3, Semantics::Exact},
    {Op::GeluTanh, "gelu_tanh", 1, Semantics::Numerical},
    {Op::Hardswish, "hardswish", 1, Semantics::Exact},
    {Op::Hardsigmoid, "hardsigmoid", 1, Semantics::Exact},
    {Op::Relu6, "relu6", 1, Semantics::Exact},
}};
static_assert([] {
    for (std::size_t i = 0; i < table.size(); ++i)
        if (static_cast<std::size_t>(table[i].op) != i)
            return false;
    return true;
}());

[[nodiscard]] inline constexpr const Signature&
signature(Op op) {
    return table.at(static_cast<std::size_t>(op));
}

[[nodiscard]] inline constexpr const Signature*
find(std::string_view name) noexcept {
    const auto item = std::ranges::find(table, name, &Signature::name);
    return item == table.end() ? nullptr : &*item;
}
} // namespace proofline::kernels::operations
