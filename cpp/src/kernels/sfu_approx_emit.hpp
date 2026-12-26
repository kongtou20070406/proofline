#pragma once

#include "proofline/kernels/emission.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace proofline::kernels::emission {
namespace sfu_approx {

// Certified FP32 0-SFU Estrin polynomial tables synthesized by
// proofline/discovery/sfu_approx.py (<= 1e-3 max abs error on dense FP32 grid
// including exact tail clamping; NaN propagates via IEEE comparisons).
enum class SymKind { Odd, HalfPlusOdd, XHalfPlusOdd };
enum class TailKind { UnitSigned, Unit01, ReluLinear };

struct Plan {
    const char* lo;
    const char* hi;
    const char* knot; // nullptr for single-piece
    SymKind sym;
    TailKind tail;
    const char* s1;
    const char* neg_cs1;
    std::span<const char* const> c1;
    const char* s2;
    const char* neg_cs2;
    std::span<const char* const> c2;
};

inline constexpr std::array<const char*, 10> tanh_c1{
    "0.394832402",
    "-0.368833214",
    "0.292801052",
    "-0.18148832",
    "0.14856489",
    "-0.0408922546",
    "-0.322272897",
    "0.327086806",
    "0.085868679",
    "-0.135881484"
};

inline constexpr std::array<const char*, 10> sigmoid_c1{
    "0.0987081006",
    "-0.0922083035",
    "0.0732002556",
    "-0.0453720763",
    "0.0371412262",
    "-0.0102230711",
    "-0.0805682316",
    "0.081771709",
    "0.0214671735",
    "-0.0339703746"
};

inline constexpr std::array<const char*, 6> silu_c1{
    "0.199033707",
    "-0.0773472041",
    "-0.00239807274",
    "0.0196897443",
    "-0.0059489687",
    "-0.00159153086"
};
inline constexpr std::array<const char*, 6> silu_c2{
    "0.0733635277",
    "-0.0339723416",
    "0.0152025549",
    "-0.00642973511",
    "0.00218751421",
    "-0.000350811577"
};

inline constexpr std::array<const char*, 5> gelu_c1{
    "0.3333143", "-0.109687835", "-0.0198837817", "0.0225818064", "-0.001782179"
};
inline constexpr std::array<const char*, 5> gelu_c2{
    "0.122506857", "-0.0575065762", "0.0275022648", "-0.0130277136", "0.00386108039"
};

inline constexpr std::array<const char*, 6> gelu_tanh_c1{
    "0.307980478",
    "-0.140863538",
    "-0.00572952535",
    "0.0399007201",
    "-0.00892990083",
    "-0.00456279796"
};
inline constexpr std::array<const char*, 6> gelu_tanh_c2{
    "0.115736768",
    "-0.0449672118",
    "0.017524438",
    "-0.00693375664",
    "0.00235773809",
    "-0.000378207566"
};

[[nodiscard]] inline const Plan*
lookup(Op op) noexcept {
    static constexpr Plan tanh_plan{
        "-5.0",
        "5.0",
        nullptr,
        SymKind::Odd,
        TailKind::UnitSigned,
        "0.400000006",
        "-1.0",
        tanh_c1,
        nullptr,
        nullptr,
        {}
    };
    static constexpr Plan sigmoid_plan{
        "-10.0",
        "10.0",
        nullptr,
        SymKind::HalfPlusOdd,
        TailKind::Unit01,
        "0.200000003",
        "-1.0",
        sigmoid_c1,
        nullptr,
        nullptr,
        {}
    };
    static constexpr Plan silu_plan{
        "-10.0",
        "10.0",
        "3.5999999046325684",
        SymKind::XHalfPlusOdd,
        TailKind::ReluLinear,
        "0.555555582",
        "-1.0",
        silu_c1,
        "0.3125",
        "-2.125",
        silu_c2
    };
    static constexpr Plan gelu_plan{
        "-6.0",
        "6.0",
        "2.1600000858306885",
        SymKind::XHalfPlusOdd,
        TailKind::ReluLinear,
        "0.92592591",
        "-1.0",
        gelu_c1,
        "0.520833373",
        "-2.12500024",
        gelu_c2
    };
    static constexpr Plan gelu_tanh_plan{
        "-6.0",
        "6.0",
        "2.640000104904175",
        SymKind::XHalfPlusOdd,
        TailKind::ReluLinear,
        "0.75757575",
        "-1.0",
        gelu_tanh_c1,
        "0.59523809",
        "-2.57142854",
        gelu_tanh_c2
    };
    switch (op) {
    case Op::Tanh:
        return &tanh_plan;
    case Op::Sigmoid:
        return &sigmoid_plan;
    case Op::Silu:
        return &silu_plan;
    case Op::Gelu:
        return &gelu_plan;
    case Op::GeluTanh:
        return &gelu_tanh_plan;
    default:
        return nullptr;
    }
}

[[nodiscard]] inline std::string
lit_f(const char* value, bool cuda) {
    return cuda ? std::string(value) + "f" : std::string(value);
}

// Emit a zero-SFU Estrin binary tree in Triton into `line(...)`, returning the
// expression string for the final FP32 result.
template <class EmitLine>
[[nodiscard]] std::string
emit_triton(const Plan& plan, const std::string& x, const std::string& pfx, const EmitLine& line) {
    const std::string xc = pfx + "xc";
    const std::string u = pfx + "u";
    const std::string t = pfx + "t";
    // IEEE comparison clamping keeps NaN intact while capping +/-inf before FMA.
    line(xc + " = tl.where(" + x + " > " + plan.hi + ", " + plan.hi + ", tl.where(" + x + " < " + plan.lo + ", " + plan.lo + ", " + x + "))");
    line(u + " = tl.abs(" + xc + ")");
    std::vector<std::string> level;
    level.reserve(plan.c1.size());
    if (plan.knot != nullptr) {
        const std::string hi = pfx + "hi";
        line(hi + " = " + u + " >= " + plan.knot);
        line(pfx + "s = tl.where(" + hi + ", " + plan.s2 + ", " + plan.s1 + ")");
        line(pfx + "b = tl.where(" + hi + ", " + plan.neg_cs2 + ", " + plan.neg_cs1 + ")");
        line(t + " = tl.fma(" + u + ", " + pfx + "s, " + pfx + "b)");
        for (std::size_t i = 0; i < plan.c1.size(); ++i) {
            const std::string cname = pfx + "c" + std::to_string(i);
            line(cname + " = tl.where(" + hi + ", " + plan.c2[i] + ", " + plan.c1[i] + ")");
            level.push_back(cname);
        }
    } else {
        line(t + " = tl.fma(" + u + ", " + plan.s1 + ", " + plan.neg_cs1 + ")");
        for (const char* coeff : plan.c1)
            level.emplace_back(coeff);
    }
    std::string power = t;
    std::size_t stage = 0;
    while (level.size() > 1) {
        std::vector<std::string> next;
        next.reserve((level.size() + 1) / 2);
        for (std::size_t i = 0; i < level.size(); i += 2) {
            if (i + 1 < level.size()) {
                const std::string vname =
                    pfx + "e" + std::to_string(stage) + "_" + std::to_string(i / 2);
                line(vname + " = tl.fma(" + level[i + 1] + ", " + power + ", " + level[i] + ")");
                next.push_back(vname);
            } else {
                next.push_back(level[i]);
            }
        }
        level = std::move(next);
        if (level.size() > 1) {
            const std::string next_p = pfx + "p" + std::to_string(stage);
            line(next_p + " = " + power + " * " + power);
            power = next_p;
        }
        ++stage;
    }
    const std::string v = level.front();
    const std::string y = pfx + "y";
    switch (plan.sym) {
    case SymKind::Odd:
        line(y + " = " + xc + " * " + v);
        break;
    case SymKind::HalfPlusOdd:
        line(y + " = tl.fma(" + xc + ", " + v + ", 0.5)");
        break;
    case SymKind::XHalfPlusOdd:
        line(y + " = tl.fma(" + xc + ", " + xc + " * " + v + ", 0.5 * " + xc + ")");
        break;
    }
    switch (plan.tail) {
    case TailKind::UnitSigned:
        return "tl.where(" + x + " > " + plan.hi + ", 1.0, tl.where(" + x + " < " + plan.lo + ", -1.0, " + y + "))";
    case TailKind::Unit01:
        return "tl.where(" + x + " > " + plan.hi + ", 1.0, tl.where(" + x + " < " + plan.lo + ", 0.0, " + y + "))";
    case TailKind::ReluLinear:
        return "tl.where(" + x + " > " + plan.hi + ", " + x + ", tl.where(" + x + " < " + plan.lo + ", 0.0, " + y + "))";
    }
    return y;
}

// Emit a zero-SFU Estrin binary tree in CUDA C++, returning the final FP32 expr.
inline std::string
emit_cuda(
    const Plan& plan,
    const std::string& x,
    const std::string& pfx,
    std::string& code,
    std::string_view sep
) {
    const auto stmt = [&](const std::string& s) {
        code += s;
        code += sep;
    };
    const std::string hi_lit = lit_f(plan.hi, true);
    const std::string lo_lit = lit_f(plan.lo, true);
    const std::string xc = pfx + "xc";
    const std::string u = pfx + "u";
    const std::string t = pfx + "t";
    stmt("float " + xc + " = (" + x + " > " + hi_lit + " ? " + hi_lit + " : (" + x + " < " + lo_lit + " ? " + lo_lit + " : " + x + "))");
    stmt("float " + u + " = fabsf(" + xc + ")");
    std::vector<std::string> level;
    level.reserve(plan.c1.size());
    if (plan.knot != nullptr) {
        const std::string hi = pfx + "hi";
        stmt("bool " + hi + " = (" + u + " >= " + lit_f(plan.knot, true) + ")");
        stmt("float " + pfx + "s = (" + hi + " ? " + lit_f(plan.s2, true) + " : " + lit_f(plan.s1, true) + ")");
        stmt("float " + pfx + "b = (" + hi + " ? " + lit_f(plan.neg_cs2, true) + " : " + lit_f(plan.neg_cs1, true) + ")");
        stmt("float " + t + " = fmaf(" + u + ", " + pfx + "s, " + pfx + "b)");
        for (std::size_t i = 0; i < plan.c1.size(); ++i) {
            const std::string cname = pfx + "c" + std::to_string(i);
            stmt("float " + cname + " = (" + hi + " ? " + lit_f(plan.c2[i], true) + " : " + lit_f(plan.c1[i], true) + ")");
            level.push_back(cname);
        }
    } else {
        stmt("float " + t + " = fmaf(" + u + ", " + lit_f(plan.s1, true) + ", " + lit_f(plan.neg_cs1, true) + ")");
        for (const char* coeff : plan.c1)
            level.push_back(lit_f(coeff, true));
    }
    std::string power = t;
    std::size_t stage = 0;
    while (level.size() > 1) {
        std::vector<std::string> next;
        next.reserve((level.size() + 1) / 2);
        for (std::size_t i = 0; i < level.size(); i += 2) {
            if (i + 1 < level.size()) {
                const std::string vname =
                    pfx + "e" + std::to_string(stage) + "_" + std::to_string(i / 2);
                stmt("float " + vname + " = fmaf(" + level[i + 1] + ", " + power + ", " + level[i] + ")");
                next.push_back(vname);
            } else {
                next.push_back(level[i]);
            }
        }
        level = std::move(next);
        if (level.size() > 1) {
            const std::string next_p = pfx + "p" + std::to_string(stage);
            stmt("float " + next_p + " = " + power + " * " + power);
            power = next_p;
        }
        ++stage;
    }
    const std::string v = level.front();
    const std::string y = pfx + "y";
    switch (plan.sym) {
    case SymKind::Odd:
        stmt("float " + y + " = " + xc + " * " + v);
        break;
    case SymKind::HalfPlusOdd:
        stmt("float " + y + " = fmaf(" + xc + ", " + v + ", 0.5f)");
        break;
    case SymKind::XHalfPlusOdd:
        stmt("float " + y + " = fmaf(" + xc + ", " + xc + " * " + v + ", 0.5f * " + xc + ")");
        break;
    }
    switch (plan.tail) {
    case TailKind::UnitSigned:
        return "(" + x + " > " + hi_lit + " ? 1.0f : (" + x + " < " + lo_lit + " ? -1.0f : " + y + "))";
    case TailKind::Unit01:
        return "(" + x + " > " + hi_lit + " ? 1.0f : (" + x + " < " + lo_lit + " ? 0.0f : " + y + "))";
    case TailKind::ReluLinear:
        return "(" + x + " > " + hi_lit + " ? " + x + " : (" + x + " < " + lo_lit + " ? 0.0f : " + y + "))";
    }
    return y;
}

} // namespace sfu_approx
} // namespace proofline::kernels::emission
