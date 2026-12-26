#include "proofline/expression.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace proofline::expression {
namespace {
enum class Op : std::uint8_t {
    literal,
    load,
    negate,
    logical_not,
    absolute,
    ceil,
    floor,
    round,
    sqrt,
    log,
    log2,
    exp,
    add,
    subtract,
    multiply,
    divide,
    floor_divide,
    ceil_divide,
    modulo,
    power,
    minimum,
    maximum,
    lt,
    le,
    gt,
    ge,
    equal,
    unequal,
    preserve_right,
    chain,
    jump,
    branch_false,
    and_then,
    or_else
};
constexpr std::array<std::string_view, 34> mnemonics{
    "literal",
    "load",
    "neg",
    "not",
    "abs",
    "ceil",
    "floor",
    "round",
    "sqrt",
    "log",
    "log2",
    "exp",
    "+",
    "-",
    "*",
    "/",
    "//",
    "ceildiv",
    "%",
    "pow",
    "min",
    "max",
    "<",
    "<=",
    ">",
    ">=",
    "==",
    "!=",
    "preserve",
    "chain",
    "jump",
    "false",
    "and",
    "or"
};
static_assert(static_cast<unsigned>(Op::or_else) + 1 == mnemonics.size());

struct Code {
    Op op;
    std::uint32_t slot;
    double literal;

    bool
    operator==(const Code& other) const {
        // A bound load may have moved to another column. Only literal
        // instructions read their original operand as a floating value.
        return op == other.op
               && slot == other.slot
               && (op != Op::literal
                   || (literal == other.literal
                       && std::signbit(literal) == std::signbit(other.literal)));
    }
};

// Independent of the rounding mode of a calling numerical library.
double
round_even(double value) {
    const double base = std::floor(value);
    const double fraction = value - base;
    if (fraction == 0.5)
        return std::fmod(base, 2.0) == 0.0 ? base : base + 1.0;
    return std::round(value);
}

// Reduce before dividing to agree with Python's float divmod near exact multiples.
double
floor_quotient(double a, double b) {
    const double remainder = std::fmod(a, b);
    const double quotient = std::round((a - remainder) / b);
    return quotient - (remainder != 0 && std::signbit(a) != std::signbit(b));
}

double
modulus(double a, double b) {
    const double remainder = std::fmod(a, b);
    if (remainder == 0)
        return std::copysign(0.0, b);
    return std::signbit(remainder) != std::signbit(b) ? remainder + b : remainder;
}
} // namespace

struct Expression::Tape {
    std::string source;
    std::vector<std::string> names;
    std::vector<Code> code;
    std::size_t stack_size = 0;
    std::size_t read_width = 0;

    bool operator==(const Tape&) const = default;

    Tape(std::string text, std::vector<std::string> symbols, std::span<const Instruction> program)
        : source(std::move(text)),
          names(std::move(symbols)) {
        if (program.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument("expression tape exceeds address range");
        std::unordered_set<std::string_view> distinct;
        for (const auto& name : names)
            if (name.empty() || !distinct.insert(name).second)
                throw std::invalid_argument("empty or duplicate expression input: " + name);

        code.reserve(program.size());
        constexpr std::size_t unseen = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> heights(program.size() + 1, unseen);
        heights[0] = 0;
        for (std::size_t i = 0; i < program.size(); ++i) {
            const auto& [name, value] = program[i];
            const auto fail = [&](std::string_view reason) {
                throw std::invalid_argument(
                    source + ": " + std::string(reason) + " at " + name + " #" + std::to_string(i)
                );
            };
            const auto merge = [&](std::size_t pc, std::size_t height) {
                if (heights[pc] != unseen && heights[pc] != height)
                    fail("inconsistent stack depth");
                heights[pc] = height;
                stack_size = std::max(stack_size, height);
            };
            const auto it = std::find(mnemonics.begin(), mnemonics.end(), name);
            if (it == mnemonics.end())
                fail("unknown instruction");
            const Op op = static_cast<Op>(it - mnemonics.begin());
            if (!std::isfinite(value))
                fail("non-finite operand");
            std::uint32_t slot = 0;
            if (op == Op::load || op >= Op::chain) {
                if (value < 0
                    || value > std::numeric_limits<std::uint32_t>::max()
                    || value != std::trunc(value))
                    fail("invalid index");
                slot = static_cast<std::uint32_t>(value);
                if (op == Op::load) {
                    read_width = std::max(read_width, std::size_t(slot) + 1);
                    if (slot >= names.size())
                        fail("input index out of bounds");
                } else if (slot <= i || slot > program.size())
                    fail("expected forward branch");
            }
            const std::size_t n = heights[i];
            if (n == unseen)
                fail("unreachable instruction");
            const std::size_t need = (op <= Op::load || op == Op::jump)   ? 0
                                     : (op >= Op::add && op <= Op::chain) ? 2
                                                                          : 1;
            if (n < need)
                fail("stack underflow");
            code.push_back({op, slot, value});
            if (op == Op::jump) {
                merge(slot, n);
            } else if (op >= Op::chain) {
                merge(slot, op == Op::and_then || op == Op::or_else ? n : n - 1);
                merge(i + 1, n - 1);
            } else {
                merge(i + 1, op == Op::preserve_right ? n + 1 : n + 1 - need);
            }
        }
        if (heights.back() != 1)
            throw std::invalid_argument(source + ": expression must return one value");
    }

    double
    run(std::span<const double> inputs, double* stack) const {
        std::size_t n = 0;
        for (std::size_t pc = 0; pc < code.size();) {
            const Code& ins = code[pc++];
            const Op op = ins.op;
            const auto fail = [&](std::string_view why) {
                throw std::domain_error(
                    source
                    + ": "
                    + std::string(why)
                    + " at "
                    + std::string(mnemonics[static_cast<unsigned>(op)])
                    + " #"
                    + std::to_string(pc - 1)
                );
            };
            if (op == Op::load) {
                const double value = inputs[ins.slot];
                if (!std::isfinite(value))
                    throw std::domain_error(source + ": non-finite input " + names[ins.slot]);
                stack[n++] = value;
                continue;
            }
            if (op == Op::literal) {
                stack[n++] = ins.literal;
                continue;
            }
            if (op >= Op::preserve_right) {
                // In a chained comparison retain the middle operand until the
                // predicate succeeds. A false predicate replaces it with zero.
                if (op == Op::preserve_right) {
                    stack[n] = stack[n - 1];
                    std::swap(stack[n - 2], stack[n - 1]);
                    ++n;
                } else if (op == Op::chain) {
                    if (stack[--n] == 0) {
                        stack[n - 1] = 0;
                        pc = ins.slot;
                    }
                } else if (op == Op::jump) {
                    pc = ins.slot;
                } else if (op == Op::branch_false) {
                    if (stack[--n] == 0)
                        pc = ins.slot;
                } else if ((stack[n - 1] != 0) == (op == Op::or_else)) {
                    pc = ins.slot;
                } else {
                    --n;
                }
                continue;
            }
            const double b = op >= Op::add ? stack[--n] : 0;
            double& a = stack[n - 1];
            switch (op) {
            case Op::negate:
                a = -a;
                break;
            case Op::logical_not:
                a = a == 0;
                break;
            case Op::absolute:
                a = std::abs(a);
                break;
            case Op::ceil:
                a = std::ceil(a);
                break;
            case Op::floor:
                a = std::floor(a);
                break;
            case Op::round:
                a = round_even(a);
                break;
            case Op::sqrt:
                a = std::sqrt(a);
                break;
            case Op::log:
                a = std::log(a);
                break;
            case Op::log2:
                a = std::log2(a);
                break;
            case Op::exp:
                a = std::exp(a);
                break;
            case Op::add:
                a += b;
                break;
            case Op::subtract:
                a -= b;
                break;
            case Op::multiply:
                a *= b;
                break;
            case Op::divide:
            case Op::floor_divide:
            case Op::ceil_divide:
            case Op::modulo:
                if (b == 0)
                    fail("division by zero");
                if (op == Op::divide)
                    a /= b;
                else if (op == Op::floor_divide)
                    a = floor_quotient(a, b);
                else if (op == Op::ceil_divide)
                    a = -floor_quotient(-a, b);
                else
                    a = modulus(a, b);
                break;
            case Op::power:
                a = std::pow(a, b);
                break;
            case Op::minimum:
                a = std::min(a, b);
                break;
            case Op::maximum:
                a = std::max(a, b);
                break;
            case Op::lt:
                a = a < b;
                break;
            case Op::le:
                a = a <= b;
                break;
            case Op::gt:
                a = a > b;
                break;
            case Op::ge:
                a = a >= b;
                break;
            case Op::equal:
                a = a == b;
                break;
            case Op::unequal:
                a = a != b;
                break;
            default:
                throw std::logic_error("unexpected arithmetic instruction");
            }
            if (!std::isfinite(a))
                fail("non-finite result");
        }
        return stack[0];
    }
};

Expression::Expression(
    std::string source,
    std::vector<std::string> names,
    std::span<const Instruction> instructions
)
    : tape_(std::make_shared<Tape>(std::move(source), std::move(names), instructions)) {}

bool
Expression::operator==(const Expression& other) const {
    return tape_ == other.tape_ || (tape_ && other.tape_ && *tape_ == *other.tape_);
}

std::size_t
Expression::read_width() const noexcept {
    return tape_->read_width;
}

std::size_t
Expression::arity() const noexcept {
    return tape_->names.size();
}

std::span<const std::string>
Expression::names() const noexcept {
    return tape_->names;
}

const std::string&
Expression::source() const noexcept {
    return tape_->source;
}

Expression
Expression::bind(std::span<const std::string> columns) const {
    if (std::ranges::equal(columns, names()))
        return *this;
    if (columns.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("expression frame exceeds address range");
    std::unordered_map<std::string_view, std::uint32_t> slots;
    slots.reserve(columns.size());
    for (const std::string& column : columns) {
        if (column.empty()
            || !slots.emplace(column, static_cast<std::uint32_t>(slots.size())).second)
            throw std::invalid_argument("empty or duplicate expression input: " + column);
    }
    std::vector<std::uint32_t> remap;
    remap.reserve(arity());
    std::string missing;
    for (const std::string& symbol : names()) {
        const auto it = slots.find(symbol);
        if (it == slots.end()) {
            if (!missing.empty())
                missing += ", ";
            missing += symbol;
        } else {
            remap.push_back(it->second);
        }
    }
    if (!missing.empty())
        throw std::invalid_argument("'" + source() + "': unknown variable(s) " + missing);
    auto tape = std::make_shared<Tape>(*tape_);
    tape->names.assign(columns.begin(), columns.end());
    tape->read_width = 0;
    for (Code& inst : tape->code) {
        if (inst.op == Op::load) {
            inst.slot = remap[inst.slot];
            tape->read_width = std::max(tape->read_width, std::size_t(inst.slot) + 1);
        }
    }
    Expression bound = *this;
    bound.tape_ = std::move(tape);
    return bound;
}

double
Expression::evaluate(std::span<const double> inputs) const {
    if (inputs.size() < arity())
        throw std::invalid_argument(
            source()
            + ": expected at least "
            + std::to_string(arity())
            + " inputs, got "
            + std::to_string(inputs.size())
        );
    std::array<double, 64> stack;
    if (tape_->stack_size <= stack.size())
        return tape_->run(inputs, stack.data());
    std::vector<double> scratch(tape_->stack_size);
    return tape_->run(inputs, scratch.data());
}

std::vector<double>
Expression::evaluate_many(std::span<const double> inputs, std::size_t rows) const {
    const std::size_t width = arity();
    if (width != 0 && rows > inputs.size() / width)
        throw std::invalid_argument(source() + ": truncated input matrix");
    if (inputs.size() != rows * width)
        throw std::invalid_argument(source() + ": inconsistent input matrix width");
    std::vector<double> results;
    results.reserve(rows);
    std::vector<double> stack(tape_->stack_size);
    for (std::size_t i = 0; i < rows; ++i) {
        try {
            results.push_back(tape_->run(inputs.subspan(i * width, width), stack.data()));
        } catch (const std::domain_error& e) {
            throw std::domain_error("row " + std::to_string(i) + ": " + e.what());
        }
    }
    return results;
}
} // namespace proofline::expression
