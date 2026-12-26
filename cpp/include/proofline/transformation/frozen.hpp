#pragma once

#include "proofline/semantics/projection.hpp"
#include "proofline/transformation/machine_plan.hpp"

#include <set>
#include <utility>
#include <variant>

namespace proofline::transformation::deploy {
struct Analysis;

namespace frozen {

// State belongs to a model receiver and survives until a checkpoint reload.
// The recipe uses function-local value IDs and class-relative slot paths.
// Its realization is independent of the lifetime of a source snapshot.
using Value = std::size_t;
using Maybe = std::optional<Value>;

enum class Port { State, Matrix, Scalar, Configuration };

struct Read {
    std::string member;
    Port port = Port::State;
};

struct Literal {
    std::string number;
};

struct Transpose {
    Value value;
};

struct Negate {
    Value value;
};

enum class Operator { Add, Subtract, Product, Multiply, Divide, ScaleBias, AddBias };

struct Binary {
    Operator op;
    Value left, right;
};

struct Shift {
    Value input, weight;
    Maybe bias;
};

struct AffineRecipe {
    std::vector<std::variant<Read, Literal, Transpose, Negate, Binary, Shift>> steps;
    std::set<std::string> modules, absent;

    template <class Step>
    Value
    emit(Step step) {
        steps.emplace_back(std::move(step));
        return steps.size() - 1;
    }

    Maybe
    scale_bias(Maybe bias, Value scalar) {
        if (!bias)
            return {};
        return emit(Binary{Operator::ScaleBias, *bias, scalar});
    }

    Maybe
    add_bias(Maybe a, Maybe b) {
        if (!a || !b)
            return a ? a : b;
        return emit(Binary{Operator::AddBias, *a, *b});
    }
};

struct Merge {
    AffineRecipe recipe;
    Value weight;
    Maybe bias;
    std::optional<std::size_t> rank;
};

struct Pack {
    std::vector<semantics::Projection> branches;
    std::vector<std::size_t> copies;
    bool joined{};
    std::optional<std::size_t> rank;
};

// A fold acts on one invocation pair or on a set of adjacent pairs inside
// one container. The logical layer identities carry the emitter's ABI.
struct FoldPair {
    std::string layer, norm;
    std::size_t rank;
    std::string transposed;
};

// An explicit affine and normalization can name their state without
// invoking a module. A missing weight/bias on the normalization side is
// independent of the affine producer's optional bias.
struct FoldPorts {
    std::string op;
    semantics::Id weight{}, mean{}, variance{};
    std::optional<semantics::Id> bias, scale, shift;
    bool transpose{};
    double epsilon{1.e-5};
    std::size_t groups{1};
    std::vector<std::pair<std::string, semantics::Id>> options;
};

struct Fold {
    std::size_t count{};
    std::vector<std::size_t> positions;
    std::vector<FoldPair> operations;
    std::optional<FoldPorts> ports;
};

using Recipe = std::variant<Pack, Merge, Fold>;

struct Plan {
    std::string symbol, rule, implementation;
    semantics::Id root{};
    std::vector<semantics::Id> inputs, origins;
    std::vector<std::string> operations, channels, state;
    std::optional<machine::Cost> original, cost;
    std::string reason;
    double gain{};
    Recipe recipe;
};

using Plans = std::vector<Plan>;
[[nodiscard]] Plans plan(const Analysis&);

} // namespace frozen
} // namespace proofline::transformation::deploy
