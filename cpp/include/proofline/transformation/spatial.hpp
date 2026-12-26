#pragma once

#include "proofline/semantics/semantic_program.hpp"
#include "proofline/transformation/machine_plan.hpp"

#include <span>

namespace proofline::transformation::deploy {
struct Analysis;
}

namespace proofline::transformation::deploy::strips {

using Size = std::size_t;

// Each output row j reads input rows [j*stride-before, j*stride+after].
// Padding at the physical bottom can differ from padding at the top.
struct Window {
    Size kernel{1}, stride{1}, before{}, after{}, bottom{};

    [[nodiscard]] Size
    outputs(Size input) const {
        return input + bottom > after ? (input + bottom - after - 1) / stride + 1 : 0;
    }
};

enum class Operator { Convolution, Activation, Shuffle };

struct Layer {
    Operator op{Operator::Activation};
    Window vertical{}, horizontal{};
    Size channels{}, groups{1};
    bool padded{}, inplace{}, reflect{};
};

struct Image {
    Size batch, channels, height, width;
    double element_bytes;
};

struct Tile {
    Size batch, rows; // Zero rows means the entire image along this axis.
    machine::Cost cost;
};

struct Plan {
    machine::Cost original;
    std::vector<Tile> options;
    Size stride{}, before{}, after{};
};

// A module supplies its live geometry. A functional convolution reads
// stride, padding and dilation at its own call site. A reusable caller
// can reach that same definition through several distinct receivers.
struct Functional {
    std::string symbol, receiver;
    semantics::Id site;
};

struct Convolution {
    std::string member;
    std::optional<Functional> functional{};
};

// A caller-local SSA path between two image tensors. Convolution addresses
// are relative to the owning module, including any nested static slots.
// Callees preserve their own identities when contributing a chain of layers.
struct Cut {
    std::string symbol;
    semantics::Id incoming{}, outgoing{};
    std::vector<semantics::Id> origins;
    std::vector<Convolution> convolutions;
    std::vector<std::string> callees;
    Plan prices;
};

using Cuts = std::vector<Cut>;

[[nodiscard]] Cuts plan(const Analysis& analysis);

[[nodiscard]] Plan
price(const machine::Target* target, std::span<const Layer> layers, const Image& input);

} // namespace proofline::transformation::deploy::strips
