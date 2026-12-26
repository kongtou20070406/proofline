#pragma once

#include "proofline/compiler.hpp"
#include "proofline/graph.hpp"

#include <string_view>

namespace proofline::transformation::rewrites {

// Exact rewrites may reuse pure expressions, but changing reduction order
// requires an algebraic contract. Numerical mode also allows such rewrites;
// its tolerance and parity evidence belong to the caller's experiment.
enum class Numerics { Exact, Algebraic, Numerical };
enum class Rule { Identity, Reuse, Reassociate, Pack, Fold, Attention };

struct RewritePolicy {
    expression::Expression contraction = compiler::default_contraction();
    double write_cost{};
    std::size_t projection_min_count{2};
    Numerics numerics{Numerics::Exact};
    bool identities{true};
    bool cse{true};
    bool matrix_chain{true};
    bool shared_input{true};
    bool eval_batch_norm{true};
    bool manual_sdpa{true};

    bool operator==(const RewritePolicy&) const = default;
};

struct Verdict {
    bool apply;
    std::string_view reason;
};

[[nodiscard]] Verdict admit(Rule rule, const RewritePolicy& policy);

[[nodiscard]] Verdict
reuse(bool pure, bool observable, bool crosses_effect, const RewritePolicy& policy);

[[nodiscard]] Verdict fold(bool training, const RewritePolicy& policy);

struct ProductChoice {
    Verdict verdict;
    double original_work{};
    double original_elements{};
    compiler::ChainPlan candidate;
    double original_score{};
    double candidate_score{};
};

[[nodiscard]] ProductChoice
choose_product(const compiler::ProductTree& tree, const RewritePolicy& policy);

// Slots 0..n-1 name input matrices in operand order. Each step appends
// one slot. The original tree matters: a different split is not itself a gain.
[[nodiscard]] ProductChoice plan_chain(
    std::span<const compiler::Edge> shapes,
    std::span<const compiler::Edge> original_steps,
    const RewritePolicy& policy
);

using Shape = std::vector<std::size_t>;

struct ChainSample {
    Shape shape;
    double weight;
};

struct ChainVariant {
    Shape shape;
    double weight{};
    double weighted_gain{};
    ProductChoice choice;
};

// Missing operand shapes refer to the profiled input. Return one assessment
// per unique shape, including rejected sites for source provenance.
[[nodiscard]] std::vector<ChainVariant> plan_chains(
    std::span<const std::optional<Shape>> operands,
    std::span<const compiler::Edge> original_steps,
    std::span<const ChainSample> samples,
    std::size_t max_variants,
    const RewritePolicy& policy
);

struct Projection {
    std::vector<std::size_t> widths;
    std::size_t input_width;
    std::size_t rows;
    std::size_t element_bytes;
    bool has_bias;
    bool copy_outputs;
    bool pack_each_call;
    bool training;
};

struct ProjectionChoice {
    Verdict verdict;
    double original_seconds{};
    double packed_seconds{};
    double original_bytes{};
    double packed_bytes{};
    double packing_bytes{};
    double copy_bytes{};
};

[[nodiscard]] Verdict pack(std::size_t count, const RewritePolicy& policy);

[[nodiscard]] ProjectionChoice plan_projection(
    const Projection& projection,
    const graph::Machine& machine,
    const RewritePolicy& policy
);

// Select compatible edits to a single source revision. A site may contain
// multiple statements; its half-open span includes every affected use.
struct Site {
    std::size_t begin;
    std::size_t end;
    double gain{1};
};

[[nodiscard]] std::vector<std::size_t> select_edits(std::span<const Site> sites);

} // namespace proofline::transformation::rewrites
