#pragma once

#include "proofline/transformation/deployment_analysis.hpp"

#include <memory>

namespace proofline::transformation::graph_fusion {
struct DeviceSite;
}

namespace proofline::transformation::deploy {

// The scheduler sees atomic edits, physical coverage and storage lifetimes,
// not the frontend's AST or its project symbol resolver.
// Independent rewrites may extend the same signature or call. The name
// identifies the slot, while the continuation omits first-only punctuation
// such as the keyword-only marker. Ordinary replacements need neither.
struct KeywordInsertion {
    std::string name, continuation;
};

struct TextEdit {
    SourceSpan span;
    std::string replacement;
    std::shared_ptr<const KeywordInsertion> keyword{};
};

// Definition snippets are emitted once per (file, key), after the module
// docstring and future imports. Keys order declarations in the same file.
struct Helper {
    std::size_t file;
    std::string key, source;
    std::string sidecar; // Optional basename beside the defining Python module.
};

// A model snapshot can serve many independent generations. A request
// buffer survives decode steps but belongs to exactly one invocation.
enum class Retention { None, Model, Request };

// A container call can hold several disjoint choices at a single lexical
// site. Its half-open ranges refer to the ordered steps of the invocation.
struct SlotRange {
    Id call;
    std::size_t begin, end;
    bool operator==(const SlotRange&) const = default;
};

struct Alternative {
    std::string name;
    std::vector<TextEdit> edits;
    std::vector<Helper> helpers;
    double gain{1};
    std::optional<machine::Cost> cost;
    std::string reason;
    // Paired latency difference from a lower-level decision. Dispatch and
    // setup are already included; a memory-saving plan may have a negative margin.
    std::optional<double> saving_us{};
    bool requested{};
    Retention retention{}; // The owner is known even at a symbolic extent.
    std::vector<train_memory::Segment> checkpoints;
    bool time_unknown{}; // A known footprint need not imply a known launch or capture price.
    // Original calls consumed on the optimized path. A replacement can
    // still reference the Python definition in its fallback expression.
    std::vector<Id> absorbed_calls;
    // Keep launch ports as data until the winning cuts are known. Several
    // independent candidates can then share one dispatch boundary.
    std::vector<std::shared_ptr<const graph_fusion::DeviceSite>> devices;
    std::optional<SlotRange> slots{};
    // One compatible library operator covers this entire computation. The
    // vendor can still use several device launches to implement that call.
    bool library_call{};
    std::optional<graph_fusion::Strategy> strategy{};

    [[nodiscard]] static Alternative
    realize(const graph_fusion::Choice&, const graph_fusion::Candidate&);
};

// Product operands after reassociation, at the caller's original spelling.
// A fused epilogue may then consume this order without parsing emitted code.
struct Product {
    Id root;
    std::string left, right;
    std::optional<products::Order> order{};
};

// A shared definition can receive differently sized activations. Quotes
// follow the existing call edges; they never specialize the definition.
struct ActivationUse {
    const semantics::CallEdge* edge;
    std::vector<machine::Cost> costs; // Per visit: original, then each alternative in order.
};

// Pins identify an implementation. Times and peaks identify a particular
// amount of work. Growing a cut preserves the former but changes the latter.
enum class PhysicalBoundary {
    Whole,
    Suffix,  // A common prefix feeds the same physical arguments.
    Rebound, // Composition has also changed the arguments of the suffix.
};

// Keeping the original is always an alternative. One implementation can
// jointly change a definition and its consumers in several source files.
struct Family {
    std::string rule, symbol;
    SourceSpan anchor;
    std::vector<Alternative> alternatives;
    std::optional<machine::Cost> original;
    std::vector<Id> origins;
    std::optional<Product> product;
    std::vector<ActivationUse> activation_uses;
    bool time_unknown{}; // Baseline has a footprint but lacks a comparable latency.
    // Composed implementations can cover several physical choices.
    std::vector<std::string> choice_ids{};
    PhysicalBoundary boundary{};
};

using Families = std::vector<Family>;

struct Selection {
    std::string rule, symbol;
    SourceSpan anchor;
    std::vector<Id> origins;
    machine::Decision decision;
    std::string reason;
    std::size_t calls{1}; // Modeled executions, not a count of retained snapshots.
    std::vector<std::vector<train_memory::Segment>> checkpoints; // Indexed by variant.
    Retention retention{}; // Owner of the selected implementation's state.
    std::vector<std::string> choice_ids{};
    std::optional<double> paired_saving_us{};
};

struct Modification {
    std::string site;
    TextEdit edit;
};

struct Revision {
    std::size_t file; // Owner of a new sibling, otherwise the original file.
    std::string sidecar;
    std::string text;
};

// Lowering-owned storage over the priced regions. A training tape survives
// later regions of its forward, whereas a snapshot survives the entire step.
struct Storage {
    double retained_bytes{}, workspace_bytes{};
    std::size_t priced_regions{}, unpriced_regions{};
    std::optional<double> checkpoint_saved_bytes, checkpoint_peak_bytes;

    [[nodiscard]] double
    peak_bytes() const {
        return retained_bytes + workspace_bytes;
    }
};

struct RetainedState {
    std::optional<double> model_bytes{0.}, request_bytes{0.};
};

struct DeviceRegion {
    std::string symbol, entry;
    SourceSpan location;
    std::vector<std::string> inputs, launches, kernels;
    std::vector<std::string> folded;
    std::vector<std::string> choice_ids{};
    // Work implemented by this schedule, excluding library operations
    // retained in the same choices. Launch repetitions remain in launches.
    std::vector<Id> performed{};
    // One provider per scheduled launch, including library-backed calls.
    std::vector<std::string> providers{};
};

// Only the costs that differ at the call boundary. The same kernels run
// in both programs, so their arithmetic is absent from the comparison.
struct ReplayCost {
    std::string symbol;
    std::size_t operations;
    double input_bytes, output_bytes;
    double submission_us, boundary_us;

    [[nodiscard]] bool
    profitable() const {
        return submission_us > boundary_us;
    }
};

struct PlacementResult {
    enum class State { Disabled, Unplaced, Offered, Library, Installed };
    std::string choice_id;
    State state;
    std::string reason;
};

struct Plan {
    std::vector<Selection> decisions;
    std::vector<Modification> changes;
    std::vector<Revision> revisions;
    Storage storage;
    std::vector<DeviceRegion> device_regions;
    std::vector<std::string> replay_entries;
    std::vector<ReplayCost> replay_costs;
    std::vector<PlacementResult> placements;

    // Split the winning deployment only. Portfolio search compares a
    // single request and needs just the aggregate resident amount.
    [[nodiscard]] RetainedState retained_state() const;
};

} // namespace proofline::transformation::deploy
