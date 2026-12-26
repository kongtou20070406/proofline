#pragma once

#include "proofline/performance/semantic_analysis.hpp"
#include "proofline/semantics/python_lowering.hpp"
#include "proofline/semantics/source_map.hpp"
#include "proofline/transformation/deployment.hpp"

#include <filesystem>
#include <list>

namespace proofline::application::source {

struct File {
    std::filesystem::path absolute;
    std::string path, module;
    bool package{};
};

// The supplied file set is the link universe. An import is a symbol
// dependency, never permission to load an author's Python module.
[[nodiscard]] std::vector<File>
select_files(std::span<const std::filesystem::path> paths, const std::filesystem::path& root = {});
[[nodiscard]] std::vector<File> select_files(
    std::span<const std::filesystem::path> paths,
    const std::filesystem::path& root,
    std::span<const std::filesystem::path> excluded
);

enum class View { Index, Extract, Compile, Link, Analyze, Optimize };

// A measured program is one complete deployment, not a sum of site costs.
// Its recipe reproduces the local choices under the common workload and
// backend. The reserved "original" observation selects the author's source.
struct MeasuredProgram {
    std::optional<double> us;
    std::optional<double> peak_bytes;
    transformation::machine::Objective objective{transformation::machine::Objective::Latency};
    std::optional<double> memory_budget;
    std::map<std::string, std::string> choices;

    bool operator==(const MeasuredProgram&) const = default;
};

struct Request {
    View view = View::Compile;
    semantics::LinkRequest link;
    performance::Dimensions dimensions;
    transformation::rewrites::RewritePolicy policy;
    // An omitted dtype is inferred from linked tensor inputs and parameter
    // declarations. An explicit FP32 remains a distinct request.
    transformation::deploy::Settings settings{.dtype = ""};
    std::optional<transformation::machine::Target> target;
    std::string gpu;
    std::map<std::string, MeasuredProgram> programs;

    bool operator==(const Request&) const = default;
};

struct ProgramChoice {
    transformation::machine::Decision decision;
    transformation::machine::Target replay;
};

struct Declaration {
    std::string symbol, module, qualname, status;
    semantics::SourceSpan location, definition;
    std::vector<std::string> bases, mro;
    std::string source;
};

struct Image {
    std::vector<semantics::SourceMap> files;
    std::vector<Declaration> classes;
    std::vector<semantics::python::Diagnostic> diagnostics;
    std::optional<semantics::Program> program;
};

// Source snapshots and semantic bodies remain authoritative across all
// projections. A transform never consumes another transform's display report.
struct Study {
    Image image;
    std::optional<semantics::Linkage> linked;
    std::optional<std::vector<performance::WorkSite>> analysis;
    std::optional<transformation::tensor_ir::Module> optimized;
    transformation::deploy::GraphPlans graph_plans;
    std::optional<transformation::deploy::Plan> deployment;
    std::optional<ProgramChoice> program_choice;
    transformation::deploy::Settings settings;
    transformation::deploy::WorkloadPlans plans;
};

// A prepared revision borrows the ordered syntax trees. Keep both sides
// of a deployment comparison, sharing the image and each distinct linkage.
// Publication and conversion to caller-owned reports are per invocation.
class Revision {
public:
    Revision(
        std::span<const semantics::python::SourceFile> units,
        std::vector<semantics::SourceMap> files,
        View view,
        semantics::python::Exports exports = semantics::python::Exports::Models
    );
    [[nodiscard]] bool reuses_link(const Request&) const;

    [[nodiscard]] bool
    reused_query() const {
        return reused_query_;
    }

    // The result belongs to this revision and lasts until the next query.
    [[nodiscard]] const Study& query(const Request&);

private:
    struct Answer {
        Request request;
        Study study;

        [[nodiscard]] bool supplies_link(const Request&) const;
    };

    std::span<const semantics::python::SourceFile> units_;
    semantics::python::Index index_;
    View view_;
    Image initial_;
    std::list<Answer> answers_;
    bool reused_query_{};
};

[[nodiscard]] Image compile(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    View view,
    semantics::python::Exports exports = semantics::python::Exports::Models
);
// Relocate file references, never function-local SSA identities.
[[nodiscard]] Image combine(std::vector<Image> units);
[[nodiscard]] Study study(Image image, const Request& request);

// Source-based queries can also render replacements against the retained
// syntax snapshot. An IR-only query can always study its original definitions.
[[nodiscard]] Study study(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    const Request& request,
    semantics::python::Exports exports = semantics::python::Exports::Models
);
[[nodiscard]] Study
study(Image image, const Request& request, std::span<const semantics::python::SourceFile> units);

} // namespace proofline::application::source
