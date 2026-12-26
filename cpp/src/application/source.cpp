#include "proofline/application/source.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace proofline::application::source {
namespace fs = std::filesystem;
namespace machine = transformation::machine;
namespace deploy = transformation::deploy;

namespace {

ProgramChoice
choose_program(const Request& request) {
    if (!request.programs.contains("original"))
        throw std::invalid_argument("Provide the original program observation in profile.programs");
    const machine::Target defaults;
    const auto& target = request.target ? *request.target : defaults;
    // Both dispatch and setup were inside or outside the measured interval
    // by construction. Do not charge a local launch overhead a second time.
    machine::Target experiment;
    experiment.objective = target.objective;
    experiment.memory_budget = target.memory_budget;
    std::vector<machine::Variant> variants;
    const auto add = [&](const std::string& name, const MeasuredProgram& record) {
        auto& variant = variants.emplace_back(name, machine::Cost{}, record.us);
        variant.measured_peak_bytes = record.peak_bytes;
        variant.modeled = false;
    };
    add("original", request.programs.at("original"));
    for (const auto& [name, record] : request.programs)
        if (name != "original")
            add(name, record);
    std::optional<std::string_view> requested;
    if (const auto it = target.choices.find("@program"); it != target.choices.end())
        requested = it->second;
    auto decision = machine::choose(experiment, "@program", std::move(variants), requested);
    if (decision.variants.size() == 1)
        decision.variants.front().score_us = decision.variants.front().measured_us;
    const auto& recipe = request.programs.at(decision.variants.at(decision.selected).name);
    machine::Target replay = target;
    replay.choices.erase("@program");
    for (const auto& [site, name] : recipe.choices)
        replay.choices.insert_or_assign(site, name);
    // A program budget and a recipe's local workspace budget have distinct
    // baselines. Only the latter governs regeneration of the winning code.
    replay.objective = recipe.objective;
    replay.memory_budget = recipe.memory_budget;
    return {std::move(decision), std::move(replay)};
}

const machine::Target*
local_target(const Study& study, const Request& request) {
    if (study.program_choice)
        return &study.program_choice->replay;
    return request.target ? &*request.target : nullptr;
}

std::string
utf8(const fs::path& path) {
    const std::u8string bytes = path.generic_u8string();
    return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

bool
generated(const fs::path& directory) {
    const fs::path leaf = directory.filename();
    return leaf == ".venv"
           || leaf == "venv"
           || leaf == ".git"
           || leaf == ".temp"
           || leaf == "__pycache__"
           || leaf == "node_modules"
           || leaf == ".tox"
           || leaf == ".mypy_cache"
           || leaf == ".pytest_cache";
}

fs::path
common_root(fs::path a, const fs::path& b) {
    const auto end = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first;
    fs::path result;
    for (auto part = a.begin(); part != end; ++part)
        result /= *part;
    return result;
}

} // namespace

std::vector<File>
select_files(std::span<const fs::path> paths, const fs::path& root) {
    return select_files(paths, root, {});
}

std::vector<File>
select_files(
    std::span<const fs::path> paths,
    const fs::path& root,
    std::span<const fs::path> excluded
) {
    std::set<fs::path> selected;
    std::set<fs::path> omitted;
    for (const auto& entry : excluded)
        if (!entry.empty())
            omitted.insert(fs::absolute(entry).lexically_normal());
    fs::path base;
    for (const auto& input : paths) {
        const auto path = fs::absolute(input).lexically_normal();
        const bool directory = fs::is_directory(path);
        const auto parent = directory ? path : path.parent_path();
        base = base.empty() ? parent : common_root(base, parent);
        if (directory) {
            for (auto it = fs::recursive_directory_iterator(path);
                 it != fs::recursive_directory_iterator();
                 ++it) {
                if (omitted.contains(it->path()) || (it->is_directory() && generated(it->path()))) {
                    if (it->is_directory())
                        it.disable_recursion_pending();
                } else if (it->path().extension() == ".py" && it->is_regular_file())
                    selected.insert(it->path());
            }
        } else if (fs::is_regular_file(path)) {
            selected.insert(path);
        } else {
            throw std::invalid_argument("Cannot read Python source: " + utf8(input));
        }
    }
    if (selected.empty())
        throw std::invalid_argument("Expected at least one Python source file");
    if (!root.empty())
        base = fs::absolute(root).lexically_normal();
    else {
        while (base != base.parent_path() && fs::is_regular_file(base / "__init__.py"))
            base = base.parent_path();
    }
    std::vector<File> result;
    result.reserve(selected.size());
    for (const fs::path& path : selected) {
        const fs::path relative = path.lexically_relative(base);
        if (relative.empty() || *relative.begin() == "..")
            throw std::invalid_argument(utf8(path) + ": outside import root " + utf8(base));
        const bool package = path.filename() == "__init__.py";
        const fs::path name =
            package ? relative.parent_path() : fs::path(relative).replace_extension();
        std::string module = utf8(name);
        std::ranges::replace(module, '/', '.');
        result.push_back({path, utf8(relative), std::move(module), package});
    }
    return result;
}

namespace {
Image
compile_index(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    View view,
    semantics::python::Exports exports,
    semantics::python::Index& index
) {
    if (units.size() != files.size())
        throw std::invalid_argument("Expected one location map per syntax tree");
    Image image;
    image.files = std::move(files);
    for (const auto& cls : index.classes) {
        if (view != View::Index && !cls.model)
            continue;
        image.classes.push_back(
            {cls.symbol,
             cls.module,
             cls.qualname,
             cls.status,
             cls.location,
             cls.node->location,
             cls.bases,
             cls.mro,
             cls.model ? std::string(units[cls.file].slice(cls.location)) : std::string{}}
        );
    }
    if (view != View::Index && view != View::Extract)
        image.program = semantics::python::lower(units, index, exports);
    image.diagnostics = std::move(index.diagnostics);
    return image;
}

} // namespace

Image
compile(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    View view,
    semantics::python::Exports exports
) {
    auto index = semantics::python::index_project(units);
    return compile_index(units, std::move(files), view, exports, index);
}

Image
combine(std::vector<Image> units) {
    Image out;
    auto& program = out.program.emplace();
    std::unordered_set<std::string> models, functions;
    // A linked image may combine old and current source units. Upgrade
    // missing facts once at import rather than reconstructing inside passes.
    const bool current = std::ranges::all_of(units, [](const Image& image) {
        return image.files.empty()
               || (image.program && image.program->attributes.contains("source_schema"));
    });
    for (auto& unit : units) {
        const auto relocate = [base = out.files.size()](semantics::SourceSpan& span) {
            if (span.known())
                span.file += base;
        };
        for (auto& file : unit.files)
            out.files.push_back(std::move(file));
        for (auto& cls : unit.classes) {
            relocate(cls.location);
            relocate(cls.definition);
            out.classes.push_back(std::move(cls));
        }
        for (auto& diagnostic : unit.diagnostics) {
            relocate(diagnostic.location);
            out.diagnostics.push_back(std::move(diagnostic));
        }
        if (!unit.program)
            throw std::invalid_argument("Linking requires compiled units");
        for (auto& model : unit.program->models) {
            if (!models.insert(model.symbol).second)
                throw std::invalid_argument("Multiple definitions of " + model.symbol);
            relocate(model.location);
            for (auto& member : model.members)
                relocate(member.location);
            program.models.push_back(std::move(model));
        }
        for (auto& fn : unit.program->functions) {
            if (!functions.insert(fn.symbol).second)
                throw std::invalid_argument("Multiple definitions of " + fn.symbol);
            relocate(fn.location);
            for (auto& block : fn.blocks)
                relocate(block.location);
            for (auto& term : fn.terms)
                relocate(term.location);
            // Metadata such as trace labels and spec value names is local
            // to its unit. Qualify it when several programs share one image.
            if (!unit.program->attributes.empty())
                for (const auto& [key, value] : unit.program->attributes)
                    fn.attributes["unit." + key] = value;
            program.functions.push_back(std::move(fn));
        }
    }
    if (!out.files.empty()) {
        program.attributes["frontend"] = "python";
        if (current)
            program.attributes["source_schema"] = semantics::python::source_schema;
    }
    for (auto& model : program.models)
        for (auto& member : model.members)
            if (member.kind == "field" && models.contains(member.target))
                member.kind = "module";
    return out;
}

namespace {

// Evaluation depends only on the semantic image. The returned view borrows
// the study until projection finishes; it never escapes this translation unit.
std::optional<deploy::Analysis>
evaluate(Study& result, const Request& request) {
    if (request.view == View::Index || request.view == View::Extract)
        return {};
    if (!result.image.program)
        throw std::invalid_argument("This image needs a compiled semantic program");
    const semantics::Program& program = *result.image.program;
    if (request.view == View::Compile)
        return {};
    if (!result.linked)
        result.linked = semantics::link_program(program, request.link);
    if (request.view == View::Analyze)
        result.analysis = performance::analyze_semantics(*result.linked, request.dimensions);
    if (request.view != View::Optimize)
        return {};

    if (!request.programs.empty())
        result.program_choice = choose_program(request);
    const machine::Target* target = local_target(result, request);
    deploy::Settings requested = request.settings;
    if (!requested.dtype.empty())
        requested.explicit_dtype = true;
    result.settings = requested.for_program(*result.linked, request.link.members);
    result.optimized =
        transformation::tensor_ir::optimize(result.linked->program, request.policy, target);
    deploy::Analysis analysis(
        program,
        *result.linked,
        *result.optimized,
        request.policy,
        result.settings,
        target,
        &result.graph_plans
    );
    result.plans = deploy::plan_workload(analysis);
    return analysis;
}

void
project(
    Study& result,
    const Request& request,
    std::span<const semantics::python::SourceFile> units,
    const semantics::python::Index& index
) {
    const std::optional<deploy::Analysis> analysis = evaluate(result, request);
    if (!analysis)
        return;
    if (result.program_choice && !result.program_choice->decision.selected) {
        deploy::Plan& original = result.deployment.emplace();
        for (const auto& [symbol, choices] : result.graph_plans)
            for (const auto& choice : choices)
                original.placements.push_back(
                    {choice.id,
                     deploy::PlacementResult::State::Disabled,
                     "Whole-program comparison selected the original implementation"}
                );
        return;
    }
    const deploy::Context source(units, index, *analysis, &result.plans);
    result.deployment = deploy::optimize(source);
}

} // namespace

Revision::Revision(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    View view,
    semantics::python::Exports exports
)
    : units_(units),
      index_(semantics::python::index_project(units)),
      view_(view),
      initial_(compile_index(units, std::move(files), view, exports, index_)) {}

bool
Revision::Answer::supplies_link(const Request& next) const {
    return next.view >= View::Link && study.linked && request.link == next.link;
}

bool
Revision::reuses_link(const Request& request) const {
    return std::ranges::any_of(answers_, [&](const Answer& a) { return a.supplies_link(request); });
}

const Study&
Revision::query(const Request& request) {
    if (view_ != request.view && (view_ < View::Compile || request.view < View::Compile))
        throw std::invalid_argument("Query requires a different declaration view");
    const auto match = std::ranges::find(answers_, request, &Answer::request);
    const bool hit = match != answers_.end();
    if (hit && match == answers_.begin()) {
        reused_query_ = true;
        return match->study;
    }

    // Study owns its values. Mount the image on the newest answer and the
    // link on the newest answer for that workload. Stable list nodes let
    // us restore both on failure without copying either graph.
    Image& image = answers_.empty() ? initial_ : answers_.front().study.image;
    const auto link =
        std::ranges::find_if(answers_, [&](const Answer& a) { return a.supplies_link(request); });
    Study& next = hit ? match->study : answers_.emplace_front(request).study;
    const auto transfer = [&] {
        std::swap(image, next.image);
        if (link != answers_.end() && link != match)
            link->study.linked.swap(next.linked);
    };
    transfer();
    if (hit) {
        answers_.splice(answers_.begin(), answers_, match);
    } else {
        try {
            project(next, request, units_, index_);
        } catch (...) {
            transfer();
            answers_.pop_front();
            throw;
        }
        if (answers_.size() > 2)
            answers_.pop_back();
    }
    reused_query_ = hit;
    return next;
}

Study
study(Image image, const Request& request) {
    Study result{std::move(image)};
    evaluate(result, request);
    return result;
}

Study
study(
    std::span<const semantics::python::SourceFile> units,
    std::vector<semantics::SourceMap> files,
    const Request& request,
    semantics::python::Exports exports
) {
    auto index = semantics::python::index_project(units);
    Study result{compile_index(units, std::move(files), request.view, exports, index)};
    project(result, request, units, index);
    return result;
}

Study
study(Image image, const Request& request, std::span<const semantics::python::SourceFile> units) {
    if (units.size() != image.files.size())
        throw std::invalid_argument("Provide the original source files of the saved IR");
    for (std::size_t i = 0; i < units.size(); ++i) {
        const auto& file = image.files[i];
        const auto& unit = units[i];
        if (unit.path != file.path
            || unit.text.size() != file.size
            || (!file.revision.empty()
                && file.revision != semantics::SourceMap::fingerprint(unit.text)))
            throw std::invalid_argument(file.path + ": source differs from the saved IR");
    }
    for (const Declaration& cls : image.classes)
        if (cls.location.known()
            && !cls.source.empty()
            && (cls.location.file >= units.size()
                || units[cls.location.file].slice(cls.location) != cls.source))
            throw std::invalid_argument(cls.symbol + ": source differs from the saved IR");
    const semantics::python::Index index = semantics::python::index_project(units);
    if (image.program && !image.program->attributes.contains("source_schema"))
        semantics::python::enrich(*image.program, units, index);
    Study result{std::move(image)};
    project(result, request, units, index);
    return result;
}

} // namespace proofline::application::source
