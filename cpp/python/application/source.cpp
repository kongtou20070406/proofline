#include "application/source_ast.hpp"
#include "application/source_exchange.hpp"
#include "application/source_options.hpp"
#include "application/source_report.hpp"
#include "proofline/application/source_publication.hpp"

#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace proofline::bindings::source {
namespace fs = std::filesystem;

namespace {
using semantics::python::Detail;
using semantics::python::SourceFile;

fs::path
absolute_path(const fs::path& path) {
    return fs::absolute(path).lexically_normal();
}

std::string
utf8(const fs::path& path) {
    const auto text = path.generic_u8string();
    return {reinterpret_cast<const char*>(text.data()), text.size()};
}

fs::path
path_of(std::string_view text) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

struct Origin {
    fs::path absolute;
    std::string encoding, original;
};

struct Project {
    fs::path root;
    std::vector<Origin> origins;
    std::vector<SourceFile> units;
    std::vector<semantics::SourceMap> maps;
};

bool
exporting(const Options& options) {
    return !options.emit_source.empty() || !options.emit_patch.empty();
}

Detail
syntax_detail(const Options& options) {
    const auto view = options.request.view;
    return view == app::View::Index || view == app::View::Extract ? Detail::Declarations
                                                                  : Detail::Bodies;
}

void
check_output(const app::File& file, const Options& options) {
    for (const auto& dest : {options.emit_patch, options.output})
        if (!dest.empty() && file.absolute == absolute_path(dest))
            throw std::invalid_argument("Output overlaps a source file: " + file.path);
}

void
append(
    Project& project,
    const app::File& file,
    const py::tuple& parsed,
    Detail detail,
    std::size_t id,
    bool retain
) {
    // Consume one AST at a time. The native tree and locations refer to
    // UTF-8; the patch preimage also needs the author's exact disk bytes.
    std::string text = parsed[0].cast<std::string>();
    auto& map = project.maps.emplace_back(
        semantics::SourceMap::index(file.path, file.module, file.package, text)
    );
    auto tree = import_tree(parsed[1], map, id, text, detail);
    if (retain)
        project.origins.push_back(
            {file.absolute,
             parsed.size() > 2 ? parsed[2].cast<std::string>() : "utf-8",
             parsed.size() > 3 ? parsed[3].cast<std::string>() : text}
        );
    project.units.push_back(
        {file.path, file.module, std::move(text), file.package, std::move(tree)}
    );
}

void
parse_files(
    Project& project,
    const std::vector<app::File>& files,
    const py::function& parse,
    const Options& options
) {
    const auto detail = syntax_detail(options);
    project.units.reserve(files.size());
    project.maps.reserve(files.size());
    const bool output = exporting(options);
    if (output)
        project.origins.reserve(files.size());
    for (const app::File& file : files) {
        check_output(file, options);
        append(project, file, parse(file.absolute), detail, project.units.size(), output);
    }
}

std::vector<app::FileChange>
materialize(const transformation::deploy::Plan& plan, const Project& project) {
    std::vector<app::FileChange> changes;
    changes.reserve(plan.revisions.size());
    for (const auto& revision : plan.revisions) {
        auto& origin = project.origins.at(revision.file);
        fs::path path = origin.absolute.lexically_relative(project.root);
        if (path.empty() || *path.begin() == "..")
            throw std::invalid_argument(
                utf8(origin.absolute) + ": outside project root " + utf8(project.root)
            );
        if (!revision.sidecar.empty()) {
            path.replace_filename(path_of(revision.sidecar));
            changes.push_back(
                {utf8(path), {}, std::string(app::kernel_companion_header) + revision.text, true}
            );
            continue;
        }
        // CPython's codec registry is the authority for source coding
        // cookies, including UTF-8 BOM, PEP 263 aliases and stateful codecs.
        std::string data =
            origin.encoding == "utf-8"
                ? revision.text
                : py::str(revision.text).attr("encode")(origin.encoding).cast<std::string>();
        changes.push_back({utf8(path), origin.original, std::move(data)});
    }
    return changes;
}

py::object
finish(const Options& options, const app::Study& result, const Project& project) {
    app::Publication published;
    if (exporting(options)) {
        if (!result.deployment)
            throw std::invalid_argument(
                "Source export requires source optimize and Python definitions"
            );
        const auto changes = materialize(*result.deployment, project);
        py::gil_scoped_release release;
        const std::array ignored{options.output};
        published =
            app::publish(project.root, changes, options.emit_source, options.emit_patch, ignored);
    }
    if (options.text) {
        std::string summary;
        {
            py::gil_scoped_release release;
            summary = render(result, options.request, options.diagnostics);
            if (exporting(options)) {
                summary += "export: " + std::to_string(published.files.size()) + " changed files";
                if (!options.emit_source.empty())
                    summary += ", "
                               + std::to_string(published.copied)
                               + " copied -> "
                               + utf8(options.emit_source);
                if (!options.emit_patch.empty())
                    summary += ", patch -> " + utf8(options.emit_patch);
                summary += '\n';
            }
        }
        return py::str(summary);
    }
    auto document = report(result, options.stage, options.request);
    if (result.deployment) {
        auto info = document["deployment"].cast<py::dict>();
        info["files"] = py::cast(published.files);
        info["copied"] = published.copied;
        if (!options.emit_source.empty())
            info["emit_source"] = utf8(options.emit_source);
        if (!options.emit_patch.empty())
            info["emit_patch"] = utf8(options.emit_patch);
    }
    return document;
}

std::vector<app::File>
selection(
    const std::vector<fs::path>& paths,
    const std::optional<fs::path>& root,
    const Options& options,
    fs::path& project_root
) {
    std::vector<app::File> files;
    {
        py::gil_scoped_release release;
        const std::array excluded{options.emit_source};
        files = app::select_files(paths, root.value_or(fs::path{}), excluded);
        if (exporting(options)) {
            if (!options.project_root.empty())
                project_root = absolute_path(options.project_root);
            else if (root)
                project_root = absolute_path(*root);
            else if (paths.size() == 1 && fs::is_directory(paths.front()))
                project_root = absolute_path(paths.front());
            else {
                project_root = files.front().absolute;
                for ([[maybe_unused]] const auto& component : path_of(files.front().path))
                    project_root = project_root.parent_path();
            }
        }
    }
    return files;
}

py::object
build(
    const std::vector<fs::path>& paths,
    const std::optional<fs::path>& root,
    const py::function& parse,
    const py::dict& args
) {
    const Options options(args);
    Project project;
    const auto files = selection(paths, root, options, project.root);
    parse_files(project, files, parse, options);
    app::Study result;
    {
        py::gil_scoped_release release;
        using semantics::python::Exports;
        const auto exports = options.library ? Exports::Library : Exports::Models;
        result = app::study(project.units, std::move(project.maps), options.request, exports);
        project.units.clear();
    }
    return finish(options, result, project);
}

struct Reuse {
    std::size_t parsed{}, reused{};
    bool image{}, linkage{}, query{};
};

struct Workspace {
    explicit Workspace(const py::function& parse)
        : parser(parse) {}

    py::function parser;
    Project project;
    Detail detail{};
    app::View view{};
    bool library{};
    std::optional<app::Revision> revision;

    Reuse
    refresh(const std::vector<app::File>& files, const Options& options) {
        Reuse reuse;
        const Detail requested = syntax_detail(options);
        const app::View next = options.request.view;
        const bool same_schema = requested == detail
                                 && (requested == Detail::Bodies || view == next)
                                 && library == options.library;
        Project changed;
        std::vector<std::size_t> indices;
        indices.reserve(files.size());
        std::size_t old = 0;
        bool clean = files.size() == project.origins.size();
        {
            py::gil_scoped_release release;
            // Both selections use the same path order. Match content, not
            // timestamps: generators often overwrite files in place.
            std::string bytes;
            for (std::size_t id = 0; id < files.size(); ++id) {
                const auto& file = files[id];
                check_output(file, options);
                std::ifstream input(file.absolute, std::ios::binary | std::ios::ate);
                const auto length = input.tellg();
                if (length < 0)
                    throw std::invalid_argument("Cannot read Python source: " + file.path);
                bytes.resize(static_cast<std::size_t>(length));
                if (!input.seekg(0).read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
                    throw std::invalid_argument("Cannot read Python source: " + file.path);
                while (old < project.origins.size()
                       && project.origins[old].absolute < file.absolute)
                    ++old;
                if (old < project.origins.size()
                    && project.origins[old].absolute == file.absolute
                    && project.origins[old].original == bytes
                    && detail == requested) {
                    indices.push_back(old);
                    clean &= old == id && project.units[old].path == file.path;
                    ++reuse.reused;
                } else {
                    clean = false;
                    indices.push_back(project.units.size() + reuse.parsed++);
                    py::gil_scoped_acquire acquire;
                    append(
                        changed,
                        file,
                        parser(file.absolute, py::bytes(bytes)),
                        requested,
                        id,
                        true
                    );
                }
            }
            // All edited files have parsed successfully. Retire the borrowed
            // index before relocating unchanged trees into their new slots.
            if (!clean) {
                revision.reset();
                Project merged;
                merged.units.reserve(files.size());
                merged.maps.reserve(files.size());
                merged.origins.reserve(files.size());
                for (std::size_t id = 0; id < files.size(); ++id) {
                    const auto& file = files[id];
                    const bool existing = indices[id] < project.units.size();
                    auto& src = existing ? project : changed;
                    const auto pos = existing ? indices[id] : indices[id] - project.units.size();
                    auto& unit = merged.units.emplace_back(std::move(src.units[pos]));
                    auto& map = merged.maps.emplace_back(std::move(src.maps[pos]));
                    merged.origins.push_back(std::move(src.origins[pos]));
                    if (existing && pos != id)
                        unit.tree.relocate(id);
                    if (unit.path != file.path) {
                        map.path = unit.path = file.path;
                        map.module = unit.module = file.module;
                        map.package = unit.package = file.package;
                    }
                }
                merged.root = std::move(project.root);
                project = std::move(merged);
                detail = requested;
            }
            reuse.image = same_schema && revision.has_value();
            if (!reuse.image) {
                using semantics::python::Exports;
                const auto exports = options.library ? Exports::Library : Exports::Models;
                revision.emplace(project.units, project.maps, next, exports);
                view = next;
                library = options.library;
            }
            reuse.linkage = revision->reuses_link(options.request);
        }
        return reuse;
    }
};

class Session {
    std::shared_ptr<Workspace> current_;
    Reuse last_;

public:
    py::object
    build(
        const std::vector<fs::path>& paths,
        const std::optional<fs::path>& root,
        const py::function& parse,
        const py::dict& args
    ) {
        const Options options(args);
        // The GIL protects acquisition, not native execution. An overlapping
        // query owns a fresh workspace instead of waiting with the GIL held.
        if (current_.use_count() != 1 || !current_->parser.is(parse))
            current_ = std::make_shared<Workspace>(parse);
        const auto active = current_;
        auto& project = active->project;
        const auto files = selection(paths, root, options, project.root);
        Reuse reuse = active->refresh(files, options);
        const app::Study& result = [&]() -> const app::Study& {
            py::gil_scoped_release release;
            const app::Study& study = active->revision->query(options.request);
            reuse.query = active->revision->reused_query();
            return study;
        }();
        py::object output = finish(options, result, project);
        if (active == current_)
            last_ = reuse;
        return output;
    }

    py::dict
    stats() const {
        using namespace pybind11::literals;
        return record(
            "parsed_files"_a = last_.parsed,
            "reused_files"_a = last_.reused,
            "reused_image"_a = last_.image,
            "reused_linkage"_a = last_.linkage
        );
    }

    bool
    reused_query() const {
        return last_.query;
    }

    void
    clear() {
        current_.reset();
        last_ = {};
    }
};

py::object
project(const std::string& frontend, py::object data, const py::dict& args) {
    app::Image image;
    if (frontend == "ir" && (PyList_Check(data.ptr()) || PyTuple_Check(data.ptr()))) {
        std::vector<app::Image> images;
        for (py::handle doc : data)
            images.push_back(read_image(doc.cast<py::dict>()));
        py::gil_scoped_release release;
        image = app::combine(std::move(images));
    } else if (frontend == "ir")
        image = read_image(data.cast<py::dict>());
    else if (frontend == "spec")
        image.program = read_spec(data.cast<py::dict>());
    else if (frontend == "trace")
        image.program = read_trace(std::move(data));
    else
        throw std::invalid_argument("Unknown frontend: " + frontend);
    const Options options(args, &image);
    Project checkout;
    const bool preview = options.request.view == app::View::Optimize
                         && frontend == "ir"
                         && !options.project_root.empty()
                         && !image.files.empty();
    if (preview || exporting(options)) {
        if (frontend != "ir" || image.files.empty())
            throw std::invalid_argument(
                "Source export requires Python files or a source-backed IR"
            );
        const auto& root = options.root.empty() ? options.project_root : options.root;
        if (root.empty())
            throw std::invalid_argument(
                "Provide --project-root with the original checkout of the saved IR"
            );
        const auto base = absolute_path(root);
        checkout.root = options.project_root.empty() ? base : absolute_path(options.project_root);
        std::vector<app::File> files;
        for (const auto& file : image.files) {
            const auto absolute = (base / path_of(file.path)).lexically_normal();
            const auto relative = absolute.lexically_relative(base);
            if (relative.empty() || *relative.begin() == "..")
                throw std::invalid_argument(file.path + ": outside the saved project");
            files.push_back({absolute, file.path, file.module, file.package});
        }
        parse_files(checkout, files, args["parse"].cast<py::function>(), options);
    }
    app::Study result;
    {
        py::gil_scoped_release release;
        result = checkout.units.empty()
                     ? app::study(std::move(image), options.request)
                     : app::study(std::move(image), options.request, checkout.units);
        checkout.units.clear();
    }
    return finish(options, result, checkout);
}

} // namespace
} // namespace proofline::bindings::source

namespace proofline::bindings {

void
bind_source(pybind11::module_& module) {
    pybind11::class_<source::Session>(module, "SourceSession")
        .def(pybind11::init<>())
        .def("build", &source::Session::build)
        .def("clear", &source::Session::clear)
        .def_property_readonly("reused_query", &source::Session::reused_query)
        .def_property_readonly("stats", &source::Session::stats);
    module.def("build", &source::build);
    module.def("project", &source::project);
}

} // namespace proofline::bindings
