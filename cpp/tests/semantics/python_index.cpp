#include "proofline/semantics/python_index.hpp"
#include "proofline/semantics/python/catalog.hpp"

#include <array>
#include <cassert>

namespace {
using namespace proofline::semantics::python;

// Supply ordinary CPython-shaped nodes to the standalone native SDK.
// Deliberately put the importer before both the re-export and its provider.
struct Fixture {
    std::size_t id;
    SourceFile& file;
    Node& root;

    Fixture(std::size_t id, SourceFile& file, std::string module, bool package = false)
        : id(id),
          file(file),
          root(file.tree.add("Module", {id, 0, 0})) {
        file.module = std::move(module);
        file.package = package;
        root.fields.push_back({"body", Field::Children{}});
    }

    Node&
    statement(std::string kind, const std::string& line) {
        const auto start = file.text.size();
        file.text += line;
        Node& stmt = file.tree.add(std::move(kind), {id, start, file.text.size()});
        file.text += "\n";
        std::get<Field::Children>(root.fields[0].value).push_back(&stmt);
        return stmt;
    }

    void
    from(std::string module, std::string name, std::string as, int level = 0) {
        Node& stmt = statement(
            "ImportFrom",
            "from " + std::string(level, '.') + module + " import " + name + " as " + as
        );
        Node& alias = file.tree.add("alias", stmt.location);
        alias.fields = {{"name", name}, {"asname", as}};
        stmt.fields = {{"module", module}, {"level", std::to_string(level)}, {"names", &alias}};
    }

    Node&
    name(const Node& stmt, std::string id_text) {
        Node& expr = file.tree.add("Name", stmt.location);
        expr.fields = {{"id", id_text}};
        return expr;
    }

    void
    cls(std::string decl, std::string base) {
        Node& stmt = statement("ClassDef", "class " + decl + "(" + base + "): pass");
        Node& pass = file.tree.add("Pass", {id, stmt.location.end - 4, stmt.location.end});
        stmt.fields = {{"name", decl}, {"body", &pass}, {"bases", &name(stmt, base)}};
    }
};
} // namespace

int
main() {
    using namespace proofline::semantics::python;
    std::array<SourceFile, 3> files;
    Fixture net(0, files[0], "pkg.net");
    net.from("", "ReExport", "Alias", 1);
    net.cls("Derived", "Alias");
    net.from("torch.nn", "Parameter", "Alias");
    net.cls("Other", "Alias");

    Fixture pkg(1, files[1], "pkg", true);
    pkg.from("base", "Base", "ReExport", 1);

    Fixture base(2, files[2], "pkg.base");
    base.from("torch.nn.modules.module", "Module", "Parent");
    auto& alias = base.statement("Assign", "Before = Parent");
    alias.fields = {
        {"targets", &base.name(alias, "Before")},
        {"value", &base.name(alias, "Parent")}
    };
    auto& dynamic = base.statement("Assign", "Parent = choose()");
    auto& call = base.file.tree.add("Call", dynamic.location);
    dynamic.fields = {{"targets", &base.name(dynamic, "Parent")}, {"value", &call}};
    base.cls("Base", "Before");
    base.cls("Dynamic", "Parent");

    const Index index = index_project(files);
    assert(index.classes.size() == 4);
    const auto& derived = index.classes.front();
    assert(derived.model && derived.symbol == "pkg.net.Derived");
    assert(
        (derived.mro
         == std::vector<std::string>{"pkg.net.Derived", "pkg.base.Base", "torch.nn.Module"})
    );
    assert(files[derived.file].slice(derived.location) == "class Derived(Alias): pass");
    assert(!index.classes[1].model);
    assert(index.classes[2].model);
    assert(index.classes[3].status == "dynamic_base");
    // A module-level helper captures the binding at use time, even if a
    // different name was in scope while the class was being constructed.
    assert(index.spelling(0, "pkg.net.Derived") == "Derived");
    assert(!index.spelling(0, "pkg.base.Base"));
    assert(index.spelling(1, "pkg.base.Base") == "ReExport");
    assert(index.spelling(2, "torch.nn.Module") == "Before");
    assert(index.diagnostics.size() == 1 && index.diagnostics[0].kind == "dynamic_base");
    assert(is_module_type("torch.nn.modules.linear.Linear"));
    assert(is_module_type("torch.nn.parallel.DistributedDataParallel"));
    assert(!is_module_type("vendor.Module") && !is_module_type("torch.nn.Parameter"));
}
