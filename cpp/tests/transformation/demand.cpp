#include "proofline/transformation/deployment.hpp"

#include <array>
#include <cassert>

namespace {
using namespace proofline::semantics;
using namespace proofline::semantics::python;
using namespace proofline::transformation;

struct RowConsumer {
    std::array<SourceFile, 1> files;
    Index index = index_project({});
    Program program;
    tensor_ir::Module optimized;
    rewrites::RewritePolicy policy;
    deploy::Settings settings;
    SourceSpan operand;

    RowConsumer() {
        auto& file = files[0];
        file.path = "head.py";
        file.module = "head";
        file.text = "def head(x): return relu(x)[..., -2:, :]";
        const auto span = [&](std::string_view text) {
            const auto begin = file.text.find(text);
            return SourceSpan{0, begin, begin + text.size()};
        };
        auto& tree = file.tree;
        auto& root = tree.add("Module", {0, 0, file.text.size()});
        auto& call = tree.add("Call", span("relu(x)"));
        auto& x = tree.add("Name", {0, call.location.end - 2, call.location.end - 1});
        operand = x.location;
        x.fields = {{"id", "x"}};
        call.fields = {{"args", &x}};
        auto& all = tree.add("Constant", span("..."));
        all.fields = {{"value_type", "ellipsis"}};
        auto& number = tree.add("Constant", span("2"));
        number.fields = {{"value_type", "int"}, {"value", "2"}};
        auto& minus = tree.add("USub", {});
        auto& neg = tree.add("UnaryOp", span("-2"));
        neg.fields = {{"op", &minus}, {"operand", &number}};
        auto& rows = tree.add("Slice", span("-2:"));
        rows.fields = {{"lower", &neg}};
        auto& features = tree.add("Slice", {0, file.text.size() - 2, file.text.size() - 1});
        auto& index = tree.add("Tuple", span("..., -2:, :"));
        index.fields = {{"elts", Field::Children{&all, &rows, &features}}};
        auto& result = tree.add("Subscript", span("relu(x)[..., -2:, :]"));
        result.fields = {{"value", &call}, {"slice", &index}};
        root.fields = {{"body", &result}};

        auto& fn = program.functions.emplace_back();
        fn.symbol = "head.head";
        fn.parameters = {"x"};
        fn.blocks = {{0, 0, "entry"}};
        fn.terms = {
            {0, "argument"},
            {1, "relu", {0}, Effect::Pure, call.location},
            {.id = 2,
             .op = "constant",
             .location = all.location,
             .attributes = {{"kind", "ellipsis"}, {"value", "..."}}},
            {.id = 3,
             .op = "constant",
             .location = number.location,
             .attributes = {{"kind", "int"}, {"value", "2"}}},
            {4, "neg", {3}, Effect::Pure, neg.location},
            {.id = 5,
             .op = "slice",
             .inputs = {4},
             .location = rows.location,
             .attributes = {{"lower", "0"}}},
            {6, "slice", {}, Effect::Pure, features.location},
            {7, "tuple", {2, 5, 6}, Effect::Pure, index.location},
            {8, "getitem", {1, 7}, Effect::Pure, result.location},
            {9, "return", {8}, Effect::Host}
        };
        fn.outputs = {8};
        policy.numerics = rewrites::Numerics::Algebraic;
        settings.inference = true;
    }

    deploy::Families
    plan() const {
        Linkage linked;
        linked.program = program;
        linked.roots = {"head.head"};
        return demand(deploy::Context(files, index, program, linked, optimized, policy, settings));
    }
};

void
partial_workload(const RowConsumer& fixture) {
    // A native client can already ask which rows are demanded before it
    // knows the shapes of all entries. A sibling's facts belong to it alone.
    Linkage linked;
    linked.program = fixture.program;
    auto& sibling = linked.program.functions.emplace_back();
    sibling.symbol = "head.sibling";
    sibling.parameters = {"x"};
    sibling.terms = {{0, "argument"}, {1, "relu", {0}}};
    sibling.outputs = {1};
    linked.roots = {"head.head", sibling.symbol};
    linked.functions.push_back({.symbol = sibling.symbol, .bindings = {{"width", "128"}}});
    const auto& head = linked.program.functions.front();
    const auto query = [&]() {
        return deploy::Analysis(
            linked.program,
            linked,
            fixture.optimized,
            fixture.policy,
            fixture.settings
        );
    };
    {
        const auto analysis = query();
        assert(!analysis.summary(head.symbol));
        assert(analysis.facts_for(head).bindings.empty());
        assert(analysis.facts_for(sibling).bindings.at("width") == "128");
        const auto plans = deploy::plan_workload(analysis);
        assert(plans.demand.demands.size() == 1);
        assert(plans.demand.demands.front().symbol == head.symbol);
    }
    linked.functions.push_back({.symbol = head.symbol, .bindings = {{"width", "32"}}});
    const auto analysis = query();
    assert(analysis.facts_for(head).bindings.at("width") == "32");
    assert(analysis.facts_for(sibling).bindings.at("width") == "128");
}

} // namespace

int
main() {
    RowConsumer fixture;
    partial_workload(fixture);
    // The demand survives dropping every source span and the entire syntax
    // tree. Rendering that demand is a separate query against a checkout.
    {
        Linkage linked;
        linked.program = fixture.program;
        linked.roots = {"head.head"};
        auto& fn = linked.program.functions.front();
        for (auto& term : fn.terms)
            term.location = {};
        const deploy::Analysis
            analysis(linked.program, linked, fixture.optimized, fixture.policy, fixture.settings);
        const auto plans = deploy::tail::plan(analysis);
        assert(plans.demands.size() == 1);
        const auto& demand = plans.demands.front();
        assert(demand.rows.suffix == 2 && demand.pushdown);
        assert(demand.pushdown->producer == 1 && demand.origins.back() == 1);
        fn.outputs.push_back(1);
        assert(deploy::tail::plan(analysis).demands.empty());
    }
    const auto families = fixture.plan();
    assert(families.size() == 1 && families[0].rule == "row_demand");
    const auto& choice = families[0].alternatives.front();
    assert(choice.name == "slice_pushdown" && choice.edits.size() == 1);
    assert(choice.edits[0].span == fixture.operand);
    assert(choice.edits[0].replacement.contains("[..., -2:, :]"));
    // A second consumer of the full tensor changes the demanded range.
    auto& fn = fixture.program.functions.front();
    fn.terms.push_back({10, "sum", {1}});
    assert(fixture.plan().empty());
    fn.terms.pop_back();
    fn.terms[1].op = "sum";
    assert(fixture.plan().empty());
    fn.terms[1].op = "relu";
    fixture.settings.inference = false;
    assert(fixture.plan().empty());
    fixture.settings.frozen = true;
    assert(fixture.plan().size() == 1);
    fixture.policy.numerics = rewrites::Numerics::Exact;
    assert(fixture.plan().empty());
}
