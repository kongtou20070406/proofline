#include "proofline/application/source.hpp"

#include <cassert>

namespace {

// An embedding using the native SDK may have neither CPython nor a target
// profile. Deployment constraints still apply to the same physical problem.
void
offline_placement() {
    using namespace proofline;
    using namespace proofline::semantics;
    namespace source = application::source;
    namespace deploy = transformation::deploy;
    source::Image image;
    Function& fn = image.program.emplace().functions.emplace_back();
    fn.symbol = "feature";
    fn.parameters = {"x", "y"};
    fn.blocks.push_back({0, 0, "entry"});
    fn.terms = {
        {17, "argument", {}, Effect::Pure, {}, 0, {}, {}, {}, {{"name", "x"}}},
        {21, "argument", {}, Effect::Pure, {}, 0, {}, {}, {}, {{"name", "y"}}},
        {55, "add", {17, 21}},
        {73, "relu", {55}}
    };
    fn.outputs = {73};
    source::Request request;
    request.view = source::View::Optimize;
    request.link.entry = fn.symbol;
    const ValueType value{Shape{"11", "37"}, "float16"};
    request.link.inputs = {{"x", value}, {"y", value}};
    const source::Study portable = source::study(image, request);
    assert(!portable.deployment && portable.image.files.empty());
    assert(portable.settings.dtype == "fp16" && !portable.settings.explicit_dtype);
    assert(portable.settings.device_policy() == deploy::DevicePolicy::Portable);
    const auto& plans = portable.graph_plans.at(fn.symbol);
    assert(plans.size() == 1);
    const auto& cut = plans.front();
    assert(!cut.id.empty() && cut.root == 73);
    assert(cut.outputs == std::vector<Id>{73});
    assert(cut.decision && cut.decision->selected);
    const auto& selected = cut.decision->variants.at(cut.decision->selected);
    assert(!selected.score_us);
    assert(selected.cost.bytes == 11 * 37 * 3 * sizeof(std::uint16_t));

    // Legacy native callers specifying settings.dtype directly keep explicit
    // dtype semantics identical to the Python bindings.
    source::Request explicit_fp32 = request;
    explicit_fp32.settings.dtype = "fp32";
    const source::Study forced = source::study(image, explicit_fp32);
    assert(forced.settings.dtype == "fp32" && forced.settings.explicit_dtype);
    const auto& forced_cut = forced.graph_plans.at(fn.symbol).front();
    assert(forced_cut.id == cut.id && forced_cut.dtype == "fp32");
    assert(
        forced_cut.alternatives.front().port_issue
        && forced_cut.alternatives.front().port_issue->kind
               == transformation::graph_fusion::PortIssue::Kind::Dtype
    );
    assert(forced_cut.decision && forced_cut.decision->selected == 0);

    for (auto& [name, type] : request.link.inputs)
        type.device = "cpu";
    const source::Study cpu = source::study(image, request);
    const auto& cpu_cut = cpu.graph_plans.at(fn.symbol).front();
    assert(cpu.settings.device_policy() == deploy::DevicePolicy::NonCudaPlacement);
    assert(cpu_cut.id == cut.id && cpu_cut.members == cut.members);
    assert(cpu_cut.decision && cpu_cut.decision->selected == 0);
    assert(cpu.optimized->functions.front().blocks.size() == 1);

    // Non-CUDA NPU placement (e.g. Huawei Ascend torch_npu) keeps physical graph
    // choices inspectable while preventing CUDA-only kernel realization.
    for (auto& [name, type] : request.link.inputs)
        type.device = "npu:0";
    const source::Study npu = source::study(image, request);
    const auto& npu_cut = npu.graph_plans.at(fn.symbol).front();
    assert(npu.settings.placement == Placement::Other);
    assert(npu.settings.device_policy() == deploy::DevicePolicy::NonCudaPlacement);
    assert(npu_cut.id == cut.id && npu_cut.decision && npu_cut.decision->selected == 0);
    assert(device_hint("npu") == Placement::Other && device_hint("npu:0") == Placement::Other);
    assert(device_hint("mlu:0") == Placement::Other && device_hint("musa:0") == Placement::Other);
    assert(device_hint("tpu:0") == Placement::Other);
}

} // namespace

int
main() {
    offline_placement();
    using namespace proofline;
    using namespace proofline::application::source;
    using namespace proofline::semantics;
    const auto map = SourceMap::index("模型.py", "模型", false, "类\r\n测试\n");
    assert(map.offset({2, 0}) == 5);
    assert(map.position(11).line == 2);
    assert(map.position(11).column == 6);
    Program graph;
    auto& fn = graph.functions.emplace_back();
    fn.symbol = "branch";
    fn.parameters = {"x"};
    fn.blocks.push_back({0, 0, "entry"});
    Term& x = fn.terms.emplace_back();
    x.id = 0;
    x.op = "argument";
    x.attributes["name"] = "x";
    fn.terms.push_back({1, "relu", {0}});
    fn.terms.push_back({2, "relu", {0}});
    fn.terms.push_back({3, "mul", {1, 2}});
    fn.outputs = {3};
    Request request;
    request.view = View::Optimize;
    request.link.inputs["x"].shape = Shape{"batch", "16"};
    Image image;
    image.program = std::move(graph);
    const auto result = study(std::move(image), request);
    assert(result.image.program->functions.front().terms.size() == 4);
    const auto& body = result.optimized->functions.front();
    assert(body.blocks.front().instructions.size() == 3);
    assert(body.blocks.front().instructions.back().term.inputs == std::vector<Id>({1, 1}));
}
