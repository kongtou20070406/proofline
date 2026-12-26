#include "application/source_report.hpp"
#include "application/source_exchange.hpp"
#include "application/source_physical.hpp"

#include <pybind11/stl.h>

#include <cmath>
#include <iomanip>
#include <sstream>

namespace proofline::bindings::source {
using namespace pybind11::literals;
using namespace semantics;
namespace ssa = transformation::tensor_ir;
namespace machine = transformation::machine;
namespace fusion = transformation::graph_fusion;
namespace deploy = transformation::deploy;

py::object
Locations::operator()(SourceSpan span) const {
    if (!span.known())
        return py::none();
    if (const auto it = rows_.find(span); it != rows_.end()) {
        // Literal strings and integers are immutable. The mapping itself
        // belongs to its caller, including in an editable saved image.
        PyObject* copy = PyDict_Copy(it->second.ptr());
        if (!copy)
            throw py::error_already_set();
        return py::reinterpret_steal<py::object>(copy);
    }
    const SourceMap& file = files_.at(span.file);
    const auto [line, column] = file.position(span.begin);
    const auto [end_line, end_column] = file.position(span.end);
    py::dict row = record(
        "file"_a = span.file,
        "path"_a = file.path,
        "begin"_a = span.begin,
        "end"_a = span.end,
        "line"_a = line,
        "column"_a = column,
        "end_line"_a = end_line,
        "end_column"_a = end_column
    );
    rows_.emplace(span, row);
    return row;
}

namespace {

constexpr auto schema = "proofline.source.v1";

SourceSpan
span(py::handle value) {
    if (value.is_none())
        return {};
    return {
        value["file"].cast<std::size_t>(),
        value["begin"].cast<std::size_t>(),
        value["end"].cast<std::size_t>()
    };
}

py::dict
inputs(const InputTypes& types) {
    py::dict rows;
    for (const auto& [key, type] : types)
        rows[py::str(key)] = value_type(type);
    return rows;
}

py::dict
refinements(const Refinements& projection) {
    const auto describe = [](const RefinedType& value) {
        return record(
            "type"_a = value_type(value.type),
            "tensor"_a = value.tensor,
            "none"_a = value.none,
            "rank"_a = value.rank,
            "axes"_a = value.axes,
            "cuda"_a = value.cuda,
            "contiguous"_a = value.contiguous,
            "dense_input_strides"_a = value.dense_input_strides,
            "storage"_a = value.storage
        );
    };
    py::list values, uses;
    for (const auto& [id, value] : projection.values) {
        py::dict row = describe(value);
        row["id"] = id;
        values.append(std::move(row));
    }
    for (const auto& [site, value] : projection.uses) {
        py::dict row = describe(value);
        row["user"] = site.first;
        row["operand"] = site.second;
        uses.append(std::move(row));
    }
    return record(
        "values"_a = std::move(values),
        "uses"_a = std::move(uses),
        "unreachable_blocks"_a = std::vector<Id>(
            projection.unreachable_blocks.begin(),
            projection.unreachable_blocks.end()
        )
    );
}

py::dict
linkage(const Linkage& linked, const Locations& loc) {
    py::list calls, functions;
    for (const CallEdge& edge : linked.calls) {
        py::dict call = record(
            "caller"_a = edge.caller,
            "site"_a = edge.site,
            "target"_a = edge.target,
            "receiver"_a = edge.receiver,
            "location"_a = loc(edge.location),
            "recursive"_a = edge.recursive,
            "original_target"_a = edge.original_target,
            "inputs"_a = inputs(edge.inputs),
            "bindings"_a = edge.bindings,
            "members"_a = inputs(edge.members)
        );
        if (edge.origin) {
            call["origin"] = *edge.origin;
            call["ordinal"] = edge.ordinal;
        }
        if (edge.possible)
            call["possible"] = true;
        calls.append(std::move(call));
    }
    for (const FunctionFacts& fn : linked.functions) {
        py::list facts;
        py::list slots;
        for (const auto& [id, children] : fn.slots) {
            py::list outputs;
            for (const TensorFacts& layer : children)
                outputs.append(value_type(layer.type));
            slots.append(record("id"_a = id, "outputs"_a = outputs));
        }
        for (const auto& [id, value] : fn.facts)
            facts.append(record(
                "id"_a = id,
                "type"_a = value_type(value.type),
                "dimensions"_a = value.dimensions,
                "scalar"_a = value.scalar,
                "flops"_a = value.flops,
                "constraints"_a = value.constraints
            ));
        functions.append(record(
            "symbol"_a = fn.symbol,
            "inputs"_a = inputs(fn.inputs),
            "bindings"_a = fn.bindings,
            "members"_a = inputs(fn.members),
            "slots"_a = slots,
            "refinements"_a = refinements(fn.refinements),
            "invariants"_a = refinements(fn.invariants),
            "facts"_a = facts
        ));
    }
    return record("roots"_a = linked.roots, "calls"_a = calls, "functions"_a = functions);
}

py::dict
quantity(const performance::Quantity& value) {
    py::list symbols;
    if (value.tape)
        for (const auto& name : value.tape->names())
            symbols.append(name);
    py::dict row =
        record("expression"_a = value.source, "symbols"_a = symbols, "value"_a = value.value);
    if (!value.error.empty())
        row["error"] = value.error;
    return row;
}

py::dict
analysis(const std::vector<performance::WorkSite>& sites, const performance::Dimensions& bindings) {
    py::list rows;
    for (const auto& site : sites) {
        py::list constraints;
        for (const auto& condition : site.constraints)
            constraints.append(quantity(condition));
        py::dict row = record(
            "function"_a = site.function,
            "id"_a = site.id,
            "block"_a = site.block,
            "status"_a = site.status,
            "constraints"_a = constraints,
            "flops"_a = py::none()
        );
        if (site.flops)
            row["flops"] = quantity(*site.flops);
        rows.append(row);
    }
    return record("bindings"_a = bindings, "sites"_a = rows);
}

py::list
placement(const std::vector<ssa::Placement>& items) {
    py::list rows;
    for (const auto& item : items)
        rows.append(record("value"_a = item.value, "space"_a = name(item.space)));
    return rows;
}

py::dict
execution_block(const ssa::Block& body, const Locations& loc) {
    py::list instructions, launches;
    for (const auto& op : body.instructions) {
        py::dict row = term(op.term, loc);
        row["origins"] = op.origins;
        row["storage"] = op.storage;
        row["version"] = op.version;
        row["input_versions"] = op.input_versions;
        row["fences"] = op.fences;
        instructions.append(row);
    }
    for (const auto& grid : body.launches) {
        launches.append(record(
            "anchor"_a = grid.anchor,
            "mapping"_a = name(grid.mapping),
            "cooperation"_a = name(grid.cooperation),
            "members"_a = grid.members,
            "inputs"_a = grid.inputs,
            "outputs"_a = grid.outputs,
            "dependencies"_a = grid.dependencies,
            "storage"_a = placement(grid.storage),
            "scratch"_a = placement(grid.scratch),
            "requirements"_a = grid.requirements
        ));
    }
    return record(
        "scope"_a = body.scope,
        "arguments"_a = body.arguments,
        "outputs"_a = body.outputs,
        "instructions"_a = instructions,
        "launches"_a = launches
    );
}

const char*
decision_action_name(calibration::DecisionAction action) {
    using calibration::DecisionAction;
    switch (action) {
    case DecisionAction::Accept:
        return "accept";
    case DecisionAction::ProbeRecommended:
        return "probe_recommended";
    case DecisionAction::Reject:
        return "reject";
    }
    return "reject";
}

} // namespace

py::dict
cost(const machine::Cost& value) {
    py::dict row = record(
        "work"_a = value.work,
        "bytes"_a = value.bytes,
        "scratch"_a = value.scratch,
        "launches"_a = value.launches,
        "occupancy"_a = value.occupancy,
        "us"_a = value.us,
        "setup_us"_a = value.setup_us,
        "peak_bytes"_a = value.peak_bytes,
        "retained_bytes"_a = value.retained_bytes,
        "saved_activation_bytes"_a = value.saved_activation_bytes
    );
    if (value.log_sigma > 0.)
        row["log_sigma"] = value.log_sigma;
    return row;
}

py::dict
decision(const machine::Decision& value) {
    py::list choices;
    for (const auto& variant : value.variants) {
        py::dict row = record(
            "name"_a = variant.name,
            "legal"_a = variant.legal,
            "library_call"_a = variant.library != machine::Library::None,
            "library_preferred"_a = variant.prefers_library(),
            "reason"_a = variant.reason,
            "score_us"_a = variant.score_us,
            "measured_us"_a = variant.measured_us,
            "peak_bytes"_a = machine::peak(variant),
            "measured_peak_bytes"_a = variant.measured_peak_bytes,
            "pareto"_a = variant.pareto,
            "feasible"_a = variant.feasible
        );
        if (variant.structural_gain)
            row["structural_gain"] = *variant.structural_gain;
        if (!variant.physical_name.empty())
            row["physical_name"] = variant.physical_name;
        if (variant.action)
            row["action"] = decision_action_name(*variant.action);
        if (variant.paired_log_sigma)
            row["paired_log_sigma"] = *variant.paired_log_sigma;
        if (variant.effective_min_gain)
            row["effective_min_gain"] = *variant.effective_min_gain;
        if (variant.cost.launches
            || variant.cost.us
            || variant.cost.work
            || variant.cost.bytes
            || variant.cost.setup_us
            || variant.cost.peak_bytes
            || variant.cost.retained_bytes)
            row["cost"] = cost(variant.cost);
        choices.append(std::move(row));
    }
    const auto& original = value.variants.front();
    const auto& selected = value.variants.at(value.selected);
    const auto before = machine::peak(original);
    const auto after = machine::peak(selected);
    std::optional<double> saved_bytes;
    if (before && after)
        saved_bytes = *before - *after;
    std::optional<double> saved_time;
    if (original.score_us && selected.score_us)
        saved_time = *original.score_us - *selected.score_us;
    py::dict out = record(
        "site"_a = value.site,
        "selected"_a = selected.name,
        "library_call"_a = selected.library != machine::Library::None,
        "peak_saving_bytes"_a = saved_bytes,
        "latency_saving_us"_a = saved_time,
        "alternatives"_a = choices,
        "requested"_a = value.requested,
        "reason"_a = value.reason
    );
    if (value.action)
        out["action"] = decision_action_name(*value.action);
    if (value.paired_log_sigma)
        out["paired_log_sigma"] = *value.paired_log_sigma;
    if (value.effective_min_gain)
        out["effective_min_gain"] = *value.effective_min_gain;
    return out;
}

namespace {

py::dict
machine_target(
    const app::Request& request,
    const deploy::Settings& settings,
    const machine::Target* local = nullptr
) {
    py::dict row = record(
        "gpu"_a = request.gpu,
        "vendor"_a = settings.vendor,
        "dtype"_a = settings.dtype,
        "explicit_dtype"_a = settings.explicit_dtype,
        "placement"_a = name(settings.placement),
        "device_policy"_a = name(settings.device_policy()),
        "allows_library_regions"_a = settings.allows_library_regions(),
        "allows_device_kernels"_a = settings.allows_device_kernels()
    );
    const auto* target = local ? local : request.target ? &*request.target : nullptr;
    row["objective"] =
        target && target->objective == machine::Objective::Memory ? "memory" : "latency";
    row["memory_budget"] = target ? target->memory_budget : std::nullopt;
    if (settings.training) {
        row["checkpoint_early_stop"] = settings.checkpoint_early_stop;
        row["checkpoint_us"] = settings.checkpoint_us;
    }
    if (settings.inference)
        row["decode_steps"] = settings.decode_steps;
    if (target) {
        const auto& t = *target;
        row["peak_flops"] = t.peak_flops;
        row["bandwidth"] = t.bandwidth;
        row["launch_us"] = t.launch_us;
        if (settings.decode_steps > 1 || t.host_launch_us || t.graph_capture_us) {
            row["host_launch_us"] = t.host_launch_us;
            row["graph_capture_us"] = t.graph_capture_us;
        }
        row["cache_bytes"] = t.cache_bytes;
        row["cache_bandwidth"] = t.cache_bandwidth;
        row["shared_bytes"] = t.shared_bytes;
        row["scalar_flops"] = t.scalar_flops;
        row["sms"] = t.sms;
        row["element_bytes"] = t.element_bytes;
        row["reuse"] = t.reuse;
        row["dispatch_us"] = t.dispatch_us;
        row["dram_seconds"] = t.dram_seconds;
        row["minimum_gain"] = t.minimum_gain;
        if (machine::uses_ktier(t)) {
            row["cost_model"] = "ktier";
            row["cache_regime"] = t.cache_regime == resources::CacheRegime::Cold ? "cold" : "warm";
            if (t.q_half_bytes > 0.)
                row["q_half_bytes"] = t.q_half_bytes;
            if (t.triton_wrapper_us > 0.)
                row["triton_wrapper_us"] = t.triton_wrapper_us;
            if (t.uncertainty_z > 0.)
                row["uncertainty_z"] = t.uncertainty_z;
            if (t.calibration) {
                row["calibrated"] = true;
                row["sigma_res"] = t.calibration->sigma_res;
                row["group_loo_mape_pct"] = t.calibration->group_loo_mape_pct;
            }
        }
    }
    return row;
}

py::dict
program_choice(
    const app::ProgramChoice& choice,
    const app::Request& request,
    const deploy::Settings& settings
) {
    const auto& selected = choice.decision.variants.at(choice.decision.selected);
    py::dict row = decision(choice.decision);
    row["scope"] = "program";
    row["peak_bytes"] = machine::peak(selected);
    row["score_us"] = selected.score_us;
    row["feasible"] = selected.feasible;
    row["target"] = machine_target(request, settings);
    auto options = row["alternatives"].cast<py::list>();
    for (std::size_t i = 0; i < choice.decision.variants.size(); ++i) {
        const auto& recipe = request.programs.at(choice.decision.variants[i].name);
        if (i)
            options[i].cast<py::dict>()["recipe"] = record(
                "objective"_a =
                    recipe.objective == machine::Objective::Memory ? "memory" : "latency",
                "memory_budget"_a = recipe.memory_budget,
                "choices"_a = recipe.choices
            );
    }
    return row;
}

py::dict
deployment(const app::Study& result, const Locations& loc, const app::Request& request) {
    const deploy::Plan& plan = *result.deployment;
    py::list decisions, changes, companions;
    for (const auto& selection : plan.decisions) {
        py::dict row = decision(selection.decision);
        row["symbol"] = selection.symbol;
        row["rule"] = selection.rule;
        row["location"] = loc(selection.anchor);
        row["origins"] = selection.origins;
        row["choice_ids"] = selection.choice_ids;
        if (selection.paired_saving_us && row["latency_saving_us"].is_none())
            row["latency_saving_us"] = *selection.paired_saving_us;
        row["calls"] = selection.calls;
        row["reason"] = selection.reason;
        if (selection.retention != deploy::Retention::None)
            row["state_owner"] =
                selection.retention == deploy::Retention::Request ? "request" : "model";
        if (!selection.checkpoints.empty()) {
            const auto& variants = selection.decision.variants;
            const machine::Cost& ordinary = variants.front().cost;
            auto options = row["alternatives"].cast<py::list>();
            for (std::size_t i = 0; i < variants.size(); ++i) {
                const machine::Cost& priced = variants[i].cost;
                py::list intervals;
                std::size_t blocks = 0;
                for (auto [begin, end] : selection.checkpoints[i]) {
                    blocks += end - begin;
                    intervals.append(py::make_tuple(begin, end));
                }
                options[i].cast<py::dict>()["replay"] = record(
                    "intervals"_a = intervals,
                    "blocks"_a = blocks,
                    "work"_a = priced.work - ordinary.work,
                    "bytes"_a = priced.bytes - ordinary.bytes,
                    "launches"_a = priced.launches - ordinary.launches,
                    "us"_a =
                        ordinary.us > 0. ? std::optional(priced.us - ordinary.us) : std::nullopt
                );
            }
        }
        decisions.append(std::move(row));
    }
    for (const auto& change : plan.changes)
        changes.append(record(
            "site"_a = change.site,
            "location"_a = loc(change.edit.span),
            "replacement"_a = change.edit.replacement
        ));
    for (const auto& revision : plan.revisions)
        if (!revision.sidecar.empty())
            companions.append(record("file"_a = revision.file, "name"_a = revision.sidecar));
    const auto& storage = plan.storage;
    std::optional<bool> fits;
    const auto* local = result.program_choice ? &result.program_choice->replay
                        : request.target      ? &*request.target
                                              : nullptr;
    if (local && local->memory_budget) {
        if (storage.peak_bytes() > *local->memory_budget)
            fits = false;
        else if (!storage.unpriced_regions)
            fits = true;
    }
    std::optional<double> peak;
    if (storage.priced_regions || !storage.unpriced_regions || storage.retained_bytes > 0.)
        peak = storage.peak_bytes();
    const auto retained = plan.retained_state();
    py::dict memory = record(
        "retained_bytes"_a = storage.retained_bytes,
        "model_retained_bytes"_a = retained.model_bytes,
        "request_retained_bytes"_a = retained.request_bytes,
        "workspace_bytes"_a = storage.workspace_bytes,
        "peak_bytes"_a = peak,
        "feasible"_a = fits,
        "priced_regions"_a = storage.priced_regions,
        "unpriced_regions"_a = storage.unpriced_regions
    );
    if (storage.checkpoint_peak_bytes) {
        memory["checkpoint_saved_bytes"] = *storage.checkpoint_saved_bytes;
        memory["checkpoint_peak_bytes"] = *storage.checkpoint_peak_bytes;
    }
    py::list regions;
    for (const auto& region : plan.device_regions)
        regions.append(record(
            "symbol"_a = region.symbol,
            "location"_a = loc(region.location),
            "entry"_a = region.entry,
            "inputs"_a = region.inputs,
            "launches"_a = region.launches,
            "kernels"_a = region.kernels,
            "providers"_a = region.providers,
            "folded"_a = region.folded,
            "choice_ids"_a = region.choice_ids,
            "performed"_a = region.performed
        ));
    py::list replay_costs;
    for (const auto& cost : plan.replay_costs)
        replay_costs.append(record(
            "symbol"_a = cost.symbol,
            "operations"_a = cost.operations,
            "input_bytes"_a = cost.input_bytes,
            "output_bytes"_a = cost.output_bytes,
            "submission_us"_a = cost.submission_us,
            "boundary_us"_a = cost.boundary_us,
            "selected"_a = cost.profitable() ? "replay" : "direct"
        ));
    py::dict deployed = record(
        "backend"_a = name(request.settings.backend),
        "dispatch"_a = name(request.settings.dispatch),
        "instrument_dispatch"_a = request.settings.instrument_dispatch,
        "cuda_graphs"_a = request.settings.cuda_graphs,
        "replay_entries"_a = plan.replay_entries,
        "replay_costs"_a = replay_costs,
        "device_regions"_a = regions,
        "placements"_a = placements(plan.placements),
        "inference"_a = request.settings.inference,
        "frozen"_a = request.settings.frozen,
        "training"_a = request.settings.training,
        "target"_a = machine_target(request, result.settings, local),
        "memory"_a = memory,
        "decisions"_a = decisions,
        "changes"_a = changes,
        "companions"_a = companions
    );
    if (result.program_choice)
        deployed["program"] = program_choice(*result.program_choice, request, result.settings);
    return deployed;
}

py::dict
optimization(const app::Study& result, const Locations& loc, const app::Request& request) {
    using transformation::rewrites::Numerics;
    const auto numerics = request.policy.numerics;
    py::list functions;
    for (const auto& fn : result.optimized->functions) {
        py::list edits, inlines, blocks, scopes, decisions;
        for (const auto& item : fn.decisions)
            decisions.append(decision(item));
        for (const auto& scope : fn.scopes)
            scopes.append(block(scope, loc));
        for (const auto& body : fn.blocks)
            blocks.append(execution_block(body, loc));
        for (const auto& edit : fn.edits) {
            py::dict row = record(
                "action"_a = name(edit.action),
                "before"_a = edit.before,
                "after"_a = edit.after
            );
            if (edit.action == ssa::Action::Reassociate) {
                row["original_work"] = edit.original_work;
                row["replacement_work"] = edit.replacement_work;
            }
            edits.append(row);
        }
        for (const auto& site : fn.inlines)
            inlines.append(record(
                "call"_a = site.call,
                "target"_a = site.target,
                "arguments"_a = site.arguments,
                "results"_a = site.results,
                "requirements"_a = site.requirements
            ));
        py::dict computation = computations(fn.computation);
        if (!fn.expanded.empty()) {
            py::list expanded;
            for (const ssa::Block& body : fn.expanded)
                expanded.append(execution_block(body, loc));
            computation["blocks"] = std::move(expanded);
        }
        functions.append(record(
            "symbol"_a = fn.symbol,
            "scopes"_a = scopes,
            "computation"_a = computation,
            "patterns"_a = standard_patterns(fn.patterns),
            "blocks"_a = blocks,
            "outputs"_a = fn.outputs,
            "edits"_a = edits,
            "inlines"_a = inlines,
            "decisions"_a = decisions,
            "gpu_choices"_a = gpu_choices(result.graph_plans.at(fn.symbol))
        ));
    }
    const char* contract = numerics == Numerics::Exact       ? "exact"
                           : numerics == Numerics::Algebraic ? "algebraic"
                                                             : "numerical";
    return record(
        "semantics"_a = contract,
        "functions"_a = functions,
        "product_choices"_a = product_plans(result.plans.products),
        "weight_choices"_a = weight_choices(result.plans.weights),
        "row_choices"_a = row_choices(result.plans.demand),
        "decode_choices"_a = decode_choices(result.plans.decode),
        "spatial_choices"_a = spatial_choices(result.plans.spatial),
        "training_choices"_a = training_choices(result.plans.training),
        "target"_a = machine_target(
            request,
            result.settings,
            result.program_choice ? &result.program_choice->replay : nullptr
        )
    );
}

} // namespace

app::Image
read_image(const py::dict& document) {
    if (!document.contains("schema") || document["schema"].cast<std::string>() != schema)
        throw std::invalid_argument("Expected a proofline.source.v1 document");
    if (!document.contains("program"))
        throw std::invalid_argument("Use source compile to save a semantic program");
    app::Image image;
    for (const py::handle row : document["files"]) {
        image.files.push_back(
            {row["path"].cast<std::string>(),
             row["module"].cast<std::string>(),
             row["package"].cast<bool>(),
             row["size"].cast<std::size_t>(),
             row["lines"].cast<std::vector<std::size_t>>(),
             row.contains("revision") ? row["revision"].cast<std::string>() : std::string{}}
        );
        image.files.back().validate();
    }
    for (const py::handle row : document["classes"])
        image.classes.push_back(
            {row["symbol"].cast<std::string>(),
             row["module"].cast<std::string>(),
             row["qualname"].cast<std::string>(),
             row["status"].cast<std::string>(),
             span(row["location"]),
             span(row["definition"]),
             row["bases"].cast<std::vector<std::string>>(),
             row["mro"].cast<std::vector<std::string>>(),
             row["source"].cast<std::string>()}
        );
    for (const py::handle row : document["diagnostics"])
        image.diagnostics.push_back(
            {row["kind"].cast<std::string>(),
             row["message"].cast<std::string>(),
             span(row["location"])}
        );
    image.program = read_program(document["program"].cast<py::dict>());
    return image;
}

py::dict
report(const app::Study& result, const std::string& stage, const app::Request& request) {
    const ReportKeys keys;
    const app::Image& image = result.image;
    const Locations loc(image.files);
    py::list files, classes, diagnostics;
    for (const SourceMap& file : image.files)
        files.append(record(
            "path"_a = file.path,
            "module"_a = file.module,
            "package"_a = file.package,
            "size"_a = file.size,
            "lines"_a = file.lines,
            "revision"_a = file.revision
        ));
    for (const auto& cls : image.classes)
        classes.append(record(
            "symbol"_a = cls.symbol,
            "name"_a = cls.qualname.substr(cls.qualname.rfind('.') + 1),
            "module"_a = cls.module,
            "qualname"_a = cls.qualname,
            "status"_a = cls.status,
            "location"_a = loc(cls.location),
            "definition"_a = loc(cls.definition),
            "bases"_a = cls.bases,
            "mro"_a = cls.mro,
            "source"_a = cls.source
        ));
    for (const auto& diagnostic : image.diagnostics)
        diagnostics.append(record(
            "kind"_a = diagnostic.kind,
            "message"_a = diagnostic.message,
            "location"_a = loc(diagnostic.location)
        ));
    py::dict output = record(
        "schema"_a = schema,
        "stage"_a = stage,
        "files"_a = files,
        "classes"_a = classes,
        "diagnostics"_a = diagnostics
    );
    if (image.program)
        output["program"] = program(*image.program, loc);
    if (result.linked)
        output["linkage"] = linkage(*result.linked, loc);
    if (result.analysis)
        output["analysis"] = analysis(*result.analysis, request.dimensions);
    if (result.optimized)
        output["optimization"] = optimization(result, loc, request);
    if (result.deployment)
        output["deployment"] = deployment(result, loc, request);
    else if (result.program_choice)
        output["optimization"].cast<py::dict>()["program"] =
            program_choice(*result.program_choice, request, result.settings);
    return output;
}

namespace {

void
operands(std::ostream& out, const std::vector<Id>& args) {
    std::string_view sep;
    for (const Id arg : args) {
        out << sep << "%" << arg;
        sep = ", ";
    }
}

void
allocation(std::ostream& out, double bytes) {
    // Keep an exact scalar when it needs a fractional IEC unit.
    for (const char* unit : {"B", "KiB", "MiB", "GiB", "TiB"}) {
        if (bytes < 1024. || std::fmod(bytes, 1024.) != 0. || unit[0] == 'T') {
            out << bytes << unit;
            return;
        }
        bytes /= 1024.;
    }
}

void
metrics(std::ostream& out, const machine::Variant& variant) {
    if (variant.score_us)
        out << " " << *variant.score_us << "us";
    else if (variant.cost.work)
        out << " " << variant.cost.work << " FLOPs";
    if (const auto bytes = machine::peak(variant)) {
        out << (variant.measured_peak_bytes ? " measured_peak=" : " peak=");
        allocation(out, *bytes);
    }
    if (variant.cost.retained_bytes) {
        out << " resident=";
        allocation(out, variant.cost.retained_bytes);
    }
    if (variant.cost.saved_activation_bytes) {
        out << " saved_tape=";
        allocation(out, *variant.cost.saved_activation_bytes);
    }
    if (variant.feasible == false)
        out << " over-budget";
}

void
instruction(std::ostream& out, const Term& term) {
    out << "    %" << term.id << " = " << term.op << "(";
    operands(out, term.inputs);
    out << ")";
    if (!term.target.empty())
        out << " @" << term.target;
    if (!term.receiver.empty())
        out << " [" << term.receiver << "]";
    for (const auto& [key, value] : term.attributes)
        if (key == "name" || key == "value")
            out << " " << value;
    if (term.type.shape) {
        out << " : " << term.type.dtype << "[";
        std::string_view sep;
        for (const std::string& dim : *term.type.shape) {
            out << sep << dim;
            sep = ",";
        }
        out << "]";
    }
}

} // namespace

std::string
render(const app::Study& result, const app::Request& request, bool diagnostics) {
    std::ostringstream out;
    out << std::setprecision(15);
    const app::View view = request.view;
    const app::Image& image = result.image;
    const auto at = [&](SourceSpan span) {
        if (span.known()) {
            const SourceMap& file = image.files.at(span.file);
            const auto [line, column] = file.position(span.begin);
            out << "  " << file.path << ":" << line << ":" << column;
        }
        out << '\n';
    };
    if (image.program)
        for (const auto& fn : image.program->functions)
            if (const auto why = fn.attributes.find("trace.error"); why != fn.attributes.end())
                out << "Trace prefix @" << fn.symbol << ": " << why->second << '\n';
    if (view == app::View::Index || view == app::View::Extract) {
        out << image.files.size() << " files, " << image.classes.size() << " classes\n";
        for (const auto& cls : image.classes) {
            out << cls.symbol << " [" << cls.status << "]";
            at(cls.location);
            if (view == app::View::Extract)
                out << cls.source << "\n\n";
        }
    } else if (result.optimized) {
        if (diagnostics)
            out
                << "workload: "
                << name(result.settings.placement)
                << ", "
                << result.settings.dtype
                << "; device policy: "
                << name(result.settings.device_policy())
                << "; numerics: "
                << fusion::contract(request.policy.numerics)
                << '\n';
        if (result.program_choice) {
            const auto& choice = result.program_choice->decision;
            const auto& selected = choice.variants.at(choice.selected);
            out << "measured program -> " << selected.name;
            metrics(out, selected);
            out << '\n';
            if (diagnostics)
                for (const auto& variant : choice.variants)
                    if (variant.pareto) {
                        out << "  Pareto " << variant.name;
                        metrics(out, variant);
                        out << '\n';
                    }
        }
        for (const auto& fn : result.optimized->functions) {
            out << "func @" << fn.symbol << '\n';
            for (const auto& choice : fn.decisions) {
                out
                    << "  machine "
                    << choice.site
                    << " -> "
                    << choice.variants.at(choice.selected).name;
                for (const auto& variant : choice.variants) {
                    if (!variant.score_us && !machine::peak(variant))
                        continue;
                    out << "  " << variant.name << ":";
                    metrics(out, variant);
                }
                out << '\n';
            }
            for (const auto& site : fn.inlines)
                out << "  inline %" << site.call << " @" << site.target << '\n';
            for (const auto& edit : fn.edits) {
                out << "  " << name(edit.action) << " ";
                operands(out, edit.before);
                if (!edit.after.empty()) {
                    out << " -> ";
                    operands(out, edit.after);
                }
                if (edit.action == ssa::Action::Reassociate)
                    out
                        << "  "
                        << edit.original_work
                        << " -> "
                        << edit.replacement_work
                        << " FLOPs";
                out << '\n';
            }
            for (const auto& body : fn.blocks) {
                out << "  scope " << body.scope << '\n';
                for (const auto& op : body.instructions) {
                    instruction(out, op.term);
                    at(op.term.location);
                }
                for (const auto& launch : body.launches) {
                    out
                        << "    gpu.candidate "
                        << name(launch.mapping)
                        << " "
                        << name(launch.cooperation)
                        << " (";
                    operands(out, launch.members);
                    out << ")\n";
                }
            }
            if (diagnostics) {
                for (const auto& [id, call] : fn.computation.calls) {
                    out << "  compute %" << id << " [" << call.member << "]:";
                    for (const Id step : call.steps) {
                        const auto* op = fn.computation.step(step);
                        if (!op)
                            continue;
                        out << " %" << step << " = " << op->op << "(";
                        operands(out, op->inputs);
                        out << ")";
                    }
                    out << '\n';
                }
            }
            for (const auto& group : result.graph_plans.at(fn.symbol)) {
                out << "  gpu.region %" << group.root << ":";
                for (const auto& alternative : group.alternatives) {
                    out << ' ' << name(alternative.strategy) << " (";
                    if (alternative.library_call)
                        out << "library call";
                    else if (alternative.launches.empty())
                        out << "library operations";
                    else {
                        out << alternative.launches.size() << " generated launches";
                        if (!alternative.library.empty())
                            out << " + library";
                    }
                    if (alternative.port_issue && diagnostics)
                        out << ", " << alternative.port_issue->reason();
                    if (alternative.cost && alternative.cost->us > 0.)
                        out << ", " << alternative.cost->us << "us";
                    if (alternative.cost && alternative.cost->peak_bytes) {
                        out << ", peak=";
                        allocation(out, *alternative.cost->peak_bytes);
                    }
                    out << ')';
                }
                if (group.decision) {
                    const auto& local = *group.decision;
                    out << " -> " << local.variants.at(local.selected).name;
                }
                if (diagnostics) {
                    out << "  [" << group.id << "] -> ";
                    operands(out, group.outputs);
                }
                out << '\n';
            }
        }
        if (result.deployment) {
            if (diagnostics) {
                for (const deploy::DeviceRegion& region : result.deployment->device_regions) {
                    out << "region " << region.entry << ":";
                    for (std::size_t i = 0; i < region.providers.size(); ++i)
                        out << ' ' << region.providers[i] << '(' << region.kernels[i] << ')';
                    out << '\n';
                }
                for (const auto& binding : result.deployment->placements) {
                    out
                        << "placement "
                        << binding.choice_id
                        << " -> "
                        << placement_status(binding.state);
                    if (!binding.reason.empty())
                        out << ": " << binding.reason;
                    out << '\n';
                }
                out
                    << "source dispatch: "
                    << name(request.settings.dispatch)
                    << ", instrumentation: "
                    << (request.settings.instrument_dispatch ? "on" : "off")
                    << ", CUDA graphs: "
                    << (result.settings.allows_cuda_graphs() ? "auto" : "off")
                    << '\n';
            }
            for (const auto& entry : result.deployment->replay_entries)
                out << "source CUDA graph replay @" << entry << '\n';
            const auto& storage = result.deployment->storage;
            if (storage.priced_regions) {
                const auto retained = result.deployment->retained_state();
                out << "source storage: ";
                allocation(out, storage.peak_bytes());
                out << " peak (";
                if (retained.request_bytes
                    && *retained.request_bytes > 0.
                    && retained.model_bytes) {
                    allocation(out, *retained.model_bytes);
                    out << " model + ";
                    allocation(out, *retained.request_bytes);
                    out << " request + ";
                } else {
                    allocation(out, storage.retained_bytes);
                    out << " resident + ";
                }
                allocation(out, storage.workspace_bytes);
                out
                    << " workspace), "
                    << storage.priced_regions
                    << " priced, "
                    << storage.unpriced_regions
                    << " unpriced regions\n";
                if (!retained.request_bytes)
                    out << "request state: symbolic size\n";
                if (storage.checkpoint_peak_bytes) {
                    out << "training regions: ";
                    allocation(out, *storage.checkpoint_saved_bytes);
                    out << " saved after forward, ";
                    allocation(out, *storage.checkpoint_peak_bytes);
                    out << " peak including replay\n";
                }
            }
            for (const auto& item : result.deployment->decisions) {
                const auto& choice = item.decision;
                out
                    << "source "
                    << item.rule
                    << " @"
                    << item.symbol
                    << " -> "
                    << choice.variants.at(choice.selected).name;
                metrics(out, choice.variants.at(choice.selected));
                at(item.anchor);
                if (diagnostics) {
                    out << "  " << choice.site << ": " << item.reason << '\n';
                    for (const auto& variant : choice.variants)
                        if (variant.pareto
                            && (variant.score_us || machine::peak(variant) || variant.cost.work)) {
                            out << "    Pareto " << variant.name;
                            metrics(out, variant);
                            out << '\n';
                        }
                }
            }
        }
    } else if (result.analysis) {
        out << "Work per site, conditional on its path and input dimensions\n";
        for (const auto& site : *result.analysis) {
            if (!site.flops && site.constraints.empty())
                continue;
            out << site.function << " %" << site.id << " [" << site.status << "]";
            if (site.flops) {
                out << "  " << site.flops->source;
                if (site.flops->value)
                    out << " = " << *site.flops->value;
                out << " FLOPs";
            }
            for (const auto& condition : site.constraints)
                out << "  where " << condition.source;
            out << '\n';
        }
    } else if (result.linked) {
        for (const auto& symbol : result.linked->roots)
            out << "root @" << symbol << '\n';
        for (const auto& edge : result.linked->calls) {
            out
                << edge.caller
                << " %"
                << edge.site
                << " -> "
                << (edge.target.empty() ? edge.original_target : edge.target);
            if (!edge.receiver.empty())
                out << " [" << edge.receiver << "]";
            at(edge.location);
        }
    } else if (image.program) {
        for (const auto& fn : image.program->functions) {
            out << "func @" << fn.symbol;
            at(fn.location);
            std::optional<Id> scope;
            for (const auto& op : fn.terms) {
                if (scope != op.block) {
                    scope = op.block;
                    out << "  scope " << op.block << '\n';
                }
                instruction(out, op);
                at(op.location);
            }
        }
    }
    if (diagnostics)
        for (const auto& diagnostic : image.diagnostics) {
            out << diagnostic.kind << ": " << diagnostic.message;
            at(diagnostic.location);
        }
    return out.str();
}

} // namespace proofline::bindings::source
