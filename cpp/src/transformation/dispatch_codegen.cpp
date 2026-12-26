#include "dispatch_codegen.hpp"
#include "dispatch_specialization.hpp"
#include "proofline/semantics/source_map.hpp"
#include "source_text.hpp"
#include "weights.hpp"

#include <algorithm>
#include <map>
#include <set>

namespace proofline::transformation::deploy::detail {
namespace {

using graph_fusion::DeviceSite;
using graph_fusion::join;
using kernels::KernelFamily;
using semantics::RefinedType;
using Strings = std::vector<std::string>;
using Number = std::optional<std::int64_t>;
using std::to_string;

std::string
tuple(std::span<const std::string> values) {
    return "(" + join(values) + (values.size() == 1 ? ",)" : ")");
}

// Admission and the prepared schedule cache see the live source state.
// Change representation only at the actual launch, after every operand
// in this region was accepted, including on warm calls after a reload.
std::string
launch_args(const KernelCall& call, Strings args) {
    for (const auto port : call.materialize)
        args[port] = "(" + args[port] + ").contiguous()";
    if (!call.prepared_rhs.empty())
        args[call.right()] = call.prepared_rhs;
    return tuple(args);
}

// A producer's domain is available before its output storage exists. Reuse
// the incoming geometry for shape-preserving kernels, and substitute the
// right factor's output dimension for a matrix product.
struct Geometry {
    std::string shape, count, rank;
    std::string order; // A prior launch's compact physical order, if data-dependent.
};

std::string
tile_table(const DeviceSite& site, const Geometry& x) {
    const auto family = site.kernel.program.family;
    std::string key = family == KernelFamily::Gemm        ? x.count + " // " + x.shape + "[-1]"
                      : family == KernelFamily::Pointwise ? x.count
                                                          : x.shape + "[-1]";
    // The target table is finite. Select at a miss, never on a warm launch.
    Strings bounds, tiles;
    for (const auto& [limit, block, warps] : site.guard.buckets) {
        bounds.push_back(to_string(limit));
        tiles.push_back("(" + to_string(block) + ", " + to_string(warps) + ")");
    }
    return tuple(tiles) + "[_bucket(" + tuple(bounds) + ", " + key + ")]";
}

struct Body {
    std::string source;
    int indent{};

    void
    line(const std::string& value) {
        source.append(indent * 4, ' ');
        source += value + "\n";
    }
};

class Emitter {
    const Context& ctx;
    Region& region;
    const DeviceSite& first;
    std::vector<Helper>& helpers;
    Runtime runtime;
    std::vector<KernelCall> calls;
    Strings ports, tensors, outputs;
    std::set<std::string, std::less<>> epsilons, suffixes;
    std::vector<Strings> releases;
    std::map<std::string, RefinedType, std::less<>> proven;
    std::map<std::string, Geometry, std::less<>> geometry;
    std::set<std::string> checked;
    Body py;
    std::string cache;

    [[nodiscard]] Geometry
    domain(const std::string& port) const {
        if (const auto it = geometry.find(port); it != geometry.end())
            return it->second;
        return {port + ".shape", port + ".numel()", port + ".ndim"};
    }

    void
    add(std::string key, std::string code) {
        helpers.push_back({first.span.file, std::move(key), std::move(code), first.sidecar});
    }

    void
    folded(std::string property) {
        auto& features = region.boundary.folded;
        if (std::ranges::find(features, property) == features.end())
            features.push_back(std::move(property));
    }

    void
    install(const RegionLaunch& launch, const PortFacts& facts) {
        const DeviceSite& site = *launch.site;
        KernelCall call(launch, facts, runtime);
        if (const auto weight = site.kernel.prepared_weight) {
            const auto& raw = launch.operands.at(call.right());
            call.prepared_rhs = weights_detail::prepared_matrix(
                ctx,
                site.span,
                *weight,
                launch.owner,
                raw,
                helpers,
                site.sidecar
            );
            folded(raw + ".prepare=transpose_contiguous");
        }
        if (site.kernel.dynamic_epsilon())
            epsilons.insert(launch.operands.back());
        if (!launch.suffix.empty())
            suffixes.insert(launch.suffix);
        for (std::size_t i = 0; i < call.count(); ++i) {
            const auto& port = launch.operands[i];
            proven.try_emplace(port, call.facts[i].invariant);
            if (!call.maps.empty() && !call.maps[i].shape.empty()) {
                Strings strides;
                for (auto stride : call.maps[i].strides)
                    strides.push_back(to_string(stride));
                folded(port + ".strides=" + tuple(strides));
            }
        }
        for (const auto port : call.materialize)
            folded(launch.operands[port] + ".materialize=contiguous");
        if (!call.output.shape.empty()) {
            Strings strides;
            for (auto stride : call.output.strides)
                strides.push_back(to_string(stride));
            folded(outputs.back() + ".strides=" + tuple(strides));
        }
        if (call.rotary)
            folded(site.key + ".rotary_rank=" + to_string(call.rotary->rank));
        runtime.layout |= call.strided;
        runtime.live_order |= call.live_order();
        runtime.reductions |= site.guard.max_width != 0;
        runtime.broadcast |= call.broadcast();
        const auto symbol = call.library()
                                ? std::string(kernels::library_epilogue_symbol(call.program))
                                : std::string{};
        if (call.library())
            folded(site.key + ".implementation=" + symbol);
        else if (call.tile.dynamic) {
            if (!runtime.direct)
                add("gpu.0.buckets", "from bisect import bisect_left as _bucket\n");
        } else
            folded(
                site.key
                + ".tile="
                + std::to_string(call.tile.block)
                + "x"
                + std::to_string(call.tile.warps)
            );

        const kernels::Backend backend = ctx.settings.kernel_backend();
        if (call.fixed_width)
            folded(site.key + ".width=" + to_string(*call.fixed_width));
        if (call.product.k)
            folded(site.key + ".k=" + to_string(*call.product.k));
        if (call.product.n)
            folded(site.key + ".n=" + to_string(*call.product.n));
        // Lower once. Name-independent source is the identity even when
        // several regions refer to this implementation. Keep the existing
        // canonical spelling for previously published kernel names.
        const std::string code = call.launcher(backend, "@K@", runtime);
        const auto key = "k" + semantics::source_key(syntax::expand(code, "@K@", "shared"));
        call.name = "_launch_" + key;
        add("gpu.1." + key, syntax::expand(code, "@K@", key));
        region.boundary.launches.push_back(site.key);
        region.boundary.providers.push_back(
            call.library()   ? "torch"
            : runtime.triton ? "triton"
                             : "cuda"
        );
        region.boundary.kernels.push_back(call.library() ? symbol : key);
        calls.push_back(std::move(call));
    }

    // One observer row per original launch even if the tensor domain,
    // preparation and generated device program are shared.
    void
    counters() {
        for (std::size_t i = 0; i < calls.size(); ++i) {
            const KernelCall& call = calls[i];
            const std::string& backend = region.boundary.providers[i];
            py.line(
                "_stats['"
                + call.site().key
                + "'] = dict(backend='"
                + backend
                + "', mode='"
                + runtime.mode
                + "', last=None, counts={}, hot_shapes={})"
            );
        }
    }

    void
    fail(std::string test, const std::string& reason) {
        if (test.empty() || !checked.insert(test).second)
            return;
        py.line("if " + test + ":");
        ++py.indent;
        if (runtime.instrument)
            for (const auto& call : calls)
                py.line("_record('" + call.site().key + "', 'reference:" + reason + "')");
        py.line("return None");
        --py.indent;
    }

    void
    fail_any(const Strings& tests, const std::string& reason) {
        std::string test = join(tests, " or ");
        if (test.size() > 84 && tests.size() > 1) {
            const auto next = "\n" + std::string(py.indent * 4 + 8, ' ') + "or ";
            test = "(" + join(tests, next) + ")";
        }
        fail(std::move(test), reason);
    }

    void
    observe(std::size_t n, bool warm) {
        if (!runtime.instrument)
            return;
        const auto& call = calls[n];
        const auto i = to_string(n);
        const std::string path = "path" + i;
        if (!warm && call.library())
            py.line(path + " = 'torch:library:epilogue'");
        else if (!warm) {
            const std::string backend =
                runtime.triton ? "('triton' if x0.is_cuda else 'triton_interpreter')" : "'cuda'";
            const auto tile = call.tile.dynamic
                                  ? "{block" + i + "}x{warps" + i + "}"
                                  : to_string(call.tile.block) + "x" + to_string(call.tile.warps);
            const std::string tag = runtime.autograd ? ":autograd:" : ":graph:";
            py.line(path + " = " + backend + " + f'" + tag + tile + "'");
        }
        py.line(
            "_record('"
            + call.site().key
            + "', "
            + (warm ? "ops[" + std::to_string(calls.size() + n) + "]"
                    : path + ", " + call.x() + ".shape")
            + ")"
        );
    }

    [[nodiscard]] std::string
    result() const {
        return region.terminal_only || outputs.size() == 1 ? outputs.back() : tuple(outputs);
    }

    // Container-internal activations never escape to Python. Use their
    // last physical consumer for both the cold and the cached schedule.
    void
    lifetimes() {
        if (!region.terminal_only || calls.size() < 2)
            return;
        releases.resize(calls.size());
        std::map<std::string, std::size_t> end;
        for (std::size_t n = 0; n < calls.size(); ++n) {
            end.emplace(outputs[n], n);
            for (const auto& operand : calls[n].launch.operands)
                if (auto it = end.find(operand); it != end.end())
                    it->second = n;
        }
        for (std::size_t i = 0; i + 1 < outputs.size(); ++i)
            releases[end.at(outputs[i])].push_back(outputs[i]);
    }

    void
    complete(std::size_t n, bool warm) {
        observe(n, warm);
        if (!releases.empty() && !releases[n].empty())
            py.line("del " + join(releases[n]));
    }

    [[nodiscard]] bool
    module_entry() const {
        return std::ranges::any_of(region.schedule, [](const RegionLaunch& launch) {
            return !launch.site->module_guards.empty();
        });
    }

    void
    entry() {
        if (!module_entry()) {
            py.line("if _compiling():");
            py.line("    return None");
            fail("_pl_execution_mode()", "execution_mode");
        }
        const auto& x = proven.at("x0");
        const auto gpu = runtime.interpreter_context ? " and not _INTERPRET" : "";
        std::string test = "type(x0) not in _PLAIN";
        if (x.cuda != true)
            test += std::string(" or (not x0.is_cuda") + gpu + ")";
        else
            folded("x0.cuda");
        fail(test, "device");
        if (runtime.library)
            fail("_addmm_activation is None", "backend_unavailable");
        // Live scalars are kernel arguments, not tensor guards. A region can
        // interleave them with tensors and reuse one epsilon across launches.
        for (const std::string& eps : epsilons) {
            fail(
                "type("
                    + eps
                    + ") not in (int, float) or not 0 <= "
                    + eps
                    + " <= 3.4028234663852886e38",
                "epsilon"
            );
            py.line(eps + " = float(" + eps + ")");
        }
        if (runtime.generated || !module_entry())
            py.line("inputs = " + tuple(tensors));
        if (!runtime.generated)
            return;
        py.line("ops = _lookup(" + cache + ", inputs)");
        py.line("if ops is not None:");
        ++py.indent;
        // A non-affine norm's live suffix is independent of every tensor
        // identity. Check the immutable snapshot before any warm launch,
        // including a producer whose shape the norm consumes internally.
        Strings changes;
        std::size_t offset = suffixes.size();
        for (const std::string& suffix : suffixes)
            changes.push_back(suffix + " != ops[-" + to_string(offset--) + "]");
        fail_any(changes, "width");
        for (std::size_t n = 0; n < calls.size(); ++n) {
            py.line(
                outputs[n]
                + " = ops["
                + to_string(n)
                + "]("
                + launch_args(calls[n], calls[n].launch.operands)
                + ")"
            );
            complete(n, true);
        }
        py.line("return " + result());
        --py.indent;
    }

    void
    device() {
        if (!runtime.generated)
            return;
        if (runtime.triton) {
            fail(
                proven.at("x0").cuda == true ? "_INTERPRET"
                                             : "_INTERPRET and x0.device.type != 'cpu'",
                "interpreter_domain"
            );
            if (runtime.interpreter_context) {
                py.line("if not _INTERPRET:");
                ++py.indent;
            }
        }
        fail("torch.version.hip", "device");
        py.line("major, minor = torch.cuda.get_device_capability(x0.device)");
        int minimum_sm = 0;
        for (const KernelCall& call : calls)
            if (!call.library())
                minimum_sm = std::max(minimum_sm, call.site().guard.min_sm);
        fail("major * 10 + minor < " + to_string(minimum_sm), "architecture");
        if (runtime.interpreter_context)
            --py.indent;
    }

    void
    admission() {
        const std::string_view dtype = first.kernel.effective_dtype(ctx.settings.dtype);
        const auto torch_type = dtype == "bf16"   ? "bfloat16"
                                : dtype == "fp16" ? "float16"
                                                  : "float32";
        Strings types, dtypes, strides, sizes;
        for (const auto& port : tensors) {
            const auto& facts = proven.at(port);
            if (port != "x0")
                types.push_back(
                    "type(" + port + ") not in _PLAIN or " + port + ".device != x0.device"
                );
            if (semantics::element_name(facts.type.dtype) != dtype)
                dtypes.push_back(port + ".dtype != torch." + torch_type);
            else
                folded(port + ".dtype=" + std::string(dtype));
            if (facts.contiguous != true)
                strides.push_back(port + ".layout != torch.strided");
            else
                folded(port + ".contiguous");
            if (runtime.generated)
                strides.push_back(port + ".is_neg()");
            if (!runtime.generated) {
                if (!elements(facts))
                    sizes.push_back("not " + port + ".numel()");
            } else if (!elements(facts))
                sizes.push_back(
                    "not 0 < " + port + ".numel() <= " + to_string(kernels::Guard::max_elements)
                );
            else
                folded(port + ".numel");
        }
        fail_any(types, "tensor");
        fail_any(dtypes, "dtype");
        if (!module_entry() && !runtime.autograd)
            fail("torch.is_grad_enabled() and any(t.requires_grad for t in inputs)", "grad");
        fail_any(strides, "layout");
        fail_any(sizes, "index_width");
    }

    std::string
    strides(const std::string& port) {
        const auto found = geometry.find(port);
        if (found == geometry.end())
            return port + ".stride()";
        // Preflight asks for the producer's output geometry before allocating
        // it. This helper is linked only for a strided internal dependency.
        add("gpu.0.strides", R"PY(
def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    size = 1
    strides = []
    for axis in reversed(shape):
        strides.append(size)
        size *= axis
    return tuple(reversed(strides))
)PY");
        const auto& g = found->second;
        const auto dense = "_strides(" + g.shape + ")";
        return g.order.empty() ? dense : "(" + g.order + " or " + dense + ")";
    }

    void
    output_order(const KernelCall& call, const std::string& i) {
        // Project the layout dependencies of the expression, not its math.
        // Tensor operands vote in original operation order, which can differ
        // from the ABI port order. Constants never participate in ordering.
        const auto out = "out_strides" + i;
        py.line(out + " = None");
        py.line("if layout" + i + " is not None:");
        ++py.indent;
        Strings slots;
        for (const auto& port : call.launch.operands)
            slots.push_back("(" + domain(port).shape + ", " + strides(port) + ")");
        for (const auto& step : call.program.program) {
            Strings inputs;
            for (const auto index : step.inputs)
                if (!slots.at(index).empty())
                    inputs.push_back(slots.at(index));
            if (inputs.empty()) {
                slots.emplace_back();
            } else if (inputs.size() == 1 && inputs.front().starts_with("order_")) {
                slots.push_back(inputs.front());
            } else {
                const auto name = "order_" + i + "_" + to_string(slots.size());
                py.line(name + " = _elementwise(" + join(inputs) + ")");
                slots.push_back(name);
            }
        }
        const auto shape = domain(call.x()).shape;
        py.line(out + " = " + slots.back() + "[1]");
        py.line("layout" + i + " += (_mapping(" + shape + ", " + shape + ", " + out + "),)");
        --py.indent;
        geometry.at("v" + i).order = out;
    }

    void
    launch_domain(const KernelCall& call, const std::string& i) {
        const auto& site = call.site();
        const auto& kernel = site.kernel;
        const auto& program = call.program;
        const auto& values = call.launch.operands;
        const auto& x = call.x();
        const auto& facts = call.facts[0].invariant;
        const auto input = domain(x);
        if (kernel.rank && facts.rank != kernel.rank)
            fail(input.rank + " != " + to_string(*kernel.rank), "rank");
        else if (facts.rank)
            folded(x + ".rank=" + to_string(*facts.rank));
        // A flattened reduction width determines the tile, not whether the
        // call is valid: (3, 8) and (4, 6) both span 24 elements. Compare
        // each normalized axis, including on values internal to a schedule.
        std::string suffix = input.shape + "[-1:]";
        if (!call.launch.suffix.empty())
            fail(call.launch.suffix + " != " + suffix, "width");
        if (!program.normalized_shape.empty()) {
            Strings dimensions;
            for (const std::size_t extent : program.normalized_shape)
                dimensions.push_back(to_string(extent));
            suffix = tuple(dimensions);
            if (row_shape(facts, program.normalized_shape, false) == ShapeMatch::Proven)
                folded(x + ".normalized_shape=" + suffix);
            else
                fail(
                    input.shape + "[-" + to_string(dimensions.size()) + ":] != " + suffix,
                    "width"
                );
        } else if (kernel.width && width(facts) != Number(*kernel.width))
            fail(input.shape + "[-1:] != (" + to_string(*kernel.width) + ",)", "width");
        else if (const auto w = width(facts))
            folded(x + ".width=" + to_string(*w));

        Strings irregular;
        // A library product accepts strided matrix views. Only a
        // generated indexing scheme can require dense input storage.
        for (std::size_t n = 0; !call.library() && n < call.count(); ++n) {
            if (call.prepares(n))
                continue;
            const auto& port = values[n];
            if (geometry.contains(port)) {
                const auto& g = geometry.at(port);
                if (!g.order.empty())
                    irregular.push_back(
                        "("
                        + g.order
                        + " is not None and "
                        + strides(port)
                        + " != _strides("
                        + g.shape
                        + "))"
                    );
            } else if (call.facts[n].invariant.contiguous != true)
                irregular.push_back("not " + port + ".is_contiguous()");
        }
        if (!call.strided)
            fail_any(irregular, "layout");

        if (program.family == KernelFamily::Gemm) {
            const auto prefix = site.prelude ? site.prelude->input_count : 1;
            const auto left = call.right();
            const auto w = domain(values.at(left));
            if (!facts.rank && !kernel.rank)
                fail(input.rank + " == 0", "rank");
            if (call.facts[left].invariant.rank != 2)
                fail(w.rank + " != 2", "rank");
            const auto k = w.shape + (call.raw_transpose() ? "[1]" : "[0]");
            const auto n = w.shape + (call.raw_transpose() ? "[0]" : "[1]");
            fail(
                input.shape + "[-1] != " + k + (site.packed ? " * " + to_string(prefix) : ""),
                "shape"
            );
            if (program.bias)
                fail(domain(values.at(left + 1)).shape + " != (" + n + ",)", "shape");
            for (std::size_t j = 1; j < left; ++j)
                fail(domain(values[j]).shape + " != " + input.shape, "prelude");
            auto count = input.count + " // " + input.shape + "[-1] * " + n;
            auto shape = "(" + input.shape + "[:-1] + (" + n + ",))";
            if (outputs.back() != "v" + i) {
                // Name each extent once. Repeating the previous matrix's
                // geometry inside the next one grows generated expressions
                // with depth and can exceed Python's parser nesting limit.
                py.line("shape" + i + " = " + shape);
                py.line("count" + i + " = " + count);
                shape = "shape" + i;
                count = "count" + i;
            }
            if (runtime.generated)
                fail(count + " > " + to_string(kernels::Guard::max_elements), "index_width");
            geometry["v" + i] = {shape, "(" + count + ")", input.rank};
            return;
        }
        const Geometry output{input.shape, input.count, input.rank};
        if (site.rotary) {
            geometry["v" + i + "[0]"] = output;
            geometry["v" + i + "[1]"] = output;
        } else
            geometry["v" + i] = output;
        const std::size_t data_inputs = call.count() - program.affine_inputs();
        if (site.guard.max_width) {
            const auto required = width(facts);
            if (!call.fixed_width && (!required || *required > site.guard.max_width)) {
                if (!facts.rank && !kernel.rank)
                    fail(input.rank + " == 0", "width");
                fail(input.shape + "[-1] > " + to_string(site.guard.max_width), "width");
            }
            for (std::size_t n = data_inputs; n < call.count(); ++n) {
                if (row_shape(call.facts[n].invariant, program.normalized_shape, true)
                    == ShapeMatch::Proven)
                    folded(values[n] + ".shape=" + suffix);
                else
                    fail(
                        domain(values[n]).shape + " != " + suffix,
                        program.weighted() && n == data_inputs ? "weight" : "bias"
                    );
            }
        }
        for (std::size_t n = 1; n < data_inputs; ++n) {
            const auto& peer = values[n];
            const auto other = domain(peer);
            if (input.shape == other.shape
                || (facts.type.shape
                    && facts.type.shape == call.facts[n].invariant.type.shape
                    && elements(facts))) {
                folded(peer + ".shape=" + x + ".shape");
                continue;
            }
            if (std::ranges::find(program.broadcast_inputs, n) != program.broadcast_inputs.end()) {
                if (!site.rotary) {
                    const auto test = other.shape
                                      + " != "
                                      + input.shape
                                      + " and not _span_of("
                                      + input.shape
                                      + ", "
                                      + other.shape
                                      + ")";
                    if (call.strided)
                        irregular.push_back("(" + test + ")");
                    else
                        fail(test, "broadcast");
                }
            } else {
                const auto [a, b] = std::minmax(other.shape, input.shape);
                fail(a + " != " + b, "broadcast");
            }
        }
        if (call.strided) {
            auto mapping = "_layout(" + tuple(values) + ")";
            if (std::ranges::any_of(values, [&](const auto& port) {
                    return geometry.contains(port);
                })) {
                Strings indices;
                for (const auto& p : values)
                    indices.push_back(
                        "_mapping(" + input.shape + ", " + domain(p).shape + ", " + strides(p) + ")"
                    );
                mapping = tuple(indices);
            }
            if (!site.rotary && irregular.empty()) {
                py.line("layout" + i + " = out_strides" + i + " = None");
                return;
            }
            py.line(
                "layout"
                + i
                + " = "
                + (site.rotary ? mapping
                               : mapping + " if " + join(irregular, " or ") + " else None")
            );
            if (call.live_order())
                output_order(call, i);
            fail(
                (site.rotary ? "" : "layout" + i + " is not None and ") + "None in layout" + i,
                "layout"
            );
        }
    }

    void
    compiled_backend() {
        const bool may_interpret = runtime.interpreter_context;
        py.line(
            may_interpret ? "with torch.cuda.device(x0.device) if x0.is_cuda else nullcontext():"
                          : "with torch.cuda.device(x0.device):"
        );
        ++py.indent;
        fail(
            may_interpret ? "x0.is_cuda and torch.cuda.is_current_stream_capturing()"
                          : "torch.cuda.is_current_stream_capturing()",
            "cold_capture"
        );
        fail(
            runtime.triton ? "not _load_triton()" : "not _available(major * 10 + minor)",
            "backend_unavailable"
        );
    }

    void
    prepare() {
        // Decide the entire region first. Even the final consumer can rule
        // out a schedule; a miss before launch must cost zero GPU work.
        Strings launches, saved;
        for (std::size_t n = 0; n < calls.size(); ++n) {
            const auto& call = calls[n];
            const auto i = to_string(n);
            launch_domain(call, i);
            if (call.library()) {
                const auto runner = runtime.generated ? ", launch" + i : "";
                launches.push_back(
                    outputs[n]
                    + runner
                    + " = "
                    + call.name
                    + "("
                    + launch_args(call, call.launch.operands)
                    + ")"
                );
                if (runtime.generated)
                    saved.push_back("launch" + i);
                continue;
            }
            std::string tile = call.tile.literal();
            if (call.tile.dynamic) {
                tile = "block" + i + ", warps" + i;
                py.line(tile + " = " + tile_table(call.site(), domain(call.x())));
            }
            auto layout = call.strided ? ", layout" + i : "";
            if (call.live_order())
                layout += ", out_strides" + i;
            launches.push_back(
                outputs[n]
                + ", launch"
                + i
                + " = "
                + call.name
                + "("
                + launch_args(call, call.launch.operands)
                + ", "
                + tile
                + layout
                + ")"
            );
            saved.push_back("launch" + i);
        }
        // A library-only schedule leaves launch caching and stream
        // ownership to the provider. A mixed region resolves the entire
        // generated schedule before executing even a library prefix.
        if (runtime.generated)
            compiled_backend();
        for (std::size_t n = 0; n < calls.size(); ++n) {
            py.line(launches[n]);
            complete(n, false);
            if (runtime.instrument)
                saved.push_back("path" + to_string(n));
        }
        if (runtime.generated) {
            saved.insert(saved.end(), suffixes.begin(), suffixes.end());
            py.line("_remember(" + cache + ", inputs, " + tuple(saved) + ")");
        }
        py.line("return " + result());
        if (runtime.generated)
            --py.indent;
    }

    void
    emit_body() {
        if (!runtime.direct && runtime.generated)
            py.line(cache + ": dict = {}");
        if (runtime.instrument)
            counters();
        Strings signature;
        for (const auto& port : ports)
            signature.push_back(port + (epsilons.contains(port) ? ": float" : ": torch.Tensor"));
        for (const Control& control : region.controls)
            signature.push_back(control.name + ": " + control.annotation);
        std::string arguments = join(signature);
        if (arguments.size() + region.boundary.entry.size() > 86)
            arguments = "\n    " + join(signature, ",\n    ") + ",\n";
        py.line(
            (!runtime.direct && !runtime.instrument ? "\n@_device_region\ndef " : "\ndef ")
            + region.boundary.entry
            + "("
            + arguments
            + ")"
            + (runtime.direct && !runtime.instrument ? ":" : " -> Any:")
        );
        ++py.indent;
        if (runtime.direct) {
            const auto& call = calls.front();
            const auto args = launch_args(call, ports);
            const auto layout = call.strided ? ", _layout(" + args + ")" : "";
            const std::string invoke =
                call.name + "(" + args + call.direct_arguments() + layout + ")";
            if (runtime.instrument) {
                py.line("v0 = " + invoke);
                if (call.tile.dynamic)
                    py.line(
                        "block0, warps0 = "
                        + kernels::emission::product_tile(
                            call.site().guard.buckets,
                            "x0.numel() // x0.shape[-1]"
                        )
                    );
                observe(0, false);
                py.line("return v0");
            } else {
                py.line("return " + invoke);
            }
        } else {
            entry();
            device();
            admission();
            prepare();
        }
        add("gpu.2." + region.boundary.entry, std::move(py.source));
    }

public:
    Emitter(const Context& context, Region& r, std::vector<Helper>& output)
        : ctx(context),
          region(r),
          first(*r.schedule.front().site),
          helpers(output),
          runtime(ctx.settings, r.phased),
          cache("_plans_" + first.key) {}

    std::optional<std::string>
    run(bool inline_static) {
        const PortFacts facts(ctx, region.boundary.symbol);
        for (const auto& launch : region.schedule) {
            if (launch.site->kernel.implementation == graph_fusion::Implementation::LibraryEpilogue)
                runtime.library = true;
            else
                runtime.generated = true;
        }
        for (const auto& launch : region.schedule) {
            outputs.push_back("v" + to_string(outputs.size()));
            install(launch, facts);
        }
        lifetimes();
        for (std::size_t i = 0; i < region.boundary.inputs.size(); ++i)
            ports.push_back("x" + to_string(i));
        for (const std::string& port : ports)
            if (!epsilons.contains(port))
                tensors.push_back(port);
        runtime.interpreter_context =
            runtime.triton && !runtime.library && proven.at("x0").cuda != true;
        runtime.emit(first, helpers);
        if (runtime.direct && inline_static && !runtime.instrument && region.controls.empty()) {
            const auto& call = calls.front();
            if (call.strided) {
                // Equal physical schedules use one geometry adapter. The
                // operands are evaluated once, before reading their strides.
                region.boundary.entry = "run_"
                                        + region.boundary.kernels.front()
                                        + "_"
                                        + to_string(call.tile.block)
                                        + "x"
                                        + to_string(call.tile.warps);
                emit_body();
                return first.alias
                       + "."
                       + region.boundary.entry
                       + "("
                       + join(first.arguments)
                       + ")";
            }
            region.boundary.entry = call.name;
            return first.alias
                   + "."
                   + call.name
                   + "("
                   + launch_args(call, first.arguments)
                   + call.direct_arguments()
                   + ")";
        }
        emit_body();
        return {};
    }
};
} // namespace

std::optional<std::string>
emit_region(const Context& ctx, Region& region, bool inline_static, std::vector<Helper>& helpers) {
    return Emitter(ctx, region, helpers).run(inline_static);
}
} // namespace proofline::transformation::deploy::detail
