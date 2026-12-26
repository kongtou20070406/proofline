#include "weights.hpp"
#include "module_observation.hpp"
#include "source_text.hpp"
#include "torch_runtime.hpp"

#include <algorithm>
#include <set>

namespace proofline::transformation::deploy {
namespace weights_detail {

namespace {
// A frozen deployment keeps its original parameters: snapshots belong to
// their owning module, outside state_dict(). Eager writes have version
// counters. An exported compiled graph uses the fixed-weight contract and
// cache replacement on checkpoint load, train transitions and device moves.
constexpr std::string_view owner_cache = R"PY(
@P@legacy = not hasattr(@P@torch.compiler, 'is_compiling')
@P@partition = hasattr(@P@torch.Tag, 'cudagraph_unsafe')

def @P@reload(owner, incompatible_keys):
    owner.@P@cache.clear()

def @P@snapshot(values, device):
    if device != 'cuda' or not @P@partition:
        return values
    # Register once, only while tracing the first cold CUDA recipe.
    from torch._dynamo.comptime import comptime
    def register(_):
        if not hasattr(@P@torch.ops.proofline_source, 'snapshot_v1'):
            @P@torch.library.custom_op(
                'proofline_source::snapshot_v1', @P@torch.clone, mutates_args=(),
                schema='(Tensor input) -> Tensor', tags=(@P@torch.Tag.cudagraph_unsafe,),
            ).register_fake(@P@torch.clone)
    comptime(register)
    # Only the cache owns this copy. Feeding it back into this iteration
    # could make it a passthrough output of a later CUDA graph partition.
    copy = @P@torch.ops.proofline_source.snapshot_v1.default
    return tuple(copy(t) if @P@torch.is_tensor(t) else t for t in values)

def @P@read(t):
    if not (@P@partition and @P@torch.is_tensor(t) and t.is_cuda):
        return t
    # A shared module can read its own snapshot again in the cold graph.
    # Consume its source instead. In a warm graph this is just an alias.
    from torch._dynamo.comptime import comptime
    view = @P@torch.ops.aten.alias.default(t)
    def use_source(ctx):
        dst = ctx.get_local('view').as_proxy().node
        src = dst.args[0]
        if src.op == 'call_function' and src.target == @P@torch.ops.proofline_source.snapshot_v1.default:
            dst.replace_input_with(src, src.args[0])
    comptime(use_source)
    return view
)PY";

constexpr std::string_view eligibility = R"PY(
def @P@eligible(owner, *layers):
    if owner.training:
        cache = getattr(owner, '@P@cache', None)
        if cache:
            cache.clear()
        return False
    if @P@torch.is_grad_enabled():
        return False
    registry = @P@torch.nn.modules.module
    if @GLOBAL_HOOKS@:
        return False
    for layer in layers:
        if layer.training or @LOCAL_HOOKS@:
            return False
        # Dynamo 2.2 cannot inspect a module's instance dictionary.
        if @P@legacy and @P@compiling():
            if type(layer.forward) is not type(owner.forward):
                return False
        elif "forward" in layer.__dict__ or getattr(layer, '_compiled_call_impl', None) is not None:
            return False
    return True
)PY";

// All static recipes take their owner first. Read its parameters only
// when preparing a snapshot; regular forward calls consume the value.
constexpr std::string_view frozen = R"PY(
def @P@cached(owner, key, build, x, *args):
    cache = getattr(owner, '@P@cache', None)
    if cache is None:
        owner.@P@cache = cache = {}
        owner._load_state_dict_post_hooks['@P@reload'] = @P@reload
    values = cache.get(key)
    if values is not None:
        return tuple(@P@read(t) for t in values) if @P@compiling() else values
    device = x.device.type
    if device == 'meta':
        values = build(owner, *args)
    else:
        with @P@torch.no_grad(), @P@torch.autocast(device, enabled=False):
            values = build(owner, *args)
    cache[key] = @P@snapshot(values, device) if @P@compiling() else values
    return values
)PY";

constexpr std::string_view live = R"PY(
def @P@cached(owner, key, build, tensors, config):
    compiling = @P@compiling()
    cache = getattr(owner, '@P@cache', None)
    if cache is None:
        owner.@P@cache = cache = {}
        if compiling:
            owner._load_state_dict_post_hooks['@P@reload'] = @P@reload
        else:
            owner.register_load_state_dict_post_hook(@P@reload)
    entry = cache.get(key)
    if entry is not None:
        sources, options, dtype, device, previous, prepared = entry
        if config == options and dtype == tensors[0].dtype and device == tensors[0].device:
            if compiling and @P@legacy:
                # Tensor identity is opaque to Dynamo 2.2; loads clear this entry.
                return prepared
            for i, t in enumerate(tensors):
                if t is not sources[i] or (not compiling and (previous is None or
                        (previous[i] is not None and t._version != previous[i]))):
                    break
            else:
                return tuple(@P@read(t) for t in prepared) if compiling else prepared
    versions = None if compiling else tuple(
        t._version if t is not None and not t.is_inference() else None for t in tensors
    )
    device = tensors[0].device.type
    if device == "meta":
        prepared = build(tensors, config)
    else:
        with @P@torch.autocast(device, enabled=False):
            prepared = build(tensors, config)
    saved = @P@snapshot(prepared, device) if compiling else prepared
    cache[key] = (tensors, config, tensors[0].dtype, tensors[0].device, versions, saved)
    return prepared
)PY";

} // namespace

static void
instantiate(
    const Context& context,
    Alternative& implementation,
    Entry entry,
    std::string_view sidecar
) {
    implementation.retention = Retention::Model;
    std::set<std::size_t> files;
    const auto bind = [&](std::size_t file, std::string& source) {
        source = syntax::prefixed(
            syntax::expand(
                source,
                "@P@torch",
                sidecar.empty() ? context.torch_alias(file) : "torch"
            ),
            context.prefix(file) + "weights_"
        );
    };
    for (auto& edit : implementation.edits) {
        bind(edit.span.file, edit.replacement);
        files.insert(edit.span.file);
    }
    for (auto& helper : implementation.helpers) {
        bind(helper.file, helper.source);
        files.insert(helper.file);
    }
    for (std::size_t file : files) {
        const bool fixed = context.settings.dispatch == Dispatch::Static;
        if (!fixed && entry == Entry::Local) {
            auto& eligible = implementation.helpers
                                 .emplace_back(file, "weights.eligible", std::string(eligibility));
            eligible.source = syntax::expand(
                eligible.source,
                "@GLOBAL_HOOKS@",
                hook_observation("registry._global_")
            );
            eligible.source =
                syntax::expand(eligible.source, "@LOCAL_HOOKS@", hook_observation("layer._"));
            bind(file, eligible.source);
        }
        auto& helper = implementation.helpers.emplace_back(
            file,
            "weights.cache",
            compiler_binding("@P@compiling", "@P@torch")
                + std::string(owner_cache)
                + std::string(fixed ? frozen : live)
        );
        bind(file, helper.source);
    }
    if (!sidecar.empty())
        for (auto& helper : implementation.helpers)
            helper.sidecar = sidecar;
}

void
instantiate(const Context& context, Alternative& implementation, Entry entry) {
    instantiate(context, implementation, entry, {});
}

std::string
prepared_matrix(
    const Context& context,
    SourceSpan site,
    Id weight_id,
    std::string_view owner,
    std::string_view raw_weight,
    std::vector<Helper>& helpers,
    std::string_view sidecar
) {
    const std::string key = "rhs_"
                            + std::to_string(site.file)
                            + "_"
                            + std::to_string(site.begin)
                            + "_"
                            + std::to_string(weight_id);
    const bool fixed = context.settings.dispatch == Dispatch::Static;
    std::string code =
        fixed
            ? "def @P@transpose_rhs(owner, weight):\n    return (weight.t().contiguous(),)\n"
            : "def @P@transpose_rhs(tensors, config):\n    return (tensors[0].t().contiguous(),)\n";
    // A single lexical projection can select a different ModuleList
    // element on each iteration. Distinct states need distinct snapshots.
    code += "\ndef @P@prepared_rhs(owner, key, weight):\n"
            "    return @P@cached(owner, (key, weight), @P@transpose_rhs, ";
    code += fixed ? "weight, weight)[0]\n" : "(weight,), ())[0]\n";
    Alternative binding;
    binding.helpers.emplace_back(site.file, "weights.transpose_rhs", std::move(code));
    binding.edits.push_back(
        {site,
         "@P@prepared_rhs("
             + std::string(owner)
             + ", '"
             + key
             + "', "
             + std::string(raw_weight)
             + ")"}
    );
    instantiate(context, binding, Entry::Joint, sidecar);
    for (auto& helper : binding.helpers)
        helpers.push_back(std::move(helper));
    return std::move(binding.edits.front().replacement);
}

std::optional<std::string>
wrapper_guards(
    const Context& context,
    const Body& body,
    const frozen::Plan& plan,
    std::span<std::pair<Id, std::string>> receivers
) {
    std::string guard;
    for (const Id id : plan.origins) {
        const auto* step = body.computation.step(id);
        if (!step || step->wrappers.empty())
            continue;
        const auto& outer = step->wrappers.front();
        const auto captured = std::ranges::find(receivers, id, &std::pair<Id, std::string>::first);
        const std::string base = captured != receivers.end() ? captured->second
                                 : outer.member.contains("[*]")
                                     ? outer.receiver
                                     : body.function.parameters.front() + "." + outer.member;
        const auto address = [&](const std::string& path) {
            return base + path.substr(outer.member.size());
        };
        if (context.settings.dispatch != Dispatch::Static) {
            for (const auto& layer : step->wrappers) {
                const auto check =
                    wrapper_check(context, body.at(id).location, layer, address(layer.member));
                if (check.empty())
                    return {};
                if (!guard.empty())
                    guard += " and ";
                guard += check;
            }
        }
        // Binding captures the outer object; the recipe consumes its leaf.
        if (captured != receivers.end())
            captured->second = address(step->member);
    }
    return guard;
}

Family
family(const frozen::Plan& plan, SourceSpan anchor) {
    Family family{plan.rule, plan.symbol, anchor, {}, plan.original, plan.origins};
    Alternative& variant = family.alternatives.emplace_back();
    variant.name = plan.implementation;
    const auto* pack = std::get_if<frozen::Pack>(&plan.recipe);
    variant.library_call = !pack || pack->copies.empty();
    variant.gain = plan.gain;
    variant.reason = plan.reason;
    variant.cost = plan.cost;
    return family;
}

} // namespace weights_detail

Families
weights(const Context& context) {
    Families result;
    const frozen::Plans& plans = context.plans().weights;
    if (plans.empty())
        return result;
    weights_detail::Bodies bodies(context);
    for (const frozen::Plan& plan : plans) {
        const auto* function = context.function(plan.symbol);
        if (!function
            || (function->owner.empty() && !std::holds_alternative<frozen::Fold>(plan.recipe)))
            continue;
        const auto bind = [&](const auto& recipe) {
            return weights_detail::bind(context, bodies.get(*function), plan, recipe);
        };
        auto candidate = std::visit(bind, plan.recipe);
        if (candidate) {
            for (auto& alt : candidate->alternatives)
                weights_detail::instantiate(context, alt, weights_detail::Entry::Local);
            result.push_back(std::move(*candidate));
        }
    }
    return result;
}

} // namespace proofline::transformation::deploy
