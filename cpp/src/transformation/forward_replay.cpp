#include "forward_replay.hpp"
#include "capture_indices.hpp"
#include "cuda_capture.hpp"
#include "graph_fusion_runtime.hpp"
#include "replay_candidates.hpp"
#include "torch_runtime.hpp"

#include <algorithm>
#include <ranges>
#include <set>

namespace proofline::transformation::deploy::detail {
namespace {

// A captured graph borrows the model's addresses, including folded weights.
// Its private input/output slots must never escape as caller-owned tensors.
// Each exported file has one helper, shared with any generated kernels.
constexpr std::string_view runtime = R"PY(
from operator import attrgetter as _attribute
from threading import local as _ThreadState
from weakref import ref as _weak

_recording = _ThreadState()
_versions = _attribute('_version')


def _identity(d):
    return tuple((id(k), id(v)) for k, v in d.items())


def _snapshot(owner, single=False):
    # Watch the original module dictionaries, not a second traversal of
    # the module tree at every invocation. The C primitive ships with torch.
    guards = getattr(getattr(torch._C, '_dynamo', None), 'guards', None)
    revision = getattr(guards, 'dict_version', _identity)
    same_addresses = getattr(torch._C, '_tensors_data_ptrs_at_indices_equal', None)
    root = _weak(owner)
    root_mark = revision(vars(owner))
    root_values = _identity(vars(owner)) if single else None
    maps, sources = [], []
    for layer in owner.modules():
        # Retaining the root dictionary would keep the graphs alive in
        # a cycle through their own cache after an ordinary model release.
        if layer is not owner:
            maps.append(vars(layer))
        maps.extend((layer._modules, layer._parameters, layer._buffers,
                     layer._forward_pre_hooks, layer._forward_hooks))
        sources.extend(layer._parameters.values())
        sources.extend(layer._buffers.values())
        for name, value in vars(layer).items():
            if isinstance(value, torch.Tensor):
                sources.append(value)
            elif name.endswith('weights_cache') and type(value) is dict:
                maps.append(value)
    tensors = [t for t in sources if t is not None and t.layout == torch.strided]
    tracked = tuple(t for t in tensors if not t.is_inference())
    versions = tuple(map(_versions, tracked))
    addresses = [t.data_ptr() for t in tensors]
    indices = list(range(len(tensors)))
    # Most leaf registries are empty. Only membership matters there;
    # no version lookup is needed until a module or hook is installed.
    empty = tuple(d for d in maps if not d)
    maps = tuple(d for d in maps if d)
    marks = tuple(map(revision, maps))

    def current():
        nonlocal root_mark
        namespace = vars(root())
        stamp = revision(namespace)
        if stamp != root_mark:
            # A request sharing this forward can clear an already empty
            # last_loss. CPython may touch its stamp even for None -> None.
            if root_values is None or root_values != _identity(namespace):
                return False
            root_mark = stamp
        if any(empty):
            return False
        if marks != tuple(map(revision, maps)) or versions != tuple(map(_versions, tracked)):
            return False
        if same_addresses is not None:
            return same_addresses(tensors, addresses, indices)
        return addresses == [t.data_ptr() for t in tensors]

    return current


class _ReplayCache(_ThreadState):
    # Lifetime follows the model. A global weak-key lookup would still
    # retain a module via its dictionaries and a bound checkpoint hook.
    def __init__(self, owner_ref):
        self.owner = owner_ref
        self.reset()

    def reset(self):
        self.current, self.ready, self.seen = None, {}, {}

    def __reduce__(self):
        # A copied or restored module prepares its own CUDA addresses.
        return type(None), ()


class _Recording:
    def __init__(self, stream, caller, graph, inputs, result, fixed):
        self.stream, self.caller = stream, caller
        self.graph, self.inputs, self.result = graph, inputs, result
        self.fixed = fixed
        if fixed is not None:
            self.address = fixed().data_ptr()

    def __del__(self):
        # The private pool was allocated on the recording stream. Let
        # outstanding launches finish there before their slots are recycled.
        self.stream.wait_stream(self.caller)

    def invoke(self, inputs=()):
        if len(inputs) == 1:
            self.inputs[0].copy_(inputs[0])
        elif inputs:
            for dst, src in zip(self.inputs, inputs):
                dst.copy_(src)
        self.graph.replay()
        if type(self.result) is torch.Tensor:
            return self.result.clone()
        return torch.utils._pytree.tree_map_only(torch.Tensor, torch.clone, self.result)


def _observe(result, caller, inputs):
    # Output views into an argument, or into one another, cannot be
    # represented by independent result copies.
    seen = {t.untyped_storage().data_ptr() for t in inputs}
    usable = True
    for value in torch.utils._pytree.tree_leaves(result):
        if isinstance(value, torch.Tensor):
            if type(value) is not torch.Tensor or not value.is_cuda or value.layout != torch.strided:
                usable = False
                continue
            value.record_stream(caller)
            address = value.untyped_storage().data_ptr()
            usable &= address not in seen
            seen.add(address)
        elif type(value) not in (int, float, str, bool, type(None)):
            usable = False
    return usable


def _capture_forward(call, owner, stream, caller, args, kwargs, sources, capture, fixed):
    # The first actual call was the side-stream warm-up. Only the second
    # occurrence of this shape pays for recording. Subsequent invocations
    # launch directly on the caller's stream, without per-call events.
    cuda = torch.cuda
    stream.wait_stream(caller)
    with cuda.stream(stream):
        staged = sources if fixed is not None else tuple(t.clone() for t in sources)
        it = iter(staged)
        positional = tuple(next(it) if type(v) is torch.Tensor else v for v in args)
        named = {k: next(it) if type(v) is torch.Tensor else v for k, v in kwargs.items()}
        graph = cuda.CUDAGraph()
        with capture(graph):
            result = call(owner, *positional, **named)
    caller.wait_stream(stream)
    return _Recording(stream, caller, graph, () if fixed is not None else staged, result, fixed)


def _arguments(args, kwargs):
    tensors, signature = [], []
    for v in args + tuple(kwargs.values()):
        if type(v) is torch.Tensor and v.layout == torch.strided and not v.is_nested:
            tensors.append(v)
            signature.append((v.device, v.dtype, v.shape, v.stride()))
        elif type(v) in (int, float, bool, str, type(None)):
            signature.append((type(v), v))
        else:
            return None, None
    return tuple(tensors), (tuple(kwargs), tuple(signature))


def make_replay(call, capture, *, single=False):
    # Each forward definition on an owner gets independent staging slots,
    # including across threads that share CUDA's default stream.
    slot = __name__ + '.' + call.__qualname__
    cuda = torch.cuda
    registry = torch.nn.modules.module

    def entry(owner, /, *args, **kwargs):
        if (torch.jit.is_tracing() or registry._global_forward_hooks
                or registry._global_forward_pre_hooks):
            return call(owner, *args, **kwargs)
        if len(args) == 1 and not kwargs and type(args[0]) is torch.Tensor:
            x = args[0]
            if not x.is_cuda or x.layout != torch.strided or x.is_nested:
                return call(owner, x)
            inputs, shape = args, (x.dtype, x.shape, x.stride())
        else:
            if single and (len(args) + len(kwargs) != 1 or (kwargs and single not in kwargs)):
                return call(owner, *args, **kwargs)
            inputs, shape = _arguments(args, kwargs)
            if not inputs or any(not t.is_cuda or t.layout != torch.strided
                                 or t.device != inputs[0].device for t in inputs):
                return call(owner, *args, **kwargs)
            x = inputs[0]
        if cuda.is_current_stream_capturing() or x.device.index != cuda.current_device():
            return call(owner, *args, **kwargs)
        caller = cuda.current_stream()
        autocast = None
        if torch.is_autocast_enabled():
            autocast = (torch.get_autocast_dtype('cuda') if hasattr(torch, 'get_autocast_dtype')
                        else torch.get_autocast_gpu_dtype())
        key = (x.device, caller.cuda_stream, shape, autocast, torch.is_inference_mode_enabled())
        state = vars(owner).get(slot)
        if state is None or state.owner() is not owner:
            vars(owner)[slot] = state = _ReplayCache(_weak(owner))
        elif state.current is not None and not state.current():
            state.reset()
        ready, seen = state.ready, state.seen
        hit = ready.get(key)
        if hit is not None:
            # The monitored owner already has the post-forward values
            # (including cleared loss). A new assignment would itself
            # invalidate the module's change stamp on CPython.
            if hit.fixed is None:
                return hit.invoke(inputs)
            if hit.fixed() is x and hit.address == x.data_ptr():
                return hit.invoke()
            # A stationary input moved. Promote this signature once to a
            # private staging slot instead of specializing on every address.
            del ready[key]
            seen[key] = None
        if key not in seen:
            if len(seen) >= 8:
                seen.pop(next(iter(seen)))
            seen[key] = False
            if any(not t.is_contiguous() and not torch.ops.aten.is_non_overlapping_and_dense.default(t)
                   for t in inputs):
                return call(owner, *args, **kwargs)
            streams = vars(_recording)
            stream = streams.get(x.device)
            if stream is None:
                streams[x.device] = stream = cuda.Stream(device=x.device)
            stream.wait_stream(caller)
            with cuda.stream(stream):
                result = call(owner, *args, **kwargs)
            caller.wait_stream(stream)
            if _observe(result, caller, inputs):
                # Feature matrices and service input rings are often reused
                # in place. Never pin a caller's batch just to recognize it.
                seen[key] = _weak(x) if len(inputs) == 1 else None
            return result
        if seen[key] is False:
            return call(owner, *args, **kwargs)
        if any(m.training or m._forward_pre_hooks or m._forward_hooks or 'forward' in vars(m)
               for m in owner.modules()):
            return call(owner, *args, **kwargs)
        if len(ready) == 4:
            ready.pop(next(iter(ready)))
        fixed = seen[key]
        if fixed is not None and fixed() is not x:
            fixed = seen[key] = None
        try:
            hit = _capture_forward(call, owner, vars(_recording)[x.device], caller,
                                   args, kwargs, inputs, capture, fixed)
        except RuntimeError as error:
            # A library operation may require host synchronization on
            # this shape. Leave only that signature on its eager path.
            if 'captur' not in str(error).lower():
                raise
            seen[key] = False
            return call(owner, *args, **kwargs)
        # Recording may initialize derived weights or clear last_loss.
        # The graph depends on the state it left, not the one it entered.
        state.current = _snapshot(owner, single)
        ready[key] = hit
        return hit.invoke()
    return entry
)PY";

std::string
entry_wrapper(const graph_fusion::Companion& binding, const std::string& prefix) {
    // Keep the frame Dynamo traces in the author's globals. Inlining a
    // script from a companion frame makes Dynamo try to import '<run_path>'.
    const auto& alias = binding.alias;
    return "def "
           + alias
           + R"PY(_entry(**options):
    from functools import wraps
    def decorate(fn):
        if not )PY"
           + alias
           + R"PY(.torch.version.cuda:
            return fn
        run = )PY"
           + alias
           + R"PY(.make_replay(fn, )PY"
           + prefix
           + R"PY(capture, **options)
        @wraps(fn)
        def entry(owner, /, *args, **kwargs):
            if )PY"
           + alias
           + R"PY(._compiling() or owner.training or )PY"
           + alias
           + R"PY(.torch.is_grad_enabled():
                return fn(owner, *args, **kwargs)
            return run(owner, *args, **kwargs)
        return entry
    return decorate
)PY";
}

} // namespace

Alternative
forward_replay(const Context& context, Plan& plan, const BoundEdits& bound_edits) {
    const auto& settings = context.settings;
    const auto* target = context.target;
    // A CUDA graph owns an allocator pool for its lifetime. Respect
    // storage-first plans and explicit budgets priced without that pool.
    if (!settings.allows_cuda_graphs()
        || (!settings.inference && !settings.frozen && settings.backend != Backend::Auto)
        || (target && (target->objective == machine::Objective::Memory || target->memory_budget)))
        return {};

    Alternative result;
    std::set<std::size_t> modules;
    for (const auto& entry : replay_candidates(context, plan.device_regions)) {
        const auto& fn = *entry.function;
        const auto* declaration = context.node(fn.location, "FunctionDef");
        if (!declaration)
            continue;
        const auto file = declaration->location.file;
        if (entry.cost) {
            plan.replay_costs.push_back(*entry.cost);
            if (!entry.cost->profitable())
                continue;
        }
        const auto binding = graph_fusion::companion(context, file);
        if (modules.insert(file).second) {
            result.helpers.push_back({file, "gpu.import", graph_fusion::loader(binding), {}});
            result.helpers.push_back(capture_helper(context, file));
            result.helpers.push_back(
                {file, "gpu.wrapper", entry_wrapper(binding, context.prefix(file)), {}}
            );
            const bool kernels = std::ranges::any_of(plan.device_regions, [&](const auto& region) {
                return region.location.file == file;
            });
            std::string source = kernels ? "" : "import torch\n";
            if (!kernels || settings.dispatch == Dispatch::Static)
                source += compiler_binding("_compiling");
            source += runtime;
            result.helpers.push_back({file, "gpu.replay", std::move(source), binding.sidecar});
        }
        // Inside existing decorators so inference_mode and user wrappers
        // still run on every call. Keep the original definition and signature.
        const auto start = declaration->location.begin;
        const auto decorator = "@"
                               + binding.alias
                               + "_entry("
                               + (entry.single_input ? "single='" + fn.parameters.at(1) + "'" : "")
                               + ")\n"
                               + context.indent(declaration->location);
        result.edits.push_back({{file, start, start}, decorator});
        plan.replay_entries.push_back(fn.symbol);
    }
    // A subscript applied to another subscript shares the producer's first
    // byte. The outer wrapper opens first, just as in the original code.
    const auto indices = captured_indices(context, plan.replay_entries);
    for (const auto& index : indices | std::views::reverse) {
        const auto span = index.item->location;
        if (!span.known())
            continue;
        Alternative staged;
        if (!bind_indices(context, *index.function, *index.item, staged))
            continue;
        const auto overlaps = [&](SourceSpan edit) {
            return edit.file == span.file
                   && std::ranges::any_of(staged.edits, [&](const TextEdit& stage) {
                          return edit.begin < stage.span.end && stage.span.begin < edit.end;
                      });
        };
        // A selected row, weight or device cut may already own the index.
        // Leave those bindings intact and stage only remaining literals.
        if (std::ranges::any_of(
                bound_edits(span.file),
                [&](const Modification& edit) { return overlaps(edit.edit.span); }
            )
            || std::ranges::any_of(result.edits, [&](const TextEdit& edit) {
                   return overlaps(edit.span);
               }))
            continue;
        for (auto& edit : staged.edits)
            result.edits.push_back(std::move(edit));
        for (auto& helper : staged.helpers)
            result.helpers.push_back(std::move(helper));
    }
    return result;
}

} // namespace proofline::transformation::deploy::detail
