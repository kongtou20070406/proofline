# Publish a Python model directly from optimized IR

`proofline source optimize` is the static entry point. Give it source files or a
directory, a workload and an optimization objective. It can write an editable
project, a Git patch, both, or just a decision report. The author’s project
stays in place. The older [live compiler](source-export.md) and its command
contract are separate.

## A complete edit

From the repository root:

```sh
proofline source optimize examples/source_ir --entry Projection \
  --input x=8,16:fp32 --semantics algebraic --objective memory \
  --backend torch --emit-source build/compact \
  --emit-patch build/compact.patch -o build/compact.json
git apply --check --directory=examples/source_ir build/compact.patch
```

The [model](../examples/source_ir/model.py) gets its weights by inheritance,
and the first product is hidden in [another file](../examples/source_ir/ops.py).
The change is local to the caller:

```diff
-        return project(x, self.up) @ self.down
+        return (x @ (self.up @ self.down))
```

At these dimensions the original temporary is 8 × 256 FP32 elements (8 KiB);
the new temporary is 16 × 16 (1 KiB). The original does 131,072 FLOPs and the
replacement 135,168. This is a **storage** win. With `--memory-budget 1KiB`
the same plan wins; with `--memory-budget 8KiB` and no hardware prices the
original order wins on arithmetic. The statements describe the planner's
logical temporaries. [The GPU measurements](graph-fusion.md#evidence-behind-the-choices)
use separate allocator and timing instruments.

To apply a nonempty patch in a checkout, run `git apply --check /path/to/model.patch`
then `git apply /path/to/model.patch` at its project root. With `--emit-source`
use the exported directory directly. If all original implementations win,
the patch is empty and the copy contains the unchanged application.

## What owns each decision?

```text
CPython AST ─→ C++ source index ─→ semantic definitions + source spans
Spec, trace, saved IR ───────────↗             │
                                               ├─→ equations / constraints
                                   link facts ─┘
                                        │
                     tensor SSA + effects + aliases + placements
                              │                       │
                 product orders / GPU regions     source-level cuts
                              └───────────┬───────────┘
                                implementation choices
                                        │
                    original UTF-8 snapshot + atomic edit bundles
                            ┌───────────┴───────────┐
                     published project         Git patch
```

* The [Python adapter](../proofline/source.py) decodes the original bytes and
  calls `ast.parse`. [Native indexing](source-ir.md) resolves imports, exports
  and static ancestry across the supplied files. It skips dynamic bases. The
  author’s module, model constructor and PyTorch need not run at compile time.
* The semantic program, mathematical view and [tensor SSA](tensor-ir.md) answer
  different questions. One definition has one identity. Different argument
  shapes, bindings and receivers are facts on ordinary call edges. These
  survive linking without copying the body into a context-sensitive IR.
* [Machine choices](machine-plan.md) price ordered products, including batched
  operands, alternate reductions and workspaces. [GPU cuts](graph-fusion.md)
  compare library paths, generated launches, shared intermediates and actual
  rematerialization. A repeated SSA origin in two launches means work is
  repeated, not that the semantic program has another definition. Source,
  model specifications, runtime observations and saved IR can all be queried
  for these choices.
* [Deployment](../cpp/src/transformation/deployment.cpp) turns semantic
  alternatives and original source locations into atomic changes. A
  projection can affect several files, a helper and a caller, or many
  nonadjacent lines. One choice installs the entire set. A joint
  reassociation and epilogue launch consumes the chosen operands directly;
  no pass reparses another pass's generated expression.
* The [publisher](../cpp/src/application/source_publication.cpp) takes one
  list of byte changes for both artifacts. It carries the original assets,
  permissions and symlinks, preserves source encodings and line endings,
  puts helpers after the module docstring and future imports, and emits
  [Git-compatible hunks](../cpp/src/application/source_patch.cpp) natively.
  A kernel can add a Python sibling next to the file that owns it. A refresh
  removes retired compiler-owned siblings. Neither Git nor FX is needed to
  generate the outputs.

## Pick an execution contract

| Option | Operational meaning |
|---|---|
| `--semantics exact` (default) | Preserve arithmetic/reduction order; graph sharing and source simplifications can still apply. |
| `--semantics algebraic` | Also allow algebraic changes, e.g. reassociating matrix products, that can round differently. |
| `--semantics numerical` | Also allow numerical implementation substitutions such as supported fused activations and attention. |
| `--inference` | Expose inference-only cuts. [Row demand](row-demand.md) narrows a final causal query while retaining full K/V; [activation panels](row-demand.md#stream-all-rows-under-a-working-set-limit) and [overlapping image strips](source-spatial.md) reduce live storage when the caller needs every output. |
| `--decode-steps K` | Implies inference. Price the [generation loop](source-decode.md) for K **new** tokens. Omit K to use the requested length at runtime; pass 1 to plan a prompt forward only. |
| `--frozen` | Implies inference; opt into [derived weights](source-weights.md): LoRA, affine chains, BatchNorm folds and packed QKV/FFN. The deployed module owns its original parameters and loads its original state dictionary. |
| `--training` | Show [activation replay schedules](train-memory.md) for eligible regions. A time-only query usually retains ordinary autograd. |
| `--backend torch` | Emit ordinary PyTorch expressions and named operations. |
| `--backend inductor` | Leave downstream fusion to Inductor. The caller chooses whether and when to invoke `torch.compile`. |
| `--backend triton` / `cuda` | Offer generated implementations on supported devices. The generated sibling contains the runtime and kernel definitions. Backend-specific launch requirements and ordinary execution paths are described in [GPU cuts](graph-fusion.md). |
| `--backend auto` (default) | Compare portable library implementations and eligible generated GPU regions. A hardware profile refines the comparison; the compiler host does not determine the target. |
| `--dispatch multiversion` (default) | Choose among the installed paths once per executable region. Keep framework semantics for other inputs. |
| `--dispatch static` | Bind the given inference workload to its target. Emit direct calls, fixed schedules and [static weight recipes](source-weights.md). |
| `--dispatch adaptive` | Keep an open shape domain for [matrix orders](machine-plan.md) and retain several warmed launch geometries per shape. |
| `--cuda-graphs` (default) | Automatically place [CUDA graph replay](#ordinary-requests-and-cuda-graphs) at eligible model and decoder entries. `--no-cuda-graphs` leaves framework execution and compact KV reuse available. |
| `--instrument-dispatch` | Link optional per-launch diagnostics into the generated GPU sibling. |

### Compile offline, select for the workload

The [target policy](../cpp/src/transformation/deployment_policy.cpp) separates
three questions. The **compiler host** needs the installed native compiler
and Python parser. The **placement** describes where program inputs live,
such as `--input x=32,64:fp32@cpu` or `--input x=32,64:fp32@cuda:1`. The
**price model** describes how much work costs there; a preset (`--gpu`),
custom rates, memory limits or measured alternatives can supply evidence.
These settings also apply to [saved IR and other frontends](source-ir.md#other-frontends).

For `return torch.relu(x + y)`, a default request can plan and publish
one fused pointwise launch on a machine without PyTorch, Triton or a GPU.
The multiversion export runs its ordinary reference on CPU, when gradients
are required or when the optional GPU runtime is unavailable. The default
`exact` contract still matters: preserving operation order admits this
pointwise fusion. A backend that reassociates a matrix reduction needs
`algebraic`; a different activation approximation needs `numerical`.
Inference and frozen-state assumptions remain separate opt-ins.

Read `deployment.target.placement` and `device_policy` alongside the
physical choices and actual `deployment.device_regions`:

| Policy | Meaning for publication |
|---|---|
| `portable` | Guarded device calls and ordinary framework execution coexist. A mixed workload can retain independent host and accelerator regions. |
| `direct` | Static dispatch targets a specified CUDA placement, NVIDIA profile or explicit GPU backend. |
| `static_requires_target` | Static auto with an open target keeps the portable library program; direct GPU calls require a device contract. |
| `non_cuda_placement`, `unsupported_vendor` | Keep library and semantic rewrites for the specified execution device. |
| `framework`, `training` | The selected framework or training workflow owns execution. |

[Structural ranking](machine-plan.md#read-a-decision) works before profiling;
paired measurements, explicit pins and budgets apply at their own boundaries.
The [target matrix](../tests/source/test_source_targets.py) exercises these
cases independently of runtime GPU availability.

For an unpriced region, **prefer one library operation over generating a
kernel for the same operation**. For example, a complete RMS normalization
can become a named library call; the difference between two estimates of
internal statistics traffic alone does not justify a custom kernel. A
larger fusion can eliminate additional reads or launches. A budget can
also make a smaller temporary decisive, and measured latency can reverse
an unpriced choice. Explicit `--backend triton` and `--backend cuda`
remain useful for requesting concrete implementations.

The distinction between [target-specific lowering and host execution](https://mlir.llvm.org/docs/Dialects/GPU/)
and the [Collage approach to competing backend placements](https://arxiv.org/abs/2111.00655)
inform this separation. Concrete capabilities still govern each candidate:
for instance [cuBLASLt's documented GELU epilogue](https://docs.nvidia.com/cuda/cublas/)
uses the tanh approximation, which is a distinct operator mode from the
error-function expression.

### Ordinary requests and CUDA graphs

Export once and call the model as usual:

```python
from proofline.source import compile_files

report = compile_files(
    "src", stage="optimize", entry="Model", frozen=True,
    semantics="numerical", emit_source="build/model",
)
print(report["deployment"]["replay_entries"])
```

In the published project, load the checkpoint, call `model.eval()`, and
issue `model(x)` under `torch.inference_mode()` or `torch.no_grad()`.
The default auto backend also considers ordinary evaluation in a general
export. An explicit training target keeps the training program. In
Python, `cuda_graphs=False` opts out on both `compile_files` and `from_ir`.
The option governs Proofline's own captures, independently of any CUDA
graphs a downstream compiler chooses.

Three report fields answer different questions:

* `deployment.cuda_graphs` is the requested policy. `replay_entries` names
  the model definitions where C++ actually installed a replay entry.
* `deployment.replay_costs` shows any statically priced boundary. The
  comparison charges one launch for replay, input staging, independently
  owned outputs, both directions of device traffic and amortized capture
  where priced. It estimates the difference between the two paths, not
  total latency. Unknown shapes and loop counts retain a structural choice.
* The `decode_cache` decision under `deployment.decisions` belongs to
  `generate`. It can select [request-local replay](source-decode.md) even
  when the ordinary forward has a different schedule. `device_regions`
  lists generated kernels; an all-PyTorch forward can replay too.

The [source analysis](../cpp/src/transformation/replay_candidates.cpp)
follows calls and container slots to select the outer definition. It
preserves observable Python effects, borrowed results and input writes
on the direct path. Tiny cuts and known fronts where copying dominates
also stay direct. A memory objective or explicit memory budget keeps
ordinary forward pools out of the allocation plan. The Inductor target
leaves recording to the downstream compiler.

The [emitted runtime](../cpp/src/transformation/forward_replay.cpp) warms
on the first real call and records on the next matching call. The same
address can be read directly. When a batch moves, the entry transitions
to its own input slot instead of specializing repeatedly on addresses.
The caller can keep previous results. Each model and thread keeps up to
four active forward recordings, keyed by device, stream, tensor layout
and execution mode. Graph handles stay out of checkpoints and copies.
The cache follows module state, weights and hooks. An enclosing capture,
autograd, training, or `torch.compile` executes the underlying body.
An incremental decode passes its own request and owns its distinct slots.

[Replay admission](../cpp/src/transformation/replay_candidates.cpp) follows the
selected execution schedule. Each installed kernel contributes its actual
launches. A partially fused container contributes the work of its remaining
steps. A fresh activation can be modified inside the recording, whereas an
in-place update through a view of a caller input must remain visible on
that input. The [module catalog](../cpp/src/semantics/module_catalog.cpp)
describes this relationship, including nested sequential containers.

An integer index list can trigger a host-to-device copy while PyTorch
constructs the advanced index. The [index binder](../cpp/src/transformation/capture_indices.cpp)
stages immutable list literals during warm-up, keyed by their values and
device. The generated module keeps those addresses alive across recordings.
Ordinary [advanced indexing](https://docs.pytorch.org/docs/stable/tensor_view.html)
still creates an owned result with the original layout. A private row
projection can instead use a view when the [row analysis](row-demand.md)
shows that its storage is unobservable. See the [replay and gradient
journey](../tests/source/test_capture_indices.py).

Both entry kinds [record BLAS scratch](../cpp/src/transformation/cuda_capture.hpp)
inside the graph-private allocator pool. Like PyTorch's
[CUDAGraph Trees](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/_inductor/cudagraph_trees.py#L141-L165),
they clear the process BLAS workspace cache at capture boundaries. This
matters when a model and Inductor run interleaved: a persistent launch
must survive another client's cleanup. With automatic mixed precision,
a [cached weight cast](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/autocast_mode.cpp#L112-L145)
can expire when the caller leaves its autocast scope. Recording temporarily
disables the cast cache, keeps the selected dtype, and restores the
caller's cache setting at capture exit. This puts the cast inside the
graph, including when a later call enters a fresh autocast scope.
See the [mixed-backend benchmark](dispatch-benchmark.md) and
[lifetime tests](../tests/source/test_forward_replay.py).

### What the compiler knows

The [refinement pass](source-refinement.md) distinguishes evidence established
by the source at a read from evidence contributed by this request. A dominating
`x.size(-1) == 64` fixes the reduction width even for a reusable library. An
example input of shape `[4, 128, 64]` alone only suggests a shape. In the
default mode a different call can still use the same masked tile, another
legal reduction tile, or the original expression.

Use **static** for a controlled serving environment: the requested accelerator
and dependencies are present, the caller supplies the declared shapes and
dtype on the active device, and inference runs without training, gradients,
module overrides, hooks or autocast. Inputs are dense in the default memory
format unless specified otherwise. The compiler tracks non-dense *internal*
views separately and retains live sizes for operations such as prefill and
decode. A static export fixes the dispatcher, not a CUDA toolkit or a
particular device binary; Triton or NVRTC can still compile on the first call.
Use the default mode for a reusable model which also sees CPU calls, gradients,
new layouts or parameter changes. See the [weight lifetime](source-weights.md)
for checkpoint reload and the [region ABI](graph-fusion.md#what-survives-a-warm-call)
for the difference between binding and launching.

Both `compile_files` and `from_ir` take `dispatch` and `instrument_dispatch`.
These options change publication, so switching them can reuse the same
source session, input program and linkage. `deployment.device_regions`
lists the actual entry, input expressions, ordered logical launches, physical
kernel IDs and `folded` decisions. The same kernel ID can appear twice when
two launches share executable code. An empty list means the selected source
has no generated device launches; an ordinary PyTorch optimization can still
be active.

The exported application keeps its existing PyTorch dependency. PyTorch-only
exports run independently of Proofline. Explicit generated kernels use the
corresponding backend in the deployment environment. Compile outside the
hot path, load weights normally, warm the shapes you intend to capture,
then measure the user's actual execution mode. Eager host time and CUDA
graph replay time can favor different implementations.

For a decoder, give the forward entry and the **prompt** dimensions. The
compiler follows the caller's loop back edge and the causal data dependencies.
The exported `generate` creates a request, while `forward` still supports
ordinary standalone calls. Sampling remains in the author's loop. Changing
the number of new tokens at runtime changes the request's capacity. See the
[complete request comparison](decode-benchmark.md) for the distinction
between a faster kernel and a faster generation call.

## Put peak memory on the decision surface

```sh
proofline source optimize examples/source_export.py --entry TrainingStack \
  --bind depth=8 --bind width=256 --input x=8192,256:fp32 --training \
  --memory-budget 352MiB --backend torch --emit-source build/stack \
  --emit-patch build/stack.patch -o build/stack.json
```

This eager example chooses five one-block checkpoints over [0,5). Each
can stop before the block's final projection. The modeled private activation
peak falls from 664 to **304 MiB**, with 272 MiB retained after forward.
The [complete training step](train-programs.md) on the test GPU peaked at
754.29 and **395.29 MiB** respectively. With full replay pricing
(`checkpoint_early_stop: false`), one interval [0,4) wins at 352 MiB.
These are different replay contracts as well as different budget scopes.

| Query | Priority |
|---|---|
| `--objective latency` (default) | Fastest comparable implementation. |
| `--objective memory` | Lowest known live peak, breaking ties by time. |
| `--memory-budget 352MiB` | Minimize time among fitting plans. If all known plans exceed the budget, minimize the excess and report it. |
| Both memory objective and budget | Minimize the peak and show feasibility against the supplied budget. |

A byte budget can use raw bytes or SI/IEC units. Zero is a useful budget for
a fused cut with no materialized temporary. Model work, cumulative memory
traffic, on-chip scratch per workgroup, persistent allocations and peak
device allocations are distinct. A checkpoint's saved forward tape is
also distinct from its high-water mark during replay. The report retains
each quantity separately.

The [source portfolio solver](../cpp/src/transformation/deployment_portfolio.cpp)
selects mutually compatible implementations. It combines independent
sequential cuts using

```text
R = model-retained bytes + request-retained bytes
W = max(local peak - local resident snapshots)
P = R + W
```

Picking the fastest fitting implementation **independently** can therefore
exceed a shared budget. A slower product tree may free room for a faster
packed projection in a different method. The solver keeps a frontier in
(resident bytes, peak bytes, benefit). If a partial plan is no worse on
all three, every sequential continuation is also no worse: the new peak
is `max(P + R_next, R + P_next)`. The cost of an unchanged region remains
in the comparison until another choice covers it. The [native regression](../cpp/tests/transformation/source_selection.cpp)
compares complete deployments to exhaustive enumeration, including infeasible
budgets and simultaneous snapshots.

Coverage follows computation, not the written extent of an expression.
The [portfolio](../cpp/src/transformation/deployment_portfolio.cpp) matches
the operation IDs in `origins` within one function. A replacement retires
an earlier quote when it accounts for every operation in that quote. This
works across temporary assignments; two disjoint ranges of one
`Sequential` call can share a source location and still have independent
workspaces. A partially overlapping region can leave an intermediate live.
Only a known replacement peak earns a storage saving during budget search.
The installed plan counts an unpriced replacement once, without reporting
the superseded implementation as extra work.

For a chain of overlapping substitutions on one axis, such as adjacent
steps in the same container, [weighted interval scheduling](../cpp/src/transformation/interval_schedule.hpp)
reuses the order and predecessor relation across capacity queries.
When the component uses only temporary storage, a possible peak must
equal one of its quoted peaks. At each such capacity, every original
above it needs a replacement. If all replacements for each original
overlap, each compatible plan gets credit at most once for that original.
The solver first satisfies required replacements, then resolves as many
unknown originals as possible, then maximizes benefit. Snapshots, checkpoint
tapes and nonlocal conflicts remain in the general search.

For example, the [storage regressions](../tests/source/test_storage_coverage.py)
compare a Linear followed by ReLU with a second Linear consuming its result.
The first fusion writes directly to the returned tensor. The two-projection
schedule still materializes a `53 × 47` FP32 tensor between launches:
9,964 bytes. At a zero-byte budget, a row-at-a-time implementation minimizes
the excess and reports the budget as infeasible. Naming the projections
changes the placement of the edits, while the same intermediate still
crosses the launch boundary.

The score and the footprint use different multiplicities. A wrapper that
calls the same receiver three times runs its nested layers three times but
owns one copy of each derived weight. `calls` counts the modeled executions
of each site; prices are per visit. For instance, if one snapshot fits,
saving 2 µs at each of those three visits outweighs a 3 µs saving at a
single-use layer. The [weighted portfolio example](../tests/source/test_deploy_weights.py)
executes the resulting project. Counts describe the statically linked
workload, including resolved container slots, rather than a sampled branch
frequency. `peak_saving_bytes` and `latency_saving_us` are signed differences
relative to the original where comparable prices are available.

The [owner of retained state](source-decode.md#prices-and-execution)
determines its multiplicity across generations. Inspect
`model_retained_bytes` for the model's prepared weights and
`request_retained_bytes` for the cache and decode metadata of one
invocation. The aggregate `retained_bytes` covers both for that invocation.

During training, forward tapes **do** overlap. The [training timeline](../cpp/src/transformation/train_timeline.cpp)
carries earlier saves across later operations and accounts for backward
replay, even across several selected regions. Inspect
`deployment.memory.checkpoint_saved_bytes` after forward and
`checkpoint_peak_bytes` for the high-water mark, and each variant's
`replay` for its intervals and incremental work. The portfolio formula
above covers independent sequential cuts. Common inputs, visible outputs,
existing model weights, gradient and optimizer storage, allocations outside
the modeled cuts, and allocator reservation have separate lifetimes. An
unpriced region is reported as such. The budget is an optimization query on
those costs, not a process-wide allocator limit. For a real capacity decision,
see the [fixed-budget training sweep](../benchmarks/community/README.md#capacity-under-a-common-measured-allocation-cap).

## Which helper calls survive fusion?

Consider a weighted RMSNorm whose `forward` calls `self._norm(x.float())`,
casts back to the input dtype and applies a gain. When the selected kernel
absorbs that call, the [publisher](../cpp/src/transformation/deployment_context.cpp)
keeps the Python method available for fallback and direct use. Only the
weighted kernel needs a binding. The helper's decision records
`selected: original`, `calls: 0` and the reason. Its workspace, generated
helpers and private GPU code drop out of the installed plan.

Each selected implementation identifies the original call edges it consumes.
The publisher follows the remaining edges from the linked entries and
explicitly pinned definitions, including through recursive groups. A second
use of the same helper keeps its implementation live; its call count reflects
the remaining uses. A library query treats each linked root as independently
callable. This distinction also applies to callees in other files. The
[export examples](../tests/source/test_deployment_liveness.py) exercise the
fallback, shared use, library and pinned choices.

## Reuse a semantic image or a measurement

For repeated queries in a single Python process, pass the same
[`SourceSession`](source-incremental.md) to `compile_files`. Repricing a
workload reuses the native source image and its matching link facts.
Changing one source file refreshes its syntax and rebuilds the project
relations, including ancestry through an unchanged import.

`--root` names the Python import root. `--project-root` names the base of the
copied project and patch. A repository with code under `src/` can use
`--root repo/src --project-root repo` to include weights and configuration
beside `src/`. When a single directory is the source and neither option is
set, the directory is the copy root. A saved image stores import-relative
paths. Supply its checkout for publication:

```sh
proofline source compile examples/source_ir -o build/source.json
proofline source optimize --from ir build/source.json --entry Projection \
  --project-root examples --input x=256,16:fp32 --semantics algebraic \
  --emit-source build/replayed --emit-patch build/replayed.patch
```

A saved image can still be analyzed on a host without the checkout. Passing
`--project-root` alone with `--from ir` previews the source changes in the
report; the two `--emit-*` switches control writing.
Publishing against source uses the matching original revision, including
imports and helpers outside extracted classes. Older `proofline.source.v1`
images without file revision tags retain their original location and class
matching behavior. The [exchange journey](../tests/source/test_exchange.py)
exercises both paths. Model specs and traces offer IR-level plans; only
source-backed images carry editable Python locations.

The report's `optimization.functions[].decisions` records local matrix
choices, and `gpu_choices[].decision` records graph alternatives at a
common SSA boundary. `deployment.decisions` records what actually won
after backend selection, source-level lifetime accounting and overlap
resolution. Inspect `deployment.changes` for replacements, `files` for
published paths and `memory` for resident bytes, peak workspace and priced
coverage. `--diagnostics` shows the competing Pareto points in text mode.

A profile passed with `--profile measurements.json` can supply `measurements`
in microseconds, `peak_measurements` in bytes and explicit `choices`.
Within each channel use the first matching key in this order:

1. The deployment `site`. Several cuts at one address can have distinct
   suffixes, e.g. `:seq:0-2` for the half-open step range [0, 2).
2. The original source address without its suffix, covering that address.
3. The physical `gpu_choices[].id` when the cut has a single identity.
4. The definition group `symbol:rule`, then the rule alone.

Use the deployment alternative's `name` at a source address and its
`physical_name` at a physical ID. For example, after looking up `cut`
in the [pointwise example](physical-planning.md#follow-a-choice), the
profile `{"choices": {cut["id"]: "original"}}` keeps the original there,
even if the file gains a module docstring and all the byte offsets change.
`{"measurements": {cut["id"]: {"original": 8, "fuse": 3}}}` supplies
a paired comparison on those same exits. These numbers are illustrative.
Use the same inputs, mode and hardware as the measured program.

The [planner](physical-planning.md#reading-the-two-decisions) keeps the
paired reference and its alternatives together. When it combines a
reordered tree with its epilogue, the epilogue ID can still select a
strategy. Use the combined `site` for time or peak observations of the
larger expression. A lower-level peak omits the live prefix and can lead
to a different budget decision.

The [selector](../cpp/src/transformation/deployment_claims.cpp) also
accounts for shared computation across addresses. For example, a gate
can appear as a standalone pointwise fusion and as the prefix of a
joint matrix launch. Both offers remain visible. A pin to the original
joint computation preserves that prefix too. In a latency query a paired
measurement on the joint cut takes precedence over an unpriced local
estimate. Under a storage constraint the portfolio can use an untimed
alternative with a known smaller footprint. Different intervals of a
container invocation may be selected together when their work is disjoint.

For a matrix product use the SSA site
and optionally a shape suffix as in [machine calibration](machine-plan.md).
An example for a particular FP32 256 × 1024 × 64 cut, in microseconds and
extra bytes, respectively:

```json
{
  "measurements": {
    "gpu_tile": {"original": 21.3, "triton.library_gemm": 13.7, "triton.tile_recompute": 25.5}
  },
  "peak_measurements": {
    "gpu_tile": {"original": 2031616, "triton.library_gemm": 1048576, "triton.tile_recompute": 0}
  }
}
```

These are illustrative paired observations for that input. Use site-specific
rows in a heterogeneous project. A profile can bind a particular variant for
collection; remove the binding when choosing from the observations. The
[hardware driver](../benchmarks/community/hardware.py) repeats the deployment
on held-out inputs, compares CUDA events and captures allocator peaks independently.

For generation, `host_launch_us` and `graph_capture_us` price CPU submission
and once-per-request capture separately from device `launch_us`. For
training, `checkpoint_early_stop` selects a replay model and `checkpoint_us`
prices per-interval overhead. Match these parameters to the deployed runtime.

## Choose using a whole-program measurement

The allocation that determines a model's peak can lie after a rewritten
region, or coincide with another layer's still-live input. When complete
program observations are available, supply `profile.programs` instead of
adding per-site estimates. Each entry describes one indivisible alternative
on the **same model, workload, backend and measurement baseline**. For example:

```json
{
  "programs": {
    "original": {"us": 30, "peak_bytes": 11264},
    "fast": {"us": 12, "peak_bytes": 12288, "recipe": {"objective": "latency"}},
    "compact": {"us": 19, "peak_bytes": 4096, "recipe": {"memory_budget": "1KiB"}}
  }
}
```

With these illustrative observations a 6 KiB application budget selects
`compact`. The [native application](../cpp/src/application/source.cpp) then
regenerates that recipe with its **1 KiB regional budget**. Replacing the
regional budget with 6 KiB could produce a different, unmeasured program.
`original` always publishes the unmodified checkout. A recipe accepts
`objective`, `memory_budget` and site `choices` on top of the common
machine profile. A memory-only study may supply peaks without times.
For long-lived measurements, store the measured site selections in
`recipe.choices`, including sites that kept their original implementation.
An objective alone can choose different code as the compiler gains new
implementations. The [community reissue tool](../benchmarks/community/programs.py)
reconstructs these choices from saved decisions and compares the resulting
files and patch against the actual measured program.
Set `choices["@program"]` to reproduce a particular measured program.
Use a profile for the checkout, shapes, caller modes and device on which
its alternatives were measured.

`deployment.program` records the whole-program target, chosen name, actual
comparison, signed savings and feasibility. `deployment.target`,
`deployment.memory` and `deployment.decisions` describe the underlying
recipe. A cap below every measured peak selects the smallest available
program and records `feasible: false`. See the [replay exercises](../tests/source/test_program_measurements.py)
for a round trip through JSON and saved IR.

For the [community benchmark](../benchmarks/community/README.md), a warmed
MobileNetV2 forward at batch 1 needed less additional storage without
BatchNorm snapshots. At batch 8 the saved intermediate tensors paid for
the snapshots. The [program experiment](../benchmarks/community/programs.py)
calibrates actual exports in interleaved order, checks re-emitted patches
and projects byte-for-byte, and executes the chosen programs on new inputs.

## Why these search spaces?

* [FlashAttention](https://arxiv.org/abs/2205.14135) motivates trading arithmetic
  for less off-chip I/O. [Welder](https://www.usenix.org/conference/osdi23/presentation/shi)
  motivates examining producer/consumer tile boundaries. Here prefix
  recomputation, partial library execution and full materialization are
  **competing executable alternatives** under the same graph cut.
* [Sublinear-memory training](https://arxiv.org/abs/1604.06174),
  [Checkmate](https://arxiv.org/abs/1910.02653) and
  [TapeSAC](https://arxiv.org/abs/2611.04897) motivate separating peak
  storage from recomputation time and keeping multiple solutions. The
  static implementation searches source-expressible checkpoint intervals;
  [PyTorch's checkpoint primitive](https://docs.pytorch.org/docs/stable/checkpoint.html)
  executes the selected intervals without a dispatcher trace at compile time.
* [Clang replacements](https://clang.llvm.org/doxygen/classclang_1_1tooling_1_1Replacements.html)
  motivate addressing the original revision rather than mutating offsets
  after each transform. Here one semantic choice can also span several files.

Design and measurement notes: 2026-12-23, development tree based on `27d329c`.
For the pinned applications, inputs, paired measurements and numerical
agreement see the [community benchmark](../benchmarks/community/README.md).
