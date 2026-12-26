# GPU graph cuts: when to keep a tensor and when to recompute it

Physical planning, 2026-12-25 (migration from `16073e8`). The original
measurements below identify their own configurations. See also
[source IR and linking](source-ir.md).

## Run a cut

Save this as `example/model.py`:

```python
import torch

class Branch(torch.nn.Module):
    def forward(self, x, y):
        h = torch.relu(x + y)
        t = h * 2.0
        return torch.softmax(t, dim=-1), torch.sigmoid(t - 1.0)
```

```sh
proofline source optimize example/model.py --entry Branch \
  --input x=256,1024:fp32 --input y=256,1024:fp32 \
  --inference --semantics numerical --backend triton --gpu h100 \
  --emit-source build/branch --emit-patch build/branch.patch -o build/branch.json
```

In the report, follow a computation through these records:

| Record | What it establishes |
|---|---|
| `optimization.functions[].blocks` | Logical tensor SSA, including observable calls. |
| `computation` on that function | Ordered steps, parameters and buffers mapped to their original calls. Use `computation.blocks` when expanded, otherwise the logical blocks. |
| `gpu_choices` on that function | Physical cuts over computational SSA. Each `id` names a decision boundary. `root` identifies the anchor; `outputs` lists the actual exits in ABI order. |
| `deployment.placements` | Outcome for each `choice_id`: disabled by policy, unplaced in source, offered for selection, or installed. |
| `deployment.decisions` and `deployment.device_regions` | Follow `choice_ids` to the contributing cuts. One region can implement several cuts, several launches can implement a cut, and equal programs can share one kernel definition. |

The [native planner](../cpp/include/proofline/transformation/graph_fusion.hpp)
names a cut by function, result and topology or named operation. Additional
exits distinguish overlapping multi-result patterns. Moving a file or
introducing a local binding leaves this identity intact when SSA IDs stay
the same. An arbitrary graph rewrite may create different SSA IDs. Source
site names remain separate so existing measured profiles and pins continue
to identify their original deployment boundaries.

An alternative contains an ordered list of `launches`. Each launch
identifies an implementation: generated code or a library entry with the
same tensor ports. Named framework replacements can be expressed entirely
in `library`. The first `library_prefix` entries of `library` execute before those launches;
the rest consume their results. A `pack` names the common input and
the projection results in channel order. A scalar `epsilon` use has its
own ID outside the tensor arguments. A `port_issue` identifies an
operand where the given workload conflicts with the generated ABI. This
distinguishes a proposed implementation from a legal choice on those
inputs, and from an actual edit to a Python file.

The arithmetic `dtype` belongs to the cut. In
`(x.half() + y.half()).relu()` a pair of FP32 function inputs feeds an
FP16 add and ReLU. Their physical ports, storage costs, arithmetic rates,
and launch specialization use FP16. A target with no applicable rate can
still report launch counts, traffic and memory. An explicit format lock
in the query instead reports the operand conflict. See the [mixed-format
and output-only trace cases](../cpp/tests/transformation/graph_fusion.cpp).

```text
Materialize: x,y ──► [add relu scale] ──┬──► [softmax]
                                        └──► [sub sigmoid]

Recompute:   x,y ──┬──► [add relu scale softmax]
                   └──► [add relu scale sub sigmoid]
```

Brackets denote launches. Both consumers in the last plan evaluate the
same SSA producer. A single kernel with a diamond-shaped expression instead
shares that value in a local slot. Neither case duplicates a source
definition or invents a context-dependent ID. If an operand is itself an
expression, such as `x @ w` in `h = relu((x @ w) + y)`, only the operations
inside the cut repeat. The external product stays at the original binding.

The `triton.library_consumers` alternative keeps singleton calls such as the
softmax in PyTorch and generates only multi-operation groups. Price that
combination against the same multi-output cut. Pricing the two branches
independently would classify the shared tensor as an output on one side
and an input on the other, omitting it from *both* temporary peaks. To
replay one implementation, pass `--profile` a JSON file such as
`{"choices":{"gpu_fanout":"triton.library_consumers"}}`; use the full
deployment site string instead of the rule to select one occurrence.

### Where should an activation run?

For two matrix products sharing a pointwise step, cutting the graph on
either side of the activation changes the lifetime of the hidden tensor.
The `pipeline` topology compares these schedules on the same outputs:

| Strategy | First product | Second product |
|---|---|---|
| `materialize` | Generate product + activation | Generate product + epilogue |
| `library_gemm` | Generate product + activation | Retain framework operations |
| `tile_recompute` | Retain framework product | Generate activation within each column tile + product + epilogue |

For the [native example](../cpp/tests/transformation/graph_fusion.cpp),
the input has 13 rows, the hidden width is 31 and the output width is 23.
The original schedule keeps both pre- and post-activation values live
while evaluating GELU: `2 × 13 × 31 × 4 = 3,224` temporary bytes. The
tiled FP32 schedule keeps one `13 × 31` buffer (1,612 bytes), even though
the second launch reads from a materialized matrix result. Counting only
that second launch would incorrectly report zero bytes for the pipeline.
Exposing the activation as an additional return value changes the cut.

This design distinguishes the operation that shapes a launch from the
operands crossing its boundary, as in the [XLA:GPU emitter architecture](https://openxla.org/xla/emitters).
Pricing competing tile scopes rather than minimizing arithmetic alone
also follows the traffic-centered question studied in
[Welder, OSDI 2023](https://www.usenix.org/conference/osdi23/presentation/shi).
The table describes Proofline's candidate set; costs and available
variants depend on the supplied numerical and backend contracts.

### A projection is a choice of implementation and layout

The [planner](../cpp/src/transformation/graph_fusion.cpp) distinguishes
the operation in the graph from the implementation of its accumulator:

| Computation | Framework alternative | Additional generated choices |
|---|---|---|
| `x @ w + b`, vector bias | `named_library`: one linear call | One matrix product with a column bias |
| Biased product + supported activation | `library_epilogue`: one ATen call | A generated epilogue, optionally with a prepared weight |
| Gating + product | `library_gemm`: fuse the pointwise producer, retain the matrix library | Compute the gate inside the product, optionally pack the upstream projections or prepare the downstream weight |

With comparable timing evidence the alternatives compete on their actual
boundary. Otherwise automatic selection gives an equivalent single-call
library implementation precedence. A generated matrix program may also
remove intermediate writes and reads that the available library sequence
requires. For an untimed, transposed IEEE FP32 product or a tiled prelude,
the planner compares those saved elements with the extra panel requests
from the selected grid. Panel requests express reuse across thread blocks;
cache hits and elapsed time require a target. The memory objective can
still favor a cut which uses less temporary storage.

Frozen FP32 state adds a second physical orientation. A
`prepack_epilogue`, `prepack_tile` or `prepack_joint` retains the source
weight ID in the launch ABI. `prepared_weight` identifies that port and
the physical product reads its contiguous `[K,N]` snapshot. The joint
case also coalesces upstream projections. Snapshot storage, its read and
write at setup, and the steady-state matrix schedule enter the same quote.
For unpriced execution, count one use unless the query supplies reuse;
prefer the prepared layout only when the removed intermediate traffic
covers preparation and the row tile is populated. A user can still compare
the implementations under another profile without re-extracting the model.

The [native cases](../cpp/tests/transformation/graph_fusion.cpp) exercise
selection with and without a library provider, independently selected row,
column and reduction panels, and a gated product with both snapshots.

## Three levels of ownership

1. [Tensor SSA](../cpp/src/transformation/tensor_ir.cpp) owns tensor
   identity, effects, block boundaries and origins. The shared
   [computation projection](../cpp/include/proofline/semantics/computation.hpp)
   separates invoking a module from evaluating its tensor operations.
   An indexed module and a functional application can expose the same
   ordered tensor ports. The original invocation, container and parameter
   identities remain available for the source adapter.
2. [The cut planner](../cpp/src/transformation/graph_fusion.cpp) partitions
   a block backwards. A producer joins a compatible consumer group when
   all of its uses agree. If the uses lead to different groups, compare a
   common materialized value with in-consumer evaluation. A returned
   intermediate or a host effect can make the original value necessary.
   An unsupported operation splits the island; its neighbors can still be
   lowered. The [kernel IR](../cpp/src/transformation/graph_fusion_kernels.cpp)
   binds tensor ports, scalar instructions, row reductions, matrix
   accumulators and broadcasts. It accepts computed blocks from every
   frontend. A failed join at a residual or branch leaves independently
   executable product epilogues available. The [cost model](../cpp/src/transformation/graph_fusion_cost.cpp)
   compares the lifetime and traffic of the actual schedules. Physical
   discovery uses neither an AST nor source containment.
3. [Source projection](../cpp/src/transformation/graph_fusion_source.cpp)
   maps physical choices to lexical operands and edits. The [slot binding
   rule](../cpp/include/proofline/semantics/python/arguments.hpp) maps the
   source occurrences in `torch.addmm(mat2=w, input=b, mat1=x)` to `b, x, w`
   for the kernel, while captures run in [Python evaluation
   order](https://docs.python.org/3/reference/expressions.html#evaluation-order).
   A reassociated product supplies its two new expressions at this boundary.
   One [binding](../cpp/src/transformation/graph_fusion_source.hpp) describes
   the launch inputs, fallback expressions and private assignments to remove.
   For example, in `p = layer(x); q = p; x = y; return relu(q)`, the old
   `x` must be read before the rebind. A closure that observes `p` also
   makes the original binding live. The [lexical
   tests](../tests/source/test_region_bindings.py) exercise both cases.

   [Module bindings](../cpp/src/transformation/graph_fusion_binding.cpp)
   trace a normalized step back to its logical invocation. A sequence may
   contain several disjoint selected slot ranges at one source location.
   Execution carries the current tensor through the selected ranges and
   the remaining framework layers in order. A multiversion entry checks
   observable module calls, hooks and configuration before reading implicit
   state. When two layers each project the same input, a hook on
   `layers[0]` can replace `layers[1]`. Packed implementations check the
   first receiver before fetching the second, even when the kernel uses
   the second result first. The fallback reuses the receivers already read and evaluates
   outstanding lookups at their original uses. If the packed projections
   already ran before a device miss, it consumes their results instead of
   repeating those calls.

   The [region linker](../cpp/src/transformation/dispatch_regions.cpp)
   works on the **selected** edits, with their ordered ports still attached.
   Source reachability runs first: an inner helper can remain callable from
   a Python fallback without bringing another GPU binding into the package.
   Independent [keyword insertions](../cpp/src/transformation/source_syntax.cpp)
   for row selection and request state can share a signature or call. They
   claim argument names, leaving the preceding tensor expression available
   for a separate rewrite. Identical launches share a kernel definition in
   the sibling module. Both the project and the patch carry that file; the
   deployed Python imports neither Proofline nor FX.

Use the PyTorch/Inductor backends to leave kernel choice to the framework.
Auto deployment considers eligible kernels even on an offline build host;
the [device policy](source-deployment.md#compile-offline-select-for-the-workload)
separates workload placement from the availability of price evidence.
The [execution contract](source-deployment.md#what-the-compiler-knows)
controls which runtime decisions an explicit GPU export keeps.

## Named computation boundaries

The [standard computation projection](../cpp/src/transformation/standard_pattern.cpp)
binds the observable result, tensor inputs, scalar options and ordered members
of a recognized subgraph. For example, `e = x.exp(); y = e / e.sum(-1, True)`
exposes a softmax in numerical mode. Both reads of `e` stay inside the cut.
Returning `e` as a second result makes that materialization observable.
Giving the denominator a local name changes how to edit the source, not the
graph. An intervening write, another reduction axis or a rounded division
changes the computation itself.

Inspect `optimization.functions[].patterns` even with the framework backend.
An RMSNorm decomposition records the normalized suffix and whether epsilon
is a numeric constant, a live value, or a member read inside an absorbed
helper. Shared [axis semantics](../cpp/include/proofline/semantics/normalization.hpp)
also serve direct operators. A positive dimension denotes the last axis
only for the rank used to infer it. The library projection and kernel launch
carry that condition; transposed keys and attention scores may have distinct
ranks under broadcasting. [Physical planning](../cpp/src/transformation/graph_fusion_patterns.cpp)
can use those facts without a checkout, reusing the normal kernel ABI and
keeping larger fusions in competition. The [cost model](../cpp/src/transformation/standard_cost.cpp)
evaluates the reference graph and its replacement on the same boundary.
Without a device profile the element type still determines storage and
traffic. Repeated calls use per-edge means for work and time, and the
maximum live temporary footprint. Unknown extents keep an unpriced
alternative; a concrete row wider than the launch domain rules it out.
Source bindings can extend the physical lifetime of an intermediate.
Only [source placement](../cpp/src/transformation/standard_ops.cpp) consumes
Python bindings. The library implementation and generated implementation
share the lexical binder and preserve external reads and hook fallbacks.

A framework operation appears as a `named_library` alternative with the
same choice ID, a library output and zero generated launches. An unpriced
automatic deployment prefers this one-call implementation. A fusion that
also consumes a producer, a measured time or memory advantage, or an
explicit backend choice can justify emitting device code instead. A
framework-only implementation (for example a reduction wider than the
available kernel) remains visible on the same boundary.

The [matrix projection](../cpp/src/semantics/projection.cpp) has a second
kind of library substitution. A GEMM with an independent column addition
and an empty post-operation program can use one framework linear call.
For a stored matrix of shape [K,N], the call receives its transpose view;
an existing [N,K] weight needs no extra view. The binder consumes the same
matrix and bias ports as the generated kernel. It also retains matrix-only
input rank on mm, dispatch through an observed Linear module, and a
separate bias addition when automatic mixed precision would change the
output dtype. This is a library operator, not a generated GPU kernel; its
physical record uses the projection's launch description to quote the
matrix dimensions and orientation.

This separation follows [operation DAG rewrites](https://mlir.llvm.org/docs/DeclarativeRewrites/)
and [costed graph substitutions](https://theory.stanford.edu/~aiken/publications/papers/sosp19.pdf).
The [source-erasure scenarios](../tests/source/test_standard_patterns.py)
compare the candidate before and after removing its original Python file;
[cost scenarios](../tests/source/test_standard_cost.py) cover model specs,
runtime traces and symbolic extents.

## What survives a warm call

Multiversion and adaptive exports keep the Python reference callable on a
CPU worker. Their companion registers the selected kernel definitions
without importing Triton or probing CUDA. A cold dispatch resolves the
backend only after checking the whole region, including whether its stream
is being captured. The first eligible Triton dispatch imports the optional
package and binds the real [inspectable JIT functions](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/jit.py)
once under a module-local lock. CUDA dispatch instead loads the optional
driver and NVRTC bindings. A missing backend keeps the reference path;
the [standalone CPU test](../tests/source/test_optional_accelerators.py)
also exercises this with a broken optional package. Static device exports
keep their direct launch contract.

On a CPU-only PyTorch **build** the default entry binds directly to the
library path at import. A CUDA-enabled build may receive a CUDA tensor
later, so the first CPU request never disables the device path.
`TRITON_INTERPRET=1` selects the optional interpreter on CPU for FP32,
FP16 and BF16 kernels, and
instrumented exports retain the detailed reference decisions. For
offline inspection with Triton installed, `_load_triton()` on a
multiversion companion binds the JIT functions without launching them.

The arithmetic format belongs to each launch. In a
[mixed-precision forward](../tests/source/test_region_precision.py),
`x.half()` changes the format of its consumers, even when the entry
contract says `x` is FP32. The linker separates launches of different
formats so the entry guard, schedule and actual arithmetic agree. An
explicit `--dtype` restricts which cuts can run as kernels; other
formats retain their original tensor operations.

On 2026-12-25, importing a companion with three FP32 definitions (add and
ReLU, RMSNorm, transposed GEMM with bias and tanh) took a median 53.57 ms
at `16073e8` and 2.24 ms with deferred binding. This measures **import
only**, with PyTorch already loaded, CUDA hidden and Triton installed:
five fresh CPython 3.13 processes per build, bytecode writes disabled,
PyTorch 2.11.0+cu128 and Triton 3.6.0. The cost of importing Triton
shifts to first device use. All three programs also ran on an RTX 3070
Ti Laptop, including three CUDA Graph replays with updated inputs.

The [region linker](../cpp/src/transformation/dispatch_regions.cpp) groups
adjacent assignments, tuples and returns whose inputs can be read together.
In the example above a materialized producer and its two consumers can share
one dispatch. In a container, disjoint selected slot intervals share the
original call expression. Contiguous launches pass intermediate activations
by their physical value IDs; a host-only layer ends the run. Only the last
activation of each run leaves the region. A change of device ordinal or
arithmetic format also separates runs. Inspect `choice_ids` and the aligned
`launches`, `providers`, and `kernels` in `deployment.device_regions` to
distinguish a shared dispatch from a fused kernel or a reused definition.

A library-only schedule delegates launch geometry, streams and caching to
PyTorch. Its companion includes the selected library call and omits the
generated backend and prepared-kernel cache. A mixed schedule checks the
availability of every implementation before running the first operation.
For example, a launch with provider `torch` and symbol `torch._addmm_activation`
can share an entry with a generated `triton` launch. A cache hit reuses the
geometry and passes the current parameters to both implementations.

The region signature distinguishes tensor ports, scalar launch operands
and host controls. A live normalization suffix participates in cache
admission but never reaches the device ABI. Likewise a model owner gives
prepared weights their lifetime. For a prepared right factor, admission
checks the original matrix's shape, then the adapter supplies a contiguous
transpose to the launch. The reference keeps its original matrix, and a
late failure elsewhere in the region skips preparation entirely.

An implicit parameter read depends on the live module invocation.
Multiversion and adaptive exports check those observations before loading
the parameter, in the order that permits each access. For example, a layer
can be replaced with an Identity after export. Its module type determines
whether a weight access is meaningful. A hook on the last fused layer
routes the entire run to Python before the first launch. A packed entry
also checks its producers before computing the activation, and reuses that
activation on a device miss. This keeps [module call behavior](https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html)
distinct from functional tensor operations. The
[composition tests](../tests/source/test_region_composition.py) exercise
both explicit bindings and nested containers, including a layout change
that affects only the second launch. The same tests distinguish vector
[matmul](https://docs.pytorch.org/docs/2.11/generated/torch.matmul.html)
from [mm](https://docs.pytorch.org/docs/2.11/generated/torch.mm.html).
For a shared matrix, a vector has one physical row and the output keeps
its vector shape; an explicit matrix-only operation retains its rank
contract. Independent launches on explicitly distinct CUDA devices get
separate regions even when their Python statements are adjacent.

[Native specialization](../cpp/src/transformation/dispatch_specialization.cpp)
uses [source proofs and workload facts](source-refinement.md) to prune
unreachable kernel domains, choose tiles, and determine the remaining tensor
ABI. [Code generation](../cpp/src/transformation/dispatch_codegen.cpp)
substitutes the dimensions of intermediate results into the downstream
requirements. A mismatch at the last consumer costs zero device launches.
Only after the entire domain matches does the cold path launch each kernel
once and retain the ordered executable schedule.

For LayerNorm and RMSNorm the final normalized axes determine **one**
logical reduction row. A suffix of `(2, 11)` selects a 22-value row,
while the [input and affine shapes](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/layer_norm.h)
retain both axes. A new leading batch dimension can reuse this program;
the same 22 values in an `(11, 2)` suffix describe another operation.
The [source dispatch cases](../tests/source/test_normalization_dispatch.py)
exercise scale, shift, modules, changing leading dimensions and live
epsilon values. A live epsilon is a scalar argument at its original
launch. It stays outside the tensor specialization key.

* **Static** calls the target launcher directly. A fixed-width reduction
  and an affine view can pass literal geometry into the device program.
  Single-shape products receive literal tiles. When a selected decode or
  row-demand rewrite changes the rows reaching a product, the launcher
  binds its tile with the executable, without a region dispatcher.
* **Multiversion** has one lookup on the live inputs of the region. It
  retains the last schedule for each of up to eight first-input shapes.
  Ordinary masked pointwise grids can reuse a workload-selected tile.
  Open row widths, matrix row counts and paired rotary extents select
  from the target's finite tile table on a miss.
* **Adaptive** also selects tile size by the actual extent on a miss. It
  retains up to four schedules per shape for 64 first-input shapes, e.g.
  alternating layouts. The hardware planner for a symbolic matrix chain
  is a [separate decision](machine-plan.md).

Each reuse supplies fresh tensor addresses, the live epsilon where present,
fresh outputs and the current stream. **Static Triton** keeps up to eight
bound grids per physical kernel. The key contains the device, operand types
and alignments, and the dimensions and strides that contribute to the grid
or its compiled arguments. This distinguishes Q from K even when their grid
sizes coincide. A hit calls the bound launcher directly; a miss runs the
selected kernel once through the [Triton JIT](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/runtime/jit.py)
and retains only code and scalar geometry. The [binding test](../tests/source/test_static_launch.py)
changes weights, epsilon, row count and input offset while retaining earlier
outputs. [Launcher and tile controls](dispatch-ablation.md) measure these
two effects separately on the earlier exports.

In **multiversion** and **adaptive** modes a shape lookup predicts a hit;
[PyTorch's native tensor checks](https://github.com/pytorch/pytorch/blob/v2.11.0/torch/csrc/dynamo/guards.cpp#L167-L219)
confirm dispatch keys, size, stride, dtype, device and gradient metadata
in one call over the boundary inputs. Execution mode and required pointer
alignment are separate facts. Where the API is absent the cold path remains
available. Warm the region before CUDA graph capture. During capture a cold
region, like an autograd call or an enclosing `torch.compile`, uses the
original expression in the two reusable modes.

The [support definitions](../cpp/src/transformation/dispatch_runtime.cpp)
are linked on demand. Add `--instrument-dispatch` (Python:
`instrument_dispatch=True`) to emit
`module._proofline_gpu.proofline_dispatch_stats()` and
`reset_proofline_dispatch_stats()` with the usual generated alias. Records
are per logical launch: Q and K can share an entry and a kernel yet have
different head counts in `hot_shapes`. Reset clears counts and the last
path while preserving prepared schedules. Ordinary exports omit the
statistics API, state, locks and recording calls entirely.

* [Triton emission](../cpp/src/kernels/emit_triton.cpp) retains the compiled
  grid on 3.3+ in the 3.x series. The 3.6.0 NVIDIA path can bind the
  [driver launcher](https://github.com/triton-lang/triton/blob/v3.6.0/third_party/nvidia/backend/driver.py)
  directly if there is no scratch allocation. Attaching a profiler switches
  the call to the [compiled runner](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/compiler/compiler.py)
  so hooks still run. The interpreter and other ABIs use the normal JIT call.
* [CUDA emission](../cpp/src/kernels/emit_cuda.cpp) retains the device
  function in its loading context. Argument slots are thread-local because
  the driver call can release the GIL. Each invocation refreshes all input
  and output pointers. A captured graph records those actual launches;
  replay does not execute Python or increment the site counters.

These are different costs. As [PyGraph](https://arxiv.org/abs/2503.19779)
illustrates, replay can amortize submission across a GPU graph. It cannot
tell us the per-call price paid by a user running ordinary eager Python.

### From five bindings to three regions

On 2026-12-24 the Stories260K source from the
[community fixture](../benchmarks/community/fixtures.py) was exported on
an RTX 3070 Ti Laptop (PyTorch 2.11.0+cu128, Triton 3.6.0), comparing
`feecac7` with this source path. The same [decode workload](../benchmarks/community/decode.py)
used a batch of eight 448-token prompts, 32 new tokens, FP32, numerical
semantics, frozen weights, the local NVIDIA pilot profile and automatic
selection including the packed FFN. These are counts in the generated GPU
sibling, not execution-time measurements:

| Export | Dynamic selection entries | Physical Triton definitions | Python lines | Bytes |
|---|---:|---:|---:|---:|
| Previous default | 5 | 4 | 895 | 37,632 |
| Multiversion | 3 | 3 | 497 | 20,388 |
| Static | 0 | 3 | 89 | 4,629 |

Three different mechanisms account for the difference:

1. The weighted RMSNorm in `forward` absorbs its helper. Only one
   normalization kernel is live; the original Python helper remains.
2. Q and K are separate rotations with different numbers of heads. They
   share one regional selection over six distinct inputs and one physical
   executable. The fixed-rank ABI encodes the two broadcast axes while
   supplying live token counts and strides. The same module runs both the
   448-token prefill and one-token decode.
3. For the packed FFN, the linked inner width is 172 and the output width
   is 64. The direct launcher uses a 344-element row pitch for its two
   panels. `M` remains live. The first call no longer chooses the feature
   dimensions, the tile, or the number of pipeline stages.

In all four new configurations (including adaptive and instrumented
multiversion), the CUDA graph inventory for a prefill contained 11 weighted
normalizations, 10 rotations and 5 packed FFN launches out of 88 total.
Greedy generation and sampling at seed 1224 each matched 256/256 new
tokens, including 30 graph replays per request. Counts in a CUDA graph
and calls to the Python instrumented entry are different quantities.
The [rotary](../tests/source/test_rotary_fusion.py),
[Linear](../tests/source/test_linear_fusion.py) and
[region](../tests/source/test_dispatch_regions.py) cases isolate the three
boundaries with smaller examples.

### Prefill and decode can share code without sharing geometry

The [source scheduler](../cpp/src/transformation/graph_fusion_kernels.cpp)
binds a matrix program to three independent axes: a row tile BM, a
column tile BN, and the reduction panel BK. Once the layout, prelude,
width and arithmetic precision choose BN and BK, only M can change the
row tile at entry. M is the product of the leading axes; a vector has
one row. For example, a narrow packed projection can use BM=16 with two
warps through M=16 and BM=32 with four warps for a larger prefill. The
[paired request experiment](dispatch-ablation.md) found that 156 of
160 launches used the small domain. In a region where all row counts
have the same schedule the launcher carries one literal tile.

On a contiguous [K,N] FP32 product with enough output tiles, the
schedule can expose 32×64 outputs with BK=32. A transposed [N,K]
operand changes the loads and register pressure: the corresponding
32×64 tile uses BK=16. These are implementation choices; the mathematical
weight keeps its original SSA identity when a frozen snapshot supplies
a different physical orientation. The [standalone kernel
API](../cpp/include/proofline/kernels/codegen.hpp) retains square tiles
for programs with an empty matrix schedule.

The [region linker](../cpp/src/transformation/dispatch_regions.cpp) propagates
the selected row-changing rewrites down their existing call edges. A fixed
row count from the source still folds; a linked prefill shape alone cannot
fix M across a generation. The [static launcher](../cpp/src/kernels/emit_triton.cpp)
chooses the tile after a binding miss and retains the resulting grid and
runner. RMSNorm instead depends on the trailing width, 64 in both phases.

### A fixed row width and a padded tile

LayerNorm and RMSNorm flatten exactly the specified contiguous suffix.
For a shape ending in (3, 257), one row has width 771 and needs a 1,024
element tile, even with live leading axes. A scale, shift or live epsilon
remains an independent port; the emitted LayerNorm computes the centered
variance in FP32. Short Triton rows through 512 use a single warp to
exchange partial reductions with shuffles. CUDA uses its own shared
reduction tree. Run [the source benchmark](../benchmarks/normalization.py)
to compare direct exports and CUDA Graph replay with eager PyTorch; its
JSON records the actual selected rules, first calls, and warm samples.

The logical width controls row addressing and the reduction. A launch tile
only controls how much work a block can cover. For a known width of 37,
[Triton](../cpp/src/kernels/emit_triton.cpp) launches 64 lanes of logical
work, masks columns 37–63, and divides the RMS sum by 37.
[CUDA](../cpp/src/kernels/emit_cuda.cpp) uses a constant loop bound and
allocates a static shared row of 37 floats. Both launch `numel // 37`
blocks, so the batch and sequence lengths can still vary. Both omit the
width argument from the kernel and any bound launch; broadcast spans and
a live epsilon retain their own slots. A static export with a completely
open reduction width retains the general PyTorch implementation: one
fixed block cannot cover an arbitrarily wide row. In multiversion mode
the same input can select a target reduction tile at entry.

On 2026-12-24 UTC, direct and bound launches on an RTX 3070 Ti Laptop
matched PyTorch 2.11.0+cu128 for FP32 softmax and broadcast-add RMSNorm
with shapes `(2, 3, W)` at fixed W=37 and W=8192 and dynamic W=37.
The [emission regression](../cpp/tests/kernels/emission.cpp) also checks
the Triton dynamic-epsilon ABI for a fused broadcast.

### Folding a non-dense address

The default static input contract is dense; this says nothing about internal
views. For `z = x.transpose(-2, -1)` on a dense `[7, 37]` input, the
logical tensor `z` has shape `[37, 7]` and element strides `[1, 37]`.
A logical output offset `i` therefore reads `i // 7 + (i % 7) * 37`,
not `i`. The [shared address projection](../cpp/src/kernels/emission.cpp)
folds contiguous runs, singleton dimensions and broadcast axes directly
into Triton/CUDA code. A slice's starting displacement already belongs
to the tensor pointer. For a matrix tile, row and column coordinates
already exist and can be used without flattening and unflattening them.

Only the static contract consumes `dense_input_strides`. A view whose
physical map remains symbolic can be converted at the affected port
instead. Reusable code keeps the actual stride in its region domain.
Compare the [source-to-device cases](../tests/source/test_dispatch_views.py)
with the [operator inference](../cpp/src/semantics/refinement_strides.cpp).

### A two-output cut with real strides

The [complex product matcher](../cpp/src/transformation/rotary_pattern.cpp)
binds `a*c - b*s` and `a*s + b*c` by their SSA operands. It indexes the
two possible cross pairings within each effect-free region. Materializing
a local product, commuting multiplication, or interleaving independent
rotations preserves the pattern. An intervening write or an additional
observer of a private product changes the required computation. The
[decoder prefix analysis](../cpp/src/transformation/decode_prefix.cpp)
uses the same arithmetic to trace rotated values to their original query
and key projections, including through a helper returning a pair.

The [physical choice](../cpp/src/transformation/graph_fusion_rotary_plan.cpp)
has two explicit outputs in real/imaginary order, one launch and six
arithmetic operations. Its price charges both output writes. Multiple
candidate pairs may share a result; the ordered exits distinguish them.
The [source adapter](../cpp/src/transformation/graph_fusion_rotary.cpp)
binds those outputs in lexical order and preserves the original reference
expressions. Both [device emitters](../cpp/src/kernels/emit_rotary.cpp)
lower the same typed instructions and share four loads.

A [rotary embedding](https://arxiv.org/abs/2104.09864) in a transformer often gets
`a` and `b` by unbinding interleaved components of a packed projection.
Even the Q and K views can have different head counts at the same row
stride. Copying these tensors to contiguous buffers would consume the
storage and bandwidth the cut is meant to save.

For logical output offset `i`, the shared layout projection computes
`row = i // period`, applies `row %= wrap` when the frequency table repeats
across a batch, and loads offset `row * rowstep + (i % run) * step`.
The coefficients specialize the Triton indexing expression and the NVRTC
source. `step=2` models interleaved components; a larger `rowstep` traverses
packed QKV records. A head-wise frequency table has `run=D`,
`period=H*D`, `rowstep=D` and `wrap=T` for repeated batches. Layouts outside
that representation retain the Python expression. See the [packed view
scenarios](../tests/source/test_rotary_fusion.py) and [stream and capture
journey](../tests/source/test_deploy_runtime.py).

## A matrix tile changes the trade-off

For `torch.relu(x + y) @ z`, shapes `[M,K], [M,K], [K,N]`, the planner can:

| Implementation | Matrix path | Prefix evaluations per element | Explicit prefix storage |
|---|---|---:|---:|
| Original | library | 1 | up to two M×K tensors |
| `triton.library_gemm` | library after fused prefix | 1 | one M×K |
| `triton.materialize` | generated GEMM after fused prefix | 1 | one M×K |
| `triton.tile_recompute` | prefix inside each K loop | ceil(N/BN) | zero |

The last row uses a [tile-local prelude](../cpp/src/kernels/emit_triton.cpp)
on the left-hand tile before `tl.dot`. Masking after the prelude matters:
a padded lane can become nonzero, or even infinite, before multiplication.
The output epilogue consumes the register accumulator. The corresponding
[physical planner](../cpp/src/transformation/graph_fusion.cpp) also
compares packing projections into one wider matrix whose lanes are addressed
directly. A typical gated feed-forward block uses `--frozen --backend triton
--semantics numerical`.

The [matrix schedule](../cpp/include/proofline/kernels/codegen.hpp)
supplies the output tile BM × BN, reduction panel BK, warp count and
pipeline depth to the emitter and [fixed-tile pricing](../cpp/src/transformation/machine_gemm.cpp).
There are ceil(M/BM) × ceil(N/BN) independent workgroups. A wider BN
reduces repeated scalar work but also reduces parallelism. A deeper BK
changes the number of panels and the storage each one needs. The planner
estimates scalar work, cache requests, DRAM traffic and matrix time
separately. A library product can choose its own tile or split the
reduction. An integrated library activation belongs to its final step:
it inherits that workspace and launch count, with neither a second tensor
for the activation nor a generated-kernel wrapper.

**Pipeline storage.** On 2026-12-24 UTC, the Stories260K prefill on an RTX
3070 Ti Laptop (PyTorch 2.11.0+cu128, Triton 3.6.0) exposed a second
dimension of the launch plan. Packing the two SiLU-gate inputs into a
single pointer still issues two independent panel loads. At M=3584, K=172,
N=64, a 64-wide FP32 tile with three [software pipeline stages](https://triton-lang.org/main/python-api/generated/triton.Config.html)
required 112 KiB of shared memory per block, above the 99 KiB limit.
The [emitter and cost model](../cpp/src/kernels/emission_internal.hpp)
use a single stage for tile-local preludes, so the scalar producer feeds
the dot directly. The same tile required 32 KiB in FP32 and 16 KiB in
FP16/BF16. FP32 preludes with one through four tensor inputs all used
32 KiB. A plain product defaults to three stages unless its matrix
schedule specifies a different depth. The [resource
boundary test](../cpp/tests/transformation/graph_fusion.cpp) checks
eligibility at the two-panel capacity and one byte below it.

**A tiled prelude can run just once.** The [native regression](../cpp/tests/transformation/graph_fusion.cpp)
checks the selected tile boundary and the first column beyond it. For
`relu((relu(x) * y) @ z)` with M=128 and K=64, each extra column tile adds
16,384 scalar operations. Only the two input operations repeat; the
matrix product and final ReLU still cover the same output elements.

On 2026-12-24 UTC, combining this change with the
[updated Triton launch table](https://github.com/kongtou20070406/proofline/pull/9)
selected B=64 for this input. We forced `triton.tile_recompute` and profiled
the exported FP32 program on an RTX 3070 Ti Laptop with PyTorch 2.11.0+cu128,
Triton 3.6.0 and TF32 disabled. At N=64, 65, 128 and 129, CUDA recorded one
kernel per call with 2, 4, 4 and 6 thread blocks respectively. With two row
tiles, this gives 1, 2, 2 and 3 prefix evaluations per element. Three input
sets per shape matched PyTorch exactly. This checks the launch geometry;
the earlier timing study below used the preceding launch table.

**Temporary peak** is the high-water mark of tensor allocations attributable
to the cut. Inputs, resident weights and common visible outputs are excluded.
Allocate each result before releasing inputs at their last use. Count a
shared tensor once, include per-operation workspace and keep a library
suffix in the same comparison. A fused scalar is never a separate tensor.
This is distinct from traffic (`bytes`), per-workgroup fast memory
(`scratch`), allocator reservation and the peak of an entire process.
Concrete shapes and dtype suffice for a tensor-size calculation even in the
absence of a GPU profile. A symbolic extent can leave an estimate unknown.

Tensor SSA releases an input at its last use. Source deployment additionally
charges CPython's local ownership: for the branch example, `h` and `t` can
both remain live when the subtraction allocates its result. At 256×1024
FP32 the original SSA peak is 2 MiB and the original source peak is 3 MiB.
Reusing the name `h` for the scaled value releases the previous tensor
after evaluation of the right-hand side and restores the 2 MiB peak.

**Composition across cuts.** [Projection costs](../cpp/src/transformation/projection_cost.cpp)
distinguish the packed activation from the frozen weight snapshot. When a
tile reads that activation, it becomes private to the composed schedule.
Charge the activation once and keep the snapshot resident. For separate
projections, each activation instead dies at its own last use. The
[composition model](../cpp/src/transformation/graph_fusion_composition.cpp)
therefore evaluates a schedule rather than adding the peaks of two plans.
The same principle applies to product reassociation: compare all orders
through the final activation, so the unfused product remains a temporary.
This live-range distinction also underlies the [XLA heap simulator](https://github.com/openxla/xla/blob/main/xla/service/heap_simulator/heap_simulator.h)
and [OLLA](https://static.bsteiner.info/papers/olla.pdf). Here the estimate
is for the proposed schedule, independent of allocator fragmentation.

The [native examples](../cpp/tests/transformation/graph_fusion_composition.cpp)
run without a device. For eight FP32 rows, two 16 → 32 projections (one
biased), a SiLU gate and a 32 → 16 output, the reference needs 3,072
temporary bytes. A tile consuming separate projections needs 2,048.
Packing removes a launch, but adds a 4,352-byte snapshot. When one
definition serves different row counts, [call-edge bindings](../cpp/src/transformation/bound_types.hpp) supply
the dimensions of the same operations. Work is averaged over calls,
temporary storage uses the high-water mark, and snapshots are counted
per distinct receiver. A frozen output matrix can also be prepared as
contiguous `[K,N]` instead of reading `[N,K]` with a transposed map.
For K=32 and N=16 this costs 2,048 additional FP32 bytes per receiver,
with one initial read and write. The activation, input projections and
matrix still contribute the same useful work. This memory cost is added
to the entire schedule, including its workspace peak, even if the
prepared matrix is only consumed in its last launch. Regular launch
counts exclude preparation, whose cost is amortized across visits.
If only the row count is symbolic, the weight shapes can still determine
the exact snapshot size; execution time and the activation peak remain open.

Run `ctest --test-dir build/dev -R graph_fusion_composition`
after building the native test. The [export example](../tests/source/test_projection_prices.py)
also compares detached and source-backed plans, then checks the actual
launcher path for all three calls. Correct fallback values alone can
conceal a mismatched producer layout.

Select `--objective memory` to minimize temporary peak, or
`--memory-budget 512KiB` to bound it while optimizing latency. For the FP32
example M=256, K=1024, N=64, the explicit prefix peaks are 2 MiB, 1 MiB,
1 MiB and zero respectively. A measured 25 µs one-kernel candidate can
therefore be preferable to a measured 14 µs library plan under a 512 KiB
cap. The [source regression](../tests/source/test_graph_fusion.py) supplies
paired timings to exercise both choices and executes published multi-output
and reassociated kernels with the Triton interpreter.

## Evidence behind the choices

The FP32 [hardware study](../benchmarks/community/hardware.py) at 14:33 UTC
on the 46-SM RTX 3070 Ti Laptop used PyTorch 2.11.0+cu128, Triton 3.6.0,
Python 3.13.15, TF32 disabled, CUDA graph replay, eight calls per graph,
72 paired calibration rounds, and inspected the captured kernels.
Median µs/call:

| Cut | Original | Fused prefix + framework | Materialized, all generated | Recomputed |
|---|---:|---:|---:|---:|
| Branch above, 256×1024 | 23.11 | 16.57 | 14.58 | 7.37 |
| Matrix, 256×1024×64 | 21.30 | 13.72 | 20.86 | 25.57 |
| Matrix, 4096×4096×64 | 1094.34 | 770.30 | 843.07 | 498.30 |

The branch traded six launches for two. The small matrix traded four
launches for one but lost to a library product. This case motivated
explicit library competition and pricing the emitted grid. Held-out
medians on that matrix were 13.77 µs with the library product versus
25.51 µs with tile recomputation; the latter saved 1 MiB. On the larger
matrix recomputation instead won both metrics: 1098.56 → 503.36 µs in
held-out replay, and 128 MiB → 1 MiB in peak incremental allocator
storage including the output. The 1 MiB result remained live. Allocator
high water minus retained outputs can differ from simulated temporary
peak if an output is allocated after the peak, or the library picks a
different workspace. Run
`python -m benchmarks.community.hardware` to produce the plans, emitted
sources, kernel inventories, paired calibration and held-out comparisons;
allocator sampling is separate from replay timing.

### Does the published kernel beat its library equivalent?

On 2026-12-26 we published 27 inference regions offline, then loaded their
actual Python exports on the RTX 3070 Ti Laptop (SM86, PyTorch 2.11.0+cu128,
Triton 3.6.0, Python 3.13.15). Two integration builds from the same
`16073e8` base are identified by native-extension SHA-256 prefixes: rel3a
`2d498e4e1c2f` and rel5 `fe75fa622d1d`. The table shows median device
µs per invocation. The earlier Triton column is historical context from
a separate run; all other columns share the rel5 measurement rounds.
Shapes are M×N×K; the gated network projects N→K→N.

| Region | Earlier Triton | Triton | Auto | Matched library | Inductor |
|---|---:|---:|---:|---:|---:|
| FP32 biased tanh-GELU 512×512×128 | 42.93 | 29.92 | 19.97 | 19.97 | 20.55 |
| FP16 biased tanh-GELU 512×512×128 | 8.04 | 6.08 | 6.08 | 8.34 | 8.72 |
| FP32 biased erf-GELU 512×512×128 | 55.50 | 27.82 | 12.89 | 23.43 | 20.33 |
| FP32 matmul + ReLU 2708×16×2708 | 155.74 | 87.45 | 87.45 | 94.14 | 94.94 |
| FP16 matmul + ReLU 2708×16×2708 | 44.65 | 43.96 | 43.96 | 41.38 | 43.78 |
| FP32 gated network 128×64×172 | 28.38 | 14.46 | 11.26 | 15.55 | 17.96 |
| FP32 biased tanh-GELU 4096×4096×768 | 8676.35 | 5313.65 | 3244.90 | 3240.46 | 3266.34 |
| FP16 biased tanh-GELU 4096×4096×768 | 937.60 | 788.33 | 788.33 | 1026.21 | 1016.72 |

The first row illustrates two independent decisions. With the original
transposed weight, changing the 64³ tile to 32×64×16 reduced registers
per thread from 255 to 128, shared memory from 64 to 12 KiB, and the
per-thread stack from 104 bytes to zero. The library still won, and auto
called it. On the third row the library tanh approximation would change
the expression. Auto instead reused a contiguous [K,N] weight snapshot
and ran an erf epilogue with a 32×64×32 tile. In the large FP32 case,
even a spill-free 64×64×16 kernel took 1.64× the time of the library.
Across all 30 Triton binary observations in rel5 (27 distinct images),
`cuobjdump` found zero local-load/store instructions. Register spills
explain one bottleneck; layout and work distribution still matter.

The library comparison uses ATen's `_addmm_activation` for biased FP32
tanh-GELU or ReLU with a persistent zero bias, packed input projections
and stock operators for gating, and ordinary eager expressions elsewhere.
For FP16/BF16 GELU the eager expression rounds the projection before the
activation. The fused library call can change that rounding point; its
separate timings are diagnostic. The gated rows include every projection.
Weights and prepared snapshots are warm. Each arm uses the same inputs
and state, with TF32 and reduced-precision reductions disabled.

CUPTI identified eight library-only auto routes, 16 single generated
kernels, and three mixed schedules. Of the 16, 15 beat the matching
library (geometric mean of per-case median paired speedups: 1.858×) and
nine beat static full-graph `torch.compile` with Inductor (1.142×).
Requesting Triton explicitly produced 23 single kernels: 15 beat the
library (1.345×), nine beat Inductor (0.953×). Identical exports ran
once and retained their aliases. Plain softmax was the original PyTorch
operation in both modes. These are diagnostic regions, not a model or
traffic-weighted service measurement.

Reproduce with a fresh export and trial name from the repository root:

```sh
CUDA_VISIBLE_DEVICES="" python -m benchmarks.community.provider_exports current
OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_FX_GRAPH_CACHE=0 \
  python -m benchmarks.community.provider_regions trial --versions current --rounds 16
```

[Export](../benchmarks/community/provider_exports.py) writes sources,
hashes and selections under `build/provider-regions`. [Measurement](../benchmarks/community/provider_regions.py)
alternates two resident input addresses, rotates the arm order in complete
blocks and times an external CUDA graph of 2–32 calls using events. It
also records warm direct API time by synchronizing at batch boundaries.
For the first row the latter was 33.64 µs for auto, 29.55 µs for the
raw library call and 39.90 µs for eager. The two clocks answer different
questions. See `trial.json` for samples, observed launches, aliases, output
errors and loaded binaries. To compare builds, export each under its own
name and pass both to `--versions`; use `--tails` at export for the separate
irregular/compact suite.

### Eager launcher calibration

On the same machine (2026-12-23), the original explicit Triton export
was slower in eager mode even where replay was faster. Stories' original
four rotary sites reported `reference:layout` on every call. In a separate
calibration, the median host cost of the old one-input domain check was
4.10 µs versus 0.19 µs for just the native tensor check. The latter is
only one part of warm dispatch. For CUDA, a warmed FP32
`relu(x + b)` launcher on [32,512]+[512] measured 25.28 → 13.22 µs
(seven interleaved batches × 1,000 calls after 100 warm calls, synchronized
at batch boundaries, including output allocation and stream selection).

Whole-model eager medians below are **paired speedups over each upstream
model**. The calibration used 36 randomized rounds per Triton workload
and 24 for CUDA, five forwards per arm per round with synchronization at
each boundary. The single-output arm uses
`{"choices":{"gpu_rotary":"original"}}` with the warm launcher; the
Triton arm supports strided single-output kernels, while the CUDA arm
uses the original expressions for those views.

| Model / backend | Prior explicit export | Torch deployment | Single-output | Paired outputs |
|---|---:|---:|---:|---:|
| Stories T128 / Triton | 0.858× | 1.200× | 1.390× | 1.434× |
| Stories T512 / Triton | 0.826× | 1.204× | 1.267× | 1.352× |
| Stories T128 / CUDA | 1.060× | 1.265× | 1.069× | 1.362× |
| MobileNetV3 B1 / Triton | 0.952× | 1.566× | 1.317× | — |

MobileNetV3 still prefers the framework's named activations for eager
execution. Reproduce current-vs-upstream timing and kernel inventories via
the [community setup](../benchmarks/community/README.md), then run
`python -m benchmarks.community.deploy --models stories v3 --backend triton --inventory --pairs 80`
or switch to `--backend cuda`. The two-output device probe additionally
checked both backends × FP32/FP16/BF16 × four packed layouts, including
non-default streams, new input addresses and graph replay. The driver
reported one kernel per pair in all 24 cases and both outputs matched the
original tensor formula element-for-element.

The search is intentionally over concrete executable cuts. [Welder](https://www.usenix.org/conference/osdi23/presentation/shi)
and [Mirage](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi)
motivate examining where a value lives across graph and tile boundaries.
[FlashAttention](https://arxiv.org/abs/2205.14135) illustrates why additional
arithmetic can buy lower external I/O. [OpenXLA's GPU architecture](https://openxla.org/xla/gpu_architecture)
and the upstream [Triton softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
and [matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
tutorials illustrate the physical distinction between row-local, tile-local
and externally materialized results. Here recomputation occurs inside a
single forward pass; [PyTorch activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
addresses the related problem of retaining values across the forward/backward boundary.
