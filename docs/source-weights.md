# Frozen weights in source deployment

The [source compiler](source-ir.md) derives tensor recipes in C++ from
linked value and state identities. It can publish the application before
the checkpoint exists. For a project containing a
`Stack` such as the [projection example](../tests/source/test_deploy_weights.py):

```sh
proofline source optimize ./project --entry Stack --input x=2,50,12 \
  --semantics algebraic --frozen --backend torch --objective memory \
  --emit-source ./build/optimized --emit-patch ./build/optimized.patch
```

`--frozen` opts into stable weights between loads and implies inference.
`--semantics algebraic` permits floating-point rounding changes. In the
published project, construct the original class and load the original
state dictionary with `strict=True`. The first call under `eval()` and
`torch.inference_mode()` or `torch.no_grad()` prepares the chosen weights.
The [snapshot code](../cpp/src/transformation/weights.cpp) belongs to the
generated project; running it requires neither Proofline nor FX.

## From a graph to a deployment

[Planning](../cpp/src/transformation/frozen.cpp) consumes the same computation
for Python, Model Spec, Runtime Trace and a saved graph. In particular,
[projection semantics](../cpp/src/semantics/projection.cpp) identify an
activation, a matrix, its orientation and an optional bias. A module call,
a keyword-bound functional call and a unit-scaled `addmm` can therefore
share a plan even when one weight is stored transposed. Each plan owns its
recipe and refers to values by local IDs. The source tree, model instance
and accelerator are outside this interface.

At the optimize stage, `optimization.weight_choices` lists the alternatives
before deployment selection: root and covered operations, input IDs, state
slots, channel counts, and original and transformed costs when known. A
[round-trip example](../tests/source/test_frozen_plans.py) removes the source
and compares two projections across the four front ends. Both outputs escape,
so each requires independent storage. Returning their concatenation instead
lets one matrix product supply the entire result.

For Python publication, the emitter binds the selected graph region to the
author's expressions and statements. It preserves activation evaluation and
the order of original calls on a multiversion miss. Edits use source locations;
locations decide *where* to publish, while graph operands, uses and effects
decide *which* transformation applies.

## What executes per call?

| Source expression | Derived once | Activation path |
|---|---|---|
| [Residual adapter or affine chain](../cpp/src/transformation/frozen_merge.cpp) | For `base(x) + s * up(down(x))`, form `W_base + s W_up W_down` and compose the biases. | One linear operation. Transposition and scaling belong to the recipe when the algebra permits. |
| [Q/K/V or gated projections](../cpp/src/transformation/frozen_pack.cpp) | Concatenate output rows and, if any branch has a bias, a complete bias vector. | One wider linear operation. A matching last-axis concatenation consumes its result directly. Internal read-only consumers can use views; returned aliases, incompatible views and mutation boundaries get independent contiguous storage. |
| [Convolution or linear plus BatchNorm](../cpp/src/transformation/frozen_fold.cpp) | With running statistics, multiply output channels by `gamma / sqrt(var + eps)` and transform the bias. Transposed convolutions partition the filter by group first. | Apply the folded filter. Batch statistics still require a reduction, including evaluation with `track_running_stats=False`. |
| [Stationary right operand](../cpp/src/transformation/dispatch_codegen.cpp) | Copy the transposed filter into the contiguous orientation selected by the device schedule. | The launch reads the prepared matrix. A multiversion miss runs the original path before touching the snapshot. |

Original parameters and buffers remain the checkpoint authority. A reload
clears the owning module's derived state. Derivation runs outside autocast;
the activation operation inherits the caller's precision policy. With
[TF32](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#tensorfloat-32-tf32-on-nvidia-ampere-and-later-devices)
a folded filter is rounded *after* scaling rather than rounding the original
filter and scaling the activation. Compare outputs at the deployment precision.
Exact semantics retain the original arithmetic.

### Choosing the entry contract

* **`--dispatch static --frozen`** targets a fixed inference deployment. Move
  the model to its serving device and dtype before first use. Keep the module
  topology, configuration, weights and input contract stable between loads.
  The first call prepares the receiver's weights; warm calls use them directly.
  Loading a new checkpoint through `load_state_dict` starts a new lifetime.
  The published forward contains only the selected computation: for example,
  a merged adapter calls `functional.linear` instead of retaining both the
  adapter branches and a runtime eligibility test.
* **`--dispatch multiversion`** (default) **and `--dispatch adaptive`**
  select the weight path once per region. A joint projection/kernel region
  owns that choice at its outer entry. Training, enabled gradients and module
  forward hooks use the author's original operations. Eager calls compare
  tensor identity, available version counters, configuration, dtype and device
  before reuse. Compiled calls rely on the stable-weight contract. Use a
  checkpoint reload for compiled weights or tensors without version counters.

In all modes C++ selects output layout, transpose orientation, escaping
slices and BatchNorm application from the graph. A joined projection emits
neither split widths nor materialization code; a grouped transposed convolution
emits the appropriate dimensionality instead of a table of convolution types.
The [source deployment tests](../tests/source/test_deploy_weights.py) exercise
these choices and checkpoint replacement on CPython 3.13 and PyTorch 2.11
(CPU, 2026-12-24).

### Cold CUDA compilation and cache ownership

`torch.compile(model, mode="reduce-overhead", fullgraph=True)` can be the
first call after a checkpoint load. A [CUDA graph tree](https://github.com/pytorch/pytorch/blob/v2.11.0/docs/source/user_guide/torch_compiler/torch.compiler_cudagraph_trees.md)
can recycle the storage of a previous invocation's outputs. On PyTorch
versions with the [CUDA graph partition tag](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/tags.yaml),
the cold CUDA trace registers one process-wide copy operation lazily.
Inductor schedules the snapshot copy outside graph capture. The current
invocation uses the recipe result while the module retains the copy.
Subsequent invocations read the snapshot directly.

The distinction matters even with identical numerical values. If a shared
layer feeds the durable copy back into the cold graph, another partition may
return it as a pass-through output and put it back under graph-tree ownership.
During tracing the generated read redirects that use to the recipe result.
The [shared-projection regression](../tests/source/test_deploy_weights.py)
exercises a second call within one graph and repeated checkpoint loads under
Inductor (2026-12-24, PyTorch 2.11, CUDA). Ordinary eager calls and manual
CUDA graph recording after an eager warmup reuse the original prepared tensors.
On PyTorch releases predating the partition tag, prepare once in eager mode
after each load before enabling CUDA graph trees.

On PyTorch 2.2, Dynamo can trace a module's bound-method type, but cannot
inspect its instance dictionary or compare tensor identities. The generated
compiled path uses the frozen receiver contract until checkpoint reload;
eager calls retain the complete live-state checks. The fallback uses
[`torch._utils.is_compiling`](https://github.com/pytorch/pytorch/blob/v2.2.2/torch/_dynamo/variables/torch.py)
so importing a published model leaves Dynamo unloaded. Verified on CPython
3.11 and PyTorch 2.2.2 CPU with eager inference, full-graph tracing and strict
checkpoint reload (2026-12-24).

## Interpreting a decision

The machine model charges `setup_us` once per receiver and amortizes it
over the requested reuse. The per-call work and time are averages when a
single definition has several linked uses. Its persistent storage sums
across distinct receivers, including statically sized module lists. An
unresolved container extent is reported per slot. There is one function
definition throughout. A container invocation specializes its linked slot
facts with these edge bindings, including outputs of custom child modules.
Constructor slot order reflects list mutations up to the splat, and preserves
registration names in ordered dictionaries.

When physical rates are absent, [structural gain](../cpp/src/transformation/structural_gain.hpp)
compares the same units across standalone and joint alternatives: removed
launches, with memory traffic breaking close ties. Concatenation counts as a
launch on the original path; each independent clone counts on the packed
path. For three branches and three required clones, a wider product would
increase the launch count from three to four. A forced choice can still
exercise that layout or a profile can demonstrate a win on a target.

`cost.peak_bytes` estimates **additional steady-state** storage. It includes
`cost.retained_bytes` (new snapshots), overlapping temporary tensors and
matrix workspace. Existing model state, common inputs and outputs, allocator
reservations and transient setup allocations are outside this metric.
The effective `peak_bytes` can instead come from a supplied observation.
When both the original and the snapshot are unpriced, eliminating a launch
is evidence for the latency heuristic only. A memory-aware deployment keeps
the original rather than assuming the persistent matrix is free. The
alternative remains in the report for measured profiles or an explicit
choice.

For example, the test's bias-free `Reader` joins two equal-width projections.
The first reader (width 12) runs twice and the second (width 24) runs once.
FP32 snapshots occupy `4 * (12 * 24 + 24 * 48) = 5,760` bytes. The original
last-axis concatenation keeps up to `4 * rows * 48` bytes of branch results
live. The memory objective favors the original at 10 rows (1,920 bytes) and
packing at 100 rows (19,200 bytes before packing). Both forms perform the
same useful matrix arithmetic. See the [projection](../tests/source/test_deploy_weights.py),
[merge](../tests/source/test_deploy_merge.py) and [normalization](../tests/source/test_deploy_fold.py)
journeys for executable examples (2026-12-23, CPython 3.13, PyTorch 2.11 CPU).

The recipes build on [LoRA](https://arxiv.org/abs/2106.09685), PyTorch's
[packed projections](https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html)
and [Conv–BN folding](https://docs.pytorch.org/tutorials/intermediate/torch_compile_conv_bn_fuser.html).
The trade-off changes for dynamic multi-adapter serving: [S-LoRA](https://arxiv.org/abs/2311.03285)
keeps heterogeneous low-rank adapters separate to share a base efficiently.
Use the live path for that workload.
