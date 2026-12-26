# Row demand in an exported inference graph

The [source deployment planner](source-ir.md) works backwards from the
result a caller consumes. A live tensor need not have every row computed.
For example, the last output position of a causal decoder needs one query
at the last layer, but still depends on **every key and value** in that
layer, hence on the complete output of the preceding layer.

Use `proofline source optimize` with `--inference` (also implied by
`--frozen`) and `--semantics algebraic` or `numerical`. The latter choice
matters: reducing a leading dimension can select a different floating-point
implementation of a matrix product or an attention reduction. In the
deployment report, look for `row_demand` and the selected implementation:

| Alternative | Change |
|---|---|
| `original` | Preserve the complete producer and the author's indexing. |
| `slice_pushdown` | Move a row selection to the start of the row-local producer chain. |
| `attention_tail` | Propagate a suffix across the final block, narrowing attention and its downstream work together. |

## Trace a demand without a Python checkout

The [native plan](../cpp/include/proofline/transformation/demand.hpp) is a
value in `deploy::WorkloadPlans`. Inspect `optimization.row_choices` before
looking at the deployment. A demand names the requesting SSA value, the
requested domain and the earliest eligible producer. A stream names the
complete computation it covers and the alternative panel widths. A cost
comparison can use allocation counts and work even on an offline compile
host. A hardware profile adds timing; a source checkout adds placement.

The [use-edge walk](../cpp/src/transformation/demand_plan.cpp) follows the
data operand specified by the operator schema. It records branch predicates,
residual uses, head merges, callee transfers and final-iteration constraints
as semantic IDs. The [source projection](../cpp/src/transformation/demand.cpp)
binds those uses to the original Python expressions. For example, a stride
bound assigned after a projection can be consumed as an integer value at
the earlier call. An explicit numeric dimension on a feature reduction adds a rank
condition at the transport boundary; an end-relative dimension is independent
of leading batch axes. A shared reshape tuple is adjusted only at the merge
that requested fewer rows. This separates deciding which iteration space
is needed from rewriting the producing code, as in the
[MLIR Transform tutorial](https://arxiv.org/abs/2404.19350) and
[TilingInterface](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/TilingInterface.td).

## What makes a row local?

For a selection $S$ of rows and a producer $P$, the required identity is
$S(P(X)) = P(S(X))$, with the feature dimension retained. Linear projections,
feature-axis normalization, pointwise activations and their compositions
have this property. A softmax over the row axis does not. The
[row transfer functions](../cpp/src/transformation/demand_rows.cpp) also
recognize single-input helper graphs with a fork and join, such as a
two-branch gated feed-forward layer. The same join rule covers gates
written inline after attention. The [path analysis](../cpp/src/transformation/demand_plan.cpp)
tracks **uses** rather than just producers. A simultaneous full result stops
the rewrite at that edge; a mutually exclusive full-output branch can keep
the original computation.

Examples include `h[:, -1, :]`, `h[:, [-1], :]`, `h[..., -3:, :]`,
`h[:, 2:10:3, :]` and `h[:, -keep:, :]` for a formal count. Tensor methods
and functional calls such as `h.select(-2, -1)` and
`torch.narrow(h, -2, -3, 3)` share the transfer. A named Model Spec
`slice` and an observed `aten.slice.Tensor` carry the same bounds, including
the open-ended 64-bit stop. An explicitly exported full result remains a
second demand even in a graph without an explicit return instruction.
When a broadcast adds
a batch axis, the producer still selects its own penultimate dimension.
An interior slice records the producer's decision once, even if a source
name is rebound below it; a suffix can be reapplied to its own result.
A dynamic count of zero requests the complete range. A negative count
denotes a positive **start**, so it retains the original indexing. For a
private single-row gather feeding a projection, a select and unsqueeze keep
rank without constructing a host index during CUDA graph capture.

## The attention boundary

After tracing the row-local graph to a self-attention call, a single group
of source edits carries the requested row count through a private, optional
keyword on the existing definitions. Zero is the ordinary full-output path.
In an iteration over a homogeneous module list, the **iteration index**
selects the final call, even if several list entries refer to the same object.
Only the residual's short edge is sliced. Its input to the attention branch
stays complete. State dictionaries and the number of source definitions
remain unchanged.

The [SDPA transformation](../cpp/src/transformation/demand_attention.cpp)
selects Q **after** positional encoding. For an original query length $L$,
key length $S$, and $0 < r < L$ requested rows, retained row $i$ has absolute
index $L-r+i$. A causal mask permits column $j$ exactly when
$j \le L-r+i$. For one final row of a square input every key is visible.
Using `is_causal=True` directly on a new $1 \times S$ score matrix would
instead expose the first key only. See
[PyTorch's upper-left SDPA alignment](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html)
and [lower-right bias](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.bias.causal_lower_right.html);
lower-right alignment alone works for this suffix when $L=S$. An explicit
nonzero dropout probability keeps the original draw domain and crops the
result, preserving the random stream for later operations.

This design uses the producer-region reasoning of
[Halide's bounds inference, §5.2](https://people.csail.mit.edu/fredo/tmp/Halide-print.pdf#page=8)
and [MLIR's structured producer/consumer fusion](https://mlir.llvm.org/docs/Tutorials/transform/Ch0/).
The inferred demand is a property of the requesting edge, separate from
the identity of the callee.

## What a row-demand price covers

The [region model](../cpp/src/transformation/demand_cost.cpp) visits the
same operations as the edit. The three alternatives share a boundary:
if the final attention is eligible, the baseline includes that single
attention call and its consumers, `slice_pushdown` keeps the inner block
full and crops the outer chain, and `attention_tail` crops both. Earlier
blocks, Q/K/V projections and position encoding are common work outside
the region. The output head already consuming a slice is outside as well.

* [Linked call edges](../cpp/src/transformation/demand_types.hpp) supply
  widths, batch counts and sequence lengths without cloning a callee.
  `Sequential` prices each bound slot, including nested containers and
  their custom child invocations. Indexed and direct module calls share
  these same parameter bindings and intermediate widths.
  Multiple users of one definition contribute mean work and latency per
  call; the largest workspace controls the memory budget.
* `cost.bytes` is traffic. `peak_bytes` is the maximum sum of live local
  backing allocations and kernel workspace, excluding borrowed inputs and
  the logical result common to both programs. An input stays live while
  the consumer allocates its result. Named tensors can also stay live
  until rebinding or function return. In particular a returned basic
  slice can retain a much larger backing allocation than its logical size,
  while advanced indexing materializes a separate result. See
  [PyTorch tensor views](https://docs.pytorch.org/docs/2.11/tensor_view.html).
* GEMMs use the machine model; scalar kernels use operation and byte
  estimates. Without a throughput profile, work and bytes can still be
  priced. The emitted reason distinguishes linked extents from estimated
  layouts or opaque extents. A symbolic width or an unresolved subgraph
  keeps a structural alternative without claiming a zero-byte workspace.
  A measured latency or peak can override the corresponding estimate.
* The [attention price](../cpp/src/transformation/demand_attention_cost.cpp)
  uses a single-split [streaming attention model](https://arxiv.org/abs/2205.14135),
  with one fp32 log-sum-exp per output row instead of a persistent score
  matrix. Q and output traffic scale with retained rows; K and V are read
  at their own complete physical shapes, including for grouped queries.
  When more than one retained row needs a causal rectangle, the model
  charges mask construction and [PyTorch's boolean-to-additive conversion](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/attention.cpp).
  An explicit nonzero dropout keeps the complete attention result alive
  through the slice. Backend selection, layout materialization and split
  count can change actual device allocation; these are region estimates,
  not whole-model or allocator-reservation measurements.

## Evidence

On 2026-12-23, development tree based on `27d329c`, CPython 3.13, Linux
x86-64, PyTorch 2.11.0+cu128 on CPU, the native pass was exercised on the
[pinned Stories260K source and weights](../benchmarks/community/README.md).
With two sequences of 1, 7, 128 and 512 tokens, the five observed query
lengths in next-token evaluation were $[T,T,T,T,1]$, with full K/V lengths.
Training or supplying targets restored all five full query lengths. The
largest absolute next-token logit difference was below $5\times10^{-6}$.
The [published decoder](../tests/source/test_source_deployment.py),
[slice and branch](../tests/source/test_row_demand.py), and
[mask and random-stream](../tests/source/test_attention_demand.py) cases
exercise the emitted Python through actual model calls.

The [cost regressions](../tests/source/test_row_cost.py) use the same
environment. For a float32 `LayerNorm(4) → Linear(4,9) → GELU → Linear(9,4)`
chain with two sequences of 64 rows, GELU's input and output overlap:
the modeled temporary peak falls from 9,216 to 144 bytes when one row
per sequence is consumed. A 1 KiB budget selects the latter. The CPU
export verifies both numerical results and the returned view's actual
backing-storage reduction.

On Stories260K with the [community bindings](../benchmarks/community/deploy.py),
one 512-token sequence and float32, the last SDPA's modeled traffic falls
from 540,672 to 262,688 bytes; full K/V reads alone account for 262,144
bytes in both variants. The estimated temporary peak for the **whole
final demand region** falls from 1,318,912 to 2,576 bytes. The approximate
label reflects inferred rotary/head-replication geometry and the possible
copy after transposing heads. These values concern this local cut, not
the rest of the decoder.

## Stream all rows under a working-set limit

When every row contributes to the result, the same independence law
allows **changing when rows are materialized**. A [native row-stream
choice](../cpp/src/transformation/row_stream.cpp) computes one panel
through a full row-local graph, writes directly into its slice of the
final result and drops the panel. Keeping a list until a final `cat`
would simultaneously retain every panel and the new full-length result.
The exported path supports a partial last panel and leading batch axes.
An observed hook, a new rank, gradients or training use the original
whole-tensor call. The [live-storage test](../tests/source/test_row_stream.py)
tracks shared CPU storage through actual operations, including rebinding,
stacked blocks, dropout, noncontiguous input and a row-axis softmax.

Each linked invocation yields one [storage schedule](../cpp/src/transformation/demand_cost.hpp):
the SSA edges determine allocation order and last uses, while each map
records per-row work and traffic separately from shared operands. A GEMM
keeps its matrix dimensions. Searching panel widths reuses these lifetimes
and reprices the kernels for each width, including a partial last panel.
Repetition scales work, traffic, and launches; serial panels share workspace.

For a homogeneous decoder, an earlier full attention can already set
the minimum workspace. The [prefix analysis](../cpp/src/transformation/demand_attention_cost.cpp)
follows aliases back to the distinct Q/K/V backing stores of a repeated
attention call. The [portfolio](../cpp/src/transformation/deployment_portfolio.cpp)
charges this peak once, alongside the panel peak, using their **maximum**.
Narrowing the final query leaves earlier full queries intact. At equal
peak, the faster wider panel wins. Competing fusions and streamed
implementations of the same output producer replace one original
workspace even in a latency-only query.

### Measurements, 2026-12-23 UTC

RTX 3070 Ti Laptop, PyTorch 2.11.0+cu128, CPython 3.13, eager FP32 with
TF32 disabled. The [panel experiment](../benchmarks/community/panels.py)
uses the original models and weights. Each patch is applied to a fresh
copy and compared with the export. Wall time is the median complete
forward including synchronization. Peak is measured allocated memory
above the loaded model, including the result, separately from timing.

| Input | Rows | Modeled region | Observed peak | Wall ms |
|---|---:|---:|---:|---:|
| Eight-block MLP, 8192 rows | full | 72 MiB | 72 MiB | 9.056 |
| | 4096 | 36 MiB | 44 MiB | 9.832 |
| | 2048 | 18 MiB | 26 MiB | 10.555 |
| | 256 | 2.25 MiB | 10.25 MiB | 20.719 |
| Stories260K T512 | full, fused FFN | 688 KiB | 1,200 KiB | 3.242 |
| | 256 | 516 KiB | 1,028 KiB | 3.924 |
| | **128** | **384 KiB** | **896 KiB** | **5.257** |
| | 8 | 384 KiB | 896 KiB | 34.336 |
| | 1 | 384 KiB | 896 KiB | 243.669 |

The MLP's 8 MiB final result overlaps later panels. On Stories, the
memory objective picks 128 rows for T512 and 32 rows for T128. At T128
the observed peak also plateaus, at 224 KiB compared with 300 KiB for
the full-width fusion. Site measurements and an application-wide profile
can additionally price another device's operating point.

Using the [community fixture environment](../benchmarks/community/README.md):

```sh
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.panels --rounds 24
taskset -c 0,2,4,6 .venv/bin/python -m benchmarks.community.panels --prefill --rounds 15
```

See `build/community/panels/{summary.md,report.json}` and the corresponding
files in `prefill/` for the balanced order, samples, allocator observations,
compiler digest, patches and maximum errors. This is inference over a
prompt; [incremental decoding](source-decode.md) changes the workload again.
