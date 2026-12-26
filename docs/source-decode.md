# Choose what survives one generation request

A next-token decoder has two reuse opportunities. Within one forward,
[final-row demand](row-demand.md) can narrow the last query. Across calls,
an unchanged causal prefix can keep its keys and values. These are separate
choices: a large cache can cost more memory than replaying the prefix, and
a short request may end before a captured graph pays for itself.

## Use the author's generation method

Start with the model's **forward entry** and input shape. The
[static source compiler](source-deployment.md) finds a caller in the same
class that grows the token tensor. For the
[pinned Stories260K checkout](../benchmarks/community/README.md):

```sh
src=build/community/assets/nlp
proofline source optimize "$src" --entry Transformer --frozen \
  --semantics numerical \
  --input tokens=1,448:int64 --bind params.dim=64 --bind params.n_layers=5 \
  --bind params.n_heads=8 --bind params.n_kv_heads=4 --bind params.hidden_dim=172 \
  --bind params.vocab_size=512 --bind params.multiple_of=4 --bind params.max_seq_len=512 \
  --emit-source build/decoder --emit-patch build/decoder.patch -o build/decoder.json
git apply --check --directory="$src" build/decoder.patch
```

Load the original checkpoint in the published project, call `eval()`, and
use the usual `model.generate(idx, max_new_tokens=16, ...)`. The request
owns sampling, token growth and cropping. The model keeps its ordinary
`forward`, state dictionary and training API. For Python use
`compile_files(..., stage="optimize", inference=True, semantics="numerical")`.
Frozen inference additionally allows [projection snapshots](source-weights.md).

**The generation call supplies the length by default.** With inference or
frozen weights and algebraic or numerical semantics, an eligible loop gets
a request-local implementation even when the source query has neither a
device profile nor a token count. Exact semantics keeps the author's
generation order. An explicit `--decode-steps N` prices a concrete workload
and implies inference. `--decode-steps 1` requests prefill only. The query
never substitutes a fixed loop count for the actual generation argument.
When the count remains symbolic, request storage and latency are reported
as unknown rather than priced as a fictitious one-token request.

## What belongs to the compiler, the request and the service?

For prefix `p` and appended token `x`, ask which values of `forward(p)`
remain valid in `forward(p ++ [x])`. The answer follows from the model's
data dependencies. By contrast, the next prompt, arrival order, cancellation
and available device pages are facts about **live requests**. That is the
boundary between an incremental program and an online scheduler.

| Owner | Decision or state | Lifetime |
|---|---|---|
| C++ optimizer | Recognize the loop and the stable prefix. Choose replay or retention, group layout, attention and launch strategy. | Compilation of an implementation |
| Model | Original parameters and optional derived projections | A compatible weight revision |
| Exported `generate` | Actual K/V tensors, slot, position, valid extent and optional one-token graph | One invocation, through its last compatible prefix |
| CUDA allocator | Reusable storage for captures on a thread and device | May span serial requests; overlapping requests lease separate arenas |
| Serving system | Admission, cancellation, continuous batching, page allocation and inter-request prefix sharing | Live set of requests on the service |

This exporter implements the single-invocation contract. Two calls with
identical prefixes still have independent semantic state. Sharing an
allocator arena transfers **capacity**, not the previous prompt. For a
service with a scheduler, a suitable boundary is an explicit cache handle,
positions, extents and an attention operation whose storage is supplied
by that scheduler. [MLC's generic cache primitive](https://github.com/mlc-ai/mlc-llm/blob/main/python/mlc_llm/nn/kv_cache.py)
illustrates compiler lowering of such an interface; [PagedAttention](https://arxiv.org/abs/2309.06180)
addresses the online memory sharing and fragmentation problem. The
[100-request experiment](decode-benchmark.md#across-requests-who-owns-the-allocator-pool)
separates active K/V from graph-pool reservation.

## Read the decision

Inspect `optimization.decode_choices` for the request plans and
`deployment.decisions` for `rule: decode_cache` in a published program. One decision
covers the entire source edit, including methods in other files.

| Implementation | State | Execution |
|---|---|---|
| `original` | No attention history | Repeat the optimized full-prefix forward. This also preserves the original sliding-window behavior. |
| `compact_kv` | Per-layer keys and values, allocated once in prefill | Compute one new token against views of the populated prefix. |
| `graph_kv` | Compact history, cursor, valid-length information and a CUDA graph within the request | Capture the one-token computation on NVIDIA and replay it, leaving the user's sampling outside capture. |

The default CUDA-capable export chooses `graph_kv` for repeated increments.
The [request boundary](../cpp/src/transformation/decode_graph.cpp) selects
the path once, using the number of increments that fit **before** the
context shifts. With enough room, a single prediction uses just the
prompt, two or three use compact K/V, and four or more on NVIDIA CUDA
can amortize one warm-up and at least two replays. CPU execution uses
compact prefix views. The graph records the decoder, while sampling and
the Python loop stay outside. A request supplying its own K/V state
goes directly to the decoder rather than nesting a forward graph.

Use `--no-cuda-graphs` (`cuda_graphs=False`) to leave the compact and
recompute alternatives available without native replay. An explicit
non-NVIDIA target or the Inductor backend likewise leaves graph capture
to the downstream executor. Use `profile.choices.decode_cache` to request
an available alternative by name. The [request benchmark](decode-benchmark.md)
measures the host work, device work and warmed allocation of all these
programs, then republishes the winners from the original sources.

## Where the transformation applies

A [request plan](../cpp/include/proofline/transformation/decode.hpp) binds
local SSA values to their owning functions. Generation, the decoder,
the repeated block, and attention each retain one definition. The plan
identifies the loop and the caller's iteration space, the prediction call,
query/key/value input edges, position producers and the eligible schedules.
Each edge distinguishes the raw tensor, the consuming operation and operand,
and the original projection that provides the head geometry. The
`gathers` pairs record literal-list reads and the optional axis of a
private single-row view. The binder shares index placement with ordinary
forward replay; an observable gather retains its advanced-index layout.

The [loop analysis](../cpp/src/transformation/decode_loop.cpp) follows
the loop-carried token value through an optional context crop to the decoder,
then follows the sampled result into an append along the token dimension.
Nested branches belong to the loop through their IR block ancestry.
A prepended token or an overwrite of the carried prefix changes the
problem. Only the final score row may be required: that selection can
take place in the decoder or at its caller.

The [prefix analysis](../cpp/src/transformation/decode_prefix.cpp) follows
token and coordinate rows through joins, feature-local maps, and a block
or homogeneous module iteration. The cursor gives absolute coordinates
to both a growing range used for learned embeddings and positional table
slices. A prefix-dependent reindexing such as a reversed range changes
old labels. The attention path splits projected heads, may rotate the
query and key as a [pair](../cpp/src/transformation/rotary_pattern.cpp),
optionally replicates compact heads, and invokes causal PyTorch
scaled dot-product attention without an external mask or evaluation-time
dropout. Feature-local normalization, residual adds and feed-forward
networks use the same row transfer rules as last-query narrowing.
A cumulative sum, a reduction across tokens or a bidirectional attention
requires a different state. Such reads keep the original generation path.

The [source projection](../cpp/src/transformation/decode.cpp) consumes
that plan. It binds a request to the actual iteration space, evaluating
the range once, and inserts each history update on its **use** before head
expansion or layout conversion. A named temporary, a chain of views and
an inline operand retain the same order of evaluation, including calls
that supply the value before the key by keyword. A shifted window discards
both histories. In contrast, a true rolling attention window would require
the model to give unchanged rows the same positions and attention context.

The [source-free replay test](../tests/source/test_decode_semantic.py)
reopens just the semantic image after removing the file and every term
location. It obtains the same request plan, including nested feed-forward
projection costs, on a host with no accelerator requirements. A CPU
workload can use compact K/V directly. A portable target offers both
compact and graph schedules, even with no latency profile. Only the
selected execution path touches the target device.

The reason a cache suffices is inductive. An earlier position's embedding
and absolute rotary position stay fixed. If earlier hidden rows are
unchanged at one layer, so are their pointwise projections. Causality
keeps those queries independent of appended keys. The residual and
row-local feed-forward map therefore preserve the prefix at the next
layer. At a context shift, both positions and attention histories can
change. The [runtime](../cpp/src/transformation/decode_runtime.hpp)
releases the old state and resumes the author's full-window computation.

```text
prompt (T rows)       embedding → block 0 → ... → block L-1 → final score
                                    ↓                 ↓
request-owned cache       rotated K, V[0:T]    rotated K, V[0:T]
                                    ↓                 ↓
new token (one row)   embedding → append at T → ... → append at T → next score
                                    ↓                 ↓
                             attend [0:T+1]     attend [0:T+1]
```

Slots follow execution order, **not module identity**. Two stack positions
can share one module and still keep different histories. A private optional
argument carries the request down the original calls; there is one IR
definition per function. A nested call to `generate` receives its own
state. Calls with gradients enabled or in training use the original path.
An installed module hook can observe earlier rows; the request checks
this at entry so the hook receives each entire prefix.
The [deployment tests](../tests/source/test_decode_generation.py) exercise
ties, nested requests, cross-file IR replay, weight reload, sampling, gradient
parity and the transition at a sliding-window boundary.

The compact cache exposes two attention phases. Prefill uses the causal
triangle. A subsequent one-row query at absolute position `t` can see
all `t + 1` populated keys, so that slice uses `is_causal=False`. The
generated phase branch returns literal booleans. Passing the comparison
`position == 0` directly to SDPA instead can leak a symbolic boolean
when Dynamo generalizes a growing integer cursor. This distinction
affects graph capture, not the contents or indexing of K/V. See the
[paired recompile](compare-decode.md#keeping-the-causal-phase-concrete).

## Prices and execution

Let a batch have `B` rows, prompt length `T`, output count `N`, window
`W`, `L` layers, `G` physical key/value groups, head dimensions `Dk,Dv`
and `s` bytes per element. The last generated token is sampled, not
consumed. On the append-only portion of the request:

```text
C = min(W, T + N - 1)
KV bytes = B × L × G × C × (Dk + Dv) × s
```

For Stories260K (T=448, N=16, B=1, L=5, G=4, Dk=Dv=8, FP32) this is
**592,640 bytes**. Replicating the stored heads to all eight query heads
would double it. The [price model](../cpp/src/transformation/decode_cost.cpp)
charges the cache to `retained_bytes` over the request, in addition to
snapshots owned by the model. It includes a local workspace high-water
mark in `peak_bytes`. It counts matched linear projections, attention,
head expansion and cache writes. The full request also includes sampling,
output processing, unmodeled activations, backend workspaces and allocator
rounding. Use [whole-program measurements](source-deployment.md#choose-using-a-whole-program-measurement)
to optimize that total rather than equating it with a regional budget.

The native `Plan::retained_state()` separates the owners in the winning
program. Inspect `deployment.memory.model_retained_bytes` for derived
weights and `request_retained_bytes` for history plus retained graph
metadata. A symbolic amount is `null`; a known empty cache is zero.
For a priced request these sum to `retained_bytes`. Each selected
stateful site identifies its `state_owner` in `deployment.decisions`.

For example, the B1 T448 +32 FP32 graph program has **604,160 B** of
derived weights and **615,056 B** of request state. The latter is
613,120 B of K/V (479 positions), 1,920 B of padded mask, and 16 B of
token and cursor storage. A second simultaneous invocation of the same
model brings another history; the model's prepared projections can
serve both. Device allocation rounding, overlapping workspaces, resident
weights and the allocator's reserved segments are separate capacity
questions. A batched invocation can also have different shared metadata
from an equal number of individual invocations.

A growing eager cache and a captured graph have different launch costs.
`launch_us` prices device launches; `host_launch_us` is the effective CPU
time per modeled submission. The model takes the larger of overlapped
host and GPU costs per step. `graph_capture_us` is paid once per request.
Device-only prices still expose the graph's work, storage and device time.
When replay is a candidate, comparing only device times would charge its
extra bookkeeping while assigning zero value to avoided host launches.
The default therefore ranks by coverage (reuse plus replay, then reuse)
and leaves `score_us` unset for the family until host and capture prices
or paired measurements are available. Calibrated prices can select the
original or compact path. Memory objectives and budgets use the same
storage quotes as before. A short prompt can favor caching even for
memory when the uncached alternative grows large temporaries. Conversely,
a long prompt can already set the peak at prefill, making any additional
cache expensive. Compare both for the actual batch and output length.

Adding `--decode-steps 16 --profile benchmarks/community/rtx3070ti-laptop.json`
to the command above gives a fixed-length, device-only example. The
**device estimates** (`cost.us`, distinct from end-to-end wall time) are:

| Temporal choice | Work (FLOPs) | Traffic (B) | Retained (B) | Peak (B) | Device µs |
|---|---:|---:|---:|---:|---:|
| Prefix recomputation | 5,831,095,680 | 268,122,240 | 0 | 955,632 | 1,790.32 |
| Compact K/V | 373,066,880 | 75,439,120 | 592,640 | 1,517,312 | 1,152.90 |
| Graph with grouped heads | 373,504,280 | 48,010,728 | 594,512 | 1,519,184 | 1,565.55 |

The latency default favors graph replay. Adding `--objective memory` favors
prefix recomputation for the same shape. A graph may execute more device kernels
while submitting far fewer operations from Python. Before deploying to a
latency-sensitive service, compare against the **optimized prefix** rather
than just the upstream model. Use paired requests, include graph setup and
sampling, and measure allocation peaks above the same loaded-weight baseline.
The [calibration driver](../benchmarks/community/decode.py) emits the
individual programs and applies this comparison on new prompts.

The [source projection](../cpp/src/transformation/decode.cpp) stores K
after positional encoding and V before head replication. It clears the
SDPA causal flag for a one-token suffix. PyTorch's
[upper-left causal convention](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html)
would otherwise expose only key zero. A fixed-size graph instead uses
a device-side validity boundary. Under numerical semantics, adjacent
query heads sharing a key/value group can become matrix rows over that
group, avoiding the explicit expansion. The
[CUDA runner](../cpp/src/transformation/decode_graph.cpp) keeps the first
incremental step as real warm-up. It uses a side stream, an in-request
capture and a fresh result for the sampling caller. Ineligible capture
conditions use the ordinary eager cache.

On eligible FP16/BF16 CUDA targets the generated runner can pass the actual
device-side key lengths to [PyTorch's variable-length FlashAttention path](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/transformers/cuda/attention.cu#L1147-L1160).
The key/value addresses stay fixed. Two int32 offset arrays and one int32
length per batch row expose the populated prefix. Other kernel layouts use
the padded additive mask. The [graph tests](../tests/source/test_decode_graph.py)
compare grouped attention to expanded heads and exercise stream ownership,
replay, cursor advancement, weight reload and context shifts.

Related designs: [grouped-query attention](https://arxiv.org/abs/2305.13245),
[Hugging Face cache layouts](https://huggingface.co/docs/transformers/main/en/cache_explanation#cache-storage-implementation),
[llama2.c's explicit per-layer cache](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c)
and [PyTorch CUDA graph constraints](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs).
The decisions above were reproduced 2026-12-24 UTC on the working tree
based on `feecac7`, CPython 3.13 and the RTX 3070 Ti Laptop profile.
Source and saved-IR publication produced identical patches for the dynamic
request, fixed-length latency and fixed-length memory configurations.

On 2026-12-25 the shared-plan compiler based on `16073e8` reproduced the
table above from the same five-layer model and profile with CPython 3.13
in isolated mode (`-I -S`), site packages disabled, no visible CUDA
devices, and neither PyTorch nor Triton installed on the compiler path.
Direct and saved-IR requests agreed. The native contact point is
`deploy::plan_workload(analysis).decode`; the source backend consumes
that result without repeating discovery. The execution tests used PyTorch
2.11 on CPU and CUDA on an RTX 3070 Ti Laptop, including nested generation,
nondefault streams and overlapping cache owners.
