# Choosing an implementation for a machine

The [source compiler](source-ir.md) records tensor definitions once. A
deployment query supplies a [target and objective](../cpp/include/proofline/transformation/machine_plan.hpp).
Choosing a different target, hint, or measurement changes the executable
plan, not function identity. Reassociation needs `algebraic` or `numerical`
semantics; the choice of machine does not grant that permission.

## Read a decision

```sh
proofline source optimize examples/source_ir --entry Projection \
  --input x=256,16:fp32 --semantics algebraic --backend torch --gpu h100 \
  --objective memory --memory-budget 64KiB -o build/projection-plan.json
```

In `optimization.functions[].decisions[]`, look up the product by
`site`. For example, `source_ir.model.Projection.forward:5` is the root
SSA value in the sample caller. An offer has a legal implementation,
its model `cost`, optional measurements, and a `pareto` flag. The
[selector](../cpp/src/transformation/machine_plan.cpp) distinguishes:

| Quantity | Unit | Interpretation |
|---|---|---|
| `work` | FLOPs | Useful arithmetic, including deliberate recomputation |
| `bytes` | bytes | Estimated main-memory traffic, summed across launches |
| `scratch` | bytes | Maximum per-block on-chip storage; limited by hardware |
| `peak_bytes` | bytes | Maximum simultaneous extra device storage, including persistent additions |
| `retained_bytes` | bytes | Persistent part of that peak, e.g. a prepared weight |
| `us` | µs | Predicted kernel execution and launches |
| `score_us` | µs | Comparable end-to-end proposal price; absent when timing is unknown |

The temporary account excludes shared inputs, pre-existing model parameters
and the common output. It includes a split reduction's device workspace even
when the partial sums stay hot in cache. It differs from both cumulative
traffic and the memory reserved by an allocator. For steady-state execution,
all newly prepared weights are simultaneously resident, whereas consecutive
private workspaces can reuse storage. `sequence` composes those independent
costs. The owning graph or chain planner adds any values live across steps.

The default criterion is latency. A paired reference/candidate observation
replaces model time for that comparison. Add `setup_us / max(1, reuse)`,
then charge `dispatch_us` on a replacement. A measured and a modeled time
never compete directly. A positive `minimum_gain` is a fractional margin
for modeled improvements over the original only. In the absence of timing
data, a memory-aware query breaks ties by work, then bytes and launches.
It does not invent a time unit for those costs.

The [source rewriter](../cpp/src/transformation/ssa_source.cpp) passes
the signed difference between the paired scores into deployment selection.
For a definition used on several edges, this difference is available only
when all contributing edges are priced. Edge times add, while their
temporary peaks combine by maximum. This lets a larger-FLOP implementation
win under a loose memory budget and avoids charging launch or dispatch
overhead twice.

* `objective="memory"` chooses the least peak, then the fastest plan at that peak.
* `memory_budget` alone chooses the fastest plan that fits. When no known plan
  fits, the selector reports the shortfall and picks the least peak.
* `pareto` indicates that no comparable legal alternative improves one metric
  without worsening the other. The flag is independent of budget feasibility.
* `profile.choices[site]` pins a legal alternative for a reproducible experiment.
  Remove the pin to select from the measurements.

For example, the following observation prefers keeping the original for
latency and the other tree for an 8 KiB budget:

```python
from proofline.source import compile_files

site = "source_ir.model.Projection.forward:5"
observations = {
    "measurements": {site: {"original": 10.0, "reassociate": 14.0}},
    "peak_measurements": {site: {"original": 327680, "reassociate": 8192}},
}
report = compile_files(
    "examples/source_ir", stage="optimize", entry="Projection",
    inputs={"x": [256, 16]}, backend="torch", semantics="algebraic",
    profile=observations, memory_budget="8KiB",
)
```

The observation maps accept shape-specific rows, such as
`source_ir.model.Projection.forward:5@256,16,256,16`. Uniform batched
products prefer `@B,M,K,N,P` over `@M,K,N,P`, then the generic site.
Shared right matrices instead use the flattened row count. The precedence
is per metric: time and peak are separate channels. A supplied
peak replaces the estimate for that implementation; the raw prediction
remains in `cost.peak_bytes`. The shape and model version used to collect
observations belong with the profile. A site is local to the compiled program.

## From a tree to a target price

The [interval solver](../cpp/src/transformation/compiler.cpp) uses the same
ordered operands, postorder result slots, and shape-price cache for arithmetic
and latency. It compares all cuts of every interval. The
[chain planner](../cpp/src/transformation/machine_chain.cpp) keeps the
original execution, the work optimum, and a distinct machine optimum
(`tiled`). With three factors there is always a second association, even
when the model and arithmetic agree with the source. Its stable profile
alias is `reassociate`. `tiled` here describes the pricing model: changing
the product tree still emits ordinary PyTorch contractions.

For `[B,T,F] @ [F,H] @ [H,R]`, the shared right-hand matrices allow the
first input to be priced as `[B*T,F]`. Uniform batched products retain a
separate batch count. With heterogeneous, broadcastable prefixes, the
number of matrices depends on the operand interval. The planner precomputes
that table and prices each split with the correct local multiplicity.

For a symbolic triple, [source selection](../cpp/src/transformation/ssa_source.cpp)
first looks at operand facts at each use, including local shape guards and
concrete shapes from direct callers. When all concrete calls agree, the
export contains just the chosen expression. A single shared definition
can also serve several prices:

| Dispatch | When the association remains shape dependent |
|---|---|
| `static` | Keep the original expression. |
| `multiversion` (default) | For divergent linked calls, look up all three operand shapes once at chain entry. Only shapes choosing the other tree occupy the constant table. Every miss runs the source tree. |
| `adaptive` | For open shape domains, emit the device model and cache the most recent 256 hardware decisions. Generic chains in one file share a single hardware query. |

With an unbound entry and `multiversion`, the [native planner](../cpp/src/transformation/machine_chain.cpp)
prices shape-specific profile rows before publication. The generated
predicate uses the same batch-specific precedence as a concrete query.
An explicit association or paired generic observations can supply a
shape-independent fallback. A GPU target with neither a known shape nor
such evidence keeps the original association; choose `adaptive` for online
machine modeling. Without a device model, the ordinary arithmetic
comparison fits directly at chain entry. The [export tests](../tests/source/test_machine.py)
exercise linked calls, unseen batch prefixes, and measured peak overrides.

The [GEMM model](../cpp/src/transformation/machine_gemm.cpp) specializes
Proofline's schedule catalog and occupancy rules once per chain. A candidate
tile pays for whole output blocks, whole waves of SMs, and padded K panels.
The L2 bound sees every requested panel; the HBM model credits reuse up to
the fast-memory I/O bound. A small grid can leave both the machine and
its memory pipeline underfilled. Splitting a long reduction buys more blocks
at the cost of partial-result storage, a reduction and another launch.
The library estimate takes the fastest legal schedule. An emitted custom
kernel is instead charged for its actual tile, warps, pipeline depth and
arithmetic path. Vendor kernel choice and allocator rounding remain empirical;
the model is a ranking estimate rather than a prediction of a specific
library implementation.

This distinction also matters for [graph fusion](graph-fusion.md).
Recomputing a cheap producer inside several consumers can eliminate a
temporary, downstream reads and a launch. Expensive producers or repeated
input panels can reverse the result. Counting arithmetic alone gives
neither behavior a useful price.

## Calibrated K-tier cost model and uncertainty gate

When `cost_model="ktier"` (CLI `--cost-model ktier`), or automatically
when a profile supplies `l2_calibration`, `memory_tiers`, `q_half_bytes`,
or a positive `uncertainty_z`, `machine::estimate`, `machine::gemm`,
`machine::tiled_gemm` and `graph_fusion` price each launch through the
shared [K-tier memory hierarchy](../cpp/include/proofline/resources/memory_tier.hpp)
and [Log-MAP calibrator](../cpp/include/proofline/calibration.hpp):

* **Multi-tier residency and active-domain bandwidth**: persistent cache
  tiers (GPU L2, CPU L1d/L2/L3 per CCX, Apple SLC) apply set-associative
  residency $h_\ell = (1 + (W / M_{\le \ell})^4)^{-1}$ in `warm` mode
  (set `profile["cache_regime"] = "cold"` for flushed single-shot queries),
  active-SM/core port scaling, optional Hockney cold saturation
  `q_half_bytes`, hit-weighted latency spans, and concurrent row-panel L2
  reuse for tiled prelude recomputation.
* **Smooth overlap and 5-DOF Log-MAP calibration**: each step composes
  tier transfers with $L_{p_m}$ ($p_m = 8$) and compute/memory/span with
  $L_{p_{cm}}$ ($p_{cm} = 2$), scaled by five regularized log-multipliers
  `theta = [log a_comp, log a_dram, log a_l2, log a_launch, log a_span]`
  fit via `KTierCalibrator` (or loaded directly from a profile JSON saved
  by `proofline calibrate --measure --hierarchy`). In eager mode,
  `triton_wrapper_us` (or `tau_triton_py` in hardware profile JSON)
  charges Python launcher overhead on emitted Triton kernels.
* **Tri-state Laplace uncertainty gate**: for modeled (`!paired`)
  comparisons when `uncertainty_z > 0` (default `1.0` whenever
  `l2_calibration` is provided), `machine::choose` computes the paired
  log-speedup uncertainty $\hat{\sigma}_\Delta$ from the Laplace
  covariance and Group-LOO residual variance, recording `action`
  (`accept`, `probe_recommended`, or `reject`), `paired_log_sigma`, and
  `effective_min_gain` on the decision and its alternatives. Marginal wins
  inside $\pm z \hat{\sigma}_\Delta$ retain the original until a paired
  hardware measurement resolves the tie; set `profile["uncertainty_z"] = 0`
  to disable gating.

## The peak/latency frontier

The [frontier solver](../cpp/src/transformation/machine_memory.cpp) considers
the execution order that a nested Python expression actually emits: evaluate
the left child, hold it while evaluating the right, allocate the product,
then release consumed intermediates. For interval `[i,j)` split at `k`, let
`L` and `R` be the child result sizes, `C` the output size, and `W` the
extra workspace at this multiplication. Leaves and the final output have
zero charged size. An implementation has

```text
peak  = max(left.peak, L + right.peak, L + R + C + W)
price = left.price + right.price + price(i,k,j)
```

For any parent budget, the left and right intervals independently choose
their fastest solutions under budgets `budget` and `budget - L`. Consequently
a split only needs to merge two sorted lists of breakpoints, rather than take
their Cartesian product. A dominated state can be dropped because an
interval's output size is invariant under reassociation. The arena records
child indices; only root candidates need executable slot vectors. Original
SSA operations are replayed in their own topological order, which can differ
when the user assigns a right-hand temporary first.

The resulting frontier is exact for this execution model and the supplied
per-multiplication prices. It covers parenthesizations, not alternate
allocator policies or all possible vendor kernels. An objective, budget,
or profile that refers to the frontier requests this extra search. Distinct
orders appear as `memory` and `frontier_N` (increasing modeled peak, indexed
from zero with the first named `memory`). A tree already present as
`original`, `work` or `tiled` keeps that name. After observations are applied,
the displayed frontier can differ from the predicted one.

The [executable six-factor example](../tests/source/test_machine.py) has
dimensions `128,8,64,2,4,128,8` and four nondominated
`(temporary bytes, FLOPs)` pairs with FP32 storage and work as the price:
`(384,27008)`, `(1152,24832)`, `(1216,18560)`, `(2112,16384)`.
A budget of 1,200 bytes selects the second point. The least-storage tree
spends 64.8% more arithmetic than the least-work tree.

The local winner alone is insufficient to compose a deployment. Static
product regions also keep their original SSA member IDs and the ordered
slot recipes for all the alternatives. This reuses the same source
captures and removals, without cloning a function per tree. The first
offer `product_tree` corresponds to a locally materialized reassociation
and supplies the operand spellings for epilogue fusion; further source
choices are named `product_tree.<variant>`. An original local winner still
contributes its alternative recipes. Deployment decisions, rather than
the provisional SSA winner, describe the emitted project.

For example, the same six-factor chain with a 1,700-byte budget picks
1,216 bytes locally. Preparing an independently profitable 512-byte
projection pack leaves 1,188 bytes, so the portfolio instead uses the
1,152-byte tree, for a combined 1,664 bytes. The
[joint export test](../tests/source/test_machine.py) also exercises this
change across a helper call when the original won locally.

## Observed behavior (2026-12-23)

Run [the CUDA experiment](../benchmarks/community/hardware.py) with
`python -m benchmarks.community.hardware`. Each arm is an independently
exported Python project. The run on the source-optimizer working tree over
`27d329c` used an RTX 3070 Ti Laptop (46 SMs), driver 572.61, WSL2, PyTorch
2.11.0+cu128, Triton 3.6.0, FP32 with TF32 disabled. Timings below are
calibration medians from 72–80 randomized rounds, eight calls per captured
graph. Extra allocation is sampled separately in eager execution. These are
diagnostic shapes, not a population-wide speedup estimate.

| Dimensions | Choice | µs | Temporary bytes |
|---|---|---:|---:|
| 8,31,3072,16 | original | 30.49 | 98,304 |
| | tiled | 9.53 | 2,048 |
| 2708,2708,16,7 | original | 94.76 | 173,568 |
| | work | 101.46 | 76,288 |
| 1024,32,1024,16,2048,16,64 | original | 86.24 | 8,192,000 |
| | tiled (cold latency estimate) | 23.13 | 331,776 |
| | frontier_4 (observed latency) | 22.25 | 65,536 |
| | frontier_1 (observed memory) | 33.18 | 8,192 |

The middle case is why the original remains an executable contender:
the smaller activation saves 97,280 bytes but costs about 7% time.
The last pair trades eight times less temporary storage for about 49%
more time; both substantially outperform the original. A separate held-out
run measured a 1.48 time ratio for these two exported choices.

## Design references

* [The Generalized Matrix Chain Algorithm](https://arxiv.org/abs/1804.04021):
  decouple the interval search from the kernel cost used at each split.
* [DietCode](https://proceedings.mlsys.org/paper_files/paper/2022/file/f89b79c9a28d4cae22ef9e557d9fa191-Paper.pdf)
  separates offline schedule selection from runtime shape dispatch. For two
  product trees and a finite domain, the decision reduces to membership in
  a set of constant tuples, which [CPython folds into a frozen set](https://github.com/python/cpython/blob/main/Lib/test/test_peepholer.py).
* [NVIDIA's matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html),
  [CUTLASS efficient GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html)
  and [Stream-K](https://arxiv.org/abs/2301.03598): quantify tile and wave
  waste and the opportunities for parallelizing the reduction dimension.
  The model here estimates discrete split-K, not a Stream-K implementation.
* [FlashAttention](https://arxiv.org/abs/2205.14135) and
  [Checkmate](https://arxiv.org/abs/1910.02653): arithmetic, data movement
  and retained activations are distinct optimization levers.
* [Tensor contraction trees](https://arxiv.org/abs/1906.00013) and
  [opt_einsum's dynamic programming options](https://optimized-einsum.readthedocs.io/en/stable/autosummary/opt_einsum.paths.DynamicProgramming.html):
  distinguish the largest single intermediate from the simultaneous
  liveness account needed for a deployment budget.
