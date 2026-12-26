# Inference cuts for convolutional images

A training checkpoint rebuilds a tape for backward. An inference strip
instead recomputes overlapping **forward** neighborhoods so that the next
strip can reuse the previous strip's storage. These are distinct lifetime
problems. The [native source compiler](source-deployment.md) offers the
second form as `spatial_tile` with `--inference` or `--frozen` under algebraic
or numerical semantics. Changing batch or spatial dimensions may select a
different floating-point convolution kernel.

## Try a cut

For the pinned ESPCN ×3 source from the
[community benchmark](../benchmarks/community/README.md), at the repository root:

```sh
root=build/community/assets/vision/yjn870
proofline source optimize "$root" --entry ESPCN --input x=8,1,160,160:fp32 \
  --bind scale_factor=3 --inference --semantics numerical --backend torch \
  --profile benchmarks/community/rtx3070ti-laptop.json --memory-budget 8MiB \
  --emit-source build/strip-image --emit-patch build/strip-image.patch \
  -o build/strip-image.json
git apply --check --directory="$root" build/strip-image.patch
```

Look for `deployment.decisions[].rule == "spatial_tile"`. Each alternative
governs the complete source region:

* `original` runs the whole region once. This is the normal latency choice
  before measurement.
* `batch_N` runs up to N independent images per call. This reduces live
  activations without adding convolution work. A final short batch uses
  its actual length.
* `strips_NxR` computes up to N images and R output rows per call, before
  a terminal sub-pixel rearrangement. Each strip reads enough neighboring
  input to keep its central rows. The model's own operators supply padding
  at the physical boundaries. The exported code copies the retained rows
  into one final tensor and releases each private result in turn.

The 8 MiB regional example chooses `strips_1x80`. In this workload each
image has 160 rows; the first tile reads rows [0,84), the second [76,160).
The resulting two 240-row crops join at output row 240. This adds 5% to
the convolution work. An [independent GPU study](spatial-benchmark.md)
found this program faster than the upstream batch on CUDA graph replay
but slower when submitted through Python eager execution. The measured
execution mode therefore belongs in the choice. Use the complete
`profile-graph.json` or `profile.json` from that experiment to optimize
against the corresponding observations.

## What the compiler derives

Read `optimization.spatial_choices` for the computational alternatives,
including on a saved program without its Python checkout. A
[strip cut](../cpp/include/proofline/transformation/spatial.hpp) names the
input, output, caller-local SSA origins, convolution state slots and
contributing submodules. A functional convolution can use the same
weight slot as `nn.Conv2d`. A shared submodule contributes one footprint
template: two calls through differently sized receivers specialize the
channel counts in their caller, while retaining one body. On an unpriced
target, work, temporary storage and traffic can still determine a
memory-constrained schedule.

The [footprint calculation](../cpp/src/transformation/spatial_analysis.cpp)
walks use-def edges and composes callees in link order. Each convolution
maps an output interval to the input rows it reads. Composing those maps
keeps stride phase, kernel dilation and the physical boundary condition.
A residual join or a second live use can consume an assembled result;
the join itself stays outside the path. Values observable through a
captured binding also form a boundary. This separates region geometry
from the [choice of tile size](../cpp/src/transformation/spatial_plan.cpp),
as in [Halide's work/locality trade-off](https://people.csail.mit.edu/jrk/halide-pldi13.pdf)
and [MLIR's tiling interface](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Interfaces/TilingInterface.td).

Only the [source publisher](../cpp/src/transformation/spatial.cpp) reads
the statements that realize the chosen SSA path. It can bind a nested
expression, several assignments or an alias of a layer. The lifted
function uses the author's actual modules. Functional windows keep their
invocation and receiver so that the generated geometry reads current stride,
padding, dilation and weight shape instead of baking in workload hints.
A nonlocal stage (for example cyclic padding) can still feed a separate
local suffix once its full output exists. For an executable comparison of
the planning inputs see [module calls, detached IR, a functional specification
and an ATen trace](../tests/source/test_spatial_plans.py). The [published
module journeys](../tests/source/test_spatial.py) vary those settings and
compare full tensor values and actual convolution inputs.

The [source index](../cpp/src/semantics/python_members.cpp) records a literal
nested Sequential as its own member with addressable children such as
`pipe[1][0]`. The [linker](../cpp/src/semantics/linkage.cpp) combines its
children into one shape and arithmetic fact for the parent slot. This
preserves outer indices for the other projections as well. A scale expression
such as `3 * scale ** 2` uses the ordinary [dimension language](../cpp/src/semantics/dimension.cpp);
unbound names stay symbolic and a binding of two gives 12 channels.

Supported paths combine `Conv2d` (including grouped, dilated and strided
convolutions), local activations, evaluation-mode BatchNorm with running
statistics, and terminal [PixelShuffle](https://docs.pytorch.org/docs/stable/generated/torch.nn.PixelShuffle.html).
A cyclic boundary or a row reduction requires information outside the
strip. Parameters, state dictionaries and the call interface stay with the
original model. Train mode, grad-enabled execution and module callbacks
use the ordinary body. The helper computes the sampling geometry from
the actual convolution attributes on each invocation, and allocates from
the first tile's output shape, device, memory format and dtype. This also
covers autocast and loading a compatible model with another scale. As for
other static transformations, recompile after changing the operator graph.

### The row lattice

A convolution with effective kernel reach `e = dilation × (kernel − 1)`,
stride `s`, top padding `t` and bottom padding `b` reads row indices in
`[s·j − t, s·j + e − t]` for output row `j`. These bounds include both
endpoints. Start with `J=1` and `L=R=B=0`. In forward order:

```text
L += J × t
R += J × (e − t)
B += J × b
J *= s
```

Here `J` is the input jump for one output row. For even, asymmetrically
same-padded reflection, the last output can sample another row above it
through the physical bottom boundary. Enlarge the left/top bound using
`max(t,b)` in place of `t` in the L equation. The number of rows before
the shuffle is `floor((H + B − R − 1)/J) + 1`. See
[PyTorch Conv2d geometry](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d).

For a half-open core `[a,b)` the input interval is

```text
lo = J × max(0, a − ceil(L/J))
hi = min(H, J × (b−1) + R + 1)
```

Rounding `lo` down to the stride lattice preserves the sampling phase
through **every** preceding layer. Simply subtracting a halo from a row
number can select the wrong phase. The first core row has local index
`a − lo/J`. Both this index and the output length scale by the actual
terminal shuffle factor. A batch-only cut copies its entire result,
including when a strided network reduces height.

### Price and measurement

The [planner](../cpp/src/transformation/spatial_plan.cpp) enumerates geometric
batch and row sizes plus balanced partitions for small numbers of tiles.
It propagates each clipped strip through the actual convolution geometry.
Interior strips of identical shape have one quote with multiplicity.
Arithmetic counts multiply-add as two operations and accounts for the
actual group count. Traffic includes each weight read and the final
interior copy. Peak prices track simultaneously live private feature
planes, explicit padding, a packed input when required by the sliced
layout, and the temporary tile output. Library-selected workspaces and
allocator rounding are measured separately.

The compiler's regional budget excludes the common visible output. The
original often allocates that output **after** the largest intermediate
has died. A tiled run has an assembled result live alongside later tiles.
At batch eight, the example's estimated tile peak is 6.5625 MiB. The
visible super-resolved batch requires 7.03125 MiB. The measured eager
forward peak above resident inputs and weights is therefore 13.59375 MiB.
Use whole-program measurements when the cap must include the final
allocation. CUDA graph-private pools have a separate lifetime.
The [pool study](spatial-benchmark.md#what-stays-resident-after-cuda-graph-capture)
measured a 102 MiB private reservation for the original batch and 22 MiB
for both one-row and 80-row strips. With `profile-graph-pool.json`, the
memory objective chooses the faster 80-row schedule on that plateau.

The [source journeys](../tests/source/test_spatial.py) exercise Git patch
application and actual PyTorch calls, including a strided cross-file stem,
odd and short tails, reflecting even kernels, a changing scale, unbatched
and non-contiguous images, gradient parity, hooks and source bindings.

The schedule follows the locality/overlap trade-off in
[Halide](https://people.csail.mit.edu/jrk/halide12/halide12.pdf) and
[MCUNetV2](https://arxiv.org/abs/2110.15352). Unlike deployment recipes with
a fixed or hand-tuned overlap, the compiler derives the dependency window
from the source operators and keeps both split and unsplit alternatives.
See [NIST's tile-based FCN inference](https://www.nist.gov/publications/exact-tile-based-segmentation-inference-images-larger-gpu-memory)
and [Real-ESRGAN's tile loop](https://github.com/xinntao/Real-ESRGAN/blob/master/realesrgan/utils.py#L107-L167).

Established 2026-12-23 UTC, development tree based on `27d329c`, CPython
3.13, PyTorch 2.11.0+cu128 and an RTX 3070 Ti Laptop GPU.
