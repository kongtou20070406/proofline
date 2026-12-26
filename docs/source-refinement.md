# Tensor refinements at source use sites

The source linker answers two different questions about the same operand:
what holds under the selected workload, and what the exported Python can rely
on across workloads. Both are projections of the same term and block IDs in
the [source IR](source-ir.md). They add no parameters, call strings, copies of
`forward`, or runtime probes.

## Follow an operand

Save this example as `model.py`:

```python
import torch

class Layer(torch.nn.Module):
    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            return None
        if x.ndim != 3 or x.size(-1) != 64:
            return x
        if x.is_cuda and x.is_contiguous() and x.dtype == torch.float16:
            return x.relu()
        return x
```

Run `proofline source link model.py --entry Layer --input x=4,128,64:fp16`.
In `linkage.functions`, find `model.Layer.forward`. For the `relu` term in
`program.functions`, look up the pair `(term.id, term.inputs[0])` in
`uses` and fall back to the operand ID in `values`. Missing fields mean
unknown; a false boolean is a known negative.

| Projection | Shape at the ReLU read | Other facts | Use |
|---|---|---|---|
| `invariants` | two symbolic axes, then 64 | tensor, CUDA, FP16, contiguous | Simplify a reusable source export. |
| `refinements` | 4 × 128 × 64 | same | Price the linked workload and choose candidate implementations. |

The first axis can change in another invocation; only the last axis is fixed
by the source. The fallback can include a non-CUDA device such as MPS. A
negative CUDA test therefore yields `cuda=false`, not `device=cpu`. A
`torch.strided` layout also says nothing about default contiguity. Channels-
last contiguity and default contiguity are separate predicates.

The C++ consumer uses the same lookup without walking the AST:

```cpp
const RefinedType* input = summary.invariants.at_use(term.id, term.inputs[0]);
if (input && input->cuda == true && input->contiguous == true) {
    // Both conditions already hold at this operand occurrence.
}
```

Use the *direct consumer* of an external input when inspecting a fused
region. Distinct operands can enter the region at different points. Calling
`value(id)` instead asks what held at the definition. Each projection also
lists `unreachable_blocks`; workload predicate folding is visible as
`facts[id].scalar` (look up facts by ID, not array offset).

## Derive a GPU row width from a peer

Save this as `source/peer.py`. Only `y` is compared with a literal shape;
the GPU kernel operates on `x` alone.

```python
import torch

class Peer(torch.nn.Module):
    def forward(self, x, y):
        if x.shape != y.shape or y.shape != (4, 128, 64):
            return x
        if x.dtype != y.dtype or y.dtype != torch.float16:
            return x
        if x.device == y.device and y.is_cuda and x.is_contiguous():
            return torch.softmax(x.relu() * 2.0, dim=-1)
        return x
```

Inspect the exported plan without supplying any input profile:

```python
from pathlib import Path
from typing import Any
from proofline.source import compile_files

report: dict[str, Any] = compile_files(
    Path("source/peer.py"), project_root=Path("source"), stage="optimize",
    entry="Peer", semantics="numerical", backend="triton", dtype="fp16",
    dispatch="multiversion", inference=True, emit_source=Path("optimized"),
)
region: dict[str, Any] = report["deployment"]["device_regions"][0]
print(region["inputs"], region["folded"])
```

For this example the region has a single input, `x`. Its `folded` list
includes `x0.width=64`, `x0.rank=3`, `x0.dtype=fp16`, `x0.cuda`, and the
launch-specific `<launch>.width=64`. The original early returns still handle
other shapes. The emitted region can use the fixed reduction width without
rechecking the trailing dimension or passing `y` to the launcher.

The scope records only actual equalities. A later constraint flows in
either direction: `x.size(-1) == y.shape[0]` and `y.size(0) == 64` supply
the last axis of `x` even with unknown rank. Equality of dtype leaves
device and shape independent. Exact device equality can propagate an ordinal;
two independent `is_cuda` tests only establish a common device family.
A metadata-changing write drops the affected relations, including a cached
comparison read before the write.

Sequence equality follows Python: `torch.Size` compares elementwise to
another `torch.Size` or a tuple. To compare against a list, use
`list(x.shape) == [4, 128, 64]`; the direct comparison
`x.shape == [4, 128, 64]` is false. These cases are exercised in the
[public API examples](../tests/source/test_refinement.py).

## Fold physical indexing without conflating shape and layout

The static projection interprets a concrete entry input with omitted layout
as dense. It records the resulting element strides separately in
`dense_input_strides`. This assumption never sets `contiguous=true` or
narrows the source-only input. Declaring `layout="strided"` leaves its steps
open. A source `is_contiguous()` guard or a `contiguous()` result can
establish a packed layout on its own.

For `x` shaped `[7, 37]`, consider `return torch.relu(z + y) * 2.0` with
`y` matching the shape of `z`. Here are the element steps at the read:

| Definition of `z` | Logical shape | Steps | Static region |
|---|---|---|---|
| `x.transpose(-2, -1)` or `x.T.clone()` | 37 × 7 | 1, 37 | `x0.strides=(1, 37)` |
| `x[:, ::2]` | 7 × 19 | 37, 2 | `x0.strides=(37, 2)` |
| `x.T.contiguous()` | 37 × 7 | 7, 1 | Linear indexing |

The view's data pointer already includes the slice offset. Only the steps
are required to index from that pointer. A broadcast axis uses step zero.
An ordinary clone preserves a dense transpose; a stepped slice can require
packing in the source iteration order. Reshaping can regroup adjacent
dimensions with a shared step, including a non-unit innermost step.

The **result** layout is observable, too. For the transpose above,
`torch.relu(z + y) * 2.0` produces strides `(1, 37)`; swapping the operands
to `torch.relu(y + z) * 2.0` produces `(7, 1)`. The shape and values are
the same, but `stride()` and `is_contiguous()` can distinguish them.
Proofline follows [TensorIterator's dimension order](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorIterator.cpp)
at each original elementwise operation. The first operand with two unequal,
nonzero strides selects the faster axis. A broadcast step of zero lets
another operand decide. The resulting dense allocation follows that order.
Softmax and matrix products start a fresh row-major output.

The [stride transfer](../cpp/src/semantics/refinement_strides.cpp) follows
ATen's [view compatibility](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/TensorUtils.cpp)
and [dense iteration order](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/ExpandUtils.cpp).
Helpers receive the actual argument steps. A shared definition or phi retains
them only when its incoming maps agree. A possible view remains marked
`strided` when the exact map is unavailable. See the [CPU PyTorch comparison
and exported region tests](../tests/source/test_refinement_strides.py).
The reference layouts were checked on 2026-12-24 with PyTorch
2.11.0+cu128 CPU tensors, including empty slices, singleton axes,
all six rank-three permutations and broadcast peers in both operand orders.

## How information survives

* The [Python lowering](../cpp/src/semantics/python_lowering.cpp) retains the
  subject of each metadata read, including the original read behind cached
  shape tuples. The [predicate recognizer](../cpp/src/semantics/refinement_predicates.cpp)
  turns equality, inequality, identity and boolean tests into one property
  of a value. The source projection uses literals, not annotations as runtime
  evidence. The linked projection can also resolve bound integer arguments.
* [Flow](../cpp/src/semantics/refinement.cpp) follows the lowering's lexical
  blocks, short-circuit phis and surviving arms after early returns. An
  assertion refines subsequent reads in the lowered program. A test of
  `x.shape[-1]` can precede a rank test: signed sparse axes become dimensions
  when the rank is known. A bound symbolic extent also specializes other
  occurrences of that symbol in the same scope.
* [Operator transfer](../cpp/src/semantics/refinement_transfer.cpp) augments
  the [tensor algebra](../cpp/src/semantics/tensor_facts.cpp). For example,
  `x.cuda().half().relu().contiguous()` fixes device family, element type
  and default contiguity even when rank is unknown. A dynamic dtype argument
  forgets that component while retaining independent shape and device facts.
* At a phi or a function return, facts shared by the live alternatives
  survive independently. Two rank-3 results differing in one dimension
  keep rank and the two common extents. A write invalidates metadata for
  the affected possible storage aliases. A previously captured shape still
  describes the old read. The `storage` field identifies a possible alias
  family within a function, not an equality of view shapes.
* The [linker](../cpp/src/semantics/linkage.cpp) passes the refined type at
  the call into its existing shared summary, and transfers the joined result
  back. The source-only projection stays local to the definition, independent
  of observed callers, member bindings and input profiles. Replaying a saved
  program rebuilds these projections from the original terms.

## Type, demand and reachability

The 2026-12-25 C++23 implementation (base `16073e8`) keeps three kinds of
information separate on the linked projection:

* [Value domains](../cpp/src/semantics/value_domains.cpp) track ordered
  aggregate fields and the common element obtained by iteration. For example,
  unpacking `enumerate(tensors)` gives a host index and a tensor element.
  An unranked tensor remains eligible for device execution. A tensor with
  shape `[]` also remains a tensor; `item()` produces a different, host
  value. For untyped arithmetic, `host_use=only` describes exclusive demand
  by scalar conversions. Returning that intermediate separately preserves
  its ordinary use. Demand is a planning input, not a proof for erasing a
  runtime type guard.
* [Factory transfer](../cpp/src/semantics/tensor_factories.cpp) derives
  [range cardinality](https://docs.pytorch.org/docs/2.11/generated/torch.arange.html)
  independently of placement. [Selection](../cpp/src/semantics/selection_facts.cpp)
  retains a partition rule for a tuple returned across a call. Selecting a
  child specializes its extent and strides without allocating one fact per
  possible child. [Chunk](https://docs.pytorch.org/docs/2.11/generated/torch.chunk.html)
  can return fewer pieces than requested; [tensor_split](https://docs.pytorch.org/docs/2.11/generated/torch.tensor_split.html)
  distributes the remainder among leading pieces.
* A static composite call has one source term and distinct invocation
  events. The event's `origin` identifies that term and its zero-based
  `ordinal` identifies a flattened step. For runtime-selected children,
  [constructor data flow](../cpp/src/semantics/link_workload.cpp) instead
  supplies `possible` edges with an origin and no ordinal. These keep a
  reachable implementation available without inventing a call count,
  operand binding or speculative child body.

Run `pytest tests/source/test_value_domains.py tests/source/test_shape_projection.py`
for host loops and tuple unpacking, conditional and indexed module calls,
static sequence composition, and factory/partition transfer across saved IR.

## Design background and reproducible cases

2026-12-24, C++23 source compiler, `proofline.source.v1`. The distinction
between a fact about a value and a fact on a control-flow edge follows the
[MLIR sparse data-flow model](https://mlir.llvm.org/doxygen/SparseAnalysis_8cpp_source.html).
Like [PyTea](https://arxiv.org/abs/2112.09037), the analysis recovers symbolic
shape constraints from source. For kernel selection the useful result is a
shared fact at a read, so this projection joins alternatives instead of
enumerating complete execution paths. PyTorch's
[conversion](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.to.html)
and [memory-format](https://docs.pytorch.org/docs/stable/generated/torch.clone.html)
contracts govern the distinction between preserving a format and promising
default contiguity.

Run `ctest -R semantics.source_refinement` in the CMake build directory and
`pytest tests/source/test_refinement*.py` in the project environment. Cases
include sparse IDs, writes through views, cross-file helper calls, guarded
return joins, and replay after deleting the original Python files.
