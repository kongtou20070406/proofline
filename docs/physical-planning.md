# From a computation to an implementation

Source compiler, 2026-12-26. This describes the native `proofline source`
path. [Live model export](source-export.md) and [FX editing](compiler.md)
have their own input and publication contracts.

## What survives without a checkout?

An application can retain the original definitions, query them on several
targets, then decide which backend will realize a plan. The dependency
direction matters more than the order in which the queries are run:

```text
Python AST ───┐
Model spec ───┤  semantic definitions  ──→  linkage, facts, work equations
Runtime trace ┤          │                         │
Saved IR ─────┘          └───────────┬─────────────┘
                                    ↓
                      logical and computational SSA
                                    │
               ┌────────────────────┴────────────────────┐
        physical graph choices                 workload proposals
               │                                         │
               └────────────────────┬────────────────────┘
                                    ↓
original spelling and locations → source binding → joint selection
                                                      ↓
                                  selected calls → regions → project / patch
```

The [application](../cpp/src/application/source.cpp) runs the same
evaluation for a checkout, a [session](source-incremental.md), a detached
image and a combined image. Only the source binding step borrows the
syntax snapshot. An edited project requires its corresponding checkout.
A saved image stores definitions, not an earlier winner. The reader keeps
older `proofline.source.v1` images usable; when attached to their original
files it can restore missing declaration facts at the frontend boundary.

| Question | Native owner | Inspect in a report |
|---|---|---|
| What does the framework observe? | [Semantic program](../cpp/include/proofline/semantics/semantic_program.hpp) and [linker](../cpp/include/proofline/semantics/linkage.hpp) | `program`, `linkage.calls`, `linkage.functions` |
| Which math, inputs, state and intermediate values are available? | [Computation](../cpp/include/proofline/semantics/computation.hpp) and [tensor SSA](../cpp/include/proofline/transformation/tensor_ir.hpp) | `optimization.functions[].blocks`, `computation`, `patterns` |
| What can implement the same observable exits? | [Physical planner](../cpp/include/proofline/transformation/graph_fusion.hpp) | `gpu_choices`: IDs, members, exits, library steps, launches, estimates and decision |
| What changes across operators, functions or requests? | [Workload plans](../cpp/include/proofline/transformation/deployment_analysis.hpp) | `optimization.{product,weight,row,decode,spatial,training}_choices` |
| Where can a candidate actually be installed? | [Source projection](../cpp/include/proofline/transformation/deployment.hpp) | `deployment.placements`, `decisions`, `changes` |
| What is included in this package? | [Selected regions](../cpp/src/transformation/dispatch_regions.cpp) and [publisher](../cpp/src/application/source_publication.cpp) | `deployment.device_regions`, `companions`, `replay_entries` and the exported files |

### One call, multiple operations

The [module example](source-ir.md#one-call-two-questions) keeps an
invocation's effects separate from its mathematical body. A module hook
can inspect or change the result. A runtime specializing the body must
therefore retain the original invocation as a reference path even when
its tensor program is identical to that of a functional call. An absent
optional bias is a different fact from an unknown parameter shape.

A container can yield several cuts sharing a single Python call span.
The physical IDs name outputs in the computational view; step ordinals
and half-open slot intervals identify their positions inside that call.
A nested user-defined layer still has its own function symbol. Its
synthetic call edge records the enclosing `origin` and, for a known
sequence, its `ordinal`. A `possible` edge retains a dynamic dependency
without claiming a known visit count. This matters when an optimizer
absorbs one call to a shared layer while a second instance is still live.

Conversely, several statements can realize a single cut. A local
assignment can extend a tensor's host lifetime, or a closure can observe
it. These facts affect memory and source placement. They do not turn a
matrix multiplication into a different mathematical operation. Keep
actual input evaluation order, including reading a callable before an
argument that can replace it.

## Follow a choice

With a model saved in `net.py`:

```python
import torch

class Gate(torch.nn.Module):
    def forward(self, x, y):
        z = x + y
        return torch.relu(z)
```

```sh
proofline source optimize net.py --entry Gate --input x=32,64:fp32 --input y=32,64:fp32 \
  --emit-patch build/gate.patch -o build/gate.json
```

The original two operations move five FP32 arrays across their tensor
boundaries. A fused implementation reads the two inputs and writes the
result: 40,960 versus 24,576 bytes, with an 8,192-byte intermediate
removed. This is a structural comparison, not a latency measurement.

```python
import json
from pathlib import Path
from typing import Any

report: dict[str, Any] = json.loads(Path("build/gate.json").read_bytes())
choices: dict[str, Any] = {
    item["id"]: item
    for fn in report["optimization"]["functions"]
    for item in fn["gpu_choices"]
}
for placement in report["deployment"]["placements"]:
    choice: dict[str, Any] = choices[placement["choice_id"]]
    print(choice["members"], choice["outputs"], placement["status"], placement["reason"])
for region in report["deployment"]["device_regions"]:
    print(region["choice_ids"], region["performed"], region["providers"])
```

The physical ID is independent of byte offsets and target prices. A
deployment site is a separate, source-facing address for measurements
and pins. A deployment can compose more than one choice, and disjoint
regions can reuse one kernel definition. `performed` records work done
by the installed schedule rather than counting a library consumer as
an eliminated computation. Runtime executions, including graph replays,
require a profiler or [optional instrumentation](dispatch-ablation.md);
counting definitions in an exported file measures neither.

### Reading the two decisions

The physical decision ranks implementations of a particular set of tensor
exits. The deployment decision selects a realizable combination for the
project. [Selection](../cpp/src/transformation/deployment_selection.cpp)
reuses the first decision when the work, prices and implementations still
match. A longer source lifetime, a different set of providers, a composed
product tree or more specific measurements can change the second decision.

| Placement | What happened to that physical ID? |
|---|---|
| `disabled` | Execution policy or a whole-program comparison chose a different path. |
| `unplaced` | No implementation could be bound at this site. Read the placement reason. |
| `offered` | A bound alternative participated in selection. The original, an overlapping cut or a different part of a composed plan won. |
| `library` | A named framework operation was written directly into the model. |
| `installed` | An executable region refers to the ID. Read its ordered `providers` and `kernels` together. |

For example, the same `nn.Linear` followed by tanh GELU can yield a
`torch` region calling a matrix-library epilogue or a `triton` region
with a generated kernel. Both have a launch entry. Only the latter needs
a Triton definition. Conversely a named normalization may replace several
expressions directly, with no companion. A hybrid schedule can keep a
product in the framework and generate just its producer.

The [source profile](../cpp/src/transformation/deployment_profile.hpp)
maps between a portable strategy (e.g. `fuse`) and its deployed name
(e.g. `triton.fuse`). [Pins and observations](source-deployment.md#reuse-a-semantic-image-or-a-measurement)
use the same IDs. A pin identifies an implementation; an observation also
identifies an amount of work. For a reassociated `relu(x @ (y @ z))`,
two implementations of the outer product can share the `y @ z` prefix.
A paired measurement of those implementations can decide which suffix to
use. It cannot supply the time or peak of the entire expression. If the
product arguments themselves change, the schedule needs a new quote.

### Resolving overlap once

1. Index the value IDs owned by each proposal **within its definition**.
   The [coverage index](../cpp/src/transformation/deployment_claims.cpp)
   serves both semantic conflict resolution and storage accounting. Two
   inputs can share a parameter without competing to define it. Two plans
   replacing the same producer cannot both collect the saving.
2. Compare evidence on each boundary. An explicit choice of `original`
   still owns its computation, even though its edit list is empty. A
   paired observation can displace an unpriced nested rewrite. The
   [portfolio](../cpp/src/transformation/deployment_portfolio.cpp)
   considers surviving alternatives together under storage pressure.
3. Check text overlap separately. A [lexical scope](../cpp/src/transformation/source_syntax.cpp)
   indexes occurrences, effective writes and effects once per source
   definition, shared by expression, weight and region binding. In
   `x = f(x)`, the right-hand side reads the old binding. Source names
   answer this question; they do not identify a mathematical operation.
4. Route the installed calls. One selected region can share a definition
   with another region. The [emitter](../cpp/src/transformation/dispatch_codegen.cpp)
   lowers a launcher once and binds its content-derived name before the
   publisher coalesces definitions in each output module.

## Choosing a backend on a build worker

The compilation host, the intended devices of the workload and the
available pricing evidence are three independent inputs. Use an input
such as `x=32,64:fp16@cuda:0` for a known placement. A CPU input can
feed a subsequent device transfer. A profile can price a remote device.
An unspecified placement can produce a portable, guarded implementation
without importing a tensor framework or initializing a device.

An ordinary framework call remains an implementation in its own right.
The automatic policy compares it with a named library routine, hybrid
library/generated schedules and completely generated cuts where available.
Preserving the reduction, activation mode and intermediate precision
comes before comparing implementations. For example, the
[cuBLASLt GELU epilogue](https://docs.nvidia.com/cuda/cublas/index.html#cublasltepilogue-t)
uses the tanh approximation, whereas an erf GELU has a different formula.
Likewise, a single library API call can launch several device kernels.
See [GPU cuts](graph-fusion.md) for schedule families, and
[pricing](machine-plan.md) for structural gain versus modeled or measured time.

## Changing the compiler

* Add an operator's identity and operand roles to the
  [semantic catalog](../cpp/include/proofline/semantics/operators.hpp).
  Register state and module-specific behavior with the
  [module catalog](../cpp/src/semantics/module_catalog.cpp). Source,
  exchanged and observed operators then use the same semantic language.
* Add a new mathematical pattern or schedule over typed values. Check its
  effects, dependencies, exits, and costs on detached definitions. Expose
  its physical alternatives once. Source adapters consume those choices;
  syntax describes how to spell their operands, not which work to discover.
* Cross a publication boundary with value IDs and explicit effects.
  Map them back to spans in the renderer. Resolve overlap of computations
  separately from overlap of text edits. Publish only installed helpers.
* Exercise the same graph as a module, a functional call and a detached
  image. [Cross-frontend journeys](../tests/source/test_physical_journeys.py)
  trace candidate identities through session reuse and publication. The
  [runtime cases](../tests/source/test_projection_effects.py) also change
  hooks, state and the order of observable operand evaluations.

The provider comparison relates to
[Inductor's implementation choices](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/select_algorithm.py)
and [Collage's competition between backends at subgraph boundaries](https://arxiv.org/abs/2111.00655).
Proofline can construct and publish the alternatives before the target
machine is available. The IR separation draws on the distinction between payload and schedule in
[the MLIR Transform dialect](https://arxiv.org/abs/2409.03864), explicit
parameter inputs in the [PyTorch export IR](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/ir_spec.html)
and the separation of compiler targets and runtime devices in
[IREE](https://iree.dev/guides/deployment-configurations/). These are
design references. The implementation uses Proofline's native IRs.
