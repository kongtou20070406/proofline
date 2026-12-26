# Reprice the same source project in memory

Use one `SourceSession` when comparing deployments, tuning sizes or refreshing
an editor view. It owns the most recent project revision, separately from
the reports returned to the caller. The ordinary `compile_files` path remains
one-shot. For exchange across processes, use [saved semantic IR](source-ir.md).

```python
from pathlib import Path
from typing import Any
from proofline.source import SourceSession, compile_files

session: SourceSession = SourceSession()
request: dict[str, Any] = {
    "stage": "optimize", "entry": "Projection", "inputs": {"x": [8, 16]},
    "backend": "torch", "semantics": "algebraic", "session": session,
}
project: Path = Path("examples/source_ir")
fast: dict[str, Any] = compile_files(project, **request)
small: dict[str, Any] = compile_files(
    project, objective="memory", emit_source="build/compact",
    emit_patch="build/compact.patch", **request,
)
print(session.stats)
# {'parsed_files': 0, 'reused_files': 4, 'reused_image': True, 'reused_linkage': True}
print(session.reused_query)  # False: a different objective needs a new plan.
again: dict[str, Any] = compile_files(
    project, emit_patch="build/fast.patch", **request,
)
print(session.reused_query)  # True: publish the first plan at a new destination.
session.clear()
```

In this example, both alternatives refer to the same definitions and call
edges. The last call publishes the first alternative without replanning.
An edit to the report
dictionary does not edit the native source snapshot or later results.

## What survives a change?

| Input changed | Reused | Rebuilt |
|---|---|---|
| Same request, including a return to the last comparison alternative | Whole native study, including physical choices and realized edits | Report and requested artifacts |
| Output paths, text vs dictionary, diagnostic display | Whole native study if the input selection is unchanged | Report and requested artifacts |
| New objective, hardware, measured costs or backend | Syntax, declaration index, semantic image, matching link facts | Target-dependent optimization, report and requested artifacts |
| New entry, input shapes, member bindings or link constants | Syntax, index and semantic image | Link facts for the new workload and its projections |
| Source edit, addition or deletion | Unchanged native trees and exact original bytes; moved trees receive new file IDs | Changed syntax, project index, semantic definitions, link facts and projections |
| Import root or library export mode | Matching trees | Project names and derived results |
| Declaration-only ↔ full-body view | File selection rules | Syntax at the requested level of detail |
| Different parser callable | File selection rules | Native trees and their dependent projections |

The [native adapter](../cpp/python/application/source.cpp) refreshes the
file selection, reads each file once and compares its original bytes.
Even an equal-length rewrite with the same modification time is visible.
Only changed files reach CPython's parser. The adapter stages all new trees
before moving retained trees, so a syntax error leaves the previous trees
available. The [revision](../cpp/src/application/source.cpp) rebuilds the
project-wide index when source changes: a base-class alias in one file can
change the model status and method resolution order of another file whose
text is unchanged. This is file-level incremental **syntax** plus reuse of
an unchanged **project**, rather than per-definition semantic invalidation.

The session stores one current revision with the two most recently used
native answers. This keeps both sides of an A/B comparison hot while a
long parameter sweep has bounded retention. The newest answer owns the
image; the newest answer for each distinct workload owns its linkage.
Promoting an alternative transfers these values rather than copying the
graphs. A failed native query returns them to their original owners before
discarding the partial result. The ordinary one-shot path bypasses this
storage entirely.

The [native request](../cpp/include/proofline/application/source.hpp)
compares typed values after option parsing. For example, mutating a
measurement in the caller's original profile changes the next request;
passing an equivalent new dictionary reuses the plan. A contraction
formula compares the bound instructions and their input names, with a
fast path for a shared immutable tape. Publication paths, rendering flags
and Python report objects live outside the request. Each publication
reads the project again, including assets outside the Python selection.
The parser callable belongs to the workspace; replace it or clear the
session when changing the interpretation of unchanged bytes.

An overlapping query leases a
different workspace until its result has been emitted. Separate sessions
are useful for independent projects. Releasing the session or calling
`clear()` releases retained work; each caller owns its returned documents.
The [source journeys](../tests/source/test_source_incremental.py) compare
against fresh queries, including changing file order, failed edits, nested
queries, non-UTF-8 input and repeated patch publication.

This boundary follows the distinction between cached syntax and project
queries in [clangd](https://clangd.llvm.org/design/code), and the idea of
placing reuse at explicit compiler interfaces in
[hybrid incremental compilation](https://arxiv.org/abs/2002.06183).
The separation between typed query keys and retained results also appears
in [rustc's query system](https://rustc-dev-guide.rust-lang.org/query.html).

## Measurements, 2026-12-23 UTC

WSL2, Core i9-12900H, CPU 10, CPython 3.13.15, GCC 13 Release with
`-O1 -DNDEBUG`, native extension SHA-256 prefix `a959666e244b`.
Background compilation ran concurrently. Each number is the median
process CPU time in milliseconds of a complete call, including source
I/O and Python report construction. Ratios are medians of paired
fresh/session times. Every pair returned equal dictionaries.

| Workload | Pairs | Fresh | Session | Paired speedup |
|---|---:|---:|---:|---:|
| Stories260K, compile | 20 | 5.977 | 2.093 | 2.83× |
| Stories260K T128, change objective | 20 | 12.406 | 7.264 | 1.75× |
| Same request with a small sibling file edited each time | 20 | 11.968 | 8.990 | 1.33× |
| PyTorch 2.11 `torch/nn/modules`, extract 26 files | 6 | 56.839 | 1.398 | 42.30× |

For replication, use `build/community/assets/nlp/model.py` from the
[community fixture](../benchmarks/community/README.md). For optimization,
use the arguments in `deployed/auto/report.json` at
`cases["stories-t128"]["request"]` with that report's hardware profile,
`backend="auto"`, `semantics="numerical"` and `frozen=True`. Alternate
memory, latency, latency, memory across each group of four pairs. For the
edit case, place the model in a directory with `adapter.py` and alternate
its content between `# version 0` and `# version 1`. For extraction, point
the input at `Path(sysconfig.get_path("purelib")) / "torch/nn/modules"`.
Warm both paths once, alternate the order within each pair, collect Python
garbage before each timer, measure with `time.process_time_ns()`, and compare
the returned documents outside the timer. These are compiler measurements,
separate from the execution time of any generated model.

## Repeated optimization queries, 2026-12-26 UTC

The comparison used native Release builds of upstream `16073e8`
(`e42a1ee7fb3b`) and the integrated compiler (`44030ba7dfa4`), GCC 13,
CPython 3.13.15, an i9-12900H on WSL2 and logical CPU 14. Alternate four
fresh interpreters A–B–B–A. After warming each path, collect six wall
times per process with garbage collection outside each call. The table
gives medians over 12 calls per build, including the returned Python
objects. Compact JSON encoding is a separate operation. Requests used
`stage="optimize", semantics="numerical", frozen=True`, auto backend,
without loading PyTorch or Triton.

| Workload | Fresh query, ms | Reused query, ms | Compact report, KiB |
|---|---:|---:|---:|
| Cora dense | 5.20 → 4.94 | 1.87 → 0.81 | 196 → 203 |
| MNIST batch 128 | 2.64 → 2.63 | 1.40 → 0.57 | 106 → 123 |
| Stories, 1 × 128 | 12.17 → 12.81 | 6.55 → 2.77 | 645 → 792 |
| Four-block GPT-2, 4 × 128 | 2.95 → 4.39 | 1.53 → 1.03 | 151 → 246 |
| One shared layer called 256 times | 9.61 → 10.26 | 5.26 → 2.26 | 450 → 574 |
| 256 Linear/ReLU pairs in one Sequential | 13.12 → 45.25 | 8.94 → 13.97 | 589 → 4,762 |

The last two rows distinguish calling one definition from declaring many
operations. For each, the activation has shape 2048 × 16, and the layer
is a 16 × 16 affine projection followed by ReLU. The integrated plans have
one versus 511 physical choices and one installed region in each case.
The application retains the native study, while each caller receives a
fresh dictionary. Ask for the CLI's text view when the full exchange
document is unnecessary.

An independent [binding](../cpp/src/transformation/source_syntax.cpp)
ablation held the report fixed. A single forward returned a tuple of
independent pairs of 8 → 24 → 8 linears on the same 32 × 8 input. With
the Torch backend, algebraic semantics and frozen weights, every pair
selected `cached_linear`. Indexing each definition once instead of walking
it for each binding changed median calling-thread CPU time for 64, 128 and
256 pairs from 15.65, 38.57 and 104.94 ms to 11.61, 22.87 and 49.81 ms.
One warm-up, seven timed calls per size, same CPU and interpreter. Complete
report digests matched at 1, 8, 32, 64, 128 and 256 pairs.
