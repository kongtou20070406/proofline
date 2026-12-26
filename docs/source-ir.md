# Static source, linked definitions and tensor projections

Use `proofline source` on files whose imports, weights, devices or constructor
arguments are unavailable. CPython supplies a syntax tree; C++ resolves the
project, finds PyTorch classes, builds the computation and runs the requested
projection. It never imports the project or PyTorch. Use `source compile`
to save the original definitions or `source optimize` to [export an edited
project and a Git patch](source-deployment.md) directly from source locations.
The established [`proofline compile`](source-export.md) takes a live model
or factory and packages its own replay and validation tools.
The [source refinement guide](source-refinement.md) shows how a branch
narrows a tensor at one read and how that differs from a workload binding.

## Follow a product across files

In [the sample](../examples/source_ir/model.py), `Projection` inherits two
parameter slots from [a base class](../examples/source_ir/layers.py). The
first matrix product lives in [another file](../examples/source_ir/ops.py).
From the project root:

```sh
proofline source index examples/source_ir --diagnostics
proofline source extract examples/source_ir
proofline source compile examples/source_ir -o build/projection.json
proofline source link --from ir build/projection.json --entry Projection
proofline source analyze --from ir build/projection.json --entry Projection --input x=M,16:fp32 --bind M=256
proofline source optimize --from ir build/projection.json --entry Projection \
  --input x=256,16:fp32 --semantics algebraic --project-root examples \
  --emit-source build/optimized --emit-patch build/static.patch -o build/static.json
git apply --check --directory=examples build/static.patch
```

The two original products cost `8192*M` FLOPs each. The optimizer expands
the helper in the caller and changes `(x @ up) @ down` to `x @ (up @ down)`
at 256 rows. At 8 rows the original product order wins. The default `exact`
contract preserves the accumulation order; opt into `algebraic` to permit
the floating-point rounding change. [Compare work and memory at both sizes](tensor-ir.md).

Here the import root is `examples` because `source_ir` is a package.
The saved paths start with `source_ir/`. Point `--project-root` at
`examples` to read that checkout and also use it as the base of the
export. The edited caller is `build/optimized/source_ir/model.py`, and the
patch targets `source_ir/model.py`. For a checkout with packages under
`src/`, use `--root checkout/src --project-root checkout` to keep the
import names independent of the patch paths. With Python input, passing
`examples/source_ir` directly to `source optimize` skips the saved file.

Separate compilation also works. Compile files sharing a base class
together so that the declaration index sees their inheritance chain. Export
free functions as a library and link them after both checkouts are gone:

```sh
proofline source compile examples/source_ir/model.py examples/source_ir/layers.py -o build/network.json
proofline source compile examples/source_ir/ops.py --library -o build/helpers.json
proofline source optimize --from ir build/network.json build/helpers.json --entry Projection --input x=256,16 --semantics algebraic --json
```

The [source application](../cpp/src/application/source.cpp) relocates file
IDs and resolves qualified symbols. Values already have function-local IDs;
relocation leaves them alone. A combined image owns one definition per
symbol. A direct, still-external call retains its target; Python import
re-exports, class ancestry and dynamic expression resolution belong to the
syntax query, so supply those files together. Use consistent import roots
for separate units. The [checkout-removal journey](../tests/source/test_units.py)
also queries the same saved image under a new symbolic workload.

## Choose a question, not a phase

The [domain map](domain-map.md) assigns program meaning to S, equations
to C and proposed changes to T. Files, Python object handles, JSON and CLI
arguments are adapters. A transformation has no authority to overwrite a
source observation. The [native API](../cpp/include/proofline/application/source.hpp)
coordinates these services, including for C++ clients without Python.
The [extraction benchmark](performance.md#source-extraction-on-a-framework-checkout-2026-12-23)
compares the declaration view with importing full bodies for the same query.

```text
Python AST ───→ syntax + name index ────→ declarations and source ranges
                       │
Model spec ────────────┤
Captured DAG ──────────┼──→ semantic program
Saved definitions ─────┘          │
                                  ▼
                         call edges and tensor facts
                                  ├──→ conditional work and constraints
                                  └──→ replacement SSA and GPU alternatives
                                                   │
Python source ranges ──────────────────────────────→ source edits → copy / patch
```

| Query | Authoritative information | Consumers |
|---|---|---|
| [Index](../cpp/include/proofline/semantics/python_index.hpp) | Lexical scopes, aliases, qualified names, static ancestry and source locations | Discovery, source navigation, extraction and lowering |
| [Semantic program](../cpp/include/proofline/semantics/semantic_program.hpp) | Definition, ordered operand occurrences, types, control scopes, calls, state and effects | Linking, analysis, transforms and serialization |
| [Linkage](../cpp/include/proofline/semantics/linkage.hpp) | Root closure, ordinary call edges and one fact summary per definition | Shape queries, cross-file reasoning and joint optimization |
| [Math](../cpp/include/proofline/performance/semantic_analysis.hpp) | Symbolic work and requirements, optionally compiled to the expression VM | Parameter sweeps and per-site evaluations |
| [Tensor SSA](../cpp/include/proofline/transformation/tensor_ir.hpp) | Replacement instructions, storage versions, ordering fences, origins, inlining and GPU placements | Rewrite inspection and lowering choices |
| [Computation](../cpp/include/proofline/semantics/computation.hpp) | Ordered module applications, typed parameter and buffer reads, execution options and the mapping back to observable calls | Physical planning, shared state and operator analyses |
| [Deployment](../cpp/include/proofline/transformation/deployment.hpp) | Competing physical implementations, source ranges, helper definitions and groups of edits that must travel together | [Project and patch publication](source-deployment.md) |

These are different views of the same facts. The analysis and optimization
views are siblings. For example, changing a shape binding changes an
equation's value; changing the numerical contract may change a product tree.
Neither action invents a new identity for `forward`. Graph-style and
SSA regions serve different purposes, as in the
[MLIR design](https://arxiv.org/abs/2002.11054). The GPU representation
keeps collective scope and workgroup storage visible rather than reducing
them to sequential loads and stores. The native implementation draws on
[multi-level GPU rewriting](https://arxiv.org/abs/2005.13014) and
[ThinLTO's separation of linking and body import](https://clang.llvm.org/docs/ThinLTO.html);
the build requires no LLVM installation.

### One call, two questions

Consider a model assigning `self.body = nn.Sequential(nn.Linear(16, 32),
nn.GELU(approximate="tanh"))`. A caller executes `self.body(x)` once.
The framework can observe that invocation and the calls to its children.
The kernel planner needs a different view:

```text
logical                                      computational
%y = call_module @body(%x)                   %w = parameter @body[0].weight
                                             %b = parameter @body[0].bias
                                             %t = linear(%x, %w, %b)
                                             %y = gelu(%t, approximate=tanh)
```

The last result keeps `%y`. New intermediate and state IDs occupy the
same function-local namespace, disjoint from original values (including
erased ones). Each step records the original invocation and its position;
each nested container records its arity and the half-open interval of
steps it owns. A registered state address belongs to an instance slot,
even when several slots share a single class definition. An explicit
read of a disabled optional parameter remains an observable binding to
`None`, distinct from a missing argument or a symbolic constructor flag.
The [native contract](../cpp/tests/transformation/tensor_ir.cpp) exercises
nested containers inherited from a base and repeated declarations.

This separation is analogous to lifting state into the inputs of a
[functional export graph](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature).
Proofline constructs it from linked declarations, retaining the original
call, effect and source range. A conditional mathematical operation can
therefore be pure while a hook on the corresponding module still needs
to run. The [module catalog](../cpp/src/semantics/module_catalog.cpp)
distinguishes consuming, aliasing and writing an input from mutating
module state. An in-place operation following a view can affect the
caller; after an allocating operation it affects a temporary. Training
and evaluation can have different answers.

Native clients use `tensor_ir::Function::compute_blocks()` for this view
and `Function::blocks` for the logical instructions. In a report, use
`fn["computation"].get("blocks", fn["blocks"])` to read the computational
instructions, and index `calls`, `steps` and `states` by their IDs rather
than by array position. `calls[].steps` records execution order. The
[operator signatures](../cpp/include/proofline/semantics/operators.hpp)
map ordered occurrences to formal parameters for different spellings of
the same operation. For example, tensor-method `x.where(mask, y)` binds
the same roles as `torch.where(mask, x, y)`, not `torch.where(x, mask, y)`.

### Native consumer

The [installed C++ SDK](architecture.md#c-without-python) can start directly
from semantic values. For example, a model-spec reader can build a symbolic
contraction without constructing syntax or retaining Python references:

```cpp
#include <proofline/proofline.hpp>
#include <iostream>

int main() {
    using namespace proofline::semantics;
    namespace source = proofline::application::source;
    source::Image image;
    Function& f = image.program.emplace().functions.emplace_back();
    f.symbol = "head";
    f.parameters = {"x"};
    f.blocks.push_back({0, 0, "entry"});
    f.terms = {
        {.id = 0, .op = "argument", .type = {Shape{"B", "16"}}, .attributes = {{"name", "x"}}},
        {.id = 1, .op = "parameter", .type = {Shape{"16", "32"}}},
        {.id = 2, .op = "matmul", .inputs = {0, 1}},
    };
    f.outputs = {2};
    source::Request request;
    request.view = source::View::Analyze;
    request.dimensions = {{"B", 4}};
    const auto study = source::study(std::move(image), request);
    std::cout << study.analysis->back().flops->value.value() << '\n'; // 4096
}
```

## Files, locations and symbol identity

- Supply files or directories. Directories select Python sources recursively.
  Selection is deterministic and imports reference only supplied units.
  `--root` is the import root, normally the directory above a package. Its
  default is the common parent, extended through enclosing `__init__.py`
  files. Use `--root src` for a project with several packages under `src/`.
- The [parser adapter](../proofline/source.py) respects Python encoding
  cookies and retains line endings. `location.file` indexes `files`;
  `path` is relative to the import root. Intervals `[begin,end)` and
  zero-based columns count bytes of the **decoded UTF-8 snapshot**.
  Lines start at one, as in [CPython's AST](https://docs.python.org/3/library/ast.html).
  Class `location` includes decorators, `definition` starts at the class
  keyword. For example, `source.encode()[begin:end].decode()` recovers the
  snippet when `source` is the file's decoded text. The line table travels
  with the image. A synthetic value can have a null location.
- `index` lists all classes with `static_model`, `static_other`,
  `unresolved_base` or `dynamic_base`. `extract` emits the static models
  and their original text. The [framework catalog](../cpp/src/semantics/catalog.cpp)
  supplies known PyTorch module identities. The resolver follows aliases,
  relative imports, package re-exports, static wildcard exports, lexical
  bindings and transitive inheritance. C3 orders supplied bases; external
  types are nominal leaves. A known Module ancestor can coexist with an
  external mixin. Calls, subscripts, conditional expressions and bindings
  chosen by runtime branches produce dynamic bases; skip those classes and
  their descendants. Decorators and metaclasses remain source facts.
- `compile` lowers model methods and reachable helpers. It represents
  ordinary parameters, modules, buffers, static container slots and
  iteration over repeated blocks. `--library` adds module-level free
  functions. Unsupported Python suites and external calls become opaque
  terms with dependencies and source ranges. Python tensor syntax assumes
  standard tensor operators; this is static interpretation, not a claim
  about arbitrary operator overrides or the results of running user code.

## Reading the result

`-o FILE` saves a `proofline.source.v1` document; `--json` prints it.
The portable input to a second study is the **original** `program` plus
its file table and source declarations. Replaying a report reads that
input, not its derived metrics or proposed edits.

Older images may store a constructor option only in the initializer
body. The [image reader](../cpp/src/semantics/interchange.cpp) follows
stored call and assignment edges to recover it. In particular a saved
approximate GELU keeps its mode even when its original directory is
unavailable. A source-backed publication can additionally bind lexical
facts against the matching checkout.

- `program.models` owns members, including symbolic constructor defaults;
  `program.functions` owns the bodies. A term can produce an aggregate.
  `inputs` is ordered and preserves repetition. `dependencies` is for
  schedule-only edges. `alias`, `writes`, and `effect` express storage and
  execution behavior independently of dataflow. Blocks retain conditions,
  loop carries and exits; opaque operations keep host boundaries.
- `linkage.calls` identifies an edge by `(caller, site)`, with the receiver,
  symbolic and resolved targets, argument facts and location. A shared
  function has one summary. At two sites with shapes `[8,16]` and
  `[256,16]`, the shared axis can be `x_axis0` while the edges retain both
  actual sizes. There is no call-string dimension on program identity.
  Method symbols identify definitions. Field lookup follows the receiver:
  an inherited `Base.forward` selected through `Derived` uses the latter's
  members, including through a helper or a sequential slot. If several
  subclasses share that body, constructor state remains on each edge. A
  fresh study can choose a different receiver from the same saved image.
  A user-defined layer invoked inside a static sequence has its own
  invocation event. In that case `origin` identifies the outer call and
  `ordinal` identifies the child in its flattened step order. In C++,
  `edge.source_site()` gives the lexical origin for either form; `site`
  identifies the invocation event, not an array index.
  An indirect call can also have several `possible` edges. These preserve
  dependencies on reachable implementations, not a promise that every
  listed implementation runs. Filter on `possible` when counting static
  invocations, and use `origin` to group possible targets of a single call.
  Recursive calls stay edges. Select a model, qualified function or
  unambiguous suffix using `--entry`. Repeat `--input x=B,S,512:bf16` for
  other named tensors, or use positional shapes. Bind a member with
  `--member Projection.up=16,256:fp32`. On `link` and `optimize`, use
  `--bind B=8` to specialize the input dimensions for the query.
- `analysis.sites` holds equations keyed by function and term. `--bind`
  supplies dimension values for that study. A site is conditional on its
  path and constraints, not a sum over all branches, calls and iterations.
  [Work equations](expressions.md) distinguish missing work from zero.
- `optimization.functions` contains transformed instructions, inlining
  maps, edits, machine decisions and GPU choices. Use [the SSA guide](tensor-ir.md)
  to trace a replacement back through callers, helpers and source locations.
  A candidate grid describes placement, not a compiled binary or timing.
- `deployment.decisions` ties the selected implementation to the original
  symbol, location and reason. Read `deployment.changes` for the actual
  replacements, `companions` for generated modules, and `files` for files
  changed by publication. Competing regions can cover the same operation.
  The selected edits, rather than a concatenation of every SSA proposal,
  produce both outputs. See [the deployment guide](source-deployment.md).

## Other frontends

```python
from proofline.source import compile_files, from_ir, from_spec

document = compile_files(["examples/source_ir"])
linked = from_ir(document, stage="link", entry="Projection", inputs={"x": [256, 16]})
print(linked["linkage"]["calls"])

spec = {
    "name": "head",
    "inputs": {"x": {"shape": ["B", 16], "dtype": "fp32"}},
    "parameters": {"w": [16, 32]},
    "nodes": [{"name": "y", "op": "matmul", "inputs": ["x", "w"]}],
    "outputs": ["y"],
}
study = from_spec(spec, stage="analyze", bindings={"B": 4})
print(study["analysis"]["sites"][-1]["flops"])  # 4096
```

Model specs, traces and saved definitions can all be optimized without
source files. To publish edits, provide Python files or a source-backed
image together with the original checkout. Reopening a saved image for
export also reads the source to recover syntax and exact byte ranges.

Use `--from spec` with that JSON object. Types can have `shape`, `dtype`,
`device`, `layout`; a dimension list is shorthand. `null` rank differs from
the scalar shape `[]`. Named operands refer to earlier values. Nodes may
also name `attributes`, `effect`, `alias`, `writes` and `dependencies`.
Declare state in `parameters` or `buffers` and pass it as ordinary
operands. For example, a linear projection uses `[input, weight, bias]`
with weight shaped `[out, in]`; omit the bias operand for a biasless
projection. The [operator schema](../cpp/include/proofline/semantics/operators.hpp)
gives `linear`, `torch.nn.functional.linear`, `torch.nn.Linear` with
explicit state, and `aten.linear.default` the same computation. The
original target and effects remain available. An ATen `.out` overload
writes its destination; `vendor.linear` has its own contract.

`from_trace` accepts an existing `ComputeDAG`, a trace or a document
with `nodes` and optional `notes`. The latter also works with `--from trace`.
`attrs.input_parents` records operand positions, including repeated uses
and external slots. `parents` alone supplies dependencies, not an ordered
argument list. The [adapter](../cpp/python/application/source_exchange.cpp)
retains observed views, writes, inferred source metadata and explicit
outputs. A partial trace retains its observed prefix, `trace.scope=prefix`
and the host's error on the function. A trace describes the path that ran;
it cannot recover untaken branches. See [the interchange examples](../tests/source/test_exchange.py).

The [live trace adapter](../proofline/graph/metadata.py) records scalar
arguments using the dispatched [ATen schema](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md).
An observed `x + 2` gets a constant operand; a GELU approximation mode
is an option. Equal storage roots identify one input only when their
view geometry also agrees. A tuple-returning normalization can become
an ordinary layer normalization when only the first output is observed.
Readers of the saved mean or reciprocal standard deviation retain
distinct result slots.

Compare `program.functions[].terms` with the optimized function's
`computation.blocks` for a traced linear layer. The former can contain
an `addmm` with a transposed parameter and a folded view. The
[computational projection](../cpp/src/transformation/tensor_views.cpp)
recovers the leading axes when the observed dimensions, strides and
other uses agree. If the function already uses the computational form,
read its ordinary `blocks` instead. [Cross-frontend cases](../tests/source/test_operator_exchange.py)
exercise output views, shared weights, optional slots and detached replay.
