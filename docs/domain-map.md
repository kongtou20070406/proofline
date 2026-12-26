# Proofline domain map

Implemented context map · 2026-12-22 · migration from `6b2409a`.
The [architecture guide](architecture.md#context-and-dependency-boundaries)
links each context to its C++ service manifest and public contracts.
The [source export journey](source-export.md) exercises the boundaries. Terms follow [Evans](https://www.domainlanguage.com/ddd/reference/)
and [Fowler](https://martinfowler.com/bliki/BoundedContext.html).

**Mission.** Given a computation, an operating envelope and an objective,
explain the limiting resource, choose a realizable improvement and show
what supports that choice. Model authors, kernel engineers, operators and
experimentalists ask different questions about the same workload.

## 1. Bounded contexts: who can answer which question?

Each row is a language boundary. The last column names a decision that must
remain local even when a numerical algorithm is shared. The named outputs describe
the public concepts; individual wire protocols retain their own schemas.

| Context | Question and local vocabulary | Published result and authority |
|---|---|---|
| S — Program semantics | What must a replacement preserve? Values, aliases, effects, modes, source sites, input domain. | Region contract with observable exits, state and path assumptions. A complete sampled path is distinct from a universal input contract. |
| R — Resource characterization | What can a machine, fabric or store supply? Capacity, sustained rate, topology, validity envelope. | Versioned resource profile. Distinguish specification, assumption and calibrated rate. Pricing a rental belongs to deployment. |
| C — Performance modeling | What does this work demand and what limits it? Work, transfers, stages, critical path, bounds, resource programs. | Scoped estimate for a workload, target and execution model. Label lower bounds separately from predictions. |
| T — Program transformation | Which program should replace a region? Rewrite, equivalence contract, fusion, state mapping, source correspondence. | Replacement plan with preconditions, reference path and state mapping. Preserve all observable uses; use S as the authority for the original contract. |
| K — Kernel implementation | How can a region execute on a target? Tile, layout, workspace, launch, specialization domain. | Implementable variant with applicability predicate, resource demand and launch specification. A locally fast kernel is only a candidate for T. |
| D — Workload planning | Which system configuration meets the operating objective? Request mix, placement, parallel layout, memory budget, SLO, price. | Feasible deployment or training configuration and trade-offs, scoped to a scenario. D owns the user-facing objective and population. |
| E — Experimental evidence | What actually happened, and which claims are comparable? Paired run, trace events, residual, calibration, uncertainty. | Observations, comparison and proposed calibration. Preserve prior measurements and produce new revisions rather than editing history. |

**Boundary decisions.** Keep inference and training as distinct modules in D:
both assign work to a fleet under capacity and communication constraints,
but own different service and training objectives. Keep the general
[resource language](program.md) in C: checkpoint writes and tensor work
share resource accounting, not tensor semantics. Keep algorithm discovery
in T, where a new mathematical candidate needs an equivalence or error
contract. Keep target-specific applicability in K, variant portfolio choice
in T and mechanical dispatch in the runtime adapter. A data-dependent branch
belongs to S even if T specializes both arms. A runtime with independently
managed online policy and rollout state would warrant a fresh boundary review.

For the [native source compiler](physical-planning.md), S exposes both
invocation effects and tensor computations. T plans physical alternatives
on the latter, and K supplies implementations. Only the source realization
adapter receives syntax trees. A producer ID can own multiple source
occurrences; a container span can own several producers.

## 2. Problem space: subdomains and supporting knowledge

| Core subdomain | Supporting subdomains | Principal contexts |
|---|---|---|
| Explain and predict performance | Workload characterization, hardware characterization, accounting conventions, calibration | C with S, R, E |
| Synthesize realizable implementations | Program semantics, legal rewrites, approximation contracts, target capabilities, experimental comparison | T and K with S, R, C, E |
| Plan system configurations | Model structures, fleet topology, workload distributions, service objectives and tariffs | D with R, C, E |

Evidence and calibration are shared supporting expertise with their own
language. Generic capabilities include document parsing, artifact storage,
serialization and rendering. Generic graph, numerical and search algorithms
are implementation tools; each consuming domain owns its feasibility rules,
ordering and interpretation of ties. A core capability can also supply
another core capability. A subdomain describes a problem, whereas a context
bounds one consistent model of that problem.

## 3. Context map and translations

An arrow below means supplier → consumer of published facts. It describes
knowledge transfer rather than import direction or execution order.

| Supplier → consumer | Published facts | Translation at the consumer |
|---|---|---|
| S → C, T | Region contract, shape scope, effects, origins | C projects to work and traffic; T retains references to all observable uses. |
| R → C, K, D | Resource profile revision | Select rates, launch constraints or placement capacities in the local vocabulary. |
| S → K; K → T | Region signature; admissible variants | K matches backend capabilities; T composes variants and the original path. |
| C → K, T, D | Cost assessment with scope and assumptions | Local selector compares schedules, whole rewrites or fleet configurations respectively. |
| E → R, C, T, K, D | Versioned observations and fit summaries | R may adopt rates in a new profile; other consumers bind compatible evidence to explicit scenarios. |

For a candidate evaluation the application translates a kernel schedule or
placement into C's work description and requests an assessment. C never
needs to import the consumer's planner. The same applies to a measurement
request: E receives executable handles and experiment conditions, not
compiler internals. Snapshot inputs per study; calibration changes the
next snapshot. Keep the shared vocabulary small: dimensioned quantities,
identity and revision references. Even a duration needs a local role.

| Ambiguous word | Distinct meanings to preserve |
|---|---|
| Graph | S: values/effects; C: resource dependencies; T: rewrite regions; D: device topology from R. |
| Trace | S: one captured computation path; E: recorded execution events. |
| Cost | C: estimated resource use or time; K: local schedule score; D: price per useful output; E: observed time. |
| Plan | T: program replacement; K: launch schedule; D: placement and operating policy. |
| Guard | S: source branch condition; K: applicability; T: priority among valid alternatives. |

## 4. Layered architecture inside each context

Use an in-process modular monolith. Boundaries are semantic, not RPCs.
Expose context contracts; keep framework and report types at the edges.

| Layer | Responsibility | Example: optimized source |
|---|---|---|
| Interface | Parse external requests and present results | CLI, Python, C++ or MCP request; render a diff and explanation. |
| Application | Coordinate a use case and its snapshots, invoke published contracts, arrange I/O | Capture, request candidates, price, select, emit and replay. |
| Domain | Own decisions and invariants with local types | T composes rewrites; K checks feasibility; C accounts for work. |
| Infrastructure | Implement required ports and framework translations | FX and ATen adapters, source editing, Triton launch, profiling, storage. |

Source dependencies run interface → application → domain. Infrastructure
implements inward-facing ports; assembly binds concrete adapters. Keep
cross-context coordination in the application and decision rules in their
own domains. The domain can be a pure library. Use direct typed calls for
in-process computations, not a repository or event bus per operation.
Python/C++ placement is orthogonal to layers.

## 5. Exercise the boundaries

- [check](graph.md): S captures a path, R supplies a device, C prices it.
  An incomplete trace is diagnostic evidence, not a whole-program estimate.
- [solve](program.md): C prices a user resource program, optionally taking
  R profiles. A storage-only question never requires a tensor model.
- [optimize](compiler.md): S describes uses; T proposes regional replacements;
  K offers variants; C prices composed candidates; T chooses. The [source backend](source-export.md)
  renders the chosen edits. For a conditional RMSNorm, the
  original predicate and kernel guard are evaluated at different sites.
- [source optimize](source-deployment.md): S supplies source locations and
  operand identities across files. T compares the [GPU alternatives](graph-fusion.md)
  and framework operations for each region. Source edits that change a
  producer and its consumers travel together. The publisher uses the same
  revision for the edited project and the patch.
- [fit](serving.md) / [cluster](fleet.md): D describes demand and layouts,
  consumes R and C, and ranks by its own objective. Changing a rental tariff
  changes D's ranking, not the kernel schedule or measured throughput.
- [bench](experiments.md) / [gap](evidence.md): E compares implementation
  identities under matched conditions. Calibration can create a new R profile;
  old predictions retain their input revision.

**Shared algorithm, local decision.** The [blueprint partitioner](../proofline/compiler/fusion/partition.py)
and [FX partitioner](../proofline/compiler/lowering/partition.py) both need
acyclic contraction. They share a [graph primitive](../cpp/src/foundation/contraction.cpp)
and [partition solver](../cpp/src/transformation/partition.cpp). T decides whether grouping
preserves the program; K decides whether the backend can realize it. A
legal analytical fusion can remain hypothetical when K has no implementation.
Keep this distinction in published results, even if both use one C++ library.

## 6. Application boundary: native use cases, host adapters

Proofline uses a [service layer](https://martinfowler.com/eaaCatalog/serviceLayer.html)
at the library boundary. Tactical patterns are optional. The application
service is the unit exposed by the C++ SDK and reused by language bindings.
Keep each use case with the context responsible for its outcome. Cross-context
workflows consume published results; only a genuinely composite outcome
warrants its own coordinator. A context need not have four physical packages.

- The [C++ engine](../cpp/include/proofline/application/engine.hpp) pins a
  physical resource profile. It composes analysis, deployment, schedule and
  compilation use cases. Batch compilation provides cancellation and progress
  at workload boundaries. Domain services own legality, ranking, numerical
  meaning and evidence comparability.
- The [native source application](../cpp/include/proofline/application/source.hpp)
  works on definitions rather than sampled paths. S owns Python binding,
  the model index, typed operand and effect identities, source ranges and
  the symbolic call graph. C projects these facts into per-site work
  equations. T builds a separate replacement SSA, recording origin sets
  and candidate launch boundaries. Realizing a candidate belongs to K;
  performance observations belong to E. A root, an input shape or an
  optimization policy is a study parameter, never part of a symbol's identity.
- For [autoregressive generation](source-decode.md#what-belongs-to-the-compiler-the-request-and-the-service),
  S describes the loop and the prefix dependencies. T compares recomputation
  with reuse and chooses the cache layout and one-token implementation.
  The published program owns the state of a single invocation. Scheduling
  a live population of requests, including sharing physical pages or
  cancelling work, belongs to the serving runtime. The compiler session
  retains source facts across queries, never a request's tensors.
- The [Python SDK](../proofline/sdk.py) pins host configuration and device
  records, invokes the framework and binds native results. CLI and MCP share
  [host adapters](../proofline/host). A generated artifact's identity includes
  its source revisions, settings, physical target and implementation.
- Infrastructure is a role, not a single language. Use native adapters for
  native resources. The host retains framework objects, Python model
  execution, live method binding and Python-based timing. The static path
  uses a [native publisher](../cpp/include/proofline/application/source_publication.hpp)
  for project files and patches. A prepared native
  request carries typed facts and opaque source IDs. Keep the corresponding
  live object map with its originating host.
- A pure use case such as solving an already linked resource program is
  a direct native call. For live-model optimization, capture once in the host, submit
  a region batch, then materialize the chosen plan in that host. For tuning,
  a native session issues a batch of trial requests and accepts observations
  keyed by session, trial and implementation revision. Resume from the last
  accepted batch; deduplicate retries. The host runs trials, the session
  advances the workflow, and the domain chooses what to try.
- Preserve [CLI/MCP check and diff](../proofline/host/analysis.py)
  request conventions and [compiled solve](../proofline/engine/program.py)
  results at the edge. Both languages consume the same native results for
  identical prepared facts; presentation and publication belong to the host. A C++ caller can supply a prepared program directly;
  loading a Python factory requires a compatible host.
