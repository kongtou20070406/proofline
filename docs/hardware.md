# Hardware as data

The [configuration language](configuration.md) separates four questions:

1. What can one device sustain? [Devices](../proofline/config/data/devices.json)
   supply rates, capacities, timing assumptions and price.
2. How is each tensor stored and executed? [Formats](../proofline/config/data/formats.json)
   declare storage, activation width, tracing dtype and an ordered throughput policy.
3. What can one block or warp use? [Architecture templates](../proofline/config/data/architectures.json)
   supply instruction shapes, register allocation and memory limits.
4. Which assumptions should a study use? [Microarchitecture policies](../proofline/config/data/microarch.json)
   assign work to tensor, scalar and special-function units and specify fusion, tile,
   spill and wave assumptions.

The C++ [hardware](../cpp/include/proofline/hardware.hpp),
[occupancy](../cpp/include/proofline/occupancy.hpp) and
[microarchitecture](../cpp/include/proofline/microarch.hpp) components evaluate
these inputs. They contain no GPU preset table. Architecture and instruction
names are model inputs, not evidence that a CUDA compiler accepts an instruction.

## Published physical profile (2026-12-22)

The resource context publishes two complementary views. A
[ResourceProfile](../cpp/include/proofline/resources/profile.hpp) resolves
equipment capacities, timings and throughput channels for a particular format
policy. The [effective architecture](../cpp/include/proofline/resources/capability.hpp)
selects an ISA template, resolves instruction eligibility and applies the
device's shared-memory and register carveouts. This split allows a fitted
throughput model to describe devices with only partial ISA information. For
example, SM occupancy consumes a [register count and a shared-memory
budget](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/02-basics/writing-cuda-kernels.html);
a [hierarchical Roofline study](https://arxiv.org/abs/2009.05257) needs
rates for the relevant precision and memory level. Separate inputs keep a
per-format measurement distinct from instruction availability.

```python
from dataclasses import replace
from proofline import GPU_PRESETS, compile_microarch, dag_from_op

device = GPU_PRESETS["h100"]
profile = device.resource_profile()
print(profile.source, profile.revision(), profile.peak_flops("bf16"))

repriced = replace(device, hourly_usd=1.25)
assert repriced.resource_profile().revision() == profile.revision()
plan = compile_microarch(dag_from_op("gemm", M=256, N=1024, K=768))
rows = plan.sweep([device, GPU_PRESETS["v100"]], dtype="bf16")
print([(row["effective_tc_dtype"], row["dominant_wall"]) for row in rows])
```

The Python device is the public input record. A profile pins resolved facts
in C++: capacities are bytes, bandwidths bytes/s and delays seconds. A profile
survives a policy scope change. Calling `device.resource_profile()` in the
new scope uses the new policy. The format spelling accepted by a native
profile is a normalized format name or alias. The Python `GPU.peak_flops`
adapter also handles PyTorch dtype objects. Catalog and standalone profile
sources describe the origin of the input record; individual fields can still
be assumptions or inherited defaults.

The revision is a stable diagnostic tag for physical properties and effective
format rates, including sparse variants and storage widths. Display labels,
source and rental prices do not affect it. Preserve the active architecture,
workload and execution policy alongside it to reproduce an analysis. A match
of physical revisions alone does not establish experimental comparability.

C++ clients can use [builtin_target](../cpp/include/proofline/resources/catalog.hpp)
or supply a `Device` and `FormatPolicy`. For ISA resolution use
`match_architecture(device, listed).resolve(device, specification)` with a
`DeviceArchitecture` and the selected `ArchitectureTemplate`; use the
returned `limits(regfile_per_sm_kb)` and
`isa.lookup(spelling, canonical_format)` for occupancy and matrix instruction
queries. Both views keep economic decisions in the deployment context.

The standalone [built-in architecture resolver](../cpp/include/proofline/resources/architecture.hpp)
loads the relevant shipped ISA lazily. Its build-time projection follows
parent records, including individual instruction overrides and aliases. The
same resolver accepts a modified physical profile to model a different
carveout while retaining the shipped ISA.

```cpp
#include <proofline/resources/architecture.hpp>
#include <proofline/resources/catalog.hpp>

using namespace proofline::resources;

const ResourceProfile& gpu = builtin_target("h100");
const BuiltinArchitecture arch = builtin_architecture(gpu);
const proofline::occupancy::Limits limits = arch.limits(gpu);
const Instruction bf16 = arch.isa.lookup("bf16", "bf16");
```

The performance context consumes these facts using
[model_stages](../cpp/include/proofline/performance/stage_fusion.hpp) and
[compare_hardware](../cpp/include/proofline/performance/silicon.hpp).
The former computes analytical stages, stage work by execution unit and the
original-node to stage map. The Python projection keeps observable tensor
outputs distinct even when their producers share one stage. This is a cost
model, not permission to rewrite a program. The latter evaluates a whole
target batch and selects each dominant wall. `CompiledMicroarch.sweep`
replays a fixed graph, whereas `compare_hardware(model, ...)` captures a
separate graph per target to preserve target-specific tile traffic.

See the [physical profile and projection journeys](../tests/hardware/test_effective_profiles.py)
and [capability tests](../tests/hardware/test_capability.py). A local CPU
comparison against 6b2409a used all shipped devices, GEMM M=256 N=1024 K=768,
FP32, FP4, BF16, FP8, INT8 and FP16 in forward and train modes. The 456
microarchitecture reports and dense/sparse rate queries retained their
serialized values. A separate native/Python projection comparison covered
38 shipped profiles × BF16, FP32, FP8, INT4, NVFP4 and W4A16. All 228
pairs agreed on architecture, vendor, warp/CTA limits, shared-memory size
and bank geometry, async and matrix features, DRAM latency and MMA shape.

## Example: compare a hypothetical chip against a measured baseline

Save this overlay as `study.toml`. The values are illustrative.

```toml
[catalogs.architectures.lab]
extends = "sm90"
max_ctas_per_sm = 24
max_smem_per_cta_kb = 160.0
mma_atoms = {lab6 = ["lab.mma", 16, 8, 32]}

[catalogs.devices.lab]
extends = "h100"
name = "Lab prototype"
arch = "lab"
BW = 2.8e12
hourly_usd = 2.5
format_rates = {lab6 = 1.15e15}

[catalogs.formats.lab6]
storage_bytes = 0.78125
activation_bytes = 2
trace_dtype = "fp16"
packed = true
rates = [{source = "F_fp8", requires = "supports_fp8"}, {source = "F"}]

[defaults.microarch]
policy = "research"

[catalogs.microarch.research]
extends = "policy"
split_depth = 8192
usable_fraction = 0.8
kind_mix = {custom_op = [0.1, 0.2, 0.7]}
```

```bash
proofline config validate study.toml
proofline config show study.toml --catalog devices --entry lab
proofline --config study.toml check 'torch.nn:Linear(512,512)' --input 128,512 --gpu lab --dtype lab6 --json
```

```python
from proofline import (
    GPU_PRESETS, CompiledMicroarch, compile_microarch, dag_from_op,
    get_arch_capability, use_config,
)

with use_config("study.toml"):
    assert get_arch_capability(GPU_PRESETS["lab"]).mma_atom("lab6") == ("lab.mma", 16, 8, 32)
    assert GPU_PRESETS["lab"].peak_flops("lab6") == 1.15e15
    plan: CompiledMicroarch = compile_microarch(dag_from_op("gemm", M=1024, N=1024, K=4096))
    for key in ("rtx5090_measured", "lab"):
        print(key, plan.evaluate(GPU_PRESETS[key], dtype="bf16")["wave_efficiency"])
```

The compiled plan captures graph costs, fused stages and the active policy.
Reusing it across targets changes machine parameters while preserving that
graph. Rebuild the graph for a different input shape, tracing precision, or
tracing-time tile budget. A new overlay creates its own rate and occupancy
caches. An existing compiled plan retains its snapshot.

### Input conventions

The [construction defaults](../proofline/config/data/defaults/hardware.json)
apply when a Python constructor, a named device or a standalone profile
leaves a field unspecified. For example:

```toml
[defaults.hardware]
vram_gb = 24
hourly_usd = 1.5
smem_per_sm_kb = 96

[defaults.custom_device]
bandwidth_bps = 8.0e11
tau_eager = 6.0e-6

[defaults.analysis]
dtype = "fp32"
```

In this scope, `GPU("draft", 1e14, 8e11, 6e-6)`, a minimal profile, and
`custom_device("draft", 1e14)` share the same memory and price assumptions.
`Cost("copy", 0, 4096, 1)` uses FP32. An existing H100 preset retains its
declared capacity. A raw GPU uses `hardware.tau_graph`; the convenience
constructor retains its own `custom_device.tau_graph` convention. A profile
or named device with a missing graph step estimates it from the supplied eager
step via the backend's calibration policy. Explicit fields override defaults,
including zero timings. Pickled devices, costs and ISA capabilities retain
their resolved values when read in another scope.

* A named device inherits one row via `extends`, or specifies positive `F`
  (FLOP/s), `BW` (bytes/s), and nonnegative `tau_eager` or `t` (seconds).
  Zero launch cost is a valid idealization. `tau_graph` uses the same units.
  Supply `vram_gb` in GiB and `hourly_usd` per device for serving comparisons.
  The legacy defaults of 80 GiB and zero price are modeling assumptions.
  Fields ending in `_gbs` use decimal GB/s; sizes ending in `_kb` use KiB.
* `formats.NAME.rates` selects the first available source whose optional
  capability flag is true, multiplies by `scale` and an optional device
  `multiplier`, and optionally floors the result at `F` (`floor_at_base`).
  The fallback is `F`. Device `format_rates` entries override dense rates before
  sparse acceleration. Aliases identify layouts for costing. An ISA catalog
  can distinguish the exact encoding separately, e.g. E4M3 versus E5M2.
* Widths include any stored scale bytes. For example, 6 bits plus an 8-bit
  scale per 32 values costs 0.78125 bytes/value. See the [OCP MX specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).
  Serving-specific KV and quantization choices live in a [separate policy](../proofline/config/data/quantization.json).
* Use `extends = "generic"` for a new ISA. Its `mma_atoms` map has values
  `[instruction, m, n, k]`; `mma_aliases` and `dequant_order` describe alternate
  spellings and fallback choices. With a known `arch`, a device can inherit
  its vendor, per-SM capacity and precision support from the ISA. Explicit
  device fields take precedence, e.g. for a backend that only implements a
  subset of available instructions. Occupancy rounds allocations to the
  architecture's register and shared-memory quanta before counting blocks.
  The same C++ mechanism evaluates individual requests and schedule candidates.
  See [CUDA occupancy guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#occupancy)
  and [register file utilization](https://research.nvidia.com/publication/2018-09_software-directed-techniques-improved-gpu-register-file-utilization).
* Each `kind_mix` row contains tensor, ALU and SFU work fractions summing to
  one. The solver models partially filled waves, matrix-array dimensions,
  synchronization, residency and spill traffic. See [matrix multiplication
  performance](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/).

## Calibration and compatibility

`proofline calibrate --measure --out device.json` records measurements.
`proofline calibrate --inspect device.json` reads and validates a profile.

The Python entry points accept either positional `dev` or keyword `device`:

```python
from proofline.hardware.measure_machine import measure, measure_bandwidth_hierarchy

profile = measure(device="cuda:0", n=4096, extended=True, include_hierarchy=True)
hier = measure_bandwidth_hierarchy(device="cuda:0", include_cold=True)
```

Passing a sub-16-bit `dtype=` hint (for example `dtype="fp8"`) to `measure()`
enables the `--extended` probe set automatically.

For multi-GPU PCIe Gen 3 links without NVLink, [interconnects](../proofline/config/data/interconnects.json)
distinguishes `pcie3_p2p` (direct peer-to-peer / custom low-latency P2P transport,
12.5 GB/s unidirectional, 6.5 us fabric + 3.5 us barrier) from `pcie3_nccl`
(stock NCCL ring over PCIe 3.0 / PHB host bridge, 6.62 GB/s unidirectional,
130 us fabric + 14 us barrier, matching measured 2xV100 PCIe/PHB collectives).

On NVIDIA GPUs, `proofline calibrate --measure --device cuda --extended --out device.json`
probes TF32, FP64, INT8, MXFP8, MXFP4 and NVFP4. The `format_rates` field
includes only successful measurements, omitting formats unsupported by the
GPU or runtime. The probes time GEMM on prepacked inputs, not quantization.

The [measurement catalog](../proofline/config/data/calibration.json) controls
problem sizes, timing windows, iteration counts and graph replay heuristics.
Each backend has its own sample budget. For example, to change the CPU copy
working set and measure it with more repetitions:

```toml
[catalogs.calibration.cpu]
vector_elements = 16777216
warmup_iterations = 4
repetitions = 5
bandwidth_repetitions = 7
```

The CPU copy reads and writes FP16, so this setting transfers 64 MiB per pass.
Use `calibrate --measure --device cpu` without `--n` for the configured
working set. The explicit `--n` shortcut retains the legacy CPU sizing rule.
On discrete accelerators, `transfer_elements`, `transfer_iterations` and
`transfer_repetitions` control the separate host-to-device probe. CUDA's
Triton timing path uses `triton_warmup_ms` and `triton_min_repeat_ms` in
milliseconds; CUDA graph replay uses its own iteration and repetition counts.

The [Apple topology catalog](../proofline/config/data/apple_topology.json)
supplies fallback counts for partial MPS measurements. A device file can
also use `{"extends":"h100","BW":2.8e12,"hourly_usd":2.5}` as a small overlay.
Pass it with `--gpu device.json`; a standalone profile is distinct from an
application configuration document.

Known device names win over package profile filenames without extensions.
For example, `apple-m4-pro` selects the specification, `apple-m4-pro.json`
the bundled measurement, and `apple_m4_pro_measured` the curated preset.
Standalone files accept extra telemetry; named device rows diagnose unknown
keys. Loading supports pre-1.4.1 decimal-GB measurements with
`vram_detected=true` and no unit. Saved profiles retain hardware fields,
capability flags, format rates, hourly cost, fit intercept and category prices.

`fit_simple` fits overhead beyond the compute/memory lower bound as a
per-operation slope plus an intercept. `fit_category` groups ATen names using
the [ordered category rules](../proofline/config/data/calibration_rules.json)
and estimates nonnegative coefficients using a native
[Lawson–Hanson active-set solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html).
For correlated categories, compare residuals instead of individual coefficients.
The fitting API requires neither SciPy nor PyTorch.

## Migration measurements (2026-12-22)

Reference: `29fd769`; Linux x86-64, CPython 3.13, GCC 14, release build.
These are local CPU analysis times, not predicted or measured GPU speedups.

| Workload | Original | Native-backed | Reusable native plan |
|---|---:|---:|---:|
| Stable ranking, 4,096 mixed-precision candidates | 39.0 ms | 8.06 ms | — |
| 10,240 occupancy reports | 242.8 ms | 153.4 ms | 9.62 ms for raw limits only |
| 352-node repeated transformer graph | 10.79 ms | 7.49 ms | 0.069 ms |

Median process CPU times on a shared machine. Ranking used nine groups of
eight evaluations (seed 127, 16 formats, `rtx5090_measured`). Occupancy used
seven passes over 1–256 registers/thread, 64/128/256/512 threads and ten
shared-memory sizes between 0 and 96 KiB. The transformer repeated the
`examples.quickstart_models` block trace at shape 1×256×512 in BF16 32 times,
H100, five groups of 24 evaluations; timings exclude tracing. The reusable
plan excludes graph conversion and stage fusion. The comparisons covered
all 38 device presets, 15,876 occupancy reports, and 912 stage-model reports.
For calibration, 840 seeded dense, sparse and collinear input matrices
with 1–1,000 observations and nine coefficients (NumPy seed 20261222) matched SciPy 1.15.3 NNLS
residual norms within 1e-10 of the target-vector norm.

Executable contracts: [catalogs](../tests/hardware/test_catalogs.py),
[occupancy](../tests/hardware/test_occupancy.py),
[microarchitecture](../tests/hardware/test_microarch.py),
[calibration](../tests/hardware/test_calibration.py).
