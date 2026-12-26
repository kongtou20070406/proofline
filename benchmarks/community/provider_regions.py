"""Compare offline source exports, native PyTorch and Inductor on one CUDA device."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import triton
from torch import Tensor, nn
from torch.nn import functional as F
from torch.profiler import ProfilerActivity, profile

from .compare_metrics import balanced_orders, gpu_phase, ratio
from .provider_exports import ROOT, digest

Record = dict[str, Any]
Inputs = tuple[Tensor, ...]
Runner = Callable[..., Tensor]
SEED: int = 6524327
FORMATS: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def load(folder: Path) -> nn.Module:
    path: Path = folder / "region.py"
    key: str = "bench_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec: Any = importlib.util.spec_from_file_location(key, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module: Any = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module.Region().eval()


def errors(sample: Tensor, expected: Tensor, dtype: str) -> Record:
    actual: Tensor = sample.float()
    reference: Tensor = expected.float()
    if sample.shape != expected.shape or sample.dtype != expected.dtype:
        raise ValueError(
            f"{sample.shape}/{sample.dtype} vs {expected.shape}/{expected.dtype}"
        )
    atol: float = {"fp32": 1.0e-4, "fp16": 6.0e-3, "bf16": 5.0e-2}[dtype]
    rtol: float = {"fp32": 1.0e-4, "fp16": 5.0e-3, "bf16": 3.0e-2}[dtype]
    torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
    return {
        "abs_max": float((actual - reference).abs().max()),
        "atol": atol,
        "rtol": rtol,
    }


def activities(fn: Callable[[], Any], margin: float) -> Counter[str]:
    # WSL2 CUPTI can drop the first long kernel at a capture boundary.
    # Leave margins for clock alignment, outside the timed samples.
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        time.sleep(margin)
        fn()
        torch.cuda.synchronize()
        time.sleep(margin)
    names: Counter[str] = Counter(
        e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA
    )
    if not names:
        raise RuntimeError("CUPTI returned no device activity")
    return names


def capture(
    fn: Runner, data: list[Inputs], iterations: int
) -> tuple[torch.cuda.CUDAGraph, Tensor]:
    # One external graph per arm; inputs alternate between fresh addresses.
    # The code is already warm, and internal graph replay is disabled.
    for args in data:
        fn(*args)
    torch.cuda.synchronize()
    graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
    result: Tensor
    graph.capture_begin()
    try:
        for i in range(iterations):
            result = fn(*data[i % len(data)])
    finally:
        graph.capture_end()
    graph.replay()
    torch.cuda.synchronize()
    return graph, result


def reduce_samples(samples: dict[str, list[float]], matched: str) -> Record:
    blocks: int = len(samples["eager"]) // len(samples)
    draws: np.ndarray = np.random.default_rng(SEED).integers(
        blocks, size=(5000, blocks)
    )
    controls: set[str] = {matched, "eager", "inductor"}.intersection(samples)
    return {
        label: {
            "median": statistics.median(obs),
            "us": obs,
            "speedup": {
                name: ratio(samples[name], obs, draws) for name in sorted(controls)
            },
        }
        for label, obs in samples.items()
    }


def bench(
    calls: dict[str, Runner],
    data: list[Inputs],
    references: list[Tensor],
    case: Record,
    rounds: int,
) -> Record:
    m: int
    n: int
    k: int
    m, n, k = case["shape"]
    # Large products already saturate the device for a single call. Unroll
    # small cases so graph submissions and event markers are amortized.
    flop: float = float(2 * m * n * k)
    reps: int = max(2, min(32, int(1.0e9 / max(flop, m * n * 180.0))))
    reps = max(1, reps // len(data)) * len(data)
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    retain: dict[str, Tensor] = {}
    checks: Record = {}
    for lane, fn in calls.items():
        graphs[lane], retain[lane] = capture(fn, data, reps)
        checks[lane] = errors(
            retain[lane], references[(reps - 1) % len(data)], case["dtype"]
        )
    order: list[list[str]] = balanced_orders(
        list(calls), math.ceil(rounds / len(calls)), SEED
    )
    graph_us: dict[str, list[float]] = {k: [] for k in calls}
    host_us: dict[str, list[float]] = {k: [] for k in calls}
    events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = [
        (
            lane,
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for block in order
        for lane in block
    ]
    # Allocate all event handles before recording. Keep work enqueued between
    # samples so CPU wake-up latency cannot starve the device between markers.
    for _, before, after in events:
        before.record()
        after.record()
    for _ in range(3):
        for graph in graphs.values():
            graph.replay()
    for lane, before, after in events:
        graphs[lane].replay()
        before.record()
        graphs[lane].replay()
        after.record()
    torch.cuda.synchronize()
    for lane, before, after in events:
        graph_us[lane].append(before.elapsed_time(after) * 1000.0 / reps)
    # Separately measure the warmed API through the actual Python wrappers.
    # Synchronize once per timed batch; this is throughput, not per-call latency.
    for block in order:
        for lane in block:
            call: Runner = calls[lane]
            torch.cuda.synchronize()
            started: int = time.perf_counter_ns()
            for i in range(reps):
                call(*data[i % len(data)])
            torch.cuda.synchronize()
            host_us[lane].append((time.perf_counter_ns() - started) / (1000.0 * reps))
    # Reduced-precision GELU rounds at a different boundary in cuBLASLt.
    # Record that extra timing, but compare the generated code with eager.
    matched: str = "packed" if "packed" in calls else "eager"
    if "aten" in calls and (case["kind"] == "rhs" or case["dtype"] == "fp32"):
        matched = "aten"
    return {
        "matched": matched,
        "graph_checks": checks,
        "reps": reps,
        "rounds": len(order),
        "order": order,
        "device_us": reduce_samples(graph_us, matched),
        "direct_us": reduce_samples(host_us, matched),
        "graph_traces": {
            lane: activities(g.replay, 0.03 if flop >= 1e9 else 0.0)
            for lane, g in graphs.items()
        },
    }


def library(
    kind: str, original: nn.Module, inputs: Inputs
) -> tuple[str, Runner] | None:
    if kind == "gelu" and hasattr(torch, "_addmm_activation"):
        weight: Tensor = original.proj.weight
        bias: Tensor = original.proj.bias

        def epilogue(x: Tensor) -> Tensor:
            return torch._addmm_activation(bias, x, weight.t(), use_gelu=True)

        return "aten", epilogue
    if kind == "rhs" and hasattr(torch, "_addmm_activation"):
        # A persistent zero bias makes matmul -> ReLU expressible through
        # stock ATen's addmm epilogue, without transposing the RHS layout.
        zero: Tensor = inputs[1].new_zeros((inputs[1].shape[-1],))

        def epilogue_relu(x: Tensor, rhs: Tensor) -> Tensor:
            return torch._addmm_activation(zero, x, rhs, use_gelu=False)

        return "aten", epilogue_relu
    if kind == "gate":
        # A stock packed weight is a persistent model snapshot, just as
        # for the exported joint gate. Its materialization is outside timing.
        pair: Tensor = torch.cat((original.gate.weight, original.up.weight))
        down: Tensor = original.down.weight

        def packed(x: Tensor) -> Tensor:
            g: Tensor
            u: Tensor
            g, u = F.linear(x, pair).chunk(2, dim=-1)
            return F.linear(F.silu(g) * u, down)

        return "packed", packed
    return None


def observe(
    row: Record,
    candidates: dict[str, Record],
    rounds: int,
    inductor: bool,
    addresses: int,
) -> Record:
    label: str = row["case"]
    dtype: torch.dtype = FORMATS[row["dtype"]]
    seed: int = SEED + int(hashlib.sha256(label.encode()).hexdigest()[:7], 16)
    torch.manual_seed(seed)
    first: str = next(iter(candidates))
    # Construct parameters as normal versioned tensors; only evaluation
    # takes place in inference mode, just like loading a trained model.
    with torch.inference_mode(False):
        original: nn.Module = load(ROOT / first / label / "eager").to(
            device="cuda", dtype=dtype
        )
    calls: dict[str, Runner] = {"eager": original}
    aliases: dict[str, str] = {}
    artifacts: dict[str, str] = {row["eager_hash"]: "eager"}
    plans: Record = {}
    for build, manifest in candidates.items():
        case: Record = manifest[label]
        assert row["eager_hash"] == case["eager_hash"]
        for route, doc in case["arms"].items():
            arm: str = f"{build}.{route}"
            path: Path = ROOT / build / label / route
            checksum: str = digest(path)
            assert checksum == doc["hash"], (path, checksum)
            plans[arm] = {
                "hash": checksum,
                "choices": doc["choices"],
                "regions": len(doc["regions"]),
            }
            if checksum in artifacts:
                aliases[arm] = artifacts[checksum]
                continue
            artifacts[checksum] = arm
            with torch.inference_mode(False):
                model: nn.Module = load(path)
                model.load_state_dict(original.state_dict(), strict=True, assign=True)
            calls[arm] = model
    data: list[Inputs] = [
        tuple(
            torch.randn(shape, dtype=dtype, device="cuda")
            for shape in row["inputs"].values()
        )
        for _ in range(addresses)
    ]
    if row["kind"] == "rhs":
        for args in data:
            args[1].mul_(1.0 / math.sqrt(row["shape"][2]))
    ctrl: tuple[str, Runner] | None = library(row["kind"], original, data[0])
    if ctrl:
        calls[ctrl[0]] = ctrl[1]
    if row["kind"] == "rhs" and ctrl:

        def transient_zero(x: Tensor, rhs: Tensor) -> Tensor:
            zero: Tensor = rhs.new_zeros((rhs.shape[-1],))
            return torch._addmm_activation(zero, x, rhs, use_gelu=False)

        calls["transient"] = transient_zero
    references: list[Tensor] = [original(*args) for args in data]
    torch.cuda.synchronize()
    if inductor:
        calls["inductor"] = torch.compile(
            original, backend="inductor", fullgraph=True, dynamic=False
        )
        calls["inductor"](*data[0])
    # Inspect the binaries loaded by the actual exported modules, not an
    # offline reconstruction. Remove the observer before capture and timing.
    loaded: Record = {}
    jit: Any = triton.runtime.jit.JITFunction
    execute: Any = jit.run

    def observe_launch(kernel: Any, *args: Any, **kw: Any) -> Any:
        image: Any = execute(kernel, *args, **kw)
        if kernel.__name__.startswith("_kernel_") and image is not None:
            image_id: str = hashlib.sha256(image.asm["cubin"]).hexdigest()
            path: Path = ROOT / "images"
            path.mkdir(exist_ok=True, parents=True)
            (path / f"{image_id}.cubin").write_bytes(image.asm["cubin"])
            loaded.setdefault(lane, []).append(
                {
                    "kernel": kernel.__name__,
                    "regs": image.n_regs,
                    "local_bytes": image.n_spills * 4,
                    "shared_bytes": image.metadata.shared,
                    "num_warps": image.metadata.num_warps,
                    "num_stages": image.metadata.num_stages,
                    "block": kw.get("BLOCK"),
                    "cubin_sha256": image_id,
                }
            )
        return image

    checks: Record = {}
    with patch.object(jit, "run", observe_launch):
        for lane, fn in calls.items():
            checks[lane] = [
                errors(fn(*args), ref, row["dtype"])
                for args, ref in zip(data, references)
            ]
    timing: Record = bench(calls, data, references, row, rounds)
    traces: Record = {}
    for lane, fn in calls.items():
        margin: float = 0.03 if 2 * math.prod(row["shape"]) >= 1e9 else 0.0
        kernels: Counter[str] = activities(partial(fn, *data[0]), margin)
        replay: Counter[str] = timing["graph_traces"][lane]
        generated: int = sum(
            v
            for k, v in kernels.items()
            if "_kernel_k" in k or k == "region" or k.startswith("region(")
        )
        traces[lane] = {
            "kernels": kernels,
            "generated": generated,
            "matches_replay": replay
            == {k: n * timing["reps"] for k, n in kernels.items()},
        }
    return {
        "case": label,
        "kind": row["kind"],
        "shape": row["shape"],
        "dtype": row["dtype"],
        "seed": seed,
        "inputs": row["inputs"],
        "plans": plans,
        "aliases": aliases,
        "checks": checks,
        "traces": traces,
        "loaded": loaded,
        **timing,
    }


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", default="trial")
    parser.add_argument("--versions", nargs="+", default=["current"])
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--routes", nargs="+", default=["triton", "auto", "cuda"])
    parser.add_argument("--no-inductor", action="store_true")
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--addresses", type=int, default=2)
    options: argparse.Namespace = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    docs: dict[str, Record] = {
        tag: json.loads((ROOT / tag / "manifest.json").read_bytes())
        for tag in options.versions
    }
    cases_by_tag: dict[str, Record] = {}
    for tag, doc in docs.items():
        cases_by_tag[tag] = {case["case"]: case for case in doc["cases"]}
        for case in doc["cases"]:
            case["arms"] = {
                k: v for k, v in case["arms"].items() if k in options.routes
            }
    out: Record = {
        "host": {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "kernel": platform.release(),
            "tf32": False,
            "reduced_precision_reductions": False,
        },
        "artifacts": {tag: doc["version"] for tag, doc in docs.items()},
        "cases": [],
        "addresses": options.addresses,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    destination: Path = ROOT / f"{options.tag}.json"
    if destination.exists():
        raise FileExistsError(destination)
    stream: torch.cuda.Stream = torch.cuda.Stream()
    started: float = time.monotonic()
    print(out["host"], flush=True)
    with torch.inference_mode(), torch.cuda.stream(stream):
        for row in docs[options.versions[0]]["cases"]:
            label: str = row["case"]
            if options.cases and label not in options.cases:
                continue
            with gpu_phase(timing=True):
                item: Record = observe(
                    row,
                    cases_by_tag,
                    options.rounds,
                    not options.no_inductor,
                    options.addresses,
                )
            out["cases"].append(item)
            measured: Record = {
                arm: round(obs["median"], 3) for arm, obs in item["device_us"].items()
            }
            print(
                round(time.monotonic() - started, 2),
                label,
                measured,
                item["aliases"],
                flush=True,
            )
            destination.write_text(json.dumps(out, indent=2) + "\n")
            torch.compiler.reset()
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
