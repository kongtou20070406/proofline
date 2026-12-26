"""Attribute the host and device cost of the deployed Stories260K regions.

Run python -m benchmarks.community.dispatch_regions with the demo snapshots.
The two bound arms use isolated imports of the same exports, not edits to them.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from benchmarks.community import decode, deploy, launches, run
from benchmarks.community.compare_metrics import balanced_orders as _orders
from benchmarks.community.compare_metrics import gpu_phase, ratio
from benchmarks.community.dispatch_control import stage_control

Data = dict[str, Any]
Output = Tensor | tuple[Tensor, Tensor]
Call = Callable[[], Output]
Inputs = dict[str, tuple[Tensor, ...]]
Root: Path = Path("build/dispatch-demo")
Old: Path = Path("build/live-demo")
Previous: Path = Old / "generation/b8-t448-n32/proofline/project"
Attempt: Path = Old / "default/b8-t448-n32/proofline/project"
Routes: dict[str, Path] = {
    "eager": Root / "multiversion/stories/original",
    "old": Previous,
    "old_default": Attempt,
    "stage1_control": Path("build/dispatch-bench/controls/stories-legacy-1stage"),
    **{
        m: Root / m / "stories/optimized"
        for m in ("multiversion", "static", "adaptive", "diagnostic")
    },
    "bound_multi": Root / "multiversion/stories/optimized",
    "bound_static": Root / "static/stories/optimized",
}


def _load(project: Path, checkpoint: Data, device: str) -> tuple[ModuleType, nn.Module]:
    mod: ModuleType = deploy._import(project, "model", "_region_probe")
    model: nn.Module = mod.Transformer(mod.ModelArgs(**checkpoint["model_args"]))
    model.load_state_dict(
        {k.removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()}
    )
    return mod, model.eval().to(device)


def _inputs(model: nn.Module, device: str) -> dict[int, Inputs]:
    # The prompt and first extension are from the same held-out generation.
    prompt: Tensor = decode._prompts(decode.Request(8, 448, 32), device)[1]
    extension: Tensor = decode._generate(model, prompt, 1)
    result: dict[int, Inputs] = {}
    layer: nn.Module = model.layers[0]
    attn: nn.Module = layer.attention
    weight: Tensor = torch.cat((attn.wq.weight, attn.wk.weight, attn.wv.weight), dim=0)
    for count, tokens in ((448, prompt), (1, extension)):
        hidden: Tensor = model.tok_embeddings(tokens)
        cos: Tensor = model.freqs_cos[: tokens.shape[1]]
        sin: Tensor = model.freqs_sin[: tokens.shape[1]]
        normalized: Tensor = layer.attention_norm(hidden)
        residual: Tensor = hidden + attn.forward(normalized, cos, sin)
        # Reproduce the packed row stride and distinct K data pointer even
        # on the T=1 decode step. The FFN sees full-context attention.
        current: Tensor = normalized[:, -count:, :].contiguous()
        packed: Tensor = torch.nn.functional.linear(current, weight).view(
            8, count, 16, 8
        )
        q: Tensor = packed[:, :, :8, :]
        k: Tensor = packed[:, :, 8:12, :]
        result[count] = {
            "norm": (hidden[:, -count:, :].contiguous(),),
            "rope": (q, k, cos[-count:], sin[-count:]),
            "ffn": (layer.ffn_norm(residual[:, -count:, :]).contiguous(),),
        }
    return result


def _call(
    module: ModuleType, model: nn.Module, region: str, inputs: tuple[Tensor, ...]
) -> Call:
    layer: nn.Module = model.layers[0]
    fn: Callable[..., Output] = {
        "norm": layer.attention_norm,
        "rope": module.apply_rotary_emb,
        "ffn": layer.feed_forward.forward,
    }[region]
    return partial(fn, *inputs)


def _check(actual: Output, expected: Output) -> float:
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    if isinstance(actual, Tensor):
        assert isinstance(expected, Tensor)
        return (actual - expected).abs().max().item()
    assert not isinstance(expected, Tensor)
    return max(
        (a - b).abs().max().item() for a, b in zip(actual, expected, strict=True)
    )


class _ReuseCompiled:
    """Hold only Triton's launch binding fixed, keeping real outputs/strides.

    One instance per kernel, per input geometry; RoPE additionally needs
    separate warm bindings for K and Q when their grid sizes coincide.
    """

    def __init__(self, kernel: Any, make: Callable[..., Any]) -> None:
        self.kernel: Any = kernel
        self.make: Callable[..., Any] = make
        self.calls: dict[tuple[int, ...], Callable[..., Any]] = {}
        self.grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        self.grid = grid
        return self.issue

    def issue(self, *args: Any, **kwargs: Any) -> None:
        key: tuple[int, ...] = args[0].shape
        bound: Callable[..., Any] | None = self.calls.get(key)
        if bound is None:
            compiled: Any = self.kernel[self.grid](*args, **kwargs)
            self.calls[key] = self.make(compiled, self.grid[0], args[0].device.index)
            assert self.calls[key] is not None
        else:
            bound(*args, kwargs["BLOCK"])


def _bound_multi(module: ModuleType, region: str) -> None:
    prefix: str = {"norm": "rms_norm", "rope": "rotary", "ffn": "linear"}[region]
    name: str = next(key for key in vars(module) if key.startswith("region_" + prefix))
    plans: Data = getattr(module, "_plans_" + name.removeprefix("region_"))
    (entry,) = plans.values()
    ops: tuple[Callable[..., Any], ...] = entry[-1]

    def single(*inputs: Tensor | float) -> Tensor:
        return ops[0](inputs)

    def paired(
        qr: Tensor, qi: Tensor, c: Tensor, s: Tensor, kr: Tensor, ki: Tensor
    ) -> tuple[Output, Output]:
        return ops[0]((qr, qi, c, s)), ops[1]((kr, ki, c, s))

    setattr(module, name, paired if region == "rope" else single)


def _graph(
    fn: Call, expected: Output, repeats: int
) -> tuple[torch.cuda.CUDAGraph, Data]:
    # A chained replay keeps the event interval long without measuring
    # Python's submission of one graph per tiny RMSNorm.
    stream: torch.cuda.Stream = torch.cuda.current_stream()
    stream.synchronize()
    graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph(keep_graph=True)
    graph.capture_begin(capture_error_mode="thread_local")
    try:
        for i in range(repeats):
            value: Output = fn()
            if i + 1 < repeats:
                del value
    finally:
        graph.capture_end()
    graph.instantiate()
    graph.replay()
    error: float = _check(value, expected)
    stats: Data = launches.kernel_counts(graph)
    assert stats["kernels"] % repeats == 0
    return graph, {
        "max_abs": error,
        "kernels_per_call": stats["kernels"] // repeats,
        "generated_per_call": {
            name: count / repeats
            for name, count in stats["launches"].items()
            if name.startswith("_kernel_")
        },
    }


def _stats(data: dict[str, list[float]], order: list[list[str]], seed: int) -> Data:
    blocks: int = len(order) // len(data)
    draws: np.ndarray = np.random.default_rng(seed).integers(
        blocks, size=(5000, blocks)
    )
    return {
        "order": order,
        "arms": {
            name: {
                "us": median(values),
                "p90": float(np.quantile(values, 0.9)),
                "samples_us": values,
                **{
                    "vs_" + b: ratio(data[b], values, draws)
                    for b in (
                        "eager",
                        "old",
                        "multiversion",
                        "static",
                        "stage1_control",
                    )
                    if b in data
                },
            }
            for name, values in data.items()
        },
    }


def _run_case(
    region: str,
    tokens: int,
    inputs: tuple[Tensor, ...],
    models: dict[str, tuple[ModuleType, nn.Module]],
    blocks: int,
    repeats: int,
    seed: int,
) -> Data:
    stream: torch.cuda.Stream = torch.cuda.current_stream()
    calls: dict[str, Call] = {}
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    inventories: Data = {}
    expected: Output = _call(*models["eager"], region, inputs)()
    for arm, (module, model) in models.items():
        if arm in {"old_default", "stage1_control"} and region != "ffn":
            continue
        if arm == "old_default" and tokens == 448:
            # The full-request experiment records the 112 KiB launch failure.
            continue
        fn: Call = _call(module, model, region, inputs)
        if arm == "bound_static":
            sidecar: ModuleType = module._proofline_gpu
            for key, v in list(vars(sidecar).items()):
                if key.startswith("_kernel_") and not isinstance(v, _ReuseCompiled):
                    setattr(
                        sidecar,
                        key,
                        _ReuseCompiled(
                            v, models["multiversion"][0]._proofline_gpu._triton_runner
                        ),
                    )
        _check(fn(), expected)
        if arm == "bound_multi":
            _bound_multi(module._proofline_gpu, region)
        _check(fn(), expected)
        for _ in range(10):
            fn()
        graph, inventory = _graph(fn, expected, repeats)
        calls[arm], graphs[arm], inventories[arm] = fn, graph, inventory
    for control, base in (("bound_multi", "multiversion"), ("bound_static", "static")):
        assert (
            inventories[control]["generated_per_call"]
            == inventories[base]["generated_per_call"]
        )
        assert inventories[control]["generated_per_call"]
    rng: np.random.Generator = np.random.default_rng(seed)
    wall: dict[str, list[float]] = {arm: [] for arm in calls}
    issue: dict[str, list[float]] = {arm: [] for arm in calls}
    replay: dict[str, list[float]] = {arm: [] for arm in calls}
    host_order: list[list[str]] = _orders(list(calls), blocks, seed)
    gpu_order: list[list[str]] = _orders(list(calls), blocks, seed + 1)
    event_a: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    event_b: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        for graph in graphs.values():
            graph.replay()
    event_a.record()
    event_b.record()
    stream.synchronize()
    # Report time to finish submission separately from time to receive
    # a completed result. Both are taken from the very same invocation.
    for block in range(blocks):
        for kind in rng.permutation(("host", "replay")):
            lo: int = block * len(calls)
            hi: int = lo + len(calls)
            if kind == "host":
                for row in host_order[lo:hi]:
                    for arm in row:
                        fn = calls[arm]
                        start: int = time.perf_counter_ns()
                        result: Output = fn()
                        sent: int = time.perf_counter_ns()
                        stream.synchronize()
                        stop: int = time.perf_counter_ns()
                        del result
                        issue[arm].append((sent - start) / 1e3)
                        wall[arm].append((stop - start) / 1e3)
            else:
                for row in gpu_order[lo:hi]:
                    for arm in row:
                        graph = graphs[arm]
                        event_a.record()
                        graph.replay()
                        graph.replay()
                        event_b.record()
                        event_b.synchronize()
                        replay[arm].append(
                            event_a.elapsed_time(event_b) * 1000 / (2 * repeats)
                        )
    report: Data = {
        "inputs": [
            {
                "shape": list(x.shape),
                "stride": list(x.stride()),
                "storage_offset": x.storage_offset(),
            }
            for x in inputs
        ],
        "rounds": len(host_order),
        "calls_per_event": 2 * repeats,
        "inventory": inventories,
        "wall_us": _stats(wall, host_order, seed),
        "issue_us": _stats(issue, host_order, seed),
        "replay_us": _stats(replay, gpu_order, seed + 1),
    }
    for arm in ("old", "old_default", "stage1_control", "diagnostic"):
        if arm in calls:
            sidecar = models[arm][0]._proofline_gpu
            inventories[arm]["stats"] = {
                k: d
                for k, d in sidecar.proofline_dispatch_stats().items()
                if d["last"] is not None
            }
            sidecar.reset_proofline_dispatch_stats()
    for arm in calls:
        print(
            f"{tokens:>3}/{region:<4} {arm:>15}: issue {median(issue[arm]):7.2f}, wall {median(wall[arm]):7.2f}, replay {median(replay[arm]):7.2f} µs, launches={inventories[arm]['kernels_per_call']}",
            flush=True,
        )
    return report


def _publish(out: Path, report: Data) -> None:
    temp: Path = out / "pending.json"
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    temp.replace(out / "report.json")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path("build/dispatch-bench/regions")
    )
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1224)
    parser.add_argument("--cpu-smoke", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    run.configure()
    weights: Path = Routes["eager"] / "stories260K.pt"
    state: Data = torch.load(weights, map_location="cpu", weights_only=True)
    if args.cpu_smoke:
        with torch.inference_mode():
            original: tuple[ModuleType, nn.Module] = _load(
                Routes["eager"], state, "cpu"
            )
            for steps, boundaries in _inputs(original[1], "cpu").items():
                for label in ("old", "multiversion", "diagnostic"):
                    mod: tuple[ModuleType, nn.Module] = _load(
                        Routes[label], state, "cpu"
                    )
                    for key, values in boundaries.items():
                        expected: Output = _call(*original, key, values)()
                        print(
                            steps,
                            key,
                            label,
                            _check(_call(*mod, key, values)(), expected),
                        )
        return
    args.out.mkdir(exist_ok=True, parents=True)
    # Keep reruns independent of concurrently published community controls.
    routes: dict[str, Path] = {
        **Routes,
        "stage1_control": stage_control(Attempt, args.out / "stage1_control"),
    }
    if Path(__file__).resolve() != (args.out / "reproduce.py").resolve():
        shutil.copyfile(__file__, args.out / "reproduce.py")
    with gpu_phase(timing=True):
        stream: torch.cuda.Stream = torch.cuda.Stream()
        report: Data = {
            "environment": {
                **run._environment(),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
            },
            "source": {
                k: {str(f): run._digest(f) for f in p.glob("*.py")}
                for k, p in routes.items()
            },
            "method": {
                "seed": args.seed,
                "checkpoint": run._digest(weights),
                "input": "held-out prompt bank 1; upstream layer 0; next greedy token with prior prefix attention",
                "old": "previous runnable export with the original linear backend",
                "old_default": "only distinct on FFN; T448 launch exceeds shared memory on this device",
                "stage1_control": "old default with num_stages=1 only on the packed FFN",
                "bound_multi": "fixed workload: use warmed region operations without repeating dispatch",
                "bound_static": "fixed workload: reuse the compiled runner instead of Triton JIT lookup; allocations and grid arithmetic retained",
                "metrics": "issue and synchronized wall from same call; replay = CUDA event over two graphs containing repeated calls; no latency subtraction",
                "bootstrap": "paired balanced blocks with randomized order; 5000 draws per comparison; ratio = baseline/arm",
                "unit": "microseconds per region",
            },
            "cases": {},
        }
        with torch.inference_mode(), torch.cuda.stream(stream):
            reference: tuple[ModuleType, nn.Module] = _load(
                Routes["eager"], state, "cuda"
            )
            for tokens, examples in _inputs(reference[1], "cuda").items():
                models: dict[str, tuple[ModuleType, nn.Module]] = {
                    k: _load(v, state, "cuda") for k, v in routes.items()
                }
                for region, inputs in examples.items():
                    gc.collect()
                    summary: Data = _run_case(
                        region,
                        tokens,
                        inputs,
                        models,
                        args.blocks,
                        args.repeats,
                        args.seed + len(report["cases"]),
                    )
                    report["cases"][f"T{tokens}/{region}"] = summary
                    _publish(args.out, report)
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
