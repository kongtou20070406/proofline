"""Compare portable source exports with eager PyTorch on shared CUDA inputs."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import runpy
import statistics
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from proofline.source import compile_files

Record = dict[str, Any]
SOURCE: str = """from torch import nn
from torch.nn import functional as F

class Region(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm({shape})

    def forward(self, x, y):
        return {expression}
"""
REGIONS: dict[str, str] = {
    "pointwise": "((x + y).relu() * y).abs()",
    "layer_norm": "F.layer_norm(x, {shape}, self.norm.weight, self.norm.bias)",
    "residual_norm": "F.layer_norm(x + y, {shape}, self.norm.weight, self.norm.bias)",
    "module_residual_norm": "self.norm(x + y)",
}


def _package(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _time(
    fn: nn.Module, inputs: tuple[Tensor, Tensor], runs: int
) -> tuple[Tensor, float]:
    torch.cuda.synchronize()
    start: int = time.perf_counter_ns()
    result: Tensor = fn(*inputs)
    for _ in range(1, runs):
        result = fn(*inputs)
    torch.cuda.synchronize()
    return result, (time.perf_counter_ns() - start) / (runs * 1000)


def _load(source: Path, dtype: torch.dtype) -> nn.Module:
    model: nn.Module = runpy.run_path(str(source))["Region"]()
    return model.to(device="cuda", dtype=dtype).eval()


def _pair(
    root: Path,
    category: str,
    shape: tuple[int, ...],
    suffix: tuple[int, ...],
    precision: str,
    backend: str,
    rounds: int,
    repeats: int,
) -> Record:
    project: Path = root / "input"
    project.mkdir()
    source: Path = project / "region.py"
    expression: str = REGIONS[category].format(shape=suffix)
    source.write_text(SOURCE.format(shape=suffix, expression=expression))
    dtype: torch.dtype = getattr(torch, precision)
    inputs: tuple[Tensor, Tensor] = (
        torch.randn(shape, dtype=dtype, device="cuda"),
        torch.randn(shape, dtype=dtype, device="cuda"),
    )
    models: dict[str, nn.Module] = {"eager": _load(source, dtype)}
    original: nn.Module = models["eager"]
    info: Record = {
        "category": category,
        "shape": shape,
        "suffix": suffix,
        "dtype": precision,
        "backend": backend,
        "variants": {},
    }
    for replay in (False, True):
        label: str = "replay" if replay else "direct"
        export: Path = root / label
        start: int = time.perf_counter_ns()
        report: Record = compile_files(
            project,
            project_root=project,
            emit_source=export,
            stage="optimize",
            entry="Region",
            inputs={k: {"shape": list(shape), "dtype": precision} for k in ("x", "y")},
            frozen=True,
            semantics="exact" if category == "pointwise" else "numerical",
            backend=backend,
            dtype=precision,
            cuda_graphs=replay,
        )
        compile_ms: float = (time.perf_counter_ns() - start) / 1e6
        deployed: Record = report["deployment"]
        info["variants"][label] = {
            "compile_ms": compile_ms,
            "choices": [
                {"rule": d["rule"], "selected": d["selected"]}
                for d in deployed["decisions"]
            ],
            "regions": deployed["device_regions"],
        }
        models[label] = _load(export / source.name, dtype)
        models[label].load_state_dict(original.state_dict())

    first: dict[str, float] = {}
    reference: Tensor = original(*inputs)
    for name, module in models.items():
        result: Tensor
        result, first[name] = _time(module, inputs, 1)
        torch.testing.assert_close(result, reference, rtol=2e-2, atol=2e-2)
        _time(module, inputs, 8)

    samples: dict[str, list[float]] = {k: [] for k in models}
    order: list[str] = list(models)
    max_error: dict[str, float] = {k: 0.0 for k in models}
    for _ in range(rounds):
        inputs[0].normal_()
        reference = original(*inputs)
        for label in order:
            result, sample = _time(models[label], inputs, repeats)
            samples[label].append(sample)
            if category == "pointwise":
                torch.testing.assert_close(result, reference, atol=0, rtol=0)
            else:
                # The native reductions accumulate in FP32, with independent
                # summation order. Check the user-visible storage precision.
                tolerance: float = {
                    "float32": 2e-5,
                    "float16": 2e-3,
                    "bfloat16": 2e-2,
                }[precision]
                torch.testing.assert_close(
                    result, reference, atol=tolerance, rtol=tolerance
                )
            max_error[label] = max(
                max_error[label], (result - reference).abs().max().item()
            )
        order.append(order.pop(0))
    info["first_call_us"] = first
    info["samples_us"] = samples
    info["median_us"] = {k: statistics.median(v) for k, v in samples.items()}
    info["max_abs_error"] = max_error
    return info


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "triton", "cuda"), default="auto")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path("build/normalization.json"))
    parser.add_argument("--dtypes", nargs="+", default=["float32", "float16"])
    args: argparse.Namespace = parser.parse_args()
    torch.manual_seed(args.seed)
    result: Record = {
        "seed": args.seed,
        "rounds": args.rounds,
        "repeats": args.repeats,
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": _package("triton"),
        "proofline": _package("proofline"),
        "cases": [],
    }
    temporary: Path = Path(".temp")
    temporary.mkdir(exist_ok=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        for dtype in args.dtypes:
            for shape, suffix in (
                ((4, 128, 128), (128,)),
                ((8, 257, 3, 257), (3, 257)),
                ((4, 512, 1024), (1024,)),
            ):
                for category in REGIONS:
                    with tempfile.TemporaryDirectory(dir=temporary) as workspace:
                        case: Record = _pair(
                            Path(workspace),
                            category,
                            shape,
                            suffix,
                            dtype,
                            args.backend,
                            args.rounds,
                            args.repeats,
                        )
                    result["cases"].append(case)
                    print(dtype, category, shape, case["median_us"], flush=True)
                    args.output.write_text(json.dumps(result, indent=2) + "\n")
                    gc.collect()


if __name__ == "__main__":
    main()
