"""Publish comparable native source exports for an offline kernel-quality study."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT: Path = Path("build/provider-regions")
Record = dict[str, Any]
Case = tuple[str, str, int, int, int]


def cases(tails: bool = False) -> list[Case]:
    # M/N/K refer to matrix output rows, output columns, reduction length.
    # Reduction and pointwise probes use M/N only. Gated FFNs have I=O=N.
    designs: list[tuple[str, int, int, int, str]] = [
        ("gelu", 512, 512, 128, "fhb"),
        ("gelu", 64, 512, 128, "f"),
        ("gelu", 1024, 512, 128, "f"),
        ("gelu", 128, 1024, 256, "fh"),
        ("erf", 512, 512, 128, "f"),
        ("rhs", 2708, 16, 2708, "fh"),
        ("gate", 128, 64, 172, "fh"),
        ("gate", 512, 64, 172, "f"),
        ("point", 512, 128, 0, "fh"),
        ("point", 2048, 1024, 0, "f"),
        ("norm", 512, 128, 0, "f"),
        ("resnorm", 512, 128, 0, "fhb"),
        ("resnorm", 2048, 1024, 0, "fh"),
        ("softmax", 512, 128, 0, "f"),
        ("gelu", 4096, 4096, 768, "fh"),
        ("gelu", 4096, 768, 4096, "fh"),
    ]
    if tails:
        designs = [
            ("gelu", 1, 512, 128, "fhb"),
            ("gelu", 513, 127, 129, "fhb"),
            ("gelu", 257, 128, 160, "fhb"),
            ("rhs", 512, 33, 145, "fhb"),
            ("rhs", 512, 512, 128, "fhb"),
            ("gate", 512, 64, 172, "hb"),
            ("gate", 513, 127, 249, "fhb"),
            ("resnorm", 512, 127, 0, "fhb"),
            ("resnorm", 512, 513, 0, "fhb"),
        ]
    formats: dict[str, str] = {"f": "fp32", "h": "fp16", "b": "bf16"}
    return [
        (kind, formats[dtype], m, n, k)
        for kind, m, n, k, modes in designs
        for dtype in modes
    ]


def source(kind: str, m: int, n: int, k: int) -> tuple[str, dict[str, list[int]]]:
    heads: list[str] = []
    formula: str
    shapes: dict[str, list[int]] = {}
    if kind in ("gelu", "erf"):
        heads.append(f"self.proj = nn.Linear({k}, {n})")
        formula = (
            'F.gelu(self.proj(x), approximate="tanh")'
            if kind == "gelu"
            else "F.gelu(self.proj(x))"
        )
        shapes["x"] = [m, k]
    elif kind == "rhs":
        shapes["x"] = [m, k]
        shapes["w"] = [k, n]
        formula = "F.relu(x @ w)"
    elif kind == "gate":
        heads.extend(
            [
                f"self.gate = nn.Linear({n}, {k}, bias=False)",
                f"self.up = nn.Linear({n}, {k}, bias=False)",
                f"self.down = nn.Linear({k}, {n}, bias=False)",
            ]
        )
        formula = "self.down(F.silu(self.gate(x)) * self.up(x))"
        shapes["x"] = [m, n]
    elif kind in ("point", "norm", "resnorm", "softmax"):
        shapes["x"] = [4, m // 4, n]
        if kind in ("point", "resnorm"):
            shapes["y"] = shapes["x"]
        if kind in ("norm", "resnorm"):
            heads.append(f"self.norm = nn.LayerNorm({n})")
        formula = {
            "point": "(x + y).relu() * y - x",
            "norm": "self.norm(x)",
            "resnorm": "self.norm(x + y)",
            "softmax": "torch.softmax(x, dim=-1)",
        }[kind]
    else:
        raise ValueError(kind)
    model: str = (
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n\n"
        "class Region(nn.Module):\n"
        "    def __init__(self):\n        super().__init__()\n"
        + "".join("        " + head + "\n" for head in heads)
        + f"\n    def forward(self, {', '.join(shapes)}):\n        return {formula}\n"
    )
    return model, shapes


def digest(path: Path) -> str:
    sha: Any = hashlib.sha256()
    for member in sorted(path.glob("*.py")):
        sha.update(member.name.encode())
        sha.update(member.read_bytes())
    return sha.hexdigest()


def publish(tag: str, names: list[str], tails: bool = False) -> None:
    import proofline._native
    from proofline.source import compile_files

    root: Path = ROOT / tag
    root.mkdir(parents=True)
    rows: list[Record] = []
    native: Path = Path(proofline._native.__file__)
    version: str = hashlib.sha256(native.read_bytes()).hexdigest()
    for kind, dtype, m, n, k in cases(tails):
        slug: str = f"{kind}-{dtype}-{m}x{n}x{k}"
        folder: Path = root / slug
        original: Path = folder / "eager"
        original.mkdir(exist_ok=True, parents=True)
        code, shapes = source(kind, m, n, k)
        path: Path = original / "region.py"
        path.write_text(code)
        row: Record = {
            "case": slug,
            "kind": kind,
            "shape": [m, n, k],
            "inputs": shapes,
            "dtype": dtype,
            "eager_hash": digest(original),
            "arms": {},
        }
        inputs: Record = {a: {"shape": s, "dtype": dtype} for a, s in shapes.items()}
        for name in names:
            target: Path = folder / name
            start: int = time.perf_counter_ns()
            doc: Record = compile_files(
                path,
                stage="optimize",
                entry="Region",
                project_root=original,
                inputs=inputs,
                semantics="numerical",
                backend=name,
                frozen=True,
                cuda_graphs=False,
                emit_source=target,
            )
            ms: float = (time.perf_counter_ns() - start) / 1e6
            plan: Record = doc["deployment"]
            row["arms"][name] = {
                "choices": [p["selected"] for p in plan["decisions"]],
                "regions": plan["device_regions"],
                "policy": plan["target"],
                "export_ms": ms,
                "hash": digest(target),
            }
        rows.append(row)
        print(slug, {label: arm["choices"] for label, arm in row["arms"].items()})
    assert {"torch", "triton", "cuda"}.isdisjoint(sys.modules)
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "version": version,
                "tag": tag,
                "numerics": "numerical",
                "model_graphs": False,
                "cases": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", default="current")
    parser.add_argument("--names", nargs="+", default=["triton", "auto"])
    parser.add_argument("--tails", action="store_true")
    args: argparse.Namespace = parser.parse_args()
    publish(args.tag, args.names, args.tails)
