"""Rank-polymorphic dimension maps survive saved IR and feed kernel selection."""

from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Document = dict[str, Any]


def _shapes(report: Document, suffix: str) -> list[list[str] | None]:
    table: Document = next(
        f for f in report["linkage"]["functions"] if f["symbol"].endswith(suffix)
    )
    return [t["type"]["shape"] for t in table["facts"]]


@pytest.mark.parametrize(
    "dims",
    [
        "[n if j == 1 or j == rank - 1 else 1 for j, n in enumerate(t.shape)]",
        "[n if j in keep else 1 for j, n in enumerate(t.size())]",
        "[1 if j != 1 and j != len(t.shape) - 1 else n for j, n in enumerate(dims)]",
        "tuple(n if j in (1-rank, -1) else 1 for j, n in enumerate(t.size(), start=-rank))",
        "[n if j-rank in {1-rank, -1} else 1 for j, n in enumerate(dims)]",
        "[dims[j] if j in (1, rank-1) else 1 for j in range(len(dims))]",
        "[1 if j not in (1-rank, -1) else t.shape[j] for j in range(-rank, 0)]",
        "*[n if j in [1, t.dim() - 1] else 1 for j, n in enumerate(t.shape)]",
    ],
)
def test_shape_comprehension_is_a_rank_polymorphic_projection(
    tmp_path: Path, dims: str
) -> None:
    (tmp_path / "model.py").write_text(
        f"""import torch
def project(table, t):
    dims = t.shape
    rank = t.ndim
    keep = (1, rank - 1)
    return table.view({dims})
class Net(torch.nn.Module):
    def forward(self, unknown, x):
        return project(unknown, x)
"""
    )
    image: Document = compile_files(tmp_path)
    for shape, expected in (
        ([2, 128, 8, 4], ["1", "128", "1", "4"]),
        (["B", "T", 8, 5, "D"], ["1", "T", "1", "1", "D"]),
    ):
        linked: Document = from_ir(
            image, stage="link", entry="Net", inputs={"x": shape}
        )
        assert _shapes(linked, "Net.forward")[-2] == expected


def test_shape_map_and_automatic_rotary_costs(tmp_path: Path) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
def broadcast(table, reference):
    rank = reference.ndim
    sizes = [extent if i == 1 or i == rank-1 else 1 for i, extent in enumerate(reference.shape)]
    return table.view(sizes)
class Rotate(nn.Module):
    def forward(self, a, b, angles, phase):
        c = broadcast(angles, a)
        s = broadcast(phase, a)
        real = a * c - b * s
        imag = a * s + b * c
        return real, imag
"""
    )
    for t in (128, 512):
        shape: list[int] = [1, t, 8, 4]
        report: Document = compile_files(
            tmp_path,
            stage="optimize",
            entry="Rotate",
            inputs={"a": shape, "b": shape},
            backend="auto",
            gpu="a10g",
            inference=True,
            semantics="numerical",
        )
        assert _shapes(report, "broadcast")[-2] == ["1", str(t), "1", "4"]
        cut: Document = next(
            row
            for row in report["deployment"]["decisions"]
            if row["rule"] == "gpu_rotary"
        )
        assert cut["selected"] == "triton.rotary"
        assert cut["alternatives"][1]["cost"]["bytes"] == (4 * 8 + 2) * t * 4 * 4


@pytest.mark.parametrize("pair", ("(x @ x.T, x.T @ x)", "[x @ x.T, x.T @ x]"))
def test_aggregate_returns_follow_call_axes_without_duplicate_work(
    tmp_path: Path, pair: str
) -> None:
    (tmp_path / "model.py").write_text(
        f"""from torch import nn
def products(x):
    return {pair}
def forward_products(v):
    return products(v)
class Net(nn.Module):
    def forward(self, a, b):
        p, q = forward_products(a)
        r = forward_products(b)[-1]
        return p, q, r
"""
    )
    report: Document = compile_files(
        tmp_path, stage="link", entry="Net", inputs={"a": [2, 4], "b": [3, 6]}
    )
    outputs: list[list[str] | None] = _shapes(report, "Net.forward")
    assert [shape for shape in outputs[3:] if shape] == [
        ["2", "2"],
        ["4", "4"],
        ["6", "6"],
    ]
    body: Document = next(
        fn
        for fn in report["linkage"]["functions"]
        if fn["symbol"].endswith("Net.forward")
    )
    assert not any(row["flops"] for row in body["facts"])


def test_return_guard_uses_only_agreed_scalar_arguments(tmp_path: Path) -> None:
    (tmp_path / "model.py").write_text(
        """from torch import nn
def project(x, copies):
    if copies == 1:
        return x, x
    b, t, h, d = x.shape
    expanded = x[:, :, :, None, :].expand(b, t, h, copies, d).reshape(b, t, h * copies, d)
    return x, expanded
class Batch(nn.Module):
    def __init__(self, total=8, groups=4):
        self.repeat = total // groups
    def forward(self, x):
        a, b = project(x, copies=self.repeat)
        return b
class Mixed(nn.Module):
    def forward(self, x):
        a, b = project(x, 1)
        c, d = project(x, 2)
        return a, b, c, d
"""
    )
    image: Document = compile_files(tmp_path)
    for count in (1, 2):
        linked: Document = from_ir(
            image,
            stage="link",
            entry="Batch",
            inputs={"x": [1, 128, 4, 8]},
            bindings={"total": 4 * count},
        )
        assert _shapes(linked, "Batch.forward")[-2] == ["1", "128", str(4 * count), "8"]
        assert linked["program"] == image["program"]
    mixed: Document = from_ir(
        image, stage="link", entry="Mixed", inputs={"x": [1, 128, 4, 8]}
    )
    body: Document = next(
        fn
        for fn in mixed["program"]["functions"]
        if fn["symbol"].endswith("Mixed.forward")
    )
    items: list[int] = [term["id"] for term in body["terms"] if term["op"] == "getitem"]
    assert [_shapes(mixed, "Mixed.forward")[idx] for idx in items] == [
        ["1", "128", "4", "8"],
        None,
        ["1", "128", "4", "8"],
        None,
    ]


def test_implicit_calls_cross_containers_and_share_one_definition(
    tmp_path: Path,
) -> None:
    (tmp_path / "nest.py").write_text(
        """from torch import nn
class Project(nn.Module):
    def __init__(self, width, out=9):
        self.mix = nn.Linear(width, out)
    def forward(self, x):
        return self.mix(x)
class Stack(nn.Module):
    def __init__(self):
        self.layers = nn.Sequential(
            nn.Linear(45,34),
            nn.Sequential(Project(34,8), nn.GELU()),
            Project(8), nn.ReLU())
    def forward(self, x):
        return self.layers(x)
"""
    )
    image: Document = compile_files(tmp_path)
    linked: Document = from_ir(
        image, stage="link", entry="Stack", inputs={"x": ["B", 45]}
    )
    calls: list[Document] = [
        edge
        for edge in linked["linkage"]["calls"]
        if edge["caller"] == "nest.Stack.forward"
    ]
    outer, first, second = calls
    assert first["target"] == second["target"] == "nest.Project.forward"
    assert len(linked["linkage"]["functions"]) == 2
    assert len({edge["site"] for edge in calls}) == 3
    assert first["ordinal"] == 1 and second["ordinal"] == 3
    assert first["origin"] == second["origin"] == outer["site"]
    assert first["receiver"] == "self.layers[1][0]"
    assert first["inputs"]["x"]["shape"] == ["B", "34"]
    assert second["inputs"]["x"]["shape"] == ["B", "8"]
    assert second["members"]["mix.weight"]["shape"] == ["9", "8"]
    assert _shapes(linked, "Stack.forward")[outer["site"]] == ["B", "9"]
    slots: Document = linked["linkage"]["functions"][-1]["slots"][0]
    assert [t["shape"] for t in slots["outputs"]] == [
        ["B", "34"],
        ["B", "8"],
        ["B", "9"],
        ["B", "9"],
    ]
    assert linked["program"] == image["program"]


def test_factories_and_partitioned_tensors_retain_type_across_calls(
    tmp_path: Path,
) -> None:
    (tmp_path / "positions.py").write_text(
        """import torch
from torch import nn
from torch.nn import functional as F
def partition(x):
    return x.chunk(3, dim=-1)
class Positions(nn.Module):
    def __init__(self, width=5, depth=2):
        self.table = nn.Embedding(512, width, dtype=torch.float16)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
            for _ in range(depth))
    def forward(self, ids):
        positions = torch.arange(ids.size(-1), device=ids.device)
        x = self.table(ids) + F.embedding(positions, self.table.weight)
        qkv = F.linear(x, self.heads[0][1].weight, self.heads[0][1].bias)
        return partition(qkv)[-1]
"""
    )
    image: Document = compile_files(tmp_path)
    for batch, tokens in ((2, 7), (0, 3), (3, 0)):
        study: Document = from_ir(
            image,
            stage="link",
            entry="Positions",
            inputs={
                "ids": {"shape": [batch, tokens], "device": "cuda:2", "dtype": "int64"}
            },
        )
        body: Document = next(
            f
            for f in image["program"]["functions"]
            if f["symbol"] == "positions.Positions.forward"
        )
        summary: Document = study["linkage"]["functions"][-1]
        types: dict[int, Document] = {
            row["id"]: row["type"] for row in summary["facts"]
        }
        position: int = next(t["id"] for t in body["terms"] if t["op"] == "arange")
        assert types[position]["shape"] == [str(tokens)]
        assert (
            types[position]["device"] == "cuda:2"
            and types[position]["dtype"] == "int64"
        )
        result: Document = types[body["outputs"][0]]
        assert result["shape"] == [str(batch), str(tokens), "5"]
        assert result["dtype"] == "fp16" and result["device"] == "cuda:2"
        assert study["program"] == image["program"]


def test_nonunit_broadcast_fixes_the_result_but_preserves_the_constraint(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(
        """from torch import nn
class Net(nn.Module):
    def forward(self, x, y):
        return x + y, y + x
"""
    )
    image: Document = compile_files(source)
    source.unlink()
    for extent in (0, 1, 7):
        linked: Document = from_ir(
            image, entry="Net", stage="link", inputs={"x": [extent, 3], "y": ["K", 3]}
        )
        terms: list[Document] = image["program"]["functions"][0]["terms"]
        facts: list[Document] = linked["linkage"]["functions"][0]["facts"]
        left, right = [facts[t["id"]] for t in terms if t["op"] == "add"]
        assert (
            left["type"]["shape"]
            == right["type"]["shape"]
            == [
                "K" if extent == 1 else str(extent),
                "3",
            ]
        )
        if extent == 1:
            assert not left["constraints"] and not right["constraints"]
        else:
            assert left["constraints"] == [f"broadcastable({extent}, K)"]
            assert right["constraints"] == [f"broadcastable(K, {extent})"]
