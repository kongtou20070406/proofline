"""Host arithmetic and potential invocation reachability share the linked graph."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files, from_ir


def test_host_control_and_unpacking_stay_out_of_gpu_regions(tmp_path: Path) -> None:
    source: Path = tmp_path / "host.py"
    source.write_text(
        """from torch import nn
class Counts(nn.Module):
    def forward(self, x, stride: list[int], slope: float | None = None):
        windows = [[0, 0]]
        for (start, end), value in zip(windows, x):
            count = end - start + 1
        scale = 0.1 if slope is None else float(slope)
        sizes = x.size()
        amounts = []
        for i in range(len(stride)):
            amounts.append((sizes[i] - 1) * stride[i] + count)
        return amounts, 2.0 / (1 + scale**2)
"""
    )
    image: dict[str, Any] = compile_files(source)
    report: dict[str, Any] = from_ir(
        image, entry="Counts", stage="optimize", inference=True, semantics="numerical"
    )
    assert report["program"] == image["program"]
    assert not report["optimization"]["functions"][0]["gpu_choices"]


def test_container_dependencies_follow_only_selected_constructor_values(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "routes.py"
    source.write_text(
        """import torch
from torch import nn
class First(nn.Module):
    def forward(self, x): return torch.sin(x)
class Second(nn.Module):
    def forward(self, x): return torch.cos(x)
class Decoy(nn.Module):
    def forward(self, x): return torch.tan(x)
class Routes(nn.Module):
    def __init__(self, flags):
        self.decoy = Decoy()
        steps = []
        for enabled in flags:
            if enabled:
                steps.append(First())
            steps.append(Second())
        self.pipeline = nn.Sequential(*steps)
        self.routes = nn.ModuleList([First(), Second()])
        self.selected = First() if flags else Second()
    def forward(self, x, route):
        return self.pipeline(x), self.routes[route](x), self.selected(x)
"""
    )
    image: dict[str, Any] = compile_files(source)
    report: dict[str, Any] = from_ir(
        image, stage="link", entry="Routes", inputs={"x": [2, 8]}
    )
    reached: set[str] = {fn["symbol"] for fn in report["linkage"]["functions"]}
    receivers: set[str] = {"routes.First.forward", "routes.Second.forward"}
    assert reached == receivers | {"routes.Routes.forward"}
    by_origin: dict[int, set[str]] = {}
    for edge in report["linkage"]["calls"]:
        if edge.get("possible"):
            assert edge.get("ordinal") is None
            assert edge["site"] != edge["origin"]
            by_origin.setdefault(edge["origin"], set()).add(edge["target"])
    assert list(by_origin.values()) == [receivers] * 3
