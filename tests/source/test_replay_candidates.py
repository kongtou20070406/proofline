"""Source-level boundaries of automatic forward replay."""

from __future__ import annotations

from pathlib import Path
from textwrap import indent
from typing import Any

import pytest

from proofline.source import compile_files, from_ir


def _entries(source: Path, entry: str = "") -> list[str]:
    # The exported entry can run eagerly during training and replay in eval.
    report: dict[str, Any] = compile_files(source, stage="optimize", entry=entry)
    return report["deployment"]["replay_entries"]


def test_replay_boundary_follows_definitions_across_inheritance_and_calls(
    tmp_path: Path,
) -> None:
    (tmp_path / "ops.py").write_text(
        """import torch

def project(x, weight):
    return torch.relu(x @ weight)

class Base(torch.nn.Module):
    def forward(self, x, weight):
        return project(x, weight).sigmoid()
"""
    )
    (tmp_path / "net.py").write_text(
        """from ops import Base as Parent

class Model(Parent):
    pass
"""
    )
    assert _entries(tmp_path, "Model") == ["ops.Base.forward"]
    saved: dict[str, Any] = compile_files(tmp_path)
    replayed: dict[str, Any] = from_ir(
        saved, stage="optimize", project_root=tmp_path, entry="Model", frozen=True
    )
    assert replayed["deployment"]["replay_entries"] == ["ops.Base.forward"]


def test_only_outer_modules_capture_in_directory_mode(tmp_path: Path) -> None:
    (tmp_path / "layers.py").write_text(
        """from torch import nn

class Block(nn.Module):
    def forward(self, x):
        return x.relu().sin().cos()
"""
    )
    (tmp_path / "model.py").write_text(
        """from torch import nn
from layers import Block

class Net(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layers = nn.Sequential(layer(), layer())
    def forward(self, x):
        return self.layers(x).sigmoid().relu()

def build():
    return Net(Block)
"""
    )
    assert _entries(tmp_path) == ["model.Net.forward"]
    assert _entries(tmp_path, "Block") == ["layers.Block.forward"]


def test_opaque_sequential_is_work_but_a_visible_host_write_is_not_replayed(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    source: str = """from torch import nn

class Stage(nn.Module):
    def forward(self, x):
        return x.sin().relu()

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.pipe = nn.Sequential(Stage(), nn.Linear(8, 8))
    def forward(self, x):
        return self.pipe(x)
"""
    model.write_text(source)
    assert _entries(model, "Net") == ["model.Net.forward"]
    model.write_text(
        source.replace("return x.sin()", "self.calls += 1; return x.sin()")
    )
    assert _entries(model, "Net") == []


@pytest.mark.parametrize(
    "layer",
    [
        "nn.ReLU(True)",
        "nn.Sequential(nn.SiLU(inplace=True), nn.Linear(8, 8))",
        "nn.Sequential(nn.Identity(), nn.ReLU(inplace=True), nn.Linear(8, 8))",
        "nn.Sequential(nn.Sequential(nn.Dropout(), nn.Flatten()), nn.ReLU(True))",
    ],
)
def test_module_mutation_distinguishes_input_and_temporary(
    tmp_path: Path, layer: str
) -> None:
    model: Path = tmp_path / "model.py"
    source: str = f"""from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.act = {layer}
    def forward(self, x):
        return self.act(x).sigmoid().sin().cos()
"""
    model.write_text(source)
    assert _entries(model, "Net") == []
    model.write_text(source.replace("self.act(x)", "self.act(x + 1)"))
    assert _entries(model, "Net") == ["model.Net.forward"]


def test_module_views_keep_the_borrow_until_the_first_allocation(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    source: str = """from torch import nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Unflatten(1, (2, 4)), nn.Flatten())
        self.act = nn.ReLU(inplace=True)
        self.pipe = nn.Sequential(nn.Dropout(), self.act)
    def forward(self, x):
        y = self.view(x)
        return self.pipe(y).sigmoid().sin().cos()
"""
    model.write_text(source)
    assert _entries(model, "Net") == []
    model.write_text(source.replace("self.pipe(y).sigmoid()", "y, x.sigmoid()"))
    assert _entries(model, "Net") == []
    model.write_text(source.replace("nn.Dropout()", "nn.Linear(8, 8)"))
    assert _entries(model, "Net") == ["model.Net.forward"]


@pytest.mark.parametrize(
    "body",
    [
        "print(x)",
        "self.count += 1",
        "self.history.append(x)",
        "y = x.T; y.relu_()",
        "x[0] = 4",
        "if x.sum() > 0: x = x.cos()",
        "z = x.sum().item()",
        "return x, x.sin().relu().cos()",
        "return x.relu()",
        "return (x @ self.a) @ self.b",
    ],
)
def test_direct_path_for_host_actions_input_aliases_and_tiny_programs(
    tmp_path: Path, body: str
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        "from torch import nn\nclass Net(nn.Module):\n    def forward(self, x):\n"
        + indent(body, "        ")
        + "\n        return x.relu().sin().cos()\n"
    )
    assert _entries(model, "Net") == []


def test_replay_preserves_metadata_branches_temporary_writes_and_structured_results(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from torch import nn

class Net(nn.Module):
    def forward(self, x, y):
        z = x + y
        z.relu_()
        if x.size(0) > 1:
            z = z + x
        return {"a": z.sin(), "b": (z.cos(), z.tanh())}
"""
    )
    assert _entries(model, "Net") == ["model.Net.forward"]


def test_replay_follows_borrow_through_custom_nested_modules(tmp_path: Path) -> None:
    model: Path = tmp_path / "model.py"
    source: str = """from torch import nn

class First(nn.Module):
    def forward(self, x):
        return x

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.pipeline = nn.Sequential(nn.Sequential(First()), nn.ELU(0.5, True))
    def forward(self, x):
        return self.pipeline(x).tanh().sin().cos()
"""
    model.write_text(source)
    assert _entries(model, "Net") == []
    model.write_text(source.replace("return x\n", "return x + 1\n"))
    assert _entries(model, "Net") == ["model.Net.forward"]


def test_folded_module_launches_drive_replay_admission(tmp_path: Path) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(
        """from torch import nn
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Sigmoid())
    def forward(self, x):
        return self.layers(x)
"""
    )
    opts: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Net",
        "inputs": {"x": [256, 32]},
        "inference": True,
        "semantics": "numerical",
    }
    direct: dict[str, Any] = compile_files(model, backend="torch", **opts)
    fused: dict[str, Any] = compile_files(model, backend="triton", **opts)
    assert direct["deployment"]["replay_entries"] == ["model.Net.forward"]
    assert fused["deployment"]["device_regions"]
    assert fused["deployment"]["replay_entries"] == []


@pytest.mark.parametrize("condition", ["labels is not None", "None is not labels"])
def test_optional_host_work_only_changes_the_supplied_argument_path(
    tmp_path: Path, condition: str
) -> None:
    path: Path = tmp_path / "net.py"
    source: str = f"""from torch import nn
class Net(nn.Module):
    def forward(self, features, labels=None):
        value = features.sin().relu().cos()
        if {condition}:
            self.metric = record_metric(value, labels)
        else:
            self.metric = None
        return value
"""
    path.write_text(source)
    assert _entries(path, "Net") == ["net.Net.forward"]
    path.write_text(source.replace("self.metric = None", "self.metric = log(value)"))
    assert _entries(path, "Net") == []
    path.write_text(source.replace(condition, "features is not None"))
    assert _entries(path, "Net") == []
