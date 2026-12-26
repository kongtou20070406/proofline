"""Use the published projection graph, including state changes and helper aliases."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Dispatch, compile_files

torch: Any = pytest.importorskip("torch")

_SOURCE: str = """import torch
from torch import nn
from torch.nn import functional as F

def rotate(t):
    a, b = t.reshape(t.shape[:-1] + (-1, 2)).unbind(-1)
    return a * b

def hidden(t):
    return t.transpose(-2, -1)

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(12, 8)
        self.k = nn.Linear(12, 8, bias=False)
        self.v = nn.Linear(12, 4)

    def forward(self, x):
        batch, time, _ = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        q = q.view(batch, time, 2, 4)
        k = k.view(batch, time, 2, 4)
        return rotate(q) * rotate(k) + v.reshape(batch, time, 2, 2)

class Public(Shared):
    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        return hidden(q), k.view(-1), torch.relu(v)

class Layout(Shared):
    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        row = q.as_strided((4,), (1,), 8)
        return torch.relu(row), k.stride(), v.is_contiguous()

class Joined(Shared):
    def forward(self, x):
        return torch.cat([self.q(x), self.k(x), self.v(x)], dim=-1)

    def twice(self, x):
        return self(x) + self(x.square())

class LateSplit(Shared):
    def forward(self, x):
        q = self.q
        a = q(x)
        k = self.k
        return a + k(x).relu()

class LateCat(Shared):
    def forward(self, x):
        q = self.q
        a = q(x)
        k = self.k
        return torch.cat((a, k(x)), dim=-1)

class Axis(Shared):
    def forward(self, x):
        return torch.cat((self.q(x), self.k(x)), dim=2)

class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(12, 4)

    def forward(self, sample):
        return self.proj(sample)

class Delegated(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = Project()
        self.k = Project()

    def forward(self, x):
        return torch.cat((self.q(x), self.k(x)), dim=-1)

class Matrix(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.randn(12, 4))
        self.b = nn.Parameter(torch.randn(8, 12))
        self.offset = nn.Parameter(torch.randn(8))
        self.c = nn.Linear(12, 3)

    def forward(self, x):
        a = x @ self.a
        b = F.linear(input=x, weight=self.b, bias=self.offset)
        c = self.c(x)
        return torch.cat((a, b, c), dim=-1)

class Indexed(nn.Module):
    def __init__(self):
        super().__init__()
        self.qk = nn.ModuleList([nn.Linear(12, 4), nn.Linear(12, 5, bias=False)])

    def forward(self, x):
        q = self.qk[0]
        a = q(input=x)
        b = F.linear(weight=self.qk[1].weight, input=x, bias=self.qk[1].bias)
        return torch.cat((a, b), dim=-1)

class Parameters(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.ParameterList([
            nn.Parameter(torch.randn(4, 12)), nn.Parameter(torch.randn(5, 12))
        ])

    def forward(self, x):
        return torch.cat((
            x @ torch.transpose(dim1=-2, dim0=-1, input=self.weights[0]),
            F.linear(x, self.weights[1]),
        ), dim=-1)
"""


def _publish(
    tmp_path: Path,
    entry: str,
    *,
    dispatch: Dispatch = "multiversion",
    materialize: bool = False,
) -> tuple[torch.nn.Module, torch.nn.Module, str]:
    project: Path = tmp_path / "source"
    project.mkdir()
    network: Path = project / "network.py"
    network.write_text(_SOURCE, encoding="utf-8")
    output: Path = tmp_path / "optimized"
    result: dict[str, Any] = compile_files(
        project,
        stage="optimize",
        entry=entry,
        inputs={"x": [2, 5, 12]},
        frozen=True,
        dispatch=dispatch,
        semantics="algebraic",
        backend="torch",
        profile={"choices": {"pack_projections": "split_materialized"}}
        if materialize
        else None,
        emit_source=output,
    )
    choice: str = next(
        d["selected"]
        for d in result["deployment"]["decisions"]
        if d["rule"] == "pack_projections" and d["symbol"].endswith(entry + ".forward")
    )
    reference: torch.nn.Module = runpy.run_path(str(network))[entry]().eval()
    selected: torch.nn.Module = runpy.run_path(str(output / network.name))[
        entry
    ]().eval()
    selected.load_state_dict(reference.state_dict(), strict=True)
    return reference, selected, choice


def test_private_projections_and_checkpoint_lifetime(tmp_path: Path) -> None:
    reference, selected, choice = _publish(tmp_path, "Shared")
    assert choice == "split_views"
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        # A cold compiled call prepares the pack. Subsequent checkpoint
        # replacement must change results even when input shape stays fixed.
        compiled: Any = torch.compile(selected, backend="eager", fullgraph=True)
        for sample in (x, -x):
            torch.testing.assert_close(compiled(sample), reference(sample))
        reference.k.weight.zero_()
        selected.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(compiled(x), reference(x))

        calls: list[torch.Tensor] = []
        with selected.k.register_forward_hook(
            lambda module, args, output: calls.append(output)
        ):
            torch.testing.assert_close(selected(x), reference(x))
        assert len(calls) == 1


def test_storage_escape_through_helper_and_flatten(tmp_path: Path) -> None:
    reference, selected, choice = _publish(tmp_path, "Public", materialize=True)
    assert choice == "split_materialized"
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        expected: tuple[torch.Tensor, ...] = reference(x)
        actual: tuple[torch.Tensor, ...] = selected(x)
        torch.testing.assert_close(actual, expected, check_stride=True)
        assert len({t.untyped_storage().data_ptr() for t in actual}) == 3


def test_projection_orientation_and_live_state(tmp_path: Path) -> None:
    reference, selected, choice = _publish(tmp_path, "Matrix")
    # All named results are private to the final channel concatenation.
    # As with the nested spelling, consume the packed matrix directly.
    assert choice == "packed_result"
    with torch.no_grad():
        for sample in (torch.randn(2, 5, 12), torch.randn(7, 12)):
            torch.testing.assert_close(selected(sample), reference(sample))
            for model in (selected, reference):
                model.a.neg_()
                model.offset.add_(1)
                model.c.bias.zero_()
            torch.testing.assert_close(selected(sample), reference(sample))


@pytest.mark.parametrize("entry", ["Indexed", "Parameters"])
@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
def test_indexed_slots_aliases_and_explicit_optional_bias(
    tmp_path: Path, entry: str, dispatch: Dispatch
) -> None:
    reference, selected, choice = _publish(tmp_path, entry, dispatch=dispatch)
    assert choice == "packed_result"
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))
        next(reference.parameters()).zero_()
        selected.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(selected(x), reference(x))
        if entry == "Indexed" and dispatch == "multiversion":
            # A real None argument and a permanently omitted operand differ
            # after replacing the module's disabled bias with a live tensor.
            for model in (selected, reference):
                model.qk[1].bias = torch.nn.Parameter(torch.ones(5))
            torch.testing.assert_close(selected(x), reference(x))


def test_observers_see_the_original_layout_and_offsets(tmp_path: Path) -> None:
    reference, selected, choice = _publish(tmp_path, "Layout", materialize=True)
    assert choice == "split_materialized"
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))


def test_packed_channels_pass_straight_to_the_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, selected, choice = _publish(tmp_path, "Joined")
    assert choice == "packed_result"
    x: torch.Tensor = torch.randn(4, 3, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))

        def redundant(*args: object, **kwargs: object) -> None:
            pytest.fail("A warm joined projection must use the packed matrix directly")

        with monkeypatch.context() as patch:
            patch.setattr(torch, "cat", redundant)
            patch.setattr(torch.Tensor, "split", redundant)
            actual: torch.Tensor = selected(-x)
        torch.testing.assert_close(actual, reference(-x))


def test_packed_storage_follows_receivers_not_invocations(tmp_path: Path) -> None:
    source: Path = tmp_path / "stack.py"
    source.write_text(
        """import torch
from torch import nn

class Reader(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
    def forward(self, x):
        return torch.cat([self.q(x), self.k(x)], dim=-1)

class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.one = Reader(12)
        self.two = Reader(24)
    def forward(self, x):
        return self.two(self.one(x) + self.one(x))
""",
        encoding="utf-8",
    )
    for time, choice in ((5, "original"), (50, "packed_result")):
        report: dict[str, Any] = compile_files(
            source,
            stage="optimize",
            entry="Stack",
            inputs={"x": [2, time, 12]},
            frozen=True,
            semantics="algebraic",
            backend="torch",
            objective="memory",
            profile={"peak_flops": 20e12, "bandwidth": 600e9, "launch_us": 3.0},
        )
        (site,) = [
            row
            for row in report["deployment"]["decisions"]
            if row["rule"] == "pack_projections"
        ]
        assert site["selected"] == choice
        costs: dict[str, Any] = {
            variant["name"]: variant["cost"] for variant in site["alternatives"]
        }
        # The two original channel matrices are live together before cat.
        # Packed weights stay live across both invocations of self.one.
        assert costs["original"]["peak_bytes"] == 2 * time * 48 * 4
        assert costs["packed_result"]["retained_bytes"] == (12 * 24 + 24 * 48) * 4
        assert costs["packed_result"]["peak_bytes"] == (12 * 24 + 24 * 48) * 4


def test_snapshot_budget_follows_nested_call_frequency(tmp_path: Path) -> None:
    # One 2 KiB cache fits alongside two live 12x16 FP32 inputs to
    # the row-wise product. The colder layer saves 3 us each time, but the
    # shared inner layer would save 2 us on each of three calls by a wrapper.
    root: Path = tmp_path / "input"
    root.mkdir()
    pair: str = """
class {name}(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(16, 16, bias=False)
        self.k = nn.Linear(16, 16, bias=False)

    def forward(self, x):
        return self.q(x) * self.k(x)
"""
    module: Path = root / "net.py"
    module.write_text(
        "from torch import nn\n"
        + pair.format(name="Hot")
        + pair.format(name="Cold")
        + """
class Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = Hot()

    def forward(self, x):
        return self.inner(x)

class Project(nn.Module):
    def __init__(self):
        super().__init__()
        self.hot = Wrapper()
        self.cold = Cold()

    def forward(self, x):
        return self.cold(self.hot(self.hot(self.hot(x))))
""",
        encoding="utf-8",
    )
    export: Path = tmp_path / "export"
    result: dict[str, Any] = compile_files(
        root,
        stage="optimize",
        entry="Project",
        inputs={"x": [12, 16]},
        backend="torch",
        frozen=True,
        semantics="algebraic",
        memory_budget="3.5KiB",
        profile={
            "measurements": {
                "net.Hot.forward:pack_projections": {"original": 10, "split_views": 8},
                "net.Cold.forward:pack_projections": {"original": 10, "split_views": 7},
            }
        },
        emit_source=export,
    )
    plan: dict[str, Any] = result["deployment"]
    assert plan["memory"]["retained_bytes"] == 2048
    assert plan["memory"]["workspace_bytes"] == 2 * 12 * 16 * 4
    assert plan["memory"]["peak_bytes"] == 3584
    assert plan["memory"]["feasible"]
    assert {
        row["symbol"]: (row["selected"], row["calls"])
        for row in plan["decisions"]
        if row["rule"] == "pack_projections"
    } == {
        "net.Hot.forward": ("split_views", 3),
        "net.Cold.forward": ("original", 1),
    }
    original: Any = runpy.run_path(str(module))["Project"]().eval()
    direct: Any = runpy.run_path(str(export / "net.py"))["Project"]().eval()
    direct.load_state_dict(original.state_dict(), strict=True)
    with torch.inference_mode():
        sample: Any = torch.randn(12, 16)
        torch.testing.assert_close(direct(sample), original(sample))


def test_symbolic_snapshot_is_an_option_not_an_estimated_memory_win(
    tmp_path: Path,
) -> None:
    model: Path = tmp_path / "model.py"
    model.write_text(_SOURCE, encoding="utf-8")

    def select(**kwargs: Any) -> dict[str, Any]:
        doc: dict[str, Any] = compile_files(
            model,
            stage="optimize",
            entry="Joined",
            backend="torch",
            frozen=True,
            semantics="algebraic",
            **kwargs,
        )
        # Joined inherits the parameters, not the overridden Shared.forward.
        (site,) = [
            d for d in doc["deployment"]["decisions"] if d["rule"] == "pack_projections"
        ]
        assert site["symbol"] == "model.Joined.forward"
        return site

    assert select()["selected"] == "packed_result"
    memory: dict[str, Any] = select(objective="memory")
    assert memory["selected"] == "original"
    assert "persistent" in memory["reason"]
    costs: dict[str, int] = {"original": 8192, "packed_result": 1024}
    chosen: dict[str, Any] = select(
        objective="memory", profile={"peak_measurements": {memory["site"]: costs}}
    )
    assert chosen["selected"] == "packed_result"
    assert chosen["peak_saving_bytes"] == 7168


@pytest.mark.parametrize("entry", ["Shared", "Public", "Matrix", "Joined"])
def test_static_projection_layout_and_reload(tmp_path: Path, entry: str) -> None:
    reference, selected, choice = _publish(
        tmp_path, entry, dispatch="static", materialize=entry == "Public"
    )
    assert choice != "original"
    source: str = (tmp_path / "optimized/network.py").read_text(encoding="utf-8")
    assert "weights_eligible" not in source and "._version" not in source
    assert (".split(widths" in source) == (entry not in {"Joined", "Matrix"})
    assert (".clone(memory_format=" in source) == (entry == "Public")
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))
        torch.testing.assert_close(selected(-x), reference(-x))
        next(reference.parameters()).zero_()
        selected.load_state_dict(reference.state_dict(), strict=True)
        torch.testing.assert_close(selected(x), reference(x))


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
def test_cold_compiled_snapshot_outlives_cuda_graph_replays(
    tmp_path: Path, dispatch: Dispatch
) -> None:
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or not hasattr(torch.Tag, "cudagraph_unsafe")
    ):
        pytest.skip("CUDA graph partitioning required")
    pytest.importorskip("triton")
    reference, selected, choice = _publish(tmp_path, "Joined", dispatch=dispatch)
    assert choice == "packed_result"
    reference.cuda()
    selected.cuda()

    # A second use inside the cold graph must consume the transient
    # weight, leaving the snapshot exclusively owned by the model.
    compiled: Any = torch.compile(
        selected.twice, mode="reduce-overhead", fullgraph=True
    )
    with torch.inference_mode():
        for _ in range(3):
            reference.k.weight.uniform_(-0.2, 0.2)
            selected.load_state_dict(reference.state_dict(), strict=True)
            # Cover warmup, graph recording and replay both before and after
            # the checkpoint update. No preceding eager call to selected.
            for _ in range(5):
                x: torch.Tensor = torch.randn(2, 5, 12, device="cuda")
                torch.testing.assert_close(
                    compiled(x), reference(x) + reference(x.square())
                )


def test_materialization_is_a_physical_launch(tmp_path: Path) -> None:
    # Three projections need four launches when every slice must be cloned.
    _, _, choice = _publish(tmp_path, "Layout")
    assert choice == "original"


@pytest.mark.parametrize(
    ("entry", "layout"), [("LateSplit", "split_views"), ("LateCat", "packed_result")]
)
def test_delayed_module_alias(tmp_path: Path, entry: str, layout: str) -> None:
    reference, selected, choice = _publish(tmp_path, entry)
    assert choice == layout
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))

        # The local k is bound *after* q has run. A forward hook can replace
        # the module before that binding, including on an already-warm pack.
        def replace(_: Any, args: Any, output: Any) -> None:
            selected.k = selected.q

        reference.k = reference.q
        with selected.q.register_forward_hook(replace):
            torch.testing.assert_close(selected(x), reference(x))


def test_positive_channel_axis_uses_the_occurrence_rank(tmp_path: Path) -> None:
    reference, selected, choice = _publish(tmp_path, "Axis")
    assert choice == "packed_result"
    with torch.inference_mode():
        for shape in ((2, 5, 12), (2, 5, 3, 12)):
            x: torch.Tensor = torch.randn(shape)
            torch.testing.assert_close(selected(x), reference(x))


@pytest.mark.parametrize("dispatch", ["static", "multiversion"])
def test_delegated_projection_reads_the_leaf_and_observes_outer_calls(
    tmp_path: Path, dispatch: Dispatch
) -> None:
    reference, selected, choice = _publish(tmp_path, "Delegated", dispatch=dispatch)
    assert choice == "packed_result"
    x: torch.Tensor = torch.randn(2, 5, 12)
    with torch.inference_mode():
        torch.testing.assert_close(selected(x), reference(x))
        if dispatch == "multiversion":

            def shift(_: Any, args: Any, output: Any) -> Any:
                return output + 3

            for module in (selected.q, selected.q.proj):
                with (
                    module.register_forward_hook(shift),
                    reference.q.register_forward_hook(shift),
                ):
                    torch.testing.assert_close(selected(x), reference(x))
