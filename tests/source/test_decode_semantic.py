"""The request plan should outlive source spelling and compilation hardware."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files, from_ir

Record = dict[str, Any]

# The value is evaluated before the key; there is no intermediate name at
# which both compact lanes exist. The request belongs to a non-unit range.
_SOURCE: str = """import torch
from torch import nn
from torch.nn import functional as F

class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.incoming = nn.Linear(12, 36)
        self.outgoing = nn.Linear(12, 12)

    def forward(self, hidden):
        b, t, d = hidden.shape
        q, k, v = self.incoming(hidden).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(
            value=v.reshape(b, t, 3, 4).permute(0, 2, 1, 3),
            key=k.reshape(b, t, 3, 4).transpose(-3, -2),
            query=q.reshape(b, t, 3, 4).transpose(1, 2), is_causal=True,
        )
        return self.outgoing(y.permute(0, 2, 1, 3).reshape(b, t, d))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = Mixer()
        self.ff = nn.Sequential(
            nn.Sequential(nn.Linear(12, 24), nn.GELU(approximate="tanh")),
            nn.Linear(24, 12),
        )

    def forward(self, hidden):
        hidden = hidden + self.mix(hidden)
        return hidden + self.ff(hidden)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(31, 12)
        self.steps = nn.Embedding(16, 12)
        self.stack = nn.ModuleList(Layer() for _ in range(2))
        self.output = nn.Linear(12, 31)
        self.window = 12

    def forward(self, indices):
        n = indices.size(-1)
        pos = torch.arange(0, n, dtype=torch.long, device=indices.device)
        x = self.steps(pos) + self.tokens(indices)
        for layer in self.stack:
            x = layer(x)
        return self.output(x)

    @torch.inference_mode()
    def sample(self, prefix, count):
        for i in range(1, 2 * count, 2):
            h = prefix[..., -self.window:]
            logits = self(h).select(dim=1, index=-1)
            token = logits.argmax(dim=1, keepdim=True)
            prefix = torch.concat([prefix, token], axis=-1)
        return prefix
"""

_OPTIONS: Record = {
    "stage": "optimize",
    "entry": "Network",
    "inputs": {"indices": {"shape": [2, 5], "dtype": "int64"}},
    "inference": True,
    "semantics": "numerical",
}


def _query(tmp_path: Path, source: str, **settings: Any) -> tuple[Record, Record]:
    file: Path = tmp_path / "request.py"
    file.write_text(source)
    image: Record = json.loads(json.dumps(compile_files(file)))
    direct: Record = compile_files(file, **{**_OPTIONS, **settings})
    file.unlink()
    return direct, image


def test_reopen_request_without_syntax_location_or_device(tmp_path: Path) -> None:
    report: Record
    image: Record
    report, image = _query(tmp_path, _SOURCE)
    for fn in image["program"]["functions"]:
        fn["location"] = None
        for item in fn["blocks"] + fn["terms"]:
            item["location"] = None
    for model in image["program"]["models"]:
        model["location"] = None
        for member in model["members"]:
            member["location"] = None
    choices: list[Record] = from_ir(image, **_OPTIONS)["optimization"]["decode_choices"]
    assert choices == report["optimization"]["decode_choices"]
    (request,) = choices
    assert request["generation"]["selects_last"]
    assert request["generation"]["window"] == "self.window"
    assert request["attention"]["key"]["user"] != request["attention"]["value"]["user"]
    assert [p["kind"] for p in request["positions"]] == ["range"]
    assert [a["name"] for a in request["alternatives"]] == ["compact_kv", "graph_kv"]
    assert "original" not in request
    cpu: Record = {
        **_OPTIONS,
        "inputs": {"indices": {"shape": [2, 5], "dtype": "int64", "device": "cpu"}},
    }
    (processor,) = from_ir(image, **cpu)["optimization"]["decode_choices"]
    assert [a["name"] for a in processor["alternatives"]] == ["compact_kv"]


def test_nested_and_flat_sequence_charge_the_same_projection_work(
    tmp_path: Path,
) -> None:
    flat: str = _SOURCE.replace(
        'nn.Sequential(nn.Linear(12, 24), nn.GELU(approximate="tanh"))',
        'nn.Linear(12, 24), nn.GELU(approximate="tanh")',
    )
    parameterized: str = _SOURCE.replace(
        "class Network(nn.Module):\n    def __init__(self):",
        "class Network(nn.Module):\n    def __init__(self, depth=2):",
    ).replace("range(2)", "range(depth)")
    costs: list[Record] = []
    for net in (flat, _SOURCE, parameterized):
        _, image = _query(tmp_path, net)
        report: Record = from_ir(image, decode_steps=6, **_OPTIONS)
        (request,) = report["optimization"]["decode_choices"]
        costs.append(request["original"])
        compact: Record = request["alternatives"][0]["cost"]
        # Batch, layers, K/V, heads, width, element bytes, consumed rows.
        assert compact["retained_bytes"] == 2 * 2 * 2 * 3 * 4 * 4 * 10
        assert compact["work"] < request["original"]["work"]
        # Count all four matrices: incoming QKV, output, up and down.
        projections: int = (
            2 * 2 * sum(range(5, 11)) * 2 * (12 * 36 + 12 * 12 + 2 * 12 * 24)
        )
        assert request["original"]["work"] > projections
    assert costs[0] == costs[1] == costs[2]


def test_legacy_calls_reenter_the_same_request_planner(tmp_path: Path) -> None:
    report: Record
    image: Record
    report, image = _query(tmp_path, _SOURCE)
    for model in image["program"]["models"]:
        model.pop("components", None)
    for fn in image["program"]["functions"]:
        fn.pop("references", None)
        if not fn["symbol"].endswith(".sample"):
            continue
        # Older images kept the receiver as input zero of an indirect call,
        # and treated the concatenate alias as an opaque Python invocation.
        for op in fn["terms"]:
            if op["target"] == "builtins.range":
                op["target"] = ""
                op["attributes"]["callee"] = "range"
            elif op["op"] == "call_module" and op["receiver"] == "self":
                op.update(
                    op="call",
                    target="",
                    receiver="",
                    inputs=[0, *op["inputs"]],
                    attributes={"callee": "self", "indirect": "true"},
                )
            elif op["op"] == "cat":
                op.update(op="call", target="torch.concat", effect="opaque")
    current: list[Record] = report["optimization"]["decode_choices"]
    assert (
        current
        and from_ir(image, **_OPTIONS)["optimization"]["decode_choices"] == current
    )


def test_suffix_locality_requires_stable_absolute_coordinates(tmp_path: Path) -> None:
    unstable: str = _SOURCE.replace("arange(0, n,", "arange(n - 1, -1, -1,")
    _, image = _query(tmp_path, unstable)
    assert from_ir(image, **_OPTIONS)["optimization"]["decode_choices"] == []


@pytest.mark.parametrize(
    ("coordinates", "index"),
    [
        ("self.steps(pos)", "range"),
        ("self.steps.weight[:n]", "table"),
    ],
)
def test_mixed_head_layouts_and_absolute_offsets_survive_a_window_shift(
    tmp_path: Path, coordinates: str, index: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch: Any = pytest.importorskip("torch")
    folder: Path = tmp_path / "source"
    folder.mkdir()
    file: Path = folder / "program.py"
    source: str = _SOURCE.replace("self.steps(pos)", coordinates)
    if index == "table":
        source = source.replace(
            "def forward(self, indices):", "def forward(self, *, indices):"
        ).replace("self(h)", "self(indices=h)")
    file.write_text(source)
    emitted: Path = tmp_path / "compiled"
    report: Record = compile_files(
        file, emit_source=emitted, backend="torch", **_OPTIONS
    )
    (request,) = report["optimization"]["decode_choices"]
    assert [p["kind"] for p in request["positions"]] == [index]
    assert any(d["selected"] == "graph_kv" for d in report["deployment"]["decisions"])
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(2026)
        reference: Any = runpy.run_path(str(file))["Network"]().eval()
        optimized: Any = runpy.run_path(str(emitted / file.name))["Network"]().eval()
        optimized.load_state_dict(reference.state_dict(), strict=True)
        lengths: list[tuple[int, int]] = []
        sdpa: Any = torch.nn.functional.scaled_dot_product_attention

        def observe(*args: Any, **kw: Any) -> Any:
            q: Any = args[0] if args else kw["query"]
            k: Any = args[1] if len(args) > 1 else kw["key"]
            lengths.append((q.size(-2), k.size(-2)))
            return sdpa(*args, **kw)

        seen: list[int] = []
        with optimized.tokens.register_forward_pre_hook(
            lambda _module, args: seen.append(args[0].size(1))
        ):
            probe: Any = torch.randint(0, 31, (2, 5))
            assert torch.equal(optimized.sample(probe, 4), reference.sample(probe, 4))
        assert seen == [5, 6, 7, 8]

        for batch, length, steps in ((2, 5, 6), (1, 9, 7), (1, 13, 3)):
            prompt: Any = torch.randint(0, 31, (batch, length))
            expected: Any = reference.sample(prompt, steps)
            lengths.clear()
            with monkeypatch.context() as patch:
                patch.setattr(
                    torch.nn.functional, "scaled_dot_product_attention", observe
                )
                actual: Any = optimized.sample(prompt, steps)
            assert torch.equal(actual, expected)
            assert lengths == [
                (
                    1 if n and length + n <= 12 else min(length + n, 12),
                    min(length + n, 12),
                )
                for n in range(steps)
                for _ in range(2)
            ]
            state: Any = type(optimized).forward.__globals__["_proofline_GraphDecode"](
                optimized, prompt, steps, 12
            )
            for i in range(steps):
                context: Any = expected[:, : length + i][:, -12:]
                logits: Any = state.step(optimized, context)
                torch.testing.assert_close(
                    logits[:, -1],
                    reference(indices=context)[:, -1],
                    atol=2e-5,
                    rtol=2e-5,
                )
