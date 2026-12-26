"""Exercise an emitted decoder through the author's own generation API."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from proofline.source import Backend, compile_files, from_ir

pytest.importorskip("torch")
import torch
from torch import Tensor, nn

_NET: str = """import torch
from torch import nn
from torch.nn import functional as F

def rotate(query, key, cosine, sine):
    a, b = query.reshape(query.shape[:-1] + (-1, 2)).unbind(-1)
    c, d = key.reshape(key.shape[:-1] + (-1, 2)).unbind(-1)
    cosine = cosine.view(1, query.size(1), 1, 2)
    sine = sine.view(1, query.size(1), 1, 2)
    left = torch.stack((a * cosine - b * sine, a * sine + b * cosine), dim=-1).flatten(3)
    right = torch.stack((c * cosine - d * sine, c * sine + d * cosine), dim=-1).flatten(3)
    return left, right

def groups(x, copies):
    batch, length, heads, width = x.shape
    if copies == 1:
        return x
    return x[:, :, :, None, :].expand(batch, length, heads, copies, width).reshape(batch, length, heads * copies, width)

class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(16, 16, bias=False)
        self.k = nn.Linear(16, 8, bias=False)
        self.v = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(16, 16, bias=False)
        self.copies = 2

    def forward(self, x, cosine, sine):
        batch, length, _ = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        q = q.view(batch, length, 4, 4)
        k = k.view(batch, length, 2, 4)
        v = v.view(batch, length, 2, 4)
        q, k = rotate(q, k, cosine, sine)
        k = groups(k, self.copies)
        v = groups(v, self.copies)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out(y)

class Cell(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = Mixer()
        self.norm = nn.LayerNorm(16)
        self.ff = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 16))

    def forward(self, x, cosine, sine):
        x = x + self.mix(self.norm(x), cosine, sine)
        return x + self.ff(x)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lookup = nn.Embedding(29, 16)
        self.stack = nn.ModuleList(Cell() for _ in range(2))
        self.norm = nn.LayerNorm(16)
        self.head = nn.Linear(16, 29, bias=False)
        self.limit = 12
        angles = torch.outer(torch.arange(self.limit), torch.tensor([1., 0.1]))
        self.register_buffer("cosine", angles.cos(), persistent=False)
        self.register_buffer("sine", angles.sin(), persistent=False)

    def forward(self, tokens, targets=None):
        batch, length = tokens.shape
        x = self.lookup(tokens)
        cosine = self.cosine[:length]
        sine = self.sine[:length]
        for cell in self.stack:
            x = cell(x, cosine, sine)
        x = self.norm(x)
        if targets is not None:
            scores = self.head(x)
        else:
            scores = self.head(x[:, [-1], :])
        return scores

    @torch.inference_mode()
    def generate(self, history, steps, sample=False):
        for _ in range(steps):
            context = history if history.size(1) <= self.limit else history[:, -self.limit:]
            scores = self(context)
            scores = scores[:, -1, :]
            if sample:
                token = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)
            else:
                _, token = torch.topk(scores, k=1, dim=-1)
            history = torch.cat((history, token), dim=1)
        return history
"""


@pytest.fixture(autouse=True)
def _weights() -> Iterator[None]:
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(527)
        yield


def _publish(
    root: Path, source: str = _NET, *, backend: Backend = "torch", **options: Any
) -> tuple[nn.Module, nn.Module, list[dict[str, Any]]]:
    folder: Path = root / "source"
    folder.mkdir()
    path: Path = folder / "network.py"
    path.write_bytes(source.encode("utf-8"))
    target: Path = root / "published"
    patch: Path = root / "deployed.patch"
    report: dict[str, Any] = compile_files(
        folder,
        stage="optimize",
        entry="Net",
        inputs={"tokens": {"shape": [2, 5], "dtype": "int64"}},
        backend=backend,
        frozen=True,
        semantics="numerical",
        emit_source=target,
        emit_patch=patch,
        **options,
    )
    assert path.read_bytes() == source.encode("utf-8")
    before: nn.Module = runpy.run_path(str(path))["Net"]().eval()
    after: nn.Module = runpy.run_path(str(target / path.name))["Net"]().eval()
    after.load_state_dict(before.state_dict(), strict=True)
    return before, after, report["deployment"]["decisions"]


@dataclass
class _Calls:
    # Observe the published module at tensor boundaries. Installing model
    # hooks would request observable full-prefix intermediate results.
    embeddings: list[int] = field(default_factory=list)
    attention: list[tuple[int, int, int]] = field(default_factory=list)
    scores: list[Tensor] = field(default_factory=list)

    def observe(self, patch: pytest.MonkeyPatch) -> None:
        embedding: Any = nn.functional.embedding
        attend: Any = nn.functional.scaled_dot_product_attention
        topk: Any = torch.topk

        def lookup(tokens: Tensor, *args: Any, **kw: Any) -> Tensor:
            self.embeddings.append(tokens.size(-1))
            return embedding(tokens, *args, **kw)

        def mix(
            query: Tensor, key: Tensor, value: Tensor, *args: Any, **kw: Any
        ) -> Tensor:
            self.attention.append((query.size(-2), key.size(-2), value.size(-2)))
            return attend(query, key, value, *args, **kw)

        def readout(logits: Tensor, *args: Any, **kw: Any) -> Any:
            self.scores.append(logits.clone())
            return topk(logits, *args, **kw)

        patch.setattr(nn.functional, "embedding", lookup)
        patch.setattr(nn.functional, "scaled_dot_product_attention", mix)
        patch.setattr(torch, "topk", readout)

    def clear(self) -> None:
        self.embeddings.clear()
        self.attention.clear()
        self.scores.clear()


@pytest.mark.parametrize(
    ("options", "winner"),
    [
        ({"backend": "auto"}, "graph_kv"),
        ({}, "graph_kv"),
        ({"cuda_graphs": False}, "compact_kv"),
        ({"backend": "inductor"}, "compact_kv"),
        ({"profile": {"vendor": "amd"}}, "compact_kv"),
        ({"profile": {"choices": {"decode_cache": "compact_kv"}}}, "compact_kv"),
    ],
)
def test_runtime_length_selects_reuse_without_inventing_a_price(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
    winner: str,
) -> None:
    reference, exported, decisions = _publish(tmp_path, **options)
    choice: dict[str, Any] = next(d for d in decisions if d["rule"] == "decode_cache")
    assert choice["selected"] == winner and choice["state_owner"] == "request"
    assert choice["latency_saving_us"] is None
    assert choice["requested"] == ("choices" in options.get("profile", {}))
    source: str = (tmp_path / "published" / "network.py").read_text()
    assert ("class _proofline_GraphDecode" in source) == (winner == "graph_kv")
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    calls: _Calls = _Calls()
    calls.observe(monkeypatch)
    # One exported artifact can serve both single-token and longer requests.
    # On a CPU even the CUDA-capable variant uses live-prefix compact views.
    for steps in (0, 1, 2, 3, 8):
        expected: Tensor = reference.generate(tokens, steps)
        calls.clear()
        assert torch.equal(exported.generate(tokens, steps), expected)
        assert calls.embeddings == ([5] + [1] * (steps - 1) if steps else [])


@pytest.mark.parametrize(
    ("source", "variant"),
    [
        (_NET, "compact_kv"),
        (
            _NET.replace("self(context)", "self.forward(context)")
            .replace("query.size(1)", "-1")
            .replace(
                "torch.cat((history, token), dim=1)",
                "torch.concat([history, token], -1)",
            ),
            "compact_kv",
        ),
        (
            _NET.replace("nn.Linear(16, 8,", "nn.Linear(16, 16,")
            .replace("length, 2, 4)", "length, 4, 4)")
            .replace("        k = groups(k, self.copies)\n", "")
            .replace("        v = groups(v, self.copies)\n", ""),
            "compact_kv",
        ),
        (_NET, "graph_kv"),
    ],
    ids=["call", "direct-forward", "equal-heads", "graph-on-cpu"],
)
def test_generate_reuses_only_an_unchanged_causal_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, variant: str
) -> None:
    reference, exported, decisions = _publish(
        tmp_path,
        source,
        decode_steps=6,
        profile={"vendor": "nvidia", "choices": {"decode_cache": variant}},
    )
    by_rule: dict[str, str] = {d["rule"]: d["selected"] for d in decisions}
    assert by_rule["decode_cache"] == variant
    assert by_rule["pack_projections"] == "split_views"
    calls: _Calls = _Calls()
    calls.observe(monkeypatch)
    for batch, length, steps in ((2, 5, 6), (2, 5, 3), (1, 10, 7), (2, 16, 3)):
        tokens: Tensor = torch.randint(0, 29, (batch, length))
        calls.clear()
        expected: Tensor = reference.generate(tokens, steps)
        scores: list[Tensor] = calls.scores.copy()
        calls.clear()
        actual: Tensor = exported.generate(tokens, steps)
        assert torch.equal(actual, expected)
        # Check logits, not just argmax. With causal=True, a 1 x S SDPA
        # would expose key zero instead of the full growing prefix.
        assert len(calls.scores) == len(scores) == steps
        torch.testing.assert_close(calls.scores, scores, atol=1e-5, rtol=1e-5)
        visible: list[int] = [min(12, length + i) for i in range(steps)]
        # Once the left edge moves, all prior states change. A new
        # request with the same shape must also restart from prefill.
        fresh: list[int] = [
            1 if i and length + i <= 12 else n for i, n in enumerate(visible)
        ]
        assert calls.embeddings == fresh
        assert len(calls.attention) == steps * 2
        for i, n in enumerate(visible):
            first, final = calls.attention[2 * i : 2 * i + 2]
            assert first == (fresh[i], n, n)
            assert final[1:] == (n, n)
            assert final[0] in {1, fresh[i]}
    assert torch.equal(exported.generate(tokens, 0), tokens)
    reference.load_state_dict(exported.state_dict(), strict=True)
    if shutil.which("git"):
        checkout: Path = tmp_path / "source"
        subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
        subprocess.run(
            ["git", "apply", str(tmp_path / "deployed.patch")], cwd=checkout, check=True
        )
        assert (checkout / "network.py").read_bytes() == (
            tmp_path / "published" / "network.py"
        ).read_bytes()


def test_compact_cache_compiles_the_prefill_and_growing_suffix_as_whole_graphs(
    tmp_path: Path,
) -> None:
    reference, deployed, decisions = _publish(
        tmp_path,
        decode_steps=8,
        profile={
            "choices": {"decode_cache": "compact_kv", "pack_projections": "original"}
        },
    )
    assert any(d["selected"] == "compact_kv" for d in decisions)
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    # Feed several cursor values through the same attention site. Dynamo
    # lifts the growing position to a symbol after its first specialization.
    deployed.compile(backend="eager", fullgraph=True)
    assert torch.equal(deployed.generate(tokens, 8), reference.generate(tokens, 8))


def test_sampling_reload_and_training_keep_the_original_contract(
    tmp_path: Path,
) -> None:
    reference, exported, decisions = _publish(
        tmp_path, decode_steps=6, profile={"choices": {"decode_cache": "compact_kv"}}
    )
    assert any(d["selected"] == "compact_kv" for d in decisions)
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    for _ in range(2):
        state: Tensor = torch.get_rng_state()
        expected: Tensor = reference.generate(tokens, 6, sample=True)
        following: Tensor = torch.rand(3)
        torch.set_rng_state(state)
        assert torch.equal(exported.generate(tokens, 6, sample=True), expected)
        assert torch.equal(torch.rand(3), following)
        with torch.no_grad():
            reference.lookup.weight.normal_()
        exported.load_state_dict(reference.state_dict(), strict=True)

    def train(model: nn.Module) -> tuple[Tensor, tuple[Tensor, ...]]:
        scores: Tensor = model.train()(tokens, targets=tokens)
        assert scores.shape == (2, 5, 29)
        grads: tuple[Tensor, ...] = torch.autograd.grad(
            scores.square().sum(), tuple(model.parameters())
        )
        return scores, grads

    torch.testing.assert_close(train(exported), train(reference), rtol=0, atol=0)


def test_shared_block_and_nested_request_keep_separate_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference, exported, decisions = _publish(
        tmp_path, decode_steps=6, profile={"choices": {"decode_cache": "compact_kv"}}
    )
    assert any(d["selected"] == "compact_kv" for d in decisions)
    # One physical module, two positions in the stack. Its two activations
    # differ even though all parameter tensors have the same identity.
    for model in (reference, exported):
        model.stack[1] = model.stack[0]
    outer: Tensor = torch.randint(0, 29, (2, 5))
    inner: Tensor = torch.randint(0, 29, (1, 3))
    expected: Tensor = reference.generate(outer, 6)
    nested: Tensor = reference.generate(inner, 3)
    captured: list[Tensor] = []
    topk: Any = torch.topk

    def interrupt(scores: Tensor, *args: Any, **kw: Any) -> Any:
        # A second generation on the same object starts before the first
        # one has consumed its cached prefix. No scheduler timing involved.
        if scores.size(0) == 2 and not captured:
            captured.append(exported.generate(inner, 3))
        return topk(scores, *args, **kw)

    monkeypatch.setattr(torch, "topk", interrupt)
    assert torch.equal(exported.generate(outer, 6), expected)
    assert len(captured) == 1 and torch.equal(captured[0], nested)


def test_saved_ir_routes_the_request_across_distinct_file_namespaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Path = tmp_path / "source"
    source.mkdir()
    mixer, rest = _NET.split("class Cell(", 1)
    cell, decoder = rest.split("class Net(", 1)
    # Each file requires a different generated identifier for the same
    # request. Its callers need the callee's spelling at keyword boundaries.
    (source / "_decode_mixer.py").write_text(
        "_proofline_kv = None\n_proofline1_kv = None\n" + mixer
    )
    (source / "_decode_cell.py").write_text(
        "from torch import nn\nfrom _decode_mixer import Mixer\n"
        "_proofline_kv = None\n\nclass Cell(" + cell
    )
    (source / "app.py").write_text(
        "import torch\nfrom torch import nn\nfrom torch.nn import functional as F\n"
        "from _decode_cell import Cell\n\nclass Net(" + decoder
    )
    config: dict[str, Any] = {
        "stage": "optimize",
        "entry": "Net",
        "inputs": {"tokens": {"shape": [2, 5], "dtype": "int64"}},
        "backend": "torch",
        "semantics": "numerical",
        "frozen": True,
        "decode_steps": 6,
        "profile": {"choices": {"decode_cache": "compact_kv"}},
    }
    image: dict[str, Any] = json.loads(json.dumps(compile_files(source)))
    compile_files(source, emit_patch=tmp_path / "direct.patch", **config)
    target: Path = tmp_path / "replay"
    report: dict[str, Any] = from_ir(
        image,
        project_root=source,
        emit_source=target,
        emit_patch=tmp_path / "replay.patch",
        **config,
    )
    deployment: dict[str, Any] = report["deployment"]
    assert deployment["replay_entries"] == ["app.Net.forward"]
    (companion,) = deployment["companions"]
    assert set(deployment["files"]) == {
        "app.py",
        "_decode_cell.py",
        "_decode_mixer.py",
        companion["name"],
    }
    assert (tmp_path / "direct.patch").read_bytes() == (
        tmp_path / "replay.patch"
    ).read_bytes()
    (tmp_path / "flat.py").write_text(_NET)
    original: nn.Module = runpy.run_path(str(tmp_path / "flat.py"))["Net"]().eval()
    monkeypatch.syspath_prepend(str(target))
    try:
        model: nn.Module = runpy.run_path(str(target / "app.py"))["Net"]().eval()
        model.load_state_dict(original.state_dict(), strict=True)
        tokens: Tensor = torch.randint(0, 29, (2, 5))
        expected: Tensor = original.generate(tokens, 6)
        calls: _Calls = _Calls()
        calls.observe(monkeypatch)
        assert torch.equal(model.generate(tokens, 6), expected)
        assert calls.embeddings == [5, 1, 1, 1, 1, 1]
    finally:
        sys.modules.pop("_decode_cell", None)
        sys.modules.pop("_decode_mixer", None)


@pytest.mark.parametrize(
    ("profile", "fast", "small"),
    [
        # At this small size, KV writes cost extra launches. Keeping compact
        # heads still lowers the peak relative to an expanding full forward.
        (
            {"launch_us": 1.0, "bandwidth": 448e9, "peak_flops": 17e12, "sms": 46},
            "original",
            "compact_kv",
        ),
        # Paired timings and allocator observations can reverse both rankings.
        (
            {
                "measurements": {"decode_cache": {"original": 40, "compact_kv": 10}},
                "peak_measurements": {
                    "decode_cache": {"original": 2048, "compact_kv": 4096}
                },
            },
            "compact_kv",
            "original",
        ),
    ],
    ids=["modeled", "measured"],
)
def test_grouped_cache_quotes_the_consumed_prefix_and_competes_with_recomputation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: dict[str, Any],
    fast: str,
    small: str,
) -> None:
    def select(objective: str) -> dict[str, Any]:
        root: Path = tmp_path / objective
        root.mkdir()
        before, after, decisions = _publish(
            root,
            decode_steps=6,
            objective=objective,
            profile=profile,
            cuda_graphs=False,
        )
        choice: dict[str, Any] = next(
            d for d in decisions if d["rule"] == "decode_cache"
        )
        tokens: Tensor = torch.randint(0, 29, (2, 5))
        expected: Tensor = before.generate(tokens, 6)
        with monkeypatch.context() as patch:
            calls: _Calls = _Calls()
            calls.observe(patch)
            assert torch.equal(after.generate(tokens, 6), expected)
        assert calls.embeddings == (
            [5, 1, 1, 1, 1, 1]
            if choice["selected"] == "compact_kv"
            else [5, 6, 7, 8, 9, 10]
        )
        return choice

    fastest: dict[str, Any] = select("latency")
    smallest: dict[str, Any] = select("memory")
    assert fastest["selected"] == fast
    assert smallest["selected"] == small
    quotes: dict[str, Any] = {q["name"]: q for q in fastest["alternatives"]}
    assert quotes[small]["peak_bytes"] < quotes[fast]["peak_bytes"]
    assert quotes[fast]["score_us"] < quotes[small]["score_us"]
    cached: dict[str, Any] = quotes["compact_kv"]["cost"]
    # B=2, two layer slots, K and V, two groups of four floats each. The
    # final token is sampled, not consumed, so only 5+6-1 rows are stored.
    assert cached["retained_bytes"] == 2 * 2 * 2 * 2 * 4 * 4 * (5 + 6 - 1)
    assert cached["work"] < quotes["original"]["cost"]["work"]


def test_shared_weights_and_request_history_have_separate_owners(
    tmp_path: Path,
) -> None:
    source: Path = tmp_path / "model.py"
    source.write_text(_NET)

    def price(length: int | str, cache: str) -> dict[str, Any]:
        report: dict[str, Any] = compile_files(
            source,
            entry="Net",
            stage="optimize",
            backend="torch",
            frozen=True,
            semantics="numerical",
            inputs={"tokens": {"shape": [2, length], "dtype": "int64"}},
            decode_steps=6,
            profile={
                "choices": {"decode_cache": cache, "pack_projections": "split_views"}
            },
        )
        return report["deployment"]

    packed: int = 2 * 16 * (16 + 8 + 8) * 4
    for length, cache, live_rows in (
        (5, "original", 0),
        (5, "compact_kv", 10),
        (9, "compact_kv", 12),  # Window shifts before the final sample.
    ):
        plan: dict[str, Any] = price(length, cache)
        memory: dict[str, Any] = plan["memory"]
        history: int = 2 * 2 * 2 * 2 * 4 * 4 * live_rows
        assert memory["model_retained_bytes"] == packed
        assert memory["request_retained_bytes"] == history
        assert memory["retained_bytes"] == packed + history
        owners: dict[str, str] = {
            d["rule"]: d["state_owner"] for d in plan["decisions"] if "state_owner" in d
        }
        assert owners["pack_projections"] == "model"
        assert owners.get("decode_cache") == ("request" if live_rows else None)

    symbolic: dict[str, Any] = price("T", "compact_kv")
    assert symbolic["memory"]["request_retained_bytes"] is None
    assert any(d.get("state_owner") == "request" for d in symbolic["decisions"])


def test_graph_footprint_precedes_capture_calibration(tmp_path: Path) -> None:
    path: Path = tmp_path / "model.py"
    path.write_text(_NET)
    target: dict[str, Any] = {
        "vendor": "nvidia",
        "sms": 46,
        "launch_us": 1.0,
        "peak_flops": 17e12,
        "bandwidth": 448e9,
    }

    def select(length: int, **profile: Any) -> dict[str, Any]:
        result: dict[str, Any] = compile_files(
            path,
            stage="optimize",
            entry="Net",
            inputs={"tokens": {"shape": [2, length], "dtype": "int64"}},
            frozen=True,
            decode_steps=6,
            semantics="numerical",
            profile={**target, **profile},
        )
        return next(
            row
            for row in result["deployment"]["decisions"]
            if row["rule"] == "decode_cache"
        )

    cold: dict[str, Any] = select(5)
    options: dict[str, Any] = {q["name"]: q for q in cold["alternatives"]}
    graph: dict[str, Any] = options["graph_kv"]
    assert (
        graph["cost"]["retained_bytes"]
        > options["compact_kv"]["cost"]["retained_bytes"]
    )
    assert graph["peak_bytes"] is not None and graph["score_us"] is None
    assert cold["selected"] == "graph_kv" and not cold["requested"]
    # A device-only quote describes both alternatives but can't price
    # avoided Python submissions against a one-time capture.
    assert options["original"]["cost"]["us"] > 0
    assert options["original"]["score_us"] is None
    assert cold["latency_saving_us"] is None
    assert select(5, host_launch_us=50, graph_capture_us=300)["selected"] == "graph_kv"
    assert select(5, host_launch_us=50, graph_capture_us=1e5)["selected"] == "original"
    assert select(5, objective="memory")["selected"] == "compact_kv"
    observed: dict[str, Any] = select(
        5, measurements={"decode_cache": {"original": 90, "compact_kv": 20}}
    )
    assert observed["selected"] == "compact_kv"
    assert observed["latency_saving_us"] == 70
    # Window 12 leaves two incremental inputs: no useful capture amortization.
    assert all(a["name"] != "graph_kv" for a in select(10)["alternatives"])


def test_generation_can_select_the_final_row_at_the_caller(tmp_path: Path) -> None:
    source: str = _NET.replace("self.head(x[:, [-1], :])", "self.head(x)").replace(
        "y = F.scaled_dot_product_attention(q, k, v, is_causal=True)",
        "causal = True\n        y = F.scaled_dot_product_attention(q, k, v, is_causal=(causal))",
    )
    reference, exported, decisions = _publish(
        tmp_path,
        source,
        decode_steps=6,
        profile={"choices": {"decode_cache": "compact_kv"}},
    )
    assert any(d["selected"] == "compact_kv" for d in decisions)
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    assert torch.equal(reference.generate(tokens, 6), exported.generate(tokens, 6))
    torch.testing.assert_close(reference(tokens), exported(tokens))


@pytest.mark.parametrize(
    ("source", "settings"),
    [
        (_NET, {"decode_steps": 1}),
        (_NET.replace("is_causal=True", "is_causal=False"), {"decode_steps": 6}),
        (_NET.replace("(history, token)", "(token, history)"), {"decode_steps": 6}),
        (
            _NET.replace(
                "history = torch.cat",
                "history[:, :1].copy_(token)\n            history = torch.cat",
            ),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("self.lookup(tokens)", "self.lookup(tokens).cumsum(dim=1)"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("x = self.norm(x)", "x = self.norm(x.cumsum(dim=1))"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("x + self.ff(x)", "x + self.ff(x).cumsum(dim=1)"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("k = groups(k", "k = k.cumsum(dim=1)\n        k = groups(k"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("is_causal=True", "is_causal=True, dropout_p=0.25"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace(
                "return left, right",
                "return left, right + right.mean(dim=1, keepdim=True)",
            ),
            {"decode_steps": 6},
        ),
        (
            _NET.replace(
                "class Cell(",
                "def aggregate(y):\n    return y.mean(dim=1, keepdim=True)\n\nclass Cell(",
            ).replace("x + self.ff(x)", "x + aggregate(self.ff(x))"),
            {"decode_steps": 6},
        ),
        (
            _NET.replace("self.head(x[:, [-1], :])", "self.head(x)").replace(
                "scores = scores[:, -1, :]", "scores = scores.mean(dim=1)"
            ),
            {"decode_steps": 6},
        ),
    ],
    ids=[
        "ordinary-forward",
        "bidirectional",
        "prepend",
        "prefix-write",
        "scan-before",
        "scan-after",
        "scan-inside",
        "key-scan",
        "fixed-dropout",
        "rotary-mean",
        "helper-mean",
        "full-output-consumer",
    ],
)
def test_only_plan_reuse_for_a_growing_causal_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    settings: dict[str, int],
) -> None:
    reference, exported, decisions = _publish(tmp_path, source, **settings)
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    calls: _Calls = _Calls()
    calls.observe(monkeypatch)
    state: Tensor = torch.get_rng_state()
    expected: Tensor = reference.generate(tokens.clone(), 6)
    scores: list[Tensor] = calls.scores.copy()
    following: Tensor = torch.rand(3)
    calls.clear()
    torch.set_rng_state(state)
    assert torch.equal(exported.generate(tokens.clone(), 6), expected)
    assert torch.equal(torch.rand(3), following)
    torch.testing.assert_close(calls.scores, scores, atol=1e-5, rtol=1e-5)
    assert all(d["rule"] != "decode_cache" for d in decisions)


def test_row_and_decode_arguments_share_source_delimiters(tmp_path: Path) -> None:
    # Both transformations extend the same two callees independently.
    # Preserve the user's positional-only boundary, parenthesized argument,
    # trailing comma and comments, including source with CRLF endings.
    source: str = (
        _NET.replace(
            "def forward(self, tokens, targets=None):",
            "def forward(self, tokens, /, *, targets=None):",
        )
        .replace(
            "def forward(self, x, cosine, sine):",
            "def forward(self, x, cosine, sine, *args, **options):",
            1,
        )
        .replace(
            "def forward(self, x, cosine, sine):",
            "def forward(\n        self, x, cosine, sine,  # phases\n    ):",
        )
        .replace(
            "self.mix(self.norm(x), cosine, sine)",
            "self.mix(\n            self.norm(x), cosine, ((sine)),  # last argument\n        )",
        )
        .replace("\n", "\r\n")
    )
    reference, exported, decisions = _publish(
        tmp_path, source, inference=True, cuda_graphs=False
    )
    selected: dict[str, str] = {d["rule"]: d["selected"] for d in decisions}
    assert selected["decode_cache"] == "compact_kv"
    assert selected["row_demand"] == "attention_tail"
    published: bytes = (tmp_path / "published" / "network.py").read_bytes()
    assert b"# phases\r\n" in published and b"# last argument\r\n" in published
    tokens: Tensor = torch.randint(0, 29, (2, 5))
    with torch.inference_mode():
        torch.testing.assert_close(
            exported(tokens, targets=tokens), reference(tokens, targets=tokens)
        )
        assert torch.equal(exported.generate(tokens, 4), reference.generate(tokens, 4))
