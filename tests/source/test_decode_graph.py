"""Verify the shipped request-local CUDA replay variant, including its compact head layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")
import torch
from test_decode_generation import _NET, _publish
from torch import Tensor, nn
from torch.nn import functional as F


def _graph(tmp_path: Path) -> tuple[nn.Module, nn.Module, type[Any]]:
    original, emitted, decisions = _publish(tmp_path, backend="auto")
    choice: dict[str, Any] = next(
        item for item in decisions if item["rule"] == "decode_cache"
    )
    assert choice["selected"] == "graph_kv" and not choice["requested"]
    source: str = (tmp_path / "published" / "network.py").read_text()
    assert ".attend(q, k, v)" in source
    return (
        original,
        emitted,
        type(emitted).forward.__globals__["_proofline_GraphDecode"],
    )


def test_grouped_decoding_matches_expanded_heads_at_partial_capacity(
    tmp_path: Path,
) -> None:
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(1303)
        _, owner, state = _graph(tmp_path)
        tokens: Tensor = torch.zeros(3, 5, dtype=torch.long)
        request: Any = state(owner, tokens, 8, 12)
        # Reuse the emitted device computation on CPU. Three adjacent
        # query heads belong to each group; value width differs from key.
        request.enabled = True
        query: Tensor = torch.randn(3, 6, 1, 8)
        k: Tensor = request.reserve(torch.randn(3, 5, 2, 8)).transpose(1, 2)
        v: Tensor = request.reserve(torch.randn(3, 5, 2, 4)).transpose(1, 2)
        assert k.is_contiguous() and v.is_contiguous()
        k.normal_()
        v.normal_()
        request.bias = torch.zeros(1, 12)
        request.bias[:, 7:] = float("-inf")
        expected: Tensor = F.scaled_dot_product_attention(
            query,
            k[:, :, :7].repeat_interleave(3, 1),
            v[:, :, :7].repeat_interleave(3, 1),
        )
        torch.testing.assert_close(request.attend(query, k, v), expected)


@pytest.mark.parametrize("repeats", ["2", "q.size(2) // v.size(2)"])
def test_inline_rotation_and_head_expansion_have_the_same_history_edges(
    tmp_path: Path,
    repeats: str,
) -> None:
    # Keep the math intact and vary both the function boundary and the
    # spelling of replication; no source name identifies a compact lane.
    body: str = (
        _NET.split("def rotate(query, key, cosine, sine):\n", 1)[1]
        .split("    return left, right", 1)[0]
        .replace("query", "q")
        .replace("key", "k")
    )
    inline: str = "\n".join("    " + line for line in body.splitlines())
    source: str = (
        _NET.replace(
            "        q, k = rotate(q, k, cosine, sine)",
            inline + "\n        q = left\n        k = right",
        )
        .replace("groups(k, self.copies)", "groups(copies=self.copies, x=k)")
        .replace("groups(v, self.copies)", f"v.repeat_interleave({repeats}, dim=-2)")
        .replace(
            "is_causal=True)",
            "is_causal=True, dropout_p=0.25 if self.training else 0.0)",
        )
    )
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(1303)
        reference, published, decisions = _publish(tmp_path, source)
        assert any(row["selected"] == "graph_kv" for row in decisions)
        emitted: str = (tmp_path / "published" / "network.py").read_text()
        assert ".attend(q, k, v)" in emitted
        history: Tensor = torch.randint(0, 29, (2, 11))
        request: Any = type(published).forward.__globals__["_proofline_GraphDecode"](
            published, history[:, :4], 8, 12
        )
        for length in range(4, 12):
            context: Tensor = history[:, :length]
            actual: Tensor = request.step(published, context)
            torch.testing.assert_close(actual, reference(context), atol=1e-5, rtol=1e-5)
        assert len(request.slots) == 2
        assert all(k.size(2) == v.size(2) == 2 for k, v in request.slots)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
def test_graph_replays_live_positions_and_drops_state_on_shift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device: int = torch.cuda.current_device()
    with torch.random.fork_rng(devices=[device]):
        torch.random.default_generator.manual_seed(1437)
        torch.cuda.manual_seed(1437)
        original, emitted, state = _graph(tmp_path)
        original.cuda()
        emitted.cuda()
        stream: torch.cuda.Stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        calls: list[int] = []
        replay: Any = torch.cuda.CUDAGraph.replay

        def observe(graph: torch.cuda.CUDAGraph) -> None:
            calls.append(id(graph))
            replay(graph)

        monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", observe)
        with torch.inference_mode(), torch.cuda.stream(stream):
            tokens: Tensor = torch.randint(0, 29, (2, 5), device="cuda")
            for steps, replays in ((2, 0), (3, 0), (4, 2)):
                assert torch.equal(
                    emitted.generate(tokens, steps), original.generate(tokens, steps)
                )
                assert len(calls) == replays
                calls.clear()
            expected: Tensor = original.generate(tokens, 8)
            actual: Tensor = emitted.generate(tokens, 8)
            assert torch.equal(actual, expected)
            # One prefill, one real warm-up, one capture reused six times.
            assert len(calls) == 6 and len(set(calls)) == 1
            request: Any = state(emitted, tokens, 11, 12)
            scores: list[Tensor] = []
            wanted: list[Tensor] = []
            for length in range(5, 14):
                context: Tensor = expected[:, :length][:, -12:]
                scores.append(request.step(emitted, context))
                wanted.append(original(context))
                if length == 12:
                    assert request.graph is not None
                    assert request.cursor.item() == 12
                    assert len(request.slots) == 2
                    assert request.slots[0][0].shape == (2, 12, 2, 4)
            assert request.graph is None and not request.slots
            # Later replays must not overwrite previously returned scores.
            torch.testing.assert_close(scores, wanted, rtol=2e-5, atol=2e-5)
            changed: Tensor = tokens.roll(1, 0)
            original.head.weight.neg_()
            emitted.load_state_dict(original.state_dict(), strict=True)
            assert torch.equal(
                emitted.generate(changed, 8), original.generate(changed, 8)
            )

            observed: list[int] = []
            calls.clear()
            with emitted.lookup.register_forward_pre_hook(
                lambda _, args: observed.append(args[0].size(1))
            ):
                assert torch.equal(
                    emitted.generate(changed, 6), original.generate(changed, 6)
                )
            assert len(observed) == 6 and not calls
        stream.synchronize()


def test_paired_cast_helper_keeps_compact_lanes_and_keyword_order(
    tmp_path: Path,
) -> None:
    source: str = (
        _NET.split("def rotate(", 1)[0]
        + "def convert(q, k):\n    return q, k.float()\n\n"
        + "def groups("
        + _NET.split("def groups(", 1)[1]
    ).replace("rotate(q, k, cosine, sine)", "convert(k=k, q=q)")
    reference, optimized, decisions = _publish(tmp_path, source, cuda_graphs=False)
    assert any(d["selected"] == "compact_kv" for d in decisions)
    prompt: Tensor = torch.randint(0, 29, (2, 6))
    with torch.inference_mode():
        assert torch.equal(optimized.generate(prompt, 8), reference.generate(prompt, 8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
def test_sequential_requests_reuse_workspace_but_live_requests_do_not(
    tmp_path: Path,
) -> None:
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(1303)
        reference, model, state = _graph(tmp_path)
        reference.cuda()
        model.cuda()
        with torch.inference_mode():
            history: Tensor = torch.arange(24, device="cuda").view(2, 12)

            def start(tokens: Tensor) -> Any:
                # The third step captures its real decode graph.
                request: Any = state(model, tokens[:, :5], 8, 12)
                for size in range(5, 8):
                    request.step(model, tokens[:, :size])
                assert request.graph is not None
                return request

            first: Any = start(history)
            second: Any = start(history.flip(0))
            second_pool: tuple[int, int] = second.graph.pool()
            assert first.graph.pool() != second_pool
            second.discard()
            other: Tensor = history.flip(1)
            third: Any = start(other)
            assert third.graph.pool() == second_pool
            for size in range(8, 13):
                for request, tokens in ((first, history), (third, other)):
                    x: Tensor = tokens[:, :size]
                    torch.testing.assert_close(
                        request.step(model, x), reference(x), rtol=2e-5, atol=2e-5
                    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph replay")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_static_capacity_and_device_side_live_lengths(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("bfloat16 unavailable")
    # Head width eight is compatible with the native varlen kernel.
    source: str = (
        _NET.replace("length, 4, 4)", "length, 2, 8)")
        .replace("length, 2, 4)", "length, 1, 8)")
        .replace("query.size(1), 1, 2)", "query.size(1), 1, 4)")
        .replace("[1., 0.1]", "[1., 0.1, 0.01, 0.001]")
    )
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(1437)
        original, emitted, _ = _publish(
            tmp_path,
            source,
            decode_steps=8,
            dtype="bf16" if dtype == torch.bfloat16 else "fp16",
            profile={"vendor": "nvidia", "choices": {"decode_cache": "graph_kv"}},
        )
        original.to("cuda", dtype=dtype)
        emitted.to("cuda", dtype=dtype)
        state: type[Any] = type(emitted).forward.__globals__["_proofline_GraphDecode"]
        history: Tensor = torch.arange(24, device="cuda").view(2, 12)
        with torch.inference_mode():
            request: Any = state(emitted, history[:, :5], 8, 12)
            for length in range(5, 13):
                prefix: Tensor = history[:, :length]
                actual: Tensor = request.step(emitted, prefix)
                expected: Tensor = original(prefix)
                # Masking errors produce O(1) errors as each valid length
                # advances through padding. Compare at the author's precision.
                tolerance: float = 6 * torch.finfo(dtype).eps
                torch.testing.assert_close(
                    actual, expected, rtol=tolerance, atol=tolerance
                )
                if length == 5:
                    for _, values in request.slots:
                        values[:, length:].fill_(1024.0)
                elif request.flash is not None:
                    assert request.used.tolist() == [length, length]
                    assert request.k_start.tolist() == [0, 12, 24]
            assert request.graph is not None
