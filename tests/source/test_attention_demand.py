"""Verify the query domain and absolute mask positions in published SDPA calls."""

from __future__ import annotations

import runpy
from pathlib import Path
from typing import Any

import pytest

from proofline.source import compile_files

pytest.importorskip("torch")
import torch
from torch import Tensor, nn

_NETWORK: str = """from torch import nn
from torch.nn.functional import scaled_dot_product_attention as attend

class Recent(nn.Module):
    def forward(self, q, k, v, mask=None, causal=True, drop=0.0):
        y = attend(query=q, key=k, value=v, dropout_p=drop, scale=0.25,
                   attn_mask=mask, is_causal=causal)
        return y[..., -3:, :]
"""


def _publish(
    tmp_path: Path,
    entry: str,
    source: str,
    inputs: dict[str, list[int]] | None = None,
) -> nn.Module:
    project: Path = tmp_path / "author"
    project.mkdir()
    (project / "model.py").write_text(source, encoding="utf-8")
    output: Path = tmp_path / "export"
    compile_files(
        project,
        stage="optimize",
        entry=entry,
        inputs=inputs,
        inference=True,
        backend="torch",
        semantics="algebraic",
        emit_source=output,
    )
    return runpy.run_path(str(output / "model.py"))[entry]().eval()


def test_published_suffix_attention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attend: Any = nn.functional.scaled_dot_product_attention
    calls: list[tuple[int, int, int]] = []

    def record(query: Tensor, key: Tensor, value: Tensor, **options: Any) -> Tensor:
        calls.append((query.size(-2), key.size(-2), value.size(-2)))
        return attend(query, key, value, **options)

    monkeypatch.setattr(nn.functional, "scaled_dot_product_attention", record)
    model: nn.Module = _publish(
        tmp_path,
        "Recent",
        _NETWORK,
        {"q": [2, 2, 7, 8], "k": [2, 2, 11, 8], "v": [2, 2, 11, 8]},
    )
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(101)
        # A non-square causal mask starts at row L - 3 of the original
        # matrix. Right-aligning to S - 3 would read different keys.
        for length, keys in ((7, 11), (11, 7), (9, 9), (2, 6)):
            q: Tensor = torch.randn(2, 2, length, 8)
            k: Tensor = torch.randn(2, 2, keys, 8)
            v: Tensor = torch.randn_like(k)
            masks: tuple[Tensor | None, ...] = (
                None,
                torch.randn(length, keys),
                torch.rand(2, 1, length, keys) > 0.4,
                torch.rand(2, 1, 1, keys) > 0.4,
            )
            for mask in masks:
                causal: bool = mask is None
                expected: Tensor = attend(
                    q, k, v, attn_mask=mask, is_causal=causal, scale=0.25
                )
                calls.clear()
                actual: Tensor = model(q, k, v, mask, causal)
                assert calls == [(min(3, length), keys, keys)]
                torch.testing.assert_close(actual, expected[..., -3:, :])

        # SDPA applies an explicit nonzero dropout even in eval mode. Keep
        # the same random draws both for this suffix and subsequent work.
        q = torch.randn(2, 2, 17, 8)
        state: Tensor = torch.get_rng_state()
        expected = attend(q, q, q, is_causal=True, dropout_p=0.2, scale=0.25)
        following: Tensor = torch.rand(4)
        torch.set_rng_state(state)
        calls.clear()
        actual = model(q, q, q, drop=0.2)
        assert calls == [(17, 17, 17)]
        torch.testing.assert_close(actual, expected[..., -3:, :])
        torch.testing.assert_close(torch.rand(4), following, rtol=0, atol=0)


def test_positive_axis_may_index_heads_in_a_later_invocation(tmp_path: Path) -> None:
    model: nn.Module = _publish(
        tmp_path,
        "Tail",
        """from torch import nn
class Tail(nn.Module):
    def forward(self, x):
        y = nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
        return y[:, -1:, :]
""",
        {"x": [2, 9, 8]},
    )
    with torch.inference_mode():
        for shape in ((2, 9, 8), (2, 3, 9, 8)):
            x: Tensor = torch.randn(shape)
            expected: Tensor = nn.functional.scaled_dot_product_attention(
                x, x, x, is_causal=True
            )
            torch.testing.assert_close(model(x), expected[:, -1:, :])


@pytest.mark.parametrize("shape", ("pairs, -1", "-1, 2 * heads * width"))
def test_grouping_adjacent_tokens_is_not_a_head_merge(
    tmp_path: Path, shape: str
) -> None:
    model: nn.Module = _publish(
        tmp_path,
        "Pairs",
        f"""from torch import nn
class Pairs(nn.Module):
    def forward(self, x):
        batch, heads, length, width = x.shape
        pairs = length // 2
        y = nn.functional.scaled_dot_product_attention(x, x, x)
        return y.transpose(1, 2).reshape(batch, {shape})[:, -1:, :]
""",
    )
    with torch.inference_mode():
        x: Tensor = torch.randn(2, 4, 10, 8)
        last: Tensor = nn.functional.scaled_dot_product_attention(x, x, x)[..., -2:, :]
        torch.testing.assert_close(model(x), last.transpose(1, 2).reshape(2, 1, 64))


@pytest.mark.parametrize(
    "reorder",
    [
        "torch.permute(dims=(0, 2, 1, 3), input=y)",
        "torch.movedim(destination=2, input=y, source=1)",
        "y.transpose(1,2)",
    ],
)
def test_head_merge_uses_the_shape_at_the_actual_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reorder: str
) -> None:
    attend: Any = nn.functional.scaled_dot_product_attention
    queries: list[int] = []

    def recorded(q: Tensor, k: Tensor, v: Tensor, **options: Any) -> Tensor:
        queries.append(q.size(-2))
        return attend(q, k, v, **options)

    monkeypatch.setattr(nn.functional, "scaled_dot_product_attention", recorded)
    model: nn.Module = _publish(
        tmp_path,
        "Merge",
        f"""import torch
from torch import nn
class Merge(nn.Module):
    def forward(self, x):
        batch, heads, length, width = x.shape
        shape = (batch, length, heads * width)
        y = nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True)
        z = {reorder}
        merged = torch.reshape(shape=shape, input=z)
        return merged[..., -2:, :], shape
""",
        {"x": [2, 3, 11, 4]},
    )
    with torch.inference_mode():
        for length in (11, 7):
            x: Tensor = torch.randn(2, 3, length, 4)
            actual, saved_shape = model(x)
            expected: Tensor = attend(x, x, x, is_causal=True)
            torch.testing.assert_close(
                actual, expected.transpose(1, 2).reshape(2, length, 12)[:, -2:]
            )
            assert tuple(saved_shape) == (2, length, 12)
    assert queries == [2, 2]
