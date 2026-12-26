"""Exercise standalone edited modules with their original caller and state."""

from __future__ import annotations

import textwrap
from typing import Any

import pytest
import torch
from torch import nn

from proofline.config import use_config
from proofline.export.rewrites import RewriteResult, rewrite_source


def _load(source: str) -> nn.Module:
    namespace: dict[str, Any] = {}
    exec(compile(source, "network.py", "exec"), namespace)  # noqa: S102 - constant test programs
    return namespace["Network"]()


def _edit(
    body: str,
    *examples: torch.Tensor,
    semantics: str = "algebraic",
    mode: str = "inference",
) -> tuple[nn.Module, nn.Module, RewriteResult]:
    source: str = "import torch, math\nfrom torch import nn\n" + textwrap.dedent(body)
    original: nn.Module = _load(source)
    result: RewriteResult = rewrite_source(
        source,
        "Network",
        original,
        examples,
        target="h100",
        dtype="fp32",
        mode=mode,
        semantics=semantics,
        rewrite_policy=None,
        profile=None,
    )
    edited: nn.Module = _load(result.source)
    edited.load_state_dict(original.state_dict(), strict=True)
    return original, edited, result


_CHAIN: str = """
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.randn(4, 64))
        self.c = nn.Parameter(torch.randn(64, 4))
        self.calls = 0

    def forward(self, 输入):
        self.calls += 1
        if 输入.sum().item() >= 0:
            return (输入 @ self.b) @ self.c  # retain source
        return 输入.cos()
"""


def test_chain_scope_replay() -> None:
    x: torch.Tensor = torch.ones(64, 4)
    baseline, candidate, result = _edit(_CHAIN, x)
    assert "输入 @ (self.b @ self.c)" in result.source
    assert "# retain source" in result.source
    record: dict[str, Any] = result.decisions[0]
    assert record["status"] == "applied"
    assert record["costs"]["flops_before"] == 16 * record["costs"]["flops_after"]
    for i, value in enumerate([x, -x, x[0], x.unsqueeze(0), x[:0]], start=1):
        torch.testing.assert_close(
            baseline(value), candidate(value), atol=1e-4, rtol=1e-4
        )
        assert candidate.calls == i
    _, _, strict = _edit(_CHAIN, x, semantics="exact")
    assert strict.decisions[0]["status"] == "skipped"
    assert "_pl_chain" not in strict.source


def test_chain_effects() -> None:
    x: torch.Tensor = torch.ones(64, 4)
    _, candidate, result = _edit(
        _CHAIN.replace("输入 @ self.b", "输入.sin() @ self.b"), x
    )
    assert result.decisions[0]["status"] == "skipped"
    candidate(x)
    assert candidate.calls == 1


def test_shared_input_preserves_optimizer_hooks_and_reload() -> None:
    x: torch.Tensor = torch.randn(4, 8)
    baseline, candidate, result = _edit(
        """
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = nn.Linear(8, 8, bias=False)
                self.k = nn.Linear(8, 8, bias=False)
                self.v = nn.Linear(8, 8, bias=False)
                self.v.weight = self.q.weight

            def forward(self, x):
                q = self.q(x)
                # cross-line comment
                k = self.k(x)
                v = self.v(x)
                return q + k + v
        """,
        x,
        mode="training",
    )
    assert result.decisions[0]["status"] == "applied"
    assert "# cross-line comment" in result.source
    assert candidate.q.weight is candidate.v.weight
    for model in (baseline, candidate):
        optimizer: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        model(x).square().sum().backward()
        optimizer.step()
    for a, b in zip(baseline.parameters(), candidate.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(baseline(x), candidate(x))
    for model in (baseline, candidate):
        model.q.register_forward_hook(lambda _, __, y: y * 1.5)
    with torch.no_grad():
        baseline.q.weight.fill_(1)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        torch.testing.assert_close(baseline(x), candidate(x), rtol=0, atol=0)


def test_projection_cost_counts_visible_copies() -> None:
    x: torch.Tensor = torch.randn(2, 8)
    baseline, candidate, result = _edit(
        """
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.q = nn.Linear(8, 8)
                self.k = nn.Linear(8, 4, bias=False)
                self.v = nn.Linear(8, 4)

            def forward(self, x):
                return self.q(x), self.k(x), self.v(x)
        """,
        x,
    )
    record: dict[str, Any] = result.decisions[0]
    assert record["copy_outputs"]
    assert record["costs"]["copy_bytes"] > 0
    assert record["status"] == "skipped"
    torch.testing.assert_close(baseline(x), candidate(x))


def test_bn_preserves_mode_and_state() -> None:
    x: torch.Tensor = torch.randn(5, 8)
    baseline, candidate, result = _edit(
        """
        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Linear(8, 12)
                self.b = nn.BatchNorm1d(12, affine=False)

            def forward(self, x):
                return self.b(self.a(x))
        """,
        x,
    )
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(candidate(x), baseline(x))
    with torch.no_grad():
        baseline.b.running_mean.fill_(0.25)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        torch.testing.assert_close(baseline.eval()(x), candidate.eval()(x))


@pytest.mark.parametrize(
    "expr", ["x.sin() * x.sin()", "(torch.relu(x) + 1) + torch.relu(x) * 2"]
)
def test_cse_exact(expr: str) -> None:
    x: torch.Tensor = torch.randn(3, 5)
    baseline, candidate, result = _edit(
        f"""
        class Network(nn.Module):
            def forward(self, x):
                return {expr}
        """,
        x,
        semantics="exact",
    )
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(baseline(x), candidate(x), atol=0, rtol=0)


def test_attention_region() -> None:
    x: torch.Tensor = torch.randn(1, 2, 8, 4)
    baseline, candidate, result = _edit(
        """
        class Network(nn.Module):
            def forward(self, q, k, v):
                return torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)), dim=-1) @ v
        """,
        x,
        x,
        x,
    )
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(baseline(x, x, x), candidate(x, x, x))


def test_profiled_branches_resolve_at_call_time() -> None:
    source: str = "import torch\nfrom torch import nn\n" + _CHAIN
    model: nn.Module = _load(source)
    result: RewriteResult = rewrite_source(
        source,
        "Network",
        model,
        (),
        target="h100",
        dtype="fp32",
        mode="inference",
        semantics="algebraic",
        rewrite_policy=None,
        profile={
            "shapes": [{"shape": [1, 4]}, {"shape": [48, 4]}, {"shape": [128, 4]}]
        },
    )
    by_status: dict[str, dict[str, Any]] = {
        item["status"]: item for item in result.decisions
    }
    assert by_status["skipped"]["shapes"][0] == (1, 4)
    assert by_status["applied"]["additional_variants"][0]["shapes"][0] == (128, 4)
    candidate: nn.Module = _load(result.source)
    candidate.load_state_dict(model.state_dict(), strict=True)
    for n in (1, 48, 128, 0, 3):
        value: torch.Tensor = torch.ones(n, 4)
        torch.testing.assert_close(candidate(value), model(value), atol=1e-4, rtol=1e-4)


def test_locals_crlf_and_hygienic_helper_prefix() -> None:
    source: str = (
        "import torch\nfrom torch import nn\n_pl_chain = 1\n"
        + _CHAIN
        + "\ndef build():\n"
        + textwrap.indent(_CHAIN, "    ")
        + "\n    return Network()\n"
    ).replace("\n", "\r\n")
    model: nn.Module = _load(source)
    result: RewriteResult = rewrite_source(
        source,
        "build.<locals>.Network",
        model,
        ((32, 4),),
        target="h100",
        dtype="fp32",
        mode="inference",
        semantics="algebraic",
        rewrite_policy=None,
        profile=None,
    )
    assert "_pl__chain" in result.source
    assert "输入 @ (self.b @ self.c)" not in result.source.split("def build():")[0]
    assert "\n" not in result.source.replace("\r\n", "")
    namespace: dict[str, Any] = {}
    exec(compile(result.source, "network.py", "exec"), namespace)  # noqa: S102
    candidate: nn.Module = namespace["build"]()
    candidate.load_state_dict(model.state_dict())
    x: torch.Tensor = torch.ones(32, 4)
    torch.testing.assert_close(candidate(x), model(x), atol=1e-4, rtol=1e-4)


def test_multi_statement_regions_preserve_fallback() -> None:
    x: torch.Tensor = torch.randn(4, 8)
    original, edited, result = _edit(
        """
        class Network(nn.Module):
            def forward(self, x):
                a = torch.sin(x) + 1
                b = torch.sin(x) * 2
                return a + b
        """,
        x,
        semantics="exact",
    )
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(original(x), edited(x), atol=0, rtol=0)
    # A user attaching a gradient hook sees the original arithmetic paths.
    x.requires_grad_()
    torch.testing.assert_close(original(x), edited(x), atol=0, rtol=0)


def test_multi_statement_attention_preserves_observable_uses() -> None:
    x: torch.Tensor = torch.randn(3, 5, 8)
    body: str = """
        class Network(nn.Module):
            def forward(self, q, k, v):
                scores = q @ k.transpose(-2, -1)
                scores = scores / math.sqrt(q.shape[-1])
                probs = torch.softmax(scores, dim=-1)
                return probs @ v
        """
    original, edited, result = _edit(body, x, x, x)
    assert result.decisions[0]["kind"] == "manual_sdpa"
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(original(x, x, x), edited(x, x, x))
    _, _, observed = _edit(
        body.replace("return probs @ v", "return probs @ v, scores"), x, x, x
    )
    assert "scaled_dot_product_attention" not in observed.source


def test_visible_projections_preserve_gradient_participation() -> None:
    # A slow memory profile makes one wide input read profitable even after
    # full output copies. The same callable must honor grad-enabled callers.
    x: torch.Tensor = torch.randn(128, 256)
    with use_config(
        {"catalogs": {"devices": {"h100": {"BW": 1e9, "tau_eager": 1e-8}}}}
    ):
        baseline, edited, result = _edit(
            """
            class Network(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.q = nn.Linear(256, 8)
                    self.k = nn.Linear(256, 4, bias=False)
                    self.v = nn.Linear(256, 4)
                def forward(self, x):
                    return self.q(x), self.k(x), self.v(x)
            """,
            x,
        )
    assert result.decisions[0]["status"] == "applied"
    with torch.no_grad():
        outputs: tuple[torch.Tensor, ...] = edited(x)
        torch.testing.assert_close(outputs, baseline(x), atol=1e-5, rtol=1e-5)
        assert all(t.is_contiguous() and t._base is None for t in outputs)
    edited(x)[0].sum().backward()
    assert edited.q.weight.grad is not None
    assert edited.v.weight.grad is None and edited.k.weight.grad is None


def test_cse_name_hygiene_and_site_purity() -> None:
    x: torch.Tensor = torch.randn(4, 8)
    body: str = """
        class Network(nn.Module):
            def forward(self, _pl_value):
                return _pl_value.sin() + _pl_value.sin() + _pl_value.cos()
        """
    baseline, candidate, result = _edit(body, x, semantics="exact")
    assert result.decisions[0]["status"] == "applied"
    torch.testing.assert_close(candidate(x), baseline(x), rtol=0, atol=0)
    with use_config({"catalogs": {"rewrites": {"default": {"impure": ["cos"]}}}}):
        _, _, blocked = _edit(body, x, semantics="exact")
    assert blocked.decisions[0]["status"] == "skipped"


@pytest.mark.parametrize("two_stmt", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_chunked_linear_cross_entropy_training_rewrite(
    two_stmt: bool, use_bias: bool, reduction: str
) -> None:
    torch.manual_seed(55)
    vocab: int = 4096
    x: torch.Tensor = torch.randn(4, 16, 32)
    targets: torch.Tensor = torch.randint(0, vocab, (4, 16), dtype=torch.long)
    targets[0, :3] = -100
    body_fn = (
        f"                logits = self.lm_head(x)\n"
        f"                return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction={reduction!r})\n"
        if two_stmt
        else f"                return F.cross_entropy(self.lm_head(x).reshape(-1, {vocab}), targets.reshape(-1), ignore_index=-100, reduction={reduction!r})\n"
    )
    body: str = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(32, {vocab}, bias={use_bias!r})

            def forward(self, x, targets):
{body_fn}
        """
    baseline, candidate, result = _edit(
        body, x, targets, semantics="numerical", mode="training"
    )
    ce_rows = [d for d in result.decisions if d["kind"] == "chunked_linear_ce"]
    assert len(ce_rows) == 1 and ce_rows[0]["status"] == "applied", result.decisions
    assert "_pl_chunked_ce" in result.source

    x_ref = x.detach().clone().requires_grad_(True)
    x_cand = x.detach().clone().requires_grad_(True)
    saved_bytes_ref: list[int] = []
    saved_bytes_cand: list[int] = []

    def track(bucket: list[int]):
        def pack(t: torch.Tensor) -> torch.Tensor:
            bucket.append(t.untyped_storage().nbytes())
            return t

        return pack

    with torch.autograd.graph.saved_tensors_hooks(track(saved_bytes_ref), lambda t: t):
        loss_ref = baseline(x_ref, targets)
    loss_ref.backward()

    with torch.autograd.graph.saved_tensors_hooks(track(saved_bytes_cand), lambda t: t):
        loss_cand = candidate(x_cand, targets)
    loss_cand.backward()

    torch.testing.assert_close(loss_cand, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x_cand.grad, x_ref.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        candidate.lm_head.weight.grad,
        baseline.lm_head.weight.grad,
        atol=2e-5,
        rtol=2e-5,
    )
    if use_bias:
        torch.testing.assert_close(
            candidate.lm_head.bias.grad,
            baseline.lm_head.bias.grad,
            atol=2e-5,
            rtol=2e-5,
        )
    # Full (64, 4096) FP32 logits (1,048,576 B) must NOT be saved in chunked autograd!
    full_logits_bytes = x.shape[0] * x.shape[1] * vocab * 4
    assert max(saved_bytes_ref) >= full_logits_bytes
    assert all(b < full_logits_bytes for b in saved_bytes_cand)

    # Inference mode and exact semantics must skip the rewrite cleanly.
    _, _, inf_res = _edit(body, x, targets, semantics="numerical", mode="inference")
    assert all(d["status"] == "skipped" for d in inf_res.decisions if d["kind"] == "chunked_linear_ce")
    _, _, exact_res = _edit(body, x, targets, semantics="exact", mode="training")
    assert all(d["status"] == "skipped" for d in exact_res.decisions if d["kind"] == "chunked_linear_ce")
