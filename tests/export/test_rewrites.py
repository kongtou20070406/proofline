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


def test_chunked_ce_regression_counterexamples() -> None:
    vocab: int = 4096
    torch.manual_seed(88)

    # 1. P0-1: Preceding LayerNorm (same-var reassignment & local var) must NEVER be swallowed!
    for stmt in ("x = self.norm(x)\n                    return F.cross_entropy(self.proj(x), t)",
                 "h = self.norm(x)\n                    return F.cross_entropy(self.proj(h), t)"):
        x2d = torch.randn(8, 16)
        t1d = torch.randint(0, vocab, (8,), dtype=torch.long)
        body_ln = f"""
            import torch.nn.functional as F

            class Network(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.norm = nn.LayerNorm(16)
                    self.proj = nn.Linear(16, {vocab})

                def forward(self, x, t):
                    {stmt}
        """
        base_m, cand_m, res_m = _edit(body_ln, x2d, t1d, semantics="numerical", mode="training")
        assert any(d["kind"] == "chunked_linear_ce" and d["status"] == "applied" for d in res_m.decisions)
        x_r = x2d.clone().requires_grad_(True)
        x_c = x2d.clone().requires_grad_(True)
        lr = base_m(x_r, t1d)
        lc = cand_m(x_c, t1d)
        lr.backward()
        lc.backward()
        torch.testing.assert_close(lc, lr, atol=1e-5, rtol=1e-5)
        assert cand_m.norm.weight.grad is not None
        torch.testing.assert_close(cand_m.norm.weight.grad, base_m.norm.weight.grad, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(x_c.grad, x_r.grad, atol=2e-5, rtol=2e-5)

    # 2. P0-2a: Unflattened 3D logits (B, C, S) where dim=1 is class axis must fall back to eager!
    x3d = torch.zeros(1, vocab, 2)
    t2d = torch.zeros(1, vocab, dtype=torch.long)
    body_3d = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(2, {vocab})
                with torch.no_grad():
                    self.proj.bias.zero_()
                    self.proj.bias[0] = 12.0

            def forward(self, x, t):
                return F.cross_entropy(self.proj(x), t)
    """
    base_3d, cand_3d, _ = _edit(body_3d, x3d, t2d, semantics="numerical", mode="training")
    l_r3 = base_3d(x3d, t2d)
    l_c3 = cand_3d(x3d, t2d)
    l_r3.backward()
    l_c3.backward()
    torch.testing.assert_close(l_c3, l_r3, atol=0, rtol=0)
    torch.testing.assert_close(cand_3d.proj.bias.grad, base_3d.proj.bias.grad, atol=0, rtol=0)

    # 3. P0-2b: Side-effectful `.reshape(-1, self.width())` must NOT be stripped!
    x_se = torch.randn(2, 4, 16)
    t_se = torch.randint(0, vocab, (2, 4), dtype=torch.long)
    body_se = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(16, {vocab}, bias=False)
                self.width_calls = 0

            def width(self):
                self.width_calls += 1
                return {vocab}

            def forward(self, x, t):
                return F.cross_entropy(self.proj(x).reshape(-1, self.width()), t.reshape(-1))
    """
    _, cand_se, res_se = _edit(body_se, x_se, t_se, semantics="numerical", mode="training")
    assert not any(d["kind"] == "chunked_linear_ce" and d["status"] == "applied" for d in res_se.decisions)
    cand_se(x_se, t_se)
    assert cand_se.width_calls == 1

    # 4. Multi-chunk (>2048 tokens) + tail-only valid targets + FP64 fallback + 2nd-order grad!
    x_big = torch.randn(2051, 8)
    t_big = torch.full((2051,), -100, dtype=torch.long)
    t_big[-3:] = torch.tensor([1, 42, 4095], dtype=torch.long)
    body_mc = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(8, {vocab})

            def forward(self, x, targets):
                return F.cross_entropy(self.lm_head(x), targets, ignore_index=-100)
    """
    base_mc, cand_mc, _ = _edit(body_mc, x_big, t_big, semantics="numerical", mode="training")
    xr = x_big.clone().requires_grad_(True)
    xc = x_big.clone().requires_grad_(True)
    lr = base_mc(xr, t_big)
    lc = cand_mc(xc, t_big)
    lr.backward()
    lc.backward()
    torch.testing.assert_close(lc, lr, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(xc.grad, xr.grad, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(cand_mc.lm_head.weight.grad, base_mc.lm_head.weight.grad, atol=2e-5, rtol=2e-5)

    # 2nd-order gradient (create_graph=True) must succeed without inplace version error
    xs2 = torch.randn(16, 8, requires_grad=True)
    ts2 = torch.randint(0, vocab, (16,), dtype=torch.long)
    g1_c = torch.autograd.grad(cand_mc(xs2, ts2), xs2, create_graph=True)[0]
    g2_c = torch.autograd.grad(g1_c.sum(), xs2)[0]
    xs2_r = xs2.detach().clone().requires_grad_(True)
    g1_r = torch.autograd.grad(base_mc(xs2_r, ts2), xs2_r, create_graph=True)[0]
    g2_r = torch.autograd.grad(g1_r.sum(), xs2_r)[0]
    torch.testing.assert_close(g2_c, g2_r, atol=1e-4, rtol=1e-4)

    # FP64 high-offset input must fall back cleanly to eager FP64
    base_64 = base_mc.double()
    cand_64 = cand_mc.double()
    with torch.no_grad():
        base_64.lm_head.bias.fill_(1e9)
        base_64.lm_head.bias[0] += 12.0
        cand_64.load_state_dict(base_64.state_dict())
    x64 = torch.zeros(4, 8, dtype=torch.float64)
    t64 = torch.zeros(4, dtype=torch.long)
    torch.testing.assert_close(cand_64(x64, t64), base_64(x64, t64), atol=0, rtol=0)

    # Empty batch (0 tokens) must safely fall back to eager for both 1st and 2nd-order grads (mean & sum)!
    for red in ("sum", "mean"):
        body_emp = f"""
            import torch.nn.functional as F

            class Network(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lm_head = nn.Linear(8, {vocab})

                def forward(self, x, targets):
                    return F.cross_entropy(self.lm_head(x), targets, reduction={red!r})
        """
        base_e, cand_e, _ = _edit(body_emp, torch.randn(4, 8), torch.randint(0, vocab, (4,)), semantics="numerical", mode="training")
        xe_r = torch.empty(0, 8, requires_grad=True)
        xe_c = torch.empty(0, 8, requires_grad=True)
        te = torch.empty(0, dtype=torch.long)
        gr = torch.autograd.grad(base_e(xe_r, te), (xe_r, base_e.lm_head.weight, base_e.lm_head.bias), create_graph=True)
        gc = torch.autograd.grad(cand_e(xe_c, te), (xe_c, cand_e.lm_head.weight, cand_e.lm_head.bias), create_graph=True)
        for a, b in zip(gc, gr):
            torch.testing.assert_close(a, b, equal_nan=True)

    # Non-contiguous target with .view(-1) must preserve eager RuntimeError!
    body_view = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(8, {vocab})

            def forward(self, x, t):
                return F.cross_entropy(self.proj(x).view(-1, {vocab}), t.view(-1))
    """
    _, cand_v, res_v = _edit(body_view, torch.randn(2, 4, 8), torch.randint(0, vocab, (2, 4)), semantics="numerical", mode="training")
    assert any(d["kind"] == "chunked_linear_ce" and d["status"] == "applied" for d in res_v.decisions)
    t_nc = torch.arange(8, dtype=torch.long).reshape(2, 4).t()
    with pytest.raises(RuntimeError):
        cand_v(torch.randn(4, 2, 8), t_nc)

    # FP16 large mean-reduced batch must scale BEFORE GEMM (no -inf overflow when sum exceeds 65504)!
    body_fp16 = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(1, {vocab}, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.zero_()

            def forward(self, x, targets):
                return F.cross_entropy(self.lm_head(x), targets, reduction="mean")
    """
    x16 = torch.full((1024, 1), 128.0, dtype=torch.float16)
    t16 = torch.zeros(1024, dtype=torch.long)
    base_16, cand_16, res_16 = _edit(body_fp16, x16, t16, semantics="numerical", mode="training")
    assert any(d["kind"] == "chunked_linear_ce" and d["status"] == "applied" for d in res_16.decisions)
    base_16 = base_16.half()
    cand_16 = cand_16.half()
    cand_16.load_state_dict(base_16.state_dict())
    l16_r = base_16(x16, t16)
    l16_c = cand_16(x16, t16)
    l16_r.backward()
    l16_c.backward()
    assert torch.isfinite(cand_16.lm_head.weight.grad).all()
    torch.testing.assert_close(cand_16.lm_head.weight.grad[0], base_16.lm_head.weight.grad[0], atol=0.5, rtol=1e-2)

    # FP16 cross-chunk cancellation with large upstream GradScaler / sum gradients (no -inf + +inf = NaN!)
    for red, val, g_up in (("mean", 4.0, 65504.0), ("sum", 1.0, 64.0)):
        body_cancel = f"""
            import torch.nn.functional as F

            class Network(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.lm_head = nn.Linear(1, {vocab}, bias=False)
                    with torch.no_grad():
                        self.lm_head.weight.zero_()

                def forward(self, x, targets):
                    return F.cross_entropy(self.lm_head(x), targets, reduction={red!r})
        """
        xc_in = torch.cat(
            [torch.full((2048, 1), val, dtype=torch.float16), torch.full((2048, 1), -val, dtype=torch.float16)],
            dim=0,
        )
        tc_in = torch.zeros(4096, dtype=torch.long)
        b_c, c_c, res_c = _edit(body_cancel, xc_in, tc_in, semantics="numerical", mode="training")
        assert any(d["kind"] == "chunked_linear_ce" and d["status"] == "applied" for d in res_c.decisions)
        b_c, c_c = b_c.half(), c_c.half()
        c_c.load_state_dict(b_c.state_dict())
        g_t = torch.tensor(g_up, dtype=torch.float16)
        b_c(xc_in, tc_in).backward(g_t)
        c_c(xc_in, tc_in).backward(g_t)
        assert torch.isfinite(c_c.lm_head.weight.grad).all()
        torch.testing.assert_close(c_c.lm_head.weight.grad[0], b_c.lm_head.weight.grad[0], atol=1e-2, rtol=1e-2)

    # FP16 asymmetric cross-feature cancellation (2nd dim +-1000 must NEVER pollute 1st dim +-0.25!)
    body_asym = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(2, {vocab}, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.zero_()

            def forward(self, x, targets):
                return F.cross_entropy(self.lm_head(x), targets, reduction="sum")
    """
    xa = torch.zeros((4096, 2), dtype=torch.float16)
    xa[:2048, 0] = 0.25
    xa[2048:, 0] = -0.25
    xa[0, 1] = 1000.0
    xa[1, 1] = -1000.0
    ta = torch.zeros(4096, dtype=torch.long)
    ba, ca, _ = _edit(body_asym, xa, ta, semantics="numerical", mode="training")
    ba, ca = ba.half(), ca.half()
    ca.load_state_dict(ba.state_dict())
    ba(xa, ta).backward(torch.tensor(64.0, dtype=torch.float16))
    ca(xa, ta).backward(torch.tensor(64.0, dtype=torch.float16))
    torch.testing.assert_close(ca.lm_head.weight.grad[0, 0], ba.lm_head.weight.grad[0, 0], atol=1e-3, rtol=1e-3)

    # FP16 ignored-token isolation (huge ignored token 65504 must NOT zero valid 0.0001 gradients!)
    body_ign = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(1, {vocab}, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.zero_()

            def forward(self, x, targets):
                return F.cross_entropy(self.lm_head(x), targets, ignore_index=-100, reduction="sum")
    """
    xi = torch.full((2048, 1), 1e-4, dtype=torch.float16)
    xi[-1, 0] = 65504.0
    ti = torch.zeros(2048, dtype=torch.long)
    ti[-1] = -100
    bi, ci, _ = _edit(body_ign, xi, ti, semantics="numerical", mode="training")
    bi, ci = bi.half(), ci.half()
    ci.load_state_dict(bi.state_dict())
    bi(xi, ti).backward()
    ci(xi, ti).backward()
    torch.testing.assert_close(ci.lm_head.weight.grad[0], bi.lm_head.weight.grad[0], atol=1e-3, rtol=1e-2)

    # FP16 single-token dH with large upstream GradScaler gradient (65504) must NOT underflow to 0!
    body_dh = f"""
        import torch.nn.functional as F

        class Network(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(1, {vocab}, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.zero_()
                    self.lm_head.weight[1, 0] = 1e-4

            def forward(self, x, targets):
                return F.cross_entropy(self.lm_head(x), targets, reduction="mean")
    """
    xd0 = torch.zeros((1, 1), dtype=torch.float16)
    td0 = torch.zeros(1, dtype=torch.long)
    bd, cd, _ = _edit(body_dh, xd0, td0, semantics="numerical", mode="training")
    bd, cd = bd.half(), cd.half()
    cd.load_state_dict(bd.state_dict())
    xd_r = xd0.clone().requires_grad_(True)
    xd_c = xd0.clone().requires_grad_(True)
    bd(xd_r, td0).backward(torch.tensor(65504.0, dtype=torch.float16))
    cd(xd_c, td0).backward(torch.tensor(65504.0, dtype=torch.float16))
    assert xd_c.grad.abs().item() > 1e-3
    torch.testing.assert_close(xd_c.grad, xd_r.grad, atol=1e-4, rtol=2e-2)

    # FP32 & BF16 huge-magnitude mean reduction (1e36) must stay finite and execute _ChunkedLinearCEBackward!
    for dt_hi, rtol_all in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        x36 = torch.full((2048, 1), 1e36, dtype=dt_hi)
        t36 = torch.zeros(2048, dtype=torch.long)
        b36, c36, _ = _edit(body_fp16, x36, t36, semantics="numerical", mode="training")
        b36, c36 = b36.to(dt_hi), c36.to(dt_hi)
        c36.load_state_dict(b36.state_dict())
        out_r36 = b36(x36, t36)
        out_c36 = c36(x36, t36)
        assert out_c36.grad_fn is not None and out_c36.grad_fn.__class__.__name__ == "_ChunkedLinearCEBackward"
        out_r36.backward()
        out_c36.backward()
        assert torch.isfinite(c36.lm_head.weight.grad).all()
        torch.testing.assert_close(c36.lm_head.weight.grad, b36.lm_head.weight.grad, atol=0.0, rtol=rtol_all)

    # BF16 3-chunk exact cancellation ([1024, 2048, -3072], mean) for BOTH 1st-order & create_graph=True!
    xbf = torch.cat(
        [
            torch.full((2048, 1), 1024.0, dtype=torch.bfloat16),
            torch.full((2048, 1), 2048.0, dtype=torch.bfloat16),
            torch.full((2048, 1), -3072.0, dtype=torch.bfloat16),
        ],
        dim=0,
    )
    tbf = torch.zeros(6144, dtype=torch.long)
    bbf, cbf, _ = _edit(body_fp16, xbf, tbf, semantics="numerical", mode="training")
    bbf, cbf = bbf.bfloat16(), cbf.bfloat16()
    cbf.load_state_dict(bbf.state_dict())
    out_rbf = bbf(xbf, tbf)
    out_cbf = cbf(xbf, tbf)
    assert out_cbf.grad_fn is not None and out_cbf.grad_fn.__class__.__name__ == "_ChunkedLinearCEBackward"
    out_rbf.backward()
    out_cbf.backward()
    torch.testing.assert_close(cbf.lm_head.weight.grad, bbf.lm_head.weight.grad, atol=0.0, rtol=0.0)

    # 2nd-order (create_graph=True) BF16 3-chunk cancellation must also produce exact 0 and finite 2nd grad!
    out_cbf2 = cbf(xbf, tbf)
    assert out_cbf2.grad_fn is not None and out_cbf2.grad_fn.__class__.__name__ == "_ChunkedLinearCEBackward"
    g1_bf = torch.autograd.grad(out_cbf2, cbf.lm_head.weight, create_graph=True)[0]
    torch.testing.assert_close(g1_bf, torch.zeros_like(g1_bf), atol=0.0, rtol=0.0)
    g2_bf = torch.autograd.grad(g1_bf.pow(2).sum(), cbf.lm_head.weight)[0]
    assert torch.isfinite(g2_bf).all()
