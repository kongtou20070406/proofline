"""Region capture must leave Python control flow and observable state intact."""

from __future__ import annotations

import ast
from textwrap import dedent

import pytest
import torch
from torch import nn

from proofline.compiler.specialization.capture import capture
from proofline.compiler.specialization.contract import Instruction, Site


def test_branch_local_multiple_tensor_ssa_and_fallback() -> None:
    source: str = dedent("""\
        import torch as t
        from torch.nn.functional import relu as positive
        class Foo:
            def forward(self, x, y):
                if x.sum().item() > 0:
                    tmp = positive(x + 1)
                    return tmp * y
                if x.shape == (32, 128):
                    return t.where(y <= 0, x, y)
                return x.sin()
    """)
    sites: list[Site] = capture(source, "Foo", None)
    a, b, c = sites
    assert a.kernel.inputs == ("x", "y")
    assert a.kernel.program == (
        Instruction("constant", literal=1.0),
        Instruction("add", (0, 2)),
        Instruction("relu", (3,)),
        Instruction("mul", (4, 1)),
    )
    assert a.replacement_prefix == "return "
    assert a.reference == "positive(x + 1) * y"
    assert b.shape_hint == (32, 128)
    assert b.kernel.inputs == ("y", "x")
    assert b.kernel.program[-1] == Instruction("where", (3, 1, 0))
    assert c.shape_hint == ()
    assert c.kernel.program[-1] == Instruction("sin", (0,))
    for site in reversed(sites):
        source = (
            source[: site.start]
            + site.replacement_prefix
            + f"dispatch(lambda: ({site.reference}))"
            + source[site.end :]
        )
    tree: ast.Module = ast.parse(source)
    assert len([node for node in ast.walk(tree) if isinstance(node, ast.If)]) == 2
    assert source.count(".item()") == 1


def test_rms_residual_does_not_duplicate_shared_activation() -> None:
    owner: nn.Module = nn.Module()
    owner.weight = nn.Parameter(torch.ones(64))
    owner.eps = 1e-6
    source: str = dedent("""\
        import torch
        class Norm:
            def forward(self, x, y):
                u = x + y
                inv = torch.rsqrt(torch.mean(u * u, dim=-1, keepdim=True) + self.eps)
                return u * inv * self.weight
    """)
    add, rms = capture(source, "Norm", owner)
    assert add.reference == "x + y"
    assert rms.kernel.family == "rmsnorm"
    assert rms.kernel.inputs == ("u", "self.weight")
    assert rms.kernel.bias and rms.kernel.epsilon == 1e-6
    assert "_scalar_member(self, 'eps', 1e-06)" in rms.guard
    assert rms.reference.count("x + y") == 0


@pytest.mark.parametrize(
    ("expr", "family"),
    [
        ("torch.softmax(x+y, dim=-1)", "softmax"),
        ("(x+y).softmax(-1)", "softmax"),
        ("F.rms_norm(x, (32,), weight=y, eps=1e-5)", "rmsnorm"),
        ("torch.relu(x @ y.T)", "gemm"),
        ("F.linear(x,y)", "gemm"),
        ("(x @ y).sin() + 2.0", "gemm"),
        ("x.square().cos() * y", "pointwise"),
    ],
)
def test_maximal_regions(expr: str, family: str) -> None:
    source: str = f"import torch\nimport torch.nn.functional as F\nclass Foo:\n def forward(self, x, y): return {expr}"
    (site,) = capture(source, "Foo", None)
    assert site.reference == expr
    assert site.kernel.family == family
    if "@" in expr or "linear" in expr:
        assert site.kernel.transpose_b == ("y.T" in expr or "linear" in expr)


@pytest.mark.parametrize(
    ("expr", "opcode"),
    [
        ("F.gelu(x)", "gelu"),
        ('F.gelu(x, approximate="none")', "gelu"),
        ("F.gelu(x, approximate='tanh')", "gelu_tanh"),
        ("F.hardswish(x, inplace=False)", "hardswish"),
        ("F.hardsigmoid(x)", "hardsigmoid"),
        ("F.relu6(x)", "relu6"),
    ],
)
def test_activation_mode_survives_kernel_export(expr: str, opcode: str) -> None:
    source: str = f"import torch.nn.functional as F\nclass Foo:\n def forward(self, x): return {expr}"
    (site,) = capture(source, "Foo", None)
    assert site.kernel.program == (Instruction(opcode, (0,)),)
    assert site.kernel.native().spec("cuda", "fp32", "numerical").ops == [opcode]


@pytest.mark.parametrize(
    "expr",
    [
        "torch.add(x, y, alpha=3)",
        "torch.where(x > 0, 1, 0)",
        "torch.maximum(x, 1)",
        "torch.relu_(x)",
        "x + (1 / 0)",
        "x + self.read_count",
        "torch.relu(x, inplace=True)",
        "x.softmax(0)",
        "x + 1e-50",
        "x + 1e48",
    ],
)
def test_preserve_unsuitable_ops_and_python_errors(expr: str) -> None:
    source: str = f"import torch\nclass Foo:\n def forward(self, x, y): return {expr}"
    assert capture(source, "Foo", nn.Module()) == []


def test_no_inline_across_observer_or_intervening_statements() -> None:
    source: str = dedent("""\
        import torch
        class Outer:
            class Foo:
                def forward(self, x):
                    y = x.relu()
                    self.record(y)
                    z = torch.sigmoid(y)
                    return z + y
        class Foo:
            def forward(self, x):
                return x.cos()
    """)
    first, second = capture(source, "Outer.Foo", None)
    assert first.reference == "x.relu()"
    assert second.reference == "torch.sigmoid(y) + y"
    assert "self.record" in source[first.end : second.start]
    assert capture(source, "Foo", None)[0].reference == "x.cos()"


def test_replacement_spans_use_characters_and_preserve_comments() -> None:
    source: str = dedent("""\
        class Foo:
            def forward(self, 输入):
                临时 = 输入.sin() # preserve this
                return ("你好", 临时.cos())
    """)
    a, b = capture(source, "Foo", None)
    assert source[a.start : a.end] == "输入.sin()"
    assert source[b.start : b.end] == "临时.cos()"


def test_linear_dispatch_is_conditional_on_live_module_and_hooks() -> None:
    owner: nn.Module = nn.Module()
    owner.fc = nn.Linear(4, 8)
    source: str = dedent("""\
        import torch
        class Foo:
            def forward(self, x):
                return torch.relu(self.fc(x))
    """)
    (site,) = capture(source, "Foo", owner)
    assert site.kernel.inputs == ("x", "self.fc.weight", "self.fc.bias")
    assert site.kernel.program == (Instruction("relu", (0,)),)
    assert "_pl_plain(" in site.guard
    assert "_pl_member(self, 'fc')" in site.guard
    assert "torch.nn.Linear" in site.guard


def test_local_class_shape_specialization_respects_lexical_path() -> None:
    source: str = dedent("""\
        def factory():
            class Foo:
                def forward(self, x):
                    if x.shape[-1] == 128:
                        return x.sin()
                    return x.cos()
        class Foo:
            def forward(self, x):
                return x.relu()
    """)
    hot, cold = capture(source, "factory.<locals>.Foo", None, examples=((32, 256),))
    assert hot.shape_hint == (32, 128)
    assert cold.shape_hint == (32, 256)
    assert "x.shape" not in hot.reference


def test_shadowed_torch_import_keeps_external_meaning() -> None:
    source: str = dedent("""\
        from torch import sin
        from math import sin
        class Foo:
            def forward(self, x):
                return sin(x)
    """)
    assert capture(source, "Foo", None) == []


def test_chain_uses_last_observable_result_and_preserves_input_order() -> None:
    source: str = dedent("""\
        import torch
        class Foo:
            def forward(self, x):
                a = x + 1
                b = a.relu()
                return b * x
    """)
    (site,) = capture(source, "Foo", None)
    assert site.replacement_prefix == "return "
    assert site.reference == "(x + 1).relu() * x"
    assert site.kernel.inputs == ("x",)
    assert [i.op for i in site.kernel.program] == ["constant", "add", "relu", "mul"]


def test_gemm_preserves_transpose_and_learned_bias() -> None:
    source: str = dedent("""\
        import torch
        class Foo:
            def forward(self, x, w, bias):
                return torch.relu(x @ w.T + bias)
    """)
    (site,) = capture(source, "Foo", None)
    assert site.kernel.family == "gemm"
    assert site.kernel.inputs == ("x", "w", "bias")
    assert site.kernel.transpose_b and site.kernel.bias
    assert site.kernel.program == (Instruction("relu", (0,)),)


@pytest.mark.parametrize(
    "header",
    [
        "from torch import relu\nif True:\n    from torch import neg as relu",
        "from torch import relu\nif False:\n    relu = lambda x: x",
        "from torch import relu\nif True:\n    from math import *",
        "from torch import relu\ntry:\n    from torch import neg as relu\nexcept ImportError:\n    pass",
        "from torch import relu\nfor _ in (0,):\n    del relu",
        "from torch import relu\n_ = (relu := (lambda x: -x))",
        "from torch import relu\ndef _mutate():\n    global relu\n    relu = lambda x: -x",
        "from torch import relu\ndel relu",
    ],
)
def test_conditionally_or_dynamically_rebound_import_disables_lowering(
    header: str,
) -> None:
    source: str = (
        header + "\nclass Foo:\n    def forward(self, x):\n        return relu(x)\n"
    )
    assert capture(source, "Foo", None) == []


def test_unrelated_branch_binding_keeps_unmodified_torch_import() -> None:
    source: str = dedent("""\
        from torch import relu
        if True:
            flag = 1
        class Foo:
            def forward(self, x):
                return relu(x)
    """)
    (site,) = capture(source, "Foo", None)
    assert site.kernel.program == (Instruction("relu", (0,)),)


def test_conditional_torch_module_rebinding_disables_lowering() -> None:
    source: str = dedent("""\
        import torch
        if True:
            torch = None
        class Foo:
            def forward(self, x):
                return torch.relu(x)
    """)
    assert capture(source, "Foo", None) == []
