"""Static lowering through the public AST adapter, without model execution."""

from pathlib import Path
from typing import Any

from proofline.source import compile_files


def _functions(root: Path, **sources: str) -> dict[str, dict[str, Any]]:
    for name, source in sources.items():
        (root / f"{name}.py").write_text(source, encoding="utf-8")
    program: dict[str, Any] = compile_files([root], stage="compile")["program"]
    return {f["symbol"]: f for f in program["functions"]}


def test_host_categories_follow_typed_configuration_and_dimensions(
    tmp_path: Path,
) -> None:
    functions: dict[str, dict[str, Any]] = _functions(
        tmp_path,
        model="""import torch
from typing import Optional
from dataclasses import dataclass

@dataclass
class Config:
    width: int
    heads: Optional[int]

class Net(torch.nn.Module):
    def __init__(self, cfg):
        self.cfg: Config = cfg

    def forward(self, x: torch.Tensor, scale: int | float | None,
                strides: Optional[list[int]]):
        cfg = self.cfg
        n = len(x)
        count = sum(p.numel() for p in self.parameters())
        dims = torch.jit.annotate(list[int], [])
        return cfg.width + cfg.heads, n / 2 + count, dims, x * scale
""",
    )
    terms: list[dict[str, Any]] = functions["model.Net.forward"]["terms"]
    assert [
        t["attributes"].get("value_kind") for t in terms if t["op"] == "argument"
    ] == [None, "tensor", "scalar", "dimensions"]
    assert [t["attributes"].get("value_kind") for t in terms if t["op"] == "add"] == [
        "scalar",
        "scalar",
    ]
    calls: dict[str, Any] = {
        t["target"]: t["attributes"].get("value_kind")
        for t in terms
        if t["op"] == "call"
    }
    assert calls == {
        "builtins.len": "scalar",
        "builtins.sum": "scalar",
        "torch.jit.annotate": "dimensions",
    }
    assert (
        next(t for t in terms if t["op"] == "mul")["attributes"].get("value_kind")
        != "scalar"
    )


def test_inherited_implementation_and_bound_placement(tmp_path: Path) -> None:
    (
        tmp_path / "model.py"
    ).write_text("""from torch import nn, device as place, float16 as half

class Dense(nn.Linear): pass
class Layer(Dense):
    NAME = "projection"
class Pipe(nn.Sequential): pass
class User(nn.Linear):
    def forward(self, x): return x.sin()
class Filter(nn.Conv2d):
    def _conv_forward(self, x, weight, bias): return x.sin()

class Net(nn.Module):
    def __init__(self, dev):
        self.dt = half
        self.dev = 'cuda'
        self.hidden = Layer(8, 16, dtype=self.dt, device=self.dev)
        self.pipe = Pipe(nn.Linear(16, 16, device=place(type='cuda', index=2)), nn.ReLU())
        self.user = User(16, 16)
        self.filter = Filter(16, 16, 1)
        self.out = nn.Linear(16, 4, device=dev)

    def forward(self, x):
        return self.out(self.user(self.pipe(self.hidden(x))))
""")
    program: dict[str, Any] = compile_files(tmp_path, stage="compile")["program"]
    model: dict[str, Any] = next(
        m for m in program["models"] if m["symbol"] == "model.Net"
    )
    members: dict[str, Any] = {m["name"]: m for m in model["members"]}
    hidden: dict[str, Any] = members["hidden"]
    assert hidden["target"] == "torch.nn.Linear"
    assert hidden["attributes"]["implementation"] == "model.Layer"
    assert hidden["attributes"]["dtype.target"] == "torch.float16"
    assert hidden["attributes"]["device.target"] == "cuda"
    assert members["pipe"]["attributes"]["implementation"] == "model.Pipe"
    assert members["pipe[0]"]["attributes"]["device.target"] == "cuda:2"
    assert members["user"]["target"] == "model.User"
    assert members["filter"]["target"] == "model.Filter"
    assert members["out"]["attributes"]["device"] == "dev"
    assert "device.target" not in members["out"]["attributes"]


def test_component_and_local_observations_survive_without_ast(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text(
        """from torch import nn
from torch.nn import functional as F
class A(nn.Module):
    def forward(self, x): return x.sin()
class B(nn.Module):
    def forward(self, x): return x.tanh()
class Stage(nn.Module):
    def __init__(self, layer):
        self.layer = layer()
        self.supported = hasattr(F, "scaled_dot_product_attention")
        self.enc = nn.TransformerEncoderLayer(
            64, 4, activation=F.gelu, norm_first=True, bias=False
        )
    def forward(self, x):
        read = lambda: h
        h = self.layer(x)
        y = h
        return read(), y
    def length(self, x):
        n, m = x.shape
        return [i for i in range(x.shape[0])]
    def infer(self, x, n):
        for i in range(n):
            x = self(x)
        return self.forward(x)
def construct():
    return Stage(A), Stage(layer=B)
"""
    )
    program: dict[str, Any] = compile_files(tmp_path)["program"]
    model: dict[str, Any] = next(
        m for m in program["models"] if m["symbol"] == "module.Stage"
    )
    assert model["components"] == ["module.A", "module.B"]
    attrs: dict[str, Any] = {m["name"]: m["attributes"] for m in model["members"]}
    assert (
        attrs["supported"]["capability"]
        == "torch.nn.functional.scaled_dot_product_attention"
    )
    assert attrs["enc"]["activation.target"] == "torch.nn.functional.gelu"
    assert attrs["enc"]["nhead"] == "4" and attrs["enc"]["bias"] == "False"
    functions: dict[str, Any] = {f["symbol"]: f for f in program["functions"]}
    forward: dict[str, Any] = functions["module.Stage.forward"]
    assert forward["attributes"]["captured.h"] == "true"
    assert forward["attributes"]["aliased.h"] == "true"
    assert "h" in [
        v for k, v in forward["attributes"].items() if k.startswith("local.")
    ]
    terms: list[dict[str, Any]] = functions["module.Stage.length"]["terms"]
    unpacked: list[dict[str, Any]] = [t for t in terms if t["op"] == "getitem"]
    assert [t["attributes"].get("arity") for t in unpacked] == ["2", "2"]
    opaque: dict[str, Any] = next(t for t in terms if t["op"] == "opaque")
    assert opaque["attributes"]["structural"] == "true"
    assert opaque["attributes"]["metadata.1"] == "true"
    calls: list[dict[str, Any]] = [
        t
        for t in functions["module.Stage.infer"]["terms"]
        if t["op"].startswith("call")
    ]
    assert [(t["op"], t["target"], t["receiver"]) for t in calls] == [
        ("call", "builtins.range", ""),
        ("call_module", "module.Stage.forward", "self"),
        ("call_method", "module.Stage.forward", "self"),
    ]


def test_container_state_identity_and_indexing_storage(tmp_path: Path) -> None:
    source: str = """from torch import nn
import torch
class Layer(nn.Module):
    def __init__(self):
        self.ws = nn.ParameterList([
            nn.Parameter(torch.randn(4, 8)), nn.Parameter(torch.randn(4, 8))
        ])
        self.left = nn.Linear(8, 4)
        self.right = nn.Linear(8, 4)
        self.right.weight = self.left.weight
    def forward(self, x):
        weights = self.ws
        return (weights[-1], self.ws[1], self.left.weight, self.right.weight,
                x[:, [-1]], x[:, -1:])
"""
    fn: dict[str, Any] = _functions(tmp_path, model=source)["model.Layer.forward"]
    terms: dict[int, Any] = {t["id"]: t for t in fn["terms"]}
    first, second, left, right, gather, view = (
        terms[i] for i in terms[fn["outputs"][0]]["inputs"]
    )
    assert first["attributes"]["binding"] == "weights[-1]"
    assert first["attributes"]["name"] == second["attributes"]["name"] == "ws[1]"
    assert second["alias"] == first["id"]
    assert right["alias"] == left["id"]
    assert gather["alias"] is None
    assert view["alias"] == view["inputs"][0]


def test_cross_file_helper_closure_and_path_guards(tmp_path: Path) -> None:
    helpers: str = """import torch as t
def select(x, b):
    return t.mm(mat2=b, input=x)
def unrelated():
    raise RuntimeError
"""
    source: str = """from torch.nn import Module
from helpers import select as project
class Layer(Module):
    def forward(self, 输入, b):
        if 输入.sum().item() > 0:
            return project(输入, b)
        return 输入 @ b
"""
    functions: dict[str, dict[str, Any]] = _functions(
        tmp_path, model=source, helpers=helpers
    )
    assert set(functions) == {"model.Layer.forward", "helpers.select"}
    fn: dict[str, Any] = functions["model.Layer.forward"]
    scopes: dict[int, str] = {b["id"]: b["kind"] for b in fn["blocks"]}
    terms: dict[int, dict[str, Any]] = {t["id"]: t for t in fn["terms"]}
    yes, no = (terms[i] for i in fn["outputs"])
    assert scopes[yes["block"]] == "then" and scopes[no["block"]] == "else"
    assert yes["target"] == "helpers.select"
    assert no["op"] == "matmul"
    assert yes["inputs"] == no["inputs"]
    loc: dict[str, int] = yes["location"]
    assert source.encode()[loc["begin"] : loc["end"]].decode() == "project(输入, b)"
    fn = functions["helpers.select"]
    product: dict[str, Any] = next(t for t in fn["terms"] if t["op"] == "matmul")
    assert product["inputs"] == [t["id"] for t in fn["terms"] if t["op"] == "argument"]


def test_bindings_writes_dropout_and_escaped_alias(tmp_path: Path) -> None:
    source: str = """import torch
from torch.nn import Module, functional as F
class Layer(Module):
    def forward(self, x, p, mask):
        v = x.view(-1)
        v.add_(1)
        r = F.scaled_dot_product_attention(x, x, x, dropout_p=p)
        torch.add(x, r, out=x)
        if mask is not None:
            v = v * mask
        return v
"""
    fn: dict[str, Any] = _functions(tmp_path, ex=source)["ex.Layer.forward"]
    terms: dict[str, dict[str, Any]] = {t["op"]: t for t in fn["terms"]}
    view: dict[str, Any] = terms["view"]
    assert view["alias"] == view["inputs"][0]
    assert terms["add_"]["effect"] == terms["add"]["effect"] == "write"
    assert terms["add_"]["alias"] == view["id"]
    assert terms["add"]["alias"] == view["alias"]
    assert terms["scaled_dot_product_attention"]["effect"] == "random"
    assert terms["phi"]["inputs"] == [
        terms["is_not"]["id"],
        terms["mul"]["id"],
        view["id"],
    ]


def test_explicit_grid_is_distinct_from_indexed_python_callable(tmp_path: Path) -> None:
    kernel: str = """import triton as tr
import triton.language as tl
@tr.jit
def kernel(x, y, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y + i, tl.load(x + i))
"""
    source: str = """from torch import nn
from ops import kernel
class Model(nn.Module):
    def forward(self, x, y, funcs):
        kernel[(4,)](x, y, BLOCK=32)
        return funcs[0](y)
"""
    functions: dict[str, dict[str, Any]] = _functions(
        tmp_path, ops=kernel, model=source
    )
    fn: dict[str, Any] = functions["model.Model.forward"]
    (launch,) = (t for t in fn["terms"] if t["op"] == "gpu.launch")
    assert launch["target"] == "ops.kernel"
    assert launch["effect"] == "opaque"
    assert fn["terms"][launch["inputs"][0]]["op"] == "tuple"
    assert fn["terms"][fn["outputs"][0]]["attributes"]["indirect"] == "true"
    terms: dict[str, dict[str, Any]] = {
        t["op"]: t for t in functions["ops.kernel"]["terms"]
    }
    assert terms["gpu.load"]["effect"] == "state"
    assert terms["gpu.store"]["effect"] == "write"
    assert terms["gpu.store"]["writes"] == terms["gpu.store"]["inputs"][:1]


def test_dynamic_projection_uses_default_dimensions_and_keeps_host_predicate() -> None:
    example: Path = Path(__file__).parents[2] / "examples" / "source_export.py"
    study: dict[str, Any] = compile_files(
        [example],
        stage="optimize",
        entry="DynamicProjection",
        inputs={"x": [256, 16]},
        semantics="algebraic",
    )
    model: dict[str, Any] = next(
        m
        for m in study["program"]["models"]
        if m["symbol"].endswith(".DynamicProjection")
    )
    assert model["members"][0]["type"]["shape"] == ["width", "expansion"]
    function: dict[str, Any]
    (function,) = study["optimization"]["functions"]
    edit: dict[str, Any]
    (edit,) = (e for e in function["edits"] if e["action"] == "reassociate")
    assert edit["original_work"] == 16 * edit["replacement_work"] == 4_194_304
    launches: list[list[str]] = []
    for block in function["blocks"]:
        operators: dict[int, str] = {i["id"]: i["op"] for i in block["instructions"]}
        launches.extend(
            [operators[i] for i in launch["members"]] for launch in block["launches"]
        )
    assert ["add", "relu", "mul"] in launches
    assert all("gt" not in launch for launch in launches)
