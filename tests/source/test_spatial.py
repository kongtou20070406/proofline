"""Exercise source-level strip inference and the uncut PyTorch paths."""

from __future__ import annotations

import importlib
import json
import runpy
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from proofline.cli import main
from proofline.source import compile_files

pytest.importorskip("torch")
import torch
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

Record = dict[str, Any]

_SUPER_RESOLUTION: str = """from torch import nn

class Image(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, padding=5 // 2), nn.Tanh(),
            nn.Conv2d(16, 12, 3, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(12, scale ** 2, 3, padding=1), nn.PixelShuffle(scale)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
"""


def _local(
    first: str,
    second: str = "3, padding=1",
    activation: str = "nn.Tanh()",
    body: str = "return self.down(self.act(self.up(x)))",
) -> str:
    statements: str = body.replace("\n", "\n        ")
    return f"""from torch import nn

class Image(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Conv2d(2, 12, {first})
        self.act = {activation}
        self.down = nn.Conv2d(12, 2, {second})

    def forward(self, x):
        {statements}
"""


@pytest.fixture(autouse=True, scope="module")
def _small_cpu_images() -> Iterator[None]:
    # Keep these many tiny convolutions on one core throughout the module.
    before: int = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(614)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(before)


class _Convolutions(TorchDispatchMode):
    """Observe actual launches without changing the model's hook state."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[tuple[int, ...]] = []

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        if func._schema.name in {
            "aten::convolution",
            "aten::conv2d",
            "aten::_convolution",
        }:
            self.inputs.append(tuple(args[0].shape))
        return func(*args, **(kwargs or {}))


def _source(tmp_path: Path, text: str) -> Path:
    directory: Path = tmp_path / "source"
    directory.mkdir()
    path: Path = directory / "photo.py"
    path.write_text(text, encoding="utf-8")
    return path


def _optimize(
    source: Path,
    shape: list[int],
    *,
    frozen: bool = False,
    semantics: str = "numerical",
    **options: Any,
) -> Record:
    return compile_files(
        source,
        entry="Image",
        stage="optimize",
        inputs={"x": shape},
        backend="torch",
        inference=not frozen,
        frozen=frozen,
        semantics=semantics,
        **options,
    )


def _site(report: Record) -> Record:
    sites: list[Record] = [
        row
        for row in report["deployment"]["decisions"]
        if row["rule"] == "spatial_tile"
    ]
    assert len(sites) == 1, [row["symbol"] for row in sites]
    return sites[0]


def _pair(path: Path, deployed: Path, *args: int) -> tuple[nn.Module, nn.Module]:
    reference: nn.Module = runpy.run_path(str(path))["Image"](*args).eval()
    candidate: nn.Module = runpy.run_path(str(deployed / path.name))["Image"](
        *args
    ).eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


@pytest.mark.skipif(shutil.which("git") is None, reason="requires git apply")
def test_published_super_resolution_recomputes_halos_and_handles_live_sizes(
    tmp_path: Path,
) -> None:
    path: Path = _source(tmp_path, _SUPER_RESOLUTION)
    deployed: Path = tmp_path / "deployed"
    patch: Path = tmp_path / "photo.patch"
    report: Path = tmp_path / "report.json"
    main(
        [
            "source",
            "optimize",
            str(path),
            "--entry",
            "Image",
            "--bind",
            "scale=3",
            "--input",
            "x=3,1,67,29:fp32",
            "--backend",
            "torch",
            "--inference",
            "--semantics",
            "numerical",
            "--objective",
            "memory",
            "--emit-source",
            str(deployed),
            "--emit-patch",
            str(patch),
            "-o",
            str(report),
        ]
    )
    site: Record = _site(json.loads(report.read_text()))
    options: Record = {v["name"]: v for v in site["alternatives"]}
    selected: Record = options[site["selected"]]
    assert selected["name"].startswith("strips_")
    assert selected["peak_bytes"] < options["original"]["peak_bytes"]
    assert selected["cost"]["work"] > options["original"]["cost"]["work"]

    checkout: Path = tmp_path / "checkout"
    shutil.copytree(path.parent, checkout)
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "apply", str(patch.resolve())], cwd=checkout, check=True)
    assert (checkout / path.name).read_bytes() == (deployed / path.name).read_bytes()
    assert path.read_text() == _SUPER_RESOLUTION
    reference, candidate = _pair(path, checkout, 3)
    with torch.inference_mode():
        image: Tensor = torch.randn(3, 1, 67, 29)
        with _Convolutions() as calls:
            out: Tensor = candidate(image)
        torch.testing.assert_close(out, reference(image))
        assert out.shape == (3, 1, 201, 87)
        # Count source pixels read by the first convolution. The discarded
        # border of one strip overlaps its neighbor, while the peak drops.
        first: list[tuple[int, ...]] = [s for s in calls.inputs if s[1] == 1]
        assert first and max(s[-2] for s in first) < image.size(-2)
        pixels: int = sum(b * h * w for b, _, h, w in first)
        assert pixels > image.numel()
        # All three convolutions operate at input resolution. Their actual
        # weighted work must grow by the ratio of processed pixel counts.
        assert selected["cost"]["work"] / options["original"]["cost"][
            "work"
        ] == pytest.approx(pixels / image.numel())

        # Reuse the same artifact with a tail strip, a small image, a
        # non-contiguous batch, an unbatched image, and a new checkpoint.
        reference.encoder[0].weight.mul_(-0.75)
        candidate.load_state_dict(reference.state_dict(), strict=True)
        for sample in (
            image,
            torch.randn(1, 1, 3, 5),
            torch.randn(2, 1, 59, 71)[..., ::2],
            torch.randn(1, 33, 17),
            torch.empty(0, 1, 19, 17),
        ):
            torch.testing.assert_close(candidate(sample), reference(sample))
    # A constructor binding prices a workload; the original constructor
    # can still be used with a different scale and matching parameters.
    reference2, candidate2 = _pair(path, checkout, 2)
    with torch.inference_mode():
        torch.testing.assert_close(candidate2(image), reference2(image))
    # Changing a kernel changes the receptive field without changing the
    # output shape. A cached halo for the original kernel would leave seams.
    reference2.encoder[0] = nn.Conv2d(1, 16, 7, padding=3).eval()
    candidate2.encoder[0] = nn.Conv2d(1, 16, 7, padding=3).eval()
    candidate2.load_state_dict(reference2.state_dict(), strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(candidate2(image), reference2(image))

    # A model hook observes one call on the original full input and can
    # replace the intermediate. No part of it is replayed per strip.
    observed: list[tuple[int, ...]] = []

    def shift(module: nn.Module, inputs: tuple[Tensor], result: Tensor) -> Tensor:
        observed.append(tuple(inputs[0].shape))
        return result + 0.125

    with candidate.encoder.register_forward_hook(shift), torch.no_grad():
        expected: Tensor = reference.decoder(reference.encoder(image) + 0.125)
        torch.testing.assert_close(candidate(image), expected)
    assert observed == [tuple(image.shape)]
    reference.train()
    candidate.train()
    with torch.no_grad(), _Convolutions() as calls:
        torch.testing.assert_close(candidate(image), reference(image))
    assert len(calls.inputs) == 6

    def gradients(model: nn.Module, x: Tensor) -> tuple[Tensor, ...]:
        y: Tensor = model(x)
        return torch.autograd.grad(y.square().mean(), (x, *model.parameters()))

    x: Tensor = torch.randn(2, 1, 21, 17, requires_grad=True)
    for training in (True, False):
        with _Convolutions() as calls:
            actual: tuple[Tensor, ...] = gradients(candidate.train(training), x)
        assert len(calls.inputs) == 3
        torch.testing.assert_close(actual, gradients(reference.train(training), x))


@pytest.mark.parametrize(
    "model",
    [
        _local("(3, 5), padding=(2, 2), dilation=(2, 1), padding_mode='reflect'"),
        _local("5, padding=2, padding_mode='replicate'"),
        _local("(4, 3), padding='same'"),
        # Reflection in an even kernel's last row reaches one row
        # *before* it despite having zero top padding.
        _local("3, padding=1", "2, padding='same', padding_mode='reflect'"),
    ],
    ids=["dilated-reflect", "replicate", "asymmetric-same", "reflected-tail"],
)
def test_strip_edges_use_the_original_image_boundary(
    tmp_path: Path, model: str
) -> None:
    path: Path = _source(tmp_path, model)
    deployed: Path = tmp_path / "tiles"
    site: Record = _site(
        _optimize(
            path,
            [1, 2, 47, 19],
            frozen=True,
            semantics="algebraic",
            objective="memory",
            emit_source=deployed,
        )
    )
    assert site["selected"].startswith("strips_")
    reference, candidate = _pair(path, deployed)
    with torch.inference_mode():
        x: Tensor = torch.randn(1, 2, 47, 19).contiguous(
            memory_format=torch.channels_last
        )
        x[..., 0, :] = 4.0
        x[..., -1, :] = -4.0
        with _Convolutions() as calls:
            actual: Tensor = candidate(x)
        assert len(calls.inputs) > 2
        expected: Tensor = reference(x)
        torch.testing.assert_close(actual, expected)
        assert actual.is_contiguous(
            memory_format=torch.channels_last
        ) == expected.is_contiguous(memory_format=torch.channels_last)


def test_batch_partition_can_fit_without_recomputing_spatial_neighbors(
    tmp_path: Path,
) -> None:
    path: Path = _source(tmp_path, _SUPER_RESOLUTION)
    deployed: Path = tmp_path / "batch"

    shape: list[int] = [4, 1, 43, 29]
    latency: Record = _site(_optimize(path, shape, bindings={"scale": 2}))
    assert latency["selected"] == "original"
    options: Record = {v["name"]: v for v in latency["alternatives"]}
    chunks: list[Record] = [
        v
        for name, v in options.items()
        if name.startswith("batch_")
        and v["peak_bytes"] < options["original"]["peak_bytes"]
    ]
    assert chunks
    cap: int = int(max(v["peak_bytes"] for v in chunks))
    budgeted: Record = _optimize(
        path, shape, bindings={"scale": 2}, memory_budget=cap, emit_source=deployed
    )
    assert budgeted["deployment"]["memory"]["feasible"]
    alternative: Record = options[_site(budgeted)["selected"]]
    assert alternative["name"].startswith("batch_")
    assert alternative["cost"]["work"] == options["original"]["cost"]["work"]
    reference, candidate = _pair(path, deployed, 2)
    with torch.inference_mode():
        x: Tensor = torch.randn(4, 1, 43, 29)
        with _Convolutions() as calls:
            y: Tensor = candidate(x)
        first: list[tuple[int, ...]] = [s for s in calls.inputs if s[1] == 1]
        assert len(first) > 1 and sum(s[0] for s in first) == len(x)
        assert all(s[-2:] == x.shape[-2:] for s in first)
        torch.testing.assert_close(y, reference(x))
        # The visible result has the convolution's dtype, even when the
        # original input remains float32 under automatic mixed precision.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(
                candidate(x), reference(x), rtol=0.02, atol=0.004
            )


def test_linked_strided_stem_keeps_output_row_phase_across_strip_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source: Path = tmp_path / "source_photos"
    deployed: Path = tmp_path / "published_photos"
    chunked: Path = tmp_path / "chunked_photos"
    source.mkdir()
    (source / "features.py").write_text(
        """from torch import nn

class Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, (3, 5), stride=(2, 3), padding="valid"),
            nn.Tanh(),
        )

    def forward(self, image):
        return self.net(image)
"""
    )
    (source / "__init__.py").write_text(
        """from .features import Stem
from torch import nn

class Image(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = Stem()
        self.out = nn.Sequential(
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 3, padding=1)
        )

    def forward(self, x):
        return self.out(self.stem(x))
"""
    )

    report: Record = _optimize(
        source, [1, 1, 89, 49], emit_source=deployed, objective="memory"
    )
    assert any(
        row["rule"] == "spatial_tile"
        and row["symbol"].endswith("Image.forward")
        and row["selected"].startswith("strips_")
        for row in report["deployment"]["decisions"]
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    reference: nn.Module = importlib.import_module(source.name).Image().eval()
    candidate: nn.Module = importlib.import_module(deployed.name).Image().eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    with torch.inference_mode():
        for height, width in ((89, 49), (82, 50), (31, 25)):
            image: Tensor = torch.randn(1, 1, height, width)
            with _Convolutions() as calls:
                actual: Tensor = candidate(image)
            torch.testing.assert_close(actual, reference(image))
            assert actual.shape[-2:] == ((height - 3) // 2 + 1, (width - 5) // 3 + 1)
            if height == 89:
                # The two modules are tiled together, from the first convolution.
                assert max(s[-2] for s in calls.inputs if s[1] == 1) < height
    # A pure batch split preserves a downsampled result directly; inferring
    # an integer output:input size ratio would yield zero rows here.
    batch_plan: Record = _optimize(
        source,
        [4, 1, 89, 49],
        emit_source=chunked,
        profile={"choices": {"spatial_tile": "batch_2"}},
    )
    assert _site(batch_plan)["selected"] == "batch_2"
    by_batch: nn.Module = importlib.import_module(chunked.name).Image().eval()
    by_batch.load_state_dict(reference.state_dict(), strict=True)
    with torch.inference_mode():
        images: Tensor = torch.randn(5, 1, 89, 49)
        with _Convolutions() as calls:
            batch_result: Tensor = by_batch(images)
        assert [s[0] for s in calls.inputs if s[1] == 1] == [2, 2, 1]
        torch.testing.assert_close(batch_result, reference(images))


@pytest.mark.parametrize(
    "model",
    [
        _local("3, padding=1, padding_mode='circular'"),
        _local("3, padding=1", activation="nn.Softmax(dim=-2)"),
    ],
    ids=["cyclic-padding", "row-reduction"],
)
def test_row_nonlocal_operations_keep_the_full_extent(
    tmp_path: Path, model: str
) -> None:
    path: Path = _source(tmp_path, model)
    deployed: Path = tmp_path / "nonlocal"
    report: Record = _optimize(
        path, [1, 2, 47, 19], objective="memory", emit_source=deployed
    )
    # A full nonlocal result can feed a distinct, local suffix. The first
    # convolution must see the whole image even when that suffix is tiled.
    for cut in report["optimization"]["spatial_choices"]:
        assert all(conv["member"] == "down" for conv in cut["convolutions"])
    reference, candidate = _pair(path, deployed)
    with torch.inference_mode():
        image: Tensor = torch.randn(1, 2, 47, 19)
        image[..., 0, :] = 4.0
        image[..., -1, :] = -4.0
        with _Convolutions() as original:
            expected: Tensor = reference(image)
        with _Convolutions() as calls:
            result: Tensor = candidate(image)
        torch.testing.assert_close(result, expected)
        assert [shape for shape in calls.inputs if shape[1] == 2] == [
            original.inputs[0]
        ]


def test_nested_sequential_has_one_parent_result_and_addressable_children(
    tmp_path: Path,
) -> None:
    path: Path = _source(
        tmp_path,
        """from torch import nn
from torch.nn import functional as F

class Image(nn.Module):
    def __init__(self, scale=2):
        super().__init__()
        self.scale = scale
        self.pipe = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.Tanh()),
            nn.Sequential(nn.Conv2d(32, 16, 3, padding=1), nn.ReLU()),
            nn.Conv2d(16, 3 * scale ** 2, 1),
        )

    def forward(self, x):
        return F.pixel_shuffle(self.pipe(x), self.scale)
""",
    )
    deployed: Path = tmp_path / "nested"
    report: Record = _optimize(
        path, [1, 3, 33, 17], objective="memory", emit_source=deployed
    )
    assert _site(report)["selected"].startswith("strips_")
    (model,) = report["program"]["models"]
    fields: Record = {m["name"]: m for m in model["members"]}
    assert fields["pipe[0]"]["attributes"]["length"] == "2"
    assert fields["pipe[1][0]"]["target"] == "torch.nn.Conv2d"
    assert fields["pipe[1][0]"]["attributes"]["container"] == "pipe[1]"
    (forward,) = report["linkage"]["functions"]
    (pipe,) = forward["slots"]
    assert [s["shape"][1] for s in pipe["outputs"]] == ["32", "16", "12"]
    reference, candidate = _pair(path, deployed)
    with torch.inference_mode(), _Convolutions() as calls:
        image: Tensor = torch.randn(1, 3, 33, 17)
        actual: Tensor = candidate(image)
        assert len(calls.inputs) > 3
        torch.testing.assert_close(actual, reference(image))


@pytest.mark.parametrize(
    ("body", "expect_strips"),
    [
        # Nested method calls start at the same byte as self.up(x).
        ("return self.down(self.up(x).tanh().relu())", True),
        ("return self.down(self.up(x).relu().clamp(0, 1))", True),
        ("return (self.down(self.act(self.up(x))) + x).mean(dim=-2)", True),
        ("apply = self.up\na = apply(x)\nb = self.act(a)\nreturn self.down(b)", True),
        (
            "reader = lambda: a\na = self.up(x)\nb = self.act(a)\ny = self.down(b)\nreturn y, reader()",
            True,
        ),
        (
            "a = self.up(x)\nb = self.act(a)\ny = self.down(b)\nreturn y, locals()['a']",
            False,
        ),
    ],
    ids=[
        "method-chain",
        "bounded-activation",
        "residual-reduction",
        "bound-module",
        "closure",
        "live-locals",
    ],
)
def test_spatial_expression_preserves_python_bindings(
    tmp_path: Path, body: str, expect_strips: bool
) -> None:
    path: Path = _source(tmp_path, _local("3, padding=1", body=body))
    deployed: Path = tmp_path / "expressions"
    report: Record = _optimize(
        path, [1, 2, 47, 19], objective="memory", emit_source=deployed
    )
    reference, candidate = _pair(path, deployed)
    with torch.inference_mode():
        image: Tensor = torch.randn(1, 2, 47, 19)
        with _Convolutions() as calls:
            result: Any = candidate(image)
        torch.testing.assert_close(result, reference(image))
        if expect_strips:
            assert _site(report)["selected"].startswith("strips_")
            assert len(calls.inputs) > 2


def test_module_and_functional_windows_share_geometry(tmp_path: Path) -> None:
    path: Path = _source(
        tmp_path,
        """from torch import Tensor, nn
from torch.nn import functional as F
class Image(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.ModuleList([nn.Conv2d(2, 32, 3), nn.Conv2d(32, 2, 3)])

    def forward(self, x):
        z: Tensor = F.conv2d(x, self.filters[0].weight, self.filters[0].bias, padding=(1, 1))
        return self.filters[1](F.leaky_relu(negative_slope=0.1, input=z))
""",
    )
    output: Path = tmp_path / "strip"
    report: Record = _optimize(
        path, [2, 2, 49, 29], objective="memory", emit_source=output
    )
    (cut,) = report["optimization"]["spatial_choices"]
    assert [entry["kind"] for entry in cut["convolutions"]] == ["functional", "module"]
    assert _site(report)["selected"].startswith("strips_")
    reference, candidate = _pair(path, output)
    with torch.inference_mode():
        image: Tensor = torch.randn(2, 2, 49, 29)
        with _Convolutions() as calls:
            actual: Tensor = candidate(image)
        assert len(calls.inputs) > 2
        torch.testing.assert_close(actual, reference(image))


def test_composed_functional_windows_follow_live_parent_slots(tmp_path: Path) -> None:
    source: Path = _source(
        tmp_path,
        """from torch import nn
from torch.nn import functional as F

class First(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Conv2d(3, 32, 3)
        self.padding = 1
        self.stride = 1

    def forward(self, image):
        return F.conv2d(image, self.weights.weight, padding=self.padding,
                        stride=self.stride).relu()

class Image(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = First()
        self.output = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x):
        return self.output(self.stem(x))
""",
    )
    deployed: Path = tmp_path / "composed"
    report: Record = _optimize(
        source, [1, 3, 65, 36], objective="memory", emit_source=deployed
    )
    site: Record = _site(report)
    assert site["symbol"].endswith("Image.forward")
    assert site["selected"].startswith("strips_")
    reference, candidate = _pair(source, deployed)
    with torch.inference_mode():
        for pad, step in ((1, 1), ((0, 1), (2, 1)), ("valid", 3)):
            reference.stem.padding = candidate.stem.padding = pad
            reference.stem.stride = candidate.stem.stride = step
            image: Tensor = torch.randn(1, 3, 65, 36)
            with _Convolutions() as calls:
                actual: Tensor = candidate(image)
            torch.testing.assert_close(actual, reference(image))
            assert max(shape[-2] for shape in calls.inputs if shape[1] == 3) < 65
