"""Static model source and native semantic projections, independent of torch."""

from __future__ import annotations

import ast
import io
import tokenize
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from proofline._native import source as _native

__all__ = ["SourceSession", "compile_files", "from_ir", "from_spec", "from_trace"]

Stage = Literal["index", "extract", "compile", "link", "analyze", "optimize"]
Backend = Literal["auto", "torch", "inductor", "triton", "cuda"]
Dispatch = Literal["static", "multiversion", "adaptive"]
Objective = Literal["latency", "memory"]
CostModel = Literal["auto", "legacy", "ktier"]
_Document = dict[str, Any]
_Paths = str | Path | Sequence[str | Path]


class SourceSession:
    """Keep the latest native project revision for repeated compile_files calls.

    Pass one instance as session= when exploring a project's workloads or
    exporting several implementations. Each query rereads the source bytes.
    A session retains a single revision in memory, including its link facts.
    """

    def __init__(self) -> None:
        self._native: _native.SourceSession = _native.SourceSession()

    @property
    def stats(self) -> dict[str, int | bool]:
        """File counts, image and linkage reuse for the latest successful query."""
        return self._native.stats

    @property
    def reused_query(self) -> bool:
        """Whether the latest successful call reused its complete native study."""
        return self._native.reused_query

    def clear(self) -> None:
        """Release retained work and start the next query from fresh syntax."""
        self._native.clear()


def _parse(path: Path, data: bytes | None = None) -> tuple[str, ast.Module, str, bytes]:
    # Keep CRLF and lone CR bytes in the decoded snapshot. AST columns
    # count UTF-8 bytes even when a coding cookie specifies another codec.
    # Native publication also needs the original bytes for the patch preimage.
    if data is None:
        data = path.read_bytes()
    encoding: str
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    text: str = data.decode(encoding)
    return text, ast.parse(text, filename=str(path)), encoding, data


def _path(value: str | Path | None) -> Path | None:
    return Path(value) if value is not None else None


def _arguments(
    value: Mapping[str, object] | Sequence[str] | None,
) -> dict[str, object] | Sequence[str]:
    # Native parsing distinguishes a name-to-value dict from CLI strings.
    if value is None:
        return {}
    return dict(value) if isinstance(value, Mapping) else value


def _normalize_profile(profile: Mapping[str, object] | None) -> dict[str, object]:
    """Serialize Python calibration objects; native options own rates and units."""
    if profile is None:
        return {}
    out: dict[str, object] = dict(profile)

    for key in ("l2_calibration", "calibration"):
        val: object = out.get(key)
        if isinstance(val, Mapping):
            out[key] = dict(val)
        elif hasattr(val, "to_dict"):
            out[key] = val.to_dict()

    tiers_raw: object = out.get("memory_tiers")
    if (
        isinstance(tiers_raw, Sequence)
        and not isinstance(tiers_raw, (str, bytes))
        and any(not isinstance(item, Mapping) for item in tiers_raw)
    ):
        from proofline.hardware.profiles import encode_memory_tiers

        out["memory_tiers"] = encode_memory_tiers(tiers_raw)

    return out


def _run(
    frontend: str,
    data: object,
    *,
    session: SourceSession | None = None,
    root: str | Path | None = None,
    stage: Stage = "compile",
    library: bool = False,
    entry: str = "",
    inputs: Mapping[str, object] | Sequence[str] | None = None,
    members: Mapping[str, object] | Sequence[str] | None = None,
    bindings: Mapping[str, float | str] | Sequence[str] | None = None,
    semantics: str = "exact",
    backend: Backend = "auto",
    dispatch: Dispatch = "multiversion",
    instrument_dispatch: bool = False,
    cuda_graphs: bool = True,
    gpu: str = "",
    dtype: str = "",
    cost_model: CostModel | None = None,
    profile: Mapping[str, object] | None = None,
    objective: Objective | None = None,
    memory_budget: int | str | None = None,
    inference: bool = False,
    decode_steps: int | None = None,
    training: bool = False,
    frozen: bool = False,
    project_root: str | Path | None = None,
    emit_source: str | Path | None = None,
    emit_patch: str | Path | None = None,
    output: str | Path | None = None,
    text: bool = False,
    diagnostics: bool = False,
) -> _Document | str:
    options: _Document = {
        "stage": stage,
        "root": _path(root),
        "library": library,
        "entry": entry,
        "inputs": _arguments(inputs),
        "members": _arguments(members),
        "bindings": _arguments(bindings),
        "semantics": semantics,
        "backend": backend,
        "dispatch": dispatch,
        "instrument_dispatch": instrument_dispatch,
        "cuda_graphs": cuda_graphs,
        "gpu": gpu,
        "dtype": dtype,
        "cost_model": cost_model,
        "profile": _normalize_profile(profile),
        "objective": objective,
        "memory_budget": memory_budget,
        "inference": inference,
        "decode_steps": decode_steps,
        "training": training,
        "frozen": frozen,
        "project_root": _path(project_root),
        "emit_source": _path(emit_source),
        "emit_patch": _path(emit_patch),
        "output": _path(output),
        "text": text,
        "diagnostics": diagnostics,
    }
    if frontend == "python":
        paths: Sequence[str | Path] = (
            [data]
            if isinstance(data, (str, Path))
            else cast(Sequence[str | Path], data)
        )
        build: Callable[..., _Document | str] = (
            _native.build if session is None else session._native.build
        )
        return build(
            [Path(path) for path in paths],
            options["root"],
            _parse,
            options,
        )
    if frontend == "ir" and stage == "optimize":
        options["parse"] = _parse
    return _native.project(frontend, data, options)


def compile_files(
    paths: _Paths,
    *,
    session: SourceSession | None = None,
    root: str | Path | None = None,
    stage: Stage = "compile",
    library: bool = False,
    entry: str = "",
    inputs: Mapping[str, object] | None = None,
    members: Mapping[str, object] | None = None,
    bindings: Mapping[str, float | str] | None = None,
    semantics: str = "exact",
    backend: Backend = "auto",
    dispatch: Dispatch = "multiversion",
    instrument_dispatch: bool = False,
    cuda_graphs: bool = True,
    gpu: str = "",
    dtype: str = "",
    cost_model: CostModel | None = None,
    profile: Mapping[str, object] | None = None,
    objective: Objective | None = None,
    memory_budget: int | str | None = None,
    inference: bool = False,
    decode_steps: int | None = None,
    training: bool = False,
    frozen: bool = False,
    project_root: str | Path | None = None,
    emit_source: str | Path | None = None,
    emit_patch: str | Path | None = None,
) -> _Document:
    """Analyze Python syntax without importing the project or PyTorch.

    Pass a SourceSession to reuse unchanged syntax, semantic definitions
    and link facts while varying the workload or deployment policy.

    With stage="optimize", emit_source writes the optimized project and
    emit_patch writes the same changes as a unified diff. The import root
    resolves symbols; project_root defines the files and paths to publish.
    Members bind tensor shapes such as {"Layer.W": [16, 64]}. Bindings
    specialize names for linking and optimization, or supply numeric values
    for analysis.

    Dispatch controls the generated program: "static" binds a fixed target,
    "multiversion" selects an implementation at region entry (default), and
    "adaptive" specializes at runtime. Set instrument_dispatch=True to emit
    dispatch counters in generated kernel modules. The compiler enables CUDA
    Graph replay for eligible inference entries by default. Set cuda_graphs=False
    to disable replay. The deployment report lists selected replay_entries.

    Frozen weights imply inference. For autoregressive generation, decode_steps
    prices a positive number of new tokens and implies inference. With one
    token only the prompt pass is needed. By default the generation call
    supplies the length at runtime; a profile can also supply decode_steps.
    The arithmetic dtype uses the common floating input type. For index-only
    inputs it can use the type of explicitly bound floating members; ambiguous
    formats default to fp32. Device regions follow local types, including
    explicit casts. Set dtype to pin the requested arithmetic format.
    Input mappings can specify shape, dtype, device and layout independently,
    e.g. {"x": {"shape": [4, 128], "dtype": "fp16", "device": "cuda:0"}}.
    The equivalent CLI syntax is --input x=4,128:fp16@cuda:0. The device
    describes execution; gpu and profile optionally price the workload.
    Auto multiversion can generate accelerated variants from the graph alone
    under the selected numerical contract (exact by default), preserving a
    portable path for CPU and gradient-enabled calls.
    Training enables activation checkpoint planning.
    Use objective="memory" to minimize peak extra device storage, or supply
    memory_budget in bytes or as a size such as "4GiB". This covers extra
    persistent data, saved activations and workspace; shared model weights,
    inputs and outputs form the baseline. With profile["programs"], the
    requested objective and budget compare whole-program measurements,
    then the winning recipe supplies its own regional objective and budget.
    The returned document includes both native decisions.
    """
    return cast(
        _Document,
        _run(
            "python",
            paths,
            session=session,
            root=root,
            stage=stage,
            library=library,
            entry=entry,
            inputs=inputs,
            members=members,
            bindings=bindings,
            semantics=semantics,
            backend=backend,
            dispatch=dispatch,
            instrument_dispatch=instrument_dispatch,
            cuda_graphs=cuda_graphs,
            gpu=gpu,
            dtype=dtype,
            cost_model=cost_model,
            profile=profile,
            objective=objective,
            memory_budget=memory_budget,
            inference=inference,
            decode_steps=decode_steps,
            training=training,
            frozen=frozen,
            project_root=project_root,
            emit_source=emit_source,
            emit_patch=emit_patch,
        ),
    )


def from_ir(
    document: Mapping[str, object] | Sequence[Mapping[str, object]], **options: Any
) -> _Document:
    """Link saved definitions. Supply project_root to preview or publish source edits."""
    return cast(_Document, _run("ir", document, **options))


def from_spec(spec: Mapping[str, object], **options: Any) -> _Document:
    """Normalize a named tensor model specification, then apply compile_files options."""
    return cast(_Document, _run("spec", spec, **options))


def from_trace(trace: object, **options: Any) -> _Document:
    """Project an observed ComputeDAG, trace or prefix, retaining its original scope."""
    return cast(_Document, _run("trace", trace, **options))
