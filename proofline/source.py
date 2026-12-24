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


def _infer_profile_dtype(
    dtype: str,
    inputs: Mapping[str, object] | Sequence[str] | None,
) -> str:
    if dtype.strip():
        return dtype.strip().lower()
    raw_dtypes: list[str] = []
    if isinstance(inputs, Mapping):
        for spec in inputs.values():
            if isinstance(spec, Mapping):
                raw_dtypes.append(str(spec.get("dtype") or "").strip().lower())
            elif isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[1], str):
                raw_dtypes.append(spec[1].strip().lower())
    elif isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)):
        for entry in inputs:
            for item in str(entry).split(";"):
                if ":" in item:
                    raw_dtypes.append(item.rsplit(":", 1)[1].strip().lower())
    found: str = ""
    for raw in raw_dtypes:
        if not raw:
            continue
        if not (raw.startswith(("fp", "float")) or raw in ("bf16", "bfloat16", "tf32")):
            continue
        if found and found != raw:
            return "fp32"
        found = raw
    return found or "fp32"


def _normalize_profile(
    profile: Mapping[str, object] | None,
    *,
    dtype: str = "",
    inputs: Mapping[str, object] | Sequence[str] | None = None,
) -> dict[str, object]:
    """Normalize source profile dicts, including KTierCalibrator objects,
    MemoryTier entries, and calibrated hardware profiles saved by `proofline calibrate`.
    """
    if profile is None:
        return {}
    out: dict[str, object] = dict(profile)

    for key in ("l2_calibration", "calibration"):
        val = out.get(key)
        if val is not None and not isinstance(val, Mapping) and hasattr(val, "to_dict"):
            out[key] = val.to_dict()

    tiers_raw = out.get("memory_tiers")
    if (
        isinstance(tiers_raw, Sequence)
        and not isinstance(tiers_raw, (str, bytes))
        and any(not isinstance(item, Mapping) for item in tiers_raw)
    ):
        from proofline.hardware.profiles import encode_memory_tiers

        out["memory_tiers"] = encode_memory_tiers(tiers_raw)

    is_hw_profile = ("F" in out or "BW" in out) and not (
        "peak_flops" in out and "bandwidth" in out
    )
    if is_hw_profile:
        fmt = _infer_profile_dtype(dtype, inputs)
        fmt_aliases = {
            "float32": "fp32",
            "float16": "fp16",
            "bfloat16": "bf16",
            "float64": "fp64",
        }
        fmt = fmt_aliases.get(fmt, fmt)
        rates = out.get("format_rates")
        rates_map: dict[str, float] = {}
        if isinstance(rates, Mapping):
            rates_map = {str(k).lower(): float(v) for k, v in rates.items()}
        elif isinstance(rates, Sequence) and not isinstance(rates, (str, bytes)):
            for pair in rates:
                if isinstance(pair, Sequence) and len(pair) == 2:
                    rates_map[str(pair[0]).lower()] = float(pair[1])

        if "peak_flops" not in out:
            peak: object = None
            if fmt in rates_map and rates_map[fmt] > 0:
                peak = rates_map[fmt]
            elif f"F_{fmt}" in out and out[f"F_{fmt}"]:
                peak = out[f"F_{fmt}"]
            elif fmt == "bf16" and out.get("F_fp16"):
                peak = out["F_fp16"]
            elif "F" in out and out["F"]:
                peak = out["F"]
            if peak is not None:
                out["peak_flops"] = float(peak)  # type: ignore[arg-type]
        if "scalar_flops" not in out:
            scalar = out.get("F_fp32") or rates_map.get("fp32") or out.get("F")
            if scalar is not None:
                out["scalar_flops"] = float(scalar)  # type: ignore[arg-type]
        if "bandwidth" not in out and out.get("BW"):
            out["bandwidth"] = float(out["BW"])  # type: ignore[arg-type]
        if "cache_bytes" not in out and out.get("sram_bytes"):
            out["cache_bytes"] = float(out["sram_bytes"])  # type: ignore[arg-type]
        if "cache_bandwidth" not in out and out.get("l2_bw_gbs"):
            out["cache_bandwidth"] = float(out["l2_bw_gbs"]) * 1e9  # type: ignore[arg-type]
        if "sms" not in out and out.get("sm_count"):
            out["sms"] = int(out["sm_count"])  # type: ignore[arg-type]
        if "shared_bytes" not in out:
            if out.get("sm_sram_bytes"):
                out["shared_bytes"] = float(out["sm_sram_bytes"])  # type: ignore[arg-type]
            elif out.get("smem_per_sm_kb"):
                out["shared_bytes"] = float(out["smem_per_sm_kb"]) * 1024.0  # type: ignore[arg-type]
        eager_mode = bool(out.get("eager", False))
        if "launch_us" not in out:
            tau = out.get("tau_eager") if eager_mode else out.get("tau_graph", out.get("t"))
            if tau is not None:
                out["launch_us"] = float(tau) * 1e6  # type: ignore[arg-type]
        if "host_launch_us" not in out and out.get("tau_eager") is not None:
            out["host_launch_us"] = float(out["tau_eager"]) * 1e6  # type: ignore[arg-type]
        if "triton_wrapper_us" not in out and out.get("tau_triton_py") is not None:
            out["triton_wrapper_us"] = float(out["tau_triton_py"]) * 1e6  # type: ignore[arg-type]
        if "cost_model" not in out and (
            out.get("l2_calibration")
            or out.get("calibration")
            or out.get("memory_tiers")
            or out.get("q_half_bytes")
        ):
            out["cost_model"] = "ktier"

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
        "profile": _normalize_profile(profile, dtype=dtype, inputs=inputs),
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
    The arithmetic dtype uses the common floating
    input type or fp32. Training enables activation checkpoint planning.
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
