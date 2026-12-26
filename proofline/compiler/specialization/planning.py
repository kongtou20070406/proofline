"""Translate workload profiles once and submit groups of regions to the native planner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from proofline._native import emission, engine
from proofline._native import specialization as native
from proofline.hardware.devices import GPU

from .contract import Site


@dataclass(frozen=True, slots=True)
class Sample:
    shape: tuple[int, ...]
    weight: float = 1.0
    reference_us: float | None = None
    kernel_us: float | None = None


@dataclass(frozen=True, slots=True)
class Profile:
    shapes: tuple[Sample, ...]
    dispatch_us: float = 0.0
    setup_us: float = 0.0
    reuse: int = 1
    max_variants: int = 8
    hot_threshold: int = 4


def _integer(value: object, key: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


def _number(value: object, key: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{key} must be a number")
    return float(value)


def _sample(row: object, index: int) -> Sample:
    path: str = f"profile.shapes[{index}]"
    if not isinstance(row, Mapping):
        raise TypeError(f"{path} must be an object with a shape")
    extra: set[str] = set(row) - {"shape", "weight", "reference_us", "kernel_us"}
    if extra:
        raise ValueError(f"{path} has unknown fields: {sorted(extra)}")
    shape: object = row.get("shape")
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"{path}.shape must be a sequence of dimensions")
    return Sample(
        tuple(_integer(d, f"{path}.shape") for d in shape),
        _number(row.get("weight", 1.0), f"{path}.weight"),
        _number(row["reference_us"], f"{path}.reference_us")
        if "reference_us" in row
        else None,
        _number(row["kernel_us"], f"{path}.kernel_us") if "kernel_us" in row else None,
    )


def _profile(settings: Mapping[str, Any], example: tuple[int, ...]) -> Profile:
    extra: set[str] = set(settings) - {
        "shapes",
        "dispatch_us",
        "setup_us",
        "reuse",
        "max_variants",
        "hot_threshold",
    }
    if extra:
        raise ValueError(f"Unknown specialization profile fields: {sorted(extra)}")
    samples: tuple[Sample, ...] = (Sample(example),) if example else ()
    if "shapes" in settings:
        rows: object = settings["shapes"]
        if not isinstance(rows, (list, tuple)):
            raise ValueError("profile.shapes must be an array of shape scenarios")
        samples = tuple(_sample(row, i) for i, row in enumerate(rows))
    return Profile(
        samples,
        _number(settings.get("dispatch_us", 0.0), "profile.dispatch_us"),
        _number(settings.get("setup_us", 0.0), "profile.setup_us"),
        _integer(settings.get("reuse", 1), "profile.reuse"),
        _integer(settings.get("max_variants", 8), "profile.max_variants"),
        _integer(settings.get("hot_threshold", 4), "profile.hot_threshold"),
    )


class _Profiles:
    """Decode global and per-site settings, reusing the default across regions."""

    def __init__(
        self, profile: Mapping[str, Any] | None, example: tuple[int, ...]
    ) -> None:
        if profile is not None and not isinstance(profile, Mapping):
            raise ValueError("specialization profile must be an object")
        self.base: dict[str, Any] = dict(profile or {})
        overrides: object = self.base.pop("sites", {})
        if not isinstance(overrides, Mapping):
            raise TypeError(
                "profile.sites must map line:column to region-specific profiles"
            )
        self.overrides: Mapping[str, Any] = overrides
        self.example: tuple[int, ...] = example
        self.default: Profile = _profile(self.base, example)

    def at(self, line: int, column: int, hint: tuple[int, ...] = ()) -> Profile:
        override: object = self.overrides.get(f"{line}:{column}", {})
        if not isinstance(override, Mapping):
            raise TypeError(f"Invalid profile at site {line}:{column}")
        if override or hint:
            return _profile({**self.base, **override}, hint or self.example)
        return self.default


def profile_at(
    profile: Mapping[str, Any] | None, example: tuple[int, ...], line: int, column: int
) -> Profile:
    """Resolve the same workload data for portable and kernel backends."""
    return _Profiles(profile, example).at(line, column)


def compile_sites(
    sites: Sequence[Site],
    example: tuple[int, ...],
    *,
    target: GPU,
    backend: str,
    dtype: str,
    semantics: str,
    mode: str,
    dynamic: bool,
    profile: Mapping[str, Any] | None,
    autograd: bool = False,
) -> engine.Compilation:
    profiles: _Profiles = _Profiles(profile, example)
    # Intern workload facts only. C++ owns grouping, target projection and
    # portfolio selection; the source adapter retains the site objects.
    keys: dict[Profile, int] = {}
    requests: list[tuple[str, emission.KernelProgram, int]] = []
    for site in sites:
        work: Profile = profiles.at(site.line, site.column, site.shape_hint)
        requests.append(
            (site.symbol, site.kernel.native(), keys.setdefault(work, len(keys)))
        )

    workloads: list[engine.Workload] = [
        engine.Workload(
            [
                native.Scenario(row.shape, row.weight, row.reference_us, row.kernel_us)
                for row in item.shapes
            ],
            item.dispatch_us,
            item.setup_us,
            item.reuse,
            item.max_variants,
            item.hot_threshold,
        )
        for item in keys
    ]
    compiler: engine.Engine = engine.Engine(target.resource_profile())
    return compiler.compile(
        requests, workloads, backend, dtype, semantics, mode, dynamic, autograd
    )
