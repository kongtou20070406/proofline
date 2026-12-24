"""Quantization policy layered over the shared hardware format catalog."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from proofline._compat import publish_records
from proofline._native.encoding import Encoding
from proofline.config import Catalog, current_config, settings
from proofline.hardware.devices import GPU
from proofline.hardware.formats import NumericFormat, format_spec

if TYPE_CHECKING:
    from proofline.serving.models import LLMConfig


def _format(name: str) -> NumericFormat:
    result: NumericFormat | None = format_spec(name)
    if result is None:
        raise ValueError(
            f"Unknown quantization format {name!r}; define it under catalogs.formats"
        )
    return result


@dataclass(frozen=True)
class QuantizationPolicy:
    kv_dtype: str
    group_metadata_bytes: float
    sparse_metadata_bytes: float
    native_capability: str
    weight_only: bool
    unpack_cost: float


def _policy(name: str, row: Mapping[str, Any]) -> QuantizationPolicy:
    if name != "default" and _format(name).name != name:
        raise ValueError("use the canonical format name for a serving precision policy")
    policy: QuantizationPolicy = QuantizationPolicy(**row)
    if policy.native_capability not in (
        "",
        "supports_bf16",
        "supports_fp4",
        "supports_fp8",
    ):
        raise ValueError(f"unknown native_capability: {policy.native_capability!r}")
    if not isinstance(policy.weight_only, bool):
        raise TypeError("weight_only must be boolean")
    _format(policy.kv_dtype)
    for key in ("group_metadata_bytes", "sparse_metadata_bytes", "unpack_cost"):
        value: Any = getattr(policy, key)
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    return policy


QUANTIZATION: Catalog[QuantizationPolicy] = Catalog("quantization", _policy)


@dataclass(frozen=True)
class LLMQuantSpec:
    """Model weight, activation and cache formats. An explicit KV choice wins."""

    fmt: str = field(default_factory=lambda: settings("serving")["quant"])
    kv_dtype: str | None = None
    group_size: int = 0
    sparse_24: bool = False
    lm_head_dtype: str | None = None
    embed_dtype: str | None = None

    @property
    def key(self) -> str:
        return _format(self.fmt).name

    @property
    def policy(self) -> QuantizationPolicy:
        return QUANTIZATION.get(self.key) or QUANTIZATION["default"]

    @property
    def effective_kv_dtype(self) -> str:
        return _format(
            self.kv_dtype if self.kv_dtype is not None else self.policy.kv_dtype
        ).name

    def for_model(
        self, cfg: LLMConfig, gpu: GPU | None = None
    ) -> LLMQuantSpec:
        """Apply HF config unquantized lm_head / embed_tokens hints for sub-16-bit weights."""
        if self.weight_bytes_per_elem() >= 2.0:
            return self
        base: str = (
            _format(cfg.base_dtype).name
            if cfg.base_dtype and format_spec(cfg.base_dtype) is not None
            else ("fp16" if (gpu is not None and not gpu.supports_bf16) else "bf16")
        )
        if base == "bf16" and gpu is not None and not gpu.supports_bf16:
            base = "fp16"
        lm_head: str | None = (
            base
            if (self.lm_head_dtype is None and cfg.unquantized_lm_head)
            else self.lm_head_dtype
        )
        embed: str | None = (
            base
            if (self.embed_dtype is None and cfg.unquantized_embeddings)
            else self.embed_dtype
        )
        if lm_head == self.lm_head_dtype and embed == self.embed_dtype:
            return self
        return replace(self, lm_head_dtype=lm_head, embed_dtype=embed)

    def for_device(self, gpu: GPU) -> LLMQuantSpec:
        cache: str = native_encoding(self).effective_cache(gpu.supports_bf16)
        return (
            self if cache == self.effective_kv_dtype else replace(self, kv_dtype=cache)
        )

    @property
    def label(self) -> str:
        tag: str = self.key.upper()
        if self.group_size > 0 and self.policy.group_metadata_bytes:
            tag += f"(g{self.group_size})"
        if self.sparse_24:
            tag += "+2:4"
        return f"{tag}/KV-{self.effective_kv_dtype.upper()}"

    def software_dequant(self, gpu: GPU) -> bool:
        return native_encoding(self).software(gpu.resource_profile())

    def weight_bytes_per_elem(self) -> float:
        return native_encoding(self).weight_bytes(_format(self.fmt).storage_bytes)

    def head_bytes_per_elem(self) -> float:
        if self.lm_head_dtype is None:
            return self.weight_bytes_per_elem()
        return _format(self.lm_head_dtype).storage_bytes

    def embed_bytes_per_elem(self) -> float:
        if self.embed_dtype is None:
            return self.weight_bytes_per_elem()
        return _format(self.embed_dtype).storage_bytes

    def act_bytes_per_elem(self) -> float:
        return _format(self.fmt).activation_bytes

    def kv_bytes_per_elem(self) -> float:
        return _format(self.effective_kv_dtype).storage_bytes

    def tensor_core_flops(self, gpu: GPU) -> float:
        return native_encoding(self).tensor_rate(gpu.resource_profile())


def _encodings() -> Callable[[LLMQuantSpec], Encoding]:
    @lru_cache(maxsize=256)
    def prepare(spec: LLMQuantSpec) -> Encoding:
        fmt: NumericFormat = _format(spec.fmt)
        policy: QuantizationPolicy = spec.policy
        return Encoding(
            format=fmt.name,
            cache_format=spec.effective_kv_dtype,
            capability=policy.native_capability,
            weight_only=policy.weight_only,
            activation_bytes=fmt.activation_bytes,
            group_metadata_bytes=policy.group_metadata_bytes,
            sparse_metadata_bytes=policy.sparse_metadata_bytes,
            unpack_cost=policy.unpack_cost,
            sparse_capable=fmt.sparse,
            group_size=max(0, spec.group_size),
            sparse=spec.sparse_24,
            explicit_cache=spec.kv_dtype is not None,
            head_format=_format(spec.lm_head_dtype).name
            if spec.lm_head_dtype is not None
            else "",
            embed_format=_format(spec.embed_dtype).name
            if spec.embed_dtype is not None
            else "",
        )

    return prepare


def native_encoding(spec: LLMQuantSpec) -> Encoding:
    """Resolve named storage and unpack conventions once per configuration."""
    return current_config().memoize(_encodings)(spec)


def _coerce_quant_spec(quant: LLMQuantSpec | str | None) -> LLMQuantSpec:
    if quant is None:
        return LLMQuantSpec()
    return quant if isinstance(quant, LLMQuantSpec) else LLMQuantSpec(fmt=str(quant))


def _sweep(name: str, row: Mapping[str, Any]) -> tuple[LLMQuantSpec, ...]:
    if set(row) != {"formats"} or not row["formats"]:
        raise ValueError(f"sweep {name!r} requires a nonempty array of formats")
    values: tuple[LLMQuantSpec, ...] = tuple(
        LLMQuantSpec(**spec) for spec in row["formats"]
    )
    for spec in values:
        if (
            isinstance(spec.group_size, bool)
            or not isinstance(spec.group_size, int)
            or spec.group_size < 0
        ):
            raise ValueError("group_size must be a nonnegative integer")
        if not isinstance(spec.sparse_24, bool):
            raise TypeError("sparse_24 must be boolean")
        _format(spec.fmt)
        if spec.kv_dtype is not None:
            _format(spec.kv_dtype)
        if spec.lm_head_dtype is not None:
            _format(spec.lm_head_dtype)
        if spec.embed_dtype is not None:
            _format(spec.embed_dtype)
    return values


_SWEEPS: Catalog[tuple[LLMQuantSpec, ...]] = Catalog("quantization_sweeps", _sweep)


def quantization_formats(name: str | None = None) -> tuple[LLMQuantSpec, ...]:
    """Return a named sweep shared by Python, CLI and MCP."""
    return _SWEEPS[settings("fit")["sweep"] if name is None else name]


def validate_catalogs() -> None:
    for section in ("serving", "fit", "check"):
        _format(settings(section)["quant"])
    if settings("fit")["sweep"] not in _SWEEPS:
        raise ValueError(
            f"defaults.fit.sweep: unknown sweep {settings('fit')['sweep']!r}"
        )


publish_records("proofline.llm_moe", LLMQuantSpec)
