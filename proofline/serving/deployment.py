"""Translate model, catalog and hardware facts to a native deployment study.

Names, display units and launch flags are host concerns. A study receives no
framework objects or settings callbacks when comparing an offer population.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from proofline._native import deployment, inference
from proofline.config import Configuration, current_config, settings, use_config
from proofline.hardware.devices import GPU, parse_device_spec
from proofline.serving.generation import (
    ServingPolicy,
    _routing,
    architecture,
    default_device,
    serving_policy,
)
from proofline.serving.models import LLMConfig
from proofline.serving.quantization import (
    LLMQuantSpec,
    _coerce_quant_spec,
    native_encoding,
    quantization_formats,
)


@dataclass(frozen=True, slots=True)
class Offer:
    """The native offer plus the host data needed to render its identity."""

    device: str
    label: str
    fmt: str
    kv_dtype: str
    group_size: int
    request: deployment.Offer


@dataclass(frozen=True, slots=True)
class Study:
    model: str
    scenario: deployment.Scenario
    request: deployment.Study
    reserve_gib: float
    snapshot: Configuration = field(repr=False)
    cfg: LLMConfig | None = field(default=None, repr=False)

    def offer(
        self,
        gpu: GPU | str | None,
        quant: LLMQuantSpec | str | None,
        *,
        num_gpus: int = 1,
        hourly_usd: float | None = None,
    ) -> Offer:
        with use_config(self.snapshot):
            return self._offer(gpu, quant, num_gpus, hourly_usd)

    def _offer(
        self,
        gpu: GPU | str | None,
        quant: LLMQuantSpec | str | None,
        num_gpus: int,
        hourly_usd: float | None,
    ) -> Offer:
        device: GPU
        parsed: int
        if gpu is None or quant is None:
            defaults: Mapping[str, Any] = settings("fit")
            gpu = defaults["gpu"] if gpu is None else gpu
            quant = defaults["quant"] if quant is None else quant
        device, parsed = (
            parse_device_spec(gpu) if gpu is not None else (default_device(), 1)
        )
        count: int = int(num_gpus) if int(num_gpus) > 1 else parsed
        spec: LLMQuantSpec = _coerce_quant_spec(quant)
        if self.cfg is not None:
            spec = spec.for_model(self.cfg, device)
        spec = spec.for_device(device)
        request: deployment.Offer = native_encoding(spec).offer(
            device.resource_profile(),
            count,
            device.hourly_usd if hourly_usd is None else float(hourly_usd),
            self.reserve_gib,
        )
        return Offer(
            device.name,
            spec.label,
            spec.fmt,
            spec.effective_kv_dtype,
            spec.group_size,
            request,
        )

    def precisions(self, gpu: GPU, count: int, sweep: str | None) -> list[Offer]:
        with use_config(self.snapshot):
            try:
                specs: tuple[LLMQuantSpec, ...] = quantization_formats(sweep)
            except KeyError as exc:
                raise ValueError(
                    f"unknown catalogs.quantization_sweeps entry {exc}"
                ) from exc
            return [self._offer(gpu, spec, count, None) for spec in specs]


def prepare_study(
    cfg: LLMConfig,
    *,
    prompt_len: int | None,
    gen_len: int | None,
    ttft_slo_ms: float | None,
    tpot_slo_ms: float | None,
    prefix_cache_hit_rate: float | None,
    kv_pool_util: float | None = None,
    chunked_prefill: bool | None = None,
    allow_pd_disagg: bool | None = None,
    vram_reserve_gib: float | None = None,
) -> Study:
    fit: Mapping[str, Any] = settings("fit")
    policy: ServingPolicy = serving_policy()
    model: inference.Architecture = architecture(cfg)
    scenario: deployment.Scenario = deployment.Scenario(
        prompt=max(1, int(fit["prompt_len"] if prompt_len is None else prompt_len)),
        generated=max(0, int(fit["gen_len"] if gen_len is None else gen_len)),
        prefix_hit=float(
            fit["prefix_hit"]
            if prefix_cache_hit_rate is None
            else prefix_cache_hit_rate
        ),
        ttft_ms=float(fit["ttft_slo_ms"] if ttft_slo_ms is None else ttft_slo_ms),
        tpot_ms=float(fit["tpot_slo_ms"] if tpot_slo_ms is None else tpot_slo_ms),
        routing=_routing(settings("serving")["moe_mode"]),
    )
    limits: deployment.Policy = deployment.Policy(
        tp_degrees=policy.tp_degrees,
        batch_growth=policy.batch_growth,
        frontier_steps=policy.frontier_steps,
        prefix_hit_cap=policy.prefix_hit_cap,
        kv_pool_util=policy.kv_pool_util
        if kv_pool_util is None
        else float(kv_pool_util),
        min_link_gbs=policy.min_link_gbs,
        fallback_link_gbs=policy.fallback_link_gbs,
        fast_link_gbs=policy.fast_link_gbs,
        fast_collective_us=policy.fast_collective_us,
        slow_collective_us=policy.slow_collective_us,
        pd_min_speedup=policy.pd_min_speedup,
        chunked_prefill=policy.chunked_prefill
        if chunked_prefill is None
        else chunked_prefill,
        allow_pd_disagg=policy.allow_pd_disagg
        if allow_pd_disagg is None
        else allow_pd_disagg,
    )
    request: deployment.Study = deployment.Study(
        model, policy.coefficients(gated=model.ff.matrices == 3), scenario, limits
    )
    reserve: float = (
        policy.vram_reserve_gib if vram_reserve_gib is None else float(vram_reserve_gib)
    )
    return Study(cfg.name, scenario, request, reserve, current_config(), cfg)
