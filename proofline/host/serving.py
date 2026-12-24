"""Serving plan composition shared by the fit CLI and RPC wire formats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from proofline._compat import preserve_record_paths
from proofline.config import effective_settings
from proofline.host.analysis import Report, _parse_gpu_spec
from proofline.host.targets import resolve_target

if TYPE_CHECKING:
    from proofline.hardware.devices import GPU, DeviceSelection
    from proofline.serving.models import LLMConfig


@dataclass(frozen=True, slots=True)
class FitRequest:
    target: str
    gpu: str | DeviceSelection
    prompt_len: int
    gen_len: int
    quant: str
    ttft_slo_ms: float
    tpot_slo_ms: float
    prefix_cache_hit_rate: float
    compare_gpus: list[str] | None
    sweep: str | None = None
    online: bool = False
    host_ram_gb: float | None = None
    host_bw_gbs: float | None = None
    kv_dtype: str | None = None
    lm_head_dtype: str | None = None
    embed_dtype: str | None = None


@dataclass(frozen=True, slots=True)
class ServingPlan:
    gpu: GPU
    count: int
    slo: Report
    sweep: list[Report]
    scope: str
    offload: Report | None
    launch: Report
    economics: list[Report] | None

    def cli_payload(self) -> Report:
        result: Report = {
            **self.slo,
            "sweep": self.sweep,
            "sweep_scope": self.scope,
            "sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics"] = self.economics
        return result

    def mcp_payload(self) -> Report:
        result: Report = {
            "slo": self.slo,
            "quant_sweep": self.sweep,
            "quant_sweep_scope": self.scope,
            "quant_sweep_num_gpus": self.count,
            "moe_offload": self.offload,
            "launch_configs": self.launch,
        }
        if self.economics is not None:
            result["economics_comparison"] = self.economics
        return result


def fit(request: FitRequest) -> ServingPlan:
    from proofline._native import deployment, launch_plan
    from proofline.presentation.launch import render_launch
    from proofline.serving.deployment import Offer, Study, prepare_study
    from proofline.serving.economics import report, sweep_report
    from proofline.serving.launch import plan_launch
    from proofline.serving.models import resolve_llm_config
    from proofline.serving.quantization import LLMQuantSpec

    target: str = resolve_target(request.target, None).spec
    cfg: LLMConfig = resolve_llm_config(target, allow_hub=request.online)
    gpu: GPU
    count: int
    gpu, count = _parse_gpu_spec(request.gpu)
    policy: Report = effective_settings("fit")
    compare: list[str] | tuple[str, ...] = (
        (policy["compare_gpus"] or ())
        if request.compare_gpus is None
        else request.compare_gpus
    )
    study: Study = prepare_study(
        cfg,
        prompt_len=request.prompt_len,
        gen_len=request.gen_len,
        ttft_slo_ms=request.ttft_slo_ms,
        tpot_slo_ms=request.tpot_slo_ms,
        prefix_cache_hit_rate=request.prefix_cache_hit_rate,
    )
    primary_quant: LLMQuantSpec = LLMQuantSpec(
        fmt=request.quant,
        kv_dtype=request.kv_dtype,
        lm_head_dtype=request.lm_head_dtype,
        embed_dtype=request.embed_dtype,
    )
    primary: Offer = study.offer(gpu, primary_quant, num_gpus=count)
    formats: list[Offer] = study.precisions(gpu, count, request.sweep)
    offers: list[Offer] = [study.offer(device, primary_quant) for device in compare]
    result: deployment.Recommendation = study.request.fit(
        primary.request,
        [offer.request for offer in formats],
        [offer.request for offer in offers],
    )
    launch_spec: launch_plan.LaunchPlan
    offload: Report | None
    launch_spec, offload = plan_launch(
        cfg,
        gpu,
        count,
        request.quant,
        request.prompt_len,
        request.gen_len,
        launch_plan.launch_sizing(result),
        host_ram_gb=policy["host_ram_gb"]
        if request.host_ram_gb is None
        else request.host_ram_gb,
        host_bw_gbs=policy["host_bw_gbs"]
        if request.host_bw_gbs is None
        else request.host_bw_gbs,
    )
    slo: Report = report(study, primary, result.primary)
    sweep: list[Report]
    scope: str
    sweep, scope = sweep_report(study, formats, result.sweep, count)
    launch: Report = render_launch(
        cfg,
        gpu,
        count,
        request.quant,
        request.gen_len,
        launch_spec,
        slo,
        offload,
        target,
    )
    economics: list[Report] | None = (
        [report(study, offers[row.offer], row.outcome) for row in result.economics]
        if offers
        else None
    )
    return ServingPlan(gpu, count, slo, sweep, scope, offload, launch, economics)


def _fit_quantization_sweep(
    cfg: LLMConfig,
    gpu: GPU,
    *,
    num_gpus: int,
    prompt_len: int,
    gen_len: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    prefix_cache_hit_rate: float,
    sweep: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run SLO-aware quantization sweep at the exact hardware scale (1 GPU vs multi-GPU cluster)."""
    from proofline._native import deployment
    from proofline.serving.deployment import Offer, Study, prepare_study
    from proofline.serving.economics import sweep_report

    count: int = max(1, int(num_gpus))
    study: Study = prepare_study(
        cfg,
        prompt_len=prompt_len,
        gen_len=gen_len,
        ttft_slo_ms=ttft_slo_ms,
        tpot_slo_ms=tpot_slo_ms,
        prefix_cache_hit_rate=prefix_cache_hit_rate,
    )
    offers: list[Offer] = study.precisions(gpu, count, sweep)
    # Historical direct callers request only the sweep, without a primary offer.
    results: list[deployment.Outcome] = study.request.sweep(
        [offer.request for offer in offers]
    )
    report: tuple[list[Report], str] = sweep_report(study, offers, results, count)
    return report


preserve_record_paths("proofline.commands.fitting", FitRequest, ServingPlan)
