"""
perf-ruler -- Theoretical minimum latency floor for neural operators and models.

    score(op, gpu) = max( W / F_eff , Q / BW , S * tau )      [seconds]

Inputs are properties of the algorithm, not of any particular kernel:
  W  FLOPs counted from the operator definition
  Q  bytes that MUST move through HBM (input reads + output writes under ideal stage fusion)
  S  inherent serial stages that cannot execute concurrently

Machine constants (calibrated per GPU / accelerator / CPU):
  F / F_fp32     peak low-precision (BF16/FP16) and FP32 compute throughput [FLOP/s]
  BW             peak HBM / DRAM memory bandwidth [bytes/s]
  tau_graph      minimum dependent kernel step floor under CUDA Graph replay [s]
  tau_eager      per-op launch + Python dispatch floor under eager PyTorch [s]
  sram_bytes     aggregate on-chip L2 / shared SRAM pool [bytes]
  sm_sram_bytes  per-core / per-SM fast-memory tile capacity [bytes] for Hong-Kung I/O bounds
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import MISSING, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from proofline._compat import publish_records
from proofline._native import hardware
from proofline._native.profile import ResourceProfile, usable_vram_bytes
from proofline.config import Catalog, settings
from proofline.hardware.formats import _dtype_key as _dtype_key
from proofline.hardware.formats import dtype_bytes as dtype_bytes
from proofline.hardware.formats import peak_flops, resource_profile
from proofline.hardware.memory_tier import (
    MemoryTier,
    cpu_cache_tiers,
    default_unified_l1_smem_bytes,
)
from proofline.hardware.profiles import decode_device, format_rates


def _machine_default(key: str) -> Any:
    # Read the policy at construction rather than import. A device retained
    # after leaving use_config() keeps its physical measurements.
    return field(default_factory=lambda: settings("hardware")[key])


def _restore_state(value: GPU | Cost, state: dict[str, Any]) -> None:
    """Unpickling bypasses __init__; preserve stored facts and fill only absent factories."""
    vars(value).update(state)
    for member in fields(value):
        if member.name not in state and member.default_factory is not MISSING:
            object.__setattr__(value, member.name, member.default_factory())


@dataclass(frozen=True)
class GPU:
    name: str
    F: float
    BW: float
    t: float
    F_fp32: float | None = None
    tau_graph: float = _machine_default("tau_graph")
    tau_eager: float | None = None
    sram_bytes: float = 0.0
    sm_sram_bytes: float = field(
        default_factory=lambda: settings("hardware")["smem_per_sm_kb"] * 1024.0
    )
    F_tf32: float | None = None
    F_fp8: float | None = None
    F_int8: float | None = None
    F_fp4: float | None = None
    sparse_24_multiplier: float = _machine_default("sparse_24_multiplier")
    l2_bw_gbs: float | None = None
    arch: str = "generic"
    sm_count: int = 1
    smem_per_sm_kb: float = _machine_default("smem_per_sm_kb")
    regfile_per_sm_kb: float = _machine_default("regfile_per_sm_kb")
    tmem_per_sm_kb: float = 0.0
    cluster_max_sms: int = 1
    F_sfu: float | None = None
    tau_grid_sync_us: float = _machine_default("tau_grid_sync_us")
    tau_cluster_sync_us: float = _machine_default("tau_cluster_sync_us")
    supports_bf16: bool = _machine_default("supports_bf16")
    supports_fp8: bool = _machine_default("supports_fp8")
    supports_fp4: bool = _machine_default("supports_fp4")
    vendor: str = _machine_default("vendor")
    mxu_dim: int = 0
    vram_gb: float = _machine_default("vram_gb")
    usable_vram_gb: float | None = None
    host_bw_gbs: float = _machine_default("host_bw_gbs")
    interconnect_bw_gbs: float = 0.0
    unified_memory: bool = False
    hourly_usd: float = _machine_default("hourly_usd")
    fp16_accum_multiplier: float = 1.0
    sfu_approx_multiplier: float = _machine_default("sfu_approx_multiplier")

    # Per-format channel overrides are immutable, so acceleration caches and
    # saved optimization sessions can use the full device as a value object.
    format_rates: tuple[tuple[str, float], ...] = ()
    unified_l1_smem_per_sm_kb: float | None = None
    q_half_bytes: float = 0.0
    memory_tiers: tuple[MemoryTier, ...] | None = None

    def __post_init__(self) -> None:
        if self.format_rates != ():
            object.__setattr__(self, "format_rates", format_rates(self.format_rates))
        if self.memory_tiers is not None and not isinstance(self.memory_tiers, tuple):
            object.__setattr__(self, "memory_tiers", tuple(self.memory_tiers))

    def __setstate__(self, state: dict[str, Any]) -> None:
        _restore_state(self, state)

    def resource_profile(self) -> ResourceProfile:
        """Pin the current physical profile, independent of the deployment tariff."""
        return resource_profile(self)

    def sm_onchip_bytes(self) -> float:
        """Conservative per-SM / per-core on-chip fast storage (unified L1/SMEM + RF + TMEM)."""
        if self.unified_l1_smem_per_sm_kb is not None and self.unified_l1_smem_per_sm_kb > 0.0:
            l1_smem = float(self.unified_l1_smem_per_sm_kb) * 1024.0
        elif self.vendor == "apple":
            # Threadgroup memory + per-core L1 data cache (16 KiB conservative floor).
            l1_smem = max(float(self.smem_per_sm_kb) * 1024.0, float(self.sm_sram_bytes)) + 16.0 * 1024.0
        else:
            l1_smem = default_unified_l1_smem_bytes(
                self.arch, float(self.smem_per_sm_kb) * 1024.0, float(self.sm_sram_bytes)
            )
        return (
            l1_smem
            + max(0.0, float(self.regfile_per_sm_kb)) * 1024.0
            + max(0.0, float(self.tmem_per_sm_kb)) * 1024.0
        )

    def memory_hierarchy(
        self,
        *,
        include_host_spill: bool = True,
        usable_fraction: float = 1.0,
        unified_spill_bps: float = 7e9,
    ) -> tuple[MemoryTier, ...]:
        """Construct the ordered innermost->outermost K-tier physical memory hierarchy."""
        if self.memory_tiers is not None:
            tiers = list(self.memory_tiers)
            if not include_host_spill and tiers and tiers[-1].tier_class == "host_interconnect":
                tiers.pop()
            return tuple(tiers)

        usable_mem = self.usable_vram_bytes(0.0, float(usable_fraction))
        mem_cap = usable_mem if usable_mem > 0.0 else (self.vram_bytes() if self.vram_gb > 0.0 else math.inf)
        p_sm = max(1, int(self.sm_count))

        if self.vendor == "cpu":
            low_name = self.name.lower()
            is_epyc = "epyc" in low_name or "amd" in low_name
            is_xeon = "xeon" in low_name or "amx" in self.arch.lower()
            num_ccx = max(1, p_sm // 8) if is_epyc else 1
            l1d_kb = 48.0 if is_xeon else 32.0
            l2_kb = max(float(self.smem_per_sm_kb), 2048.0 if is_xeon else 1024.0)
            l3_total = max(0.0, float(self.sram_bytes))
            l3_per_ccx = l3_total / float(num_ccx) if l3_total > 0.0 else 0.0
            reg_kb = float(self.regfile_per_sm_kb) if self.regfile_per_sm_kb > 0.0 else 16.0
            return cpu_cache_tiers(
                cores=p_sm,
                regfile_per_core_bytes=reg_kb * 1024.0,
                l1d_per_core_bytes=l1d_kb * 1024.0,
                l1d_agg_bw_bps=float(p_sm) * 128e9,
                l2_per_core_bytes=l2_kb * 1024.0,
                l2_agg_bw_bps=float(p_sm) * 64e9,
                l3_per_ccx_bytes=l3_per_ccx,
                l3_agg_bw_bps=float(self.l2_bw_gbs or 0.0) * 1e9,
                num_ccx=num_ccx,
                dram_bytes=mem_cap,
                dram_bw_bps=float(self.BW),
                l2_inclusive=False,
                l3_inclusive=False,
                coherent_l3_bypass=True,
                dram_q_half_bytes=max(0.0, float(self.q_half_bytes)),
            )

        tiers_out: list[MemoryTier] = []
        on_chip = self.sm_onchip_bytes()
        onchip_name = (
            "core_onchip"
            if self.vendor == "apple"
            else "aicore_ub_l1"
            if self.vendor == "huawei"
            else "vmem"
            if self.vendor == "google"
            else "tpc_local"
            if self.vendor == "habana"
            else "sm_onchip"
        )
        shared_name = (
            "l2_slc"
            if self.vendor == "apple"
            else "shared_sram"
            if self.vendor in ("google", "habana")
            else "l2"
        )
        shared_lat = (
            45e-9
            if self.vendor == "apple"
            else 50e-9
            if self.vendor == "google"
            else 65e-9
            if self.vendor == "habana"
            else 70e-9
            if self.vendor == "huawei"
            else 120e-9
        )
        mem_lat = (
            160e-9
            if self.vendor == "apple"
            else 220e-9
            if self.vendor == "google"
            else 260e-9
            if self.vendor == "huawei"
            else 270e-9
            if self.vendor == "habana"
            else 300e-9
        )
        if on_chip > 0.0:
            tiers_out.append(
                MemoryTier(
                    level_name=onchip_name,
                    capacity_per_domain_bytes=on_chip,
                    bandwidth_bps=0.0,
                    num_domains=p_sm,
                    inclusive_with_inner=False,
                    peer_group_size=1.0 if self.vendor == "apple" else max(1.0, float(self.cluster_max_sms)),
                    persists_across_launches=False,
                    non_inclusive_storage=True,
                    tier_class="on_chip_local",
                    latency_s=25e-9,
                )
            )
        l2_bw = float(self.l2_bw_gbs or 0.0) * 1e9
        if self.sram_bytes > 0.0:
            tiers_out.append(
                MemoryTier(
                    level_name=shared_name,
                    capacity_per_domain_bytes=float(self.sram_bytes),
                    bandwidth_bps=l2_bw,
                    num_domains=1,
                    inclusive_with_inner=False,
                    peer_group_size=1.0,
                    persists_across_launches=True,
                    non_inclusive_storage=False,
                    tier_class="shared_cache",
                    latency_s=shared_lat,
                    sub_ports_per_domain=p_sm,
                )
            )
        tiers_out.append(
            MemoryTier(
                level_name="unified_ram" if self.vendor == "apple" else "hbm",
                capacity_per_domain_bytes=mem_cap,
                bandwidth_bps=float(self.BW),
                num_domains=1,
                inclusive_with_inner=False,
                peer_group_size=1.0,
                persists_across_launches=True,
                non_inclusive_storage=False,
                tier_class="main_memory",
                latency_s=mem_lat,
                q_half_bytes=max(0.0, float(self.q_half_bytes)),
            )
        )
        host_bw = float(self.host_bw_gbs) * 1e9 if self.host_bw_gbs > 0.0 else 0.0
        if self.unified_memory and host_bw > 0.0:
            host_bw = min(host_bw, float(unified_spill_bps))
        if include_host_spill and host_bw > 0.0:
            tiers_out.append(
                MemoryTier(
                    level_name="nvme_swap" if self.vendor == "apple" else "host",
                    capacity_per_domain_bytes=math.inf,
                    bandwidth_bps=host_bw,
                    num_domains=1,
                    inclusive_with_inner=False,
                    peer_group_size=1.0,
                    persists_across_launches=True,
                    non_inclusive_storage=False,
                    tier_class="host_interconnect",
                    latency_s=1.5e-6,
                )
            )
        return tuple(tiers_out)

    def vram_bytes(self) -> float:
        """Total device (or unified) memory capacity in bytes (`vram_gb` is binary GiB)."""
        return float(self.vram_gb) * float(1024**3)

    def usable_vram_bytes(self, reserve_gib: float = 0.0, frac_cap: float = 1.0) -> float:
        """Allocatable memory in bytes after OS/wired-memory cap (`usable_vram_gb`) and `reserve_gib`."""
        return usable_vram_bytes(self.vram_gb, self.usable_vram_gb, float(reserve_gib), float(frac_cap))

    @property
    def l2_bytes(self) -> float:
        return float(self.sram_bytes)

    @property
    def max_smem_per_cta_kb(self) -> float:
        """Maximum opt-in shared memory per single thread block / CTA in KiB."""
        from proofline.hardware.arch_specs import device_smem_limit_kb

        return device_smem_limit_kb(self)

    def sfu_flops(self) -> float:
        """Special-function peak, falling back to the ISA's share of FP32 throughput."""
        if self.F_sfu is not None:
            return float(self.F_sfu)
        from proofline.hardware.arch_specs import native_architecture

        return resource_profile(self).sfu_flops(native_architecture(self).sfu_fp32_ratio)

    def peak_flops(self, dtype: Any = None, sparse_24: bool = False) -> float:
        """Resolve the current numeric format and the device's available issue rates."""
        return peak_flops(self, dtype, sparse_24)

    @property
    def eager_tau(self) -> float:
        return self.tau_eager if self.tau_eager is not None else self.t

    def __str__(self) -> str:
        sram_mb = self.sram_bytes / 1e6 if self.sram_bytes > 0 else 0.0
        return (
            "%s: %.1f TF(bf16) / %.1f TF(fp32), %.0f GB/s, L2 %.0f MB, %.2f us graph / %.2f us eager"
            % (
                self.name,
                self.F / 1e12,
                self.peak_flops("fp32") / 1e12,
                self.BW / 1e9,
                sram_mb,
                self.tau_graph * 1e6,
                self.eager_tau * 1e6,
            )
        )


DeviceSpec = GPU


def custom_device(
    name: str,
    peak_flops_bf16: float,
    peak_flops_fp32: float | None = None,
    bandwidth_bps: float | None = None,
    tau_graph: float | None = None,
    tau_eager: float | None = None,
    sram_mb: float | None = None,
    sm_sram_kb: float | None = None,
) -> GPU:
    """Create any GPU, CPU, TPU, NPU, or custom ASIC specification."""
    defaults = settings("custom_device")
    dispatch: float = float(defaults["tau_eager"] if tau_eager is None else tau_eager)
    shared: float = float(
        settings("hardware")["smem_per_sm_kb"] if sm_sram_kb is None else sm_sram_kb
    )
    device: GPU = GPU(
        name=name,
        F=float(peak_flops_bf16),
        BW=float(defaults["bandwidth_bps"] if bandwidth_bps is None else bandwidth_bps),
        t=dispatch,
        F_fp32=float(peak_flops_fp32) if peak_flops_fp32 is not None else None,
        tau_graph=float(defaults["tau_graph"] if tau_graph is None else tau_graph),
        tau_eager=dispatch,
        sram_bytes=float(defaults["sram_mb"] if sram_mb is None else sram_mb) * 1e6,
        sm_sram_bytes=shared * 1024.0,
        smem_per_sm_kb=shared,
    )
    # Preserve the helper's populated F_fp32 field using the same fallback
    # as a device loaded from the catalog.
    return replace(device, F_fp32=device.peak_flops("fp32")) if peak_flops_fp32 is None else device


GPU_PRESETS: Catalog[GPU] = Catalog("devices", decode_device)


def validate_catalogs() -> None:
    from proofline.config.validation import validate_device_reference

    name: str = settings("analysis")["gpu"]
    try:
        validate_device_reference(name)
    except (OSError, KeyError, ValueError) as exc:
        raise ValueError(f"defaults.analysis.gpu ({name!r}): {exc}") from exc


def _device_reference(spec: str | GPU) -> tuple[GPU | Path, int]:
    if isinstance(spec, GPU):
        return spec, 1
    raw: str = str(spec).strip()
    count: int = 1

    m: re.Match[str] | None = re.match(r"^(\d+)\s*[xX*]\s*(.+)$", raw)
    if m:
        count = max(1, int(m.group(1)))
        raw = m.group(2).strip()
    key: str = raw.lower().replace("-", "_")
    if raw in GPU_PRESETS:
        return GPU_PRESETS[raw], count
    if key in GPU_PRESETS:
        return GPU_PRESETS[key], count
    cand: str = raw
    if not os.path.isfile(cand) and os.path.basename(cand) == cand:
        from importlib.resources import files

        leaf: str = cand if cand.endswith(".json") else f"{cand}.json"
        bundled = files("proofline") / "profiles" / leaf
        if bundled.is_file():
            cand = str(bundled)
    if cand.endswith(".json") or os.path.isfile(cand):
        return Path(cand), count
    raise KeyError(
        f"unknown GPU/profile {spec!r}; use one of {sorted(GPU_PRESETS)} or a calibrated .json path (optional Nx prefix like 4xh100)"
    )


@dataclass(frozen=True, slots=True)
class DeviceSelection:
    """A pinned host target. One profile read supplies both rates and identity."""

    gpu: GPU
    count: int
    selector: str
    profile_sha256: str | None = None

    @classmethod
    def resolve(cls, spec: str | GPU | DeviceSelection) -> DeviceSelection:
        if isinstance(spec, cls):
            return spec
        reference: GPU | Path
        count: int
        reference, count = _device_reference(spec)
        selector: str = spec.name if isinstance(spec, GPU) else str(spec)
        if isinstance(reference, GPU):
            return cls(reference, count, selector)
        from hashlib import sha256

        from proofline.hardware.calibrate import decode_profile_bytes

        contents: bytes = reference.read_bytes()
        gpu: GPU = decode_profile_bytes(contents, reference)[0]
        return cls(gpu, count, selector, sha256(contents).hexdigest())

    @property
    def label(self) -> str:
        return Path(self.selector).name if self.profile_sha256 else self.selector


def parse_device_spec(spec: str | GPU | DeviceSelection) -> tuple[GPU, int]:
    """Parse a preset, a calibrated profile, an optional fleet count or an existing target."""
    if isinstance(spec, DeviceSelection):
        return spec.gpu, spec.count
    reference: GPU | Path
    count: int
    reference, count = _device_reference(spec)
    if isinstance(reference, GPU):
        return reference, count
    from proofline.hardware.calibrate import load_profile

    return load_profile(reference)[0], count


@dataclass(frozen=True)
class Cost:
    name: str
    W: float
    Q: float
    S: int
    dtype: str = field(default_factory=lambda: settings("analysis")["dtype"])

    def __setstate__(self, state: dict[str, Any]) -> None:
        _restore_state(self, state)


def score(c: Cost, g: GPU, use_graph_tau: bool = False) -> float:
    """Single-number hardware floor in seconds. Smaller = theoretically faster."""
    return hardware.score(
        c.W, c.Q, c.S, g.peak_flops(c.dtype), g.BW, g.tau_graph if use_graph_tau else g.t
    )


def bound_by(c: Cost, g: GPU, use_graph_tau: bool = False) -> str:
    """Return dominant bottleneck: 'compute' | 'memory' | 'serial'."""
    return hardware.bound_by(
        c.W, c.Q, c.S, g.peak_flops(c.dtype), g.BW, g.tau_graph if use_graph_tau else g.t
    )


def rank(
    cands: dict[str, Cost], g: GPU, use_graph_tau: bool = False
) -> list[tuple[str, float, str, float]]:
    """Score each distinct execution format once, then rank the whole candidate batch."""
    rates: dict[str, float] = {
        dtype: g.peak_flops(dtype) for dtype in {c.dtype for c in cands.values()}
    }
    names: list[str] = list(cands)
    rows: list[tuple[float, float, float, float]] = [
        (c.W, c.Q, c.S, rates[c.dtype]) for c in cands.values()
    ]
    ranked: list[tuple[int, float, str, float]] = hardware.rank(
        rows, g.BW, g.tau_graph if use_graph_tau else g.t
    )
    return [(names[i], seconds, binding, relative) for i, seconds, binding, relative in ranked]


# Legacy constructors share the same formula catalog as dag_from_op. These
# compact Cost values represent a whole operator, not a sum of per-node waits.
def _cost(recipe: str, label: str, element_bytes: int, **parameters: float) -> Cost:
    from proofline.graph.analytical import operator_variables

    model: dict[str, float] = operator_variables(recipe, element_bytes=element_bytes, **parameters)
    dtype: str = "fp32" if element_bytes == 4 else "bf16"
    return Cost(label, model["work"], model["traffic"], int(model.get("steps", 1)), dtype)


def attention(
    N: int, D: int, H: int = 1, B: int = 1, causal: bool = True, dtype_bytes: int = 2
) -> Cost:
    return _cost("sdpa", "attention", dtype_bytes, N=N, D=D, H=H, B=B, causal=causal)


def linear_attention(
    N: int, D: int, H: int = 1, B: int = 1, chunk: int = 512, dtype_bytes: int = 2
) -> Cost:
    return _cost(
        "linear_attention", "linear_attention", dtype_bytes, N=N, D=D, H=H, B=B, chunk=chunk
    )


def depthwise_conv(C: int, N: int, k: int = 3, B: int = 1, dtype_bytes: int = 2) -> Cost:
    return _cost("dwconv", "dwconv", dtype_bytes, C=C, N=N, k=k, B=B)


def local_propagation(C: int, N: int, K: int, B: int = 1, dtype_bytes: int = 2) -> Cost:
    return _cost("local_prop", "local_prop", dtype_bytes, C=C, N=N, K=K, B=B)


def nsi_complex(
    C: int,
    N: int,
    K: int = 5,
    fused_steps: int = 1,
    dtype_bytes: int = 2,
    halo_factor: float = 1.0,
    B: int = 1,
) -> Cost:
    """Complex 2x2 paired 9-neighbor propagation with state and coefficient traffic."""
    return _cost(
        "nsi_total",
        f"nsi_K{K}_fuse{fused_steps}",
        dtype_bytes,
        C=C,
        N=N,
        K=K,
        B=B,
        fused_steps=fused_steps,
        halo_factor=halo_factor,
    )


def _coarse_grid_size(
    H: int, W: int, short_side: int = 8, max_long_side: int = 16, min_enable_side: int = 16
) -> tuple[int, int]:
    if min(H, W) <= min_enable_side:
        return (0, 0)
    if H <= W:
        hc = short_side
        wc = max(short_side, int(round(short_side * (W / float(H)))))
        if max_long_side is not None:
            wc = min(wc, max_long_side)
    else:
        wc = short_side
        hc = max(short_side, int(round(short_side * (H / float(W)))))
        if max_long_side is not None:
            hc = min(hc, max_long_side)
    return hc, wc


def mg_nsi_scheme_a(
    C: int,
    H: int,
    W: int,
    K: int = 5,
    short_side: int = 8,
    max_long_side: int = 16,
    fused_steps: int = 1,
    dtype_bytes: int = 2,
    halo_factor: float = 1.0,
    B: int = 1,
) -> Cost:
    """Unidirectional Gauss-Seidel MG-NSI (coarse summary grid + fine SRAM rollout)."""
    hc: int
    wc: int
    hc, wc = _coarse_grid_size(H, W, short_side=short_side, max_long_side=max_long_side)
    return _cost(
        "mg_nsi_total",
        f"mg_nsi_K{K}_fuse{fused_steps}",
        dtype_bytes,
        C=C,
        N=H * W,
        K=K,
        B=B,
        fused_steps=fused_steps,
        halo_factor=halo_factor,
        coarse_size=hc * wc,
        coarse_side=max(hc, wc),
    )


def mamba3_mimo(
    N: int,
    C: int,
    d_state: int = 64,
    rank: int = 4,
    chunk: int = 256,
    dtype_bytes: int = 2,
    B: int = 1,
) -> Cost:
    """Mamba-3 MIMO rank-R state-space cost."""
    return _cost(
        "mamba3_mimo",
        f"mamba3_mimo_r{rank}",
        dtype_bytes,
        N=N,
        C=C,
        d_state=d_state,
        rank=rank,
        chunk=chunk,
        B=B,
    )


def mlp(C: int, N: int, ratio: int = 4, B: int = 1, dtype_bytes: int = 2) -> Cost:
    return _cost("mlp", "mlp", dtype_bytes, N=N, C=C, ratio=ratio, B=B)


def window_attention(
    N: int, D: int, win: int, H: int = 1, B: int = 1, dtype_bytes: int = 2
) -> Cost:
    return _cost("window_attn", "window_attn", dtype_bytes, N=N, D=D, win=win, H=H, B=B)


def recurrent_wm_cost(
    d_model: int = 160,
    n_heads: int = 4,
    d_ff: int = 320,
    k_m: int = 16,
    k_e: int = 8,
    ctx_len: int = 6,
    T: int = 8,
    horizon: int = 4,
    B: int = 1,
    dtype_bytes: int = 4,
) -> Cost:
    """Analytical forward floor matching loop_agi.reference.RecurrentWorldModel."""
    del n_heads
    return _cost(
        "recurrent_wm",
        f"recurrent_wm_T{T}_H{horizon}",
        dtype_bytes,
        d_model=d_model,
        d_ff=d_ff,
        k_m=k_m,
        k_e=k_e,
        ctx_len=ctx_len,
        T=T,
        horizon=horizon,
        B=B,
    )


# ------------------------------------------------------------------ cli
def table(cands: dict[str, Cost], gpu: GPU, title: str = "", use_graph_tau: bool = False) -> None:
    if title:
        print(title)
    print(gpu)
    print()
    print("%-22s %14s %10s %10s" % ("candidate", "theoretical floor", "binding", "vs best"))
    print("-" * 62)
    for name, s, b, rel in rank(cands, gpu, use_graph_tau=use_graph_tau):
        unit = "ms" if s >= 1e-3 else "us"
        val = s * 1e3 if s >= 1e-3 else s * 1e6
        print("%-22s %11.1f %2s %10s %9.2fx" % (name, val, unit, b, rel))


# ------------------------------------------------------------------ regime law
def crit_work(g: GPU, dtype: Any = None, use_graph_tau: bool = False) -> float:
    tau = g.tau_graph if use_graph_tau else g.t
    return tau * g.peak_flops(dtype)


def crit_traffic(g: GPU, use_graph_tau: bool = False) -> float:
    tau = g.tau_graph if use_graph_tau else g.t
    return tau * g.BW


def accelerability(c: Cost, g: GPU, use_graph_tau: bool = False) -> float:
    f_eff = g.peak_flops(getattr(c, "dtype", None))
    tau = g.tau_graph if use_graph_tau else g.t
    return max(c.W / f_eff, c.Q / g.BW) / max(c.S * tau, 1e-18)


def regime_report(cands: dict[str, Cost], g: GPU, use_graph_tau: bool = False) -> None:
    cw = crit_work(g, use_graph_tau=use_graph_tau)
    cq = crit_traffic(g, use_graph_tau=use_graph_tau)
    print("machine thresholds (bf16):  W_crit = %.2e FLOPs   Q_crit = %.2e bytes" % (cw, cq))
    print()
    print("%-22s %14s %12s %10s %14s" % ("operator", "W/W_crit", "Q/Q_crit", "A", "regime"))
    print("-" * 78)
    for n, c in cands.items():
        f_eff = g.peak_flops(getattr(c, "dtype", None))
        tau = g.tau_graph if use_graph_tau else g.t
        cw_c = tau * f_eff
        A = accelerability(c, g, use_graph_tau=use_graph_tau)
        reg = bound_by(c, g, use_graph_tau=use_graph_tau)
        print("%-22s %14.3e %12.3e %10.4f %14s" % (n, c.W / cw_c, c.Q / cq, A, reg))


def attention_critical_N(D: int, H: int, g: GPU, dtype: Any = None) -> float:
    """N above which global attention becomes compute-bound instead of serial-bound."""
    return math.sqrt(crit_work(g, dtype=dtype) / (2 * D * H))


def local_prop_critical_CN(g: GPU, k_taps: int = 9, dtype: Any = None) -> float:
    """C*N above which K-step local propagation becomes compute-bound."""
    return crit_work(g, dtype=dtype) / k_taps


publish_records("proofline.devices", GPU, Cost)
