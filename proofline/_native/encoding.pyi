from collections.abc import Sequence

from . import deployment, inference, profile

class Encoding:
    def __init__(
        self,
        format: str,
        cache_format: str,
        capability: str,
        weight_only: bool,
        activation_bytes: float,
        group_metadata_bytes: float,
        sparse_metadata_bytes: float,
        unpack_cost: float,
        sparse_capable: bool,
        group_size: int,
        sparse: bool,
        explicit_cache: bool,
        head_format: str,
        embed_format: str = "",
    ) -> None: ...
    def weight_bytes(self, dense_bytes: float) -> float: ...
    def effective_cache(self, bf16: bool) -> str: ...
    def software(self, profile: profile.ResourceProfile) -> bool: ...
    def tensor_rate(self, profile: profile.ResourceProfile) -> float: ...
    def offer(
        self,
        profile: profile.ResourceProfile,
        devices: int,
        hourly_usd: float,
        reserve_gib: float,
    ) -> deployment.Offer: ...

class Generation:
    @property
    def estimate(self) -> inference.Estimate: ...
    @property
    def fits_vram(self) -> bool: ...
    @property
    def decode_speedup(self) -> float: ...
    @property
    def end_to_end_speedup(self) -> float: ...

def compare(
    model: inference.Architecture,
    costs: inference.Coefficients,
    request: inference.Request,
    batch: int,
    offers: Sequence[deployment.Offer],
    baseline: int,
) -> list[Generation]: ...
