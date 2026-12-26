"""Phase-local measurements shared by the community compiler comparisons."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch._dynamo.utils import counters as _dynamo_counters

Counts = dict[str, int]


@contextmanager
def gpu_phase(*, timing: bool) -> Iterator[None]:
    """Share preparation; reserve the device for a complete paired clock.

    A compile can be hundreds of seconds longer than a profile. Let every
    member of the finite worker set join the preparation wave even if a
    different member has already requested its clock. A separate FIFO gate
    would strand all those workers behind the longest compile. Each worker
    eventually yields its shared lease before requesting exclusive access.
    """
    import fcntl

    folder: Path = Path(__file__).resolve().parents[2] / ".temp" / "compare-device"
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "phase").open("a") as phase:
        fcntl.flock(phase, fcntl.LOCK_EX if timing else fcntl.LOCK_SH)
        try:
            yield
        finally:
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()


def counters() -> Counts:
    """Snapshot cumulative counters without clearing other compiler clients' state."""
    return {
        f"{group}:{key}": int(value)
        for group in (
            "frames",
            "stats",
            "inductor",
            "aot_autograd",
            "graph_break",
            "unimplemented",
        )
        for key, value in _dynamo_counters[group].items()
        if isinstance(value, int)
    }


def delta(before: Counts) -> Counts:
    """Report changed counters since the start of one uninterrupted phase."""
    return {
        key: value - before.get(key, 0)
        for key, value in counters().items()
        if value != before.get(key, 0)
    }


def balanced_orders(routes: list[str], blocks: int, seed: int) -> list[list[str]]:
    """Place every treatment at each position once within each random block."""
    labels: list[str] = routes.copy()
    rng: np.random.Generator = np.random.default_rng(seed)
    rows: list[list[str]] = []
    for _ in range(blocks):
        rng.shuffle(labels)
        rows.extend(labels[i:] + labels[:i] for i in range(len(labels)))
    return rows


def ratio(
    reference: list[float], candidate: list[float], draws: np.ndarray
) -> dict[str, Any]:
    """Compare paired times, resampling whole balanced execution orders."""
    values: np.ndarray = np.asarray(reference) / np.asarray(candidate)
    blocks: int = draws.shape[1]
    samples: np.ndarray = values.reshape(blocks, -1)[draws].reshape(len(draws), -1)
    return {
        "median": float(np.median(values)),
        "wins": int((values > 1).sum()),
        "ci95": np.quantile(np.median(samples, axis=1), [0.025, 0.975]).tolist(),
    }
