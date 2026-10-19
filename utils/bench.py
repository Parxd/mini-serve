"""General CUDA timing harness.

Measures on-device latency of an arbitrary callable using CUDA events, which
time actual GPU work rather than host-side Python overhead. The harness is
kernel-agnostic: it takes any zero-argument callable (wrap your launch in a
lambda) and reports latency statistics.
"""

import statistics
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot take a percentile of an empty sequence")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = pct / 100.0 * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass
class BenchResult:
    """Latency statistics (all in milliseconds) from a benchmarking run."""

    name: str
    warmup: int
    iters: int
    times_ms: list[float] = field(repr=False)

    @property
    def mean_ms(self) -> float:
        return statistics.fmean(self.times_ms)

    @property
    def median_ms(self) -> float:
        return statistics.median(self.times_ms)

    @property
    def std_ms(self) -> float:
        return statistics.stdev(self.times_ms) if len(self.times_ms) > 1 else 0.0

    @property
    def min_ms(self) -> float:
        return min(self.times_ms)

    @property
    def max_ms(self) -> float:
        return max(self.times_ms)

    def percentile_ms(self, pct: float) -> float:
        return _percentile(sorted(self.times_ms), pct)

    def __str__(self) -> str:
        return (
            f"{self.name}: "
            f"mean {self.mean_ms:.4f} ms | "
            f"median {self.median_ms:.4f} ms | "
            f"min {self.min_ms:.4f} ms | "
            f"max {self.max_ms:.4f} ms | "
            f"std {self.std_ms:.4f} ms | "
            f"p90 {self.percentile_ms(90):.4f} ms | "
            f"p99 {self.percentile_ms(99):.4f} ms "
            f"({self.iters} iters, {self.warmup} warmup)"
        )


def benchmark(
    fn: Callable[[], object],
    *,
    warmup: int = 25,
    iters: int = 100,
    name: Optional[str] = None,
) -> BenchResult:
    """Time ``fn`` on the GPU and return per-iteration latency statistics.

    Args:
        fn: Zero-argument callable that launches the work to be timed. Any
            return value is ignored.
        warmup: Untimed iterations run first to amortize one-time costs
            (autotuning, caches, clocks spinning up).
        iters: Number of timed iterations; each is measured independently so
            that spread (std / percentiles) is meaningful.
        name: Label for the result. Defaults to ``fn.__name__`` when available.

    Returns:
        A :class:`BenchResult` holding every per-iteration time in milliseconds.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("benchmark() requires a CUDA device")
    if iters < 1:
        raise ValueError("iters must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    if name is None:
        name = getattr(fn, "__name__", None) or repr(fn)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(starts, ends)]
    return BenchResult(name=name, warmup=warmup, iters=iters, times_ms=times_ms)
