"""Core TTFT/TPOT latency percentile computation and multi-tier SLO burn evaluation."""
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence


class AlertSeverity(str, Enum):
    NONE = "none"
    WARNING = "warning"
    PAGE = "page"


@dataclass(frozen=True)
class LatencySample:
    """Recorded streaming inference latency metrics for a single request."""

    request_id: str
    model: str
    ttft_ms: float
    total_latency_ms: float
    output_tokens: int
    tpot_ms: float
    timestamp_s: float = 0.0
    error: bool = False


@dataclass(frozen=True)
class SloTarget:
    """Multi-tier latency SLO targets and SRE error-budget burn thresholds."""

    ttft_p95_ms: float = 400.0
    ttft_p99_ms: float = 800.0
    tpot_p95_ms: float = 35.0
    tpot_p99_ms: float = 65.0
    error_budget_rate: float = 0.05
    fast_burn_multiplier: float = 14.4
    slow_burn_multiplier: float = 3.0

    def __post_init__(self) -> None:
        if self.ttft_p95_ms <= 0 or self.ttft_p99_ms <= 0 or self.tpot_p95_ms <= 0 or self.tpot_p99_ms <= 0:
            raise ValueError("SLO latency thresholds must be positive")
        if not (0.0 < self.error_budget_rate < 1.0):
            raise ValueError("error_budget_rate must be in (0.0, 1.0)")


@dataclass(frozen=True)
class PercentileSummary:
    """Exact distribution summary over a latency metric."""

    count: int
    min_ms: float
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


@dataclass(frozen=True)
class BurnAlert:
    """Single SLO breach or error-budget burn alert."""

    metric: str
    severity: AlertSeverity
    observed_bad_rate: float
    burn_rate: float
    threshold_ms: float
    message: str


@dataclass(frozen=True)
class SloReport:
    """Aggregated TTFT/TPOT percentile and SLO burn report."""

    model: str
    sample_count: int
    good_samples: int
    slo_attainment: float
    ttft: PercentileSummary
    tpot: PercentileSummary
    throughput_tok_per_sec: float
    status: AlertSeverity
    alerts: List[BurnAlert] = field(default_factory=list)


def compute_percentile(sorted_values: Sequence[float], q: float) -> float:
    """Computes exact q-th percentile in [0, 100] via linear interpolation."""
    if not sorted_values:
        return 0.0
    if not (0.0 <= q <= 100.0):
        raise ValueError("q must be in [0, 100]")
    n = len(sorted_values)
    if n == 1:
        return round(float(sorted_values[0]), 3)
    pos = (q / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(float(sorted_values[lo]), 3)
    frac = pos - lo
    val = sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])
    return round(val, 3)


def summarize_distribution(values: Sequence[float]) -> PercentileSummary:
    if not values:
        return PercentileSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    s = sorted(float(v) for v in values)
    return PercentileSummary(
        count=len(s),
        min_ms=round(s[0], 3),
        mean_ms=round(sum(s) / len(s), 3),
        p50_ms=compute_percentile(s, 50.0),
        p95_ms=compute_percentile(s, 95.0),
        p99_ms=compute_percentile(s, 99.0),
        max_ms=round(s[-1], 3),
    )


class LatencySloTracker:
    """Collects streaming LLM latency samples and evaluates TTFT/TPOT SLO compliance."""

    def __init__(self, target: Optional[SloTarget] = None) -> None:
        self.target = target or SloTarget()
        self._samples: List[LatencySample] = []

    def record(
        self,
        request_id: str,
        model: str,
        ttft_ms: float,
        total_latency_ms: float,
        output_tokens: int,
        tpot_ms: Optional[float] = None,
        timestamp_s: float = 0.0,
        error: bool = False,
    ) -> LatencySample:
        """Records a streaming LLM request latency sample."""
        if not request_id.strip() or not model.strip():
            raise ValueError("request_id and model must be non-empty")
        if ttft_ms < 0 or total_latency_ms < 0 or output_tokens < 0:
            raise ValueError("Latencies and output_tokens must be non-negative")
        if total_latency_ms < ttft_ms:
            raise ValueError("total_latency_ms cannot be less than ttft_ms")

        if tpot_ms is not None:
            if tpot_ms < 0:
                raise ValueError("tpot_ms must be non-negative")
            calc_tpot = float(tpot_ms)
        elif output_tokens > 1:
            calc_tpot = (total_latency_ms - ttft_ms) / float(output_tokens - 1)
        else:
            calc_tpot = 0.0

        sample = LatencySample(
            request_id=request_id,
            model=model,
            ttft_ms=float(ttft_ms),
            total_latency_ms=float(total_latency_ms),
            output_tokens=int(output_tokens),
            tpot_ms=round(calc_tpot, 4),
            timestamp_s=float(timestamp_s),
            error=bool(error),
        )
        self._samples.append(sample)
        return sample

    def _filter_samples(
        self,
        model: Optional[str] = None,
        window_seconds: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> List[LatencySample]:
        items = self._samples
        if model is not None:
            items = [s for s in items if s.model == model]
        if window_seconds is not None and items:
            if window_seconds <= 0:
                raise ValueError("window_seconds must be positive")
            ref_t = now_s if now_s is not None else max(s.timestamp_s for s in items)
            cutoff = ref_t - window_seconds
            items = [s for s in items if s.timestamp_s >= cutoff]
        return items

    def evaluate(
        self,
        model: Optional[str] = None,
        window_seconds: Optional[float] = None,
        now_s: Optional[float] = None,
    ) -> SloReport:
        """Computes exact TTFT/TPOT percentiles and multi-tier SLO burn alerts."""
        samples = self._filter_samples(model=model, window_seconds=window_seconds, now_s=now_s)
        label = model or "all-models"
        if not samples:
            empty = summarize_distribution([])
            return SloReport(label, 0, 0, 1.0, empty, empty, 0.0, AlertSeverity.NONE, [])

        ttft_vals = [s.ttft_ms for s in samples]
        tpot_vals = [s.tpot_ms for s in samples if s.output_tokens > 1 or s.tpot_ms > 0]
        ttft_sum = summarize_distribution(ttft_vals)
        tpot_sum = summarize_distribution(tpot_vals)

        good_count = 0
        for s in samples:
            tpot_ok = (s.output_tokens <= 1 and s.tpot_ms == 0.0) or (s.tpot_ms <= self.target.tpot_p95_ms)
            if not s.error and s.ttft_ms <= self.target.ttft_p95_ms and tpot_ok:
                good_count += 1

        total = len(samples)
        attainment = round(good_count / float(total), 4)
        bad_rate = (total - good_count) / float(total)
        burn_rate = round(bad_rate / self.target.error_budget_rate, 3)

        total_tokens = sum(s.output_tokens for s in samples)
        total_decode_ms = sum(max(0.0, s.total_latency_ms - s.ttft_ms) for s in samples)
        tok_per_sec = round((total_tokens / (total_decode_ms / 1000.0)) if total_decode_ms > 0 else 0.0, 2)

        alerts: List[BurnAlert] = []
        if burn_rate >= self.target.fast_burn_multiplier:
            alerts.append(
                BurnAlert(
                    metric="combined_slo_burn",
                    severity=AlertSeverity.PAGE,
                    observed_bad_rate=round(bad_rate, 4),
                    burn_rate=burn_rate,
                    threshold_ms=self.target.ttft_p95_ms,
                    message=f"Fast SLO error-budget burn ({burn_rate}x >= {self.target.fast_burn_multiplier}x)",
                )
            )
        elif burn_rate >= self.target.slow_burn_multiplier:
            alerts.append(
                BurnAlert(
                    metric="combined_slo_burn",
                    severity=AlertSeverity.WARNING,
                    observed_bad_rate=round(bad_rate, 4),
                    burn_rate=burn_rate,
                    threshold_ms=self.target.ttft_p95_ms,
                    message=f"Elevated SLO error-budget burn ({burn_rate}x >= {self.target.slow_burn_multiplier}x)",
                )
            )

        if ttft_sum.p99_ms > self.target.ttft_p99_ms:
            alerts.append(
                BurnAlert(
                    metric="ttft_p99",
                    severity=AlertSeverity.PAGE,
                    observed_bad_rate=round(bad_rate, 4),
                    burn_rate=burn_rate,
                    threshold_ms=self.target.ttft_p99_ms,
                    message=f"TTFT p99 {ttft_sum.p99_ms}ms exceeded {self.target.ttft_p99_ms}ms",
                )
            )

        if tpot_sum.count > 0 and tpot_sum.p99_ms > self.target.tpot_p99_ms:
            alerts.append(
                BurnAlert(
                    metric="tpot_p99",
                    severity=AlertSeverity.PAGE,
                    observed_bad_rate=round(bad_rate, 4),
                    burn_rate=burn_rate,
                    threshold_ms=self.target.tpot_p99_ms,
                    message=f"TPOT p99 {tpot_sum.p99_ms}ms exceeded {self.target.tpot_p99_ms}ms",
                )
            )

        overall_status = AlertSeverity.NONE
        if any(a.severity == AlertSeverity.PAGE for a in alerts):
            overall_status = AlertSeverity.PAGE
        elif any(a.severity == AlertSeverity.WARNING for a in alerts):
            overall_status = AlertSeverity.WARNING

        return SloReport(
            model=label,
            sample_count=total,
            good_samples=good_count,
            slo_attainment=attainment,
            ttft=ttft_sum,
            tpot=tpot_sum,
            throughput_tok_per_sec=tok_per_sec,
            status=overall_status,
            alerts=alerts,
        )
