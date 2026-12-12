"""Latency TTFT TPOT SLO Tracker: streaming token percentiles and multi-tier SLO burn alerts."""
from .core import (
    AlertSeverity,
    BurnAlert,
    LatencySample,
    LatencySloTracker,
    PercentileSummary,
    SloReport,
    SloTarget,
    compute_percentile,
)

__version__ = "0.1.0"
__all__ = [
    "AlertSeverity",
    "BurnAlert",
    "LatencySample",
    "LatencySloTracker",
    "PercentileSummary",
    "SloReport",
    "SloTarget",
    "compute_percentile",
]
