"""Data-quality monitors: each check returns structured events; the monitor combines them per instrument."""

from mats.data.quality.checks import (
    QualityEvent,
    check_cross_source,
    check_gaps,
    check_non_positive,
    check_ohlc,
    check_outliers,
    check_stale,
)
from mats.data.quality.monitor import QualityReport, run_bar_checks

__all__ = [
    "QualityEvent",
    "QualityReport",
    "check_cross_source",
    "check_gaps",
    "check_non_positive",
    "check_ohlc",
    "check_outliers",
    "check_stale",
    "run_bar_checks",
]
