"""Bit flags stored with every row (``quality_flags``) and set by the store or the quality monitors."""

from __future__ import annotations

from enum import IntFlag


class QualityFlag(IntFlag):
    """Row-level data-quality markers. Combine with ``|``; test with ``&``."""

    NONE = 0
    STALE = 1  # the latest value is older than its calendar allows
    GAP_BEFORE = 2  # one or more expected bars are missing before this one
    OUTLIER = 4  # robust z-score of the return exceeds the threshold
    OHLC_INCONSISTENT = 8  # low/high do not bracket open/close
    NON_POSITIVE = 16  # zero or negative price where the instrument forbids it
    CROSS_SOURCE_MISMATCH = 32  # disagrees with a second source beyond tolerance
    REVISED = 64  # a later revision of a previously stored value
    REVISION_RISK = 128  # the source publishes no vintages; history may include later revisions
    OFF_SESSION = 256  # observed on a day the reference market was closed (e.g. extended-hours index values)
