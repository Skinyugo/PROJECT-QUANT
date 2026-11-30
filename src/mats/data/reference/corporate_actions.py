"""As-of price adjustment for splits and cash dividends.

Adjustment is computed from the actions whose ``ex_date`` has passed at ``as_of``, so a series adjusted as
of 2019 never reflects a 2021 split. Returns computed from adjusted prices do not change when later actions
are applied (each action rescales all earlier prices equally), but price *levels* do. Level features and
filters ("price below $5") must therefore use unadjusted as-of prices; :func:`adjusted_bars` keeps the raw
columns next to the adjusted ones for that purpose.

Dividend adjustment is total-return style: prices before the ex-date are multiplied by
``1 - dividend / close_before_ex``, using the last unadjusted close before the ex-date.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import polars as pl

from mats.core.errors import DataError
from mats.core.time import NEW_YORK, ensure_utc
from mats.data.store.base import PointInTimeStore


def adjustment_factors(
    bars: pl.DataFrame, actions: pl.DataFrame, as_of: datetime, tz: ZoneInfo = NEW_YORK
) -> pl.Series:
    """Return the multiplicative price factor for each bar, as of ``as_of``.

    Args:
        bars: One instrument's daily bars (``event_time``, ``close``), any order.
        actions: Corporate actions known at ``as_of`` (``action_type``, ``ex_date``, ``split_ratio``,
            ``cash_amount``).
        as_of: The instant the adjustment stands at; actions with a later ex-date are ignored.
        tz: Exchange time zone used to compare bar session dates with ex-dates.

    Returns:
        A ``Float64`` series aligned with ``bars`` sorted by ``event_time``.

    Raises:
        DataError: A split without a positive ratio, or a dividend at least as large as the prior close.
    """
    cutoff = ensure_utc(as_of)
    ordered = bars.sort("event_time")
    session_dates = ordered["event_time"].dt.convert_time_zone(str(tz)).dt.date().to_list()
    closes = ordered["close"].to_list()
    factors = [1.0] * len(ordered)
    effective = actions.filter(pl.col("ex_date") <= cutoff.astimezone(tz).date()).sort("ex_date")
    for action in effective.iter_rows(named=True):
        before = [i for i, d in enumerate(session_dates) if d < action["ex_date"]]
        if not before:
            continue
        if action["action_type"] == "split":
            ratio = action["split_ratio"]
            if ratio is None or ratio <= 0:
                raise DataError(f"split on {action['ex_date']} has invalid ratio {ratio!r}")
            factor = 1.0 / ratio
        else:
            amount = action["cash_amount"] or 0.0
            prior_close = closes[before[-1]]
            if amount >= prior_close:
                raise DataError(f"dividend {amount} on {action['ex_date']} >= prior close {prior_close}")
            factor = 1.0 - amount / prior_close
        for i in before:
            factors[i] *= factor
    return pl.Series("adj_factor", factors, dtype=pl.Float64)


def adjusted_bars(
    store: PointInTimeStore,
    as_of: datetime,
    *,
    instrument_id: str,
    source: str,
    corporate_action_source: str | None = None,
    tz: ZoneInfo = NEW_YORK,
) -> pl.DataFrame:
    """Return one instrument's daily bars known at ``as_of`` with as-of adjusted prices.

    Raw ``open``/``high``/``low``/``close``/``volume`` are kept; ``adj_*`` columns and ``adj_factor``
    are added. Volume is adjusted inversely to price for splits only.
    """
    bars = store.bars_as_of(as_of, instrument_ids=[instrument_id], interval="1d", source=source).sort(
        "event_time"
    )
    if bars.is_empty():
        return bars
    actions = store.corporate_actions_as_of(
        as_of, instrument_ids=[instrument_id], source=corporate_action_source or source
    )
    factor = adjustment_factors(bars, actions, as_of, tz)
    splits_only = adjustment_factors(bars, actions.filter(pl.col("action_type") == "split"), as_of, tz)
    return bars.with_columns(
        factor,
        (pl.col("open") * factor).alias("adj_open"),
        (pl.col("high") * factor).alias("adj_high"),
        (pl.col("low") * factor).alias("adj_low"),
        (pl.col("close") * factor).alias("adj_close"),
        (pl.col("volume") / splits_only).alias("adj_volume"),
    )
