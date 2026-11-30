"""Point-in-time universes.

An instrument belongs to a universe at ``t`` only if, standing at ``t``, the store already holds at least
``seasoning_sessions`` daily bars for it (so new listings need history before they can be traded), and it
has not been delisted by ``t``. Membership is therefore derived from data available at ``t``, never from
today's list of survivors.

The member list itself was chosen in 2026; that choice is a residual hindsight bias, documented in the
data dictionary and limited by using broad, long-standing asset-class proxies.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml

from mats.core.errors import ConfigError
from mats.core.time import ensure_utc
from mats.data.reference.instruments import InstrumentMaster
from mats.data.store.base import PointInTimeStore


@dataclass(frozen=True)
class Universe:
    """A named set of candidate instruments with an entry rule."""

    id: str
    members: tuple[str, ...]
    seasoning_sessions: int = 60
    description: str = ""

    @classmethod
    def from_yaml(cls, path: Path, master: InstrumentMaster) -> Universe:
        """Load a universe definition and check every member exists in ``master``.

        Raises:
            ConfigError: Missing fields, unknown members, or a negative seasoning period.
        """
        document = yaml.safe_load(path.read_text()) or {}
        try:
            universe = cls(
                id=str(document["id"]),
                members=tuple(document["members"]),
                seasoning_sessions=int(document.get("seasoning_sessions", 60)),
                description=str(document.get("description", "")),
            )
        except KeyError as exc:
            raise ConfigError(f"{path}: missing field {exc}") from exc
        if universe.seasoning_sessions < 0:
            raise ConfigError(f"{path}: seasoning_sessions must be non-negative")
        for member in universe.members:
            master.get(member)  # raises ConfigError for unknown ids
        return universe

    def members_as_of(self, as_of: datetime, store: PointInTimeStore, master: InstrumentMaster) -> list[str]:
        """Return the members eligible at ``as_of``, using only data available at ``as_of``."""
        cutoff = ensure_utc(as_of)
        eligible: list[str] = []
        by_source: dict[str, list[str]] = {}
        for member in self.members:
            instrument = master.get(member)
            if instrument.delisted_on is not None and instrument.delisted_on <= cutoff.date():
                continue
            by_source.setdefault(instrument.primary_source, []).append(member)
        for source, ids in by_source.items():
            bars = store.bars_as_of(cutoff, instrument_ids=ids, interval="1d", source=source)
            if bars.is_empty():
                continue
            counts = bars.group_by("instrument_id").agg(pl.len().alias("n"))
            eligible.extend(counts.filter(pl.col("n") >= self.seasoning_sessions)["instrument_id"].to_list())
        return sorted(eligible)
