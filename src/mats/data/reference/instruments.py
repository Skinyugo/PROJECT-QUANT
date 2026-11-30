"""Instrument master loaded from YAML (``configs/instruments/*.yaml``) and validated at load time."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mats.core.enums import AssetClass
from mats.core.errors import ConfigError
from mats.core.ids import InstrumentId, instrument_id
from mats.data.calendars.registry import CALENDAR_NAMES

_PREFIX = {
    AssetClass.ETF: "ETF",
    AssetClass.EQUITY: "EQ",
    AssetClass.FX: "FX",
    AssetClass.CRYPTO_SPOT: "CRYPTO",
    AssetClass.CRYPTO_PERP: "PERP",
    AssetClass.FUTURE: "FUT",
    AssetClass.INDEX: "IDX",
}


class Instrument(BaseModel):
    """Static description of one tradable or reference instrument."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: InstrumentId
    asset_class: AssetClass
    symbol: str
    name: str
    currency: str = Field(pattern=r"^[A-Z]{3,4}$")
    calendar: str
    tick_size: Decimal = Field(gt=0)
    lot_size: Decimal = Field(gt=0)
    multiplier: Decimal = Field(default=Decimal(1), gt=0)
    can_short: bool = False
    primary_source: str
    source_symbols: dict[str, str]
    listed_on: date | None = None
    delisted_on: date | None = None
    notes: str = ""

    @field_validator("id", mode="before")
    @classmethod
    def _valid_id(cls, value: str) -> InstrumentId:
        return instrument_id(value)

    @field_validator("calendar")
    @classmethod
    def _known_calendar(cls, value: str) -> str:
        if value not in CALENDAR_NAMES:
            raise ValueError(f"unknown calendar {value!r}; known: {sorted(CALENDAR_NAMES)}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        prefix = self.id.split(":", 1)[0]
        if prefix != _PREFIX[self.asset_class]:
            raise ValueError(
                f"{self.id}: prefix must be {_PREFIX[self.asset_class]!r} for {self.asset_class}"
            )
        if self.primary_source not in self.source_symbols:
            raise ValueError(
                f"{self.id}: primary_source {self.primary_source!r} has no entry in source_symbols"
            )
        if self.listed_on and self.delisted_on and self.delisted_on <= self.listed_on:
            raise ValueError(f"{self.id}: delisted_on must be after listed_on")
        return self

    def vendor_symbol(self, source: str) -> str:
        """Return this instrument's symbol at ``source``.

        Raises:
            ConfigError: The source has no mapping for this instrument.
        """
        try:
            return self.source_symbols[source]
        except KeyError:
            raise ConfigError(f"{self.id} has no symbol for source {source!r}") from None


class InstrumentMaster:
    """All configured instruments, keyed by id."""

    def __init__(self, instruments: list[Instrument]) -> None:
        """Index instruments; duplicate ids are a configuration error."""
        self._by_id: dict[InstrumentId, Instrument] = {}
        for item in instruments:
            if item.id in self._by_id:
                raise ConfigError(f"duplicate instrument id {item.id}")
            self._by_id[item.id] = item

    @classmethod
    def from_directory(cls, directory: Path) -> InstrumentMaster:
        """Load every ``*.yaml`` file in ``directory``; each holds ``instruments: [...]``.

        Raises:
            ConfigError: Unreadable YAML or an invalid instrument (the message names file and entry).
        """
        loaded: list[Instrument] = []
        for path in sorted(directory.glob("*.yaml")):
            try:
                document = yaml.safe_load(path.read_text()) or {}
            except yaml.YAMLError as exc:
                raise ConfigError(f"{path}: invalid YAML ({exc})") from exc
            for index, entry in enumerate(document.get("instruments", [])):
                try:
                    loaded.append(Instrument.model_validate(entry))
                except ValidationError as exc:
                    raise ConfigError(f"{path} entry {index}: {exc}") from exc
        if not loaded:
            raise ConfigError(f"no instruments found in {directory}")
        return cls(loaded)

    def get(self, ident: str) -> Instrument:
        """Return an instrument by id.

        Raises:
            ConfigError: Unknown id.
        """
        try:
            return self._by_id[InstrumentId(ident)]
        except KeyError:
            raise ConfigError(f"unknown instrument {ident!r}") from None

    def by_asset_class(self, asset_class: AssetClass) -> list[Instrument]:
        """Return instruments of one asset class, in id order."""
        return sorted((i for i in self._by_id.values() if i.asset_class is asset_class), key=lambda i: i.id)

    def __iter__(self) -> Iterator[Instrument]:
        """Iterate in id order."""
        return iter(sorted(self._by_id.values(), key=lambda i: i.id))

    def __len__(self) -> int:
        """Number of instruments."""
        return len(self._by_id)
