"""Append-only, hash-chained audit log.

Every signal, decision, risk check, order, and LLM tool call is recorded as one JSON line. Each record
stores the SHA-256 of its predecessor, so altering, deleting, or reordering any record breaks the chain
from that point on, and :func:`verify_log` reports the first broken sequence number.

The file sink is the module 1 implementation; a PostgreSQL sink with the same record format follows in
module 9. One process owns a log file at a time; an advisory lock enforces that on POSIX systems.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from mats.core.clock import Clock
from mats.core.errors import AuditIntegrityError
from mats.core.time import ensure_utc

try:  # POSIX advisory locking; absent on Windows, where single-writer use is the operator's job.
    import fcntl
except ImportError:  # pragma: no cover - platform dependent
    fcntl = None  # type: ignore[assignment]

GENESIS_HASH = "0" * 64


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return ensure_utc(value).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"audit payload value of type {type(value).__name__} is not JSON-serializable")


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` deterministically: sorted keys, no insignificant whitespace, UTF-8 text."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)


@dataclass(frozen=True)
class AuditRecord:
    """One link in the chain."""

    seq: int
    recorded_at: datetime
    event_type: str
    actor: str
    payload: Mapping[str, Any]
    prev_hash: str
    hash: str

    def body(self) -> dict[str, Any]:
        """Return the hashed fields (everything except ``hash``)."""
        return {
            "seq": self.seq,
            "recorded_at": ensure_utc(self.recorded_at).isoformat(),
            "event_type": self.event_type,
            "actor": self.actor,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
        }


def _digest(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def _parse_line(line: str, line_no: int) -> AuditRecord:
    try:
        raw = json.loads(line)
        return AuditRecord(
            seq=int(raw["seq"]),
            recorded_at=datetime.fromisoformat(raw["recorded_at"]),
            event_type=str(raw["event_type"]),
            actor=str(raw["actor"]),
            payload=raw["payload"],
            prev_hash=str(raw["prev_hash"]),
            hash=str(raw["hash"]),
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise AuditIntegrityError(f"line {line_no}: unparseable audit record ({exc})") from exc


def iter_records(path: Path) -> Iterator[AuditRecord]:
    """Yield the records of a log file in order without verifying them."""
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if line.strip():
                yield _parse_line(line, line_no)


def verify_log(path: Path) -> int:
    """Verify the full hash chain of a log file.

    Args:
        path: The JSON Lines log.

    Returns:
        The number of records, all verified. A missing file counts as an empty log.

    Raises:
        AuditIntegrityError: At the first record whose sequence, predecessor hash, or own hash is wrong.
    """
    if not path.exists():
        return 0
    expected_prev = GENESIS_HASH
    count = 0
    for expected_seq, record in enumerate(iter_records(path), start=1):
        if record.seq != expected_seq:
            raise AuditIntegrityError(
                f"seq {record.seq}: expected seq {expected_seq} (record missing or reordered)"
            )
        if record.prev_hash != expected_prev:
            raise AuditIntegrityError(
                f"seq {record.seq}: predecessor hash does not match the previous record"
            )
        if _digest(record.body()) != record.hash:
            raise AuditIntegrityError(f"seq {record.seq}: record contents do not match its hash (altered)")
        expected_prev = record.hash
        count = expected_seq
    return count


class AuditLog:
    """Writer for one append-only log file. Use as a context manager or call :meth:`close`."""

    def __init__(self, path: Path, clock: Clock) -> None:
        """Open (or create) ``path``, verify the existing chain, and take the single-writer lock.

        Raises:
            AuditIntegrityError: The existing file fails verification; nothing is appended to a broken log.
        """
        self._path = path
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: IO[str] = path.open("a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        self._seq = verify_log(path)
        self._prev_hash = GENESIS_HASH
        if self._seq:
            *_, last = iter_records(path)
            self._prev_hash = last.hash

    def append(self, event_type: str, payload: Mapping[str, Any], actor: str = "system") -> AuditRecord:
        """Append one record and flush it to disk before returning.

        Args:
            event_type: Dotted name such as ``risk.decision`` or ``bot.tool_call``.
            payload: JSON-serializable mapping (datetimes, dates, and Decimals are converted).
            actor: Who caused the event (``system``, a service name, or a user id).

        Returns:
            The record as written.

        Raises:
            TypeError: The payload cannot be serialized; nothing is written.
        """
        if not event_type:
            raise ValueError("event_type must be non-empty")
        canonical_payload = json.loads(canonical_json(dict(payload)))  # fails before any write
        record_body = {
            "seq": self._seq + 1,
            "recorded_at": ensure_utc(self._clock.now()).isoformat(),
            "event_type": event_type,
            "actor": actor,
            "payload": canonical_payload,
            "prev_hash": self._prev_hash,
        }
        digest = _digest(record_body)
        self._handle.write(canonical_json({**record_body, "hash": digest}) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._seq += 1
        self._prev_hash = digest
        return AuditRecord(
            seq=self._seq,
            recorded_at=datetime.fromisoformat(record_body["recorded_at"]),
            event_type=event_type,
            actor=actor,
            payload=canonical_payload,
            prev_hash=record_body["prev_hash"],
            hash=digest,
        )

    def close(self) -> None:
        """Release the lock and close the file."""
        if not self._handle.closed:
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()

    def __enter__(self) -> AuditLog:
        """Return the open log."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the log."""
        self.close()
