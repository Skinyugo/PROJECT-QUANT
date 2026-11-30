from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from mats.core.audit import AuditLog, verify_log
from mats.core.clock import FixedClock
from mats.core.errors import AuditIntegrityError


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(datetime(2026, 1, 5, 21, 30, tzinfo=UTC))


def _write_three(path: Path, clock: FixedClock) -> None:
    with AuditLog(path, clock) as log:
        log.append("risk.decision", {"approved": True, "qty": Decimal("10.5")}, actor="trading-core")
        clock.advance(timedelta(seconds=1))
        log.append("order.submitted", {"client_order_id": "abc", "at": clock.now()})
        clock.advance(timedelta(seconds=1))
        log.append("bot.tool_call", {"tool": "get_portfolio"}, actor="user:42")


def test_chain_verifies_and_survives_reopen(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    _write_three(path, clock)
    assert verify_log(path) == 3
    with AuditLog(path, clock) as log:
        record = log.append("kill_switch.engaged", {"scope": "global"})
    assert record.seq == 4
    assert verify_log(path) == 4


def test_decimal_and_datetime_payloads_are_canonicalized(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    _write_three(path, clock)
    first = json.loads(path.read_text().splitlines()[0])
    assert first["payload"]["qty"] == "10.5"


def test_altered_payload_is_detected(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    _write_three(path, clock)
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    record["payload"]["approved"] = False
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(AuditIntegrityError, match="seq 1: record contents"):
        verify_log(path)


def test_deleted_record_is_detected(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    _write_three(path, clock)
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    with pytest.raises(AuditIntegrityError, match="expected seq 2"):
        verify_log(path)


def test_writer_refuses_to_extend_a_broken_log(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    _write_three(path, clock)
    path.write_text(path.read_text().replace("get_portfolio", "close_everything"))
    with pytest.raises(AuditIntegrityError):
        AuditLog(path, clock)


def test_unserializable_payload_writes_nothing(tmp_path: Path, clock: FixedClock) -> None:
    path = tmp_path / "audit.jsonl"
    with AuditLog(path, clock) as log:
        with pytest.raises(TypeError, match="not JSON-serializable"):
            log.append("bad.event", {"obj": object()})
        record = log.append("good.event", {})
    assert record.seq == 1
    assert verify_log(path) == 1
