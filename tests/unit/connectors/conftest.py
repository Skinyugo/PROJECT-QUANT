"""Helpers for offline connector tests: an HttpClient wired to an httpx MockTransport.

Payloads in these tests follow each vendor's documented response format. They are replaced by recorded
responses once live access is configured (see tests/integration/test_connectors_live.py).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from mats.core.clock import FixedClock
from mats.data.connectors.http import HttpClient
from mats.data.store.archive import RawArchive

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)

Handler = Callable[[httpx.Request], httpx.Response]


def json_response(payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status, content=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )


@pytest.fixture
def make_client(tmp_path: Path) -> Callable[..., tuple[HttpClient, list[httpx.Request], list[float]]]:
    """Return a factory: (source, base_url, handler) -> (client, captured requests, sleeps)."""

    def factory(
        source: str, base_url: str, handler: Handler, **kwargs: Any
    ) -> tuple[HttpClient, list[httpx.Request], list[float]]:
        requests: list[httpx.Request] = []
        sleeps: list[float] = []

        def recording(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        client = HttpClient(
            source,
            base_url,
            archive=RawArchive(tmp_path / "archive"),
            clock=FixedClock(NOW),
            transport=httpx.MockTransport(recording),
            sleep=sleeps.append,
            **kwargs,
        )
        return client, requests, sleeps

    return factory
