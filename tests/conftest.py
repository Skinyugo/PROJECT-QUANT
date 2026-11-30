"""Shared test configuration: opt-in gating for integration and live tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip integration tests without a database URL and live tests unless explicitly enabled."""
    skip_db = pytest.mark.skip(reason="set MATS_TEST_DATABASE_URL to run PostgreSQL integration tests")
    skip_live = pytest.mark.skip(reason="set MATS_LIVE_TESTS=1 to call real external APIs")
    for item in items:
        # Markers, not keywords: keywords also contain directory names such as "integration".
        if item.get_closest_marker("integration") and not os.environ.get("MATS_TEST_DATABASE_URL"):
            item.add_marker(skip_db)
        if item.get_closest_marker("live") and os.environ.get("MATS_LIVE_TESTS") != "1":
            item.add_marker(skip_live)


@pytest.fixture
def fixtures_dir() -> Path:
    """Directory of recorded or documentation-derived payloads."""
    return FIXTURES
