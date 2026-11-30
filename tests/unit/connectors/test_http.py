from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from mats.core.errors import ConfigError, ConnectorError
from mats.data.connectors.http import read_secret, redact_url

from .conftest import json_response


def test_retries_transient_errors_with_backoff(make_client) -> None:  # type: ignore[no-untyped-def]
    statuses = iter([503, 429, 200])

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(statuses)
        headers = {"Retry-After": "7"} if status == 429 else {}
        return httpx.Response(status, json={"ok": True}, headers=headers)

    client, requests, sleeps = make_client("fred", "https://api.example/", handler, backoff_seconds=0.5)
    assert json.loads(client.get("x").body) == {"ok": True}
    assert len(requests) == 3
    assert sleeps == [0.5, 7.0]  # exponential backoff, then the server's Retry-After


def test_gives_up_after_max_attempts(make_client) -> None:  # type: ignore[no-untyped-def]
    client, requests, _ = make_client(
        "fred", "https://api.example/", lambda r: httpx.Response(502), max_attempts=3
    )
    with pytest.raises(ConnectorError, match="after 3 attempts"):
        client.get("x")
    assert len(requests) == 3


def test_client_errors_fail_fast_with_redacted_url(make_client) -> None:  # type: ignore[no-untyped-def]
    client, requests, _ = make_client(
        "fred", "https://api.example/", lambda r: httpx.Response(400, text="Bad series")
    )
    with pytest.raises(ConnectorError, match="HTTP 400") as info:
        client.get("series", {"series_id": "NOPE", "api_key": "sekret"})
    assert "sekret" not in str(info.value)
    assert len(requests) == 1


def test_archive_never_contains_secrets(make_client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    client, _, _ = make_client(
        "eia",
        "https://api.example/",
        lambda r: json_response({"response": {}}),
        headers={"X-Api-Key": "hdr-secret"},
    )
    fetched = client.get("data", {"api_key": "param-secret", "frequency": "weekly"})
    assert fetched.archive is not None
    sidecar = (fetched.archive.path.parent / f"{fetched.archive.sha256}.meta.json").read_text()
    assert "param-secret" not in sidecar
    assert "hdr-secret" not in sidecar
    assert "weekly" in sidecar


def test_transport_errors_are_retried(make_client) -> None:  # type: ignore[no-untyped-def]
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("reset", request=request)
        return httpx.Response(200, content=b"ok")

    client, _, sleeps = make_client("cboe", "https://cdn.example/", handler)
    assert client.get("VIX_History.csv").body == b"ok"
    assert sleeps == [1.0]


def test_redact_url() -> None:
    url = "https://api.example/v2/data?api_key=abc&frequency=weekly&token=t"
    assert redact_url(url) == "https://api.example/v2/data?api_key=%2A%2A%2A&frequency=weekly&token=%2A%2A%2A"


def test_read_secret_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MATS_TEST_SECRET", raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nMATS_TEST_SECRET='from-file'\n")
    assert read_secret("MATS_TEST_SECRET", env) == "from-file"
    monkeypatch.setenv("MATS_TEST_SECRET", "from-env")
    assert read_secret("MATS_TEST_SECRET", env) == "from-env"
    with pytest.raises(ConfigError, match="MATS_MISSING is not set"):
        read_secret("MATS_MISSING", env)
