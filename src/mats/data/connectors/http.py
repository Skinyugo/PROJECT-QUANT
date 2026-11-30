"""HTTP plumbing shared by connectors: retries, rate limiting, archiving, and secret handling."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from mats.core.clock import Clock, SystemClock
from mats.core.errors import ConfigError, ConnectorError
from mats.data.store.archive import REDACTED, ArchiveRef, RawArchive, redact

USER_AGENT = "mats-data/0.1"
_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_SECRET_PARAMS = frozenset({"api_key", "apikey", "token", "access_token", "key"})


def read_secret(name: str, env_file: Path | None = Path(".env")) -> str:
    """Return a secret from the environment, falling back to a gitignored ``.env`` file.

    Raises:
        ConfigError: The secret is not set (the message names the variable, never a value).
    """
    value = os.environ.get(name)
    if value:
        return value
    if env_file is not None and env_file.exists():
        for line in env_file.read_text().splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                key, _, raw = stripped.partition("=")
                if key.strip() == name:
                    return raw.strip().strip('"').strip("'")
    raise ConfigError(f"secret {name} is not set; export it or add it to .env")


def redact_url(url: str) -> str:
    """Return ``url`` with secret query parameters replaced."""
    parts = urlsplit(url)
    query = [(k, REDACTED if k.lower() in _SECRET_PARAMS else v) for k, v in parse_qsl(parts.query)]
    return urlunsplit(parts._replace(query=urlencode(query)))


@dataclass(frozen=True)
class Fetched:
    """A successful response body plus where it was archived."""

    body: bytes
    fetched_at: datetime
    archive: ArchiveRef | None


class HttpClient:
    """GET with bounded retries, exponential backoff, a minimum request interval, and archiving."""

    def __init__(
        self,
        source: str,
        base_url: str,
        *,
        archive: RawArchive | None = None,
        clock: Clock | None = None,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout_seconds: float = 30.0,
        max_attempts: int = 4,
        backoff_seconds: float = 1.0,
        min_interval_seconds: float = 0.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create a client for one source. ``headers`` may carry credentials; they are never archived."""
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self.source = source
        self._archive = archive
        self._clock = clock or SystemClock()
        self._max_attempts = max_attempts
        self._backoff = backoff_seconds
        self._min_interval = min_interval_seconds
        self._sleep = sleep
        self._last_request: float | None = None
        self._client = httpx.Client(
            base_url=base_url,
            headers={"User-Agent": USER_AGENT, **(headers or {})},
            transport=transport,
            timeout=timeout_seconds,
            follow_redirects=True,
        )

    def close(self) -> None:
        """Close the underlying connection pool."""
        self._client.close()

    def _throttle(self) -> None:
        if self._min_interval and self._last_request is not None:
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = time.monotonic()

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Fetched:
        """GET ``path`` and return the body.

        Raises:
            ConnectorError: A non-retryable HTTP error, or retries exhausted.
        """
        last_error = ""
        for attempt in range(1, self._max_attempts + 1):
            self._throttle()
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt == self._max_attempts:
                    break
                self._sleep(self._backoff * 2 ** (attempt - 1))
                continue
            if response.status_code in _RETRY_STATUSES:
                last_error = f"HTTP {response.status_code}"
                if attempt == self._max_attempts:
                    break
                retry_after = response.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else self._backoff * 2 ** (attempt - 1)
                self._sleep(delay)
                continue
            if response.status_code >= 400:
                snippet = response.text[:300].replace("\n", " ")
                where = redact_url(str(response.request.url))
                raise ConnectorError(f"{self.source}: HTTP {response.status_code} for {where}: {snippet}")
            fetched_at = self._clock.now()
            ref = None
            if self._archive is not None:
                ref = self._archive.put(
                    self.source,
                    {"url": redact_url(str(response.request.url)), "params": redact(dict(params or {}))},
                    response.content,
                    fetched_at,
                    response.headers.get("Content-Type", "application/octet-stream"),
                )
            return Fetched(response.content, fetched_at, ref)
        raise ConnectorError(
            f"{self.source}: giving up on {path} after {self._max_attempts} attempts ({last_error})"
        )
