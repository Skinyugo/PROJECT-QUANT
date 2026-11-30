"""Immutable, content-addressed archive of raw vendor payloads.

Every fetched payload is stored gzip-compressed under ``<root>/<source>/<YYYY>/<MM>/<DD>/<sha256>.gz``
(the date is the fetch date in UTC) with a JSON sidecar describing the request. Normalization can then be
replayed from the archive when parsing rules or availability rules change, instead of re-downloading
history that may have been revised since. Secrets are redacted from the sidecar before it is written.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from mats.core.time import ensure_utc

_SECRET_KEY = re.compile(r"(api[-_]?key|token|secret|password|authorization|apca-api-key-id)", re.IGNORECASE)
_SOURCE = re.compile(r"^[a-z0-9_]+$")
REDACTED = "***"


def redact(request: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``request`` with secret-looking values replaced, recursively."""
    clean: dict[str, Any] = {}
    for key, value in request.items():
        if _SECRET_KEY.search(str(key)):
            clean[key] = REDACTED
        elif isinstance(value, Mapping):
            clean[key] = redact(value)
        else:
            clean[key] = value
    return clean


@dataclass(frozen=True)
class ArchiveRef:
    """Location and identity of one archived payload."""

    source: str
    sha256: str
    path: Path
    fetched_at: datetime


class RawArchive:
    """Write-once payload archive rooted at a directory."""

    def __init__(self, root: Path) -> None:
        """Use (and create if needed) ``root``."""
        self._root = root
        root.mkdir(parents=True, exist_ok=True)

    def put(
        self,
        source: str,
        request: Mapping[str, Any],
        payload: bytes,
        fetched_at: datetime,
        content_type: str = "application/json",
    ) -> ArchiveRef:
        """Archive ``payload``; identical bytes fetched on the same day are stored once.

        Args:
            source: Lower-case connector name, e.g. ``fred``.
            request: Request description (URL, parameters); secrets are redacted.
            payload: Raw response body.
            fetched_at: Fetch time (aware).
            content_type: MIME type of the payload.

        Returns:
            Where the payload lives.
        """
        if not _SOURCE.match(source):
            raise ValueError(f"archive source must be lower-case alphanumeric: {source!r}")
        stamp = ensure_utc(fetched_at)
        digest = hashlib.sha256(payload).hexdigest()
        directory = self._root / source / f"{stamp:%Y}" / f"{stamp:%m}" / f"{stamp:%d}"
        path = directory / f"{digest}.gz"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            _atomic_write(path, gzip.compress(payload, mtime=0))
            sidecar = {
                "source": source,
                "sha256": digest,
                "fetched_at": stamp.isoformat(),
                "content_type": content_type,
                "size": len(payload),
                "request": redact(request),
            }
            _atomic_write(directory / f"{digest}.meta.json", json.dumps(sidecar, indent=2).encode())
        return ArchiveRef(source=source, sha256=digest, path=path, fetched_at=stamp)

    def read(self, ref: ArchiveRef) -> bytes:
        """Return the payload bytes, verifying their hash.

        Raises:
            ValueError: The stored bytes no longer match their content hash.
        """
        payload = gzip.decompress(ref.path.read_bytes())
        if hashlib.sha256(payload).hexdigest() != ref.sha256:
            raise ValueError(f"archived payload {ref.path} does not match its hash")
        return payload


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
