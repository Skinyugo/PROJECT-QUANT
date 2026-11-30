"""Exception hierarchy. Callers catch the narrowest class that matches their recovery path."""

from __future__ import annotations


class MatsError(Exception):
    """Base class for all MATS errors."""


class NaiveDatetimeError(MatsError, ValueError):
    """A timezone-naive datetime reached code that requires an aware UTC timestamp."""


class ConfigError(MatsError):
    """Configuration is missing, malformed, or contradictory. Raised at load time."""


class DataError(MatsError):
    """Data violates a structural invariant (schema, ordering, uniqueness, value domain)."""


class LeakageError(DataError):
    """A computation would use information that was not available at its as-of time."""


class ConnectorError(MatsError):
    """An external data source failed or returned a response the parser cannot trust."""


class AuditIntegrityError(MatsError):
    """The audit log's hash chain is broken: a record was altered, removed, or reordered."""
