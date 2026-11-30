"""Adapters for external data sources. Each returns frames ready for the point-in-time store.

Connectors are the only data code allowed to perform network I/O (enforced by import-linter). Every raw
payload is archived before parsing, and every row carries an ``available_at`` derived from
:mod:`mats.data.availability` or a documented feed latency.
"""
