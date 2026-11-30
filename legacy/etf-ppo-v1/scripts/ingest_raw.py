"""Ingest an Alpha Vantage tool-result dump into data/raw/<NAME>.csv.

Alpha Vantage responses arrive either as plain CSV text or as a JSON envelope
([{"type": "text", "text": "<csv>"}]). This normalises both into a clean CSV and
records provenance (endpoint, symbol, retrieval time, row count, date range) in
data/raw/_provenance.json so every series in the dataset is traceable.

Usage: python scripts/ingest_raw.py <dump_path> <NAME> <endpoint> [k=v ...]
"""
from __future__ import annotations

import csv
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def read_dump(path: Path) -> str:
    text = path.read_text()
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
            text = "".join(p.get("text", "") for p in payload if isinstance(p, dict))
        except json.JSONDecodeError:
            pass
    elif stripped.startswith("{"):
        # Economic-indicator JSON: {"name":..., "data":[{"date":..., "value":...}]}
        payload = json.loads(stripped)
        lines = ["timestamp,value"]
        lines += [f"{d['date']},{d['value']}" for d in payload["data"] if d["value"] not in (".", "", None)]
        text = "\n".join(lines)
    return text.replace("\r\n", "\n").strip() + "\n"


def main() -> None:
    dump, name, endpoint, *extra = sys.argv[1:]
    text = read_dump(Path(dump))
    rows = list(csv.reader(io.StringIO(text)))
    header, body = rows[0], [r for r in rows[1:] if r]
    if "timestamp" not in header:
        raise SystemExit(f"unexpected header for {name}: {header}")
    dates = sorted(r[0] for r in body)
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.csv").write_text(text)
    prov_path = RAW / "_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    prov[name] = {
        "source": "Alpha Vantage (via MCP connector)",
        "endpoint": endpoint,
        "params": dict(kv.split("=", 1) for kv in extra),
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": len(body),
        "first": dates[0],
        "last": dates[-1],
        "columns": header,
    }
    prov_path.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n")
    print(f"{name}: {len(body)} rows {dates[0]} -> {dates[-1]}")


if __name__ == "__main__":
    main()
