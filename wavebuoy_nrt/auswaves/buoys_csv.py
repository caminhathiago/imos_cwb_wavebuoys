"""Local buoys_csv_state files: each proc script records, per site, the latest
record it wrote (one file per region and instrument, single writer).

The publisher (auswaves-buoys-csv-publish.py, step 4) merges these files into the
regional buoys_<region>.csv on S3.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.auswaves import paths
from wavebuoy_nrt.auswaves.logs import format_local, now_local
from wavebuoy_nrt.auswaves.storage import atomic_write_bytes

STATE_COLUMNS = ["site", "last_updated", "latitude", "longitude", "written_at"]


def update_state(region: str, website_filename: str, instrument: str, updates: list[dict],
                 local_root: Path | None = None) -> Path:
    """Upsert rows {site, last_updated (posix s), latitude, longitude} into the state file."""
    path = paths.buoys_state_path(region, website_filename, instrument, local_root)
    if path.exists():
        state = pd.read_csv(path, dtype=str, keep_default_na=False)
    else:
        state = pd.DataFrame(columns=STATE_COLUMNS)

    written_at = format_local(now_local())
    rows = {r["site"]: r for r in state.to_dict("records")}
    for u in updates:
        rows[u["site"]] = {
            "site": u["site"],
            "last_updated": str(int(u["last_updated"])),
            "latitude": "" if pd.isna(u.get("latitude")) else f"{float(u['latitude']):.6f}",
            "longitude": "" if pd.isna(u.get("longitude")) else f"{float(u['longitude']):.6f}",
            "written_at": written_at,
        }
    out = pd.DataFrame(sorted(rows.values(), key=lambda r: r["site"]), columns=STATE_COLUMNS)
    buf = io.StringIO()
    out.to_csv(buf, index=False, lineterminator="\n")
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))
    return path
