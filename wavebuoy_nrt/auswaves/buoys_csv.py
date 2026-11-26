"""The regional website buoy list, buoys_<region>.csv (e.g. wawaves/buoys_wa.csv).

1. State files (local, single writer each): every proc script records, per site, the
   newest row it wrote -> <root>/<region>/buoys_csv_state/buoys_<short>_<instrument>.csv
2. The publisher (auswaves-buoys-csv-publish.py) merges all state files of a region into
   buoys_<region>.csv -- the only writer of that file.

The update is a port of MATLAB ``update_website_buoy_info.m``, but edits only the cells it
changes; every other byte (line endings, number formats, text) is kept as is:

  * row = the (last) row whose ``label`` equals the site name;
  * ``last_updated`` = newest row time (posix s, %d) -- only ever moves forward;
  * ``first_updated`` (if empty/NaN) = midnight UTC of the site's first text_archive day;
  * ``drifting`` > 0 -> ``Latitude`` / ``Longitude`` = newest position (%.4f).

Columns are found by their header label, not by position.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.auswaves import paths
from wavebuoy_nrt.auswaves.logs import format_local, now_local
from wavebuoy_nrt.auswaves.storage import atomic_write_bytes

STATE_COLUMNS = ["site", "last_updated", "latitude", "longitude", "written_at"]
LINE_BREAK_CHARS = chr(13) + chr(10)  # CR, LF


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


def read_states(region: str, local_root: Path | None = None) -> dict[str, list[dict]]:
    """All state files of a region -> {website_filename: [state rows]} (one row per site;
    if a site appears in several instrument files, the newest last_updated wins)."""
    state_dir = paths.buoys_state_dir(region, local_root)
    out: dict[str, dict[str, dict]] = {}
    for path in sorted(state_dir.glob("buoys_*_*.csv")):
        website_filename = path.stem.rsplit("_", 1)[0] + ".csv"   # buoys_wa_sofar -> buoys_wa.csv
        rows = out.setdefault(website_filename, {})
        for r in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
            r["instrument"] = path.stem.rsplit("_", 1)[1]
            old = rows.get(r["site"])
            if old is None or int(r["last_updated"]) > int(old["last_updated"]):
                rows[r["site"]] = r
    return {k: sorted(v.values(), key=lambda r: r["site"]) for k, v in out.items()}


@dataclass
class SiteChange:
    site: str
    changes: list[str] = field(default_factory=list)   # e.g. "last_updated 1795...->1795..."


@dataclass
class BuoysCsvUpdate:
    content: bytes
    changed: list[SiteChange] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    missing_labels: list[str] = field(default_factory=list)


def _is_empty(value: str) -> bool:
    return value.strip() in ("", "NaN", "nan")


def _as_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def apply_states(content: bytes, states: list[dict], first_updated: dict[str, int | None]) -> BuoysCsvUpdate:
    """Apply the state rows to the CSV text; returns the new bytes and what changed.

    ``first_updated``: site -> posix time of its first text_archive day (used only where
    the cell is empty).
    """
    text = content.decode("utf-8")
    lines = text.splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    col = {name.strip(): i for i, name in enumerate(header)}
    for needed in ("label", "last_updated", "first_updated", "drifting", "Latitude", "Longitude"):
        if needed not in col:
            raise KeyError(f"column {needed!r} not found in header")

    def split(line: str) -> tuple[list[str], str]:
        body = line.rstrip(LINE_BREAK_CHARS)
        return body.split(","), line[len(body):]

    rows_by_label: dict[str, int] = {}
    for i, line in enumerate(lines[1:], start=1):
        if line.strip():
            rows_by_label[split(line)[0][col["label"]]] = i   # last match wins (as MATLAB)

    result = BuoysCsvUpdate(content=b"")
    for st in states:
        site = st["site"]
        if site not in rows_by_label:
            result.missing_labels.append(site)
            continue
        i = rows_by_label[site]
        fields, ending = split(lines[i])
        change = SiteChange(site)

        new_last = int(st["last_updated"])
        old_last = _as_float(fields[col["last_updated"]])
        if old_last is None or new_last > old_last:
            change.changes.append(f"last_updated {fields[col['last_updated']]}->{new_last}")
            fields[col["last_updated"]] = "%d" % new_last

        if _is_empty(fields[col["first_updated"]]) and first_updated.get(site) is not None:
            change.changes.append(f"first_updated {fields[col['first_updated']] or 'empty'}->{first_updated[site]}")
            fields[col["first_updated"]] = "%d" % first_updated[site]

        drifting = _as_float(fields[col["drifting"]])
        if drifting is not None and drifting > 0 and st.get("latitude") and st.get("longitude"):
            lat, lon = "%.4f" % float(st["latitude"]), "%.4f" % float(st["longitude"])
            if (fields[col["Latitude"]], fields[col["Longitude"]]) != (lat, lon):
                change.changes.append(f"position -> {lat},{lon}")
                fields[col["Latitude"]], fields[col["Longitude"]] = lat, lon

        if change.changes:
            lines[i] = ",".join(fields) + ending
            result.changed.append(change)
        else:
            result.unchanged.append(site)

    result.content = "".join(lines).encode("utf-8")
    return result
