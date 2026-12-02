"""The regional website buoy list, buoys_<region>.csv (e.g. wawaves/buoys_wa.csv).

1. State files (single writer each; S3 first + local backup, like the data): every proc
   script records, per site, the newest archived row -> <region>/buoys_csv_state/
   buoys_<short>_<instrument>.csv. A row only moves forward in time; an unreadable file is
   logged and rebuilt from the next proc run (every run re-offers each site's newest row).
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
from pathlib import PurePosixPath

import pandas as pd

import logging

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.logs import format_local, now_local
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult

logger = logging.getLogger(__name__)

STATE_COLUMNS = ["site", "last_updated", "latitude", "longitude", "written_at"]
LINE_BREAK_CHARS = chr(13) + chr(10)  # CR, LF


def _read_state(
    storage: AusWavesStorage, relpath: str, log
) -> tuple[pd.DataFrame, str]:
    """State rows (empty if missing or unreadable -> warning) and where they came from."""
    content, source = storage.read_state_bytes(relpath)

    if content is None:
        return pd.DataFrame(columns=STATE_COLUMNS), source

    try:
        state = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
        missing = [c for c in ("site", "last_updated") if c not in state]

        if missing:
            raise ValueError(f"columns missing: {missing}")

        int_ok = pd.to_numeric(state["last_updated"], errors="coerce").notna()

        return state[int_ok].reindex(columns=STATE_COLUMNS, fill_value=""), source
    except Exception as e:
        (log or logger).warning(
            f"buoys state {relpath} ({source}) unreadable, rebuilt from this run's "
            f"sites: {type(e).__name__}: {e}",
            extra={"error_type": "StateUnreadable"},
        )
        return pd.DataFrame(columns=STATE_COLUMNS), "unreadable"


def update_state(
    storage: AusWavesStorage,
    region: str,
    website_filename: str,
    instrument: str,
    updates: list[dict],
    log=None,
) -> tuple[str, int, WriteResult | None]:
    """Upsert rows {site, last_updated (posix s), latitude, longitude}: a site's row is
    replaced only by a newer last_updated. Written (S3 first, then local) only if a row
    changed, the file was unreadable, or it is not on S3 yet. Returns (relpath, rows
    changed, write result or None)."""
    relpath = paths.buoys_state_relpath(region, website_filename, instrument)
    state, source = _read_state(storage, relpath, log)

    written_at = format_local(now_local())
    rows = {r["site"]: r for r in state.to_dict("records")}
    changed = 0

    for u in updates:
        old = rows.get(u["site"])

        if old is not None and int(old["last_updated"]) >= int(u["last_updated"]):
            continue

        changed += 1
        rows[u["site"]] = {
            "site": u["site"],
            "last_updated": str(int(u["last_updated"])),
            "latitude": (
                "" if pd.isna(u.get("latitude")) else f"{float(u['latitude']):.6f}"
            ),
            "longitude": (
                "" if pd.isna(u.get("longitude")) else f"{float(u['longitude']):.6f}"
            ),
            "written_at": written_at,
        }

    must_write = (
        changed or source == "unreadable" or (source == "local" and not storage.dry_run)
    )

    if not rows or not must_write:
        return relpath, 0, None

    out = pd.DataFrame(
        sorted(rows.values(), key=lambda r: r["site"]), columns=STATE_COLUMNS
    )
    buf = io.StringIO()
    out.to_csv(buf, index=False, lineterminator="\n")

    return (
        relpath,
        changed,
        storage.write_bytes(relpath, buf.getvalue().encode("utf-8")),
    )


def state_relpaths(storage: AusWavesStorage, region: str) -> list[str]:
    """State files of a region: on S3 (or local in dry-run) plus any only in the local backup."""
    d = paths.buoys_state_dir_relpath(region)
    found = set(storage.list_relpaths(d))
    local_dir = paths.local_path(d, storage.local_root)

    if local_dir.exists():
        found |= {f"{d}{p.name}" for p in local_dir.glob("buoys_*_*.csv")}

    return sorted(
        rp
        for rp in found
        if PurePosixPath(rp).name.startswith("buoys_") and rp.endswith(".csv")
    )


def read_states(
    storage: AusWavesStorage, region: str, log=None
) -> dict[str, list[dict]]:
    """All state files of a region -> {website_filename: [state rows]} (one row per site;
    if a site appears in several instrument files, the newest last_updated wins). An
    unreadable file is skipped with a warning (its sites keep their current values)."""
    out: dict[str, dict[str, dict]] = {}

    for relpath in state_relpaths(storage, region):
        stem = PurePosixPath(relpath).stem
        # buoys_wa_sofar -> buoys_wa.csv
        website_filename = stem.rsplit("_", 1)[0] + ".csv"
        rows = out.setdefault(website_filename, {})
        state, _ = _read_state(storage, relpath, log)

        for r in state.to_dict("records"):
            r["instrument"] = stem.rsplit("_", 1)[1]
            old = rows.get(r["site"])

            if old is None or int(r["last_updated"]) > int(old["last_updated"]):
                rows[r["site"]] = r

    return {k: sorted(v.values(), key=lambda r: r["site"]) for k, v in out.items()}


@dataclass
class SiteChange:
    site: str
    # e.g. "last_updated 1795...->1795..."
    changes: list[str] = field(default_factory=list)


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


def apply_states(
    content: bytes, states: list[dict], first_updated: dict[str, int | None]
) -> BuoysCsvUpdate:
    """Apply the state rows to the CSV text; returns the new bytes and what changed.

    ``first_updated``: site -> posix time of its first text_archive day (used only where
    the cell is empty).
    """
    text = content.decode("utf-8")
    lines = text.splitlines(keepends=True)
    header = next(csv.reader([lines[0]]))
    col = {name.strip(): i for i, name in enumerate(header)}

    for needed in (
        "label",
        "last_updated",
        "first_updated",
        "drifting",
        "Latitude",
        "Longitude",
    ):
        if needed not in col:
            raise KeyError(f"column {needed!r} not found in header")

    def split(line: str) -> tuple[list[str], str]:
        body = line.rstrip(LINE_BREAK_CHARS)
        return body.split(","), line[len(body) :]

    rows_by_label: dict[str, int] = {}

    for i, line in enumerate(lines[1:], start=1):
        if line.strip():
            rows_by_label[split(line)[0][col["label"]]] = (
                i  # last match wins (as MATLAB)
            )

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
            change.changes.append(
                f"last_updated {fields[col['last_updated']]}->{new_last}"
            )
            fields[col["last_updated"]] = "%d" % new_last

        if (
            _is_empty(fields[col["first_updated"]])
            and first_updated.get(site) is not None
        ):
            change.changes.append(
                f"first_updated {fields[col['first_updated']] or 'empty'}->{first_updated[site]}"
            )
            fields[col["first_updated"]] = "%d" % first_updated[site]

        drifting = _as_float(fields[col["drifting"]])

        if (
            drifting is not None
            and drifting > 0
            and st.get("latitude")
            and st.get("longitude")
        ):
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
