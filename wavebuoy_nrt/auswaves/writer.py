"""AusWaves text_archive CSV writer -- byte-compatible with the MATLAB
``realtime_archive_text.m`` output (wavebuoy_tools).

Format, reproduced exactly (including its quirks):
  * header names as in MATLAB, odd spaces/typos kept (e.g. ' CurrmentMag (m/s)');
  * every line -- header included -- ends with ' \\n' (space + LF);
  * per-column printf formats ('%.2f', '%.1f' temperatures, '%d' flags, '%.4f' lat/lon);
  * directional parameters rounded MATLAB-style (half away from zero) before printing;
  * missing values written as -9999 in the column's format;
  * one file per UTC day: <site>_YYYYMMDD.csv.

The canonical in-memory table uses the column names in ``CANONICAL_COLUMNS``;
``time`` is a timezone-aware UTC timestamp (or anything ``pd.to_datetime(utc=True)`` accepts).
"""

from __future__ import annotations

import io
import math
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

FILL_VALUE = -9999

HEADER = (
    "Time (UNIX/UTC), Timestamp (UTC), Site, BuoyID, Hsig (m), Hsig_swell (m), Hsig_sea (m), Tp (s),"
    "Tm (s), Tm_swell (s), Tm_sea (s), Dp (deg), DpSpr (deg), Dm (deg), Dm_swell (deg), Dm_sea (deg), "
    "DmSpr (deg), DmSpr_swell (deg), DmSpr_sea (deg),"
    "QF_waves, SST (degC), QF_sst, Bottom Temp (degC), QF_bott_temp, WindSpeed (m/s), WindDirec (deg), "
    "CurrmentMag (m/s),"
    "CurrentDir (deg), Latitude (deg), Longitude (deg)"
)
LINE_END = " \n"

# (canonical column, printf format) in file order -- mirrors realtime_archive_text.m
COLUMN_FORMATS: list[tuple[str, str]] = [
    ("time", "%d"),
    ("timestamp", "%s"),
    ("site", "%s"),
    ("buoy_id", "%s"),
    ("hsig", "%.2f"),
    ("hsig_swell", "%.2f"),
    ("hsig_sea", "%.2f"),
    ("tp", "%.2f"),
    ("tm", "%.2f"),
    ("tm_swell", "%.2f"),
    ("tm_sea", "%.2f"),
    ("dp", "%.2f"),
    ("dpspr", "%.2f"),
    ("dm", "%.2f"),
    ("dm_swell", "%.2f"),
    ("dm_sea", "%.2f"),
    ("dmspr", "%.2f"),
    ("dmspr_swell", "%.2f"),
    ("dmspr_sea", "%.2f"),
    ("qf_waves", "%d"),
    ("sst", "%.1f"),
    ("qf_sst", "%d"),
    ("bott_temp", "%.1f"),
    ("qf_bott_temp", "%d"),
    ("wind_speed", "%.2f"),
    ("wind_dir", "%.2f"),
    ("curr_mag", "%.2f"),
    ("curr_dir", "%.2f"),
    ("lat", "%.4f"),
    ("lon", "%.4f"),
]
CANONICAL_COLUMNS = [c for c, _ in COLUMN_FORMATS]
# 'timestamp' is derived from 'time'; everything else must be supplied (or is filled)
INPUT_COLUMNS = [c for c in CANONICAL_COLUMNS if c != "timestamp"]

# MATLAB rounds these with round(x, 2) before fprintf
MATLAB_ROUNDED = {"dp", "dpspr", "dm", "dmspr"}

_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)

assert len(HEADER.split(",")) == len(
    COLUMN_FORMATS
), "header/format column count mismatch"


def matlab_round(x: float, n: int = 2) -> float:
    """MATLAB round(x, n): half away from zero, on the *decimal* value.

    e.g. 259.275 -> 259.28 (a binary x*100 gives 25927.4999..., which would round down).
    """
    d = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)

    return float(d)


def matlab_timestamp(ts: pd.Timestamp) -> str:
    """'24-Nov-2026 00:30:00' (locale independent)."""
    return f"{ts.day:02d}-{_MONTHS[ts.month - 1]}-{ts.year:04d} {ts:%H:%M:%S}"


def _is_missing(value) -> bool:
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _format_value(column: str, fmt: str, value) -> str:
    if fmt == "%s":
        return "" if _is_missing(value) else str(value)

    if _is_missing(value) or (isinstance(value, float) and math.isinf(value)):
        value = FILL_VALUE

    if fmt == "%d":
        return "%d" % int(round(float(value)))

    value = float(value)

    if column in MATLAB_ROUNDED and value != FILL_VALUE:
        value = matlab_round(value, 2)

    return fmt % value


def _prepare(data: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ("time", "site", "buoy_id") if c not in data.columns]

    if missing:
        raise KeyError(f"canonical data is missing required columns: {missing}")

    df = data.copy()

    for c in INPUT_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time", kind="stable").drop_duplicates(
        subset="time", keep="last"
    )

    return df


def format_rows(data: pd.DataFrame) -> list[tuple[int, str]]:
    """Canonical table -> [(unix_time, formatted line incl. line ending)], sorted by time."""
    df = _prepare(data)
    rows: list[tuple[int, str]] = []

    for rec in df.to_dict("records"):
        ts: pd.Timestamp = rec["time"]
        unix = int(ts.timestamp())
        rec = dict(rec, time=unix, timestamp=matlab_timestamp(ts))
        fields = [_format_value(col, fmt, rec.get(col)) for col, fmt in COLUMN_FORMATS]
        rows.append((unix, ",".join(fields) + LINE_END))

    return rows


def _existing_rows(existing: bytes | str | None) -> dict[int, str]:
    """Existing file lines keyed by unix time; lines are kept byte-for-byte."""

    if not existing:
        return {}

    text = existing.decode("utf-8") if isinstance(existing, bytes) else existing
    lines = text.splitlines(keepends=True)
    rows: dict[int, str] = {}

    for line in lines[1:]:  # skip header
        if not line.strip():
            continue

        rows[int(line.split(",", 1)[0])] = line

    return rows


FLAG_FIELDS = {c: i for i, (c, fmt) in enumerate(COLUMN_FORMATS) if c.startswith("qf_")}


def update_flag_fields(line: str, flags: dict[str, float]) -> str:
    """Replace only the QF_* fields of an existing line (all other bytes unchanged)."""
    body = line.rstrip("\r\n")
    end = line[len(body) :]
    fields = body.split(",")

    for col, value in flags.items():
        fields[FLAG_FIELDS[col]] = "%d" % int(round(float(value)))

    return ",".join(fields) + end


def render_daily_csv(
    new_data: pd.DataFrame,
    existing: bytes | str | None = None,
    flag_updates: dict[int, dict[str, float]] | None = None,
    drop: set[int] | None = None,
) -> tuple[bytes, int, int]:
    """Merge new canonical rows into one day's file content.

    Rows already in ``existing`` are kept untouched (same unix time -> existing wins), except
    their QF_* fields when ``flag_updates`` ({unix time: {qf column: flag}}) holds a different
    flag, and rows whose unix time is in ``drop`` (replaced by another record, e.g. an
    embedded record superseded by the HDR record of the same hour), which are removed.
    Returns (file bytes, rows added, rows whose flags changed).
    """
    rows = _existing_rows(existing)

    for unix in drop or ():
        rows.pop(unix, None)

    updated = 0

    for unix, flags in (flag_updates or {}).items():
        if unix in rows and flags:
            line = update_flag_fields(rows[unix], flags)

            if line != rows[unix]:
                rows[unix] = line
                updated += 1

    added = 0

    if new_data is not None and not new_data.empty:
        for unix, line in format_rows(new_data):
            if unix not in rows:
                rows[unix] = line
                added += 1

    body = "".join(rows[t] for t in sorted(rows))

    return (HEADER + LINE_END + body).encode("utf-8"), added, updated


def split_by_utc_day(data: pd.DataFrame) -> dict[date, pd.DataFrame]:
    """Group canonical rows by UTC calendar day (files are daily in UTC)."""
    df = data.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)

    return {d: g for d, g in df.groupby(df["time"].dt.date)}


def read_auswaves_csv(content: bytes | str) -> pd.DataFrame:
    """Parse an AusWaves CSV into the canonical table (columns by position, not by header text).

    ``time`` becomes a UTC timestamp; -9999 values are kept as-is (callers decide).
    """
    text = content.decode("utf-8") if isinstance(content, bytes) else content
    df = pd.read_csv(
        io.StringIO(text),
        header=0,
        names=CANONICAL_COLUMNS,
        index_col=False,
        dtype={"site": str, "buoy_id": str, "timestamp": str},
    )
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True)

    return df
