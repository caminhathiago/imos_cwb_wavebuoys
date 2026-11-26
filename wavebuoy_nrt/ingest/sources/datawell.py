"""Datawell DWR4 monthly CSV files written by the Datawell receiving software (Waves21).

Receiver layout: <datawell_datapath>/<datawell_name>/YYYY/MM/<datawell_name>{0xFxx}YYYY-MM.csv
(tab separated, no header, first column = unix time, one row per time step).

auswaves-datawell-raw.py copies every {0xFxx} file into raw_data/0xFxx/YYYY/MM/<site>_YYYYMMDD.csv;
everything downstream (AusWaves proc, alerts, AODN later) reads raw_data, never the receiver.

Raw tables keep every column of the file, in order. Columns used by the pipelines get a name
(positions as in MATLAB ``Process_Datawell_realtime_website.m`` /
``process_datawell_realtime_wave_temp_current.m`` / ``buoy_search_radius_and_alert.m``, 1-based);
all others are ``col<n>``. A ``timestamp`` column (ISO, UTC) is added first:

  0xF25 (spectrum synopsis)  1 time | 4 Hs (m) | 12 Tp (s) | 14 Dp (rad) | 15 DpSpr (rad)
  0xF80 (GPS position)       1 time | 3 lat (rad) | 4 lon (rad)
  0xF82 (current/temp)       1 time | 3 sensor id | 4 current speed (m/s) | 5 current
                             direction "to" (rad) | 6 speed std | 7 direction std (rad) |
                             11 water temperature (K) | 13 w (m/s) | 14 w std (m/s)
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

COLUMN_NAMES = {
    "0xF25": {1: "time", 4: "hs", 12: "tp", 14: "dp_rad", 15: "dpspr_rad"},
    "0xF80": {1: "time", 3: "lat_rad", 4: "lon_rad"},
    "0xF82": {1: "time", 3: "sensor_id", 4: "curr_speed", 5: "curr_dir_rad", 6: "curr_speed_std",
              7: "curr_dir_std_rad", 11: "temp_k", 13: "w", 14: "w_std"},
}
RAW_KEYS = ["time"]          # one row per time step in every file
TIME_COL = "timestamp"       # ISO column added for raw_data (archive_table / readers)

_FILE_RE = re.compile(r"^(?P<name>.+)\{(?P<code>0x[0-9A-Fa-f]+)\}(?P<y>\d{4})-(?P<m>\d{2})\.csv$")


def site_dir(datapath: str | Path, datawell_name: str) -> Path:
    return Path(datapath) / datawell_name


def month_dir(datapath: str | Path, datawell_name: str, year: int, month: int) -> Path:
    return site_dir(datapath, datawell_name) / f"{year:04d}" / f"{month:02d}"


def months_between(start: date | datetime, end: date | datetime) -> list[tuple[int, int]]:
    months, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def monthly_files(datapath: str | Path, datawell_name: str, year: int, month: int) -> dict[str, Path]:
    """{code: path} of the monthly CSV files present, e.g. {'0xF25': .../Dev_site{0xF25}2026-11.csv}."""
    folder = month_dir(datapath, datawell_name, year, month)
    out = {}
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            m = _FILE_RE.match(path.name)
            if m and m["name"] == datawell_name:
                out[m["code"]] = path
    return out


def read_monthly(path: Path, code: str) -> pd.DataFrame:
    """One receiver file -> raw table (timestamp + every column, named where known).

    Values are kept as the receiver wrote them (read as text, e.g. '0.0110000000000000',
    'NaN', hex codes); only NUL characters are removed (e.g. the 0xF82 sensor id is
    written as "F212A02<NUL>").
    """
    df = pd.read_csv(path, sep="\t", header=None, quotechar='"', dtype=str, keep_default_na=False)
    if df.empty:
        return df
    df = df.apply(lambda col: col.str.replace("\x00", "", regex=False))
    names = COLUMN_NAMES.get(code, {1: "time"})
    df.columns = [names.get(i + 1, f"col{i + 1}") for i in range(df.shape[1])]
    ts = pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True)
    df.insert(0, TIME_COL, ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return df


def with_time(raw: pd.DataFrame) -> pd.DataFrame:
    """raw_data table -> sorted by a parsed UTC '_t', one row per time."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    df["_t"] = pd.to_datetime(df[TIME_COL], utc=True)
    return df.drop_duplicates(subset="_t", keep="last").sort_values("_t").reset_index(drop=True)
