"""Datawell DWR4 monthly CSV files written by the Datawell receiving software (Waves21).

Layout: <datawell_datapath>/<datawell_name>/YYYY/MM/<datawell_name>{0xFxx}YYYY-MM.csv
(tab separated, no header, first column = unix time). Only the files AusWaves uses
are read; the column positions follow MATLAB ``Process_Datawell_realtime_website.m``
/ ``process_datawell_realtime_wave_temp_current.m`` / ``buoy_search_radius_and_alert.m``
(1-based, as in the files):

  0xF25 (spectrum synopsis)  1 time | 4 Hs (m) | 12 Tp (s) | 14 Dp (rad) | 15 DpSpr (rad)
  0xF80 (GPS position)       1 time | 3 lat (rad) | 4 lon (rad)
  0xF82 (current/temp)       1 time | 3 sensor id | 4 current speed (m/s) | 5 current
                             direction "to" (rad) | 6 speed std | 7 direction std (rad) |
                             11 water temperature (K) | 13 w (m/s) | 14 w std (m/s)

Other columns are kept as ``col<n>``.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd

COLUMN_NAMES = {
    "F25": {1: "time", 4: "hs", 12: "tp", 14: "dp_rad", 15: "dpspr_rad"},
    "F80": {1: "time", 3: "lat_rad", 4: "lon_rad"},
    "F82": {1: "time", 3: "sensor_id", 4: "curr_speed", 5: "curr_dir_rad", 6: "curr_speed_std",
            7: "curr_dir_std_rad", 11: "temp_k", 13: "w", 14: "w_std"},
}


def site_dir(datapath: str | Path, datawell_name: str) -> Path:
    return Path(datapath) / datawell_name


def monthly_file(datapath: str | Path, datawell_name: str, code: str, year: int, month: int) -> Path:
    return site_dir(datapath, datawell_name) / f"{year:04d}" / f"{month:02d}" / \
        f"{datawell_name}{{0x{code}}}{year:04d}-{month:02d}.csv"


def months_between(start: date | datetime, end: date | datetime) -> list[tuple[int, int]]:
    months, y, m = [], start.year, start.month
    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def read_monthly(path: Path, code: str) -> pd.DataFrame:
    """One monthly file -> table with named columns and a UTC '_t'; empty if missing."""
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, sep="\t", header=None, quotechar='"')
    if df.empty:
        return df
    names = COLUMN_NAMES[code]
    df.columns = [names.get(i + 1, f"col{i + 1}") for i in range(df.shape[1])]
    df["_t"] = pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True)
    return df


def read_months(datapath: str | Path, datawell_name: str, code: str,
                months: list[tuple[int, int]]) -> tuple[pd.DataFrame, list[Path]]:
    """Concatenate several monthly files (sorted, de-duplicated by time); also returns
    the files that were missing."""
    frames, missing = [], []
    for y, m in months:
        path = monthly_file(datapath, datawell_name, code, y, m)
        df = read_monthly(path, code)
        if df.empty:
            missing.append(path)
        else:
            frames.append(df)
    if not frames:
        return pd.DataFrame(), missing
    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset="_t", keep="last")
    return df.sort_values("_t", kind="stable").reset_index(drop=True), missing
