"""Latest known state of each buoy, read back from what the pipelines archived.

Used by auswaves-alerts.py. One reader per instrument (all from raw_data), returning ``BuoyStatus``:

  sofar     newest raw_data/waves record (hdr or embedded) -> time + position;
            newest raw_data/system record -> humidity / battery voltage;
            sofar_system_window: every raw_data/system record of a time window (the
            daily health summary)
  omc       newest raw_data/waves record -> time (OMC sends no position)
  datawell  newest raw_data/0xF80 GPS fix -> time + position (as MATLAB
            buoy_search_radius_and_alert.m); falls back to the newest 0xF25 record for the time

The archive readers take an AusWavesStorage; auswaves-alerts.py reads both S3 and the
local copy and keeps the newer status (``newer``), so a failed S3 write does not look
like a silent buoy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import latest_raw_record, load_raw
from wavebuoy_nrt.ingest.sources import datawell


@dataclass
class BuoyStatus:
    newest_time: pd.Timestamp | None = None  # newest data record (time-gap alert)
    lat: float | None = None  # newest position (radius alert)
    lon: float | None = None
    position_time: pd.Timestamp | None = None
    humidity: float | None = None  # Sofar system data
    battery_voltage: float | None = None
    system_reported_at: str | None = None
    source: str = ""  # where the values came from (for the log)


def newer(a: BuoyStatus, b: BuoyStatus) -> BuoyStatus:
    """Field-wise newest of two statuses of the same buoy (e.g. S3 vs local copy)."""

    def _later(x, y):
        return x if y is None or (x is not None and x >= y) else y

    out = BuoyStatus(newest_time=_later(a.newest_time, b.newest_time))
    pos = (
        a
        if _later(a.position_time, b.position_time) == a.position_time
        and a.position_time is not None
        else b
    )
    out.lat, out.lon, out.position_time = pos.lat, pos.lon, pos.position_time
    sys_src = a if (a.system_reported_at or "") >= (b.system_reported_at or "") else b
    out.humidity, out.battery_voltage, out.system_reported_at = (
        sys_src.humidity,
        sys_src.battery_voltage,
        sys_src.system_reported_at,
    )
    out.source = a.source if out.newest_time == a.newest_time else b.source

    return out


def _float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None

    return None if math.isnan(f) else f


def sofar_status(storage: AusWavesStorage, site: Site, now: datetime) -> BuoyStatus:
    st = BuoyStatus(source="raw_data/waves + raw_data/system")
    newest = latest_raw_record(
        storage, site.region, site.name, "waves", ["hdr", "embedded"], now.date()
    )

    if newest:
        st.newest_time = newest["_time"]
        lat, lon = _float(newest.get("latitude")), _float(newest.get("longitude"))

        if lat is not None and lon is not None:
            st.lat, st.lon, st.position_time = lat, lon, newest["_time"]

    system = latest_raw_record(
        storage,
        site.region,
        site.name,
        "system",
        [None],
        now.date(),
        time_col="reported_at",
    )

    if system:
        st.humidity = _float(system.get("humidity"))
        st.battery_voltage = _float(system.get("batteryVoltage"))
        st.system_reported_at = str(system.get("reported_at"))

    return st


SYSTEM_COLUMNS = {"humidity": "humidity", "batteryVoltage": "battery_voltage"}


def sofar_system_window(
    storages: list[AusWavesStorage],
    site: Site,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Sofar system records (raw_data/system) with start_utc <= reported_at < end_utc, from
    every storage (S3 and the local copy; duplicates dropped), sorted by time. Columns:
    reported_at (UTC), humidity, battery_voltage (NaN where missing)."""
    days = list(
        pd.date_range(start_utc.normalize(), end_utc.normalize(), freq="D").date
    )
    frames = [
        load_raw(storage, site.region, site.name, "system", None, days)
        for storage in storages
    ]
    frames = [f for f in frames if not f.empty and "reported_at" in f.columns]
    columns = ["reported_at", *SYSTEM_COLUMNS.values()]

    if not frames:
        return pd.DataFrame(columns=columns)

    df = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame(
        {"reported_at": pd.to_datetime(df["reported_at"], utc=True, errors="coerce")}
    )

    for src, dst in SYSTEM_COLUMNS.items():
        out[dst] = (
            pd.to_numeric(df[src], errors="coerce") if src in df.columns else math.nan
        )

    out = out[(out["reported_at"] >= start_utc) & (out["reported_at"] < end_utc)]

    return (
        out.drop_duplicates("reported_at")
        .sort_values("reported_at")
        .reset_index(drop=True)[columns]
    )


def omc_status(storage: AusWavesStorage, site: Site, now: datetime) -> BuoyStatus:
    st = BuoyStatus(source="raw_data/waves")
    newest = latest_raw_record(
        storage, site.region, site.name, "waves", [None], now.date(), time_col="time"
    )

    if newest:
        st.newest_time = newest["_time"]

    return st


def datawell_status(storage: AusWavesStorage, site: Site, now: datetime) -> BuoyStatus:
    fix = latest_raw_record(
        storage,
        site.region,
        site.name,
        "0xF80",
        [None],
        now.date(),
        time_col=datawell.TIME_COL,
    )

    if fix:
        lat, lon = _float(fix.get("lat_rad")), _float(fix.get("lon_rad"))
        st = BuoyStatus(newest_time=fix["_time"], source="raw_data/0xF80")

        if lat is not None and lon is not None:
            st.lat, st.lon, st.position_time = (
                float(np.rad2deg(lat)),
                float(np.rad2deg(lon)),
                fix["_time"],
            )

        return st

    waves = latest_raw_record(
        storage,
        site.region,
        site.name,
        "0xF25",
        [None],
        now.date(),
        time_col=datawell.TIME_COL,
    )

    return BuoyStatus(
        newest_time=waves["_time"] if waves else None,
        source="raw_data/0xF25 (no 0xF80)",
    )
