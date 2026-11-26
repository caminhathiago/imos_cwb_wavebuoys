"""Latest known state of each buoy, read back from what the pipelines archived.

Used by auswaves-alerts.py. One reader per instrument, all returning ``BuoyStatus``:

  sofar     newest raw_data/waves record (hdr or embedded) -> time + position;
            newest raw_data/system record -> humidity / battery voltage
  omc       newest raw_data/waves record -> time (OMC sends no position)
  datawell  newest 0xF80 GPS fix in <datawell_datapath> (current + previous month)
            -> time + position; falls back to the newest 0xF25 record for the time
            (as MATLAB buoy_search_radius_and_alert.m; Datawell has no raw stage)

The archive readers take an AusWavesStorage; auswaves-alerts.py reads both S3 and the
local copy and keeps the newer status (``newer``), so a failed S3 write does not look
like a silent buoy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from wavebuoy_nrt.auswaves.metadata import Site
from wavebuoy_nrt.auswaves.raw import latest_raw_record
from wavebuoy_nrt.auswaves.sources import datawell
from wavebuoy_nrt.auswaves.storage import AusWavesStorage


@dataclass
class BuoyStatus:
    newest_time: pd.Timestamp | None = None   # newest data record (time-gap alert)
    lat: float | None = None                  # newest position (radius alert)
    lon: float | None = None
    position_time: pd.Timestamp | None = None
    humidity: float | None = None             # Sofar system data
    battery_voltage: float | None = None
    system_reported_at: str | None = None
    source: str = ""                          # where the values came from (for the log)


def newer(a: BuoyStatus, b: BuoyStatus) -> BuoyStatus:
    """Field-wise newest of two statuses of the same buoy (e.g. S3 vs local copy)."""
    def _later(x, y):
        return x if y is None or (x is not None and x >= y) else y

    out = BuoyStatus(newest_time=_later(a.newest_time, b.newest_time))
    pos = a if _later(a.position_time, b.position_time) == a.position_time and a.position_time is not None else b
    out.lat, out.lon, out.position_time = pos.lat, pos.lon, pos.position_time
    sys_src = a if (a.system_reported_at or "") >= (b.system_reported_at or "") else b
    out.humidity, out.battery_voltage, out.system_reported_at = \
        sys_src.humidity, sys_src.battery_voltage, sys_src.system_reported_at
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
    newest = latest_raw_record(storage, site.region, site.name, "waves", ["hdr", "embedded"], now.date())
    if newest:
        st.newest_time = newest["_time"]
        lat, lon = _float(newest.get("latitude")), _float(newest.get("longitude"))
        if lat is not None and lon is not None:
            st.lat, st.lon, st.position_time = lat, lon, newest["_time"]
    system = latest_raw_record(storage, site.region, site.name, "system", [None], now.date(),
                               time_col="reported_at")
    if system:
        st.humidity = _float(system.get("humidity"))
        st.battery_voltage = _float(system.get("batteryVoltage"))
        st.system_reported_at = str(system.get("reported_at"))
    return st


def omc_status(storage: AusWavesStorage, site: Site, now: datetime) -> BuoyStatus:
    st = BuoyStatus(source="raw_data/waves")
    newest = latest_raw_record(storage, site.region, site.name, "waves", [None], now.date(), time_col="time")
    if newest:
        st.newest_time = newest["_time"]
    return st


def datawell_status(site: Site, datapath: str, now: datetime) -> BuoyStatus:
    if not site.datawell_name:
        raise ValueError("no datawell_name in buoys_metadata.csv")
    if not datawell.site_dir(datapath, site.datawell_name).is_dir():
        raise FileNotFoundError(f"Datawell folder not found: {datawell.site_dir(datapath, site.datawell_name)}")
    months = datawell.months_between(now - timedelta(days=31), now)
    f80, _ = datawell.read_months(datapath, site.datawell_name, "F80", months)
    if not f80.empty:
        row = f80.iloc[-1]
        return BuoyStatus(newest_time=row["_t"], lat=float(np.rad2deg(row["lat_rad"])),
                          lon=float(np.rad2deg(row["lon_rad"])), position_time=row["_t"], source="0xF80")
    f25, _ = datawell.read_months(datapath, site.datawell_name, "F25", months)
    return BuoyStatus(newest_time=f25["_t"].iloc[-1] if not f25.empty else None, source="0xF25 (no 0xF80)")
