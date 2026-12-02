"""Datawell (0xF25 / 0xF80 / 0xF82) -> canonical AusWaves bulk table.

Follows MATLAB (batch_realtime.m, Datawell branch) with the agreed additions:

  hsig, tp            0xF25
  dp, dpspr           0xF25, radians -> degrees
  sst                 0xF82 water temperature, K -> degC
  curr_mag, curr_dir  0xF82 (m/s; direction "to", radians -> degrees)
  lat, lon            0xF80, radians -> degrees            (MATLAB wrote -9999)
  buoy_id             buoys_metadata.csv serial (e.g. Datawell-74089)

0xF82 and 0xF80 are matched to each 0xF25 time by exact time, else the nearest
record within 30 min (ties -> earlier). MATLAB matched temperature the same way but
paired currents by row index (only correct while 0xF25 and 0xF82 have the same
records); the time match gives the same values in that case and stays aligned otherwise.

Verified against MATLAB's Torbay_20261124.csv: identical except lat/lon.

Not available (written as -9999): Tm, Dm, DmSpr, sea/swell partitions, bottom
temperature, wind.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.ingest.timematch import nearest_index, take

KELVIN = 273.15


def build_bulk(
    site: Site,
    f25: pd.DataFrame,
    f80: pd.DataFrame,
    f82: pd.DataFrame,
    after: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Canonical rows for 0xF25 records newer than ``after``."""

    if f25.empty:
        return pd.DataFrame()

    waves = f25[f25["_t"] > after] if after is not None else f25

    if waves.empty:
        return pd.DataFrame()

    waves = waves.reset_index(drop=True)
    times = waves["_t"]

    out = pd.DataFrame({"time": times})
    out["site"] = site.name
    out["buoy_id"] = site.serial
    out["hsig"] = waves["hs"].astype(float)
    out["tp"] = waves["tp"].astype(float)
    out["dp"] = np.rad2deg(waves["dp_rad"].astype(float))
    out["dpspr"] = np.rad2deg(waves["dpspr_rad"].astype(float))
    out["qf_waves"] = waves["waves_qc"].astype(float) if "waves_qc" in waves else np.nan

    if not f82.empty:
        idx = nearest_index(times, f82["_t"])
        out["sst"] = take(f82, idx, "temp_k") - KELVIN
        out["qf_sst"] = take(f82, idx, "surface_temp_qc")
        out["curr_mag"] = take(f82, idx, "curr_speed")
        out["curr_dir"] = np.rad2deg(take(f82, idx, "curr_dir_rad"))

    if not f80.empty:
        idx = nearest_index(times, f80["_t"])
        out["lat"] = np.rad2deg(take(f80, idx, "lat_rad"))
        out["lon"] = np.rad2deg(take(f80, idx, "lon_rad"))

    return out
