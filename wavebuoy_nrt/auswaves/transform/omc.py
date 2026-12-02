"""OMC raw_data -> canonical AusWaves bulk table (see writer.CANONICAL_COLUMNS).

There is no MATLAB equivalent (OMC buoys never went through wavebuoy_tools), so
the mapping follows the variable meanings:

  hsig = hs            tp = tp              tm = tm
  dp   = peak_direction                     dm = mean_direction
  hsig_sea / hsig_swell = hs_sea / hs_swell
  tm_sea / tm_swell     = tm_sea / tm_swell
  dm_sea / dm_swell     = mean_sea_direction / mean_swell_direction
  lat / lon             = DeployLat / DeployLon (buoys_metadata.csv; OMC sends no position)

Not available from OMC (written as -9999): DpSpr, DmSpr (and partitions), SST,
bottom temperature, wind, currents. hmax and the peak sea/swell values are kept in
raw_data only.
"""

from __future__ import annotations

import pandas as pd

from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.ingest.timematch import with_time

COLUMN_MAP = {
    "hs": "hsig",
    "tp": "tp",
    "tm": "tm",
    "peak_direction": "dp",
    "mean_direction": "dm",
    "hs_sea": "hsig_sea",
    "hs_swell": "hsig_swell",
    "tm_sea": "tm_sea",
    "tm_swell": "tm_swell",
    "mean_sea_direction": "dm_sea",
    "mean_swell_direction": "dm_swell",
}


def build_bulk(
    site: Site, waves: pd.DataFrame, after: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Canonical rows for OMC records newer than ``after``."""
    waves = with_time(waves, "time")

    if waves.empty:
        return pd.DataFrame()

    waves = waves.drop_duplicates(subset="_t", keep="last")

    if after is not None:
        waves = waves[waves["_t"] > after]

    if waves.empty:
        return pd.DataFrame()

    out = pd.DataFrame({"time": waves["_t"].to_numpy()})
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out["site"] = site.name
    out["buoy_id"] = site.serial

    for src, dst in COLUMN_MAP.items():
        out[dst] = (
            pd.to_numeric(waves[src], errors="coerce").to_numpy()
            if src in waves
            else float("nan")
        )

    out["qf_waves"] = (
        pd.to_numeric(waves["waves_qc"], errors="coerce").to_numpy()
        if "waves_qc" in waves
        else float("nan")
    )
    out["lat"] = site.deploy_lat
    out["lon"] = site.deploy_lon

    return out
