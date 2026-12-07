"""raw_data + qc (S3) -> AODN product tables, per instrument and month (internal names).

Bulk:      waves table  time, lat, lon, hsig, tp, tm, dp, dpspr, dm, dmspr, [hmax],
                        waves_qc, [position_qc]
           temp table   time, sst, surface_temp_qc            (own time axis: TIME_TEMP)
Spectral:  time, lat, lon, frequency (list), a1, b1, a2, b2, energy (lists), [position_qc]
           from raw_data/frequencyData: Sofar embedded; Datawell (written by datawell-raw when
           AUSWAVES_DATAWELL_SPECTRA is on; a1..b2 already in the Sofar convention)

Sources (flexible, see SOFAR_SOURCE): AODN gets Sofar *embedded* records only. Temperature:
Spotter surfaceTemp, else the smart-mooring sensor at position 1 (as AusWaves and the current
AODN pipeline); Datawell 0xF82; OMC none. Position: Sofar per wave record; Datawell 0xF80
nearest fix (<= 30 min; its position_qc is in the waves qc file); OMC DeployLat/DeployLon
(no position test).

Records without a position (lat/lon) are not written (drop_without_position).

Flags come from the qc/ files of the same records (waves_qc -> WAVE_quality_control,
surface_temp_qc -> TEMP_quality_control, position_qc -> WATCH_CIRCLE_flag); a record without
a QC row gets 2 (not evaluated), counted for the run report.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import load_raw
from wavebuoy_nrt.ingest.timematch import nearest_index, take
from wavebuoy_nrt.qc.qc import NOT_EVALUATED
from wavebuoy_nrt.qc.streams import attach_qc, load_qc

SOFAR_SOURCE = "embedded"  # AODN processing source for Sofar (hdr / embedded)
FLAG_COLUMNS = ("waves_qc", "surface_temp_qc", "position_qc")
KELVIN = 273.15


@dataclass
class Tables:
    waves: pd.DataFrame = field(default_factory=pd.DataFrame)
    temp: pd.DataFrame = field(default_factory=pd.DataFrame)
    missing_flags: int = 0  # records without a QC row (written as 2)


def _with_qc(
    storage: AusWavesStorage,
    site: Site,
    stream: str,
    source: str | None,
    days: list,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    raw = load_raw(storage, site.region, site.name, stream, source, days)

    if raw.empty:
        return raw

    raw = attach_qc(
        raw,
        load_qc(storage, site.region, site.name, stream, source, days),
        time_col,
        FLAG_COLUMNS,
    )
    raw["time"] = pd.to_datetime(raw[time_col], utc=True)

    return (
        raw.drop_duplicates(subset="time", keep="last")
        .sort_values("time")
        .reset_index(drop=True)
    )


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return (
        pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if col in df
        else np.full(len(df), np.nan)
    )


def _flags(df: pd.DataFrame, col: str) -> tuple[np.ndarray, int]:
    f = _num(df, col)
    missing = int(np.isnan(f).sum())

    return np.where(np.isnan(f), NOT_EVALUATED, f).astype(int), missing


def _clip(df: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return df[df["time"] >= start].reset_index(drop=True) if not df.empty else df


# =============================================================================
# bulk
# =============================================================================


def sofar_bulk(
    storage: AusWavesStorage, site: Site, days: list, start: pd.Timestamp
) -> Tables:
    w = _clip(_with_qc(storage, site, "waves", SOFAR_SOURCE, days), start)
    out = Tables()

    if w.empty:
        return out

    waves = pd.DataFrame(
        {
            "time": w["time"],
            "lat": _num(w, "latitude"),
            "lon": _num(w, "longitude"),
            "hsig": _num(w, "significantWaveHeight"),
            "tp": _num(w, "peakPeriod"),
            "tm": _num(w, "meanPeriod"),
            "dp": _num(w, "peakDirection"),
            "dpspr": _num(w, "peakDirectionalSpread"),
            "dm": _num(w, "meanDirection"),
            "dmspr": _num(w, "meanDirectionalSpread"),
        }
    )
    waves["waves_qc"], out.missing_flags = _flags(w, "waves_qc")

    if not site.is_drifter:
        waves["position_qc"], _ = _flags(w, "position_qc")

    out.waves = waves

    t = _clip(_with_qc(storage, site, "surfaceTemp", SOFAR_SOURCE, days), start)
    value_col = "degrees"

    if t.empty:  # smart mooring: sensor at position 1
        s = _with_qc(storage, site, "sensorData", None, days)

        if not s.empty and "unit_type" in s:
            s = s[
                (s["unit_type"] == "temperature")
                & (pd.to_numeric(s["sensorPosition"], errors="coerce") == 1)
            ]
            t, value_col = _clip(s.reset_index(drop=True), start), "value"

    if not t.empty:
        # as production
        t = t[(t["time"] >= waves["time"].min()) & (t["time"] <= waves["time"].max())]
        temp = pd.DataFrame({"time": t["time"].to_numpy(), "sst": _num(t, value_col)})
        temp["surface_temp_qc"], n = _flags(t, "surface_temp_qc")
        out.temp, out.missing_flags = temp, out.missing_flags + n

    return out


def datawell_bulk(
    storage: AusWavesStorage, site: Site, days: list, start: pd.Timestamp
) -> Tables:
    w = _clip(_with_qc(storage, site, "0xF25", None, days), start)
    out = Tables()

    if w.empty:
        return out

    waves = pd.DataFrame(
        {
            "time": w["time"],
            "hsig": _num(w, "hs"),
            "tp": _num(w, "tp"),
            "dp": np.rad2deg(_num(w, "dp_rad")),
            "dpspr": np.rad2deg(_num(w, "dpspr_rad")),
        }
    )
    waves["waves_qc"], out.missing_flags = _flags(w, "waves_qc")
    gps = load_raw(storage, site.region, site.name, "0xF80", None, days)

    if not gps.empty:
        gps = (
            gps.assign(time=pd.to_datetime(gps["timestamp"], utc=True))
            .drop_duplicates(subset="time", keep="last")
            .sort_values("time")
            .reset_index(drop=True)
        )
        gps = gps.assign(
            lat=np.rad2deg(_num(gps, "lat_rad")), lon=np.rad2deg(_num(gps, "lon_rad"))
        )

    idx = (
        nearest_index(waves["time"], gps["time"])
        if not gps.empty
        else np.full(len(waves), -1)
    )
    waves["lat"], waves["lon"] = take(gps, idx, "lat"), take(gps, idx, "lon")

    # position_qc is in the waves qc file (nearest 0xF80 fix, as here)
    if not site.is_drifter:
        waves["position_qc"], _ = _flags(w, "position_qc")

    out.waves = waves

    t = _clip(_with_qc(storage, site, "0xF82", None, days), start)

    if not t.empty:
        t = t[(t["time"] >= waves["time"].min()) & (t["time"] <= waves["time"].max())]
        temp = pd.DataFrame(
            {"time": t["time"].to_numpy(), "sst": _num(t, "temp_k") - KELVIN}
        )
        temp["surface_temp_qc"], n = _flags(t, "surface_temp_qc")
        out.temp, out.missing_flags = temp, out.missing_flags + n

    return out


def omc_bulk(
    storage: AusWavesStorage, site: Site, days: list, start: pd.Timestamp
) -> Tables:
    w = _clip(_with_qc(storage, site, "waves", None, days, time_col="time"), start)
    out = Tables()

    if w.empty:
        return out

    waves = pd.DataFrame(
        {
            "time": w["time"],
            "lat": site.deploy_lat,
            "lon": site.deploy_lon,
            "hsig": _num(w, "hs"),
            "tp": _num(w, "tp"),
            "tm": _num(w, "tm"),
            "dp": _num(w, "peak_direction"),
            "dm": _num(w, "mean_direction"),
            "hmax": _num(w, "hmax"),
        }
    )
    waves["waves_qc"], out.missing_flags = _flags(w, "waves_qc")
    out.waves = waves

    return out


BULK = {"sofar": sofar_bulk, "datawell": datawell_bulk, "omc": omc_bulk}


def drop_without_position(tables: Tables) -> int:
    """Records without lat / lon are not written (LATITUDE / LONGITUDE are required; e.g. a
    Datawell wave record with no 0xF80 fix within 30 min). Returns the number dropped.
    """
    w = tables.waves

    if w.empty or "lat" not in w:
        return 0

    ok = (
        pd.to_numeric(w["lat"], errors="coerce").notna()
        & pd.to_numeric(w["lon"], errors="coerce").notna()
    )
    tables.waves = w[ok].reset_index(drop=True)

    return int((~ok).sum())


# =============================================================================
# spectral
# =============================================================================


def _spectral(
    storage: AusWavesStorage,
    site: Site,
    days: list,
    start: pd.Timestamp,
    source: str | None,
    bulk_stream: str,
) -> Tables:
    """frequencyData of `source` -> one row per spectrum; position_qc from the bulk record of
    the same time (`bulk_stream`, same source)."""
    raw = load_raw(storage, site.region, site.name, "frequencyData", source, days)
    out = Tables()

    if raw.empty:
        return out

    raw["time"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = _clip(raw.drop_duplicates(subset=["time", "frequency"], keep="last"), start)

    if raw.empty:
        return out

    rows = []

    for t, g in raw.sort_values(["time", "frequency"]).groupby("time", sort=True):
        rows.append(
            {
                "time": t,
                "lat": float(pd.to_numeric(g["latitude"]).iloc[0]),
                "lon": float(pd.to_numeric(g["longitude"]).iloc[0]),
                "frequency": _num(g, "frequency"),
                "a1": _num(g, "a1"),
                "b1": _num(g, "b1"),
                "a2": _num(g, "a2"),
                "b2": _num(g, "b2"),
                "energy": _num(g, "varianceDensity"),
            }
        )

    spec = pd.DataFrame(rows)

    if not site.is_drifter:  # position flag of the bulk record of the same spectrum
        w = _with_qc(storage, site, bulk_stream, source, days)
        flags = (
            w.set_index("time")["position_qc"]
            if (not w.empty and "position_qc" in w)
            else pd.Series(dtype=float)
        )
        pos = spec["time"].map(flags).to_numpy(dtype=float)
        spec["position_qc"] = np.where(np.isnan(pos), NOT_EVALUATED, pos).astype(int)

    out.waves = spec

    return out


def sofar_spectral(
    storage: AusWavesStorage, site: Site, days: list, start: pd.Timestamp
) -> Tables:
    return _spectral(storage, site, days, start, SOFAR_SOURCE, "waves")


def datawell_spectral(
    storage: AusWavesStorage, site: Site, days: list, start: pd.Timestamp
) -> Tables:
    # 0xF20 and 0xF25 share their times; position_qc is in the 0xF25 qc file
    return _spectral(storage, site, days, start, None, "0xF25")


SPECTRAL = {"sofar": sofar_spectral, "datawell": datawell_spectral}
