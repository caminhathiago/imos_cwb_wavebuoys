"""Sofar raw_data -> canonical AusWaves bulk table (see writer.CANONICAL_COLUMNS).

Source selection (HDR vs embedded), record by record, per stream: HDR records are
always used; an embedded record is used only when no HDR record lies within
+-30 min of it. HDR and embedded are *different* timestamps (HDR on the hour,
embedded on the half hour), so this gives a clean hourly series per buoy -- on the
hour where HDR is transmitted, on the half hour for embedded-only buoys -- with
embedded records filling genuine HDR gaps only. (MATLAB's whole-run rule could flip
between sources from one run to the next and interleave :00 and :30 rows.)
Wind is taken from the same source as each wave record.

Matching to the wave times (MATLAB ``realtime_archive_text.m``): wind by exact
time; temperature, partitions and currents by exact time, else the nearest record
within 30 min (ties -> the earlier record).

BuoyID: the raw ``spotter_id`` of each wave record (sofar-raw writes it), else the
buoys_metadata serial.

QC flags: auswaves-qc.py writes them per raw stream and source (qc/...); proc attaches them
to the raw tables (``waves_qc``, ``surface_temp_qc``, ``bottom_temp_qc`` columns) and they
travel with the value they belong to: QF_waves from the wave record, QF_sst / QF_bott_temp
from the matched temperature record.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.ingest.timematch import (
    MATCH_TOLERANCE,
    nearest_index as _nearest_index,
    take as _take,
    with_time as _with_time,
)

HDR_COVERAGE = pd.Timedelta(minutes=30)

RawTables = dict[tuple[str, str | None], pd.DataFrame]  # (stream, source) -> table


def choose_source(
    raw: RawTables, stream: str, keys: list[str] | None = None
) -> tuple[pd.DataFrame, str | None]:
    """HDR records + embedded records with no HDR record within +-30 min.

    Rows get a ``_source`` column; returns (table, sources used e.g. 'hdr', 'hdr+embedded').
    """
    keys = keys or ["_t"]
    hdr = _with_time(raw.get((stream, "hdr")))
    emb = _with_time(raw.get((stream, "embedded")))

    if not hdr.empty:
        hdr = hdr.drop_duplicates(subset=keys, keep="last").assign(_source="hdr")

    if not emb.empty:
        emb = emb.drop_duplicates(subset=keys, keep="last").assign(_source="embedded")

        if not hdr.empty:
            hdr_t = np.unique(
                hdr["_t"].to_numpy(dtype="datetime64[ns]").astype("int64")
            )
            emb_t = emb["_t"].to_numpy(dtype="datetime64[ns]").astype("int64")
            pos = np.searchsorted(hdr_t, emb_t)
            prev_gap = np.where(
                pos > 0, emb_t - hdr_t[np.maximum(pos - 1, 0)], np.iinfo("int64").max
            )
            next_gap = np.where(
                pos < len(hdr_t),
                hdr_t[np.minimum(pos, len(hdr_t) - 1)] - emb_t,
                np.iinfo("int64").max,
            )
            covered = np.minimum(prev_gap, next_gap) <= HDR_COVERAGE.value
            emb = emb[~covered]

    parts = [t for t in (hdr, emb) if not t.empty]

    if not parts:
        return pd.DataFrame(), None

    table = (
        pd.concat(parts, ignore_index=True)
        .sort_values("_t", kind="stable")
        .reset_index(drop=True)
    )

    return table, "+".join(s for s in ("hdr", "embedded") if s in set(table["_source"]))


PARTITION_COLUMNS = {
    "significantWaveHeight": "hsig",
    "meanPeriod": "tm",
    "meanDirection": "dm",
    "meanDirectionalSpread": "dmspr",
}


def pair_partitions(part: pd.DataFrame) -> pd.DataFrame:
    """partitionData rows (with '_t') -> one row per time: swell = lowest-frequency
    partition, sea = highest (times with fewer than 2 partitions are skipped)."""
    rows = []

    for t, g in part.groupby("_t", sort=True):
        g = g.sort_values("startFrequency")

        if len(g) < 2:
            continue

        swell, sea = g.iloc[0], g.iloc[-1]
        row = {"_t": t}

        for src, dst in PARTITION_COLUMNS.items():
            row[f"{dst}_swell"] = swell[src]
            row[f"{dst}_sea"] = sea[src]

        rows.append(row)

    return pd.DataFrame(rows)


def _flags(table: pd.DataFrame, column: str) -> np.ndarray:
    """QC flags attached to a raw table (see proc.attach_qc); NaN where there are none."""
    return (
        table[column].to_numpy(dtype=float)
        if column in table
        else np.full(len(table), np.nan)
    )


def _buoy_ids(waves: pd.DataFrame, site: Site) -> np.ndarray:
    """BuoyID per wave record: the raw ``spotter_id`` (the spotter the record was fetched
    for, e.g. a backfill of a swapped buoy), else the buoys_metadata serial (rows archived
    before the column existed)."""
    serial = np.full(len(waves), site.serial, dtype=object)

    if "spotter_id" not in waves:
        return serial

    ids = waves["spotter_id"].astype("string").str.strip()

    return np.where(
        ids.fillna("").ne("").to_numpy(), ids.to_numpy(dtype=object), serial
    )


def _sensor(raw: RawTables) -> pd.DataFrame:
    return _with_time(raw.get(("sensorData", None)))


def build_bulk(
    site: Site, raw: RawTables, after: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, dict]:
    """Canonical rows for wave records newer than ``after``; also returns the sources used."""
    waves, _ = choose_source(raw, "waves")

    if waves.empty:
        return pd.DataFrame(), {"waves": None}

    if after is not None:
        waves = waves[waves["_t"] > after]

    if waves.empty:
        return pd.DataFrame(), {"waves": None}

    waves = waves.reset_index(drop=True)
    times = waves["_t"]
    info = {
        "waves": "+".join(s for s in ("hdr", "embedded") if s in set(waves["_source"]))
    }

    out = pd.DataFrame(
        {
            "time": times,
            "site": site.name,
            "buoy_id": _buoy_ids(waves, site),
            "hsig": waves["significantWaveHeight"].to_numpy(dtype=float),
            "tp": waves["peakPeriod"].to_numpy(dtype=float),
            "tm": waves["meanPeriod"].to_numpy(dtype=float),
            "dp": waves["peakDirection"].to_numpy(dtype=float),
            "dpspr": waves["peakDirectionalSpread"].to_numpy(dtype=float),
            "dm": waves["meanDirection"].to_numpy(dtype=float),
            "dmspr": waves["meanDirectionalSpread"].to_numpy(dtype=float),
            "lat": (
                waves["latitude"].to_numpy(dtype=float)
                if "latitude" in waves
                else np.nan
            ),
            "lon": (
                waves["longitude"].to_numpy(dtype=float)
                if "longitude" in waves
                else np.nan
            ),
            "qf_waves": _flags(waves, "waves_qc"),
        }
    )

    # wind: same source as each wave record, exact time match
    speed = np.full(len(waves), np.nan)
    direction = np.full(len(waves), np.nan)
    wind_used = []

    for src in ("hdr", "embedded"):
        wind = _with_time(raw.get(("wind", src)))

        if wind.empty:
            continue

        w = wind.drop_duplicates(subset="_t", keep="last").set_index("_t")
        mask = (waves["_source"] == src).to_numpy()
        speed[mask] = times[mask].map(w["speed"]).to_numpy(dtype=float)
        direction[mask] = times[mask].map(w["direction"]).to_numpy(dtype=float)

        if mask.any():
            wind_used.append(src)

    if wind_used:
        out["wind_speed"] = speed
        out["wind_dir"] = direction
        info["wind"] = "+".join(wind_used)

    sensor = _sensor(raw)
    temps = (
        sensor[sensor["unit_type"] == "temperature"]
        if (not sensor.empty and "unit_type" in sensor)
        else pd.DataFrame()
    )

    # surface temperature: Spotter surfaceTemp, else smart-mooring sensor at position 1
    sst, sst_src = choose_source(raw, "surfaceTemp")

    if not sst.empty:
        idx = _nearest_index(times, sst["_t"], MATCH_TOLERANCE)
        out["sst"] = _take(sst, idx, "degrees")
        out["qf_sst"] = _take(sst, idx, "surface_temp_qc")
        info["sst"] = sst_src
    elif not temps.empty:
        surf = (
            temps[temps["sensorPosition"] == 1]
            .drop_duplicates(subset="_t", keep="last")
            .reset_index(drop=True)
        )
        idx = _nearest_index(times, surf["_t"], MATCH_TOLERANCE)
        out["sst"] = _take(surf, idx, "value")
        out["qf_sst"] = _take(surf, idx, "surface_temp_qc")
        info["sst"] = "sensorData"

    # bottom temperature: deepest smart-mooring sensor (only if there is more than one position)
    if not temps.empty and temps["sensorPosition"].max() > 1:
        bott = (
            temps[temps["sensorPosition"] == temps["sensorPosition"].max()]
            .drop_duplicates(subset="_t", keep="last")
            .reset_index(drop=True)
        )
        idx = _nearest_index(times, bott["_t"], MATCH_TOLERANCE)
        out["bott_temp"] = _take(bott, idx, "value")
        out["qf_bott_temp"] = _take(bott, idx, "bottom_temp_qc")
        info["bott_temp"] = "sensorData"

    # partitions: swell = lower-frequency partition, sea = higher
    part, part_src = choose_source(raw, "partitionData", keys=["_t", "partition"])

    if not part.empty:
        parts = pair_partitions(part)

        if not parts.empty:
            idx = _nearest_index(times, parts["_t"], MATCH_TOLERANCE)

            for col in [c for c in parts.columns if c != "_t"]:
                out[col] = _take(parts, idx, col)

            info["partitions"] = part_src

    # currents (smart mooring current meter): cm/s -> m/s, rad -> deg
    if not sensor.empty and "data_type_name" in sensor:
        names = sensor["data_type_name"].astype(str)
        speed = (
            sensor[names.str.contains("speed_mean")]
            .drop_duplicates(subset="_t", keep="last")
            .reset_index(drop=True)
        )
        direc = (
            sensor[names.str.contains("direction_circ_mean")]
            .drop_duplicates(subset="_t", keep="last")
            .reset_index(drop=True)
        )

        if not speed.empty:
            out["curr_mag"] = (
                _take(
                    speed, _nearest_index(times, speed["_t"], MATCH_TOLERANCE), "value"
                )
                / 100
            )
            info["current"] = "sensorData"

        if not direc.empty:
            out["curr_dir"] = np.rad2deg(
                _take(
                    direc, _nearest_index(times, direc["_t"], MATCH_TOLERANCE), "value"
                )
            )

    return out, info
