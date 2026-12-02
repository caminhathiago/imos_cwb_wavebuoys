"""QC per raw stream: raw_data tables -> internal-variable series -> qc/ files.

Every raw stream (and processing source) is qualified on its own, whatever the products
later use from it; the flags are archived next to raw_data with the same layout:

    raw_data/<stream>/[hdr|embedded/]YYYY/MM/<site>_YYYYMMDD.csv
    qc/<stream>/[hdr|embedded/]YYYY/MM/<site>_YYYYMMDD.csv

Datawell (raw_data = the receiver's monthly files): qc/waves/ (0xF25, with position_qc of
the nearest 0xF80 GPS fix within 30 min, as Sofar waves) and qc/sst/ (0xF82), daily files
as above (see paths.DATAWELL_QC_FOLDERS).

QC file columns (one row per raw timestamp):

    timestamp, processing_source, qc_config_id, qc_config_version,
    <group>_qc ...                         summaries (waves_qc -> QF_waves / WAVE_quality_control,
                                           surface_temp_qc -> QF_sst, bottom_temp_qc -> QF_bott_temp,
                                           sea_qc / swell_qc)
    position_qc                            watch circle (Sofar and Datawell waves; not OMC,
                                           not drifters); not part of waves_qc
    bulk_waves_qc                          (with sea/swell) waves_qc of the bulk record at that
                                           time; 4 fails sea_qc / swell_qc too
    <var>_qc, <var>_gross_range, <var>_rate_of_change, <var>_spike, <var>_mean_std, <var>_flat_line

Only the variables enabled in the site's qc config appear. A stream can hold several
independent series (sensorData: surface and bottom temperature sensors); each is qualified
on its own and the results are joined on time -- a variable without a record at that
time has empty cells.

Sofar partitions (partitionData) are matched to the bulk record (waves, same processing
source) at the same time, else the nearest within 30 min; OMC partitions are in the bulk
record itself.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd

from wavebuoy_nrt.auswaves.transform.sofar import pair_partitions
from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core import variables as V
from wavebuoy_nrt.ingest.timematch import nearest_index, take
from wavebuoy_nrt.qc import qc
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult

KELVIN = 273.15
META_COLUMNS = ["timestamp", "processing_source", "qc_config_id", "qc_config_version"]


@dataclass(frozen=True)
class QcStream:
    stream: str
    sources: tuple[str | None, ...]  # processing sources (None = unsourced stream)
    time_col: str
    # raw (with '_t') -> [time + variables]
    series: Callable[[pd.DataFrame], list[pd.DataFrame]]
    bulk_from: str | None = (
        None  # stream holding the bulk waves_qc (same source) for sea/swell
    )
    position_from: str | None = (
        None  # stream with the GPS fixes (nearest <= 30 min) for position_qc
    )


def _num(df: pd.DataFrame, col: str) -> np.ndarray:
    return (
        pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if col in df
        else np.full(len(df), np.nan)
    )


def _one_per_time(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.drop_duplicates(subset="_t", keep="last")
        .sort_values("_t")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------- sofar
def _sofar_waves(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    return [
        pd.DataFrame(
            {
                "time": raw["_t"],
                "hsig": _num(raw, "significantWaveHeight"),
                "tp": _num(raw, "peakPeriod"),
                "tm": _num(raw, "meanPeriod"),
                "dp": _num(raw, "peakDirection"),
                "dpspr": _num(raw, "peakDirectionalSpread"),
                "dm": _num(raw, "meanDirection"),
                "dmspr": _num(raw, "meanDirectionalSpread"),
                "lat": _num(raw, "latitude"),
                "lon": _num(raw, "longitude"),
            }
        )
    ]


def _sofar_surface_temp(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    return [pd.DataFrame({"time": raw["_t"], "sst": _num(raw, "degrees")})]


def _sofar_partitions(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = raw.drop_duplicates(subset=["_t", "partition"], keep="last")
    parts = pair_partitions(raw)

    if parts.empty:
        return []

    parts = parts.rename(columns={"_t": "time"})

    for c in parts.columns:
        if c != "time":
            parts[c] = pd.to_numeric(parts[c], errors="coerce")

    return [parts]


def _sofar_sensor(raw: pd.DataFrame) -> list[pd.DataFrame]:
    """Smart-mooring temperatures: position 1 = surface (sst), deepest position = bottom
    (only if there is more than one position) -- as in transform/sofar.py."""

    if "unit_type" not in raw or "sensorPosition" not in raw:
        return []

    temps = raw[raw["unit_type"] == "temperature"]

    if temps.empty:
        return []

    pos = pd.to_numeric(temps["sensorPosition"], errors="coerce")
    out = []
    surf = _one_per_time(temps[pos == 1])

    if not surf.empty:
        out.append(pd.DataFrame({"time": surf["_t"], "sst": _num(surf, "value")}))

    if pos.max() > 1:
        bott = _one_per_time(temps[pos == pos.max()])
        out.append(pd.DataFrame({"time": bott["_t"], "bott_temp": _num(bott, "value")}))

    return out


# ---------------------------------------------------------------- datawell
def _datawell_f25(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    return [
        pd.DataFrame(
            {
                "time": raw["_t"],
                "hsig": _num(raw, "hs"),
                "tp": _num(raw, "tp"),
                "dp": np.rad2deg(_num(raw, "dp_rad")),
                "dpspr": np.rad2deg(_num(raw, "dpspr_rad")),
            }
        )
    ]


def _datawell_f80(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    return [
        pd.DataFrame(
            {
                "time": raw["_t"],
                "lat": np.rad2deg(_num(raw, "lat_rad")),
                "lon": np.rad2deg(_num(raw, "lon_rad")),
            }
        )
    ]


def _datawell_f82(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    return [pd.DataFrame({"time": raw["_t"], "sst": _num(raw, "temp_k") - KELVIN})]


# ---------------------------------------------------------------- omc
_OMC = {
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


def _omc_waves(raw: pd.DataFrame) -> list[pd.DataFrame]:
    raw = _one_per_time(raw)
    out = pd.DataFrame({"time": raw["_t"]})

    for src, dst in _OMC.items():
        out[dst] = _num(raw, src)

    return [out]


HDR_EMB = ("hdr", "embedded")
STREAMS: dict[str, tuple[QcStream, ...]] = {
    "sofar": (
        QcStream("waves", HDR_EMB, "timestamp", _sofar_waves),
        QcStream("surfaceTemp", HDR_EMB, "timestamp", _sofar_surface_temp),
        QcStream(
            "partitionData", HDR_EMB, "timestamp", _sofar_partitions, bulk_from="waves"
        ),
        QcStream("sensorData", (None,), "timestamp", _sofar_sensor),
    ),
    "datawell": (
        # qc/waves
        QcStream("0xF25", (None,), "timestamp", _datawell_f25, position_from="0xF80"),
        QcStream("0xF82", (None,), "timestamp", _datawell_f82),  # qc/sst
    ),
    "omc": (QcStream("waves", (None,), "time", _omc_waves),),
}


# =============================================================================
# qualify
# =============================================================================


def _positions(gps_raw: pd.DataFrame | None, time_col: str) -> pd.DataFrame:
    """GPS raw table (Datawell 0xF80) -> time, lat, lon (degrees), sorted."""

    if gps_raw is None or gps_raw.empty or time_col not in gps_raw:
        return pd.DataFrame()

    gps = gps_raw.assign(_t=pd.to_datetime(gps_raw[time_col], utc=True))

    return _datawell_f80(gps)[0].dropna(subset=["lat", "lon"]).reset_index(drop=True)


def _with_positions(series: pd.DataFrame, gps: pd.DataFrame) -> pd.DataFrame:
    """lat / lon of the nearest GPS fix within 30 min (NaN if none) -> position_qc of the record."""
    idx = (
        nearest_index(series["time"], gps["time"])
        if not gps.empty
        else np.full(len(series), -1)
    )

    return series.assign(lat=take(gps, idx, "lat"), lon=take(gps, idx, "lon"))


def qualify(
    raw: pd.DataFrame,
    spec: QcStream,
    config: qc.QcConfig,
    source: str | None,
    bulk: pd.DataFrame | None = None,
    deployment: tuple | None = None,
    positions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Raw table of one stream/source -> QC table (META_COLUMNS + flags), one row per raw time.

    ``bulk``: the QC table of ``spec.bulk_from`` (same source), whose waves_qc is matched to
    each record (sea/swell). ``positions``: raw table of ``spec.position_from`` (GPS fixes),
    the nearest fix within 30 min is the record's position for position_qc. Empty if the stream
    has no data or none of its variables is enabled in ``config``. ``deployment`` = (DeployLat,
    DeployLon, DeployDepth, search_rad) for position_qc.
    """

    if raw is None or raw.empty or spec.time_col not in raw:
        return pd.DataFrame()

    raw = raw.copy()
    raw["_t"] = pd.to_datetime(raw[spec.time_col], utc=True)
    gps = _positions(positions, spec.time_col) if spec.position_from else None
    results = []

    for series in spec.series(raw):
        if gps is not None and "lat" not in series:
            series = _with_positions(series, gps)

        has_position = (
            config.position is not None and deployment is not None and "lat" in series
        )

        if not has_position and not any(
            v in config.thresholds for v in series.columns if v != "time"
        ):
            continue

        if bulk is not None and not bulk.empty and "waves_qc" in bulk:
            b = pd.DataFrame(
                {
                    "_t": bulk["_t"],
                    "waves_qc": pd.to_numeric(bulk["waves_qc"]).astype(float),
                }
            )
            b = b.dropna().sort_values("_t").reset_index(drop=True)
            series = series.copy()
            series["bulk_waves_qc"] = take(
                b, nearest_index(series["time"], b["_t"]), "waves_qc"
            )

        results.append(qc.run_qc(series, config, deployment))

    results = [r for r in results if len(r.columns) > 1]

    if not results:
        return pd.DataFrame()

    merged = results[0]

    for r in results[1:]:
        merged = merged.merge(r, on="time", how="outer")

    merged = merged.sort_values("time").reset_index(drop=True)
    flag_cols = [c for c in merged.columns if c != "time"]
    out = pd.DataFrame(
        {
            "timestamp": merged["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "processing_source": source or "",
            "qc_config_id": config.config_id,
            "qc_config_version": config.version,
        }
    )
    groups = [f"{g}_qc" for g in V.GROUPS if f"{g}_qc" in flag_cols]
    groups += [c for c in ("bulk_waves_qc", "position_qc") if c in flag_cols]

    for c in groups + [c for c in flag_cols if c not in groups]:
        out[c] = merged[c].astype("Int64")

    out["_t"] = merged["time"]

    return out


# =============================================================================
# qc files
# =============================================================================


def read_qc_file(
    storage: AusWavesStorage, relpath: str
) -> tuple[bytes | None, pd.DataFrame]:
    content = storage.read_bytes(relpath)

    if not content:
        return None, pd.DataFrame()

    df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)

    if not df.empty:
        df["_t"] = pd.to_datetime(df["timestamp"], utc=True)

    return content, df


def render_qc_file(
    new: pd.DataFrame, existing: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> bytes:
    """Existing rows outside [start, end] are kept (historical flags are not changed);
    rows inside are replaced by ``new``. Columns: union, META_COLUMNS first."""
    new_txt = new.drop(columns="_t").astype(str).replace({"<NA>": "", "nan": ""})
    new_txt["_t"] = new["_t"].to_numpy()

    if not existing.empty:
        keep = existing[(existing["_t"] < start) | (existing["_t"] > end)]
        merged = pd.concat([keep, new_txt], ignore_index=True)
    else:
        merged = new_txt

    merged = merged.sort_values("_t", kind="stable").drop_duplicates(
        subset="_t", keep="last"
    )
    cols = META_COLUMNS + [
        c for c in new_txt.columns if c not in META_COLUMNS and c != "_t"
    ]
    cols += [c for c in merged.columns if c not in cols and c != "_t"]
    buf = io.StringIO()
    merged.reindex(columns=cols).fillna("").to_csv(
        buf, index=False, lineterminator="\n"
    )

    return buf.getvalue().encode("utf-8")


def write_qc_days(
    storage: AusWavesStorage,
    region: str,
    site: str,
    stream: str,
    source: str | None,
    flags: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[list[WriteResult], int, int]:
    """Write the QC rows in [start, end] into their daily files; a file is only written
    when its content changes. Returns (write results, rows written, files unchanged)."""
    flags = flags[(flags["_t"] >= start) & (flags["_t"] <= end)]
    results, n_rows, unchanged = [], 0, 0

    for day, rows in flags.groupby(flags["_t"].dt.date):
        relpath = paths.qc_relpath(region, site, stream, day, source)
        content, existing = read_qc_file(storage, relpath)
        new_content = render_qc_file(rows, existing, start, end)

        if new_content == content:
            unchanged += 1
            storage.sync_local(relpath, content)
            continue

        results.append(storage.write_bytes(relpath, new_content))
        n_rows += len(rows)

    return results, n_rows, unchanged


def load_qc(
    storage: AusWavesStorage,
    region: str,
    site: str,
    stream: str,
    source: str | None,
    days: list[date],
) -> pd.DataFrame:
    """QC rows of the given days (with '_t'), for proc to attach to the raw tables."""
    frames = [
        read_qc_file(storage, paths.qc_relpath(region, site, stream, d, source))[1]
        for d in days
    ]
    frames = [f for f in frames if not f.empty]

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def attach_qc(
    raw: pd.DataFrame,
    flags: pd.DataFrame,
    time_col: str,
    columns: tuple[str, ...] = ("waves_qc", "surface_temp_qc", "bottom_temp_qc"),
) -> pd.DataFrame:
    """Copy of ``raw`` with the summary flag columns matched by time (NaN where no QC row)."""

    if raw is None or raw.empty:
        return raw

    out = raw.copy()
    # qc files store whole seconds; raw times can carry milliseconds (e.g. 06:26:14.800)
    t = pd.to_datetime(out[time_col], utc=True).dt.floor("s")

    if flags is None or flags.empty:
        return out

    f = flags.assign(_t=pd.to_datetime(flags["_t"], utc=True).dt.floor("s"))
    f = f.drop_duplicates(subset="_t", keep="last").set_index("_t")

    for c in columns:
        if c in f:
            out[c] = t.map(pd.to_numeric(f[c], errors="coerce")).to_numpy(dtype=float)

    return out
