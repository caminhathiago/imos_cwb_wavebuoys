"""AODN product tables (one month) -> xarray Dataset -> netCDF bytes.

Variables, dtypes, encodings, CF time and attributes follow the current production writer
(wavebuoy_nrt/netcdf/writer.py), so files are comparable during the parallel run:

  bulk      TIME, LATITUDE(TIME), LONGITUDE(TIME), WSSH, WPPE, WPFM, WPDI, WPDS, SSWMD, WMDS,
            [WMXH], WAVE_quality_control, [WATCH_CIRCLE_flag]; [TIME_TEMP, TEMP,
            TEMP_quality_control]; timeSeries
  spectral  TIME, FREQUENCY, LATITUDE, LONGITUDE, A1, B1, A2, B2, ENERGY, [WATCH_CIRCLE_flag]

Optional variables (.env, global; missing / blank = on): AODN_WATCH_CIRCLE_FLAG = 0 leaves
out WATCH_CIRCLE_flag (bulk + spectral), AODN_TEMP = 0 leaves out TIME_TEMP / TEMP /
TEMP_quality_control (bulk) -- see variable_switches().

Only the summary QC flags are written. ``fingerprint`` hashes the content without the
attributes that change on every build (date_created, history), so an unchanged month is
neither rewritten nor re-delivered.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading

import numpy as np
import pandas as pd
import xarray as xr

from wavebuoy_nrt.aodn import metadata as M

AODN_NAMES = {
    "lat": "LATITUDE",
    "lon": "LONGITUDE",
    "hsig": "WSSH",
    "tp": "WPPE",
    "tm": "WPFM",
    "dp": "WPDI",
    "dpspr": "WPDS",
    "dm": "SSWMD",
    "dmspr": "WMDS",
    "hmax": "WMXH",
    "sst": "TEMP",
    "waves_qc": "WAVE_quality_control",
    "surface_temp_qc": "TEMP_quality_control",
    "position_qc": "WATCH_CIRCLE_flag",
    "a1": "A1",
    "b1": "B1",
    "a2": "A2",
    "b2": "B2",
    "energy": "ENERGY",
}
WAVE_VARS = ["hsig", "tp", "tm", "dp", "dpspr", "dm", "dmspr", "hmax"]

DTYPES = {  # in memory (production ncProcessor.DTYPES_*)
    "WSSH": np.float64,
    "WPPE": np.float32,
    "WPFM": np.float32,
    "WPDI": np.float32,
    "WPDS": np.float32,
    "SSWMD": np.float32,
    "WMDS": np.float32,
    "WMXH": np.float32,
    "TEMP": np.float32,
    "WAVE_quality_control": np.int8,
    "TEMP_quality_control": np.int8,
    "WATCH_CIRCLE_flag": np.int8,
    "LATITUDE": np.float64,
    "LONGITUDE": np.float64,
    "timeSeries": np.int16,
    "FREQUENCY": np.float32,
    "A1": np.float32,
    "B1": np.float32,
    "A2": np.float32,
    "B2": np.float32,
    "ENERGY": np.float32,
}
ENCODING = {  # on disk (production ncWriter.ENCODING_ENFORCEMENT_*)
    "bulk": {
        "TIME": {"_FillValue": np.nan},
        "TIME_TEMP": {"_FillValue": np.nan},
        **{
            v: {"dtype": np.float64}
            for v in (
                "WSSH",
                "WMXH",
                "WPPE",
                "WPFM",
                "WPDI",
                "WPDS",
                "SSWMD",
                "WMDS",
                "TEMP",
                "LATITUDE",
                "LONGITUDE",
            )
        },
        "WAVE_quality_control": {"dtype": np.int8},
        "TEMP_quality_control": {"dtype": np.int8},
        "WATCH_CIRCLE_flag": {"dtype": np.int8},
        "timeSeries": {"dtype": np.int16},
    },
    "spectral": {
        "TIME": {"dtype": np.float64, "_FillValue": None},
        "FREQUENCY": {"dtype": np.float32, "_FillValue": None},
        "LATITUDE": {"dtype": np.float64},
        "LONGITUDE": {"dtype": np.float64},
        **{v: {"dtype": np.float32} for v in ("A1", "B1", "A2", "B2", "ENERGY")},
        "timeSeries": {"dtype": np.int16},
        "WATCH_CIRCLE_flag": {"dtype": np.int8},
    },
}
VOLATILE_ATTRS = ("date_created", "history")
TIME_VALID_RANGE = (0.0, 90000.0)  # days since 1950 (as production)
EPOCH = pd.Timestamp("1950-01-01T00:00:00Z")


WATCH_CIRCLE_ENV = "AODN_WATCH_CIRCLE_FLAG"
TEMP_ENV = "AODN_TEMP"


def _switch(name: str) -> bool:
    """.env on/off switch: 0 / false / no / off = off; missing or blank = on."""
    value = (os.getenv(name) or "").strip().lower()

    return value not in ("0", "false", "no", "off")


def variable_switches() -> dict[str, bool]:
    """Optional netCDF variables: {"watch_circle": ..., "temperature": ...} from .env."""
    return {"watch_circle": _switch(WATCH_CIRCLE_ENV), "temperature": _switch(TEMP_ENV)}


def _days_since_1950(t: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(t, utc=True) - EPOCH) / pd.Timedelta(days=1)).to_numpy(
        dtype=np.float64
    )


def _var(values, name: str) -> np.ndarray:
    return np.asarray(values).astype(DTYPES.get(name, np.asarray(values).dtype))


def bulk_dataset(
    waves: pd.DataFrame,
    temp: pd.DataFrame,
    watch_circle: bool = True,
    temperature: bool = True,
) -> xr.Dataset:
    """``watch_circle`` / ``temperature`` False: WATCH_CIRCLE_flag / the TIME_TEMP, TEMP and
    TEMP_quality_control variables are left out."""
    present = [v for v in WAVE_VARS if v in waves and not waves[v].isna().all()]
    flags = ["waves_qc"] + (["position_qc"] if watch_circle else [])
    ds = xr.Dataset(
        coords={
            "TIME": ("TIME", _days_since_1950(waves["time"])),
            "LATITUDE": ("TIME", _var(waves["lat"], "LATITUDE")),
            "LONGITUDE": ("TIME", _var(waves["lon"], "LONGITUDE")),
        }
    )

    for v in present + [c for c in flags if c in waves]:
        ds[AODN_NAMES[v]] = ("TIME", _var(waves[v], AODN_NAMES[v]))

    if temperature and temp is not None and not temp.empty:
        ds = ds.assign_coords(TIME_TEMP=("TIME_TEMP", _days_since_1950(temp["time"])))
        ds["TEMP"] = ("TIME_TEMP", _var(temp["sst"], "TEMP"))
        ds["TEMP_quality_control"] = (
            "TIME_TEMP",
            _var(temp["surface_temp_qc"], "TEMP_quality_control"),
        )

    ds["timeSeries"] = ("timeSeries", np.array([1], dtype=np.int16))

    return ds


def spectral_dataset(spec: pd.DataFrame, watch_circle: bool = True) -> xr.Dataset:
    """``watch_circle`` False: WATCH_CIRCLE_flag is left out."""
    # as production: last spectrum's axis
    axis = np.asarray(spec["frequency"].iloc[-1], dtype=float)

    def on_axis(freqs, values):
        out = np.full(len(axis), np.nan)
        pos = np.searchsorted(axis, freqs)
        ok = (pos < len(axis)) & np.isclose(
            axis[np.minimum(pos, len(axis) - 1)], freqs, rtol=0, atol=1e-6
        )
        out[pos[ok]] = np.asarray(values)[ok]

        return out

    ds = xr.Dataset(
        coords={
            "TIME": ("TIME", _days_since_1950(spec["time"])),
            "FREQUENCY": ("FREQUENCY", axis.astype(np.float32)),
            "LATITUDE": ("TIME", _var(spec["lat"], "LATITUDE")),
            "LONGITUDE": ("TIME", _var(spec["lon"], "LONGITUDE")),
        }
    )

    for v in ("a1", "b1", "a2", "b2", "energy"):
        arr = np.vstack([on_axis(f, x) for f, x in zip(spec["frequency"], spec[v])])
        ds[AODN_NAMES[v]] = (("TIME", "FREQUENCY"), arr.astype(np.float32))

    if watch_circle and "position_qc" in spec:
        ds["WATCH_CIRCLE_flag"] = (
            "TIME",
            _var(spec["position_qc"], "WATCH_CIRCLE_flag"),
        )

    ds["timeSeries"] = ("timeSeries", np.array([1], dtype=np.int16))

    return ds


def assign_attributes(
    ds: xr.Dataset, product: str, global_attrs: dict, instrument: str | None = None
) -> xr.Dataset:
    template = M.attrs_template(product)["variables"]
    overrides = M.VARIABLE_OVERRIDES.get((product, instrument), {})

    for name in ds.variables:
        if name not in template:
            continue

        attrs = {**template[name], **overrides.get(name, {})}

        if "flag_values" in attrs:
            attrs["flag_values"] = np.int8(attrs["flag_values"])

        if name in ("TIME", "TIME_TEMP"):
            attrs["valid_min"], attrs["valid_max"] = map(np.float64, TIME_VALID_RANGE)
        elif "valid_min" in attrs and name != "timeSeries":
            # valid range in the on-disk type (else netCDF readers ignore it), as production
            t = np.dtype(
                ENCODING[product].get(name, {}).get("dtype", ds[name].dtype)
            ).type
            attrs["valid_min"], attrs["valid_max"] = t(attrs["valid_min"]), t(
                attrs["valid_max"]
            )

        ds[name].attrs = attrs

    t = pd.to_datetime(EPOCH + pd.to_timedelta(ds["TIME"].values, unit="D")).round("s")
    now = M.now_utc_str()
    ds.attrs = {
        **global_attrs,
        "time_coverage_start": t.min().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "time_coverage_end": t.max().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "geospatial_lat_min": float(np.nanmin(ds["LATITUDE"].values)),
        "geospatial_lat_max": float(np.nanmax(ds["LATITUDE"].values)),
        "geospatial_lon_min": float(np.nanmin(ds["LONGITUDE"].values)),
        "geospatial_lon_max": float(np.nanmax(ds["LONGITUDE"].values)),
        "date_created": now,
        "history": f"this file was created on: {now}",
    }

    return ds


def fingerprint(ds: xr.Dataset) -> str:
    """Content hash without date_created / history."""
    h = hashlib.sha1()

    for name in sorted(ds.variables):
        v = ds[name]
        h.update(name.encode())
        h.update(str(v.dtype).encode())
        h.update(np.ascontiguousarray(v.values).tobytes())
        h.update(
            repr(
                sorted((k, type(a).__name__, str(a)) for k, a in v.attrs.items())
            ).encode()
        )

    # type too: 50.0 float32 != float64
    h.update(
        repr(
            sorted(
                (k, type(a).__name__, str(a))
                for k, a in ds.attrs.items()
                if k not in VOLATILE_ATTRS
            )
        ).encode()
    )

    return h.hexdigest()[:16]


# The netCDF4/HDF5 C library is not safe to call from several threads at once: aodn-netcdf
# builds sites in threads, so files are written one at a time (a small part of the run).
_NETCDF_LOCK = threading.Lock()


def to_netcdf_bytes(ds: xr.Dataset, product: str) -> bytes:
    enc_rules = ENCODING[product]
    encoding = {v: dict(enc_rules.get(v, {})) for v in ds.variables}

    for (
        v
        # as production: no 'coordinates' attribute on the flag variables
    ) in ds.variables:
        if v.endswith("quality_control") or v.endswith("_flag"):
            ds[v].encoding["coordinates"] = None

    fd, tmp = tempfile.mkstemp(suffix=".nc")
    os.close(fd)

    try:
        with _NETCDF_LOCK:
            ds.to_netcdf(tmp, engine="netcdf4", encoding=encoding)

        with open(tmp, "rb") as fh:
            return fh.read()
    finally:
        os.remove(tmp)


def flag_counts(ds: xr.Dataset, name: str) -> str:
    if name not in ds:
        return ""

    vals, counts = np.unique(ds[name].values, return_counts=True)

    return "/".join(f"{int(v)}:{int(c)}" for v, c in zip(vals, counts))
