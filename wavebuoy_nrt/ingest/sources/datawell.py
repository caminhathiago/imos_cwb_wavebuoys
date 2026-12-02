"""Datawell DWR4 files written by the Datawell receiving software (Waves21).

Receiver layout (VM): <datawell_datapath>/<datawell_name>/YYYY/MM/ with monthly
<datawell_name>{0xFxx}YYYY-MM.csv files (tab separated, no header, first column = unix time,
one row per time step) and daily .dwtp files.

auswaves-datawell-raw.py copies every file of those folders, byte for byte, to
<region>/<name>/raw_data/YYYY/MM/ (S3 + local; ``name`` from buoys_metadata.csv, the receiver
folder is ``datawell_name``). Everything downstream (QC, AusWaves proc, alerts, AODN, MEM
plots) reads these copies through ``load_days`` / ``latest_record`` (used by
ingest.archive.load_raw / latest_raw_record for any 0xFxx stream), never the receiver.

Raw tables keep every column of the file, in order. Columns used by the pipelines get a name
(positions as in MATLAB ``Process_Datawell_realtime_website.m`` /
``process_datawell_realtime_wave_temp_current.m`` / ``buoy_search_radius_and_alert.m``, 1-based);
all others are ``col<n>``. A ``timestamp`` column (ISO, UTC) is added first:

  0xF20 (energy spectrum)    1 time | 4..103 energy density E(f) (m2/Hz)
  0xF21 (direction/spread)   1 time | 4..103 direction "from" theta(f) (rad) | 104..203 spread s(f) (rad)
  0xF25 (spectrum synopsis)  1 time | 4 Hs (m) | 12 Tp (s) | 14 Dp (rad) | 15 DpSpr (rad)
  0xF28 (2nd-order moments)  1 time | 4..103 m2(f) | 104..203 n2(f)
  0xF80 (GPS position)       1 time | 3 lat (rad) | 4 lon (rad)
  0xF82 (current/temp)       1 time | 3 sensor id | 4 current speed (m/s) | 5 current
                             direction "to" (rad) | 6 speed std | 7 direction std (rad) |
                             11 water temperature (K) | 13 w (m/s) | 14 w std (m/s)
"""

from __future__ import annotations

import io
import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from wavebuoy_nrt.core import paths

COLUMN_NAMES = {
    "0xF25": {1: "time", 4: "hs", 12: "tp", 14: "dp_rad", 15: "dpspr_rad"},
    "0xF80": {1: "time", 3: "lat_rad", 4: "lon_rad"},
    "0xF82": {
        1: "time",
        3: "sensor_id",
        4: "curr_speed",
        5: "curr_dir_rad",
        6: "curr_speed_std",
        7: "curr_dir_std_rad",
        11: "temp_k",
        13: "w",
        14: "w_std",
    },
}
RAW_KEYS = ["time"]  # one row per time step in every file
TIME_COL = "timestamp"  # ISO column added to the raw tables
N_FREQ = 100  # DWR4 spectral bins

_FILE_RE = re.compile(
    r"^(?P<name>.+)\{(?P<code>0x[0-9A-Fa-f]+)\}(?P<y>\d{4})-(?P<m>\d{2})\.csv$"
)
_CODE_RE = re.compile(r"^0x[0-9A-Fa-f]+$")


def is_code(stream: str) -> bool:
    """'0xF25' etc.: a Datawell file type (read from the monthly copies in raw_data/YYYY/MM)."""
    return bool(_CODE_RE.match(stream))


# =============================================================================
# receiver folder (VM)
# =============================================================================


def site_dir(datapath: str | Path, datawell_name: str) -> Path:
    return Path(datapath) / datawell_name


def month_dir(datapath: str | Path, datawell_name: str, year: int, month: int) -> Path:
    return site_dir(datapath, datawell_name) / f"{year:04d}" / f"{month:02d}"


def months_between(
    start: date | datetime, end: date | datetime
) -> list[tuple[int, int]]:
    months, y, m = [], start.year, start.month

    while (y, m) <= (end.year, end.month):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    return months


def receiver_files(
    datapath: str | Path, datawell_name: str, year: int, month: int
) -> list[Path]:
    """Every file of a receiver month folder (.csv and .dwtp), sorted; [] if the folder is missing."""
    folder = month_dir(datapath, datawell_name, year, month)

    return sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


# =============================================================================
# parsing
# =============================================================================


def read_monthly(content: bytes | Path, code: str) -> pd.DataFrame:
    """One monthly {0xFxx} file -> raw table (timestamp + every column, named where known).

    NUL characters are removed (e.g. the 0xF82 sensor id is written as "F212A02<NUL>");
    column types are inferred as pandas reads any raw CSV ('NaN' -> NaN, ids stay text).
    """

    if isinstance(content, Path):
        content = content.read_bytes()

    text = content.decode("utf-8", errors="replace").replace("\x00", "")
    df = pd.read_csv(
        io.StringIO(text),
        sep="\t",
        header=None,
        quotechar='"',
        dtype=str,
        keep_default_na=False,
    )

    if df.empty:
        return df

    names = COLUMN_NAMES.get(code, {1: "time"})
    df.columns = [names.get(i + 1, f"col{i + 1}") for i in range(df.shape[1])]
    ts = pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True)
    df.insert(0, TIME_COL, ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))

    return pd.read_csv(io.StringIO(df.to_csv(index=False)))  # same types as any raw CSV


def with_time(raw: pd.DataFrame) -> pd.DataFrame:
    """raw table -> sorted by a parsed UTC '_t', one row per time."""

    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df["_t"] = pd.to_datetime(df[TIME_COL], utc=True)

    return (
        df.drop_duplicates(subset="_t", keep="last")
        .sort_values("_t")
        .reset_index(drop=True)
    )


# =============================================================================
# archived copies (<region>/<site>/raw_data/YYYY/MM)
# =============================================================================


def archived_file(
    storage, region: str, site: str, code: str, year: int, month: int
) -> str | None:
    """relpath of the archived monthly {code} file of a month (any receiver name), or None."""

    for rp in storage.list_relpaths(
        paths.datawell_month_dir(region, site, year, month)
    ):
        m = _FILE_RE.match(rp.rsplit("/", 1)[-1])

        if m and m["code"].lower() == code.lower():
            return rp

    return None


def load_month(
    storage, region: str, site: str, code: str, year: int, month: int
) -> pd.DataFrame:
    rp = archived_file(storage, region, site, code, year, month)
    content = storage.read_bytes(rp) if rp else None

    return read_monthly(content, code) if content else pd.DataFrame()


def load_days(
    storage, region: str, site: str, code: str, days: list[date]
) -> pd.DataFrame:
    """Records of ``days`` (UTC) from the archived monthly files, each month read once."""

    if not days:
        return pd.DataFrame()

    wanted = {d.isoformat() for d in days}
    frames = []

    for y, m in sorted({(d.year, d.month) for d in days}):
        df = load_month(storage, region, site, code, y, m)

        if not df.empty:
            frames.append(df[df[TIME_COL].str[:10].isin(wanted)])

    frames = [f for f in frames if not f.empty]

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def latest_record(
    storage, region: str, site: str, code: str, today: date, months_back: int
) -> dict | None:
    """Newest archived record of ``code`` (newest month first), with a parsed '_time'."""
    y, m = today.year, today.month

    for _ in range(months_back + 1):
        df = load_month(storage, region, site, code, y, m)

        if not df.empty:
            t = pd.to_datetime(df[TIME_COL], utc=True)
            row = df.loc[t.idxmax()].to_dict()
            row["_time"] = t.max()

            return row

        y, m = (y - 1, 12) if m == 1 else (y, m - 1)

    return None


# =============================================================================
# spectra (MEM plots)
# =============================================================================


def dwr4_frequencies() -> np.ndarray:
    """DWR4 frequency bins (Datawell manual p. 25; MATLAB process_datawell_realtime_wave_temp_current.m)."""
    k = np.arange(N_FREQ)

    return np.where(
        k <= 46,
        0.025 + 0.005 * k,
        np.where(k <= 79, -0.20 + 0.010 * k, -0.98 + 0.020 * k),
    )


def _block(df: pd.DataFrame, first: int) -> np.ndarray:
    """File columns first..first+99 (1-based) as floats."""
    cols = [f"col{i}" for i in range(first, first + N_FREQ)]

    return df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def spectra(
    f20: pd.DataFrame, f21: pd.DataFrame, f28: pd.DataFrame, f25: pd.DataFrame
) -> pd.DataFrame:
    """Directional moments for the times present in all four files (MATLAB intersect):
    time, frequency, energy, a1, b1, a2, b2 (arrays per row), hsig, tp, dp (deg).

      a1, b1 = (1 - s^2/2) cos/sin(theta)
      a2 = m2 cos(2 theta) - n2 sin(2 theta);  b2 = m2 sin(2 theta) + n2 cos(2 theta)
      (theta = direction "from", radians -- as MATLAB process_datawell_realtime_wave_temp_current.m)
    """
    frames = [with_time(x) for x in (f20, f21, f28, f25)]

    if any(f.empty for f in frames):
        return pd.DataFrame()

    f20, f21, f28, f25 = (f.set_index("_t") for f in frames)
    times = (
        f20.index.intersection(f21.index)
        .intersection(f28.index)
        .intersection(f25.index)
    )

    if times.empty:
        return pd.DataFrame()

    f20, f21, f28, f25 = (f.loc[times] for f in (f20, f21, f28, f25))
    energy = _block(f20, 4)
    theta, s = _block(f21, 4), _block(f21, 104)
    m2, n2 = _block(f28, 4), _block(f28, 104)
    a1, b1 = (1 - s**2 / 2) * np.cos(theta), (1 - s**2 / 2) * np.sin(theta)
    a2 = m2 * np.cos(2 * theta) - n2 * np.sin(2 * theta)
    b2 = m2 * np.sin(2 * theta) + n2 * np.cos(2 * theta)
    freq = dwr4_frequencies()

    return pd.DataFrame(
        {
            "time": times,
            "frequency": [freq] * len(times),
            "energy": list(energy),
            "a1": list(a1),
            "b1": list(b1),
            "a2": list(a2),
            "b2": list(b2),
            "hsig": pd.to_numeric(f25["hs"], errors="coerce").to_numpy(),
            "tp": pd.to_numeric(f25["tp"], errors="coerce").to_numpy(),
            "dp": np.degrees(pd.to_numeric(f25["dp_rad"], errors="coerce").to_numpy()),
        }
    ).reset_index(drop=True)
