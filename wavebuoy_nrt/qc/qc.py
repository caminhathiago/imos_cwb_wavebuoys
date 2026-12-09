"""QARTOD real-time QC of bulk wave parameters and temperatures (AusWaves and AODN).

Replaces the MATLAB website QC (``qaqc_uwa_waves_website.m``, flags 1/4) and supersedes the
AODN ``wavebuoy_nrt/qc/qcTests.py`` logic (kept unchanged for the current AODN scripts).

Flags (QARTOD): 1 pass, 2 not evaluated, 3 suspect, 4 fail, 9 missing.

Tests (thresholds from qc_config.csv, one ``config_id`` per site via buoys_metadata.csv
``qc_config_id``; a blank threshold disables that test -> 2):

  gross_range     waves manual test 19 / T&S manual: outside the fail limits ->
                  wave parameters with ``gross_range_fails_row`` = 1 (e.g. Hs, Tp): 4 and
                  every enabled parameter of the same group (waves / sea / swell) fails (4);
                  other wave parameters 3; temperatures 4;
                  outside the optional suspect limits -> 3
  rate_of_change  |x(n) - x(n-1)| > threshold -> waves 4 (waves test 20), temperatures 3
                  (T&S manual); first point or previous point too far away -> 2
  spike           |x(n-1) - (x(n) + x(n-2))/2| - |(x(n) - x(n-2))/2| > fail -> 4, > suspect -> 3
                  (T&S manual); evaluated for the
                  point *before* the newest, so the newest point is 2 until the next arrives
  mean_std        outside mean +- N std of the preceding window (trailing, real time; waves
                  test 15) -> 3; less than half the window covered -> 2
  flat_line       value unchanged (|difference| < tol, with a tiny float margin so a change of
                  exactly tol is never "unchanged") for >= suspect time -> 3, >= fail time -> 4
                  (NRT columns ``flat_line_*_nrt``, hours; the ``*_dm`` columns are delayed mode)

Directions are circular (differences wrapped, circular mean/std). Missing values (NaN or
-9999) get 9 in every column and are skipped as neighbours. Rate of change and spike are
not evaluated (2) across gaps longer than ``GAP_FACTOR`` x the series' median interval.

Position (``WATCH_CIRCLE`` row of the config; AODN WATCH_CIRCLE_flag):
  position_qc     geodesic distance of the reported position from DeployLat/DeployLon against a
                  watch circle R: buoys_metadata ``search_rad`` if set (and
                  watch_circle_use_search_rad = 1), else sqrt((m*depth)^2 - depth^2) + catenary +
                  error (m = mainline factor; config 1: 200 m at 30 m depth).
                  distance <= R -> 1, > R -> 3, > fail_factor x R -> 4; position missing -> 9;
                  no search_rad and no DeployDepth -> 2; drifters (DeployDepth 0) -> no column.
                  Not part of waves_qc (user decision).

Summaries:
  <var>_qc       worst test flag of the variable (4 > 3 > 1 > 2); 9 if the value is missing
  <group>_qc     worst <var>_qc of the group's enabled variables; in the wave groups (waves,
                 sea, swell) a missing enabled variable makes the row 4, in the temperature
                 groups 9
  bulk_waves_qc  (with sea/swell) the waves_qc of the bulk record at that time; a failed bulk
                 record (4 only) fails sea_qc and swell_qc too
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.core import variables as V

load_dotenv()

PASS, NOT_EVALUATED, SUSPECT, FAIL, MISSING = 1, 2, 3, 4, 9
FILL_VALUE = -9999.0
FLOAT_MARGIN = 1e-6  # flat line: |difference| < tol - margin
GAP_FACTOR = 2.0  # rate of change / spike: max neighbour distance = 2 x median interval
MEAN_STD_MIN_COVERAGE = 0.5
MEAN_STD_MIN_POINTS = 3

TESTS = ("gross_range", "rate_of_change", "spike", "mean_std", "flat_line")
# severity used to combine flags: 4 > 3 > 1 > 2 (QARTOD: "not evaluated" only if nothing passed)
_SEVERITY = {FAIL: 4, SUSPECT: 3, PASS: 2, NOT_EVALUATED: 1, MISSING: 0}
_BY_SEVERITY = {s: f for f, s in _SEVERITY.items()}


# =============================================================================
# configuration
# =============================================================================


@dataclass(frozen=True)
class Thresholds:
    variable: str
    gross_range_fail: tuple[float, float]
    gross_range_suspect: tuple[float, float] | None = None
    rate_of_change: float | None = None
    spike_fail: float | None = None
    spike_suspect: float | None = None
    mean_std_n: float | None = None
    mean_std_window_h: float | None = None
    flat_line_suspect_h: float | None = None
    flat_line_fail_h: float | None = None
    flat_line_tol: float | None = None
    fails_row: bool = False  # gross range failure fails the whole group (row)

    def lookback_hours(self) -> float:
        """Preceding data the tests need (mean/std window, flat-line fail time)."""
        return max(
            self.mean_std_window_h or 0,
            self.flat_line_fail_h or self.flat_line_suspect_h or 0,
        )


@dataclass(frozen=True)
class PositionThresholds:
    """Watch circle: search_rad (buoys_metadata) if set and enabled, else the depth formula
    sqrt((mainline_factor*depth)^2 - depth^2) + catenary + error. Suspect beyond the circle,
    fail beyond fail_factor x circle."""

    mainline_factor: float
    catenary_m: float
    error_m: float
    fail_factor: float
    use_search_rad: bool = True

    def radius_m(self, depth: float) -> float:
        mainline = self.mainline_factor * depth
        return float(np.sqrt(mainline**2 - depth**2) + self.catenary_m + self.error_m)

    def circle_m(self, depth: float | None, search_rad: float | None) -> float | None:
        """Suspect radius for a site (None if neither search_rad nor depth is known)."""

        if (
            self.use_search_rad
            and search_rad is not None
            and not np.isnan(search_rad)
            and search_rad > 0
        ):
            return float(search_rad)

        if depth is None or np.isnan(depth):
            return None

        return self.radius_m(depth)


@dataclass(frozen=True)
class QcConfig:
    config_id: int
    version: str  # short hash of this config's rows
    # internal variable name -> thresholds (enabled only)
    thresholds: dict[str, Thresholds]
    source: str
    position: PositionThresholds | None = (
        None  # WATCH_CIRCLE row (None = disabled / absent)
    )

    def lookback_hours(self) -> float:
        return max([t.lookback_hours() for t in self.thresholds.values()] + [0.0])


QC_CONFIG_ENV = "AUSWAVES_QC_CONFIG"
QC_CONFIG_S3_ENV = "AUSWAVES_QC_CONFIG_S3"


def default_qc_config_file() -> Path:
    """The qc config file the pipelines read, first match of:

    AUSWAVES_QC_CONFIG_S3  path under the S3 prefix (e.g. qc_config_dev.csv): the S3 copy
                           is the master, mirrored to <local root>/<path> like
                           buoys_metadata (core/metadata.py); S3 down -> last local copy
    AUSWAVES_QC_CONFIG     a local / network file
    METADATA_PATH/qc_config.csv
    """
    s3_relpath = (os.getenv(QC_CONFIG_S3_ENV) or "").strip().strip("/")

    if s3_relpath:
        from wavebuoy_nrt.core.metadata import _mirror_from_s3

        return _mirror_from_s3(s3_relpath, what="qc config")

    if os.getenv(QC_CONFIG_ENV):
        return Path(os.environ[QC_CONFIG_ENV])

    base = os.getenv("METADATA_PATH")

    if not base:
        raise EnvironmentError(
            f"none of {QC_CONFIG_S3_ENV}, {QC_CONFIG_ENV}, METADATA_PATH is set (see .env)"
        )

    return Path(base) / "qc_config.csv"


def _num(row: dict, col: str) -> float | None:
    v = row.get(col)

    if v is None or (isinstance(v, str) and not v.strip()):
        return None

    v = float(v)

    return None if np.isnan(v) else v


def _pair(row: dict, lo: str, hi: str, what: str) -> tuple[float, float] | None:
    a, b = _num(row, lo), _num(row, hi)

    if a is None and b is None:
        return None

    if a is None or b is None or a > b:
        raise ValueError(f"{what}: invalid limits {lo}={a} {hi}={b}")

    return a, b


@lru_cache(maxsize=None)
def load_qc_config(path: str | Path, config_id: int) -> QcConfig:
    """Enabled parameters of ``config_id`` keyed by internal variable name.

    Raises ValueError for an unknown config id, an unknown AODN code, a MATLAB name that
    does not match core/variables.py, or missing/invalid gross range limits.
    """
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = df[df["config_id"].str.strip() == str(int(config_id))]

    if rows.empty:
        raise ValueError(f"qc config_id {config_id} not found in {path}")

    version = hashlib.sha1(rows.to_csv(index=False).encode()).hexdigest()[:8]

    thresholds: dict[str, Thresholds] = {}
    position = None

    for row in rows.to_dict("records"):
        if str(row.get("enable_checks", "0")).strip() not in ("1", "1.0"):
            continue

        code = row["parameter"].strip()

        if code == "WATCH_CIRCLE":
            vals = {
                c: _num(row, c)
                for c in (
                    "watch_circle_mainline_factor",
                    "watch_circle_catenary_m",
                    "watch_circle_error_m",
                    "watch_circle_fail_factor",
                )
            }
            missing = [c for c, v in vals.items() if v is None]

            if missing:
                raise ValueError(
                    f"{path.name} config {config_id} WATCH_CIRCLE: missing {missing}"
                )

            use_sr = str(row.get("watch_circle_use_search_rad", "1")).strip() not in (
                "0",
                "0.0",
            )
            position = PositionThresholds(*vals.values(), use_search_rad=use_sr)
            continue

        try:
            var = V.from_aodn(code)
        except KeyError as e:
            raise ValueError(f"{path.name} config {config_id}: {e}") from None

        matlab = str(row.get("parameter_matlab", "")).strip()

        if matlab and var.matlab and matlab != var.matlab:
            raise ValueError(
                f"{path.name} config {config_id}: {code} parameter_matlab={matlab!r}, "
                f"expected {var.matlab!r}"
            )

        what = f"{path.name} config {config_id} {code}"
        fail = _pair(row, "gross_range_fail_min", "gross_range_fail_max", what)

        if fail is None:
            raise ValueError(
                f"{what}: gross_range_fail_min/max are required for enabled parameters"
            )

        thresholds[var.name] = Thresholds(
            variable=var.name,
            gross_range_fail=fail,
            gross_range_suspect=_pair(
                row, "gross_range_suspect_min", "gross_range_suspect_max", what
            ),
            rate_of_change=_num(row, "rate_of_change_threshold"),
            spike_fail=_num(row, "spike_test_roc"),
            spike_suspect=_num(row, "spike_test_suspect"),
            mean_std_n=_num(row, "mean_std_std"),
            mean_std_window_h=_num(row, "mean_std_time_window"),
            flat_line_suspect_h=_num(row, "flat_line_suspect_time_nrt"),
            flat_line_fail_h=_num(row, "flat_line_fail_time_nrt"),
            flat_line_tol=_num(row, "flat_line_tol_nrt"),
            fails_row=str(row.get("gross_range_fails_row", "")).strip() in ("1", "1.0"),
        )

    return QcConfig(int(config_id), version, thresholds, str(path), position)


# =============================================================================
# helpers
# =============================================================================


def _wrap(d: np.ndarray) -> np.ndarray:
    """Angle differences (deg) -> [-180, 180)."""
    return (d + 180.0) % 360.0 - 180.0


def _diff(a: np.ndarray, b: np.ndarray, circular: bool) -> np.ndarray:
    return _wrap(a - b) if circular else a - b


def _hours(ns: np.ndarray) -> np.ndarray:
    return ns / 3.6e12


def max_gap_ns(times_ns: np.ndarray) -> float | None:
    """GAP_FACTOR x the median interval of the series (None if < 2 points)."""

    if len(times_ns) < 2:
        return None

    return GAP_FACTOR * float(np.median(np.diff(times_ns)))


# Every test takes the *valid* points only (no NaN), sorted by time, and returns one flag per point.


def gross_range(
    x: np.ndarray,
    fail: tuple[float, float],
    suspect: tuple[float, float] | None,
    fail_flag: int,
) -> np.ndarray:
    flags = np.full(len(x), PASS, dtype=int)

    if suspect is not None:
        flags[(x < suspect[0]) | (x > suspect[1])] = SUSPECT

    flags[(x < fail[0]) | (x > fail[1])] = fail_flag

    return flags


def rate_of_change(
    x: np.ndarray,
    t: np.ndarray,
    threshold: float | None,
    circular: bool,
    flag: int,
    max_gap: float | None,
) -> np.ndarray:
    flags = np.full(len(x), NOT_EVALUATED, dtype=int)

    if threshold is None or len(x) < 2 or max_gap is None:
        return flags

    step = np.abs(_diff(x[1:], x[:-1], circular))
    close = np.diff(t) <= max_gap
    flags[1:] = np.where(close, np.where(step > threshold, flag, PASS), NOT_EVALUATED)

    return flags


def spike(
    x: np.ndarray,
    t: np.ndarray,
    fail: float | None,
    suspect: float | None,
    circular: bool,
    max_gap: float | None,
) -> np.ndarray:
    """QARTOD spike (T&S manual v2): point n-1 against its neighbours n-2 and n,
    SPK = |x(n-1) - (x(n) + x(n-2)) / 2| - |(x(n) - x(n-2)) / 2|
    (the second term keeps a steady trend and the neighbours of a spike from being flagged).
    """
    flags = np.full(len(x), NOT_EVALUATED, dtype=int)

    if (fail is None and suspect is None) or len(x) < 3 or max_gap is None:
        return flags

    a = _diff(x[1:-1], x[:-2], circular)  # x(n-1) - x(n-2)
    b = _diff(x[2:], x[:-2], circular)  # x(n)   - x(n-2)
    spk = np.abs(_wrap(a - b / 2) if circular else a - b / 2) - np.abs(b / 2)
    close = (np.diff(t)[:-1] <= max_gap) & (np.diff(t)[1:] <= max_gap)
    mid = np.full(len(spk), PASS, dtype=int)

    if suspect is not None:
        mid[spk > suspect] = SUSPECT

    if fail is not None:
        mid[spk > fail] = FAIL

    flags[1:-1] = np.where(close, mid, NOT_EVALUATED)

    return flags


def mean_std(
    x: np.ndarray,
    t: np.ndarray,
    n_std: float | None,
    window_h: float | None,
    circular: bool,
) -> np.ndarray:
    """Each point against mean +- n_std * std of the points in [t - window, t)."""
    flags = np.full(len(x), NOT_EVALUATED, dtype=int)

    if n_std is None or not window_h or len(x) < MEAN_STD_MIN_POINTS + 1:
        return flags

    window = window_h * 3.6e12
    start = np.searchsorted(t, t - window, side="left")
    count = np.arange(len(x)) - start  # points before i in the window
    median_dt = float(np.median(np.diff(t)))
    expected = window / median_dt if median_dt > 0 else np.inf
    enough = (count >= MEAN_STD_MIN_POINTS) & (
        count >= MEAN_STD_MIN_COVERAGE * expected
    )

    def windowed_sum(v):
        c = np.concatenate([[0.0], np.cumsum(v)])
        return c[np.arange(len(x))] - c[start]  # sum over [start, i)

    n = np.maximum(count, 1).astype(float)

    if circular:
        rad = np.deg2rad(x)
        s, c = windowed_sum(np.sin(rad)) / n, windowed_sum(np.cos(rad)) / n
        mean = np.rad2deg(np.arctan2(s, c))
        r = np.clip(np.hypot(s, c), 1e-12, 1.0)
        std = np.rad2deg(np.sqrt(-2.0 * np.log(r)))
        dev = np.abs(_wrap(x - mean))
    else:
        s1, s2 = windowed_sum(x), windowed_sum(x * x)
        mean = s1 / n
        var = np.maximum(s2 - n * mean * mean, 0.0) / np.maximum(n - 1, 1)  # ddof = 1
        std = np.sqrt(var)
        dev = np.abs(x - mean)

    flags[enough] = np.where(dev[enough] > n_std * std[enough], SUSPECT, PASS)

    return flags


def flat_line(
    x: np.ndarray,
    t: np.ndarray,
    suspect_h: float | None,
    fail_h: float | None,
    tol: float | None,
) -> np.ndarray:
    """How long the value has stayed within ``tol`` of the current one (consecutive points)."""
    flags = np.full(len(x), NOT_EVALUATED, dtype=int)

    if tol is None or (suspect_h is None and fail_h is None) or len(x) < 2:
        return flags

    eps = tol - FLOAT_MARGIN

    for i in range(1, len(x)):
        j = i

        while j > 0 and abs(x[i] - x[j - 1]) < eps:
            j -= 1

        flat_h = _hours(t[i] - t[j])
        f = PASS

        if suspect_h is not None and flat_h >= suspect_h:
            f = SUSPECT

        if fail_h is not None and flat_h >= fail_h:
            f = FAIL

        flags[i] = f

    flags[0] = NOT_EVALUATED

    return flags


_SEV_OF = np.zeros(10, dtype=int)
for _f, _s in _SEVERITY.items():
    _SEV_OF[_f] = _s
_FLAG_OF = np.array([_BY_SEVERITY[s] for s in range(len(_BY_SEVERITY))], dtype=int)


def worst(flag_arrays: list[np.ndarray]) -> np.ndarray:
    """Combine flags: 4 > 3 > 1 > 2 > 9."""
    stacked = np.stack([np.asarray(f, dtype=int) for f in flag_arrays])

    return _FLAG_OF[np.max(_SEV_OF[stacked], axis=0)]


# =============================================================================
# run
# =============================================================================


def _gross_range_fail_flag(var: V.Variable, th: Thresholds) -> int:
    if var.group in V.WAVE_GROUPS:  # waves test 19: row-failing parameters 4, others 3
        return FAIL if th.fails_row else SUSPECT

    return FAIL


def _rate_of_change_flag(var: V.Variable) -> int:
    return FAIL if var.group in V.WAVE_GROUPS else SUSPECT


def qc_variable(values, times, th: Thresholds) -> dict[str, np.ndarray]:
    """Per-test flags + ``qc`` for one variable series (times: UTC timestamps, sorted)."""
    var = V.get(th.variable)
    x_all = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x_all[x_all == FILL_VALUE] = np.nan
    t_all = (
        pd.to_datetime(pd.Series(times), utc=True)
        .to_numpy(dtype="datetime64[ns]")
        .astype("int64")
    )
    valid = ~np.isnan(x_all)
    x, t = x_all[valid], t_all[valid]
    gap = max_gap_ns(t)

    per_test = {
        "gross_range": gross_range(
            x,
            th.gross_range_fail,
            th.gross_range_suspect,
            _gross_range_fail_flag(var, th),
        ),
        "rate_of_change": rate_of_change(
            x, t, th.rate_of_change, var.circular, _rate_of_change_flag(var), gap
        ),
        "spike": spike(x, t, th.spike_fail, th.spike_suspect, var.circular, gap),
        "mean_std": mean_std(x, t, th.mean_std_n, th.mean_std_window_h, var.circular),
        "flat_line": flat_line(
            x, t, th.flat_line_suspect_h, th.flat_line_fail_h, th.flat_line_tol
        ),
    }
    out = {}

    for name, f in per_test.items():
        full = np.full(len(x_all), MISSING, dtype=int)
        full[valid] = f
        out[name] = full

    out["qc"] = worst([out[n] for n in TESTS])
    out["qc"][~valid] = MISSING

    return out


Deployment = tuple  # (DeployLat, DeployLon, DeployDepth, search_rad); depth 0 = drifter


def position_test(
    lat, lon, deployment: Deployment, p: PositionThresholds
) -> np.ndarray:
    """Watch-circle flags for positions (deg) against the site's deployment."""
    from pyproj import Geod

    lat = pd.to_numeric(pd.Series(lat), errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(pd.Series(lon), errors="coerce").to_numpy(dtype=float)
    dlat, dlon, depth, search_rad = (tuple(deployment) + (None,) * 4)[:4]
    flags = np.full(len(lat), NOT_EVALUATED, dtype=int)
    valid = ~(np.isnan(lat) | np.isnan(lon) | (lat == FILL_VALUE) | (lon == FILL_VALUE))
    radius = p.circle_m(depth, search_rad)

    if radius is None or dlat is None or dlon is None:
        flags[~valid] = MISSING
        return flags

    dist = np.full(len(lat), np.nan)

    if valid.any():
        _, _, d = Geod(ellps="WGS84").inv(
            np.full(valid.sum(), dlon),
            np.full(valid.sum(), dlat),
            lon[valid],
            lat[valid],
        )
        dist[valid] = d

    flags[valid] = np.where(
        dist[valid] > p.fail_factor * radius,
        FAIL,
        np.where(dist[valid] > radius, SUSPECT, PASS),
    )
    flags[~valid] = MISSING

    return flags


def run_qc(
    table: pd.DataFrame, config: QcConfig, deployment: Deployment | None = None
) -> pd.DataFrame:
    """QC one series table (``time`` + internal variable columns, one row per time).

    Returns ``time`` + ``<group>_qc`` summaries (+ ``bulk_waves_qc`` with sea/swell) + per
    enabled variable ``<var>_qc`` and ``<var>_<test>`` columns. Variables of the table that
    are not enabled are ignored. An optional ``bulk_waves_qc`` column in ``table`` gives the
    waves_qc of the matching bulk record (Sofar: partitions come from another stream);
    without it, the table's own waves_qc is used (OMC: bulk and partitions in one record).
    ``lat`` / ``lon`` columns + ``deployment`` (DeployLat, DeployLon, DeployDepth, search_rad) -> position_qc
    (skipped for drifters, DeployDepth 0).
    """
    table = table.sort_values("time", kind="stable").reset_index(drop=True)
    enabled = [v for v in config.thresholds if v in table.columns]
    out = pd.DataFrame({"time": table["time"]})

    if (
        config.position is not None
        and deployment is not None
        and "lat" in table
        and "lon" in table
        and deployment[2] != 0
    ):
        out["position_qc"] = position_test(
            table["lat"], table["lon"], deployment, config.position
        )

    if not enabled:
        return out

    results = {
        v: qc_variable(table[v], table["time"], config.thresholds[v]) for v in enabled
    }

    groups: dict[str, list[str]] = {}

    for v in enabled:
        groups.setdefault(V.get(v).group, []).append(v)

    # QARTOD waves test 19 (+ Tp, user decision): a row-failing parameter out of range
    # fails every enabled parameter of its group
    for members in groups.values():
        row_failers = [v for v in members if config.thresholds[v].fails_row]

        if not row_failers:
            continue

        row_fail = np.any(
            [results[v]["gross_range"] == FAIL for v in row_failers], axis=0
        )

        for v in members:
            r = results[v]
            r["gross_range"] = np.where(
                row_fail & (r["gross_range"] != MISSING), FAIL, r["gross_range"]
            )
            r["qc"] = np.where(
                r["qc"] == MISSING, MISSING, worst([r["qc"], r["gross_range"]])
            )

    for group, members in groups.items():
        flags = [results[v]["qc"] for v in members]
        summary = worst(flags)

        if group in V.WAVE_GROUPS:
            summary = np.where(
                np.any([f == MISSING for f in flags], axis=0), FAIL, summary
            )
        else:
            summary = np.where(
                np.all([f == MISSING for f in flags], axis=0), MISSING, summary
            )

        out[f"{group}_qc"] = summary

    # a failed bulk record fails its sea / swell partitions (4 only)
    partition_groups = [g for g in (V.SEA, V.SWELL) if f"{g}_qc" in out]

    if partition_groups:
        if "bulk_waves_qc" in table:
            bulk = pd.to_numeric(table["bulk_waves_qc"], errors="coerce").to_numpy(
                dtype=float
            )
        elif f"{V.WAVES}_qc" in out:
            bulk = out[f"{V.WAVES}_qc"].to_numpy(dtype=float)
        else:
            bulk = None

        if bulk is not None:
            out["bulk_waves_qc"] = pd.array(
                np.where(np.isnan(bulk), pd.NA, bulk), dtype="Int64"
            )

            for g in partition_groups:
                out[f"{g}_qc"] = np.where(bulk == FAIL, FAIL, out[f"{g}_qc"])

    for v in enabled:
        out[f"{v}_qc"] = results[v]["qc"]

        for test in TESTS:
            out[f"{v}_{test}"] = results[v][test]

    return out
