"""Time-matching helpers shared by the instrument transforms."""

from __future__ import annotations

import numpy as np
import pandas as pd

MATCH_TOLERANCE = pd.Timedelta(minutes=30)


def with_time(df: pd.DataFrame | None, time_col: str = "timestamp") -> pd.DataFrame:
    """Copy with a parsed UTC '_t' column, sorted by it (empty frame if no data)."""

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["_t"] = pd.to_datetime(df[time_col], utc=True)

    return df.sort_values("_t", kind="stable")


def nearest_index(
    targets: pd.Series,
    source_times: pd.Series,
    tolerance: pd.Timedelta = MATCH_TOLERANCE,
) -> np.ndarray:
    """Positional index into ``source_times`` of the nearest record within ``tolerance``
    (inclusive; -1 if none). Ties go to the earlier record (sources must be sorted)."""

    if source_times.empty:
        return np.full(len(targets), -1)

    src = source_times.to_numpy(dtype="datetime64[ns]").astype("int64")
    tol = tolerance.value
    out = np.full(len(targets), -1)

    for i, t in enumerate(targets.to_numpy(dtype="datetime64[ns]").astype("int64")):
        diffs = np.abs(src - t)
        j = int(np.argmin(diffs))

        if diffs[j] <= tol:
            out[i] = j

    return out


def take(source: pd.DataFrame, idx: np.ndarray, column: str) -> np.ndarray:
    """Values of ``column`` at positions ``idx`` (NaN where idx == -1 or the column is missing)."""

    if source.empty or column not in source:
        return np.full(len(idx), np.nan)

    values = source[column].to_numpy(dtype=float)

    return np.array([values[j] if j >= 0 else np.nan for j in idx], dtype=float)
