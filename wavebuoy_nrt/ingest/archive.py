"""raw_data archiving and continuity lookups (shared by the instrument pipelines)."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from wavebuoy_nrt.auswaves import paths, writer
from wavebuoy_nrt.auswaves.storage import AusWavesStorage, WriteResult

logger = logging.getLogger(__name__)

DEFAULT_MONTHS_BACK = 2


@dataclass
class ArchiveOutcome:
    added: dict[str, int] = field(default_factory=dict)   # "stream/source" -> rows added
    results: list[WriteResult] = field(default_factory=list)

    @property
    def errors(self) -> list[str]:
        return [e for r in self.results for e in r.errors]

    @property
    def s3_failed(self) -> bool:
        return any(r.s3_ok is False for r in self.results)

    @property
    def local_failed(self) -> bool:
        return any(not r.local_ok for r in self.results)

    def summary(self) -> str:
        return " ".join(f"{k}+{v}" for k, v in self.added.items()) or "nothing new"


def archive_table(storage: AusWavesStorage, region: str, site: str, stream: str, df: pd.DataFrame,
                  key_cols: list[str], time_col: str = "timestamp", sourced: bool = True,
                  outcome: ArchiveOutcome | None = None) -> ArchiveOutcome:
    """Merge a raw table into its daily files (split by processing_source and UTC day)."""
    outcome = outcome or ArchiveOutcome()
    if df is None or df.empty:
        return outcome
    days = pd.to_datetime(df[time_col], utc=True).dt.date
    if sourced:
        if "processing_source" not in df.columns:
            raise KeyError(f"{stream}: processing_source missing")
        groups = df.groupby([df["processing_source"], days], sort=True)
    else:
        groups = df.groupby([pd.Series([None] * len(df), index=df.index, dtype=object), days],
                            sort=True, dropna=False)

    for (source, day), g in groups:
        source = source if sourced else None
        relpath = paths.raw_relpath(region, site, stream, day, source)
        result, n_new = storage.upsert_csv(relpath, g, key_cols, sort_cols=[time_col])
        label = f"{stream}/{source}" if source else stream
        outcome.added[label] = outcome.added.get(label, 0) + n_new
        if result is not None:
            outcome.results.append(result)
    return outcome


# ---------------------------------------------------------------------------
# continuity
# ---------------------------------------------------------------------------

def _months(today: date, months_back: int) -> list[tuple[int, int]]:
    out = []
    y, m = today.year, today.month
    for _ in range(months_back + 1):
        out.append((y, m))
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return sorted(out)


def recent_daily_files(storage: AusWavesStorage, dir_relpath: str, today: date,
                       months_back: int = DEFAULT_MONTHS_BACK) -> list[str]:
    """Daily files of the current and previous ``months_back`` months, sorted by date."""
    found = []
    for y, m in _months(today, months_back):
        for rp in storage.list_relpaths(f"{dir_relpath}{y}/{m:02d}/"):
            if rp.endswith(".csv"):
                try:
                    found.append((paths.date_from_daily_name(rp), rp))
                except ValueError:
                    continue
    return [rp for _, rp in sorted(found)]


def read_raw_csv(storage: AusWavesStorage, relpath: str) -> pd.DataFrame:
    content = storage.read_bytes(relpath)
    if not content:
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(content))


def latest_raw_record(storage: AusWavesStorage, region: str, site: str, stream: str,
                      sources: list[str | None], today: date, time_col: str = "timestamp",
                      months_back: int = DEFAULT_MONTHS_BACK) -> dict | None:
    """Newest raw record of ``stream`` across ``sources`` (None = unsourced), with a parsed '_time'."""
    best = None
    for source in sources:
        files = recent_daily_files(storage, paths.raw_dir(region, site, stream, source), today, months_back)
        for rp in reversed(files):
            df = read_raw_csv(storage, rp)
            if df.empty or time_col not in df.columns:
                continue
            t = pd.to_datetime(df[time_col], utc=True)
            row = df.loc[t.idxmax()].to_dict()
            row["_time"] = t.max()
            if best is None or row["_time"] > best["_time"]:
                best = row
            break
    return best


def load_raw(storage: AusWavesStorage, region: str, site: str, stream: str, source: str | None,
             days: list[date]) -> pd.DataFrame:
    frames = [read_raw_csv(storage, paths.raw_relpath(region, site, stream, d, source)) for d in days]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_text_archive_day(storage: AusWavesStorage, region: str, site: str, day: date) -> tuple[bytes | None, pd.DataFrame]:
    content = storage.read_bytes(paths.text_archive_relpath(region, site, day))
    if not content:
        return None, pd.DataFrame()
    return content, writer.read_auswaves_csv(content)


def latest_text_archive_time(storage: AusWavesStorage, region: str, site: str, today: date,
                             months_back: int = DEFAULT_MONTHS_BACK) -> pd.Timestamp | None:
    files = recent_daily_files(storage, paths.text_archive_dir(region, site), today, months_back)
    for rp in reversed(files):
        content = storage.read_bytes(rp)
        if not content:
            continue
        df = writer.read_auswaves_csv(content)
        if not df.empty:
            return df["time"].max()
    return None
