"""Steps shared by every *-proc script (raw/source data -> text_archive CSVs).

The scripts own their EXTRACT (where the data comes from) and the instrument part of
TRANSFORM (``build_bulk``); everything else is the same for all instruments:

  plan_processing_window  newest row in text_archive -> process records after it
  read_archive            existing daily CSVs (24 h QC window + merge target)
  apply_qc                MATLAB qaqc_uwa_waves_website over the 24 h window
  load_daily_csvs         merge rows into the daily CSVs -- S3 first, then local
  state_update / save_state_updates   buoys_csv_state for the publisher
  report / report_no_new_data         per-site status line
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.auswaves import qc, writer
from wavebuoy_nrt.auswaves.buoys_csv import update_state
from wavebuoy_nrt.auswaves.text_archive import latest_text_archive_time, read_text_archive_day
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import parse_utc
from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult

FIRST_LOOKBACK = timedelta(hours=24)  # sites without any text_archive yet
QC_WINDOW = timedelta(hours=24)       # rate-of-change look-back
MAX_DAYS = timedelta(days=31)         # never process more than this in one run
QC_COLUMNS = ["hsig", "tp", "sst", "bott_temp"]

ArchiveDays = dict[date, tuple[bytes | None, pd.DataFrame]]  # day -> (file bytes, parsed rows)


@dataclass
class ProcWindow:
    after: pd.Timestamp                 # process records strictly after this
    start: datetime                     # first day of source data to read
    last_archived: pd.Timestamp | None  # newest row already in text_archive


@dataclass
class LoadOutcome:
    added: int = 0
    results: list[WriteResult] = field(default_factory=list)

    @property
    def s3_failed(self) -> bool:
        return any(r.s3_ok is False for r in self.results)

    @property
    def local_failed(self) -> bool:
        return any(not r.local_ok for r in self.results)

    @property
    def written(self) -> bool:
        return any(r.s3_ok or r.local_ok for r in self.results)


def days_between(start: datetime, end: datetime) -> list[date]:
    return list(pd.date_range(start.date(), end.date(), freq="D").date)


# =============================================================================
# plan
# =============================================================================

def plan_processing_window(storage: AusWavesStorage, site: Site, now: datetime, after_arg: str | None,
                           log) -> ProcWindow:
    """Records after the newest archived row (no archive -> last 24 h; --after overrides)."""
    last = latest_text_archive_time(storage, site.region, site.name, now.date())
    if after_arg:
        after = parse_utc(after_arg)
    elif last is not None:
        after = last
    else:
        after = pd.Timestamp(now - FIRST_LOOKBACK)

    start = max(after.to_pydatetime(), now - MAX_DAYS)
    if start > after.to_pydatetime():
        log.warning(f"last archived row {after:%Y-%m-%d %H:%M} UTC is older than {MAX_DAYS.days} days; "
                    f"processing only the last {MAX_DAYS.days} days", extra={"error_type": "LongGap"})
    log.debug(f"last archived: {last}; processing records after {after}")
    return ProcWindow(after, start, last)


# =============================================================================
# EXTRACT (shared part)
# =============================================================================

def read_archive(storage: AusWavesStorage, site: Site, window: ProcWindow, now: datetime) -> ArchiveDays:
    """Existing daily CSVs from 24 h before the window up to today."""
    return {d: read_text_archive_day(storage, site.region, site.name, d)
            for d in days_between(window.start - QC_WINDOW, now)}


# =============================================================================
# TRANSFORM (shared part)
# =============================================================================

def apply_qc(rows: pd.DataFrame, archive: ArchiveDays) -> int:
    """Set qf_waves / qf_sst / qf_bott_temp on ``rows`` (in place); returns the number
    of archived rows used as the QC look-back.

    Rate-of-change tests need the preceding values, so QC runs on prior + new and
    only the flags of the new rows are kept.
    """
    prior = _rows_before(archive, rows["time"].min(), QC_WINDOW)
    series = rows.reindex(columns=QC_COLUMNS).astype(float).reset_index(drop=True)
    if len(prior):
        series = pd.concat([prior[QC_COLUMNS].astype(float), series], ignore_index=True)
    n = len(prior)
    rows["qf_waves"] = qc.qc_waves(series["hsig"], series["tp"])[n:]
    rows["qf_sst"] = qc.qc_temperature(series["sst"])[n:]
    rows["qf_bott_temp"] = qc.qc_temperature(series["bott_temp"])[n:]
    return n


def _rows_before(archive: ArchiveDays, first_new: pd.Timestamp, window: timedelta) -> pd.DataFrame:
    """Archived rows in [first_new - window, first_new), sorted by time."""
    frames = [df for _, df in archive.values() if not df.empty]
    if not frames:
        return pd.DataFrame(columns=QC_COLUMNS)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[(rows["time"] >= first_new - window) & (rows["time"] < first_new)]
    return rows.sort_values("time")


# =============================================================================
# LOAD
# =============================================================================

def load_daily_csvs(storage: AusWavesStorage, site: Site, rows: pd.DataFrame, archive: ArchiveDays,
                    log) -> LoadOutcome:
    """Merge the rows into their daily CSVs; existing rows are kept byte-for-byte."""
    outcome = LoadOutcome()
    for day, day_rows in writer.split_by_utc_day(rows).items():
        existing = archive[day][0] if day in archive \
            else read_text_archive_day(storage, site.region, site.name, day)[0]
        content, n = writer.render_daily_csv(day_rows, existing)
        if n:
            outcome.results.append(storage.write_bytes(paths.text_archive_relpath(site.region, site.name, day), content))
            outcome.added += n
    for r in outcome.results:
        for err in r.errors:
            log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})
    return outcome


def state_update(site: Site, rows: pd.DataFrame) -> dict:
    """Newest row -> buoys_csv_state record (last_updated + position)."""
    newest = rows.sort_values("time").iloc[-1]
    return {"site": site.name, "last_updated": int(newest["time"].timestamp()),
            "latitude": newest.get("lat"), "longitude": newest.get("lon")}


def save_state_updates(run: logs.RunLog, updates: dict[tuple[str, str], list[dict]], instrument: str,
                       root: Path) -> None:
    for (region, website_filename), site_updates in updates.items():
        try:
            path = update_state(region, website_filename, instrument, site_updates, root)
            run.run_logger("state").info(f"buoys state updated: {path} ({len(site_updates)} site(s))")
        except Exception as e:
            run.run_logger("state").error(f"could not update buoys state for {region}: {type(e).__name__}: {e}",
                                          exc_info=True)


# =============================================================================
# report
# =============================================================================

def report_no_new_data(run: logs.RunLog, site: Site, window: ProcWindow, extra: str = "") -> None:
    last = window.last_archived
    detail = (f"last archived {last:%Y-%m-%d %H:%M} UTC" if last is not None
              else "no archive yet and no source records in the last 24 h")
    run.set_site_status(site.name, logs.NO_NEW_DATA, detail + (f" | {extra}" if extra else ""))


def report(run: logs.RunLog, site: Site, storage: AusWavesStorage, rows: pd.DataFrame, sources: dict,
           outcome: LoadOutcome, extra: str = "", extra_failed: bool = False) -> None:
    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
    n_fail = int((rows["qf_waves"] == qc.FAIL).sum())
    detail = (f"+{outcome.added} row(s) {rows['time'].min():%Y-%m-%d %H:%M}..{rows['time'].max():%Y-%m-%d %H:%M} UTC"
              + (" | sources: " + ", ".join(f"{k}={v}" for k, v in sources.items() if v) if sources else "")
              + f" | QF_waves=4: {n_fail} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
              + (f" | {extra}" if extra else ""))
    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed or extra_failed:
        status = logs.WARNING
    else:
        status = logs.OK
    run.set_site_status(site.name, status, detail)
