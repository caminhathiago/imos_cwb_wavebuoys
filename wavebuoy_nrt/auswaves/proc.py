"""Steps shared by every *-proc script (raw/source data -> text_archive CSVs).

The scripts own their EXTRACT (where the data comes from) and the instrument part of
TRANSFORM (``build_bulk``); everything else is the same for all instruments:

  plan_processing_window  newest row in text_archive -> process records after it; rows of
                          the last 48 h are rebuilt too, to refresh their QC flags
  load_raw_with_qc        raw_data + the QC flags auswaves-qc.py wrote for it (qc/...)
  read_archive            existing daily CSVs (merge target)
  finalise_flags          new rows without a QC flag -> 2 (9 if the value is missing) + warning
  load_daily_csvs         add new rows and refresh the QF_* fields of the last 48 h; within
                          those 48 h an archived row is replaced when the rebuilt series has
                          another record within 30 min of it instead (e.g. the HDR record of
                          the hour arrived after its embedded record was archived) and rows
                          missing from the archive are added -- S3 first, then local
  state_candidate / save_state_updates   buoys_csv_state for the publisher (every run offers
                          each site's newest row; the state only moves forward)
  report / report_no_new_data         per-site status line
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from wavebuoy_nrt.auswaves import writer
from wavebuoy_nrt.qc import qc
from wavebuoy_nrt.qc.streams import attach_qc, load_qc
from wavebuoy_nrt.auswaves.buoys_csv import update_state
from wavebuoy_nrt.auswaves.text_archive import (
    latest_text_archive_time,
    read_text_archive_day,
)
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import parse_utc
from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult
from wavebuoy_nrt.ingest.archive import load_raw

FIRST_LOOKBACK = timedelta(hours=24)  # sites without any text_archive yet
FLAG_REFRESH = timedelta(hours=48)  # = auswaves-qc.py re-qualify window
MAX_DAYS = timedelta(days=31)  # never process more than this in one run
# an archived row with no record in the rebuilt series is replaced by a rebuilt record
# that is missing from the archive within this distance (= transform/sofar HDR_COVERAGE)
REPLACE_WITHIN = timedelta(minutes=30)
# CSV flag column -> the value it qualifies (no QC flag: 2 if the value exists, else 9)
FLAG_COLUMNS = {"qf_waves": "hsig", "qf_sst": "sst", "qf_bott_temp": "bott_temp"}

# day -> (file bytes, parsed rows)
ArchiveDays = dict[date, tuple[bytes | None, pd.DataFrame]]


@dataclass
class ProcWindow:
    after: pd.Timestamp  # new records: strictly after this
    start: datetime  # first day of source data to read
    last_archived: pd.Timestamp | None  # newest row already in text_archive
    rebuild_after: pd.Timestamp | None = (
        None  # rows after this are rebuilt (flag refresh)
    )
    # --rebuild-from: archived rows after this are replaced by the rebuilt series
    replace_after: pd.Timestamp | None = None

    def __post_init__(self):
        if self.rebuild_after is None:
            self.rebuild_after = self.after


@dataclass
class LoadOutcome:
    added: int = 0
    flags_updated: int = 0
    replaced: int = (
        0  # archived rows removed in favour of another record (see reconcile)
    )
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


def plan_processing_window(
    storage: AusWavesStorage,
    site: Site,
    now: datetime,
    after_arg: str | None,
    log,
    refresh_flags_from: str | None = None,
    rebuild_from: str | None = None,
) -> ProcWindow:
    """Records after the newest archived row (no archive -> last 24 h; --after overrides).

    QC flags of the rows already archived are refreshed for the last 48 h, or from
    ``refresh_flags_from`` (--refresh-flags-from, e.g. after re-running auswaves-qc.py
    over an older period) if that is earlier.

    ``rebuild_from`` (--rebuild-from, e.g. after a raw_data backfill --replace): every row
    from that time on is rebuilt from raw_data and replaces the archived rows (values too).
    """
    last = latest_text_archive_time(storage, site.region, site.name, now.date())
    replace_after = None

    if rebuild_from:
        after = replace_after = parse_utc(rebuild_from) - pd.Timedelta(seconds=1)
        refresh_flags_from = str(after)
    elif after_arg:
        after = parse_utc(after_arg)
    elif last is not None:
        after = last
    else:
        after = pd.Timestamp(now - FIRST_LOOKBACK)

    start = max(after.to_pydatetime(), now - MAX_DAYS)

    if start > after.to_pydatetime():
        log.warning(
            f"last archived row {after:%Y-%m-%d %H:%M} UTC is older than {MAX_DAYS.days} days; "
            f"processing only the last {MAX_DAYS.days} days",
            extra={"error_type": "LongGap"},
        )

    refresh_from = pd.Timestamp(now - FLAG_REFRESH)

    if refresh_flags_from:
        refresh_from = min(refresh_from, parse_utc(refresh_flags_from))

    rebuild_after = min(after, refresh_from)
    start = min(start, rebuild_after.to_pydatetime())
    log.debug(
        f"last archived: {last}; processing records after {after}; "
        f"refreshing QC flags after {rebuild_after}"
    )

    return ProcWindow(after, start, last, rebuild_after, replace_after)


# =============================================================================
# EXTRACT (shared part)
# =============================================================================


def load_raw_with_qc(
    storage: AusWavesStorage,
    site: Site,
    stream: str,
    source: str | None,
    days: list[date],
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """raw_data of the days with the QC summary flags of the same records attached
    (``waves_qc`` / ``surface_temp_qc`` / ``bottom_temp_qc``; NaN where QC is missing).
    """
    raw = load_raw(storage, site.region, site.name, stream, source, days)

    if raw.empty:
        return raw

    return attach_qc(
        raw, load_qc(storage, site.region, site.name, stream, source, days), time_col
    )


def read_archive(
    storage: AusWavesStorage, site: Site, window: ProcWindow, now: datetime
) -> ArchiveDays:
    """Existing daily CSVs of the window (incl. the flag-refresh period) up to today."""
    return {
        d: read_text_archive_day(storage, site.region, site.name, d)
        for d in days_between(window.start, now)
    }


# =============================================================================
# TRANSFORM (shared part)
# =============================================================================


def finalise_flags(rows: pd.DataFrame, window: ProcWindow, log) -> int:
    """New rows (after ``window.after``) without a QC flag -> 2 (value present) or 9 (value
    missing); returns how many new rows had no flag (logged as a warning: auswaves-qc.py did
    not run or failed for this site). Rebuilt older rows: a missing value -> 9 too, but a value
    without a flag keeps NaN = "leave the CSV flag as is" (never overwritten with 2).
    """
    new = (rows["time"] > window.after).to_numpy()
    missing_any = np.zeros(len(rows), dtype=bool)

    for flag_col, value_col in FLAG_COLUMNS.items():
        flags = (
            rows[flag_col].to_numpy(dtype=float)
            if flag_col in rows
            else np.full(len(rows), np.nan)
        )
        values = (
            rows[value_col].to_numpy(dtype=float)
            if value_col in rows
            else np.full(len(rows), np.nan)
        )
        has_value = ~np.isnan(values) & (values != writer.FILL_VALUE)
        flags = np.where(np.isnan(flags) & ~has_value, qc.MISSING, flags)
        no_flag = np.isnan(flags) & new
        flags = np.where(no_flag, qc.NOT_EVALUATED, flags)
        missing_any |= no_flag
        rows[flag_col] = flags

    n = int(missing_any.sum())

    if n:
        log.warning(
            f"{n} new row(s) without QC flags (auswaves-qc.py output missing) -> written as 2 "
            "(not evaluated)",
            extra={"error_type": "QcFlagsMissing"},
        )

    return n


# =============================================================================
# LOAD
# =============================================================================


def _unix(times: pd.Series) -> np.ndarray:
    """UTC timestamps -> whole unix seconds (the text_archive row key)."""
    return (
        (pd.to_datetime(times, utc=True) - pd.Timestamp(0, tz="UTC"))
        // pd.Timedelta(seconds=1)
    ).to_numpy(dtype="int64")


def reconcile(
    rows: pd.DataFrame,
    days: dict[date, tuple[bytes | None, pd.DataFrame]],
    window: ProcWindow,
) -> tuple[set[int], set[int]]:
    """(unix times to add, unix times to remove) so the archive matches the rebuilt series
    (``rows``: every record after ``window.rebuild_after``) for that period.

    add     rebuilt records missing from the archive (also older than ``window.after``, e.g.
            the HDR record of an hour whose embedded record was archived first)
    remove  archived rows of the period that are not in the rebuilt series but have a rebuilt
            record within REPLACE_WITHIN: the record chosen for that time instead (an embedded
            record archived before the HDR record of the hour arrived). Archived rows with no
            rebuilt record nearby are kept (nothing to replace them with).
    """
    if rows.empty:
        return set(), set()

    rebuilt = np.unique(_unix(rows["time"]))
    frames = [df for _, df in days.values() if not df.empty]
    archived = np.array([], dtype="int64")

    if frames:
        times = pd.concat([df["time"] for df in frames], ignore_index=True)
        times = times[times > window.rebuild_after]
        archived = np.unique(_unix(times))

    add = set(np.setdiff1d(rebuilt, archived).tolist())
    extra = np.setdiff1d(archived, rebuilt)

    if not len(extra):
        return add, set()

    pos = np.searchsorted(rebuilt, extra)
    prev_gap = np.where(
        pos > 0, extra - rebuilt[np.maximum(pos - 1, 0)], np.iinfo("int64").max
    )
    next_gap = np.where(
        pos < len(rebuilt),
        rebuilt[np.minimum(pos, len(rebuilt) - 1)] - extra,
        np.iinfo("int64").max,
    )
    near = np.minimum(prev_gap, next_gap) <= REPLACE_WITHIN.total_seconds()

    return add, set(extra[near].tolist())


def load_daily_csvs(
    storage: AusWavesStorage,
    site: Site,
    rows: pd.DataFrame,
    archive: ArchiveDays,
    window: ProcWindow,
    log,
) -> LoadOutcome:
    """Add the new rows (after ``window.after``) to their daily CSVs and refresh the QF_*
    fields of the rebuilt older rows (only where a QC flag exists and differs). Rows of the
    rebuilt period are reconciled with the archive (``reconcile``): superseded rows are
    removed, missing ones added. Every other byte of the existing rows is kept."""
    outcome = LoadOutcome()
    by_day = writer.split_by_utc_day(rows) if not rows.empty else {}
    days = {
        day: (
            archive[day]
            if day in archive
            else read_text_archive_day(storage, site.region, site.name, day)
        )
        for day in by_day
    }
    add, drop = reconcile(rows, days, window)
    rebuilt = 0

    if window.replace_after is not None and not rows.empty:
        # --rebuild-from: every archived row after replace_after is dropped (also on days
        # without rebuilt rows) and the rebuilt rows (all "new") are written instead
        for day, archived_day in archive.items():
            days.setdefault(day, archived_day)
            by_day.setdefault(day, rows.iloc[0:0])

        replaced = {
            int(t)
            for _, parsed in days.values()
            if not parsed.empty
            for t in _unix(parsed["time"][parsed["time"] > window.replace_after])
        }
        rebuilt = len(replaced)
        log.info(
            f"rebuild: {rebuilt} archived row(s) after {window.replace_after} replaced"
        )
        drop = drop | replaced

    if drop and not rebuilt:
        log.info(
            f"{len(drop)} archived row(s) replaced by the record now in the series "
            f"(e.g. HDR arrived after the embedded record of the hour): "
            + ", ".join(
                f"{pd.Timestamp(t, unit='s', tz='UTC'):%Y-%m-%d %H:%M}"
                for t in sorted(drop)[:10]
            )
            + (" ..." if len(drop) > 10 else "")
        )

    for day, day_rows in by_day.items():
        existing, parsed = days[day]
        unix = _unix(day_rows["time"])
        is_new = (day_rows["time"] > window.after).to_numpy() | np.isin(unix, list(add))
        new = day_rows[is_new].copy()
        old = day_rows[~is_new]

        # older rows added now: no QC flag yet -> 2 (finalise_flags only fills new rows)
        for c in FLAG_COLUMNS:
            if c in new:
                new[c] = new[c].fillna(qc.NOT_EVALUATED)

        updates = {
            int(r["time"].timestamp()): {
                c: r[c] for c in FLAG_COLUMNS if c in r and pd.notna(r[c])
            }
            for r in old.to_dict("records")
        }
        archived = set(_unix(parsed["time"]).tolist()) if not parsed.empty else set()
        day_drop = drop & archived
        content, n, n_upd = writer.render_daily_csv(
            new, existing, flag_updates=updates, drop=day_drop
        )
        relpath = paths.text_archive_relpath(site.region, site.name, day)

        if n or n_upd or day_drop:
            outcome.results.append(storage.write_bytes(relpath, content))
            outcome.added += n
            outcome.flags_updated += n_upd
            outcome.replaced += len(day_drop)
        else:
            storage.sync_local(relpath, existing)

    for r in outcome.results:
        for err in r.errors:
            log.warning(
                err,
                extra={
                    "error_type": (
                        "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"
                    )
                },
            )

    return outcome


def _position(value) -> float | None:
    v = pd.to_numeric(value, errors="coerce")
    return None if pd.isna(v) or v == writer.FILL_VALUE else float(v)


def state_update(site: Site, rows: pd.DataFrame) -> dict:
    """Newest row -> buoys_csv_state record (last_updated + position)."""
    newest = rows.sort_values("time").iloc[-1]

    return {
        "site": site.name,
        "last_updated": int(newest["time"].timestamp()),
        "latitude": _position(newest.get("lat")),
        "longitude": _position(newest.get("lon")),
    }


def state_candidate(
    site: Site, new: pd.DataFrame, outcome: LoadOutcome, archive: ArchiveDays
) -> dict | None:
    """The site's newest row for buoys_csv_state, offered on every run: the new rows if they
    were written, else the newest row already archived. The state only moves forward, so this
    catches up after a run that wrote its rows but was stopped before saving the state.
    """

    if outcome.written and not new.empty:
        return state_update(site, new)

    frames = [df for _, df in archive.values() if not df.empty]

    return state_update(site, pd.concat(frames, ignore_index=True)) if frames else None


def save_state_updates(
    run: logs.RunLog,
    storage: AusWavesStorage,
    updates: dict[tuple[str, str], list[dict]],
    instrument: str,
) -> None:
    """buoys_csv_state per region: S3 first, then local; written only when a site moved forward."""
    log = run.run_logger("state")

    for (region, website_filename), site_updates in updates.items():
        try:
            relpath, changed, result = update_state(
                storage, region, website_filename, instrument, site_updates, log
            )

            if result is None:
                log.debug(f"buoys state unchanged: {relpath}")
                continue

            log.info(
                f"buoys state updated: {relpath} ({changed} of {len(site_updates)} site(s) moved forward)"
            )

            for err in result.errors:
                log.warning(
                    f"buoys state {relpath}: {err}",
                    extra={
                        "error_type": (
                            "S3PutFailed"
                            if err.startswith("S3")
                            else "LocalWriteFailed"
                        )
                    },
                )
        except Exception as e:
            log.error(
                f"could not update buoys state for {region}: {type(e).__name__}: {e}",
                exc_info=True,
            )


# =============================================================================
# report
# =============================================================================


def report_no_new_data(
    run: logs.RunLog, site: Site, window: ProcWindow, extra: str = ""
) -> None:
    last = window.last_archived
    detail = (
        f"last archived {last:%Y-%m-%d %H:%M} UTC"
        if last is not None
        else "no archive yet and no source records in the last 24 h"
    )
    run.set_site_status(
        site.name, logs.NO_NEW_DATA, detail + (f" | {extra}" if extra else "")
    )


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    rows: pd.DataFrame,
    sources: dict,
    outcome: LoadOutcome,
    extra: str = "",
    extra_failed: bool = False,
) -> None:
    s3 = (
        "n/a (dry run)"
        if storage.dry_run
        else ("FAILED" if outcome.s3_failed else "ok")
    )
    flags = (
        rows["qf_waves"].value_counts().sort_index()
        if not rows.empty
        else pd.Series(dtype=int)
    )
    span = (
        f"+{outcome.added} row(s) {rows['time'].min():%Y-%m-%d %H:%M}..{rows['time'].max():%Y-%m-%d %H:%M} UTC"
        if not rows.empty
        else "+0 rows"
    )
    detail = (
        span
        + (
            " | sources: " + ", ".join(f"{k}={v}" for k, v in sources.items() if v)
            if sources
            else ""
        )
        + " | QF_waves "
        + ("/".join(f"{int(k)}:{v}" for k, v in flags.items()) or "-")
        + f" | flags refreshed: {outcome.flags_updated}"
        + (f" | replaced: {outcome.replaced}" if outcome.replaced else "")
        + f" | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
        + (f" | {extra}" if extra else "")
    )

    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed or extra_failed:
        status = logs.WARNING
    else:
        status = logs.OK

    run.set_site_status(site.name, status, detail)
