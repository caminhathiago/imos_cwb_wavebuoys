"""AusWaves -- Sofar (Spotters / Smart Moorings): raw_data -> text_archive CSVs.

Per site, in order:
  plan       newest row in text_archive -> process wave records after it
             (no history -> last 24 h; --after overrides; at most 31 days);
  EXTRACT    raw_data for those days (waves, wind, surfaceTemp, partitionData for
             hdr + embedded; sensorData) and the existing daily CSVs (needed for the
             24 h QC window and to merge into);
  TRANSFORM  raw -> AusWaves rows (HDR preferred, embedded fills gaps -- see
             transform/sofar.py), then MATLAB qaqc_uwa_waves_website over 24 h;
  LOAD       merge into the daily CSVs (UTC days) -- S3 first, then local;
  report     one status line per site in the run log.

After all sites: record each site's newest row in
buoys_csv_state/buoys_<region>_sofar.csv for the publisher.

Usage: python auswaves-sofar-proc.py [-s Site ...] [--dry-run] [--no-email] [--after ISO]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths, qc, writer
from wavebuoy_nrt.auswaves.buoys_csv import update_state
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.auswaves.metadata import Site, load_sites
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.raw import latest_text_archive_time, load_raw, read_text_archive_day
from wavebuoy_nrt.auswaves.storage import AusWavesStorage, WriteResult
from wavebuoy_nrt.auswaves.transform.sofar import build_bulk

SCRIPT = "auswaves-sofar-proc"
INSTRUMENT = "sofar"
FIRST_LOOKBACK = timedelta(hours=24)
QC_WINDOW = timedelta(hours=24)
MAX_DAYS = timedelta(days=31)
STREAMS = ("waves", "wind", "surfaceTemp", "partitionData")
QC_COLUMNS = ["hsig", "tp", "sst", "bott_temp"]


# =============================================================================
# data passed between the steps
# =============================================================================

@dataclass
class ProcWindow:
    after: pd.Timestamp                 # process wave records strictly after this
    start: datetime                     # first day of raw_data to read
    last_archived: pd.Timestamp | None  # newest row already in text_archive


@dataclass
class ProcInputs:
    raw: dict                                         # (stream, source) -> raw table
    archive: dict[date, tuple[bytes | None, pd.DataFrame]]  # existing daily CSVs (bytes, parsed)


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


# =============================================================================
# plan
# =============================================================================

def plan_processing_window(storage: AusWavesStorage, site: Site, now: datetime, args, log) -> ProcWindow:
    last = latest_text_archive_time(storage, site.region, site.name, now.date())
    if args.after:
        after = parse_utc(args.after)
    elif last is not None:
        after = last
    else:
        after = pd.Timestamp(now - FIRST_LOOKBACK)

    start = max(after.to_pydatetime(), now - MAX_DAYS)
    if start > after.to_pydatetime():
        log.warning(f"last archived row {after:%Y-%m-%d %H:%M} UTC is older than {MAX_DAYS.days} days; "
                    f"processing only the last {MAX_DAYS.days} days", extra={"error_type": "LongGap"})
    log.debug(f"last archived: {last}; processing wave records after {after}")
    return ProcWindow(after, start, last)


# =============================================================================
# EXTRACT
# =============================================================================

def extract(storage: AusWavesStorage, site: Site, window: ProcWindow, now: datetime, log) -> ProcInputs:
    """Raw tables for the window, and the daily CSVs from 24 h before it up to today."""
    raw_days = _days(window.start, now)
    raw = {(s, src): load_raw(storage, site.region, site.name, s, src, raw_days)
           for s in STREAMS for src in ("hdr", "embedded")}
    raw[("sensorData", None)] = load_raw(storage, site.region, site.name, "sensorData", None, raw_days)

    archive_days = _days(window.start - QC_WINDOW, now)
    archive = {d: read_text_archive_day(storage, site.region, site.name, d) for d in archive_days}
    log.debug(f"raw days: {len(raw_days)}; existing CSVs: "
              f"{sum(content is not None for content, _ in archive.values())}/{len(archive_days)}")
    return ProcInputs(raw, archive)


def _days(start: datetime, end: datetime) -> list[date]:
    return list(pd.date_range(start.date(), end.date(), freq="D").date)


# =============================================================================
# TRANSFORM
# =============================================================================

def transform(site: Site, inputs: ProcInputs, after: pd.Timestamp, log) -> tuple[pd.DataFrame, dict]:
    """New AusWaves rows (after ``after``) with QC flags; also the sources used per stream."""
    rows, sources = build_bulk(site, inputs.raw, after)
    if rows.empty:
        return rows, sources
    prior = _rows_before(inputs.archive, rows["time"].min(), QC_WINDOW)
    apply_qc(rows, prior)
    log.debug(f"QC window: {len(prior)} previous row(s); new rows: {len(rows)}")
    return rows, sources


def _rows_before(archive: dict, first_new: pd.Timestamp, window: timedelta) -> pd.DataFrame:
    """Archived rows in [first_new - window, first_new), sorted by time."""
    frames = [df for _, df in archive.values() if not df.empty]
    if not frames:
        return pd.DataFrame(columns=QC_COLUMNS)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[(rows["time"] >= first_new - window) & (rows["time"] < first_new)]
    return rows.sort_values("time")


def apply_qc(rows: pd.DataFrame, prior: pd.DataFrame) -> None:
    """Set qf_waves / qf_sst / qf_bott_temp on ``rows`` (in place).

    Rate-of-change tests need the preceding values, so QC runs on prior + new and
    only the flags of the new rows are kept.
    """
    series = rows.reindex(columns=QC_COLUMNS).astype(float).reset_index(drop=True)
    if len(prior):
        series = pd.concat([prior[QC_COLUMNS].astype(float), series], ignore_index=True)
    n = len(prior)
    rows["qf_waves"] = qc.qc_waves(series["hsig"], series["tp"])[n:]
    rows["qf_sst"] = qc.qc_temperature(series["sst"])[n:]
    rows["qf_bott_temp"] = qc.qc_temperature(series["bott_temp"])[n:]


# =============================================================================
# LOAD
# =============================================================================

def load(storage: AusWavesStorage, site: Site, rows: pd.DataFrame, archive: dict, log) -> LoadOutcome:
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


def save_state_updates(run: logs.RunLog, updates: dict[tuple[str, str], list[dict]], root) -> None:
    for (region, website_filename), site_updates in updates.items():
        try:
            path = update_state(region, website_filename, INSTRUMENT, site_updates, root)
            run.run_logger("state").info(f"buoys state updated: {path} ({len(site_updates)} site(s))")
        except Exception as e:
            run.run_logger("state").error(f"could not update buoys state for {region}: {type(e).__name__}: {e}",
                                          exc_info=True)


# =============================================================================
# report
# =============================================================================

def report_no_new_data(run: logs.RunLog, site: Site, window: ProcWindow) -> None:
    last = window.last_archived
    run.set_site_status(site.name, logs.NO_NEW_DATA,
                        f"last archived {last:%Y-%m-%d %H:%M} UTC" if last is not None
                        else "no archive yet and no raw waves in the last 24 h")


def report(run: logs.RunLog, site: Site, storage: AusWavesStorage, rows: pd.DataFrame, sources: dict,
           outcome: LoadOutcome) -> None:
    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
    n_fail = int((rows["qf_waves"] == qc.FAIL).sum())
    detail = (f"+{outcome.added} row(s) {rows['time'].min():%Y-%m-%d %H:%M}..{rows['time'].max():%Y-%m-%d %H:%M} UTC"
              f" | sources: " + ", ".join(f"{k}={v}" for k, v in sources.items() if v)
              + f" | QF_waves=4: {n_fail} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}")
    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed:
        status = logs.WARNING
    else:
        status = logs.OK
    run.set_site_status(site.name, status, detail)


# =============================================================================
# main
# =============================================================================

def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--after", default=None,
                   help="process wave records after this time (ISO, UTC) instead of the last archived row")
    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = load_sites(INSTRUMENT, args.metadata_file, args.sites)
    run.header(
        sites=len(sites),
        storage="local only (dry run)" if storage.dry_run else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}",
    )
    state_updates: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def process(site: Site, ctx) -> None:
        window = plan_processing_window(storage, site, now, args, ctx.at("plan"))
        inputs = extract(storage, site, window, now, ctx.at("extract"))
        rows, sources = transform(site, inputs, window.after, ctx.at("transform"))
        if rows.empty:
            report_no_new_data(run, site, window)
            return
        outcome = load(storage, site, rows, inputs.archive, ctx.at("load"))
        if outcome.written:
            state_updates[(site.region, site.website_filename)].append(state_update(site, rows))
        report(run, site, storage, rows, sources, outcome)

    for_each_site(run, sites, process)
    save_state_updates(run, state_updates, root)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
