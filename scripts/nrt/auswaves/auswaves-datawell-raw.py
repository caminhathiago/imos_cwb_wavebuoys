"""AusWaves -- Datawell DWR4 (UWA-owned): copy the receiver files into raw_data.

The Datawell receiving software (Waves21) writes monthly files on the VM under
<datawell_datapath>/<datawell_name>/YYYY/MM (e.g. G:\\waved\\Dev_site\\2026\\11\\
Dev_site{0xF25}2026-11.csv). This script lands them in raw_data like any other instrument,
so the products (AusWaves proc, AODN later) and the alerts never read the receiver folder.

Per site, in order:
  plan       newest archived 0xF25 record -> copy records from 24 h before it
             (overlap catches late rows); no history -> last 24 h; --start overrides;
  EXTRACT    every {0xFxx} monthly file of the months in the window;
  TRANSFORM  file -> table: every column kept (named where used, else col<n>), plus an ISO
             ``timestamp``; only records inside the window;
  LOAD       raw_data/0xFxx/YYYY/MM/<site>_YYYYMMDD.csv -- records already archived are
             skipped -- S3 first, then local;
  report     one status line per site in the run log.

Alerts (time gap + radius from the newest 0xF80 fix) are checked by auswaves-alerts.py.

Usage: python auswaves-datawell-raw.py [-s Site ...] [--dry-run] [--no-email] [--start ISO]
                                       [--datawell-path DIR]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import ArchiveOutcome, archive_table, latest_raw_record
from wavebuoy_nrt.ingest.sources import datawell

SCRIPT = "auswaves-datawell-raw"
INSTRUMENT = "datawell"
CONTINUITY_STREAM = "0xF25"
OVERLAP = timedelta(hours=24)
FIRST_LOOKBACK = timedelta(hours=24)
MAX_BACKFILL = timedelta(days=31)


@dataclass
class CopyWindow:
    start: datetime
    newest_archived: pd.Timestamp | None


# =============================================================================
# plan
# =============================================================================

def plan_copy_window(storage: AusWavesStorage, site: Site, now: datetime, args, log) -> CopyWindow:
    newest = latest_raw_record(storage, site.region, site.name, CONTINUITY_STREAM, [None], now.date(),
                               time_col=datawell.TIME_COL)
    newest_time = newest["_time"] if newest else None
    if args.start:
        start = parse_utc(args.start).to_pydatetime()
    elif newest_time is not None:
        start = newest_time.to_pydatetime() - OVERLAP
    else:
        start = now - FIRST_LOOKBACK
    if now - start > MAX_BACKFILL and not args.start:
        log.warning(f"last raw record {newest_time:%Y-%m-%d %H:%M} UTC is older than {MAX_BACKFILL.days} days; "
                    f"copying only the last {MAX_BACKFILL.days} days", extra={"error_type": "LongGap"})
        start = now - MAX_BACKFILL
    log.debug(f"copy records from {start:%Y-%m-%d %H:%M} UTC (newest archived: {newest_time})")
    return CopyWindow(start, newest_time)


# =============================================================================
# EXTRACT
# =============================================================================

def extract(site: Site, window: CopyWindow, now: datetime, datapath: str, log) -> dict[str, list]:
    """{code: [monthly file paths]} for the months in the window."""
    if not site.datawell_name:
        raise ValueError("no datawell_name in buoys_metadata.csv")
    if not datawell.site_dir(datapath, site.datawell_name).is_dir():
        raise FileNotFoundError(f"Datawell folder not found: {datawell.site_dir(datapath, site.datawell_name)}")
    files: dict[str, list] = {}
    for y, m in datawell.months_between(window.start, now):
        found = datawell.monthly_files(datapath, site.datawell_name, y, m)
        if not found:
            log.debug(f"no files for {y}-{m:02d} in {datawell.month_dir(datapath, site.datawell_name, y, m)}")
        for code, path in found.items():
            files.setdefault(code, []).append(path)
    log.debug(f"{len(files)} file type(s): {', '.join(sorted(files))}")
    return files


# =============================================================================
# TRANSFORM
# =============================================================================

def transform(files: dict[str, list], window: CopyWindow) -> dict[str, pd.DataFrame]:
    """{code: raw table} restricted to records at/after the window start."""
    start = int(window.start.timestamp())
    tables = {}
    for code, paths_ in files.items():
        frames = [datawell.read_monthly(p, code) for p in paths_]
        frames = [f for f in frames if not f.empty]
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        tables[code] = df[df["time"].astype("int64") >= start]
    return tables


# =============================================================================
# LOAD
# =============================================================================

def load(storage: AusWavesStorage, site: Site, tables: dict[str, pd.DataFrame], log) -> ArchiveOutcome:
    outcome = ArchiveOutcome()
    for code, df in sorted(tables.items()):
        archive_table(storage, site.region, site.name, code, df, datawell.RAW_KEYS,
                      time_col=datawell.TIME_COL, sourced=False, outcome=outcome)
    for err in outcome.errors:
        log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})
    return outcome


# =============================================================================
# report
# =============================================================================

def report(run: logs.RunLog, site: Site, storage: AusWavesStorage, tables: dict[str, pd.DataFrame],
           outcome: ArchiveOutcome) -> None:
    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
    added = {k: v for k, v in outcome.added.items() if v}
    detail = (" ".join(f"{k}+{v}" for k, v in sorted(added.items())) or "nothing new") + \
        f" | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    f25 = tables.get(CONTINUITY_STREAM)
    if f25 is not None and not f25.empty:
        detail += f" | newest 0xF25 {f25[datawell.TIME_COL].max().replace('T', ' ')[:16]} UTC"
    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed:
        status = logs.WARNING
    elif not added:
        status = logs.NO_NEW_DATA
    else:
        status = logs.OK
    run.set_site_status(site.name, status, detail)


# =============================================================================
# main
# =============================================================================

def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--start", default=None, help="copy records from this time (ISO, UTC) instead of the overlap rule")
    p.add_argument("--datawell-path", default=None,
                   help="override datawell_datapath from buoys_metadata.csv (e.g. a test copy)")
    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = load_sites(INSTRUMENT, args.metadata_file, args.sites)
    run.header(
        sites=len(sites),
        storage="local only (dry run)" if storage.dry_run else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}",
        datawell_path=args.datawell_path or "from buoys_metadata.csv",
    )

    def process(site: Site, ctx) -> None:
        window = plan_copy_window(storage, site, now, args, ctx.at("plan"))
        files = extract(site, window, now, args.datawell_path or site.datawell_datapath, ctx.at("extract"))
        ctx.at("transform")
        tables = transform(files, window)
        outcome = load(storage, site, tables, ctx.at("load"))
        report(run, site, storage, tables, outcome)

    for_each_site(run, sites, process)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
