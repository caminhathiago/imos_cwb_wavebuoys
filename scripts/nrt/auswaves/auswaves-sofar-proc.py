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
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import proc
from wavebuoy_nrt.auswaves.transform.sofar import build_bulk
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import load_raw

SCRIPT = "auswaves-sofar-proc"
INSTRUMENT = "sofar"
STREAMS = ("waves", "wind", "surfaceTemp", "partitionData")


@dataclass
class ProcInputs:
    raw: dict                    # (stream, source) -> raw table
    archive: proc.ArchiveDays    # existing daily CSVs


# =============================================================================
# EXTRACT
# =============================================================================

def extract(storage: AusWavesStorage, site: Site, window: proc.ProcWindow, now: datetime, log) -> ProcInputs:
    """raw_data tables for the window, and the existing daily CSVs."""
    raw_days = proc.days_between(window.start, now)
    raw = {(s, src): load_raw(storage, site.region, site.name, s, src, raw_days)
           for s in STREAMS for src in ("hdr", "embedded")}
    raw[("sensorData", None)] = load_raw(storage, site.region, site.name, "sensorData", None, raw_days)
    archive = proc.read_archive(storage, site, window, now)
    log.debug(f"raw days: {len(raw_days)}; existing CSVs: "
              f"{sum(content is not None for content, _ in archive.values())}/{len(archive)}")
    return ProcInputs(raw, archive)


# =============================================================================
# TRANSFORM
# =============================================================================

def transform(site: Site, inputs: ProcInputs, after: pd.Timestamp, log) -> tuple[pd.DataFrame, dict]:
    """New AusWaves rows (after ``after``) with QC flags; also the sources used per stream."""
    rows, sources = build_bulk(site, inputs.raw, after)
    if not rows.empty:
        n_prior = proc.apply_qc(rows, inputs.archive)
        log.debug(f"QC window: {n_prior} previous row(s); new rows: {len(rows)}")
    return rows, sources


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
        window = proc.plan_processing_window(storage, site, now, args.after, ctx.at("plan"))
        inputs = extract(storage, site, window, now, ctx.at("extract"))
        rows, sources = transform(site, inputs, window.after, ctx.at("transform"))
        if rows.empty:
            proc.report_no_new_data(run, site, window)
            return
        outcome = proc.load_daily_csvs(storage, site, rows, inputs.archive, ctx.at("load"))
        if outcome.written:
            state_updates[(site.region, site.website_filename)].append(proc.state_update(site, rows))
        proc.report(run, site, storage, rows, sources, outcome)

    for_each_site(run, sites, process)
    proc.save_state_updates(run, state_updates, INSTRUMENT, root)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
