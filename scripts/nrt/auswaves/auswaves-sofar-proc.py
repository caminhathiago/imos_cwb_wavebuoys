"""AusWaves -- Sofar (Spotters / Smart Moorings): raw_data -> text_archive CSVs.

Per site, in order:
  plan       newest row in text_archive -> process wave records after it
             (no history -> last 24 h; --after overrides; at most 31 days);
  EXTRACT    raw_data for those days (waves, wind, surfaceTemp, partitionData for
             hdr + embedded; sensorData) with the QC flags auswaves-qc.py archived for
             them (qc/...), and the existing daily CSVs (to merge into);
  TRANSFORM  raw -> AusWaves rows (HDR preferred, embedded fills gaps -- see
             transform/sofar.py); QF_* = the archived QARTOD flags of the records used
             (no flag -> 2 + warning); rows of the last 48 h are rebuilt too;
  LOAD       add the new rows to the daily CSVs (UTC days) and refresh the QF_* fields of
             the last 48 h (QC flags change while the rolling QC window moves) --
             S3 first, then local;
  report     one status line per site in the run log.

After all sites: record each site's newest row in
buoys_csv_state/buoys_<region>_sofar.csv for the publisher.

Usage: python auswaves-sofar-proc.py [-s Site ...] [--dry-run] [--no-email] [--after ISO]
       [--refresh-flags-from ISO]   (after re-running auswaves-qc.py --start ISO for older data)
       [--rebuild-from ISO]         (rewrite every row from ISO on, e.g. after a raw backfill)
"""

from __future__ import annotations

import sys
import threading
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
QC_STREAMS = {"waves", "surfaceTemp"}  # + sensorData: flags attached for QF_*


@dataclass
class ProcInputs:
    raw: dict  # (stream, source) -> raw table
    archive: proc.ArchiveDays  # existing daily CSVs


# =============================================================================
# EXTRACT
# =============================================================================


def extract(
    storage: AusWavesStorage, site: Site, window: proc.ProcWindow, now: datetime, log
) -> ProcInputs:
    """raw_data tables for the window (with their QC flags), and the existing daily CSVs."""
    raw_days = proc.days_between(window.start, now)
    raw = {
        (s, src): (
            proc.load_raw_with_qc(storage, site, s, src, raw_days)
            if s in QC_STREAMS
            else load_raw(storage, site.region, site.name, s, src, raw_days)
        )
        for s in STREAMS
        for src in ("hdr", "embedded")
    }
    raw[("sensorData", None)] = proc.load_raw_with_qc(
        storage, site, "sensorData", None, raw_days
    )
    archive = proc.read_archive(storage, site, window, now)
    log.debug(
        f"raw days: {len(raw_days)}; existing CSVs: "
        f"{sum(content is not None for content, _ in archive.values())}/{len(archive)}"
    )

    return ProcInputs(raw, archive)


# =============================================================================
# TRANSFORM
# =============================================================================


def transform(
    site: Site, inputs: ProcInputs, window: proc.ProcWindow, log
) -> tuple[pd.DataFrame, dict]:
    """AusWaves rows after ``window.rebuild_after`` (new rows + rows whose flags are
    refreshed) with their QC flags; also the sources used per stream."""
    rows, sources = build_bulk(site, inputs.raw, window.rebuild_after)

    if not rows.empty:
        proc.finalise_flags(rows, window, log)
        log.debug(
            f"rows rebuilt: {len(rows)} (new: {int((rows['time'] > window.after).sum())})"
        )

    return rows, sources


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--after",
        default=None,
        help="process wave records after this time (ISO, UTC) instead of the last archived row",
    )
    p.add_argument(
        "--refresh-flags-from",
        default=None,
        help="refresh the QF_* fields of archived rows from this time (ISO, UTC) instead of "
        "the last 48 h, e.g. after re-running auswaves-qc.py --start for that period",
    )
    p.add_argument(
        "--rebuild-from",
        default=None,
        help="rebuild every row from this time (ISO, UTC) from raw_data and replace the "
        "archived rows (values, BuoyID and flags), e.g. after a raw backfill "
        "(scripts/tools/auswaves-backfill.py --replace) and auswaves-qc.py --start",
    )
    args = p.parse_args()

    if args.rebuild_from and (args.after or args.refresh_flags_from):
        p.error("--rebuild-from replaces --after / --refresh-flags-from")

    return args


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = load_sites(INSTRUMENT, args.metadata_file, args.sites)
    run.header(
        sites=len(sites),
        storage=(
            "local only (dry run)"
            if storage.dry_run
            else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
        ),
    )
    state_updates: dict[tuple[str, str], list[dict]] = defaultdict(list)
    state_lock = threading.Lock()

    def process(site: Site, ctx) -> None:
        window = proc.plan_processing_window(
            storage,
            site,
            now,
            args.after,
            ctx.at("plan"),
            args.refresh_flags_from,
            args.rebuild_from,
        )
        inputs = extract(storage, site, window, now, ctx.at("extract"))
        rows, sources = transform(site, inputs, window, ctx.at("transform"))
        outcome = (
            proc.load_daily_csvs(
                storage, site, rows, inputs.archive, window, ctx.at("load")
            )
            if not rows.empty
            else proc.LoadOutcome()
        )
        new = rows[rows["time"] > window.after] if not rows.empty else rows
        candidate = proc.state_candidate(site, new, outcome, inputs.archive)

        if candidate:  # every run: catches up a state that a stopped run did not save
            with state_lock:  # sites may run in parallel
                state_updates[(site.region, site.website_filename)].append(candidate)

        if new.empty and not (
            outcome.flags_updated or outcome.added or outcome.replaced
        ):
            proc.report_no_new_data(run, site, window)
            return

        proc.report(run, site, storage, new, sources, outcome)

    # sites are independent (own files; state candidates collected under a lock and
    # saved once below): several at a time (--workers)
    for_each_site(run, sites, process, workers=args.workers, parallel=True)
    proc.save_state_updates(run, storage, state_updates, INSTRUMENT)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(
        run_script(
            SCRIPT,
            lambda run: main(run, args),
            local_root=local_root(args),
            send_emails=not args.no_email,
        )
    )
