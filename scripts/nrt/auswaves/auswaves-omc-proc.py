"""AusWaves -- OMC (third-party wave buoys): raw_data -> text_archive CSVs.

Per site, in order:
  plan       newest row in text_archive -> process records after it
             (no history -> last 24 h; --after overrides; at most 31 days);
  EXTRACT    raw_data/waves for those days with the QC flags auswaves-qc.py archived
             for them, and the existing daily CSVs (to merge into);
  TRANSFORM  raw -> AusWaves rows (see transform/omc.py for the mapping; lat/lon from
             DeployLat/DeployLon); QF_waves = the archived QARTOD flag (no flag -> 2 +
             warning); rows of the last 48 h are rebuilt too;
  LOAD       add the new rows to the daily CSVs (UTC days) and refresh the QF_* fields of
             the last 48 h -- S3 first, then local;
  report     one status line per site in the run log.

After all sites: record each site's newest row in
buoys_csv_state/buoys_<region>_omc.csv for the publisher.

Usage: python auswaves-omc-proc.py [-s Site ...] [--dry-run] [--no-email] [--after ISO]
       [--refresh-flags-from ISO]   (after re-running auswaves-qc.py --start ISO for older data)
       [--rebuild-from ISO]         (rewrite every row from ISO on, e.g. after DeployLat/Lon
                                     or raw_data changed)
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import proc
from wavebuoy_nrt.auswaves.transform.omc import build_bulk
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage

SCRIPT = "auswaves-omc-proc"
INSTRUMENT = "omc"


@dataclass
class ProcInputs:
    waves: pd.DataFrame  # raw_data/waves for the window
    archive: proc.ArchiveDays  # existing daily CSVs


# =============================================================================
# EXTRACT
# =============================================================================


def extract(
    storage: AusWavesStorage, site: Site, window: proc.ProcWindow, now: datetime, log
) -> ProcInputs:
    raw_days = proc.days_between(window.start, now)
    waves = proc.load_raw_with_qc(
        storage, site, "waves", None, raw_days, time_col="time"
    )
    archive = proc.read_archive(storage, site, window, now)
    log.debug(
        f"raw records: {len(waves)} over {len(raw_days)} day(s); existing CSVs: "
        f"{sum(content is not None for content, _ in archive.values())}/{len(archive)}"
    )

    return ProcInputs(waves, archive)


# =============================================================================
# TRANSFORM
# =============================================================================


def transform(
    site: Site, inputs: ProcInputs, window: proc.ProcWindow, log
) -> pd.DataFrame:
    """AusWaves rows after ``window.rebuild_after`` (new + flag refresh) with their QC flags."""
    rows = build_bulk(site, inputs.waves, window.rebuild_after)

    if not rows.empty:
        proc.finalise_flags(rows, window, log)
        log.debug(
            f"rows rebuilt: {len(rows)} (new: {int((rows['time'] > window.after).sum())})"
        )

    return rows


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--after",
        default=None,
        help="process records after this time (ISO, UTC) instead of the last archived row",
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
        "archived rows (values, position, BuoyID and flags), e.g. after the deployment "
        "position (DeployLat/DeployLon) changed",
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
        rows = transform(site, inputs, window, ctx.at("transform"))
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
            state_updates[(site.region, site.website_filename)].append(candidate)

        if new.empty and not (
            outcome.flags_updated or outcome.added or outcome.replaced
        ):
            proc.report_no_new_data(run, site, window)
            return

        proc.report(run, site, storage, new, {}, outcome)

    for_each_site(run, sites, process)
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
