"""AusWaves -- Datawell DWR4 (UWA-owned): Waves21 monthly CSVs -> text_archive CSVs.

There is no raw stage for Datawell: the receiving software already archives the data
under <datawell_datapath>/<datawell_name>/YYYY/MM (e.g. G:\\waved\\Dev_site\\2026\\11).

Per site, in order:
  plan       newest row in text_archive -> process records after it
             (no history -> last 24 h; --after overrides; at most 31 days);
  EXTRACT    monthly 0xF25 (waves), 0xF80 (GPS) and 0xF82 (temperature/current) files
             for the window (and the previous month), plus the existing daily CSVs
             (needed for the 24 h QC window and to merge into);
  TRANSFORM  -> AusWaves rows (see transform/datawell.py), then MATLAB
             qaqc_uwa_waves_website over 24 h;
  LOAD       merge into the daily CSVs (UTC days) -- S3 first, then local;
  alerts     transmission gap + out of radius from the newest GPS fix (MATLAB
             buoy_search_radius_and_alert.m wording, with the site name);
  report     one status line per site in the run log.

After all sites: record each site's newest row in
buoys_csv_state/buoys_<region>_datawell.csv for the publisher.

Usage: python auswaves-datawell-proc.py [-s Site ...] [--dry-run] [--no-email] [--after ISO]
                                        [--datawell-path DIR]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths, proc
from wavebuoy_nrt.auswaves.alerts import AlertOutcome, radius_alert, time_gap_alert
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.auswaves.metadata import Site, load_sites
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.sources import datawell
from wavebuoy_nrt.auswaves.storage import AusWavesStorage
from wavebuoy_nrt.auswaves.transform.datawell import build_bulk, latest_position

SCRIPT = "auswaves-datawell-proc"
INSTRUMENT = "datawell"
ALERT_LOOKBACK = timedelta(days=31)  # always read the previous month too (MATLAB fallback)


@dataclass
class ProcInputs:
    f25: pd.DataFrame            # waves
    f80: pd.DataFrame            # GPS
    f82: pd.DataFrame            # temperature / current
    archive: proc.ArchiveDays    # existing daily CSVs


# =============================================================================
# EXTRACT
# =============================================================================

def extract(storage: AusWavesStorage, site: Site, window: proc.ProcWindow, now: datetime, datapath: str,
            log) -> ProcInputs:
    """Monthly Datawell files covering the window (+ previous month), and the existing daily CSVs."""
    if not site.datawell_name:
        raise ValueError("no datawell_name in buoys_metadata.csv")
    if not datawell.site_dir(datapath, site.datawell_name).is_dir():
        raise FileNotFoundError(f"Datawell folder not found: {datawell.site_dir(datapath, site.datawell_name)}")

    months = datawell.months_between(min(window.start, now - ALERT_LOOKBACK), now)
    tables = {}
    for code in ("F25", "F80", "F82"):
        tables[code], missing = datawell.read_months(datapath, site.datawell_name, code, months)
        for path in missing:
            log.debug(f"not found (yet): {path}")
    archive = proc.read_archive(storage, site, window, now)
    log.debug(f"months {months[0][0]}-{months[0][1]:02d}..{months[-1][0]}-{months[-1][1]:02d}: "
              + ", ".join(f"{c}={len(t)}" for c, t in tables.items())
              + f"; existing CSVs: {sum(content is not None for content, _ in archive.values())}/{len(archive)}")
    return ProcInputs(tables["F25"], tables["F80"], tables["F82"], archive)


# =============================================================================
# TRANSFORM
# =============================================================================

def transform(site: Site, inputs: ProcInputs, after: pd.Timestamp, log) -> pd.DataFrame:
    rows = build_bulk(site, inputs.f25, inputs.f80, inputs.f82, after)
    if not rows.empty:
        n_prior = proc.apply_qc(rows, inputs.archive)
        log.debug(f"QC window: {n_prior} previous row(s); new rows: {len(rows)}")
    return rows


# =============================================================================
# alerts
# =============================================================================

def check_alerts(site: Site, inputs: ProcInputs, now: datetime, send: bool, log) -> AlertOutcome:
    """Time gap + radius from the newest 0xF80 GPS fix (as MATLAB); time gap falls back
    to the newest 0xF25 record if there is no GPS file."""
    out = AlertOutcome()
    fix = latest_position(inputs.f80)
    newest = fix[0] if fix else (inputs.f25["_t"].iloc[-1] if not inputs.f25.empty else None)
    if newest is None:
        log.warning("no 0xF80/0xF25 data in the current or previous month; alerts not evaluated",
                    extra={"error_type": "NoWaveData"})
        return out
    out.newest_time = newest
    out.run(log, time_gap_alert, site, newest.to_pydatetime(), now, send)
    if fix:
        out.run(log, radius_alert, site, fix[1], fix[2], send)
    return out


# =============================================================================
# main
# =============================================================================

def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--after", default=None,
                   help="process records after this time (ISO, UTC) instead of the last archived row")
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
        emails="disabled" if args.no_email else "enabled",
        datawell_path=args.datawell_path or "from buoys_metadata.csv",
    )
    state_updates: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def process(site: Site, ctx) -> None:
        datapath = args.datawell_path or site.datawell_datapath
        window = proc.plan_processing_window(storage, site, now, args.after, ctx.at("plan"))
        inputs = extract(storage, site, window, now, datapath, ctx.at("extract"))
        rows = transform(site, inputs, window.after, ctx.at("transform"))
        if not rows.empty:
            outcome = proc.load_daily_csvs(storage, site, rows, inputs.archive, ctx.at("load"))
            if outcome.written:
                state_updates[(site.region, site.website_filename)].append(proc.state_update(site, rows))
        alerts = check_alerts(site, inputs, now, send=not args.no_email, log=ctx.at("alerts"))
        if rows.empty:
            proc.report_no_new_data(run, site, window, extra=alerts.summary)
        else:
            proc.report(run, site, storage, rows, {}, outcome, extra=alerts.summary, extra_failed=alerts.failed)

    for_each_site(run, sites, process)
    proc.save_state_updates(run, state_updates, INSTRUMENT, root)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
