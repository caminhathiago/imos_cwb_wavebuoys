"""AusWaves -- OMC (third-party wave buoys): fetch raw data and archive it.

Per site, in order:
  EXTRACT    OMC PortWeather API, observed waves for the last day (from_utc=-P1D);
  TRANSFORM  none needed -- the API table is archived as is (original column names);
  LOAD       raw_data/waves/YYYY/MM/<site>_YYYYMMDD.csv (no hdr/embedded level);
             records already archived are skipped -- S3 first, then local;
  alerts     transmission gap only (MATLAB wording, every run); OMC sends no
             position, so there is no out-of-radius alert;
  report     one status line per site in the run log.

Usage: python auswaves-omc-raw.py [-s Site ...] [--dry-run] [--no-email] [--from-utc -P1D]
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths
from wavebuoy_nrt.auswaves.alerts import AlertOutcome, time_gap_alert
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.auswaves.metadata import Site, load_sites
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.raw import ArchiveOutcome, archive_table, latest_raw_record
from wavebuoy_nrt.auswaves.sources.omc import RAW_KEYS, OmcClient
from wavebuoy_nrt.auswaves.storage import AusWavesStorage

SCRIPT = "auswaves-omc-raw"
INSTRUMENT = "omc"
STREAM = "waves"
TIME_COL = "time"


# =============================================================================
# EXTRACT
# =============================================================================

def extract(client: OmcClient, site: Site, from_utc: str, log) -> pd.DataFrame:
    waves = client.fetch_wave_data(site.serial, from_utc)
    log.debug(f"fetched {len(waves)} record(s) (from_utc={from_utc})")
    return waves


# =============================================================================
# LOAD
# =============================================================================

def load(storage: AusWavesStorage, site: Site, waves: pd.DataFrame, log) -> ArchiveOutcome:
    outcome = archive_table(storage, site.region, site.name, STREAM, waves, RAW_KEYS,
                            time_col=TIME_COL, sourced=False)
    for err in outcome.errors:
        log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})
    return outcome


# =============================================================================
# alerts
# =============================================================================

def check_alerts(storage: AusWavesStorage, site: Site, waves: pd.DataFrame, now: datetime, send: bool,
                 log) -> AlertOutcome:
    """Transmission gap, from the newest record (just fetched, else the newest archived)."""
    out = AlertOutcome()
    times = [pd.to_datetime(waves[TIME_COL], utc=True).max()] if not waves.empty else []
    archived = latest_raw_record(storage, site.region, site.name, STREAM, [None], now.date(), time_col=TIME_COL)
    if archived:
        times.append(archived["_time"])
    if not times:
        log.warning("no data in the last day nor in raw_data; time-gap alert not evaluated",
                    extra={"error_type": "NoWaveData"})
        return out
    out.newest_time = max(times)
    out.run(log, time_gap_alert, site, out.newest_time.to_pydatetime(), now, send)
    return out


# =============================================================================
# report
# =============================================================================

def report(run: logs.RunLog, site: Site, storage: AusWavesStorage, outcome: ArchiveOutcome,
           alerts: AlertOutcome) -> None:
    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
    detail = f"{outcome.summary()} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    if alerts.newest_time is not None:
        detail += f" | newest data {alerts.newest_time:%Y-%m-%d %H:%M} UTC"
    if alerts.summary:
        detail += f" | {alerts.summary}"

    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed or alerts.failed:
        status = logs.WARNING
    elif not any(outcome.added.values()):
        status = logs.NO_NEW_DATA
    else:
        status = logs.OK
    run.set_site_status(site.name, status, detail)


# =============================================================================
# main
# =============================================================================

def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--from-utc", default="-P1D",
                   help="OMC from_utc (ISO 8601 duration or time); default -P1D")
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
    )
    client = OmcClient()  # one access token for the whole run

    def process(site: Site, ctx) -> None:
        waves = extract(client, site, args.from_utc, ctx.at("extract"))
        outcome = load(storage, site, waves, ctx.at("load"))
        alerts = check_alerts(storage, site, waves, now, send=not args.no_email, log=ctx.at("alerts"))
        report(run, site, storage, outcome, alerts)

    for_each_site(run, sites, process)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
