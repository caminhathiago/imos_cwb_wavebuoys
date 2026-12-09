"""AusWaves -- OMC (third-party wave buoys): fetch raw data and archive it.

Per site, in order:
  EXTRACT    OMC PortWeather API, observed waves for the last day (from_utc=-P1D);
  TRANSFORM  the API table as is (original column names) + omc_buoy_id (the OMC buoy
             the records were fetched for);
  LOAD       raw_data/waves/YYYY/MM/<site>_YYYYMMDD.csv (no hdr/embedded level);
             records already archived are skipped -- S3 first, then local;
  report     one status line per site in the run log.

The transmission-gap alert is checked by auswaves-alerts.py at the end of the chain.

Usage: python auswaves-omc-raw.py [-s Site ...] [--dry-run] [--no-email] [--from-utc -P1D]
"""

from __future__ import annotations

import sys

import pandas as pd

from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import ArchiveOutcome, archive_table
from wavebuoy_nrt.ingest.sources.omc import RAW_KEYS, OmcClient

SCRIPT = "auswaves-omc-raw"
INSTRUMENT = "omc"
STREAM = "waves"
TIME_COL = "time"
ID_COLUMN = "omc_buoy_id"  # added to the raw table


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


def load(
    storage: AusWavesStorage, site: Site, waves: pd.DataFrame, log
) -> ArchiveOutcome:
    outcome = archive_table(
        storage,
        site.region,
        site.name,
        STREAM,
        waves,
        RAW_KEYS,
        time_col=TIME_COL,
        sourced=False,
    )

    for err in outcome.errors:
        log.warning(
            err,
            extra={
                "error_type": (
                    "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"
                )
            },
        )

    return outcome


# =============================================================================
# report
# =============================================================================


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    waves: pd.DataFrame,
    outcome: ArchiveOutcome,
) -> None:
    s3 = (
        "n/a (dry run)"
        if storage.dry_run
        else ("FAILED" if outcome.s3_failed else "ok")
    )
    detail = f"{outcome.summary()} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"

    if not waves.empty:
        detail += f" | newest fetched {pd.to_datetime(waves[TIME_COL], utc=True).max():%Y-%m-%d %H:%M} UTC"
    else:
        detail += " | API returned no records"

    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed:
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
    p.add_argument(
        "--from-utc",
        default="-P1D",
        help="OMC from_utc (ISO 8601 duration or time); default -P1D",
    )

    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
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
    client = OmcClient()  # one access token for the whole run

    def process(site: Site, ctx) -> None:
        waves = extract(client, site, args.from_utc, ctx.at("extract"))

        if not waves.empty:  # TRANSFORM
            waves = waves.assign(**{ID_COLUMN: site.serial})

        outcome = load(storage, site, waves, ctx.at("load"))
        report(run, site, storage, waves, outcome)

    for_each_site(run, sites, process)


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
