"""AusWaves -- Sofar (Spotters / Smart Moorings): fetch raw data and archive it.

Per site, in order:
  plan       newest archived raw waves record -> fetch from 24 h before it
             (the overlap catches late HDR records); no history -> last 24 h;
  EXTRACT    Sofar API: wave-data (all streams, hdr + embedded, paginated),
             sensor-data and the latest-data system snapshot;
  TRANSFORM  API records -> one table per stream, original column names kept, plus
             spotter_id (the spotter the records were fetched for);
  LOAD       raw_data/<stream>/<hdr|embedded>/YYYY/MM/<site>_YYYYMMDD.csv
             (sensorData and system without the source level) -- S3 first, then local;
  report     one status line per site in the run log.

Alerts (time gap, radius, humidity/battery) are checked by auswaves-alerts.py at the
end of the chain, from what this script archived.

Usage: python auswaves-sofar-raw.py [-s Site ...] [--dry-run] [--no-email] [--start ISO --end ISO]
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
from wavebuoy_nrt.ingest.archive import ArchiveOutcome, archive_table, latest_raw_record
from wavebuoy_nrt.ingest.sources.sofar import (
    RAW_KEYS,
    STREAM_FLAGS,
    SofarClient,
    system_snapshot,
    tabulate_stream,
)
from wavebuoy_nrt.core.storage import AusWavesStorage

SCRIPT = "auswaves-sofar-raw"
INSTRUMENT = "sofar"
OVERLAP = timedelta(hours=24)  # re-fetch window before the newest archived record
FIRST_LOOKBACK = timedelta(hours=24)  # sites without any raw history
MAX_BACKFILL = timedelta(days=31)  # never request more than this in one run


# =============================================================================
# data passed between the steps
# =============================================================================


@dataclass
class FetchWindow:
    start: datetime
    end: datetime
    # newest raw waves record already archived (with '_time')
    newest_archived: dict | None


@dataclass
class SofarRaw:
    """What the Sofar API returned (records as dicts, untouched)."""

    wave_streams: dict[str, list[dict]]  # waves, wind, surfaceTemp, partitionData, ...
    sensor: list[dict]  # sensor-data
    latest: dict  # latest-data (system scalars)


@dataclass
class RawTable:
    """One stream ready to archive."""

    stream: str
    df: pd.DataFrame
    sourced: bool = True  # split into hdr/ and embedded/ by processing_source
    time_col: str = "timestamp"


# =============================================================================
# plan
# =============================================================================


def plan_fetch_window(
    storage: AusWavesStorage, site: Site, now: datetime, args, log
) -> FetchWindow:
    """Fetch from 24 h before the newest archived waves record (or the last 24 h);
    --start/--end override; never more than MAX_BACKFILL."""
    newest = latest_raw_record(
        storage, site.region, site.name, "waves", ["hdr", "embedded"], now.date()
    )

    if args.start:
        start = parse_utc(args.start).to_pydatetime()
    elif newest:
        start = newest["_time"].to_pydatetime() - OVERLAP
    else:
        start = now - FIRST_LOOKBACK

    end = parse_utc(args.end).to_pydatetime() if args.end else now

    if end - start > MAX_BACKFILL and not args.start:
        log.warning(
            f"last raw record {newest['_time']:%Y-%m-%d %H:%M} UTC is older than {MAX_BACKFILL.days} days; "
            f"fetching only the last {MAX_BACKFILL.days} days",
            extra={"error_type": "LongGap"},
        )
        start = end - MAX_BACKFILL

    log.debug(
        f"fetch window {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC "
        f"(newest archived: {newest['_time'] if newest else 'none'})"
    )

    return FetchWindow(start, end, newest)


# =============================================================================
# EXTRACT
# =============================================================================


def extract(site: Site, window: FetchWindow, log) -> SofarRaw:
    """Everything the Sofar API has for the window, plus the current system snapshot."""

    if not site.sofar_token:
        raise ValueError("no sofar_token in buoys_metadata.csv")

    client = SofarClient(site.sofar_token)
    data = SofarRaw(
        wave_streams=client.fetch_wave_data(site.serial, window.start, window.end),
        sensor=client.fetch_sensor_data(site.serial, window.start, window.end),
        latest=client.fetch_latest(site.serial),
    )
    log.debug(
        "fetched "
        + ", ".join(f"{k}={len(v)}" for k, v in data.wave_streams.items())
        + f", sensorData={len(data.sensor)}"
    )

    return data


# =============================================================================
# TRANSFORM
# =============================================================================


def transform(
    data: SofarRaw, now: datetime, spotter_id: str, before: datetime | None = None
) -> list[RawTable]:
    """API records -> tables (original column names; spectra/partitions in long format)
    + spotter_id; ``before``: drop records at or after it (backfill windows are end-exclusive).
    """
    tables = [
        RawTable(stream, tabulate_stream(stream, data.wave_streams[stream]))
        for stream in STREAM_FLAGS
    ]
    tables.append(
        RawTable(
            "sensorData", tabulate_stream("sensorData", data.sensor), sourced=False
        )
    )

    system = system_snapshot(data.latest, now)

    if not system.empty:
        system["reported_at"] = system["reported_at"].fillna(system["fetched_at"])

    tables.append(RawTable("system", system, sourced=False, time_col="reported_at"))

    for t in tables:
        if t.df.empty:
            continue

        if before is not None:
            t.df = t.df[pd.to_datetime(t.df[t.time_col], utc=True) < before]

        t.df = t.df.assign(**{ID_COLUMN: spotter_id})

    return tables


def table(tables: list[RawTable], stream: str) -> pd.DataFrame:
    return next(t.df for t in tables if t.stream == stream)


# =============================================================================
# LOAD
# =============================================================================


def load(
    storage: AusWavesStorage, site: Site, tables: list[RawTable], log
) -> ArchiveOutcome:
    """Merge each table into its daily raw_data files (S3 first, then local)."""
    outcome = ArchiveOutcome()

    for t in tables:
        archive_table(
            storage,
            site.region,
            site.name,
            t.stream,
            t.df,
            RAW_KEYS[t.stream],
            time_col=t.time_col,
            sourced=t.sourced,
            outcome=outcome,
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


def newest_data_time(
    tables: list[RawTable], window: FetchWindow
) -> pd.Timestamp | None:
    """Newest wave record: just fetched, or else the newest already archived."""
    times = []
    waves = table(tables, "waves")

    if not waves.empty:
        times.append(pd.to_datetime(waves["timestamp"], utc=True).max())

    if window.newest_archived:
        times.append(window.newest_archived["_time"])

    return max(times) if times else None


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    outcome: ArchiveOutcome,
    newest: pd.Timestamp | None,
) -> None:
    s3 = (
        "n/a (dry run)"
        if storage.dry_run
        else ("FAILED" if outcome.s3_failed else "ok")
    )
    detail = f"{outcome.summary()} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"

    if newest is not None:
        detail += f" | newest data {newest:%Y-%m-%d %H:%M} UTC"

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
        "--start",
        default=None,
        help="override fetch start (ISO, UTC), e.g. 2026-11-24T00:00:00Z",
    )
    p.add_argument(
        "--end", default=None, help="override fetch end (ISO, UTC); default now"
    )

    return p.parse_args()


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

    def process(site: Site, ctx) -> None:
        window = plan_fetch_window(storage, site, now, args, ctx.at("plan"))
        data = extract(site, window, ctx.at("extract"))
        ctx.at("transform")
        tables = transform(data, now)
        outcome = load(storage, site, tables, ctx.at("load"))
        report(run, site, storage, outcome, newest_data_time(tables, window))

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
