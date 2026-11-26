"""AusWaves -- Sofar (Spotters / Smart Moorings): fetch raw data and archive it.

Per site, in order:
  plan       newest archived raw waves record -> fetch from 24 h before it
             (the overlap catches late HDR records); no history -> last 24 h;
  EXTRACT    Sofar API: wave-data (all streams, hdr + embedded, paginated),
             sensor-data and the latest-data system snapshot;
  TRANSFORM  API records -> one table per stream, original column names kept;
  LOAD       raw_data/<stream>/<hdr|embedded>/YYYY/MM/<site>_YYYYMMDD.csv
             (sensorData and system without the source level) -- S3 first, then local;
  alerts     transmission gap + out of radius (MATLAB wording, every run) and
             humidity / battery (three emails, then muted 7 days);
  report     one status line per site in the run log.

Usage: python auswaves-sofar-raw.py [-s Site ...] [--dry-run] [--no-email] [--start ISO --end ISO]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths
from wavebuoy_nrt.auswaves.alerts import radius_alert, system_alerts, time_gap_alert
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.auswaves.metadata import Site, load_sites
from wavebuoy_nrt.auswaves.mute import MuteState
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.raw import ArchiveOutcome, archive_table, latest_raw_record
from wavebuoy_nrt.auswaves.sources.sofar import (
    RAW_KEYS, STREAM_FLAGS, SofarClient, system_snapshot, tabulate_stream,
)
from wavebuoy_nrt.auswaves.storage import AusWavesStorage

SCRIPT = "auswaves-sofar-raw"
INSTRUMENT = "sofar"
OVERLAP = timedelta(hours=24)         # re-fetch window before the newest archived record
FIRST_LOOKBACK = timedelta(hours=24)  # sites without any raw history
MAX_BACKFILL = timedelta(days=31)     # never request more than this in one run


# =============================================================================
# data passed between the steps
# =============================================================================

@dataclass
class FetchWindow:
    start: datetime
    end: datetime
    newest_archived: dict | None  # newest raw waves record already archived (with '_time')


@dataclass
class SofarRaw:
    """What the Sofar API returned (records as dicts, untouched)."""
    wave_streams: dict[str, list[dict]]  # waves, wind, surfaceTemp, partitionData, ...
    sensor: list[dict]                   # sensor-data
    latest: dict                         # latest-data (system scalars)


@dataclass
class RawTable:
    """One stream ready to archive."""
    stream: str
    df: pd.DataFrame
    sourced: bool = True          # split into hdr/ and embedded/ by processing_source
    time_col: str = "timestamp"


@dataclass
class AlertOutcome:
    newest_time: pd.Timestamp | None = None
    notes: list[str] = field(default_factory=list)
    failed: bool = False


# =============================================================================
# plan
# =============================================================================

def plan_fetch_window(storage: AusWavesStorage, site: Site, now: datetime, args, log) -> FetchWindow:
    """Fetch from 24 h before the newest archived waves record (or the last 24 h);
    --start/--end override; never more than MAX_BACKFILL."""
    newest = latest_raw_record(storage, site.region, site.name, "waves", ["hdr", "embedded"], now.date())

    if args.start:
        start = parse_utc(args.start).to_pydatetime()
    elif newest:
        start = newest["_time"].to_pydatetime() - OVERLAP
    else:
        start = now - FIRST_LOOKBACK
    end = parse_utc(args.end).to_pydatetime() if args.end else now

    if end - start > MAX_BACKFILL and not args.start:
        log.warning(f"last raw record {newest['_time']:%Y-%m-%d %H:%M} UTC is older than {MAX_BACKFILL.days} days; "
                    f"fetching only the last {MAX_BACKFILL.days} days", extra={"error_type": "LongGap"})
        start = end - MAX_BACKFILL

    log.debug(f"fetch window {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC "
              f"(newest archived: {newest['_time'] if newest else 'none'})")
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
    log.debug("fetched " + ", ".join(f"{k}={len(v)}" for k, v in data.wave_streams.items())
              + f", sensorData={len(data.sensor)}")
    return data


# =============================================================================
# TRANSFORM
# =============================================================================

def transform(data: SofarRaw, now: datetime) -> list[RawTable]:
    """API records -> tables (original column names; spectra/partitions in long format)."""
    tables = [RawTable(stream, tabulate_stream(stream, data.wave_streams[stream])) for stream in STREAM_FLAGS]
    tables.append(RawTable("sensorData", tabulate_stream("sensorData", data.sensor), sourced=False))

    system = system_snapshot(data.latest, now)
    if not system.empty:
        system["reported_at"] = system["reported_at"].fillna(system["fetched_at"])
    tables.append(RawTable("system", system, sourced=False, time_col="reported_at"))
    return tables


def table(tables: list[RawTable], stream: str) -> pd.DataFrame:
    return next(t.df for t in tables if t.stream == stream)


# =============================================================================
# LOAD
# =============================================================================

def load(storage: AusWavesStorage, site: Site, tables: list[RawTable], log) -> ArchiveOutcome:
    """Merge each table into its daily raw_data files (S3 first, then local)."""
    outcome = ArchiveOutcome()
    for t in tables:
        archive_table(storage, site.region, site.name, t.stream, t.df, RAW_KEYS[t.stream],
                      time_col=t.time_col, sourced=t.sourced, outcome=outcome)
    for err in outcome.errors:
        log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})
    return outcome


# =============================================================================
# alerts
# =============================================================================

def check_alerts(site: Site, tables: list[RawTable], data: SofarRaw, window: FetchWindow,
                 mute_state: MuteState, now: datetime, send: bool, log) -> AlertOutcome:
    """Time gap + radius (from the newest wave record, fetched or archived) and humidity/battery."""
    out = AlertOutcome()

    def _run(fn, *a):
        try:
            res = fn(*a)
            for r in (res if isinstance(res, list) else [res]):
                if r.triggered:
                    out.notes.append(f"{r.kind}({r.detail}; sent {len(r.sent_to)})")
        except Exception as e:
            out.failed = True
            log.error(f"{fn.__name__} failed: {type(e).__name__}: {e}", exc_info=True)

    # newest wave record: just fetched, or else the newest already archived
    waves = table(tables, "waves").copy()
    if not waves.empty:
        waves["_time"] = pd.to_datetime(waves["timestamp"], utc=True)
        waves = waves.sort_values("_time")
    candidates = ([waves.iloc[-1].to_dict()] if not waves.empty else []) \
        + ([window.newest_archived] if window.newest_archived else [])
    newest = max(candidates, key=lambda r: r["_time"]) if candidates else None

    if newest is None:
        log.warning("no wave data in the fetch window nor in raw_data; time-gap/radius alerts not evaluated",
                    extra={"error_type": "NoWaveData"})
    else:
        out.newest_time = newest["_time"]
        _run(time_gap_alert, site, newest["_time"].to_pydatetime(), now, send)

        position = _newest_position(waves, window.newest_archived)
        if position is not None:
            _run(radius_alert, site, position[0], position[1], send)

    if data.latest:
        system = table(tables, "system")
        reported = system["reported_at"].iloc[0] if not system.empty else "unknown"
        _run(system_alerts, site, data.latest.get("humidity"), data.latest.get("batteryVoltage"),
             reported, mute_state, now, send)
    return out


def _newest_position(waves: pd.DataFrame, archived: dict | None) -> tuple[float, float] | None:
    """Newest lat/lon from the fetched waves, else from the newest archived record."""
    if not waves.empty:
        valid = waves.dropna(subset=["latitude", "longitude"])
        if not valid.empty:
            row = valid.iloc[-1]
            return float(row["latitude"]), float(row["longitude"])
    if archived and pd.notna(archived.get("latitude")) and pd.notna(archived.get("longitude")):
        return float(archived["latitude"]), float(archived["longitude"])
    return None


# =============================================================================
# report
# =============================================================================

def report(run: logs.RunLog, site: Site, storage: AusWavesStorage, outcome: ArchiveOutcome,
           alerts: AlertOutcome) -> None:
    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
    detail = f"{outcome.summary()} | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    if alerts.newest_time is not None:
        detail += f" | newest data {alerts.newest_time:%Y-%m-%d %H:%M} UTC"
    if alerts.notes:
        detail += " | alerts: " + ", ".join(alerts.notes)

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
    p.add_argument("--start", default=None, help="override fetch start (ISO, UTC), e.g. 2026-11-24T00:00:00Z")
    p.add_argument("--end", default=None, help="override fetch end (ISO, UTC); default now")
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
    mute_states: dict[str, MuteState] = {}  # one per region, saved at the end

    def process(site: Site, ctx) -> None:
        window = plan_fetch_window(storage, site, now, args, ctx.at("plan"))
        data = extract(site, window, ctx.at("extract"))
        ctx.at("transform")
        tables = transform(data, now)
        outcome = load(storage, site, tables, ctx.at("load"))

        mute_state = mute_states.setdefault(
            site.region, MuteState(paths.alerts_state_path(site.region, INSTRUMENT, root)))
        alerts = check_alerts(site, tables, data, window, mute_state, now,
                              send=not args.no_email, log=ctx.at("alerts"))
        report(run, site, storage, outcome, alerts)

    for_each_site(run, sites, process)
    save_mute_states(run, mute_states)


def save_mute_states(run: logs.RunLog, mute_states: dict[str, MuteState]) -> None:
    for region, state in mute_states.items():
        try:
            state.save()
        except Exception as e:
            run.run_logger("alerts").error(f"could not save alert state for {region}: {type(e).__name__}: {e}",
                                           exc_info=True)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
