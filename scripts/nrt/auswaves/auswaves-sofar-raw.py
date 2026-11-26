"""AusWaves -- Sofar (Spotters / Smart Moorings): fetch raw data and archive it.

Per site:
  1. continuity: newest archived raw waves record (S3) -> fetch from 24 h before it
     (24 h overlap catches late HDR records); no history -> last 24 h;
  2. fetch wave-data (all streams, hdr + embedded, paginated), sensor-data and the
     latest-data system snapshot;
  3. archive to raw_data/<stream>/<hdr|embedded>/YYYY/MM/<site>_YYYYMMDD.csv
     (sensorData and system without the source level) -- S3 first, then local;
  4. alerts: transmission gap + out of radius (MATLAB wording, every run) and
     humidity / battery (three emails, then muted 7 days).

Usage: python auswaves-sofar-raw.py [-s Site ...] [--dry-run] [--no-email] [--start ISO --end ISO]
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths
from wavebuoy_nrt.auswaves.alerts import radius_alert, system_alerts, time_gap_alert
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.auswaves.metadata import load_sites
from wavebuoy_nrt.auswaves.mute import MuteState
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.raw import ArchiveOutcome, archive_table, latest_raw_record
from wavebuoy_nrt.auswaves.sources.sofar import (
    RAW_KEYS, STREAM_FLAGS, SofarClient, system_snapshot, tabulate_stream,
)

SCRIPT = "auswaves-sofar-raw"
INSTRUMENT = "sofar"
OVERLAP = timedelta(hours=24)        # re-fetch window before the newest archived record
FIRST_LOOKBACK = timedelta(hours=24)  # sites without any raw history
MAX_BACKFILL = timedelta(days=31)     # never request more than this in one run


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--start", default=None, help="override fetch start (ISO, UTC), e.g. 2026-11-24T00:00:00Z")
    p.add_argument("--end", default=None, help="override fetch end (ISO, UTC); default now")
    return p.parse_args()


def _utc(value: str | None) -> datetime | None:
    return pd.Timestamp(value).tz_convert("UTC").to_pydatetime() if value and pd.Timestamp(value).tzinfo \
        else (pd.Timestamp(value).tz_localize("UTC").to_pydatetime() if value else None)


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
    alert_states: dict[str, MuteState] = {}

    def process(site, ctx):
        log = ctx.at("continuity")
        latest = latest_raw_record(storage, site.region, site.name, "waves", ["hdr", "embedded"], now.date())
        start = _utc(args.start) or ((latest["_time"].to_pydatetime() - OVERLAP) if latest else now - FIRST_LOOKBACK)
        end = _utc(args.end) or now
        if end - start > MAX_BACKFILL and not args.start:
            log.warning(f"last raw record {latest['_time']:%Y-%m-%d %H:%M} UTC is older than {MAX_BACKFILL.days} days; "
                        f"fetching only the last {MAX_BACKFILL.days} days", extra={"error_type": "LongGap"})
            start = end - MAX_BACKFILL
        log.debug(f"fetch window {start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC "
                  f"(newest archived: {latest['_time'] if latest else 'none'})")

        log = ctx.at("fetch")
        if not site.sofar_token:
            raise ValueError("no sofar_token in buoys_metadata.csv")
        client = SofarClient(site.sofar_token)
        streams = client.fetch_wave_data(site.serial, start, end)
        sensor = client.fetch_sensor_data(site.serial, start, end)
        latest_data = client.fetch_latest(site.serial)
        log.debug("fetched " + ", ".join(f"{k}={len(v)}" for k, v in streams.items()) + f", sensorData={len(sensor)}")

        ctx.at("archive")
        outcome = ArchiveOutcome()
        for stream in STREAM_FLAGS:
            archive_table(storage, site.region, site.name, stream, tabulate_stream(stream, streams[stream]),
                          RAW_KEYS[stream], outcome=outcome)
        archive_table(storage, site.region, site.name, "sensorData", tabulate_stream("sensorData", sensor),
                      RAW_KEYS["sensorData"], sourced=False, outcome=outcome)
        system = system_snapshot(latest_data, now)
        if not system.empty:
            system["reported_at"] = system["reported_at"].fillna(system["fetched_at"])
        archive_table(storage, site.region, site.name, "system", system, RAW_KEYS["system"],
                      time_col="reported_at", sourced=False, outcome=outcome)
        log = ctx.at("archive")
        for err in outcome.errors:
            log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})

        # ---------------------------------------------------------------- alerts
        log = ctx.at("alerts")
        alert_notes, alert_failed = [], False
        waves = tabulate_stream("waves", streams["waves"])
        candidates = []
        if not waves.empty:
            waves["_time"] = pd.to_datetime(waves["timestamp"], utc=True)
            candidates.append(waves.sort_values("_time").iloc[-1].to_dict())
        if latest:
            candidates.append(latest)
        newest = max(candidates, key=lambda r: r["_time"]) if candidates else None

        def _alert(fn, *a):
            nonlocal alert_failed
            try:
                res = fn(*a)
                for r in (res if isinstance(res, list) else [res]):
                    if r.triggered:
                        alert_notes.append(f"{r.kind}({r.detail}; sent {len(r.sent_to)})")
            except Exception as e:
                alert_failed = True
                log.error(f"{fn.__name__} failed: {type(e).__name__}: {e}", exc_info=True)

        if newest is None:
            log.warning("no wave data in the fetch window nor in raw_data; time-gap/radius alerts not evaluated",
                        extra={"error_type": "NoWaveData"})
        else:
            _alert(time_gap_alert, site, newest["_time"].to_pydatetime(), now, not args.no_email)
            pos = None
            if not waves.empty:
                valid = waves.dropna(subset=["latitude", "longitude"])
                if not valid.empty:
                    pos = valid.sort_values("_time").iloc[-1]
            if pos is None and latest and pd.notna(latest.get("latitude")) and pd.notna(latest.get("longitude")):
                pos = latest
            if pos is not None:
                _alert(radius_alert, site, float(pos["latitude"]), float(pos["longitude"]), not args.no_email)

        if latest_data:
            state = alert_states.setdefault(site.region, MuteState(paths.alerts_state_path(site.region, INSTRUMENT, root)))
            reported = system["reported_at"].iloc[0] if not system.empty else "unknown"
            _alert(system_alerts, site, latest_data.get("humidity"), latest_data.get("batteryVoltage"),
                   reported, state, now, not args.no_email)

        # ---------------------------------------------------------------- status
        s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if outcome.s3_failed else "ok")
        local = "FAILED" if outcome.local_failed else "ok"
        detail = f"{outcome.summary()} | S3 {s3} | local {local}"
        if newest is not None:
            detail += f" | newest data {newest['_time']:%Y-%m-%d %H:%M} UTC"
        if alert_notes:
            detail += " | alerts: " + ", ".join(alert_notes)
        if outcome.s3_failed and outcome.local_failed:
            status = logs.ERROR
        elif outcome.s3_failed or outcome.local_failed or alert_failed:
            status = logs.WARNING
        elif not outcome.added or not any(outcome.added.values()):
            status = logs.NO_NEW_DATA
        else:
            status = logs.OK
        run.set_site_status(site.name, status, detail)

    for_each_site(run, sites, process)

    for region, state in alert_states.items():
        try:
            state.save()
        except Exception as e:
            run.run_logger("alerts").error(f"could not save alert state for {region}: {type(e).__name__}: {e}",
                                           exc_info=True)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
