"""AusWaves -- buoy alerts for every instrument (runs last in the hourly chain).

Per site, in order:
  upstream   did the script that feeds this site succeed in its last run (heartbeat)?
             sofar -> auswaves-sofar-raw, omc -> auswaves-omc-raw,
             datawell -> auswaves-datawell-raw;
  EXTRACT    latest known state from raw_data (ingest/status.py): newest record time,
             newest position, Sofar system data -- S3 and local copy, newer wins;
  alerts     * transmission gap (all) -- MATLAB wording, every run while it holds;
               SKIPPED when the upstream script failed for the site (logged as an ops
               issue instead, so a pipeline outage is not reported as silent buoys);
             * out of radius (sofar, datawell) -- MATLAB wording, every run;
  health     daily health summary (sofar), once per site and day on the first run at or
             after 10:00 AWST: the 24 h of raw_data/system up to 10:00 AWST -> one email
             when humidity max or mean >= 70 % and / or battery min or mean <= 3.8 V;
             recorded in <region>/alerts_state/health_summary_<region>.csv (a site with
             no system records yet, or whose email failed, is tried again next run);
  report     one status line per site in the run log.

After all sites: <region>/alerts_state/status_<region>.csv -- per site the newest data
time, humidity, battery voltage (latest record) and the humidity / battery threshold flags
of that record (S3 + local), for AusWaves Admin. A full run (no -s, all types) rewrites the
file; a partial run only updates its own sites' rows.

Usage: python auswaves-alerts.py [-s Site ...] [--types sofar omc datawell] [--no-email]
                                 [--ignore-upstream] [--health-summary-now]
       --health-summary-now: do the health summary of the latest window now, even if it
       was already done (testing; not recorded in health_summary_<region>.csv).
"""

from __future__ import annotations

import io
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, read_heartbeat, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.status import (
    BuoyStatus,
    datawell_status,
    newer,
    omc_status,
    sofar_status,
    sofar_system_window,
)
from wavebuoy_nrt.monitoring.alerts import (
    BATTERY_THRESHOLD,
    HUMIDITY_THRESHOLD,
    AlertOutcome,
    HealthStats,
    health_summary_alert,
    health_window,
    radius_alert,
    time_gap_alert,
)

SCRIPT = "auswaves-alerts"
TYPES = ("sofar", "omc", "datawell")
UPSTREAM = {
    "sofar": "auswaves-sofar-raw",
    "omc": "auswaves-omc-raw",
    "datawell": "auswaves-datawell-raw",
}
# an hourly script older than this is considered not running
UPSTREAM_MAX_AGE = timedelta(hours=2)


# =============================================================================
# upstream
# =============================================================================


def upstream_problem(
    site: Site, heartbeats: dict[str, dict | None], now: datetime
) -> str | None:
    """Why this site's data may be stale because of *our* pipeline (None = upstream fine)."""
    script = UPSTREAM[site.type]
    hb = heartbeats.get(script)

    if hb is None:
        return f"{script} has no heartbeat (never ran here?)"

    finished = pd.Timestamp(hb.get("finished_utc") or hb["finished"]).tz_convert("UTC")

    if now - finished > UPSTREAM_MAX_AGE:
        return f"{script} last finished {finished:%Y-%m-%d %H:%M} UTC (more than {UPSTREAM_MAX_AGE} ago)"

    if hb.get("exit_code") == logs.EXIT_RUN_FAILED:
        return f"{script} run failed (exit code 2) at {finished:%H:%M} UTC"

    sites = hb.get("sites")

    if sites is not None and site.name not in sites:
        return f"{script} did not process this site in its last run"

    if sites is not None and sites[site.name] == logs.ERROR:
        return f"{script} failed for this site at {finished:%H:%M} UTC"

    return None


# =============================================================================
# EXTRACT
# =============================================================================


def read_status(
    site: Site, storages: list[AusWavesStorage], now: datetime
) -> BuoyStatus:
    reader = {"sofar": sofar_status, "omc": omc_status, "datawell": datawell_status}[
        site.type
    ]
    status = reader(storages[0], site, now)

    for storage in storages[1:]:
        status = newer(status, reader(storage, site, now))

    return status


# =============================================================================
# alerts
# =============================================================================


def check_alerts(
    site: Site,
    status: BuoyStatus,
    upstream: str | None,
    now: datetime,
    send: bool,
    log,
) -> AlertOutcome:
    out = AlertOutcome(newest_time=status.newest_time)

    if upstream:
        log.warning(
            f"time-gap alert skipped: {upstream}",
            extra={"error_type": "UpstreamFailed"},
        )
    elif status.newest_time is None:
        log.warning(
            f"no data found ({status.source}); time-gap alert not evaluated",
            extra={"error_type": "NoWaveData"},
        )
    else:
        out.run(
            log, time_gap_alert, site, status.newest_time.to_pydatetime(), now, send
        )

    if site.type in ("sofar", "datawell") and status.lat is not None:
        out.run(log, radius_alert, site, status.lat, status.lon, send)

    return out


# =============================================================================
# health (daily summary of the Sofar system data)
# =============================================================================

HEALTH_COLUMNS = [
    "site",
    "summary_date",
    "window_start_utc",
    "window_end_utc",
    "readings",
    "humidity_mean",
    "humidity_min",
    "humidity_max",
    "battery_mean",
    "battery_min",
    "battery_max",
    "humidity_problem",
    "battery_problem",
    "emailed",
    "checked_utc",
]


def _num(x: float, fmt: str) -> str:
    return "" if pd.isna(x) else format(x, fmt)


def health_row(site: Site, stats: HealthStats, window, results, now: datetime) -> dict:
    start, end, day = window

    return {
        "site": site.name,
        "summary_date": day,
        "window_start_utc": _utc(start),
        "window_end_utc": _utc(end),
        "readings": stats.readings,
        "humidity_mean": _num(stats.humidity_mean, ".1f"),
        "humidity_min": _num(stats.humidity_min, ".1f"),
        "humidity_max": _num(stats.humidity_max, ".1f"),
        "battery_mean": _num(stats.battery_mean, ".3f"),
        "battery_min": _num(stats.battery_min, ".3f"),
        "battery_max": _num(stats.battery_max, ".3f"),
        "humidity_problem": int(stats.humidity_problem),
        "battery_problem": int(stats.battery_problem),
        "emailed": ",".join(r.kind for r in results if r.sent_to),
        "checked_utc": _utc(now),
    }


def health_summary(
    site: Site,
    storages: list[AusWavesStorage],
    window,
    done: dict[str, dict],
    out: AlertOutcome,
    now: datetime,
    args,
    log,
) -> bool:
    """The daily health summary of one Sofar site, unless already done for this window
    (``done``: health_summary_<region>.csv rows by site). Returns True when ``done`` was
    updated."""
    start, end, day = window

    if (
        not args.health_summary_now
        and done.get(site.name, {}).get("summary_date") == day
    ):
        return False

    records = sofar_system_window(storages, site, start, end)

    if records.empty:
        log.info(
            f"health summary {day}: no system records between {_utc(start)} and "
            f"{_utc(end)}; tried again next run"
        )
        return False

    stats = HealthStats.from_records(records)
    log.info(
        f"health summary {day} ({stats.readings} records): humidity "
        f"{stats.text('humidity')} | battery {stats.text('battery')}"
    )

    try:
        results = health_summary_alert(site, stats, start, end, send=not args.no_email)
    except Exception as e:
        out.failed = True
        log.error(
            f"health summary email failed (tried again next run): {type(e).__name__}: {e}",
            exc_info=True,
        )
        return False

    out.add(results)

    if args.health_summary_now:
        return False

    done[site.name] = health_row(site, stats, window, results, now)

    return True


def load_health_state(storage: AusWavesStorage, region: str, log) -> dict[str, dict]:
    relpath = paths.health_summary_relpath(region)
    content, source = storage.read_state_bytes(relpath)

    if not content:
        return {}

    try:
        df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)

        return {r["site"]: r for r in df.to_dict("records")}
    except Exception as e:
        log.warning(
            f"{relpath} ({source}) unreadable, starting empty (summaries may be "
            f"repeated today): {type(e).__name__}: {e}",
            extra={"error_type": "StateUnreadable"},
        )

        return {}


def save_health_states(
    run: logs.RunLog,
    storage: AusWavesStorage,
    states: dict[str, dict[str, dict]],
    changed: set[str],
) -> None:
    log = run.run_logger("health")

    for region in sorted(changed):
        relpath = paths.health_summary_relpath(region)

        try:
            df = pd.DataFrame(list(states[region].values()))
            content = (
                df.reindex(columns=HEALTH_COLUMNS)
                .sort_values("site")
                .to_csv(index=False, lineterminator="\n")
                .encode("utf-8")
            )
            result = storage.write_bytes(relpath, content)

            for err in result.errors:
                log.warning(
                    f"{relpath}: {err}",
                    extra={
                        "error_type": (
                            "S3PutFailed"
                            if err.startswith("S3")
                            else "LocalWriteFailed"
                        )
                    },
                )
        except Exception as e:
            log.error(
                f"could not save {relpath}: {type(e).__name__}: {e}", exc_info=True
            )


# =============================================================================
# report
# =============================================================================


def report(
    run: logs.RunLog,
    site: Site,
    status: BuoyStatus,
    alerts: AlertOutcome,
    upstream: str | None,
    now: datetime,
) -> None:
    parts = [site.type]

    if status.newest_time is not None:
        age_h = (now - status.newest_time.to_pydatetime()).total_seconds() / 3600
        parts.append(
            f"newest data {status.newest_time:%Y-%m-%d %H:%M} UTC ({age_h:.1f} h ago)"
        )

    if status.position_time is not None:
        parts.append(f"position {status.lat:.4f},{status.lon:.4f}")

    if status.system_reported_at:
        parts.append(f"humidity {status.humidity} | battery {status.battery_voltage} V")

    if upstream:
        parts.append("time-gap SKIPPED (upstream)")

    parts.append(alerts.summary or "no alerts")
    failed = alerts.failed or upstream is not None or status.newest_time is None
    run.set_site_status(
        site.name, logs.WARNING if failed else logs.OK, " | ".join(parts)
    )


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--types",
        nargs="+",
        choices=TYPES,
        default=list(TYPES),
        help="instrument types to check (default: all)",
    )
    p.add_argument(
        "--ignore-upstream",
        action="store_true",
        help="evaluate time-gap alerts even if the upstream script failed (manual runs)",
    )
    p.add_argument(
        "--health-summary-now",
        action="store_true",
        help="do the daily health summary of the latest window now, even if already "
        "done (testing; not recorded)",
    )

    return p.parse_args()


def select_sites(args) -> list[Site]:
    sites = [s for t in args.types for s in load_sites(t, args.metadata_file)]

    if args.sites:
        unknown = sorted(set(args.sites) - {s.name for s in sites})

        if unknown:
            raise ValueError(f"sites not found for types {args.types}: {unknown}")

        sites = [s for s in sites if s.name in args.sites]

    return sites


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    storages = (
        [storage]
        if storage.dry_run
        else [storage, AusWavesStorage(s3=None, local_root=root)]
    )
    sites = select_sites(args)
    heartbeats = {s: read_heartbeat(s, root) for s in UPSTREAM.values()}
    run.header(
        sites=f"{len(sites)} ({', '.join(f'{t}={sum(s.type == t for s in sites)}' for t in args.types)})",
        status_from=(
            "local only (dry run)"
            if storage.dry_run
            else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
        ),
        emails="disabled" if args.no_email else "enabled",
        upstream=(
            "ignored"
            if args.ignore_upstream
            else ", ".join(
                f"{s}: {'none' if hb is None else hb.get('finished')} exit {None if hb is None else hb.get('exit_code')}"
                for s, hb in heartbeats.items()
            )
        ),
    )
    window = health_window(now)  # daily health summary: latest 24 h to 10:00 AWST
    run.run_logger("health").info(
        f"health summary window {_utc(window[0])} - {_utc(window[1])} "
        f"({window[2]}, 10:00 AWST)"
        + (" -- forced (--health-summary-now)" if args.health_summary_now else "")
    )
    health_states: dict[str, dict[str, dict]] = {}  # region -> site -> row
    health_changed: set[str] = set()
    status_rows: dict[str, list[dict]] = defaultdict(
        list
    )  # region -> status_<region>.csv

    def process(site: Site, ctx) -> None:
        ctx.at("upstream")
        upstream = (
            None if args.ignore_upstream else upstream_problem(site, heartbeats, now)
        )
        log = ctx.at("extract")
        status = read_status(site, storages, now)
        log.debug(f"status from {status.source}: {status}")
        alerts = check_alerts(
            site,
            status,
            upstream,
            now,
            send=not args.no_email,
            log=ctx.at("alerts"),
        )

        if site.type == "sofar":
            if site.region not in health_states:
                health_states[site.region] = load_health_state(
                    storage, site.region, run.run_logger("health")
                )

            if health_summary(
                site,
                storages,
                window,
                health_states[site.region],
                alerts,
                now,
                args,
                ctx.at("health"),
            ):
                health_changed.add(site.region)

        report(run, site, status, alerts, upstream, now)
        status_rows[site.region].append(status_row(site, status, now))

    for_each_site(run, sites, process)
    save_health_states(run, storage, health_states, health_changed)
    full = not args.sites and set(args.types) == set(TYPES)
    save_status_files(run, storage, status_rows, full)


STATUS_COLUMNS = [
    "site",
    "type",
    "newest_data_utc",
    "humidity",
    "battery_voltage",
    "system_reported_utc",
    "humidity_alert",
    "battery_alert",
    "checked_utc",
]


def _utc(t) -> str:
    return "" if t is None else pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def status_row(site: Site, status: BuoyStatus, now: datetime) -> dict:
    """One row of status_<region>.csv; the alert flags use the thresholds of the
    humidity / battery alerts (monitoring/alerts.py)."""
    hum, bat = status.humidity, status.battery_voltage
    hum = None if hum is None or pd.isna(hum) else float(hum)
    bat = None if bat is None or pd.isna(bat) else float(bat)

    return {
        "site": site.name,
        "type": site.type,
        "newest_data_utc": _utc(status.newest_time),
        "humidity": "" if hum is None else f"{hum:g}",
        "battery_voltage": "" if bat is None else f"{bat:g}",
        "system_reported_utc": status.system_reported_at or "",
        "humidity_alert": int(hum is not None and hum >= HUMIDITY_THRESHOLD),
        "battery_alert": int(bat is not None and bat <= BATTERY_THRESHOLD),
        "checked_utc": _utc(now),
    }


def save_status_files(
    run: logs.RunLog,
    storage: AusWavesStorage,
    rows: dict[str, list[dict]],
    full: bool,
) -> None:
    """Write <region>/alerts_state/status_<region>.csv (a partial run keeps the rows of
    the sites it did not check)."""
    log = run.run_logger("status")

    for region, region_rows in rows.items():
        relpath = paths.alerts_status_relpath(region)

        try:
            new = pd.DataFrame(region_rows, columns=STATUS_COLUMNS)

            if not full:
                existing = storage.read_bytes(relpath)

                if existing:
                    old = pd.read_csv(
                        io.BytesIO(existing), dtype=str, keep_default_na=False
                    )
                    old = old[~old["site"].isin(new["site"])]
                    new = pd.concat([old.astype(str), new.astype(str)])

            content = (
                new.sort_values("site")[STATUS_COLUMNS]
                .to_csv(index=False, lineterminator="\n")
                .encode("utf-8")
            )
            result = storage.write_bytes(relpath, content)

            for err in result.errors:
                log.warning(
                    f"{relpath}: {err}",
                    extra={
                        "error_type": (
                            "S3PutFailed"
                            if err.startswith("S3")
                            else "LocalWriteFailed"
                        )
                    },
                )
        except Exception as e:
            log.error(
                f"could not save {relpath}: {type(e).__name__}: {e}", exc_info=True
            )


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
