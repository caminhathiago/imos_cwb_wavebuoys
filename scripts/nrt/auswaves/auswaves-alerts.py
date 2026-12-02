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
             * internal humidity >= 70 % / battery <= 3.8 V (sofar) -- three emails,
               then muted 7 days;
  report     one status line per site in the run log.

Usage: python auswaves-alerts.py [-s Site ...] [--types sofar omc datawell] [--no-email]
                                 [--ignore-upstream]
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.mute import MuteState
from wavebuoy_nrt.core.ops import for_each_site, read_heartbeat, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.status import (
    BuoyStatus,
    datawell_status,
    newer,
    omc_status,
    sofar_status,
)
from wavebuoy_nrt.monitoring.alerts import (
    AlertOutcome,
    radius_alert,
    system_alerts,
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
    mute_state: MuteState | None,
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

    if site.type == "sofar" and mute_state is not None and status.system_reported_at:
        out.run(
            log,
            system_alerts,
            site,
            status.humidity,
            status.battery_voltage,
            status.system_reported_at,
            mute_state,
            now,
            send,
        )

    return out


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
    mute_states: dict[str, MuteState] = {}  # system alerts, one file per region (sofar)

    def process(site: Site, ctx) -> None:
        ctx.at("upstream")
        upstream = (
            None if args.ignore_upstream else upstream_problem(site, heartbeats, now)
        )
        log = ctx.at("extract")
        status = read_status(site, storages, now)
        log.debug(f"status from {status.source}: {status}")
        mute_state = None

        if site.type == "sofar":
            if site.region not in mute_states:
                mute_states[site.region] = MuteState(
                    storage,
                    paths.alerts_state_relpath(site.region, site.type),
                    log=run.run_logger("alerts"),
                )

            mute_state = mute_states[site.region]

        alerts = check_alerts(
            site,
            status,
            upstream,
            mute_state,
            now,
            send=not args.no_email,
            log=ctx.at("alerts"),
        )
        report(run, site, status, alerts, upstream, now)

    for_each_site(run, sites, process)
    save_mute_states(run, mute_states)


def save_mute_states(run: logs.RunLog, mute_states: dict[str, MuteState]) -> None:
    for region, state in mute_states.items():
        try:
            result = state.save()

            for err in result.errors:
                run.run_logger("alerts").warning(
                    f"alert state for {region}: {err}",
                    extra={
                        "error_type": (
                            "S3PutFailed"
                            if err.startswith("S3")
                            else "LocalWriteFailed"
                        )
                    },
                )
        except Exception as e:
            run.run_logger("alerts").error(
                f"could not save alert state for {region}: {type(e).__name__}: {e}",
                exc_info=True,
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
