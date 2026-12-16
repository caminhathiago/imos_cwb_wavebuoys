"""AusWaves -- QARTOD QC of every raw stream: raw_data -> qc/ (flags only).

Runs hourly in the chain after the *-raw scripts and before the *-proc scripts. Every raw
stream and processing source is qualified on its own (HDR and embedded separately); the
products (AusWaves CSVs now, AODN later) pick the flags of the records they use.

Per site (Sofar, Datawell and OMC sites of buoys_metadata.csv), in order:
  plan       re-qualify window = last --hours (default 48 h, longer than the 24 h raw
             re-fetch, so late and re-fetched records are always re-checked; the spike test
             needs the next point, so the newest flags change on the next run); the tests'
             look-back (mean/std window, flat-line time) is read before it but its flags are
             not rewritten ("historical flags are not changed");
             late records (a buoy uploading a backlog): the window is extended back to the
             oldest raw day of the last LATE_MAX_DAYS whose local raw file is newer than its
             local qc file (or has no qc file and was written after the previous QC run) --
             file times only, nothing is read for the check; no local mirror -> no extension;
             qc config = qc_config.csv rows of the site's ``qc_config_id``;
  EXTRACT    raw_data of the streams with QC'd variables (see wavebuoy_nrt/qc/streams.py);
  TRANSFORM  raw -> internal variables -> tests + summaries (wavebuoy_nrt/qc/qc.py);
  LOAD       qc/<stream>/[hdr|embedded/]YYYY/MM/<site>_YYYYMMDD.csv (Datawell: qc/waves/
             with position_qc from 0xF80, qc/sst/): rows in the window
             replaced, rows before kept; a file is only written when it changes --
             S3 first, then local;
  report     one status line per site in the run log.

The qc config file is AUSWAVES_QC_CONFIG_S3 (.env; S3 master mirrored to the local root),
else AUSWAVES_QC_CONFIG, else METADATA_PATH/qc_config.csv; --qc-config overrides them.

Usage: python auswaves-qc.py [-s Site ...] [--instruments sofar datawell omc] [--hours 48]
                             [--start ISO --end ISO] [--qc-config FILE] [--dry-run] [--no-email]

Re-qualify one site over any period (e.g. after a qc config change), then push the new
flags into the AusWaves CSVs:
    python auswaves-qc.py -s Hillarys --start 2026-11-01 --end 2026-11-10
    python auswaves-sofar-proc.py -s Hillarys --refresh-flags-from 2026-11-01
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.qc import qc
from wavebuoy_nrt.auswaves.proc import days_between
from wavebuoy_nrt.qc.streams import STREAMS, qualify, write_qc_days
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import load_raw
from wavebuoy_nrt.ingest.sources import datawell

SCRIPT = "auswaves-qc"
INSTRUMENTS = ("sofar", "datawell", "omc")
# rate of change / spike neighbours before the window
NEIGHBOUR_MARGIN = timedelta(hours=6)
SUMMARIES = (
    "waves_qc",
    "sea_qc",
    "swell_qc",
    "surface_temp_qc",
    "bottom_temp_qc",
    "position_qc",
)
LATE_MAX_DAYS = 31  # as the proc scripts' catch-up limit


# =============================================================================
# plan
# =============================================================================


def previous_run_utc(root: Path) -> float | None:
    """End of the previous QC run (its heartbeat), as a POSIX time; None if unknown."""

    try:
        hb = json.loads(paths.heartbeat_path(SCRIPT, root).read_text(encoding="utf-8"))
        return pd.Timestamp(hb["finished_utc"]).timestamp()
    except Exception:
        return None


def late_raw_days(
    site: Site, root: Path, before: date, now: datetime, previous_run: float | None
) -> list[tuple[date, Path]]:
    """Raw days up to ``before`` (the window start day, only partly in the window; last
    LATE_MAX_DAYS) with records QC has not seen:
    (day, local qc file) where the local raw file is newer than its qc file, or has no qc
    file and was written after the previous QC run. File times only."""
    out = []

    for spec in STREAMS[site.type]:
        if datawell.is_code(spec.stream):
            continue  # monthly files change every run (receiver writes in time order): 48 h window only

        for source in spec.sources:
            for d in days_between(
                now - timedelta(days=LATE_MAX_DAYS),
                datetime.combine(before, datetime.min.time()),
            ):
                if d > before:  # the start day is only partly in the window
                    continue

                raw = paths.local_path(
                    paths.raw_relpath(site.region, site.name, spec.stream, d, source),
                    root,
                )

                try:
                    raw_mtime = raw.stat().st_mtime
                except OSError:
                    continue

                qcf = paths.local_path(
                    paths.qc_relpath(site.region, site.name, spec.stream, d, source),
                    root,
                )

                try:
                    late = raw_mtime > qcf.stat().st_mtime
                except OSError:
                    late = previous_run is not None and raw_mtime > previous_run

                if late:
                    out.append((d, qcf))

    return out


def plan(
    site: Site, args, now: datetime, log, root: Path, previous_run: float | None
) -> tuple[qc.QcConfig, pd.Timestamp, pd.Timestamp, list, list]:
    if site.qc_config_id is None:
        raise ValueError("qc_config_id is empty in buoys_metadata.csv")

    config = qc.load_qc_config(args.qc_config, site.qc_config_id)
    end = parse_utc(args.end) or pd.Timestamp(now)
    start = parse_utc(args.start) or end - timedelta(hours=args.hours)
    late = []

    if not (args.start or args.end):
        late = late_raw_days(site, root, start.date(), now, previous_run)

        if late:
            first = min(d for d, _ in late)
            start = pd.Timestamp(first, tz="UTC")
            log.info(
                f"late records: raw day(s) {sorted({str(d) for d, _ in late})} changed since their QC; "
                f"window extended to {first}"
            )

    lookback = timedelta(hours=config.lookback_hours()) + NEIGHBOUR_MARGIN
    raw_days = days_between((start - lookback).to_pydatetime(), end.to_pydatetime())
    log.debug(
        f"qc config {config.config_id} ({config.version}): {', '.join(config.thresholds)}; "
        f"window {start:%Y-%m-%d %H:%M}..{end:%Y-%m-%d %H:%M} UTC; look-back {lookback}; "
        f"raw days {raw_days[0]}..{raw_days[-1]}"
    )

    return config, start, end, raw_days, late


def mark_late_days_done(
    late: list[tuple[date, Path]], storage: AusWavesStorage
) -> None:
    """Late days whose qc file did not change (same flags) keep an old file time: touch the
    local qc file so the next run does not re-detect them."""

    if storage.dry_run:
        return

    for _, qcf in late:
        if qcf.exists():
            os.utime(qcf)


# =============================================================================
# EXTRACT + TRANSFORM + LOAD (per stream)
# =============================================================================


def qualify_site(
    storage: AusWavesStorage,
    site: Site,
    config: qc.QcConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    raw_days: list,
    ctx,
) -> dict:
    outcome = {"streams": {}, "results": [], "unchanged": 0}
    # for the sea/swell <- bulk waves rule
    qualified: dict[tuple[str, str | None], pd.DataFrame] = {}

    for spec in STREAMS[site.type]:
        for source in spec.sources:
            label = f"{spec.stream}/{source}" if source else spec.stream
            # EXTRACT
            raw = load_raw(
                storage, site.region, site.name, spec.stream, source, raw_days
            )
            positions = (
                load_raw(
                    storage,
                    site.region,
                    site.name,
                    spec.position_from,
                    source,
                    raw_days,
                )
                if spec.position_from
                else None
            )
            bulk = qualified.get((spec.bulk_from, source)) if spec.bulk_from else None
            flags = qualify(
                raw,
                spec,
                config,
                source,
                bulk,  # TRANSFORM
                deployment=(
                    site.deploy_lat,
                    site.deploy_lon,
                    site.deploy_depth,
                    site.search_rad,
                ),
                positions=positions,
            )
            qualified[(spec.stream, source)] = flags

            if flags.empty:
                ctx.at("transform").debug(f"{label}: no data or no enabled variables")
                continue

            in_window = flags[(flags["_t"] >= start) & (flags["_t"] <= end)]

            if in_window.empty:
                ctx.at("transform").debug(f"{label}: no records in the window")
                continue

            results, n_rows, unchanged = write_qc_days(
                storage,
                site.region,
                site.name,
                spec.stream,  # LOAD
                source,
                flags,
                start,
                end,
            )
            outcome["results"] += results
            outcome["unchanged"] += unchanged
            counts = {
                c: Counter(in_window[c].dropna().astype(int))
                for c in SUMMARIES
                if c in in_window
            }
            outcome["streams"][label] = (len(in_window), counts)

            for r in results:
                for err in r.errors:
                    ctx.at("load").warning(
                        err,
                        extra={
                            "error_type": (
                                "S3PutFailed"
                                if err.startswith("S3")
                                else "LocalWriteFailed"
                            )
                        },
                    )

    return outcome


# =============================================================================
# report
# =============================================================================


def _counts(c: Counter) -> str:
    return "/".join(f"{k}:{c[k]}" for k in sorted(c))


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    config: qc.QcConfig,
    outcome: dict,
) -> None:
    if not outcome["streams"]:
        run.set_site_status(
            site.name,
            logs.NO_NEW_DATA,
            f"no raw records in the window (qc config {config.config_id})",
        )
        return

    s3_failed = any(r.s3_ok is False for r in outcome["results"])
    local_failed = any(not r.local_ok for r in outcome["results"])
    parts = []

    for label, (n, counts) in outcome["streams"].items():
        flags = " ".join(
            f"{c.removesuffix('_qc')}[{_counts(v)}]" for c, v in counts.items()
        )
        parts.append(f"{label} {n} {flags}".strip())

    s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if s3_failed else "ok")
    detail = (
        f"config {config.config_id} ({config.version}) | "
        + " | ".join(parts)
        + f" | files written {len(outcome['results'])}, unchanged {outcome['unchanged']}"
        + f" | S3 {s3} | local {'FAILED' if local_failed else 'ok'}"
    )
    status = (
        logs.ERROR
        if (s3_failed and local_failed)
        else logs.WARNING if (s3_failed or local_failed) else logs.OK
    )
    run.set_site_status(site.name, status, detail)


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--instruments", nargs="+", default=list(INSTRUMENTS), choices=INSTRUMENTS
    )
    p.add_argument(
        "--hours", type=float, default=48, help="re-qualify window (default 48 h)"
    )
    p.add_argument(
        "--start", default=None, help="window start (ISO, UTC), e.g. to backfill"
    )
    p.add_argument("--end", default=None, help="window end (ISO, UTC; default now)")
    p.add_argument(
        "--qc-config",
        default=None,
        help=f"qc_config csv (default: {qc.QC_CONFIG_S3_ENV}, else {qc.QC_CONFIG_ENV}, "
        "else METADATA_PATH/qc_config.csv)",
    )
    args = p.parse_args()
    args.qc_config = str(args.qc_config or qc.default_qc_config_file())

    return args


def _sites(args) -> list[Site]:
    sites = []

    for instrument in args.instruments:
        all_of_type = load_sites(instrument, args.metadata_file)

        if args.sites:
            all_of_type = [s for s in all_of_type if s.name in args.sites]

        sites += all_of_type

    if args.sites:
        unknown = sorted(set(args.sites) - {s.name for s in sites})

        if unknown:
            raise ValueError(f"sites not found for {args.instruments}: {unknown}")

    return sites


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = _sites(args)
    run.header(
        sites=len(sites),
        qc_config=args.qc_config,
        storage=(
            "local only (dry run)"
            if storage.dry_run
            else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
        ),
    )

    previous_run = previous_run_utc(root)

    def process(site: Site, ctx) -> None:
        config, start, end, raw_days, late = plan(
            site, args, now, ctx.at("plan"), root, previous_run
        )
        outcome = qualify_site(storage, site, config, start, end, raw_days, ctx)
        report(run, site, storage, config, outcome)

        if not any(r.s3_ok is False or not r.local_ok for r in outcome["results"]):
            mark_late_days_done(late, storage)

    # sites are independent (own raw / qc files): several at a time (--workers)
    for_each_site(run, sites, process, workers=args.workers, parallel=True)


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
