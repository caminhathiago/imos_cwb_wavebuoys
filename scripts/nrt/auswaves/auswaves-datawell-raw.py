"""AusWaves -- Datawell DWR4 (UWA-owned): copy the receiver files into raw_data, as they are.

The Datawell receiving software (Waves21) writes, on the VM, monthly {0xFxx} CSV files and
daily .dwtp files under <DATAWELL_DATAPATH>/<datawell_name>/YYYY/MM (e.g.
G:\\waved\\Dev_site\\2026\\12\\Dev_site{0xF25}2026-12.csv). This script mirrors every file of
those folders, byte for byte, to <region>/<name>/raw_data/YYYY/MM/ (``name`` is the site name
of buoys_metadata.csv, ``datawell_name`` only the receiver folder), so QC, the products and
the alerts never read the receiver folder (they parse the copies, see
wavebuoy_nrt/ingest/sources/datawell.py).

Per site, in order:
  plan       months to mirror: the months of the last --hours (default 24 h: the current
             month, plus the previous one on the 1st of a month); --start for a backfill;
  EXTRACT    every file of those receiver month folders (.csv and .dwtp);
  TRANSFORM  compare with the archived copies (S3 listing): a file is copied when it is
             missing or its size differs (the current month's files grow every 30 min);
             unchanged files only get their local copy repaired if missing;
  LOAD       raw_data/YYYY/MM/<file name as on the receiver> -- S3 first, then local;
  report     one status line per site in the run log.

Alerts (time gap + radius from the newest 0xF80 fix) are checked by auswaves-alerts.py.

Usage: python auswaves-datawell-raw.py [-s Site ...] [--dry-run] [--no-email] [--hours 24]
                                       [--start ISO] [--datawell-path DIR]
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult
from wavebuoy_nrt.ingest.sources import datawell

SCRIPT = "auswaves-datawell-raw"
INSTRUMENT = "datawell"
DATAPATH_ENV = "DATAWELL_DATAPATH"
CONTINUITY_CODE = "0xF25"


@dataclass
class CopyPlan:
    # (receiver file, relpath)
    to_copy: list[tuple[Path, str]] = field(default_factory=list)
    unchanged: list[tuple[Path, str]] = field(default_factory=list)


@dataclass
class CopyOutcome:
    results: list[WriteResult] = field(default_factory=list)
    repaired_local: int = 0

    @property
    def s3_failed(self) -> bool:
        return any(r.s3_ok is False for r in self.results)

    @property
    def local_failed(self) -> bool:
        return any(not r.local_ok for r in self.results)


# =============================================================================
# plan
# =============================================================================


def plan_months(now: datetime, args, log) -> list[tuple[int, int]]:
    start = (
        parse_utc(args.start).to_pydatetime()
        if args.start
        else now - timedelta(hours=args.hours)
    )
    months = datawell.months_between(start, now)
    log.debug(
        f"months to mirror: {', '.join(f'{y}-{m:02d}' for y, m in months)} (from {start:%Y-%m-%d %H:%M} UTC)"
    )

    return months


# =============================================================================
# EXTRACT
# =============================================================================


def extract(
    site: Site, months: list[tuple[int, int]], datapath: str, log
) -> dict[tuple[int, int], list[Path]]:
    """{(year, month): receiver files} -- every file of the receiver month folders."""

    if not site.datawell_name:
        raise ValueError("no datawell_name in buoys_metadata.csv")

    folder = datawell.site_dir(datapath, site.datawell_name)

    if not folder.is_dir():
        raise FileNotFoundError(f"Datawell folder not found: {folder}")

    files = {}

    for y, m in months:
        files[(y, m)] = datawell.receiver_files(datapath, site.datawell_name, y, m)
        log.debug(
            f"{y}-{m:02d}: {len(files[(y, m)])} receiver file(s) in "
            f"{datawell.month_dir(datapath, site.datawell_name, y, m)}"
        )

    return files


# =============================================================================
# TRANSFORM
# =============================================================================


def transform(
    storage: AusWavesStorage, site: Site, files: dict[tuple[int, int], list[Path]]
) -> CopyPlan:
    """Receiver files to copy: missing in the archive or a different size."""
    plan = CopyPlan()

    for (y, m), month_files in files.items():
        month_dir = paths.datawell_month_dir(site.region, site.name, y, m)
        archived = storage.list_sizes(month_dir)

        for f in month_files:
            rp = month_dir + f.name
            (
                plan.unchanged if archived.get(rp) == f.stat().st_size else plan.to_copy
            ).append((f, rp))

    return plan


# =============================================================================
# LOAD
# =============================================================================


def load(storage: AusWavesStorage, plan: CopyPlan, log) -> CopyOutcome:
    outcome = CopyOutcome()

    for f, rp in plan.to_copy:
        content_type = (
            "text/csv" if f.suffix.lower() == ".csv" else "application/octet-stream"
        )
        outcome.results.append(
            storage.write_bytes(rp, f.read_bytes(), content_type=content_type)
        )

    for f, rp in plan.unchanged:  # local self-repair, no S3 request
        local = paths.local_path(rp, storage.local_root)

        if not local.exists() or local.stat().st_size != f.stat().st_size:
            if storage.sync_local(rp, f.read_bytes()):
                outcome.repaired_local += 1

    for r in outcome.results:
        for err in r.errors:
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


def newest_record(files: dict[tuple[int, int], list[Path]]) -> str:
    """Newest 0xF25 time in the receiver files (for the status line)."""

    for key in sorted(files, reverse=True):
        for f in files[key]:
            if f"{{{CONTINUITY_CODE}}}" in f.name:
                df = datawell.read_monthly(f, CONTINUITY_CODE)

                if not df.empty:
                    return df[datawell.TIME_COL].max().replace("T", " ")[:16] + " UTC"

    return "none"


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    plan: CopyPlan,
    outcome: CopyOutcome,
    files: dict[tuple[int, int], list[Path]],
) -> None:
    s3 = (
        "n/a (dry run)"
        if storage.dry_run
        else ("FAILED" if outcome.s3_failed else "ok")
    )
    n_csv = sum(f.suffix.lower() == ".csv" for f, _ in plan.to_copy)
    mb = sum(f.stat().st_size for f, _ in plan.to_copy) / 1e6
    detail = (
        f"copied {len(plan.to_copy)} file(s) ({n_csv} csv, {len(plan.to_copy) - n_csv} other, {mb:.1f} MB), "
        f"unchanged {len(plan.unchanged)}"
        + (
            f", local repaired {outcome.repaired_local}"
            if outcome.repaired_local
            else ""
        )
        + f" | newest {CONTINUITY_CODE} {newest_record(files)}"
        + f" | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    )

    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed:
        status = logs.WARNING
    elif not plan.to_copy:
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
        "--hours",
        type=float,
        default=24,
        help="mirror the receiver months of the last N hours (default 24)",
    )
    p.add_argument(
        "--start",
        default=None,
        help="mirror every month from this time (ISO, UTC), e.g. a backfill",
    )
    p.add_argument(
        "--datawell-path",
        default=None,
        help=f"receiver root (default: {DATAPATH_ENV} in .env)",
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
        datawell_path=args.datawell_path
        or os.getenv(DATAPATH_ENV)
        or "from buoys_metadata.csv",
    )

    def process(site: Site, ctx) -> None:
        datapath = args.datawell_path or site.datawell_datapath

        if not datapath:
            raise EnvironmentError(
                f"{DATAPATH_ENV} is not set (see .env) and no --datawell-path given"
            )

        months = plan_months(now, args, ctx.at("plan"))
        files = extract(site, months, datapath, ctx.at("extract"))
        ctx.at("transform")
        plan = transform(storage, site, files)
        outcome = load(storage, plan, ctx.at("load"))
        report(run, site, storage, plan, outcome, files)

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
