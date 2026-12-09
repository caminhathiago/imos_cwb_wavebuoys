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
  SPECTRA    only when AUSWAVES_DATAWELL_SPECTRA = 1 (.env) or --spectra: the spectra of the
             same period (from the receiver files just read: 0xF20 energy, 0xF21 direction /
             spread, 0xF28 m2 / n2, 0xF80 position) in the Sofar frequencyData layout and
             direction convention (ingest/sources/datawell.frequency_data) + datawell_name,
             merged into raw_data/frequencyData/YYYY/MM/<name>_YYYYMMDD.csv (one file per
             UTC day; rows already archived are kept) -- S3 first, then local;
  report     one status line per site in the run log.

Alerts (time gap + radius from the newest 0xF80 fix) are checked by auswaves-alerts.py.

Usage: python auswaves-datawell-raw.py [-s Site ...] [--dry-run] [--no-email] [--hours 24]
                                       [--start ISO] [--datawell-path DIR] [--spectra]
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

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
class SpectraOutcome:
    days: int = 0  # daily frequencyData files written
    rows: int = 0  # rows added
    results: list[WriteResult] = field(default_factory=list)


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


def plan_start(now: datetime, args) -> datetime:
    return (
        parse_utc(args.start).to_pydatetime()
        if args.start
        else now - timedelta(hours=args.hours)
    )


def plan_months(now: datetime, args, log) -> list[tuple[int, int]]:
    start = plan_start(now, args)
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
# SPECTRA
# =============================================================================


def build_spectra(
    files: dict[tuple[int, int], list[Path]], start: datetime, datawell_name: str
) -> dict[date, pd.DataFrame]:
    """{UTC day: frequencyData rows} for the spectra from ``start`` (whole days), from the
    receiver files already listed for this run, + datawell_name. (The mirrored receiver
    files stay byte-for-byte copies: their file names carry the datawell_name.)"""
    tables = {code: [] for code in datawell.SPECTRA_CODES}

    for month_files in files.values():
        for f in month_files:
            for code in datawell.SPECTRA_CODES:
                if f"{{{code}}}" in f.name:
                    tables[code].append(datawell.read_monthly(f, code))

    joined = [
        pd.concat(tables[c], ignore_index=True) if tables[c] else pd.DataFrame()
        for c in datawell.SPECTRA_CODES
    ]
    spec = datawell.frequency_data(*joined)

    if spec.empty:
        return {}

    day = spec["timestamp"].str[:10]
    spec = spec[day >= start.date().isoformat()].assign(datawell_name=datawell_name)

    return {
        date.fromisoformat(d): g.reset_index(drop=True)
        for d, g in spec.groupby(spec["timestamp"].str[:10])
    }


def load_spectra(
    storage: AusWavesStorage, site: Site, daily: dict[date, pd.DataFrame], log
) -> SpectraOutcome:
    outcome = SpectraOutcome()

    for day, rows in sorted(daily.items()):
        relpath = paths.raw_relpath(site.region, site.name, "frequencyData", day, None)
        result, n = storage.upsert_csv(
            relpath, rows, ["timestamp", "frequency"], ["timestamp", "frequency"]
        )

        if result is not None:
            outcome.results.append(result)
            outcome.days += 1
            outcome.rows += n

            for err in result.errors:
                log.warning(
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
    spectra: SpectraOutcome | None = None,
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
        + (
            f" | spectra +{spectra.rows} row(s) in {spectra.days} day file(s)"
            if spectra is not None
            else ""
        )
        + f" | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    )

    results = outcome.results + (spectra.results if spectra is not None else [])
    s3_failed = any(r.s3_ok is False for r in results)
    local_failed = any(not r.local_ok for r in results)

    if s3_failed and local_failed:
        status = logs.ERROR
    elif s3_failed or local_failed:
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
    p.add_argument(
        "--spectra",
        action="store_true",
        help=f"also write raw_data/frequencyData (default: only when {datawell.SPECTRA_ENV}=1)",
    )

    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = load_sites(INSTRUMENT, args.metadata_file, args.sites)
    spectra_on = args.spectra or datawell.spectra_enabled()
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
        spectra=(
            "on (raw_data/frequencyData)"
            if spectra_on
            else f"off ({datawell.SPECTRA_ENV} not set)"
        ),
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
        spectra = None

        if spectra_on:
            daily = build_spectra(files, plan_start(now, args), site.datawell_name)
            spectra = load_spectra(storage, site, daily, ctx.at("spectra"))

        report(run, site, storage, plan, outcome, files, spectra)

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
