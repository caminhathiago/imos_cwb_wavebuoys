"""AusWaves -- publish the regional website buoy lists, buoys_<region>.csv.

The proc scripts only write state files (<region>/buoys_csv_state/buoys_<short>_<instrument>.csv,
S3 first + local backup); this script is the single writer of buoys_<region>.csv.

Per region with state files, in order:
  EXTRACT    current buoys_<region>.csv: S3 <prefix><region>/<file>; else the local
             backup <root>/<region>/<file>; else (first run) --seed-dir/<region>/<file>;
             plus the state files (S3, else the local backup; an unreadable one is
             skipped with a warning) and, for rows with an empty first_updated, the first
             text_archive day of the site;
  TRANSFORM  update last_updated / first_updated / drifting positions by column label
             (see buoys_csv.py); every other byte is kept;
  LOAD       S3 first, then the local backup (also when unchanged but the backup is missing);
             nothing to update: the local backup is still refreshed if S3 differs (edits
             made with the metadata editor go to S3 only);
  report     one status line per region; site labels missing from the file are warnings.

Usage: python auswaves-buoys-csv-publish.py [--regions wawaves ...] [--seed-dir DIR]
                                            [--dry-run] [--no-email]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from wavebuoy_nrt.auswaves.buoys_csv import BuoysCsvUpdate, apply_states, read_states
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.core.ops import run_script
from wavebuoy_nrt.core.regions import REGIONS
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult


@dataclass
class Target:
    """One buoys_<region>.csv to publish."""

    region: str
    website_filename: str
    states: list[dict]

    @property
    def name(self) -> str:  # used as the 'site' in the run log
        return f"{self.region}/{self.website_filename}"

    @property
    def relpath(self) -> str:
        return paths.buoys_csv_relpath(self.region, self.website_filename)


@dataclass
class Current:
    content: bytes
    origin: str  # "S3" / "local backup" / "seed <path>"
    local_missing: bool


SCRIPT = "auswaves-buoys-csv-publish"


# =============================================================================
# plan
# =============================================================================


def find_targets(storage: AusWavesStorage, only: list[str] | None, log) -> list[Target]:
    """Every (region, buoys file) that has at least one state file."""
    targets = []

    for region in (r.folder for r in REGIONS.values()):
        if only and region not in only:
            continue

        for website_filename, states in read_states(storage, region, log).items():
            if states:
                targets.append(Target(region, website_filename, states))

    return targets


# =============================================================================
# EXTRACT
# =============================================================================


def read_current(
    storage: AusWavesStorage, target: Target, root: Path, seed_dir: Path | None
) -> Current | None:
    local = paths.local_path(target.relpath, root)
    content = storage.read_bytes(target.relpath) if not storage.dry_run else None

    if content is not None:
        return Current(content, "S3", not local.exists())

    if local.exists():
        return Current(local.read_bytes(), "local backup", False)

    if seed_dir is not None:
        seed = seed_dir / target.region / target.website_filename

        if seed.exists():
            return Current(seed.read_bytes(), f"seed {seed}", True)

    return None


def first_text_archive_times(
    storage: AusWavesStorage, target: Target, sites: list[str]
) -> dict[str, int | None]:
    """Midnight UTC of each site's first text_archive day (MATLAB search_buoy_archive)."""
    out = {}

    for site in sites:
        days = [
            paths.date_from_daily_name(rp)
            for rp in storage.list_relpaths(paths.text_archive_dir(target.region, site))
            if rp.endswith(".csv")
        ]
        out[site] = (
            int(datetime(*min(days).timetuple()[:3], tzinfo=timezone.utc).timestamp())
            if days
            else None
        )

    return out


def _needs_first_updated(content: bytes, sites: list[str]) -> list[str]:
    """Sites whose first_updated cell is empty (only those need an archive listing)."""
    probe = apply_states(
        content,
        [{"site": s, "last_updated": "0"} for s in sites],
        {s: 0 for s in sites},
    )

    return [
        c.site
        for c in probe.changed
        if any(x.startswith("first_updated") for x in c.changes)
    ]


# =============================================================================
# LOAD
# =============================================================================


def load(
    storage: AusWavesStorage,
    target: Target,
    update: BuoysCsvUpdate,
    current: Current,
    log,
) -> WriteResult | None:
    if (
        not update.changed
        and not current.local_missing
        and current.origin != "local backup"
    ):
        # nothing new from the buoys: still keep the local copy (the website file) in
        # step with S3, e.g. after an edit made with the metadata editor (S3 only)
        if storage.sync_local(target.relpath, current.content):
            log.info(
                "local copy updated from S3 (changed on S3 only, e.g. by the editor)"
            )

        return None

    result = storage.write_bytes(target.relpath, update.content)

    for err in result.errors:
        log.warning(
            err,
            extra={
                "error_type": (
                    "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"
                )
            },
        )

    return result


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--regions",
        nargs="+",
        default=None,
        help="only these region folders, e.g. wawaves vicwaves",
    )
    p.add_argument(
        "--seed-dir",
        default=None,
        help="folder with <region>/buoys_<short>.csv used when neither S3 nor the local backup "
        "has the file yet (first run)",
    )

    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    root = local_root(args)
    storage = make_storage(args)
    seed_dir = Path(args.seed_dir) if args.seed_dir else None
    targets = find_targets(storage, args.regions, run.run_logger("plan"))
    run.header(
        files=len(targets),
        storage=(
            "local only (dry run)"
            if storage.dry_run
            else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
        ),
        seed_dir=seed_dir or "-",
    )

    for target in targets:
        log = run.site(target.name)

        try:
            current = read_current(storage, target, root, seed_dir)

            if current is None:
                log.stage("extract").error(
                    f"{target.website_filename} not found on S3, in the local backup or in --seed-dir; not published",
                    extra={"error_type": "BuoysCsvMissing"},
                )
                run.set_site_status(
                    target.name, logs.ERROR, "no current file to update"
                )
                continue

            sites = [s["site"] for s in target.states]
            first = first_text_archive_times(
                storage, target, _needs_first_updated(current.content, sites)
            )

            update = apply_states(current.content, target.states, first)

            for site in update.missing_labels:
                log.stage("transform").warning(
                    f"label {site!r} not in {target.website_filename}; skipped",
                    extra={"error_type": "LabelNotFound"},
                )

            result = load(storage, target, update, current, log.stage("load"))

            for c in update.changed:
                log.stage("transform").info(f"{c.site}: " + "; ".join(c.changes))

            s3 = (
                "n/a (dry run)"
                if storage.dry_run
                else (
                    "-"
                    if result is None
                    else ("FAILED" if result.s3_ok is False else "ok")
                )
            )
            local = "-" if result is None else ("ok" if result.local_ok else "FAILED")
            detail = (
                f"from {current.origin} | {len(update.changed)} site(s) updated, "
                f"{len(update.unchanged)} unchanged, {len(update.missing_labels)} label(s) missing"
                f" | S3 {s3} | local {local}"
            )

            if result is not None and not result.ok:
                status = (
                    logs.ERROR
                    if (result.s3_ok is False and not result.local_ok)
                    else logs.WARNING
                )
            elif update.missing_labels:
                status = logs.WARNING
            elif not update.changed:
                status = logs.NO_NEW_DATA
            else:
                status = logs.OK

            run.set_site_status(target.name, status, detail)
        except Exception as e:
            log.error(f"{type(e).__name__}: {e}", exc_info=True)
            run.set_site_status(target.name, logs.ERROR, f"{type(e).__name__}: {e}")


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
