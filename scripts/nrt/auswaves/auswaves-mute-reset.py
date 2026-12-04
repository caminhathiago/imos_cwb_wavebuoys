"""AusWaves -- list and reset the "three emails, then mute 7 days" states (manual tool).

Mute files (CSV: key,sends,last_sent,muted_until):
  ops     alerts_state/ops/ops_<script>.csv       ops error emails, S3 + local
          alerts_state/ops/ops_watchdog.csv       the watchdog's own file, local only
  alerts  <region>/alerts_state/alerts_<region>_<instrument>.csv
                                                  buoy humidity / battery alerts, S3 + local

Without --clear nothing is changed: the matching entries are listed. With --clear the
matching entries are removed (counter and mute), so the next occurrence is emailed again
and starts a new count. Other entries are kept as they are.

Do not reset while a chain is running: that run would save its old state over the reset.
The script checks launcher_history.log and refuses unless --force.

Usage:
  python auswaves-mute-reset.py                                   # list everything
  python auswaves-mute-reset.py --muted-only                      # list muted keys only
  python auswaves-mute-reset.py --writer watchdog --clear         # clear the watchdog file
  python auswaves-mute-reset.py --writer aodn-netcdf --match QcFlagsMissing --clear
  python auswaves-mute-reset.py --scope alerts --region wawaves --match Hillarys --clear
  python auswaves-mute-reset.py --clear --yes                     # clear everything, no prompt
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.chains import running_chains
from wavebuoy_nrt.core.mute import COLUMNS
from wavebuoy_nrt.core.regions import REGIONS
from wavebuoy_nrt.core.storage import AusWavesStorage, atomic_write_bytes

load_dotenv()

# written by the watchdog on its machine
LOCAL_ONLY = {paths.ops_state_relpath("watchdog")}


@dataclass
class MuteFile:
    relpath: str
    source: str  # 'S3' | 'local'
    rows: pd.DataFrame
    line_end: str = "\n"
    note: str = ""  # e.g. S3 and local copies differ
    clear: list[int] = field(default_factory=list)  # row indices to remove

    @property
    def scope(self) -> str:
        return (
            "ops" if self.relpath.startswith(paths.ALERTS_STATE + "/ops/") else "alerts"
        )

    @property
    def writer(self) -> str:
        name = Path(self.relpath).stem
        return name[len("ops_") :] if self.scope == "ops" else name[len("alerts_") :]

    @property
    def region(self) -> str | None:
        return None if self.scope == "ops" else self.relpath.split("/")[0]


# =============================================================================
# find and read
# =============================================================================


def mute_relpaths(storage: AusWavesStorage, root: Path) -> list[str]:
    """Every mute file on S3 and/or locally."""
    dirs = [f"{paths.ALERTS_STATE}/ops/"]
    dirs += [f"{r.folder}/{paths.ALERTS_STATE}/" for r in REGIONS.values()]
    found = set()

    for d in dirs:
        if not storage.dry_run:
            found |= {rp for rp in storage.list_relpaths(d) if rp.endswith(".csv")}

        local = paths.local_path(d, root)

        if local.exists():
            found |= {
                p.relative_to(root).as_posix()
                for p in local.glob("*.csv")
                if not p.name.startswith(".")
            }

    return sorted(found)


def read_mute_file(storage: AusWavesStorage, root: Path, relpath: str) -> MuteFile:
    """The copy the pipelines use (S3, else local; local only for the watchdog file)."""
    p = paths.local_path(relpath, root)
    local = p.read_bytes() if p.exists() else None
    note = ""

    if relpath in LOCAL_ONLY or storage.dry_run:
        content, source = local, ("local" if local is not None else "none")
    else:
        content, source = storage.read_state_bytes(relpath)

        if source == "S3" and local is not None and local != content:
            note = (
                f"S3 copy ({len(content)} B) differs from the local copy ({len(local)} B); "
                "the pipelines use the S3 copy"
            )
        elif source == "local":
            note = "no S3 copy; the pipelines use the local copy"

    if not content:
        return MuteFile(relpath, source, pd.DataFrame(columns=COLUMNS), note=note)

    rows = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    line_end = "\r\n" if b"\r\n" in content else "\n"

    return MuteFile(
        relpath, source, rows.reindex(columns=COLUMNS, fill_value=""), line_end, note
    )


# =============================================================================
# select
# =============================================================================


def status(row, now: datetime) -> str:
    until = row["muted_until"]

    if until and datetime.fromisoformat(until) > now:
        return "MUTED"

    if until:
        return "mute expired"

    return f"{row['sends'] or 0} sent" if row["last_sent"] else "-"


def select(files: list[MuteFile], args, now: datetime) -> None:
    patterns = [re.compile(re.escape(m), re.IGNORECASE) for m in args.match or []]

    for f in files:
        if args.scope != "all" and f.scope != args.scope:
            continue

        if args.writer and f.writer not in args.writer:
            continue

        if args.region and f.region not in args.region:
            continue

        for i, row in f.rows.iterrows():
            if patterns and not all(p.search(row["key"]) for p in patterns):
                continue

            if args.muted_only and status(row, now) != "MUTED":
                continue

            f.clear.append(i)


# =============================================================================
# write
# =============================================================================


def write(storage: AusWavesStorage, root: Path, f: MuteFile) -> str:
    kept = f.rows.drop(index=f.clear)
    buf = io.StringIO()
    kept.to_csv(buf, index=False, lineterminator=f.line_end)
    data = buf.getvalue().encode("utf-8")

    if f.relpath in LOCAL_ONLY or storage.dry_run:
        atomic_write_bytes(paths.local_path(f.relpath, root), data)
        return "local ok"

    result = storage.write_bytes(f.relpath, data)

    if result.errors:
        return "; ".join(result.errors)

    return "S3 ok, local ok"


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scope", choices=["ops", "alerts", "all"], default="all")
    p.add_argument(
        "--writer",
        nargs="+",
        help="ops: script name (e.g. watchdog aodn-netcdf auswaves-omc-raw); "
        "alerts: <region>_<instrument> (e.g. wawaves_sofar)",
    )
    p.add_argument(
        "--region", nargs="+", help="alerts only: region folder, e.g. wawaves"
    )
    p.add_argument(
        "--match",
        nargs="+",
        help="only keys containing all these texts (case-insensitive), e.g. Torbay RuntimeError",
    )
    p.add_argument(
        "--muted-only", action="store_true", help="only keys that are muted now"
    )
    p.add_argument("--clear", action="store_true", help="remove the matching entries")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument(
        "--force", action="store_true", help="clear even while a chain is running"
    )
    p.add_argument("--local-base", default=None, help="override AUSWAVES_LOCAL_BASE")
    p.add_argument("--dry-run", action="store_true", help="no S3: local files only")

    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = paths.get_local_root(args.local_base)

    if args.dry_run:
        storage = AusWavesStorage(s3=None, local_root=root)
    else:
        from wavebuoy_nrt.aws.s3 import AusWavesS3

        storage = AusWavesStorage(s3=AusWavesS3(), local_root=root)

    now = datetime.now().astimezone()
    files = [read_mute_file(storage, root, rp) for rp in mute_relpaths(storage, root)]
    select(files, args, now)
    selected = [f for f in files if f.clear]

    where = (
        "local only (dry run)"
        if storage.dry_run
        else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
    )
    print(f"mute states: {where}")
    print(
        f"{len(files)} file(s), {sum(len(f.rows) for f in files)} entr(ies); matching: "
        f"{sum(len(f.clear) for f in selected)} in {len(selected)} file(s)\n"
    )

    for f in selected:
        print(
            f"{f.relpath}  [{f.source}{', local only' if f.relpath in LOCAL_ONLY else ''}]"
        )

        for i in f.clear:
            row = f.rows.loc[i]
            print(
                f"   {status(row, now):<13} {row['key']}"
                + (
                    f"   (until {row['muted_until'][:16]})"
                    if row["muted_until"]
                    else ""
                )
            )

    notes = [f for f in files if f.note]

    if notes:
        print(
            "\ncopies to check (a --clear rewrites both copies from the one the pipelines use):"
        )

        for f in notes:
            print(f"   {f.relpath}: {f.note}")

    if not args.clear or not selected:
        if not args.clear and selected:
            print("\nnothing changed (add --clear to remove these entries)")
        return 0

    running = running_chains(root, now)

    if running and not args.force:
        print(
            f"\nnot cleared: a chain is running ({', '.join(running)}); it would save its old "
            "state over the reset. Try again after it ends, or use --force."
        )
        return 1

    n = sum(len(f.clear) for f in selected)

    if (
        not args.yes
        and input(f"\nclear {n} entr(ies) in {len(selected)} file(s)? [y/N] ")
        .strip()
        .lower()
        != "y"
    ):
        print("cancelled, nothing changed")
        return 0

    failed = False

    for f in selected:
        outcome = write(storage, root, f)
        failed |= "failed" in outcome.lower()
        print(f"cleared {len(f.clear):>3}  {f.relpath}  ({outcome})")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
