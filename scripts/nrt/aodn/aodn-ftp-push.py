"""AODN -- push new / changed monthly netCDF products to the AODN FTP server.

Runs in the AODN task after aodn-netcdf.py. Delivery is driven by
aodn_state/netcdf_products_report.csv (AusWaves prefix, S3 + local): a file is sent when its content ``fingerprint`` differs from the
``delivered_fingerprint`` of its last successful push, so an unchanged month is never
re-sent and a failed push is retried on the next run.

Server: AODN_FTP_TARGET (.env) = test (default, parallel run: FTP_*_TEST) or aodn
(FTP_HOST / FTP_USER / FTP_PASSWORD); remote folder AODN_FTP_DIR (default ``wave`` on
AODN, ``pushed`` on the test server).

Sites: enable_pipeline = 1 AND process_aodn = 1 AND send_aodn = 1 (buoys_metadata).

Per site, in order:
  plan       report rows of the site whose fingerprint was not delivered yet (written to
             S3 by aodn-netcdf, i.e. s3_ok);
  EXTRACT    each file from <region>/<site>/aodn_nrt/YYYY/ (S3);
  TRANSFORM  integrity check: the bytes open as netCDF and hold a TIME variable;
  LOAD       FTPS upload, then the server's file size must equal the local size (if the
             server already took the file -- SIZE answers 550 -- the completed upload is
             enough) ->
             delivered_utc / delivered_fingerprint set in the report, saved after every
             file (a run stopped part-way does not push the delivered files again);
             a file that fails is a warning (ops email) and stays pending;
  report     one status line per site.

Usage: python aodn-ftp-push.py [-s Site ...] [--target test|aodn] [--dry-run] [--no-email]
       --dry-run: select and check the files, connect to nothing, change nothing.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import netCDF4
import pandas as pd

from wavebuoy_nrt.aodn import ftp as F
from wavebuoy_nrt.aodn import metadata as M
from wavebuoy_nrt.aodn import report as R
from wavebuoy_nrt.aws.s3 import AusWavesS3
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage

SCRIPT = "aodn-ftp-push"
INSTRUMENTS = ("sofar", "datawell", "omc")


@dataclass
class PushOutcome:
    sent: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def aodn_storage(args) -> AusWavesStorage:
    """The AusWaves prefix (S3 + local), where aodn-netcdf.py writes the products and the
    report; S3 is read even in --dry-run."""
    return AusWavesStorage(
        s3=AusWavesS3(), local_root=paths.get_local_root(args.local_base)
    )


def nc_relpath(row: pd.Series) -> str:
    """<region>/<site>/aodn_nrt/YYYY/<file> (YYYY from the report's month, e.g. 2026-12)."""
    return paths.aodn_nrt_relpath(
        row["region"], row["site"], str(row["month"])[:4], row["file"]
    )


# =============================================================================
# plan
# =============================================================================


def plan(report: pd.DataFrame, site: Site, log) -> pd.DataFrame:
    rows = report[
        (report["site"] == site.name)
        & (report["fingerprint"] != "")
        & (report["fingerprint"] != report["delivered_fingerprint"])
    ]
    not_on_s3 = rows["s3_ok"].astype(str) != "True"

    if not_on_s3.any():
        log.warning(
            f"{int(not_on_s3.sum())} file(s) not on S3 (aodn-netcdf S3 write failed) -> not pushed: "
            f"{', '.join(rows.loc[not_on_s3, 'file'])}",
            extra={"error_type": "NotOnS3"},
        )

    rows = rows[~not_on_s3]
    log.debug(
        f"{len(rows)} file(s) to push"
        + (f": {', '.join(rows['file'])}" if len(rows) else "")
    )

    return rows


# =============================================================================
# EXTRACT + TRANSFORM
# =============================================================================


def extract(storage: AusWavesStorage, row: pd.Series) -> bytes:
    data = storage.read_bytes(nc_relpath(row))

    if not data:
        raise FileNotFoundError(f"{nc_relpath(row)} not found (S3)")

    return data


def check(name: str, data: bytes) -> None:
    """The bytes open as netCDF and have a TIME variable with records."""

    with netCDF4.Dataset(name, mode="r", memory=data) as ds:
        if "TIME" not in ds.variables or ds.variables["TIME"].size == 0:
            raise ValueError("no TIME records")


# =============================================================================
# LOAD
# =============================================================================


def push(session: F.AodnFtp | None, name: str, data: bytes, log) -> None:
    size = session.put(name, data)

    if size is None:
        log.info(
            f"{name}: upload completed; size check skipped (file already taken by the server)"
        )
        return

    if size != len(data):
        raise IOError(f"size on server {size} B != {len(data)} B")


def record_delivery(
    storage: AusWavesStorage, report: pd.DataFrame, file: str, fingerprint: str, log
) -> None:
    """Mark one file delivered and save the report at once (S3 first, then local), so a run
    stopped part-way never pushes the already delivered files again."""
    hit = report["file"] == file
    report.loc[hit, "delivered_utc"] = M.now_utc_str()
    report.loc[hit, "delivered_fingerprint"] = fingerprint
    result = R.save(storage, report)

    if not result.ok:
        log.warning(
            f"delivery of {file} not recorded ({'; '.join(result.errors)}): it may be pushed again "
            "next run",
            extra={"error_type": "ReportWriteFailed"},
        )


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--target",
        choices=("test", "aodn"),
        default=None,
        help=f"FTP server (default: {F.TARGET_ENV} in .env, else {F.DEFAULT_TARGET})",
    )

    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    storage = aodn_storage(args)
    sites, held = [], []

    for instrument in INSTRUMENTS:
        for s in load_sites(
            instrument,
            args.metadata_file,
            args.sites,
            log=run.run_logger("plan"),
            strict=False,
        ):
            (sites if s.aodn_push else held).append(s)

    if args.sites:
        unknown = sorted(set(args.sites) - {s.name for s in sites + held})

        if unknown:
            raise ValueError(f"sites not found: {unknown}")

    which = args.target or F.target()
    run.header(
        sites=len(sites),
        not_sent=len(held),
        report=f"S3 {storage.s3.bucket}/{storage.prefix}{R.REPORT}",
        ftp=f"{which} ({os.getenv(F._CREDENTIALS[which][0])}/{F.remote_dir(which)})"
        + (" -- DRY RUN, nothing sent" if args.dry_run else ""),
    )

    if held:
        run.run_logger("plan").info(
            f"send_aodn = 0 or not built (not pushed): {', '.join(s.name for s in held)}"
        )

    report = R.load(storage)
    todo = {s.name: plan(report, s, run.site(s.name).stage("plan")) for s in sites}
    n_files = sum(len(r) for r in todo.values())
    session = None

    if n_files and not args.dry_run:
        session = F.AodnFtp(which)  # a connection failure fails the run (ops email)
        run.run_logger("ftp").info(f"connected to {which} FTP, folder /{session.dir}")

    delivered: dict[str, str] = {}  # file -> fingerprint pushed this run

    def process(site: Site, ctx) -> None:
        rows = todo[site.name]

        if rows.empty:
            run.set_site_status(site.name, logs.NO_NEW_DATA, "nothing to push")
            return

        out = PushOutcome()

        for _, row in rows.iterrows():
            try:
                ctx.at("extract")
                data = extract(storage, row)
                ctx.at("check")
                check(row["file"], data)

                if session is not None:
                    push(session, row["file"], data, ctx.at("push"))
                    delivered[row["file"]] = row["fingerprint"]
                    record_delivery(
                        storage,
                        report,
                        row["file"],
                        row["fingerprint"],
                        ctx.at("report"),
                    )

                out.sent.append(row["file"])
            except Exception as e:
                out.failed.append(row["file"])
                ctx.at("push").warning(
                    f"{row['file']} not pushed: {type(e).__name__}: {e}",
                    extra={"error_type": "FtpPushFailed"},
                )

        verb = "would push" if args.dry_run else "pushed"
        detail = f"{verb} {len(out.sent)}: {', '.join(out.sent) or '-'}" + (
            f" | FAILED {len(out.failed)}: {', '.join(out.failed)}"
            if out.failed
            else ""
        )
        run.set_site_status(site.name, logs.WARNING if out.failed else logs.OK, detail)

    try:
        for_each_site(run, sites, process)
    finally:
        if session is not None:
            session.close()

    if delivered:
        run.run_logger("report").info(
            f"{R.REPORT}: {len(delivered)} delivery(ies) recorded"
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
