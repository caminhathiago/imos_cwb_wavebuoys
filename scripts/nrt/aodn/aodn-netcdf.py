"""AODN -- monthly netCDF products (bulk + spectra) from raw_data + qc -> <region>/<site>/aodn_nrt/YYYY/.

Own scheduled task (after the AusWaves chain). Every product month is rebuilt from scratch
from the archived raw_data and QC flags, so the same inputs always give the same file; a
file is only (re)written when its content fingerprint changes.

Sites: enable_pipeline = 1 AND process_aodn = 1 (buoys_metadata); a site without a deployment
sheet in IRDS (metadata_<site>_deploy<YYYYmmdd>.xlsx) is skipped ("waiting for deployment
metadata") -- not an error.

Per site, in order:
  plan       deployment sheets (IRDS) -> earliest deploy date; months to build:
               * --from ISO: every month from then (backfill / re-build);
               * site never built (no row in netcdf_products_report.csv): every month from the
                 deploy date (or the first raw_data day, if later) -> a site whose sheet
                 arrives weeks after deployment is backfilled automatically;
               * otherwise: months touched since the last built record or the last 48 h
                 (QC flags are refreshed over 48 h), whichever is earlier;
  EXTRACT +  raw_data + qc of each month (aodn/transform.py: Sofar embedded only) ->
  TRANSFORM  xarray dataset (aodn/dataset.py) + attributes (aodn/metadata.py);
  LOAD       <region>/<site>/aodn_nrt/YYYY/<file>.nc under the AusWaves prefix (the same
             tree as raw_data / text_archive) -- S3 first, then local;
             aodn_state/netcdf_products_report.csv updated once per run;
  report     one status line per site.

Sites are independent (own raw_data / qc / product files), so several are built at the same
time (--workers, AUSWAVES_WORKERS_AODN_NETCDF, else AUSWAVES_WORKERS; default 1): the run
mostly waits on S3. The netCDF files themselves are written one at a time (dataset.py).

Products: bulk (Sofar, Datawell, OMC), spectral (Sofar; Datawell only when
AUSWAVES_DATAWELL_SPECTRA=1). Data before 18:00 site-local on the
first deployment-sheet date (from the file name) are excluded. Drifters are not built yet. The FTP push to AODN
is the next step of the AODN task (aodn-ftp-push.py).

Optional variables (.env, global, missing / blank = on): AODN_WATCH_CIRCLE_FLAG = 0 leaves out
WATCH_CIRCLE_flag and the watch_circle / watch_circle_unit attributes; AODN_TEMP = 0 leaves out
TIME_TEMP / TEMP / TEMP_quality_control. Only the months a run builds change (the current
month, from scratch), so a switch applies to the current and later months.

Usage: python aodn-netcdf.py [-s Site ...] [--instruments sofar datawell omc]
                             [--products bulk spectral] [--from ISO] [--workers N]
                             [--dry-run] [--no-email]
"""

from __future__ import annotations

import os
import sys
import threading
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.aodn import dataset as D
from wavebuoy_nrt.aodn import metadata as M
from wavebuoy_nrt.aodn import report as R
from wavebuoy_nrt.aodn import transform as T
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.sources import datawell
from wavebuoy_nrt.qc import qc

SCRIPT = "aodn-netcdf"
INSTRUMENTS = ("sofar", "datawell", "omc")
PRODUCTS = {"bulk": T.BULK, "spectral": T.SPECTRAL}


def builds(product: str, site: Site) -> bool:
    """Whether `product` is built for this site (Datawell spectra: AUSWAVES_DATAWELL_SPECTRA)."""
    if product == "spectral" and site.type == "datawell":
        return datawell.spectra_enabled()

    return site.type in PRODUCTS[product]


REFRESH = timedelta(hours=48)
FIRST_STREAM = {
    "sofar": ("waves", T.SOFAR_SOURCE),
    "datawell": ("0xF25", None),
    "omc": ("waves", None),
}
DEPLOY_START_HOUR = 18  # data from 18:00 site-local on the deployment-sheet date


def nc_relpath(site: Site, month: pd.Period, name: str) -> str:
    return paths.aodn_nrt_relpath(site.region, site.name, month.year, name)


# =============================================================================
# plan
# =============================================================================


def first_raw_day(storage: AusWavesStorage, site: Site):
    stream, source = FIRST_STREAM[site.type]
    days = []

    for rp in storage.list_relpaths(
        paths.raw_dir(site.region, site.name, stream, source)
    ):
        try:
            days.append(paths.date_from_daily_name(rp))
        except ValueError:
            continue

    return min(days) if days else None


def deploy_start(site: Site, dep: M.Deployment) -> pd.Timestamp:
    """First data time of a deployment: 18:00 site-local on the sheet's file-name date, in UTC."""
    local = pd.Timestamp(dep.deploy_date) + pd.Timedelta(hours=DEPLOY_START_HOUR)

    return local.tz_localize(site.timezone or "Australia/Perth").tz_convert("UTC")


def plan_months(
    site: Site,
    product: str,
    deps: list[M.Deployment],
    raw_storage: AusWavesStorage,
    report: pd.DataFrame,
    now: datetime,
    from_arg: str | None,
    log,
) -> tuple[pd.Timestamp, list]:
    """(earliest data time, months to build)."""
    start = deploy_start(site, deps[0])
    rows = R.site_rows(report, site.name, product)

    if from_arg:
        frm, why = max(parse_utc(from_arg), start), "--from"
    elif rows.empty:
        first = first_raw_day(raw_storage, site)

        if first is None:
            return start, []

        frm, why = (
            max(start, pd.Timestamp(first, tz="UTC")),
            "never built: from deployment / first raw day",
        )
    else:
        last_end = pd.to_datetime(rows["time_end"], utc=True, errors="coerce").max()
        frm = min(
            pd.Timestamp(now - REFRESH),
            last_end if pd.notna(last_end) else pd.Timestamp(now - REFRESH),
        )
        why = "since last built record / 48 h refresh"

    months = list(
        pd.period_range(
            frm.tz_convert(None).to_period("M"),
            pd.Timestamp(now).tz_convert(None).to_period("M"),
            freq="M",
        )
    )
    log.debug(
        f"{product}: deployed {deps[0].deploy_date} ({len(deps)} sheet(s)); months {months[0]}..{months[-1]} ({why})"
        if months
        else f"{product}: nothing to build"
    )

    return start, months


def month_days(month: pd.Period, now: datetime) -> list:
    end = min(month.end_time.date(), now.date())
    return list(pd.date_range(month.start_time.date(), end, freq="D").date)


def watch_circle_attr(site: Site) -> float | None:
    """watch_circle attribute = fail radius of the position test (OMC: search_rad, as production)."""

    if site.type == "omc":
        return site.search_rad

    try:
        p = qc.load_qc_config(qc.default_qc_config_file(), site.qc_config_id).position
    except Exception:
        p = None

    if p is None:
        return None

    circle = p.circle_m(site.deploy_depth, site.search_rad)

    return None if circle is None else circle * p.fail_factor


# =============================================================================
# per month: EXTRACT + TRANSFORM + LOAD
# =============================================================================


def build_month(
    raw_storage,
    out_storage,
    site: Site,
    product: str,
    month: pd.Period,
    start,
    deps,
    report,
    now,
    log,
    switches: dict[str, bool],
) -> dict | None:
    dep = M.deployment_for(deps, month)

    if dep is None:
        return None

    # EXTRACT
    tables = PRODUCTS[product][site.type](
        raw_storage, site, month_days(month, now), start
    )
    dropped = T.drop_without_position(tables)

    if dropped:
        log.info(
            f"{product} {month}: {dropped} record(s) without a position (lat/lon) not written"
        )

    if tables.waves.empty:
        return None

    ds = (
        D.bulk_dataset(tables.waves, tables.temp, **switches)
        if product == "bulk"
        else D.spectral_dataset(tables.waves, switches["watch_circle"])
    )
    ds = D.assign_attributes(
        ds,
        product,
        M.global_attributes(
            site,
            dep,
            product,
            watch_circle_attr(site) if switches["watch_circle"] else None,
        ),
        site.type,
    )
    name = M.file_name(product, site, dep, month)
    fp = D.fingerprint(ds)
    old = report[report["file"] == name]
    relpath = nc_relpath(site, month, name)
    row = {
        "file": name,
        "region": site.region,
        "site": site.name,
        "instrument": site.type,
        "product": product,
        "month": str(month),
        "records": ds.sizes["TIME"],
        "time_start": ds.attrs["time_coverage_start"],
        "time_end": ds.attrs["time_coverage_end"],
        "temp_records": ds.sizes.get("TIME_TEMP", 0),
        "wave_qc": D.flag_counts(ds, "WAVE_quality_control"),
        "temp_qc": D.flag_counts(ds, "TEMP_quality_control"),
        "watch_circle_qc": D.flag_counts(ds, "WATCH_CIRCLE_flag"),
        "qc_flags_missing": tables.missing_flags,
        "deployment_sheet": os.path.basename(dep.path),
        "fingerprint": fp,
    }

    if not old.empty and old.iloc[0]["fingerprint"] == fp:
        out_storage.sync_local(
            relpath,
            out_storage.read_bytes(relpath) if not out_storage.dry_run else None,
        )
        return {**old.iloc[0].to_dict(), "_written": False}

    # LOAD
    result = out_storage.write_bytes(
        relpath, D.to_netcdf_bytes(ds, product), content_type="application/x-netcdf"
    )

    for err in result.errors:
        log.warning(
            err,
            extra={
                "error_type": (
                    "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"
                )
            },
        )

    return {
        **row,
        "built_utc": M.now_utc_str(),
        "s3_ok": result.s3_ok,
        "local_ok": result.local_ok,
        "_written": True,
    }


# =============================================================================
# main
# =============================================================================


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument(
        "--instruments", nargs="+", default=list(INSTRUMENTS), choices=INSTRUMENTS
    )
    p.add_argument(
        "--products", nargs="+", default=list(PRODUCTS), choices=list(PRODUCTS)
    )
    p.add_argument(
        "--from",
        dest="from_",
        default=None,
        help="(re)build every month from this time (ISO, UTC), e.g. a backfill",
    )

    return p.parse_args()


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    raw_storage = make_storage(args)
    out_storage = raw_storage  # products live in the AusWaves tree (<site>/aodn_nrt/)
    switches = D.variable_switches()
    sites, skipped, drifters = [], [], []

    for instrument in args.instruments:
        for s in load_sites(
            instrument,
            args.metadata_file,
            args.sites,
            log=run.run_logger("plan"),
            strict=False,
        ):
            if s.is_drifter:  # drifter AODN standards not defined yet
                drifters.append(s)
                continue

            (sites if s.aodn_build else skipped).append(s)

    if args.sites:
        unknown = sorted(set(args.sites) - {s.name for s in sites + skipped + drifters})

        if unknown:
            raise ValueError(f"sites not found for {args.instruments}: {unknown}")

    run.header(
        sites=len(sites),
        not_for_aodn=len(skipped),
        output=(
            "local only (dry run) "
            if out_storage.dry_run
            else f"S3 {out_storage.s3.bucket}/{out_storage.prefix} + local "
        )
        + str(out_storage.local_root),
        raw=("local" if raw_storage.dry_run else f"S3 {paths.get_prefix()}"),
        variables=(
            f"WATCH_CIRCLE_flag {'on' if switches['watch_circle'] else 'off'} "
            f"({D.WATCH_CIRCLE_ENV}) | TEMP {'on' if switches['temperature'] else 'off'} "
            f"({D.TEMP_ENV})"
        ),
    )

    if skipped:
        run.run_logger("plan").info(
            f"process_aodn = 0 (not built): {', '.join(s.name for s in skipped)}"
        )

    if drifters:
        run.run_logger("plan").info(
            f"drifters (not built, standards pending): {', '.join(s.name for s in drifters)}"
        )

    report = R.load(out_storage)
    new_rows: list[dict] = []
    rows_lock = threading.Lock()  # sites run in threads; the report is saved once below

    def process(site: Site, ctx) -> None:
        try:
            deps = M.deployments(site)
            M.regional_row(deps[-1])
        except M.MetadataMissing as e:
            run.set_site_status(
                site.name, logs.NO_NEW_DATA, f"waiting for deployment metadata: {e}"
            )
            return

        parts, written, rows = [], 0, []
        products = [p for p in args.products if builds(p, site)]

        for product in products:
            start, months = plan_months(
                site,
                product,
                deps,
                raw_storage,
                report,
                now,
                args.from_,
                ctx.at("plan"),
            )
            built = []

            for month in months:
                r = build_month(
                    raw_storage,
                    out_storage,
                    site,
                    product,
                    month,
                    start,
                    deps,
                    report,
                    now,
                    ctx.at("build"),
                    switches,
                )

                if r is None:
                    continue

                written += r.pop("_written")
                rows.append(r)
                built.append(f"{month}({r['records']}, WAVE {r['wave_qc'] or '-'})")

            parts.append(f"{product}: " + (", ".join(built) if built else "no data"))

        with rows_lock:
            new_rows.extend(rows)

        s3_bad = any(r.get("s3_ok") in (False, "False") for r in rows)
        local_bad = any(r.get("local_ok") in (False, "False") for r in rows)
        status = (
            logs.WARNING
            if (s3_bad or local_bad)
            else (logs.OK if rows else logs.NO_NEW_DATA)
        )
        missing = sum(int(r.get("qc_flags_missing") or 0) for r in rows)

        if missing:
            ctx.at("build").warning(
                f"{missing} record(s) without QC flags written as 2 (auswaves-qc.py output missing)",
                extra={"error_type": "QcFlagsMissing"},
            )

        run.set_site_status(
            site.name, status, " | ".join(parts) + f" | files written {written}"
        )

    # sites are independent (own raw / qc / product files; report rows collected under a
    # lock and saved once below): several at a time (--workers)
    for_each_site(run, sites, process, workers=args.workers, parallel=True)

    if new_rows:
        result = R.save(out_storage, R.upsert(report, new_rows))
        run.run_logger("report").info(
            f"{R.REPORT}: {len(new_rows)} row(s) updated"
            + ("" if result.ok else f" | {'; '.join(result.errors)}")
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
