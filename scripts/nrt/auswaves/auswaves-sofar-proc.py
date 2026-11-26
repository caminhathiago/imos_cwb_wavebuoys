"""AusWaves -- Sofar (Spotters / Smart Moorings): raw_data -> text_archive CSVs.

Per site:
  1. continuity: newest row in text_archive (S3); no history -> last 24 h;
  2. load raw_data for the days since then (waves, wind, surfaceTemp, partitionData
     for hdr + embedded; sensorData);
  3. build the AusWaves bulk rows for wave records newer than the last archived row
     (HDR when up to date, else embedded -- see transform/sofar.py);
  4. QC (MATLAB qaqc_uwa_waves_website) over a 24 h window: the previous rows come
     from the existing daily CSVs (at most two files);
  5. merge into the daily CSVs (UTC days) -- S3 first, then local;
  6. record the newest row in buoys_csv_state/buoys_<region>_sofar.csv for the publisher.

Usage: python auswaves-sofar-proc.py [-s Site ...] [--dry-run] [--no-email]
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import logs, paths, qc, writer
from wavebuoy_nrt.auswaves.buoys_csv import update_state
from wavebuoy_nrt.auswaves.cli import base_parser, local_root, make_storage
from wavebuoy_nrt.auswaves.metadata import load_sites
from wavebuoy_nrt.auswaves.ops import for_each_site, run_script
from wavebuoy_nrt.auswaves.raw import latest_text_archive_time, load_raw, read_text_archive_day
from wavebuoy_nrt.auswaves.transform.sofar import build_bulk

SCRIPT = "auswaves-sofar-proc"
INSTRUMENT = "sofar"
FIRST_LOOKBACK = timedelta(hours=24)
QC_WINDOW = timedelta(hours=24)
MAX_DAYS = timedelta(days=31)
STREAMS = ("waves", "wind", "surfaceTemp", "partitionData")


def parse_args():
    p = base_parser(__doc__.splitlines()[0])
    p.add_argument("--after", default=None,
                   help="process wave records after this time (ISO, UTC) instead of the last archived row")
    return p.parse_args()


def _days(start: datetime, end: datetime) -> list:
    return list(pd.date_range(start.date(), end.date(), freq="D").date)


def main(run: logs.RunLog, args) -> None:
    now = datetime.now(timezone.utc)
    root = local_root(args)
    storage = make_storage(args)
    sites = load_sites(INSTRUMENT, args.metadata_file, args.sites)
    run.header(
        sites=len(sites),
        storage="local only (dry run)" if storage.dry_run else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}",
    )
    state_updates: dict[tuple[str, str], list[dict]] = defaultdict(list)

    def process(site, ctx):
        log = ctx.at("continuity")
        last = latest_text_archive_time(storage, site.region, site.name, now.date())
        if args.after:
            after = pd.Timestamp(args.after).tz_convert("UTC") if pd.Timestamp(args.after).tzinfo \
                else pd.Timestamp(args.after).tz_localize("UTC")
        else:
            after = last if last is not None else pd.Timestamp(now - FIRST_LOOKBACK)
        start = max(after.to_pydatetime(), now - MAX_DAYS)
        if start > after.to_pydatetime():
            log.warning(f"last archived row {after:%Y-%m-%d %H:%M} UTC is older than {MAX_DAYS.days} days; "
                        f"processing only the last {MAX_DAYS.days} days", extra={"error_type": "LongGap"})
        log.debug(f"last archived: {last}; processing wave records after {after}")

        ctx.at("load_raw")
        days = _days(start, now)
        raw = {(s, src): load_raw(storage, site.region, site.name, s, src, days)
               for s in STREAMS for src in ("hdr", "embedded")}
        raw[("sensorData", None)] = load_raw(storage, site.region, site.name, "sensorData", None, days)

        ctx.at("transform")
        new, info = build_bulk(site, raw, after)
        if new.empty:
            run.set_site_status(site.name, logs.NO_NEW_DATA,
                                f"last archived {last:%Y-%m-%d %H:%M} UTC" if last is not None
                                else "no archive yet and no raw waves in the last 24 h")
            return

        log = ctx.at("qc")
        first_new = new["time"].min()
        qc_days = sorted({(first_new - QC_WINDOW).date(), first_new.date(), *new["time"].dt.date})
        existing = {d: read_text_archive_day(storage, site.region, site.name, d) for d in qc_days}
        prior = pd.concat([df for _, df in existing.values() if not df.empty] or [pd.DataFrame()], ignore_index=True)
        if not prior.empty:
            prior = prior[(prior["time"] >= first_new - QC_WINDOW) & (prior["time"] < first_new)].sort_values("time")
        n_prior = len(prior)
        cols = ["hsig", "tp", "sst", "bott_temp"]
        combo = new.reindex(columns=cols).astype(float).reset_index(drop=True)
        if n_prior:
            combo = pd.concat([prior[cols].astype(float), combo], ignore_index=True)
        new["qf_waves"] = qc.qc_waves(combo["hsig"], combo["tp"])[n_prior:]
        new["qf_sst"] = qc.qc_temperature(combo["sst"])[n_prior:]
        new["qf_bott_temp"] = qc.qc_temperature(combo["bott_temp"])[n_prior:]
        log.debug(f"QC window: {n_prior} previous row(s); new rows: {len(new)}")

        log = ctx.at("write")
        added, results = 0, []
        for day, rows in writer.split_by_utc_day(new).items():
            existing_bytes = existing.get(day, (None, None))[0] if day in existing \
                else read_text_archive_day(storage, site.region, site.name, day)[0]
            content, n = writer.render_daily_csv(rows, existing_bytes)
            if n:
                results.append(storage.write_bytes(paths.text_archive_relpath(site.region, site.name, day), content))
                added += n
        for r in results:
            for err in r.errors:
                log.warning(err, extra={"error_type": "S3PutFailed" if err.startswith("S3") else "LocalWriteFailed"})

        newest = new.sort_values("time").iloc[-1]
        if any(r.local_ok or r.s3_ok for r in results):
            state_updates[(site.region, site.website_filename)].append({
                "site": site.name, "last_updated": int(newest["time"].timestamp()),
                "latitude": newest.get("lat"), "longitude": newest.get("lon"),
            })

        s3_failed = any(r.s3_ok is False for r in results)
        local_failed = any(not r.local_ok for r in results)
        s3 = "n/a (dry run)" if storage.dry_run else ("FAILED" if s3_failed else "ok")
        n_fail = int((new["qf_waves"] == qc.FAIL).sum())
        detail = (f"+{added} row(s) {new['time'].min():%Y-%m-%d %H:%M}..{new['time'].max():%Y-%m-%d %H:%M} UTC"
                  f" | sources: " + ", ".join(f"{k}={v}" for k, v in info.items() if v)
                  + f" | QF_waves=4: {n_fail} | S3 {s3} | local {'FAILED' if local_failed else 'ok'}")
        status = logs.ERROR if (s3_failed and local_failed) else (
            logs.WARNING if (s3_failed or local_failed) else logs.OK)
        run.set_site_status(site.name, status, detail)

    for_each_site(run, sites, process)

    for (region, website_filename), updates in state_updates.items():
        try:
            path = update_state(region, website_filename, INSTRUMENT, updates, root)
            run.run_logger("state").info(f"buoys state updated: {path} ({len(updates)} site(s))")
        except Exception as e:
            run.run_logger("state").error(f"could not update buoys state for {region}: {type(e).__name__}: {e}",
                                          exc_info=True)


if __name__ == "__main__":
    args = parse_args()
    sys.exit(run_script(SCRIPT, lambda run: main(run, args), local_root=local_root(args),
                        send_emails=not args.no_email))
