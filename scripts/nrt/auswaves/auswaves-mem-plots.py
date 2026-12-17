"""AusWaves -- MEM directional spectrum plots of each site's new spectra (Sofar + Datawell).

Last step of the AusWaves chain. Port of MATLAB wavebuoy_tools make_MEM_plot.m (method and
layout: wavebuoy_nrt/auswaves/mem.py); one JPG per spectrum at
<region>/<site>/mem_plot/YYYY/MM/<site>_MEMplot_YYYYmmdd_HHMMUTC.jpg (S3 + local).

Default: every spectrum newer than the site's latest plot, but at most --first-hours back
(default 3 h). Older gaps in the plot history are NOT filled in -- that is the catch-up mode:
  --catch-up  every spectrum of the last --hours without a plot, but never before the site's
              oldest plot in that window (a site without any plot starts --first-hours back,
              default 3 h, instead of plotting 48 h at once);
  --start     every spectrum from this time without a plot (a backfill; implies catch-up).

Per site (Sofar and Datawell sites of buoys_metadata.csv; OMC has no spectra), in order:
  plan       window (above); the plots already archived in the window are listed;
  EXTRACT    raw_data of the window: Sofar frequencyData + waves (HDR and embedded);
             Datawell 0xF20 / 0xF21 / 0xF28 / 0xF25 (monthly receiver copies);
  TRANSFORM  spectra -> one table row per time (Sofar: HDR records, embedded only where
             no HDR record is within +-30 min -- the same rows as the AusWaves CSVs; Hs /
             Tp / Dp from the waves record of the same time; Datawell: times present in
             all four files, a1..b2 from theta / spread / m2 / n2 as MATLAB); times that
             already have a plot are skipped; each remaining spectrum -> MEM -> JPG
             (a spectrum that cannot be plotted is a warning, the others go on);
  LOAD       the JPGs -- S3 first, then local;
  report     one status line per site in the run log.

Usage: python auswaves-mem-plots.py [-s Site ...] [--instruments sofar datawell] [--hours 48]
                                    [--catch-up] [--first-hours 3] [--start ISO]
                                    [--dry-run] [--no-email]
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from wavebuoy_nrt.auswaves import mem
from wavebuoy_nrt.auswaves.proc import days_between
from wavebuoy_nrt.auswaves.transform.sofar import choose_source
from wavebuoy_nrt.core import logs, paths
from wavebuoy_nrt.core.cli import base_parser, local_root, make_storage, parse_utc
from wavebuoy_nrt.core.metadata import Site, load_sites
from wavebuoy_nrt.core.ops import for_each_site, run_script
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult
from wavebuoy_nrt.ingest.archive import load_raw
from wavebuoy_nrt.ingest.sources import datawell
from wavebuoy_nrt.ingest.timematch import nearest_index, take

SCRIPT = "auswaves-mem-plots"
INSTRUMENTS = ("sofar", "datawell")
SOURCES = ("hdr", "embedded")
DATAWELL_CODES = ("0xF20", "0xF21", "0xF28", "0xF25")
_PLOT_RE = re.compile(r"_MEMplot_(\d{8}_\d{4})UTC\.jpg$")


@dataclass
class PlotWindow:
    start: pd.Timestamp
    existing: set[pd.Timestamp]  # times (minute) that already have a plot


@dataclass
class PlotOutcome:
    results: list[WriteResult] = field(default_factory=list)
    times: list[pd.Timestamp] = field(default_factory=list)
    failed: int = 0

    @property
    def s3_failed(self) -> bool:
        return any(r.s3_ok is False for r in self.results)

    @property
    def local_failed(self) -> bool:
        return any(not r.local_ok for r in self.results)


# =============================================================================
# plan
# =============================================================================


def plan(storage: AusWavesStorage, site: Site, now: datetime, args, log) -> PlotWindow:
    window_start = (
        parse_utc(args.start)
        if args.start
        else pd.Timestamp(now - timedelta(hours=args.hours))
    )
    existing = set()

    for y, m in datawell.months_between(window_start, now):
        for rp in storage.list_relpaths(
            f"{paths.mem_plot_dir(site.region, site.name)}{y:04d}/{m:02d}/"
        ):
            hit = _PLOT_RE.search(rp)

            if hit:
                existing.add(
                    pd.Timestamp(datetime.strptime(hit[1], "%Y%m%d_%H%M"), tz="UTC")
                )

    in_window = sorted(t for t in existing if t >= window_start)
    catch_up = bool(args.catch_up or args.start)
    first = pd.Timestamp(now - timedelta(hours=args.first_hours))

    if args.start:
        start = window_start
    elif not catch_up:  # newer than the latest plot, at most --first-hours back
        start = max(first, in_window[-1]) if in_window else first
    elif in_window:
        start = max(window_start, in_window[0])
    else:
        start = first

    log.debug(
        f"{'catch-up' if catch_up else 'new spectra'} from {start:%Y-%m-%d %H:%M} UTC; "
        f"{len(in_window)} plot(s) already in the window"
    )

    return PlotWindow(start, existing)


# =============================================================================
# EXTRACT
# =============================================================================


def extract(
    storage: AusWavesStorage, site: Site, window: PlotWindow, now: datetime
) -> dict:
    days = days_between(window.start.to_pydatetime(), now)

    if site.type == "datawell":
        return {
            code: load_raw(storage, site.region, site.name, code, None, days)
            for code in DATAWELL_CODES
        }

    return {
        (s, src): load_raw(storage, site.region, site.name, s, src, days)
        for s in ("frequencyData", "waves")
        for src in SOURCES
    }


# =============================================================================
# TRANSFORM
# =============================================================================


def sofar_spectra(raw: dict) -> tuple[pd.DataFrame, str | None]:
    """One row per spectrum time: frequency, energy, a1..b2 arrays + hsig, tp, dp."""
    freq, sources = choose_source(raw, "frequencyData", keys=["_t", "frequency"])

    if freq.empty:
        return pd.DataFrame(), None

    waves, _ = choose_source(raw, "waves")
    rows = []

    for t, g in freq.groupby("_t"):
        g = g.sort_values("frequency")
        rows.append(
            {
                "time": t,
                "frequency": g["frequency"].to_numpy(float),
                "energy": g["varianceDensity"].to_numpy(float),
                **{k: g[k].to_numpy(float) for k in ("a1", "b1", "a2", "b2")},
            }
        )

    spec = pd.DataFrame(rows)

    if waves.empty:
        spec[["hsig", "tp", "dp"]] = float("nan")
    else:
        idx = nearest_index(
            spec["time"], waves["_t"], tolerance=pd.Timedelta(minutes=1)
        )

        for col, src in (
            ("hsig", "significantWaveHeight"),
            ("tp", "peakPeriod"),
            ("dp", "peakDirection"),
        ):
            spec[col] = take(waves, idx, src)

    return spec, sources


def transform(
    site: Site, raw: dict, window: PlotWindow, log
) -> tuple[list[tuple[pd.Timestamp, bytes]], str | None, int]:
    """[(time, jpg)] for the spectra in the window without a plot; also sources, failures."""

    if site.type == "datawell":
        spec, sources = (
            datawell.spectra(*(raw[c] for c in DATAWELL_CODES)),
            "0xF20/21/28/25",
        )
    else:
        spec, sources = sofar_spectra(raw)

    if spec.empty:
        return [], sources, 0

    spec = spec[
        (spec["time"] >= window.start)
        & ~spec["time"].dt.floor("min").isin(window.existing)
    ].sort_values("time")
    plots, failed = [], 0

    for r in spec.itertuples(index=False):
        try:
            jpg = mem.mem_plot(
                site.type,
                r.frequency,
                r.energy,
                r.a1,
                r.b1,
                r.a2,
                r.b2,
                r.hsig,
                r.tp,
                r.dp,
                r.time,
                site.timezone or "Australia/Perth",
            )
            plots.append((r.time, jpg))
        except Exception as e:
            failed += 1
            log.warning(
                f"spectrum {r.time:%Y-%m-%d %H:%M} UTC not plotted: {type(e).__name__}: {e}",
                extra={"error_type": "MemPlotFailed"},
            )

    return plots, sources, failed


# =============================================================================
# LOAD
# =============================================================================


def load(
    storage: AusWavesStorage, site: Site, plots: list[tuple[pd.Timestamp, bytes]], log
) -> PlotOutcome:
    outcome = PlotOutcome()

    for t, jpg in plots:
        outcome.results.append(
            storage.write_bytes(
                paths.mem_plot_relpath(site.region, site.name, t),
                jpg,
                content_type="image/jpeg",
            )
        )
        outcome.times.append(t)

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


def report(
    run: logs.RunLog,
    site: Site,
    storage: AusWavesStorage,
    outcome: PlotOutcome,
    sources: str | None,
    failed: int,
) -> None:
    s3 = (
        "n/a (dry run)"
        if storage.dry_run
        else ("FAILED" if outcome.s3_failed else "ok")
    )
    span = (
        f"+{len(outcome.times)} plot(s) {min(outcome.times):%Y-%m-%d %H:%M}..{max(outcome.times):%Y-%m-%d %H:%M} UTC"
        if outcome.times
        else "+0 plots"
    )
    detail = (
        span
        + (f" | sources: {sources}" if sources else "")
        + (f" | not plotted: {failed}" if failed else "")
        + f" | S3 {s3} | local {'FAILED' if outcome.local_failed else 'ok'}"
    )

    if outcome.s3_failed and outcome.local_failed:
        status = logs.ERROR
    elif outcome.s3_failed or outcome.local_failed or failed:
        status = logs.WARNING
    elif not outcome.times:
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
        "--instruments", nargs="+", default=list(INSTRUMENTS), choices=INSTRUMENTS
    )
    p.add_argument(
        "--hours",
        type=float,
        default=48,
        help="catch-up: plot spectra of the last N hours without a plot (default 48)",
    )
    p.add_argument(
        "--catch-up",
        action="store_true",
        help="fill every gap of the last --hours, not only spectra newer than the latest plot",
    )
    p.add_argument(
        "--first-hours",
        type=float,
        default=3,
        help="new spectra are looked for at most N hours back (default 3); catch-up: a site "
        "without any plot in the window starts there",
    )
    p.add_argument(
        "--start",
        default=None,
        help="plot every spectrum from this time (ISO, UTC), e.g. a backfill; implies --catch-up",
    )

    return p.parse_args()


def _sites(args) -> list[Site]:
    sites = []

    for instrument in args.instruments:
        sites += load_sites(instrument, args.metadata_file, args.sites, strict=False)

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
        storage=(
            "local only (dry run)"
            if storage.dry_run
            else f"S3 {storage.s3.bucket}/{paths.get_prefix()} + local {root}"
        ),
    )

    def process(site: Site, ctx) -> None:
        window = plan(storage, site, now, args, ctx.at("plan"))
        ctx.at("extract")
        raw = extract(storage, site, window, now)
        plots, sources, failed = transform(site, raw, window, ctx.at("transform"))
        outcome = load(storage, site, plots, ctx.at("load"))
        report(run, site, storage, outcome, sources, failed)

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
