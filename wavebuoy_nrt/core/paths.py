"""Single source of truth for every AusWaves S3 key and local path.

Everything below the root is built as a POSIX-style *relative path* that is
identical for both outlets:

    S3 key     = AUSWAVES_AWS_S3_PREFIX + relpath
    local path = AUSWAVES_LOCAL_BASE / AUSWAVES_AWS_S3_PREFIX / relpath

so the root folder name (e.g. ``auswaves_py_dev``) can never differ between
S3 and the VM. Switching to production only requires changing the prefix.
"""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath

from dotenv import load_dotenv

load_dotenv()

PREFIX_ENV = "AUSWAVES_AWS_S3_PREFIX"
LOCAL_BASE_ENV = "AUSWAVES_LOCAL_BASE"

TEXT_ARCHIVE = "text_archive"
RAW_DATA = "raw_data"
QC = "qc"
MEM_PLOT = "mem_plot"
BUOYS_CSV_STATE = "buoys_csv_state"
ALERTS_STATE = "alerts_state"
AODN_NRT = "aodn_nrt"
AODN_STATE = "aodn_state"
STATE = "state"
LOG_FILES = "log_files"

# Sofar wave-data streams split by processing_source (hdr / embedded)
SOFAR_SOURCED_STREAMS = (
    "waves",
    "wind",
    "surfaceTemp",
    "partitionData",
    "frequencyData",
    "barometerData",
)
# streams without processing_source
UNSOURCED_STREAMS = ("sensorData", "system")
PROCESSING_SOURCES = ("hdr", "embedded")


def _require_env(name: str) -> str:
    value = os.getenv(name)

    if not value:
        raise EnvironmentError(f"Environment variable {name} is not set (see .env)")

    return value


def get_prefix() -> str:
    """S3 prefix / root folder name, always ending with a single '/'."""
    return _require_env(PREFIX_ENV).strip().strip("/") + "/"


def get_root_name() -> str:
    """Root folder name shared by S3 and local storage, e.g. 'auswaves_py_dev'."""
    return get_prefix().rstrip("/")


def get_local_root(local_base: str | os.PathLike | None = None) -> Path:
    """Local root = AUSWAVES_LOCAL_BASE / <root name>.

    ``local_base`` overrides the env variable (e.g. a scratch folder for dry runs).
    """
    base = (
        Path(local_base)
        if local_base is not None
        else Path(_require_env(LOCAL_BASE_ENV))
    )

    return base / get_root_name()


def region_from_web_path(web_path: str) -> str:
    """'E:\\auswaves\\wawaves' -> 'wawaves' (region folder used in S3 and locally)."""
    name = PureWindowsPath(str(web_path).strip()).name

    if not name:
        raise ValueError(f"Unable to derive region folder from web_path={web_path!r}")

    return name


def region_short(website_filename: str) -> str:
    """'buoys_wa.csv' -> 'buoys_wa' (stem used to name the per-instrument state files)."""
    return PurePosixPath(website_filename).stem


def _day(d: date | datetime) -> date:
    return d.date() if isinstance(d, datetime) else d


def _daily_file(site: str, d: date) -> str:
    return f"{site}_{d:%Y%m%d}.csv"


# ---------------------------------------------------------------------------
# relative paths (shared by S3 and local)
# ---------------------------------------------------------------------------


def text_archive_dir(region: str, site: str) -> str:
    return f"{region}/{site}/{TEXT_ARCHIVE}/"


def text_archive_relpath(region: str, site: str, d: date | datetime) -> str:
    d = _day(d)
    return f"{text_archive_dir(region, site)}{d:%Y}/{d:%m}/{_daily_file(site, d)}"


def raw_dir(
    region: str, site: str, stream: str, processing_source: str | None = None
) -> str:
    parts = [region, site, RAW_DATA, stream]

    if processing_source is not None:
        if processing_source not in PROCESSING_SOURCES:
            raise ValueError(f"Unknown processing_source {processing_source!r}")

        parts.append(processing_source)

    return "/".join(parts) + "/"


def raw_relpath(
    region: str,
    site: str,
    stream: str,
    d: date | datetime,
    processing_source: str | None = None,
) -> str:
    d = _day(d)
    return f"{raw_dir(region, site, stream, processing_source)}{d:%Y}/{d:%m}/{_daily_file(site, d)}"


def datawell_month_dir(region: str, site: str, year: int, month: int) -> str:
    """Datawell receiver files, copied as they are: <region>/<site>/raw_data/YYYY/MM/
    (e.g. .../raw_data/2026/12/Dev_site{0xF25}2026-12.csv and the .dwtp files)."""
    return f"{region}/{site}/{RAW_DATA}/{year:04d}/{month:02d}/"


def mem_plot_relpath(region: str, site: str, t: datetime) -> str:
    """<region>/<site>/mem_plot/YYYY/MM/<site>_MEMplot_YYYYmmdd_HHMMUTC.jpg (MATLAB make_MEM_plot.m name)."""
    return f"{region}/{site}/{MEM_PLOT}/{t:%Y}/{t:%m}/{site}_MEMplot_{t:%Y%m%d_%H%M}UTC.jpg"


def mem_plot_dir(region: str, site: str) -> str:
    return f"{region}/{site}/{MEM_PLOT}/"


def aodn_nrt_relpath(region: str, site: str, year: int | str, file_name: str) -> str:
    """<region>/<site>/aodn_nrt/YYYY/<AODN file name> (monthly AODN netCDF products)."""
    return f"{region}/{site}/{AODN_NRT}/{year}/{file_name}"


def aodn_report_relpath() -> str:
    """aodn_state/netcdf_products_report.csv (AODN build + delivery log, all sites)."""
    return f"{AODN_STATE}/netcdf_products_report.csv"


# 0xF80 position_qc is in the waves files
DATAWELL_QC_FOLDERS = {
    "0xF25": "waves",
    "0xF82": "sst",
}


def qc_dir(
    region: str, site: str, stream: str, processing_source: str | None = None
) -> str:
    """QC flags: <region>/<site>/qc/<stream>/[<hdr|embedded>/] (Sofar, OMC: as raw_data);
    Datawell streams by variable: 0xF25 -> qc/waves/, 0xF82 -> qc/sst/."""
    folder = DATAWELL_QC_FOLDERS.get(stream, stream)

    return raw_dir(region, site, folder, processing_source).replace(
        f"/{RAW_DATA}/", f"/{QC}/", 1
    )


def qc_relpath(
    region: str,
    site: str,
    stream: str,
    d: date | datetime,
    processing_source: str | None = None,
) -> str:
    d = _day(d)
    return f"{qc_dir(region, site, stream, processing_source)}{d:%Y}/{d:%m}/{_daily_file(site, d)}"


def buoys_csv_relpath(region: str, website_filename: str) -> str:
    return f"{region}/{website_filename}"


def date_from_daily_name(relpath_or_key: str) -> date:
    """'.../Hillarys_20261124.csv' -> date(2026, 11, 24)."""
    stem = PurePosixPath(relpath_or_key).stem

    return datetime.strptime(stem.rsplit("_", 1)[-1], "%Y%m%d").date()


# ---------------------------------------------------------------------------
# outlet resolution
# ---------------------------------------------------------------------------


def s3_key(relpath: str) -> str:
    return get_prefix() + relpath.lstrip("/")


def local_path(relpath: str, local_root: Path | None = None) -> Path:
    root = local_root if local_root is not None else get_local_root()
    return root.joinpath(*PurePosixPath(relpath).parts)


# ---------------------------------------------------------------------------
# local-only paths (state, alerts, logs)
# ---------------------------------------------------------------------------

# State files (S3 first + local backup, read via storage.read_state_bytes):


def buoys_state_relpath(region: str, website_filename: str, instrument: str) -> str:
    """<region>/buoys_csv_state/buoys_wa_sofar.csv"""
    return f"{buoys_state_dir_relpath(region)}{region_short(website_filename)}_{instrument}.csv"


def buoys_state_dir_relpath(region: str) -> str:
    return f"{region}/{BUOYS_CSV_STATE}/"


def alerts_state_relpath(region: str, instrument: str) -> str:
    """<region>/alerts_state/alerts_<region>_<instrument>.csv"""
    return f"{region}/{ALERTS_STATE}/alerts_{region}_{instrument}.csv"


def health_summary_relpath(region: str) -> str:
    """<region>/alerts_state/health_summary_<region>.csv: per site the last daily health
    summary (humidity / battery over 24 h) of auswaves-alerts -- the day it was done, the
    24 h statistics and whether it was emailed."""
    return f"{region}/{ALERTS_STATE}/health_summary_{region}.csv"


def alerts_status_relpath(region: str) -> str:
    """<region>/alerts_state/status_<region>.csv: the latest buoy status per site as seen
    by auswaves-alerts (newest data, humidity, battery, alert flags); read by AusWaves Admin.
    """
    return f"{region}/{ALERTS_STATE}/status_{region}.csv"


def ops_state_relpath(writer: str) -> str:
    """alerts_state/ops/ops_<writer>.csv (one file per writer; the watchdog's own
    ops_watchdog.csv stays local: it reports on its machine)."""
    return f"{ALERTS_STATE}/ops/ops_{writer}.csv"


def buoys_state_path(
    region: str, website_filename: str, instrument: str, local_root: Path | None = None
) -> Path:
    return local_path(
        buoys_state_relpath(region, website_filename, instrument), local_root
    )


def buoys_state_dir(region: str, local_root: Path | None = None) -> Path:
    return local_path(buoys_state_dir_relpath(region), local_root)


def alerts_state_path(
    region: str, instrument: str, local_root: Path | None = None
) -> Path:
    return local_path(alerts_state_relpath(region, instrument), local_root)


def ops_state_path(writer: str, local_root: Path | None = None) -> Path:
    return local_path(ops_state_relpath(writer), local_root)


def heartbeat_path(script: str, local_root: Path | None = None) -> Path:
    return local_path(f"{STATE}/heartbeat/{script}.json", local_root)


def log_dir(local_now: datetime, local_root: Path | None = None) -> Path:
    """<root>/log_files/YYYY/MM/DD using the (explicit) local date."""
    return local_path(
        f"{LOG_FILES}/{local_now:%Y}/{local_now:%m}/{local_now:%d}", local_root
    )
