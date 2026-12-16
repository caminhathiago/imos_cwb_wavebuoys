"""buoys_metadata.csv loading for the AusWaves (and new AODN) pipelines.

Trimmed schema (buoys_metadata_dev.csv), one row per site:

    name, region, enable_pipeline, process_aodn, send_aodn, serial, type, datawell_name,
    version, sofar_token, DeployLoc, DeployLat, DeployLon, DeployDepth, time_cutoff,
    search_rad, send_alert_emails, alert_emails, wmo_id, wigos_id, qc_config_id,
    alert_geofence, alert_time_gap, alert_battery, alert_humidity,
    operating_institution_id, funding

* ``region`` (wa, vic, ...) -> folder / website file / timezone via core/regions.py;
* ``enable_pipeline`` = 1 puts the site in the AusWaves chain (sites stay in the file while
  a buoy is offline); AODN additionally needs ``process_aodn`` (build) / ``send_aodn`` (push);
* the Datawell receiver folder is ``DATAWELL_DATAPATH`` (.env), not a column;
* ``alert_<kind>`` (geofence, time_gap, battery, humidity): 0 = no email for that
  alert (still checked and logged); 1 / blank / no column = on. ``send_alert_emails``
  stays the master switch of the site;
* .env AUSWAVES_ALERT_HUMIDITY / AUSWAVES_ALERT_BATTERY = 0 switch that alert off for
  every site (still checked and logged); missing / blank / 1 = the site's columns decide;
* ``operating_institution_id``: row of regional_metadata.csv (one per operating
  institution + region combination) the site operates under; ``funding``: ``national``
  (AODN attributes / file prefix from the IMOS row, NATIONAL_OI_ID) or ``co-invest``
  (from the site's own row). See aodn/metadata.py.

The old full schema (web_path, website_filename, datawell_datapath, no enable_pipeline) is
still read, so the live file keeps working until it is replaced.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.core import paths, regions

load_dotenv()

# per-alert email switches: buoys_metadata column alert_<kind>
ALERT_KINDS = ("geofence", "time_gap", "battery", "humidity")

# global switches (.env) for every site: 0 / false / no / off = no email for that alert
GLOBAL_ALERT_ENV = {
    "humidity": "AUSWAVES_ALERT_HUMIDITY",
    "battery": "AUSWAVES_ALERT_BATTERY",
}
_OFF_VALUES = {"0", "false", "no", "off"}


def global_alert_on(kind: str) -> bool:
    """The .env master switch of ``kind`` (missing / blank = on; kinds without one: on)."""
    name = GLOBAL_ALERT_ENV.get(kind)
    value = (os.getenv(name) or "").strip().lower() if name else ""

    return value not in _OFF_VALUES


METADATA_FILE_NAME = "buoys_metadata.csv"

# link to regional_metadata.csv (buoys_metadata column = regional_metadata key column)
OI_ID_COLUMN = "operating_institution_id"
FUNDING_COLUMN = "funding"
FUNDING_NATIONAL = "national"
FUNDING_COINVEST = "co-invest"
FUNDING_VALUES = (FUNDING_NATIONAL, FUNDING_COINVEST)
NATIONAL_OI_ID = 1  # the IMOS row: attributes of every national site
# regional_metadata.csv columns an AODN file needs (in the row the attributes come from)
REGIONAL_REQUIRED = (
    "operating_institution_nc_preffix",
    "operating_institution_long_name",
    "principal_investigator",
    "principal_investigator_email",
    "project",
    "citation",
    "acknowledgement",
)


def default_metadata_file() -> Path:
    """AUSWAVES_METADATA_FILE if set (AusWaves only; e.g. a test metadata file), else
    METADATA_PATH/buoys_metadata.csv (shared with the AODN scripts)."""
    override = os.getenv("AUSWAVES_METADATA_FILE")

    if override:
        return Path(override)

    base = os.getenv("METADATA_PATH")

    if not base:
        raise EnvironmentError("METADATA_PATH is not set (see .env)")

    return Path(base) / METADATA_FILE_NAME


METADATA_S3_ENV = "AUSWAVES_METADATA_S3"


def metadata_source(log=None) -> Path:
    """The metadata file the pipelines read.

    AUSWAVES_METADATA_S3 set (path under the S3 prefix, e.g. buoys_metadata_dev.csv): the
    S3 copy is the master -- it is read and mirrored to <local root>/<path> (written only
    when it differs), and that local copy is returned; if S3 cannot be read, the last local
    copy is used (warning). Edits made with AusWaves Admin (S3 only) reach the VM this
    way. Not set: default_metadata_file() (a local / network file).
    """
    relpath = (os.getenv(METADATA_S3_ENV) or "").strip().strip("/")

    if not relpath:
        return default_metadata_file()

    return _mirror_from_s3(relpath)  # cached per process: one S3 read per run


_MIRRORED: dict[str, Path] = {}
# threaded scripts (sites in threads) may ask for the same file at once: one thread mirrors
# it, the others wait for it (else they race on replacing the local copy -> PermissionError)
_MIRROR_LOCK = threading.Lock()


def _mirror_from_s3(relpath: str, what: str = "buoys metadata") -> Path:
    """S3 <prefix><relpath> mirrored to <local root>/<relpath>; the local path (cached per
    process). S3 unreadable: the last local copy (warning). Also used for the qc config.
    """
    if relpath in _MIRRORED:
        return _MIRRORED[relpath]

    with _MIRROR_LOCK:
        if relpath in _MIRRORED:  # mirrored by another thread meanwhile
            return _MIRRORED[relpath]

        return _mirror_once(relpath, what)


def _mirror_once(relpath: str, what: str) -> Path:
    import logging

    from wavebuoy_nrt.aws.s3 import AusWavesS3
    from wavebuoy_nrt.core.storage import AusWavesStorage

    logger = logging.getLogger(__name__)
    local = paths.local_path(relpath)

    try:
        storage = AusWavesStorage(s3=AusWavesS3())
        content = storage.read_bytes(relpath)
    except Exception as e:
        content = None
        reason = f"{type(e).__name__}: {e}"
    else:
        reason = "not found on S3"

    if content:
        storage.sync_local(relpath, content)  # logs "local copy repaired" when updated
    elif local.exists():
        logger.warning(
            "%s %s not read from S3 (%s); using the local copy %s",
            what,
            relpath,
            reason,
            local,
            extra={"error_type": "LocalCopyUsed"},
        )
    else:
        raise FileNotFoundError(
            f"{what} {relpath}: {reason}, and no local copy at {local}"
        )

    _MIRRORED[relpath] = local

    return local


def _split_emails(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []

    return [e.strip() for e in str(value).replace(",", ";").split(";") if e.strip()]


def fallback_alert_emails() -> list[str]:
    return _split_emails(os.getenv("AUSWAVES_ALERT_FALLBACK_EMAILS"))


def override_alert_emails() -> list[str]:
    """Testing only: when AUSWAVES_ALERT_OVERRIDE_EMAILS is set (';' or ',' separated),
    every buoy alert that is sent goes to this list (and only this list) instead of the
    site's alert_emails. It does not switch alerts on: send_alert_emails and the
    alert_<kind> columns of buoys_metadata.csv still decide what is sent."""
    return _split_emails(os.getenv("AUSWAVES_ALERT_OVERRIDE_EMAILS"))


@dataclass
class Site:
    """One row of buoys_metadata.csv, with the fields the AusWaves pipelines use."""

    name: str
    serial: str
    type: str
    region: str
    website_filename: str
    deploy_lat: float
    deploy_lon: float
    time_cutoff: float  # hours, transmission-gap alert
    search_rad: float  # metres, out-of-radius alert
    send_alert_emails: bool
    alert_emails: list[str]
    sofar_token: str | None = None
    datawell_name: str | None = None
    datawell_datapath: str | None = None
    qc_config_id: int | None = (
        None  # qc_config.csv config_id (buoys_metadata.csv qc_config_id)
    )
    deploy_depth: float | None = None  # m; 0 = drifter (watch circle not applied)
    region_key: str | None = None  # wa, vic, ... (core/regions.py)
    timezone: str | None = None
    enable_pipeline: bool = True
    process_aodn: bool = False
    send_aodn: bool = False
    version: str | None = None
    deploy_loc: str | None = None
    wmo_id: str | None = None
    wigos_id: str | None = None
    operating_institution_id: int | None = None  # regional_metadata.csv row
    funding: str | None = None  # national | co-invest (FUNDING_VALUES)
    # per-alert email switches (alert_<kind> columns; blank -> on)
    alert_toggles: dict[str, bool] = field(default_factory=dict)

    @property
    def is_drifter(self) -> bool:
        return self.deploy_depth == 0

    @property
    def aodn_build(self) -> bool:
        """AODN netCDF built: enable_pipeline AND process_aodn."""
        return self.enable_pipeline and self.process_aodn

    @property
    def aodn_push(self) -> bool:
        """AODN netCDF delivered: enable_pipeline AND process_aodn AND send_aodn."""
        return self.aodn_build and self.send_aodn

    @property
    def alert_recipients(self) -> list[str]:
        """Test override (.env) if set, else site recipients from buoys_metadata.csv,
        else the .env fallback list."""
        return override_alert_emails() or self.alert_emails or fallback_alert_emails()

    @property
    def alerts_enabled(self) -> bool:
        """send_alert_emails from buoys_metadata.csv (the test override only replaces the
        recipients, see alert_recipients)."""
        return self.send_alert_emails

    def alert_on(self, kind: str) -> bool:
        """Email this alert kind (geofence / time_gap / battery / humidity): the .env
        switch of the kind (humidity / battery), the site's master switch
        (alerts_enabled) and its alert_<kind> column (blank -> on)."""
        return (
            global_alert_on(kind)
            and self.alerts_enabled
            and self.alert_toggles.get(kind, True)
        )

    def alert_off_reason(self, kind: str) -> str | None:
        """Why ``kind`` is not emailed for this site (None = it is)."""
        if not global_alert_on(kind):
            return f"{GLOBAL_ALERT_ENV[kind]}=0"

        if not self.alerts_enabled:
            return "send_alert_emails=0"

        if not self.alert_toggles.get(kind, True):
            return f"alert_{kind}=0"

        return None

    @property
    def has_geofence(self) -> bool:
        """A geofence is defined: search_rad > 0 and a deployment position (not blank,
        not 0, 0). Drifters leave search_rad blank -> no out-of-radius check."""
        values = (self.search_rad, self.deploy_lat, self.deploy_lon)

        return (
            all(v is not None and math.isfinite(v) for v in values)
            and self.search_rad > 0
            and (self.deploy_lat, self.deploy_lon) != (0, 0)
        )

    def __repr__(self) -> str:  # never print the token
        return f"Site(name={self.name!r}, serial={self.serial!r}, type={self.type!r}, region={self.region!r})"


def _opt_str(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None

    value = str(value).strip()

    return value or None


def _opt_float(value) -> float | None:
    value = _opt_str(value)

    try:
        return None if value is None else float(value)
    except ValueError:
        return None


def _opt_int(value) -> int | None:
    value = _opt_str(value)
    return None if value is None else int(float(value))


def _flag(value, default: bool = False) -> bool:
    """1 / 0 / blank columns -> bool (blank -> default)."""
    value = _opt_str(value)

    if value is None:
        return default

    try:
        return bool(int(float(value)))
    except ValueError:
        return value.lower() in ("true", "yes", "y")


def _opt_int_lenient(value) -> int | None:
    """Like _opt_int, but text that is not a whole number gives None (the AODN step
    reports the site; the other pipelines do not use the column)."""
    try:
        value = _opt_int(value)
    except ValueError:
        return None

    return value


def _id(value) -> str | None:
    """wmo_id / wigos_id: keep as text, without a spurious '.0'."""
    value = _opt_str(value)

    return value[:-2] if value and value.endswith(".0") else value


def _region(row: dict) -> regions.Region:
    if _opt_str(row.get("region")):
        return regions.get(row["region"])

    return regions.get(paths.region_from_web_path(row["web_path"]))  # old schema


def _site(row: dict) -> Site:
    region = _region(row)
    name = str(row["name"]).strip()

    return Site(
        name=name,
        serial=str(row["serial"]).strip(),
        type=str(row["type"]).strip().lower(),
        region=region.folder,
        website_filename=region.website_filename,
        deploy_lat=float(row["DeployLat"]),
        deploy_lon=float(row["DeployLon"]),
        time_cutoff=float(row["time_cutoff"]),
        search_rad=float(row["search_rad"]),
        send_alert_emails=_flag(row.get("send_alert_emails")),
        alert_emails=_split_emails(row.get("alert_emails")),
        sofar_token=_opt_str(row.get("sofar_token")),
        datawell_name=_opt_str(row.get("datawell_name")),
        datawell_datapath=os.getenv("DATAWELL_DATAPATH")
        or _opt_str(row.get("datawell_datapath")),
        qc_config_id=_opt_int(row.get("qc_config_id")),
        deploy_depth=_opt_float(row.get("DeployDepth")),
        region_key=region.key,
        timezone=regions.site_timezone(name, region),
        # old schema: no column -> on
        enable_pipeline=_flag(row.get("enable_pipeline"), default=True),
        process_aodn=_flag(row.get("process_aodn")),
        send_aodn=_flag(row.get("send_aodn")),
        version=_opt_str(row.get("version")),
        deploy_loc=_opt_str(row.get("DeployLoc")),
        wmo_id=_id(row.get("wmo_id")),
        wigos_id=_opt_str(row.get("wigos_id")),
        operating_institution_id=_opt_int_lenient(row.get(OI_ID_COLUMN)),
        funding=(_opt_str(row.get(FUNDING_COLUMN)) or "").lower() or None,
        alert_toggles={
            kind: _flag(row.get(f"alert_{kind}"), default=True) for kind in ALERT_KINDS
        },
    )


def load_sites(
    buoy_type: str,
    metadata_file: str | os.PathLike | None = None,
    site_names: list[str] | None = None,
    log=None,
    strict: bool = True,
) -> list[Site]:
    """Sites of one ``type`` (sofar / omc / datawell) with ``enable_pipeline`` = 1.

    ``site_names`` (-s) restricts the list and overrides ``enable_pipeline`` (a disabled site
    named explicitly is processed, e.g. a manual backfill before enabling it). ``strict=False``:
    names of other types are ignored (scripts covering several instruments check them).
    """
    path = Path(metadata_file) if metadata_file else metadata_source(log)
    df = pd.read_csv(path, dtype={"sofar_token": str, "serial": str, "wigos_id": str})
    df = df[df["type"].astype(str).str.strip().str.lower() == buoy_type.lower()]

    if site_names:
        unknown = sorted(set(site_names) - set(df["name"]))

        if unknown and strict:
            raise ValueError(
                f"sites not found in {path.name} for type={buoy_type}: {unknown}"
            )

        df = df[df["name"].isin(site_names)]

    sites = [_site(row) for row in df.to_dict("records")]

    if site_names:
        disabled = [s.name for s in sites if not s.enable_pipeline]

        if disabled and log is not None:
            log.info(
                f"processing site(s) with enable_pipeline=0 because they were named explicitly: {disabled}"
            )

        return sites

    return [s for s in sites if s.enable_pipeline]
