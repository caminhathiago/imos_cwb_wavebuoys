"""AODN metadata: deployment sheets (IRDS), regional metadata, site ids, global attributes.

Ported from the current AODN pipeline (wavebuoy_nrt/netcdf/writer.py + lookup.py, which stay
unchanged until switchover) so the attributes match the production files.

Deployment sheets: IRDS_PATH/Data/<region folder>/<Site without '_'>/metadata/
metadata_<site>_deploy<YYYYmmdd>.xlsx (AODN_metadata/ accepted). The sheet that applies to a
month is the one with the latest deploy date <= the month's end; its deploy date is also the
earliest data the AODN products contain (backfill start for a new site).

Operating institution: buoys_metadata.csv ``operating_institution_id`` -> the row of
regional_metadata.csv (S3 master AUSWAVES_REGIONAL_METADATA_S3, else METADATA_PATH; key
column ``operating_institution_id``, one row per operating institution + region). The
attributes (file-name prefix, institution, PI, citation, ...) come from:
  * ``funding`` = national   -> the IMOS row (NATIONAL_OI_ID);
  * ``funding`` = co-invest  -> the site's own row.
(The "Operating institution" row of the deployment sheets is no longer read.)
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.core.metadata import (
    FUNDING_COINVEST,
    FUNDING_NATIONAL,
    FUNDING_VALUES,
    NATIONAL_OI_ID,
    OI_ID_COLUMN,
    REGIONAL_REQUIRED,
    Site,
)

load_dotenv()
logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent / "config"
NC_FILE_NAME = {
    "bulk": "{operating_institution}_{month:%Y%m}01_{site_id}_RT_WAVE-PARAMETERS_monthly.nc",
    "spectral": "{operating_institution}_{month:%Y%m}01_{site_id}_RT_WAVE-SPECTRA_monthly.nc",
}
PPA_SITE_SUFFIX = "PPA"
PPA_UNSPLIT_TOKENS = ("B15", "C02", "CO2")
_DEPLOY_RE = re.compile(r"^metadata_[A-Za-z0-9]+_deploy(\d{6,8})\.xlsx$")


class MetadataMissing(Exception):
    """No deployment sheet (or no regional metadata) -> the site is not published to AODN yet."""


# =============================================================================
# site ids
# =============================================================================


def _camel_to_id(site_id: str) -> str:
    site_id = re.sub(r"([a-z])([A-Z])", r"\1-\2", site_id)
    site_id = re.sub(r"([A-Za-z])(\d+)", r"\1-\2", site_id)

    return site_id.upper()


def site_id(site_name: str) -> str:
    """Site id used in file names and the site_name attribute (as production):
    'TorbayInshore' -> 'TORBAY-INSHORE', 'PortHedlandB15PPA' -> 'PORT-HEDLAND-B15',
    'TIDE_SouthAfricaDrifting05' -> 'UWA-DRIFTER-05'."""
    m = re.match(r"^TIDE_SouthAfricaDrifting(\d+)$", site_name)

    if m:
        return f"UWA-DRIFTER-{m.group(1)}"

    name = re.sub(r"_+", "", site_name).strip()

    if not name.endswith(PPA_SITE_SUFFIX):
        return _camel_to_id(name)

    base = name.removesuffix(PPA_SITE_SUFFIX)

    for token in PPA_UNSPLIT_TOKENS:
        if base.endswith(token):
            return f"{_camel_to_id(base.removesuffix(token))}-{token}"

    return _camel_to_id(base)


# =============================================================================
# deployment sheets + regional metadata
# =============================================================================


@dataclass(frozen=True)
class Deployment:
    path: str
    deploy_date: date
    values: dict  # Parameter -> "Metadata Wave Buoy" value

    def get(self, key: str, default=None):
        v = self.values.get(key, default)
        return default if (isinstance(v, float) and np.isnan(v)) else v


def _deploy_date(path: str) -> date:
    digits = _DEPLOY_RE.match(Path(path).name).group(1)
    return datetime.strptime(digits, "%Y%m%d" if len(digits) == 8 else "%Y%m").date()


def deployment_files(site: Site) -> list[str]:
    """Valid deployment sheets of a site, oldest first (lock files '~$...' ignored)."""
    base = os.getenv("IRDS_PATH")

    if not base:
        raise EnvironmentError("IRDS_PATH is not set (see .env)")

    folder = Path(base) / "Data" / site.region / site.name.replace("_", "")
    files = []

    for sub in ("metadata", "AODN_metadata"):
        files += [
            f
            for f in glob.glob(str(folder / sub / "*.xlsx"))
            if not Path(f).name.startswith("~$") and _DEPLOY_RE.match(Path(f).name)
        ]

    if not files:
        raise MetadataMissing(
            f"no deployment sheet metadata_<site>_deploy<YYYYmmdd>.xlsx in {folder}\\metadata"
        )

    return sorted(set(files), key=_deploy_date)


@lru_cache(maxsize=None)
def _read_sheet(path: str) -> dict | None:
    """Parameter -> value; None for a non-standard sheet (no 'Parameter' / 'Metadata ...' column,
    e.g. the old multi-site sheets)."""
    df = pd.read_excel(path, engine="openpyxl")
    value_cols = df.filter(regex="Metadata").columns

    if "Parameter" not in df or len(value_cols) == 0:
        return None

    return dict(zip(df["Parameter"].astype(str), df[value_cols[0]]))


def deployments(site: Site) -> list[Deployment]:
    """Standard deployment sheets of a site, oldest first (non-standard sheets are skipped)."""
    deps = [
        Deployment(f, _deploy_date(f), v)
        for f in deployment_files(site)
        if (v := _read_sheet(f)) is not None
    ]

    if not deps:
        raise MetadataMissing(
            f"no standard deployment sheet (Parameter / 'Metadata Wave Buoy' columns) for {site.name}"
        )

    return deps


def deployment_for(deps: list[Deployment], month: pd.Period) -> Deployment | None:
    """Sheet with the latest deploy date <= the month's last day (None: month before deployment)."""
    end = month.end_time.date()
    valid = [d for d in deps if d.deploy_date <= end]

    return valid[-1] if valid else None


REGIONAL_METADATA_S3_ENV = "AUSWAVES_REGIONAL_METADATA_S3"


def regional_metadata_file() -> Path:
    """AUSWAVES_REGIONAL_METADATA_S3 set (path under the S3 prefix, e.g.
    regional_metadata.csv): the S3 copy is the master, mirrored to <local root>/<path> like
    buoys_metadata (S3 down -> last local copy). Not set: METADATA_PATH/regional_metadata.csv.
    """
    s3_relpath = (os.getenv(REGIONAL_METADATA_S3_ENV) or "").strip().strip("/")

    if s3_relpath:
        from wavebuoy_nrt.core.metadata import _mirror_from_s3

        return _mirror_from_s3(s3_relpath, what="regional metadata")

    base = os.getenv("METADATA_PATH")

    if not base:
        raise EnvironmentError(
            f"neither {REGIONAL_METADATA_S3_ENV} nor METADATA_PATH is set (see .env)"
        )

    return Path(base) / "regional_metadata.csv"


@lru_cache(maxsize=1)
def regional_metadata() -> pd.DataFrame:
    """regional_metadata.csv indexed by operating_institution_id."""
    reg = pd.read_csv(regional_metadata_file(), encoding="utf-8-sig")

    if OI_ID_COLUMN not in reg:
        raise MetadataMissing(
            f"regional_metadata.csv has no {OI_ID_COLUMN!r} column (renamed from region_id)"
        )

    return reg.set_index(reg[OI_ID_COLUMN].astype(int), drop=False)


def regional_row(site: Site) -> pd.Series:
    """The regional_metadata.csv row the site's AODN attributes come from: the IMOS row
    (NATIONAL_OI_ID) for a national site, else the site's own operating institution row.
    Raises MetadataMissing (site not published yet) when the link or that row is
    incomplete."""
    oi_id, funding = site.operating_institution_id, site.funding

    if oi_id is None:
        raise MetadataMissing(f"{OI_ID_COLUMN} not set in buoys_metadata")

    if funding not in FUNDING_VALUES:
        raise MetadataMissing(
            f"funding must be {' or '.join(FUNDING_VALUES)} in buoys_metadata "
            f"(is {funding!r})"
        )

    reg = regional_metadata()

    if oi_id not in reg.index:
        raise MetadataMissing(f"{OI_ID_COLUMN} {oi_id} not in regional_metadata.csv")

    if funding == FUNDING_COINVEST and oi_id == NATIONAL_OI_ID:
        raise MetadataMissing(
            f"co-invest site with {OI_ID_COLUMN} {NATIONAL_OI_ID} (IMOS): set the "
            "operating institution's own row"
        )

    use = NATIONAL_OI_ID if funding == FUNDING_NATIONAL else oi_id

    if use not in reg.index:
        raise MetadataMissing(f"{OI_ID_COLUMN} {use} not in regional_metadata.csv")

    row = reg.loc[use]
    missing = [c for c in REGIONAL_REQUIRED if c not in row or _blank(row[c])]

    if missing:
        raise MetadataMissing(
            f"regional_metadata.csv row {use} ({row.get('operating_institution')}) "
            f"lacks {', '.join(missing)}"
        )

    return row


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value)) or not str(
        value
    ).strip()


def file_prefix(site: Site) -> str:
    return str(regional_row(site)["operating_institution_nc_preffix"]).strip()


def file_name(product: str, site: Site, month: pd.Period) -> str:
    return NC_FILE_NAME[product].format(
        operating_institution=file_prefix(site),
        month=month.to_timestamp(),
        site_id=site_id(site.name),
    )


# =============================================================================
# attributes
# =============================================================================


# wave_motion_sensor_type (template options: GPS, accelerometer)
SENSOR_TYPE = {"sofar": "GPS", "omc": "GPS", "datawell": "accelerometer"}

# variable attributes that differ from the template, per (product, instrument)
VARIABLE_OVERRIDES = {
    # DWR4 spectra: 0.025-1.0 Hz (template: Spotter 0.03-0.8 Hz)
    ("spectral", "datawell"): {"FREQUENCY": {"valid_min": 0.025, "valid_max": 1.0}},
}


@lru_cache(maxsize=None)
def attrs_template(product: str) -> dict:
    name = {"bulk": "bulk_attrs.json", "spectral": "spectral_attrs.json"}[product]
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def _water_depth(dep: Deployment):
    v = dep.get("Water depth")

    if isinstance(v, str):
        m = re.search(r"(\d+(\.\d+)?)", v)
        v = m.group(1) if m else None

    # as production (e.g. 28.5 m)
    return np.float32(float(v)) if v is not None else None


def global_attributes(
    site: Site, dep: Deployment, product: str, watch_circle_m: float | None
) -> dict:
    """Attributes that do not depend on the data (data-derived ones: see dataset.data_attributes)."""
    drifter = site.is_drifter
    reg = regional_row(site)
    sid = site_id(site.name)
    institution = reg["operating_institution_long_name"]
    instrument = dep.get("Instrument")
    title = (
        f"Near real time integral wave parameters from wave buoys collected by {institution} "
        f"using a {instrument} at {sid}"
    )
    a = {
        "site_name": sid,
        "instrument": instrument,
        "transmission": dep.get("Transmission"),
        "hull_serial_number": dep.get("Hull serial number"),
        "water_depth": np.nan if drifter else _water_depth(dep),
        "water_depth_units": np.nan if drifter else "m",
        "instrument_burst_duration": dep.get("Instrument burst duration"),
        "instrument_burst_interval": dep.get("Instrument burst interval"),
        "instrument_burst_units": "s",
        "instrument_sampling_interval": dep.get("Instrument sampling interval"),
        "spotter_id": dep.get("Spotter_id ", dep.get("Spotter_id")),
        "wave_sensor_serial_number": dep.get("Wave sensor serial number"),
        "title": title,
        "abstract": title,
        "principal_investigator": reg["principal_investigator"],
        "principal_investigator_email": reg["principal_investigator_email"],
        "citation": reg["citation"],
        "acknowledgement": reg["acknowledgement"],
        "project": reg["project"],
        "institution": institution,
        "wigos_id": site.wigos_id or "n/a",
        "wmo_id": site.wmo_id or "n/a",
        "author": "Thiago Caminha",
        "author_email": "thiago.caminha@uwa.edu.au",
        "data_centre": "Australian Ocean Data Network (AODN)",
        "data_centre_email": "info@aodn.org.au",
        "Conventions": "CF-1.6",
        "standard_name_vocabulary": "NetCDF Climate and Forecast CF Standard Name Table Version 78",
        "naming_authority": "IMOS",
        "license": "http://creativecommons.org/licenses/by/4.0/",
        "cdm_data_type": "Trajectory" if drifter else "Station",
        "platform": "drifter surface buoy" if drifter else "moored surface buoy",
        "references": "http://www.imos.org.au",
        "wave_buoy_type": "directional",
        "wave_motion_sensor_type": SENSOR_TYPE.get(site.type, "GPS"),
        "disclaimer": 'Data, products and services from IMOS are provided \\"as is\\" without any warranty '
        "as to fitness for a particular purpose.",
        "geospatial_lat_units": "degrees_north",
        "geospatial_lon_units": "degrees_east",
    }

    if site.type != "sofar":  # Spotter only
        a.pop("spotter_id")

    if not drifter and watch_circle_m is not None:
        a["watch_circle"] = int(round(watch_circle_m))
        a["watch_circle_unit"] = "m"

    if product == "spectral":
        a["spectral_analysis_technique"] = "Fast Fourier Transform"
        a["spectral_analysis_technique_reference"] = (
            "Kuik, A. J., van Vledder, G. P., & Holthuijsen, L. H. (1988). A Method for the Routine Analysis of "
            "Pitch-and-Roll Buoy Wave Data, Journal of Physical Oceanography, 18(7), 1020-1034. Retrieved Feb 21, "
            "2022, from https://journals.ametsoc.org/view/journals/phoc/18/7/1520-0485_1988_018_1020_amftra_2_0_co_2.xml"
        )

    # missing sheet values -> template fallback (as production), else dropped; a template
    # placeholder such as "{hull_serial_number}" is never written: NaN instead (as production)
    template = attrs_template(product).get("general_attributes", {})

    for k, v in list(a.items()):
        if v is None:
            if k in template:
                t = template[k]
                a[k] = (
                    np.nan if isinstance(t, str) and re.fullmatch(r"\{\w+\}", t) else t
                )
            else:
                logger.debug("attribute %s missing for %s; omitted", k, site.name)
                del a[k]

    return a


def now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
