"""buoys_metadata.csv loading for the AusWaves pipelines."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.auswaves import paths

load_dotenv()

METADATA_FILE_NAME = "buoys_metadata.csv"


def default_metadata_file() -> Path:
    base = os.getenv("METADATA_PATH")
    if not base:
        raise EnvironmentError("METADATA_PATH is not set (see .env)")
    return Path(base) / METADATA_FILE_NAME


def _split_emails(value) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    return [e.strip() for e in str(value).replace(",", ";").split(";") if e.strip()]


def fallback_alert_emails() -> list[str]:
    return _split_emails(os.getenv("AUSWAVES_ALERT_FALLBACK_EMAILS"))


def override_alert_emails() -> list[str]:
    """Testing only: when AUSWAVES_ALERT_OVERRIDE_EMAILS is set, every buoy alert goes
    to this list (and only this list), whatever buoys_metadata.csv says."""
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
    time_cutoff: float          # hours, transmission-gap alert
    search_rad: float           # metres, out-of-radius alert
    send_alert_emails: bool
    alert_emails: list[str]
    sofar_token: str | None = None
    datawell_name: str | None = None
    datawell_datapath: str | None = None

    @property
    def alert_recipients(self) -> list[str]:
        """Test override (.env) if set, else site recipients from buoys_metadata.csv,
        else the .env fallback list."""
        return override_alert_emails() or self.alert_emails or fallback_alert_emails()

    @property
    def alerts_enabled(self) -> bool:
        """send_alert_emails from buoys_metadata.csv; always on while the test override is set."""
        return self.send_alert_emails or bool(override_alert_emails())

    def __repr__(self) -> str:  # never print the token
        return f"Site(name={self.name!r}, serial={self.serial!r}, type={self.type!r}, region={self.region!r})"


def _opt_str(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    value = str(value).strip()
    return value or None


def load_sites(buoy_type: str, metadata_file: str | os.PathLike | None = None,
               site_names: list[str] | None = None) -> list[Site]:
    """Sites of one ``type`` (sofar / omc / datawell), optionally restricted to ``site_names``."""
    path = Path(metadata_file) if metadata_file else default_metadata_file()
    df = pd.read_csv(path)
    df = df[df["type"].astype(str).str.strip().str.lower() == buoy_type.lower()]
    if site_names:
        unknown = sorted(set(site_names) - set(df["name"]))
        if unknown:
            raise ValueError(f"sites not found in {path.name} for type={buoy_type}: {unknown}")
        df = df[df["name"].isin(site_names)]

    sites = []
    for row in df.to_dict("records"):
        sites.append(Site(
            name=str(row["name"]).strip(),
            serial=str(row["serial"]).strip(),
            type=str(row["type"]).strip().lower(),
            region=paths.region_from_web_path(row["web_path"]),
            website_filename=str(row["website_filename"]).strip(),
            deploy_lat=float(row["DeployLat"]),
            deploy_lon=float(row["DeployLon"]),
            time_cutoff=float(row["time_cutoff"]),
            search_rad=float(row["search_rad"]),
            send_alert_emails=bool(int(row.get("send_alert_emails", 0) or 0)),
            alert_emails=_split_emails(row.get("alert_emails")),
            sofar_token=_opt_str(row.get("sofar_token")),
            datawell_name=_opt_str(row.get("datawell_name")),
            datawell_datapath=_opt_str(row.get("datawell_datapath")),
        ))
    return sites
