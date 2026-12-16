"""The columns AusWaves Admin shows: label, kind of widget, checks, and how a value is
written back to its cell.

Both files are plain comma-separated text read by splitting on commas (the publisher,
MATLAB, the website), so no value may contain a comma, a quote or a line break.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from wavebuoy_nrt.core.metadata import FUNDING_COLUMN, FUNDING_VALUES, OI_ID_COLUMN

FORBIDDEN = re.compile(r'[,"\r\n]')
EMAIL = re.compile(r"^[^@\s;]+@[^@\s;]+\.[^@\s;]+$")
EMPTY = ("", "nan", "na", "none")


@dataclass(frozen=True)
class Field:
    column: str
    label: str
    # flag | choice | int | float | text | emails | date | secret | readonly
    kind: str
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    required: bool = False
    choices: tuple[tuple[str, str], ...] = ()
    decimals: int = 6
    blank_on: bool = False  # flag: an empty cell means on (alert_<kind> columns)

    @property
    def numeric(self) -> bool:
        return self.kind in ("int", "float")


# ---------------------------------------------------------------------------
# buoys_metadata.csv
# ---------------------------------------------------------------------------

METADATA_FIELDS: list[Field] = [
    Field(
        "enable_pipeline",
        "Run pipeline",
        "flag",
        "enable_pipeline: the site is processed by the AusWaves chain",
    ),
    Field(
        "process_aodn",
        "Build AODN netCDF",
        "flag",
        "process_aodn: AODN files are built (also needs Run pipeline)",
    ),
    Field(
        "send_aodn",
        "Send to AODN",
        "flag",
        "send_aodn: AODN files are pushed (also needs Run pipeline and Build AODN)",
    ),
    Field(
        "send_alert_emails",
        "Send buoy alert emails",
        "flag",
        "send_alert_emails: master switch for this site's buoy alert emails",
    ),
    Field(
        "alert_geofence",
        "Geofence alert",
        "flag",
        "alert_geofence: email when the buoy is outside the geofence (blank = on)",
        blank_on=True,
    ),
    Field(
        "alert_time_gap",
        "Transmission-gap alert",
        "flag",
        "alert_time_gap: email when no data for time_cutoff hours (blank = on)",
        blank_on=True,
    ),
    Field(
        "alert_battery",
        "Battery alert",
        "flag",
        "alert_battery: daily summary email (10:00 AWST) when the 24 h battery min or "
        "mean <= 3.8 V (Spotter; blank = on)",
        blank_on=True,
    ),
    Field(
        "alert_humidity",
        "Humidity alert",
        "flag",
        "alert_humidity: daily summary email (10:00 AWST) when the 24 h internal "
        "humidity max or mean >= 70 % (Spotter; blank = on)",
        blank_on=True,
    ),
    Field(
        "DeployLat",
        "Deployment latitude",
        "float",
        "DeployLat (decimal degrees)",
        -90,
        90,
        True,
    ),
    Field(
        "DeployLon",
        "Deployment longitude",
        "float",
        "DeployLon (decimal degrees)",
        -180,
        360,
        True,
    ),
    Field(
        "search_rad",
        "Geofence radius (m)",
        "float",
        "search_rad: geofence (alert and watch-circle QC); empty = none, e.g. drifters",
        0.1,
        None,
        decimals=1,
    ),
    Field(
        "DeployDepth",
        "Deployment depth (m)",
        "float",
        "DeployDepth; 0 = drifter (no watch circle)",
        0,
        None,
        decimals=2,
    ),
    Field(
        "time_cutoff",
        "Transmission-gap alert (h)",
        "float",
        "time_cutoff: hours without data before an alert",
        0.1,
        None,
        True,
        decimals=2,
    ),
    Field(
        "alert_emails",
        "Alert emails",
        "emails",
        "alert_emails: separated by ;",
    ),
    Field(
        "qc_config_id",
        "QC config id",
        "int",
        "qc_config_id: config_id in qc_config.csv",
        0,
    ),
    Field(
        FUNDING_COLUMN,
        "Funding",
        "choice",
        "funding: national = AODN attributes and file prefix from the IMOS row; "
        "co-invest = from the operating institution's own row",
        choices=tuple((v, v) for v in FUNDING_VALUES),
    ),
    Field(
        OI_ID_COLUMN,
        "Operating institution",
        "int",
        "operating_institution_id: row of regional_metadata.csv (operating "
        "institution + region) the site operates under",
        1,
    ),
    Field("DeployLoc", "Deployment location", "text", "DeployLoc"),
    Field("serial", "Serial", "text", "serial (e.g. SPOT-1234)", required=True),
    Field("version", "Version", "text", "version (e.g. V3, smart_mooring)"),
    Field(
        "datawell_name",
        "Datawell receiver name",
        "text",
        "datawell_name (Datawell buoys only)",
    ),
    Field("wmo_id", "WMO id", "text", "wmo_id"),
    Field("wigos_id", "WIGOS id", "text", "wigos_id"),
    Field(
        "sofar_token",
        "Sofar API token",
        "secret",
        "sofar_token: never shown; type a new token to replace it",
    ),
]

METADATA_READONLY = ("name", "region", "type")

# the 'Alerts settings' section (all buoys_metadata columns)
ALERT_TOGGLES = {
    "geofence": "alert_geofence",
    "time_gap": "alert_time_gap",
    "battery": "alert_battery",
    "humidity": "alert_humidity",
}
ALERT_COLUMNS = (
    "send_alert_emails",
    *ALERT_TOGGLES.values(),
    "search_rad",
    "time_cutoff",
    "alert_emails",
)


# ---------------------------------------------------------------------------
# buoys_<region>.csv (website)
# ---------------------------------------------------------------------------

WEBSITE_FIELDS: list[Field] = [
    Field(
        "enabled",
        "Website display (enabled)",
        "choice",
        "enabled: 0 = not shown, 1 = live, 2 = historical",
        choices=(("0", "0 - not shown"), ("1", "1 - live"), ("2", "2 - historical")),
    ),
    Field("order", "Order", "int", "order: position in the website list"),
    Field(
        "download_enabled",
        "Download enabled",
        "flag",
        "download_enabled: data can be downloaded from the website",
    ),
    Field(
        "download_requires_details",
        "Download requires details",
        "flag",
        "download_requires_details: users fill in their details before downloading",
    ),
    Field(
        "web_display_name",
        "Display name",
        "text",
        "web_display_name",
        required=True,
    ),
    Field(
        "start_date",
        "Start date (UTC)",
        "date",
        "start_date: YYYY-MM-DD or YYYY-MM-DD HH:MM, UTC",
    ),
    Field(
        "end_date",
        "End date (UTC)",
        "date",
        "end_date: empty = still deployed",
    ),
    Field(
        "Latitude",
        "Website latitude",
        "float",
        "Latitude shown on the website",
        -90,
        90,
        True,
        decimals=4,
    ),
    Field(
        "Longitude",
        "Website longitude",
        "float",
        "Longitude shown on the website",
        -180,
        360,
        True,
        decimals=4,
    ),
    Field("description", "Description", "text", "description"),
    Field("image", "Image file", "text", "image (file name)"),
    Field("download_text", "Download text", "text", "download_text"),
]

WEBSITE_READONLY = ("buoy_id", "type", "drifting", "first_updated", "last_updated")

# website columns that follow DeployLat / DeployLon for moored buoys (drifting = 0)
WEBSITE_POSITION = {"DeployLat": "Latitude", "DeployLon": "Longitude"}

FIELDS = {
    "metadata": {f.column: f for f in METADATA_FIELDS},
    "website": {f.column: f for f in WEBSITE_FIELDS},
    "qc": {},  # filled by admin/qcconfig.py
    "regional": {},  # regional_metadata.csv: read only (operating institutions)
}


# ---------------------------------------------------------------------------
# cell <-> value
# ---------------------------------------------------------------------------


def is_empty(cell: str | None) -> bool:
    return cell is None or cell.strip().lower() in EMPTY


def number(cell: str | None) -> float | None:
    if is_empty(cell):
        return None

    try:
        return float(cell)
    except ValueError:
        return None


def flag(cell: str | None) -> bool:
    value = number(cell)
    return bool(value) if value is not None else False


def format_number(value: float, decimals: int) -> str:
    if float(value).is_integer():
        return str(int(value))

    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def date_text(cell: str | None) -> str:
    """posix seconds -> 'YYYY-MM-DD' (midnight) or 'YYYY-MM-DD HH:MM', UTC."""
    value = number(cell)

    if value is None:
        return ""

    t = datetime.fromtimestamp(value, tz=timezone.utc)

    return (
        f"{t:%Y-%m-%d}"
        if t.hour == t.minute == t.second == 0
        else f"{t:%Y-%m-%d %H:%M}"
    )


def parse_date(text: str) -> int | None:
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M"):
        try:
            t = datetime.strptime(text.strip(), fmt).replace(tzinfo=timezone.utc)
            return int(t.timestamp())
        except ValueError:
            continue

    return None


def to_cell(field: Field, value, old_cell: str = "") -> str:
    """Widget value -> cell text. Invalid input is returned as typed (check() reports it)."""
    if field.kind == "flag":
        return "1" if value else "0"

    if field.kind == "choice":
        return "" if value is None else str(value)

    if field.numeric:
        if value is None or (isinstance(value, str) and not value.strip()):
            return ""

        try:
            return format_number(float(value), field.decimals)
        except ValueError:
            return str(value)

    if field.kind == "date":
        text = (value or "").strip()

        if not text:
            return "NaN"

        # unchanged text keeps the original seconds (e.g. 1745782169 shown as HH:MM)
        if text == date_text(old_cell):
            return old_cell

        ts = parse_date(text)

        return str(ts) if ts is not None else text

    if field.kind == "emails":
        parts = [p for p in re.split(r"[;,\s]+", str(value or "")) if p]
        return ";".join(parts)

    return str(value or "").strip()


def check(field: Field, cell: str) -> str | None:
    """Error message for a cell value, or None."""
    if FORBIDDEN.search(cell):
        return "no commas, quotes or line breaks (the files are split on commas)"

    if is_empty(cell):
        return "required" if field.required else None

    if field.numeric:
        value = number(cell)

        if value is None:
            return "not a number"

        if field.kind == "int" and not value.is_integer():
            return "must be a whole number"

        if field.minimum is not None and value < field.minimum:
            return f"must be at least {format_number(field.minimum, 3)}"

        if field.maximum is not None and value > field.maximum:
            return f"must be at most {format_number(field.maximum, 3)}"

    if field.kind == "date" and number(cell) is None:
        return "use YYYY-MM-DD or YYYY-MM-DD HH:MM (UTC)"

    if field.kind == "emails":
        bad = [e for e in cell.split(";") if not EMAIL.match(e)]

        if bad:
            return f"not an email address: {', '.join(bad)}"

    if field.kind == "choice" and cell not in dict(field.choices):
        return f"one of {', '.join(dict(field.choices))}"

    return None


def same(field: Field | None, a: str, b: str) -> bool:
    """Two cells hold the same value (15 == 15.0; empty == NaN)."""
    if is_empty(a) and is_empty(b):
        return True

    if field is not None and (field.numeric or field.kind in ("flag", "date")):
        na, nb = number(a), number(b)

        if na is not None and nb is not None:
            return na == nb

    return a == b
