"""Buoy metadata editor -- local GUI for buoys_metadata.csv and the website buoys_<region>.csv.

Opens in the browser on this computer only (http://127.0.0.1:8080). Changes are kept in
the editor until "Review & save": then they are checked, shown old -> new, and written
(each file backed up first; every changed cell logged in editor_history/changelog.csv).

  buoys_metadata.csv   AUSWAVES_METADATA_S3 (path under the S3 prefix; S3 + local copy),
                       else the local AUSWAVES_METADATA_FILE / METADATA_PATH file
                       (--metadata: a local file, e.g. a test copy)
  buoys_<region>.csv   S3 (AUSWAVES_AWS_S3_BUCKET / AUSWAVES_AWS_S3_PREFIX) + local copy,
                       like the publisher; --dry-run: local copy only

Map: one dot per site (blue = pipeline on, green = also sent to AODN, grey = pipeline off,
brown = website row only), the geofence circle (search_rad), and the last reported
position (red if outside the geofence, yellow if gap -- pipeline on and no report for
more than time_cutoff hours, the time-gap alert threshold; both drawn bigger). In the
site list, gap sites get a yellow circle and sites outside the geofence a red one.
Click a dot to select a site; drag the pin to
move its deployment position. For moored buoys the website position follows it.

Sites can be added (pipeline off, not shown on the website until switched on) and removed
from either file; like every edit, nothing is written until "Review & save".

Settings: the repo .env (script), or editor.env next to AusWavesAdmin.exe / in
%LOCALAPPDATA%\\AusWavesAdmin (the packaged .exe, built by build-editor-exe.py; it opens
in its own window). AWS credentials: AWS_PROFILE if set, else the access key pair
AUSWAVES_AWS_S3_ACCESS_KEY_ID / AUSWAVES_AWS_S3_ACCESS_KEY_SECRET (choose_credentials).

Usage:
  python scripts/tools/buoys-metadata-editor.py
  python scripts/tools/buoys-metadata-editor.py --dry-run --metadata C:/path/copy.csv
  python scripts/tools/buoys-metadata-editor.py --native          # own window (pywebview)
"""

from __future__ import annotations

import argparse
import html
import json
import math
import multiprocessing
import os
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

if getattr(sys, "frozen", False):
    # the .exe reads its settings only from editor.env: stop the wavebuoy_nrt modules'
    # load_dotenv() from picking up a .env in the folder or any parent folder (e.g. the
    # repo .env with the shared keys); must be set before those modules are imported
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from dotenv import dotenv_values
from nicegui import ui

from wavebuoy_nrt.core import paths, regions
from wavebuoy_nrt.core.metadata import default_metadata_file
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.editor import __version__, qcconfig
from wavebuoy_nrt.editor.fields import (
    FIELDS,
    METADATA_FIELDS,
    METADATA_READONLY,
    WEBSITE_FIELDS,
    WEBSITE_POSITION,
    WEBSITE_READONLY,
    Field,
    check,
    date_text,
    flag,
    format_number,
    is_empty,
    number,
    to_cell,
)
from wavebuoy_nrt.editor.session import (
    METADATA,
    QC,
    ROW,
    SITE_TYPES,
    EditSession,
    Site,
)
from wavebuoy_nrt.editor.csvtable import CsvTable
from wavebuoy_nrt.editor.stores import AusWavesFileStore, LocalFileStore, identity

APP_NAME = "AusWavesAdmin"
APP_TITLE = f"AusWaves Admin {__version__}"
SETTINGS_FILE = "editor.env"
FROZEN = getattr(sys, "frozen", False)  # running as the packaged .exe

COLORS = {
    "aodn": "#2e7d32",
    "on": "#1565c0",
    "off": "#9e9e9e",
    "web": "#8d6e63",
    "last": "#424242",
    "outside": "#d32f2f",
    "gap": "#fbc02d",
    "gap_edge": "#f57f17",
}
LAST_DOT_RADIUS = 3  # last reported position on the map
ALERT_DOT_RADIUS = 6  # ... when gap or outside the geofence (bigger, so it stands out)
SELECTED_ZOOM = 14
REGION_LABELS = {r.folder: r.key.upper() for r in regions.REGIONS.values()}
REGION_ORDER = {folder: i for i, folder in enumerate(REGION_LABELS)}
REGIONS_BY_KEY = regions.REGIONS

CSS = """
.changed .q-field__control { background: #fff3cd; }
.changed.q-toggle { background: #fff3cd; border-radius: 4px; }
.site-item.selected { background: #e3f2fd; }
.nicegui-content { padding: 0; }
"""


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--settings",
        default=None,
        help=f"settings file (default: the repo .env; the .exe: {SETTINGS_FILE} next "
        f"to it or in %%LOCALAPPDATA%%\\{APP_NAME})",
    )
    p.add_argument("--metadata", default=None, help="buoys_metadata.csv to edit")
    p.add_argument(
        "--qc-config",
        default=None,
        help="qc_config csv to edit (default: AUSWAVES_QC_CONFIG, else "
        "METADATA_PATH/qc_config.csv)",
    )
    p.add_argument("--local-base", default=None, help="override AUSWAVES_LOCAL_BASE")
    p.add_argument(
        "--dry-run", action="store_true", help="website files: local copy only, no S3"
    )
    p.add_argument("--port", type=int, default=8080, help="browser mode only")
    p.add_argument(
        "--native", action="store_true", help="own window (default for the .exe)"
    )
    p.add_argument(
        "--browser", action="store_true", help="browser tab (default for the script)"
    )
    p.add_argument(
        "--no-browser", action="store_true", help="do not open a browser tab"
    )

    return p.parse_args()


# set by setup()
ARGS = ROOT = STORAGE = SESSION = METADATA_PATH = None
METADATA_LABEL = ""
METADATA_S3_ENV = "AUSWAVES_METADATA_S3"
KEY_ID_ENV = "AUSWAVES_AWS_S3_ACCESS_KEY_ID"
SECRET_ENV = "AUSWAVES_AWS_S3_ACCESS_KEY_SECRET"
WHERE = USER = USER_DETAIL = SETTINGS_PATH = ""
SETUP_ERROR = ""


def app_data_dir() -> Path:
    """%LOCALAPPDATA%\\AusWavesAdmin: settings, local copies, backups, log (the .exe)."""
    return Path(os.getenv("LOCALAPPDATA") or Path.home()) / APP_NAME


def find_settings(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)

    if FROZEN:
        candidates = [
            Path(sys.executable).parent / SETTINGS_FILE,
            app_data_dir() / SETTINGS_FILE,
        ]
    else:
        candidates = [Path(__file__).resolve().parents[2] / ".env"]

    return next((c for c in candidates if c.exists()), None)


def choose_credentials() -> str:
    """AWS_PROFILE first; if it is empty, the access key pair from the settings; neither:
    boto3's default chain. Returns where the credentials come from (shown in the editor).

    AusWavesS3 and identity() pass the key pair explicitly, which would win over a profile,
    so the pair is dropped from this process's environment when a profile is given.
    """
    profile = (os.getenv("AWS_PROFILE") or "").strip()

    if profile:
        os.environ.pop(KEY_ID_ENV, None)
        os.environ.pop(SECRET_ENV, None)
        return f"AWS profile {profile}"

    key_id, secret = os.getenv(KEY_ID_ENV), os.getenv(SECRET_ENV)

    if key_id and secret:
        return f"access key in {Path(SETTINGS_PATH).name}"

    if key_id or secret:
        missing = SECRET_ENV if key_id else KEY_ID_ENV
        raise ValueError(
            f"{missing} is empty in {Path(SETTINGS_PATH).name}: set both "
            f"{KEY_ID_ENV} and {SECRET_ENV} (or AWS_PROFILE)."
        )

    return "default AWS credentials of this computer"


def setup() -> None:
    """Settings, storage and the editing session (in the main process only)."""
    global ARGS, ROOT, STORAGE, SESSION, METADATA_PATH, METADATA_LABEL
    global WHERE, USER, USER_DETAIL, SETTINGS_PATH, SETUP_ERROR

    ARGS = parse_args()
    settings = find_settings(ARGS.settings)

    if settings is None or not settings.exists():
        where = ARGS.settings or (
            f"{Path(sys.executable).parent / SETTINGS_FILE} or "
            f"{app_data_dir() / SETTINGS_FILE}"
            if FROZEN
            else ".env in the repository"
        )
        SETUP_ERROR = f"Settings file not found: {where}"
        return

    SETTINGS_PATH = str(settings)
    # explicit read (works with PYTHON_DOTENV_DISABLED); variables already set win, empty
    # values are skipped (e.g. AWS_PROFILE= -> the default AWS profile)
    for key, value in dotenv_values(settings).items():
        if value and key not in os.environ:
            os.environ[key] = value

    if FROZEN and not os.getenv(paths.LOCAL_BASE_ENV):
        os.environ[paths.LOCAL_BASE_ENV] = str(app_data_dir())

    try:
        credentials = choose_credentials()
        ROOT = paths.get_local_root(ARGS.local_base)

        if ARGS.dry_run:
            STORAGE = AusWavesStorage(s3=None, local_root=ROOT)
            WHERE = f"local only ({ROOT})"
        else:
            from wavebuoy_nrt.aws.s3 import AusWavesS3

            STORAGE = AusWavesStorage(s3=AusWavesS3(), local_root=ROOT)
            WHERE = f"S3 {STORAGE.s3.bucket}/{STORAGE.prefix} + local {ROOT}"

        # buoys_metadata: --metadata (local file) > AUSWAVES_METADATA_S3 (key under the
        # prefix, S3 + local copy) > AUSWAVES_METADATA_FILE / METADATA_PATH (local file)
        s3_relpath = (os.getenv(METADATA_S3_ENV) or "").strip().strip("/")

        if ARGS.metadata or not s3_relpath:
            try:
                METADATA_PATH = (
                    Path(ARGS.metadata) if ARGS.metadata else default_metadata_file()
                )
            except EnvironmentError:
                METADATA_PATH = Path("AUSWAVES_METADATA_FILE not set in the settings")

            metadata_store = LocalFileStore(METADATA_PATH, ROOT)
        else:
            METADATA_PATH = PurePosixPath(s3_relpath)
            metadata_store = AusWavesFileStore(STORAGE, s3_relpath)

        METADATA_LABEL = metadata_store.label

        # qc_config: --qc-config > AUSWAVES_QC_CONFIG > METADATA_PATH/qc_config.csv
        from wavebuoy_nrt.qc import qc as qc_module

        try:
            qc_path = (
                Path(ARGS.qc_config)
                if ARGS.qc_config
                else qc_module.default_qc_config_file()
            )
            qc_store = LocalFileStore(qc_path, ROOT, history="qc_config")
        except EnvironmentError:
            qc_store = None

        SESSION = EditSession(metadata_store, STORAGE, ROOT, qc_store=qc_store)
        SESSION.load()
        USER, USER_DETAIL = identity()
        USER_DETAIL = f"{USER_DETAIL} ({credentials})"
    except Exception as e:
        SETUP_ERROR = f"{explain_aws_error(e)} (settings: {settings})"


def explain_aws_error(e: Exception) -> str:
    """Plain-words message for the AWS errors people hit when setting up."""
    name = type(e).__name__

    if name == "ProfileNotFound":
        profile = os.environ.pop("AWS_PROFILE", "") or "?"

        try:
            import boto3

            found = ", ".join(boto3.Session().available_profiles) or "none"
        except Exception:
            found = "?"

        return (
            f"The AWS profile '{profile}' (AWS_PROFILE in {SETTINGS_FILE}) is not set up "
            f"on this computer (profiles found: {found}). Either fix the profile name, or "
            f"leave AWS_PROFILE empty and put the access key of your AWS user in "
            f"{SETTINGS_FILE} ({KEY_ID_ENV} and {SECRET_ENV})."
        )

    if name in ("NoCredentialsError", "PartialCredentialsError"):
        return (
            f"No AWS credentials found. Set AWS_PROFILE in {SETTINGS_FILE}, or put the "
            f"access key of your AWS user there: {KEY_ID_ENV} and {SECRET_ENV}."
        )

    return f"{name}: {e}"


def explain_load_error(err: str) -> str:
    if "AccessDenied" in err or "403" in err:
        return (
            f"{err} -- the AWS user ({USER}) has no access to this file: it needs the "
            "AusWaves admin policy (IAM group auswaves-admin)."
        )

    if "ProfileNotFound" in err or "NoCredentials" in err:
        return (
            f"{err} -- check AWS_PROFILE, or {KEY_ID_ENV} / {SECRET_ENV}, "
            f"in {SETTINGS_FILE}."
        )

    return err


# =============================================================================
# helpers
# =============================================================================


def site_color(site: Site) -> str:
    if not site.in_metadata:
        return COLORS["web"]

    on = lambda c: flag(SESSION.value(METADATA, site.name, c))

    if not on("enable_pipeline"):
        return COLORS["off"]

    return COLORS["aodn"] if on("process_aodn") and on("send_aodn") else COLORS["on"]


def geofence(site: Site) -> float | None:
    if not site.in_metadata:
        return None

    return number(SESSION.value(METADATA, site.name, "search_rad"))


def report_age_h(site: Site) -> float | None:
    """Hours since the last reported position (None: no report)."""
    pos = SESSION.positions.get(site.key)

    if pos is None:
        return None

    return (datetime.now(timezone.utc).timestamp() - pos.time) / 3600


def gap_cutoff_h(site: Site) -> float | None:
    """time_cutoff (h) of a site with the pipeline on (the time-gap alert threshold);
    None: gap not judged (pipeline off, website row only, or no time_cutoff)."""
    if not site.in_metadata or not flag(
        SESSION.value(METADATA, site.name, "enable_pipeline")
    ):
        return None

    return number(SESSION.value(METADATA, site.name, "time_cutoff"))


def is_gap(site: Site) -> bool:
    """Pipeline on and the last report is older than time_cutoff (sites never reported
    are not judged)."""
    age, cutoff = report_age_h(site), gap_cutoff_h(site)

    return age is not None and cutoff is not None and age > cutoff


def gap_text(site: Site) -> str:
    return (
        f"gap: last report {report_age_h(site):,.1f} h ago "
        f"(time_cutoff {gap_cutoff_h(site):g} h)"
    )


def report_distance_m(site: Site) -> float | None:
    """Metres from the deployment position to the last report (None: unknown)."""
    pos, coords = SESSION.positions.get(site.key), SESSION.coordinates(site)

    if pos is None or coords is None:
        return None

    return distance_m(coords, (pos.lat, pos.lon))


def is_outside(site: Site) -> bool:
    """Last report outside the geofence (search_rad); drifting sites are not judged."""
    radius, d = geofence(site), report_distance_m(site)

    if radius is None or d is None:
        return False

    return not (site.in_website and SESSION.is_drifting(site)) and d > radius


def outside_text(site: Site) -> str:
    return (
        f"outside geofence: last report {report_distance_m(site):,.0f} m from "
        f"deployment (search_rad {geofence(site):,.0f} m)"
    )


def hover_html(site: Site) -> str:
    """Map hover balloon: site, buoy id, region, last report (+ gap / geofence warnings)."""
    pos = SESSION.positions.get(site.key)
    buoy = SESSION.value(METADATA, site.name, "serial") if site.in_metadata else ""
    last = "-"

    if pos is not None:
        last = f"{utc_text(pos.time)} ({report_age_h(site):,.1f} h ago)"

    lines = [
        f"<b>{html.escape(site.name)}</b>",
        f"Buoy ID: {html.escape(buoy or '-')}",
        f"Region: {html.escape(REGION_LABELS.get(site.region, site.region))}",
        f"Last report: {last}",
    ]

    if is_gap(site):
        lines.append(
            f"<span style='color:{COLORS['gap_edge']}'>{gap_text(site)}</span>"
        )

    if is_outside(site):
        lines.append(
            f"<span style='color:{COLORS['outside']}'>{outside_text(site)}</span>"
        )

    return "<br>".join(lines)


def distance_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )

    return 2 * 6371000 * math.asin(math.sqrt(h))


def utc_text(posix: float | None) -> str:
    if posix is None:
        return "-"

    return f"{datetime.fromtimestamp(posix, tz=timezone.utc):%Y-%m-%d %H:%M} UTC"


def display(fld: Field, cell: str):
    """Cell text -> what its widget shows."""
    if fld.kind == "flag":
        return flag(cell)

    if fld.kind == "date":
        return date_text(cell)

    if fld.kind == "secret":
        return ""

    if fld.kind == "choice":
        return cell

    return "" if is_empty(cell) else cell


def sorted_sites() -> dict[str, Site]:
    """Sites by region (WA first, as in core/regions.py), then name."""
    sites = sorted(
        SESSION.sites(),
        key=lambda s: (REGION_ORDER.get(s.region, 99), s.name.lower()),
    )

    return {s.key: s for s in sites}


def review_rows(changes) -> list[dict]:
    """One table row per change; the rows of a QC config added or removed are shown as
    one line per config."""
    out = []
    configs: dict[tuple[str, int], dict] = {}

    for c in changes:
        if c.file == QC and c.column == ROW:
            doc = SESSION.docs[QC]
            table = doc.table if c.new == "added" else doc.original
            cid = int(number(table.get(c.site, "config_id")) or 0)
            key = (c.new, cid)

            if key not in configs:
                configs[key] = {
                    "file": Path(doc.store.label).name,
                    "site": f"config {cid}",
                    "column": "(config)",
                    "old": "",
                    "new": f"{c.new}: {table.get(c.site, 'description')}",
                    "note": "",
                    "rows": 0,
                }
                out.append(configs[key])

            configs[key]["rows"] += 1

            if c.error:
                configs[key]["note"] = c.error

            continue

        out.append(
            {
                "file": (
                    "buoys_metadata"
                    if c.file == METADATA
                    else (
                        Path(SESSION.docs[c.file].store.label).name
                        if c.file == QC
                        else regions.get(c.file).website_filename
                    )
                ),
                "site": c.site,
                "column": c.column,
                "old": c.old,
                "new": c.new,
                "note": c.error or ("follows deployment position" if c.auto else ""),
            }
        )

    for row in configs.values():
        row["new"] += f" ({row.pop('rows')} rows)"

    return out


def event_value(e):
    """emitEvent(name, x) arrives as x or [x] depending on the NiceGUI version."""
    args = e.args
    return args[0] if isinstance(args, list) and len(args) == 1 else args


# =============================================================================
# page
# =============================================================================


class EditorPage:

    def __init__(self):
        self.sites = sorted_sites()
        self.selected: Site | None = None
        self.region = "all"
        self.search = ""
        self.show_web_only = False
        self.layers: dict[str, dict] = {}  # site key -> {"dot", "circle", "last"}
        self.pin = None
        # (file, site, column) -> (widget, field)
        self.widgets: dict[tuple[str, str, str], tuple[ui.element, Field]] = {}
        self.aodn_hint: ui.label | None = None
        self.quiet = False  # True while the code (not the user) sets a widget
        self.list_state = None  # what the site list shows (refreshed when it changes)

    # ------------------------------------------------------------- filters
    def visible(self, site: Site) -> bool:
        if self.region != "all" and site.region != self.region:
            return False

        if not site.in_metadata and not self.show_web_only:
            return False

        return not self.search or self.search.lower() in site.name.lower()

    def set_filter(self, **kw) -> None:
        for k, v in kw.items():
            setattr(self, k, v)

        self.site_list.refresh()
        self.draw_sites()

    # ----------------------------------------------------------------- map
    def draw_sites(self) -> None:
        for layer_set in self.layers.values():
            for layer in layer_set.values():
                if layer is not None:
                    self.map.remove_layer(layer)

        self.layers.clear()

        for site in self.sites.values():
            if self.visible(site):
                self.draw_site(site)

    def draw_site(self, site: Site) -> None:
        coords = SESSION.coordinates(site)

        if coords is None:
            return

        color = site_color(site)
        radius = geofence(site)
        circle = None

        if radius:
            circle = self.map.generic_layer(
                name="circle",
                args=[
                    list(coords),
                    {
                        "radius": radius,
                        "color": color,
                        "weight": 1,
                        "fillOpacity": 0.08,
                        "interactive": False,
                    },
                ],
            )

        dot = self.map.generic_layer(
            name="circleMarker", args=[list(coords), self.dot_style(site)]
        )
        dot.run_method("bindTooltip", hover_html(site))
        dot.run_method(
            ":on", "'click'", f"() => emitEvent('site_click', {json.dumps(site.key)})"
        )
        last = self.draw_last_position(site, coords, radius)
        self.layers[site.key] = {"circle": circle, "dot": dot, "last": last}

    def dot_style(self, site: Site) -> dict:
        selected = self.selected is not None and self.selected.key == site.key

        return {
            "radius": 8 if selected else 6,
            "color": "#000000" if selected else "#ffffff",
            "weight": 3 if selected else 1,
            "fillColor": site_color(site),
            "fillOpacity": 0.95,
        }

    def draw_last_position(self, site: Site, coords, radius):
        pos = SESSION.positions.get(site.key)
        gap = is_gap(site)

        # drifting website sites: the dot already is the last position; shown only if gap
        if pos is None or (site.in_website and SESSION.is_drifting(site) and not gap):
            return None

        outside = is_outside(site)
        # yellow = gap, red = outside the geofence (yellow with a red rim: both);
        # either one -> bigger dot
        fill = (
            COLORS["gap"] if gap else (COLORS["outside"] if outside else COLORS["last"])
        )
        edge = (
            COLORS["outside"]
            if outside
            else (COLORS["gap_edge"] if gap else COLORS["last"])
        )
        layer = self.map.generic_layer(
            name="circleMarker",
            args=[
                [pos.lat, pos.lon],
                {
                    "radius": ALERT_DOT_RADIUS if gap or outside else LAST_DOT_RADIUS,
                    "color": edge,
                    "fillColor": fill,
                    "weight": 2 if gap and outside else 1,
                    "fillOpacity": 1,
                },
            ],
        )
        layer.run_method("bindTooltip", hover_html(site))

        return layer

    def redraw_site(self, site: Site) -> None:
        """Move / restyle one site's layers after an edit (no full redraw)."""
        layer_set = self.layers.pop(site.key, None)

        for layer in (layer_set or {}).values():
            if layer is not None:
                self.map.remove_layer(layer)

        if self.visible(site) or (self.selected and self.selected.key == site.key):
            self.draw_site(site)

    def place_pin(self) -> None:
        if self.pin is not None:
            self.map.remove_layer(self.pin)
            self.pin = None

        site = self.selected

        if site is None or not self.pin_movable(site):
            return

        coords = SESSION.coordinates(site)

        if coords is None:
            return

        self.pin = self.map.marker(
            latlng=coords,
            options={"draggable": True, "title": f"drag to move {site.name}"},
        )
        self.pin.run_method(
            ":on",
            "'dragend'",
            "(e) => emitEvent('pin_moved', {lat: e.target.getLatLng().lat, "
            "lng: e.target.getLatLng().lng})",
        )

    @staticmethod
    def pin_movable(site: Site) -> bool:
        return site.in_metadata or not SESSION.is_drifting(site)

    def on_pin_moved(self, e) -> None:
        site = self.selected

        if site is None:
            return

        v = event_value(e)
        lat, lon = round(float(v["lat"]), 6), round(float(v["lng"]), 6)

        if site.in_metadata:
            cells = [(METADATA, "DeployLat", lat), (METADATA, "DeployLon", lon)]
        else:
            cells = [(site.region, "Latitude", lat), (site.region, "Longitude", lon)]

        for file, column, value in cells:
            kind = "metadata" if file == METADATA else "website"
            fld = FIELDS[kind][column]
            SESSION.set(file, site.name, column, to_cell(fld, value))
            self.show_value(file, site.name, column)

            if file == METADATA and column in WEBSITE_POSITION:
                self.show_value(site.region, site.name, WEBSITE_POSITION[column])

        self.after_change(site, coords_changed=True)

    # ------------------------------------------------------------ selection
    def select(self, site: Site, fly: bool = True) -> None:
        previous, self.selected = self.selected, site

        if previous is not None and previous.key in self.layers:
            self.redraw_site(previous)

        self.redraw_site(site)
        self.place_pin()
        self.site_list.refresh()
        self.panel.refresh()
        coords = SESSION.coordinates(site)

        if fly and coords is not None:
            self.map.run_map_method(
                "flyTo", list(coords), max(self.map.zoom or 0, SELECTED_ZOOM)
            )

    def on_site_click(self, e) -> None:
        site = self.sites.get(event_value(e))

        if site is not None:
            self.select(site, fly=False)

    # -------------------------------------------------------------- editing
    def on_edit(self, file: str, site: Site, fld: Field, value) -> None:
        if self.quiet:
            return

        old = SESSION.original(file, site.name, fld.column)

        if fld.kind == "secret":
            cell = value.strip() if value and value.strip() else old
        else:
            cell = to_cell(fld, value, old)

        SESSION.set(file, site.name, fld.column, cell)
        self.mark(file, site.name, fld.column)

        if file == METADATA and fld.column in WEBSITE_POSITION:
            self.show_value(site.region, site.name, WEBSITE_POSITION[fld.column])

        coords_changed = fld.column in (
            "DeployLat",
            "DeployLon",
            "Latitude",
            "Longitude",
            "search_rad",
        )
        restyle = fld.column in ("enable_pipeline", "process_aodn", "send_aodn")
        self.after_change(site, coords_changed=coords_changed, restyle=restyle)

    def after_change(self, site: Site, coords_changed=False, restyle=False) -> None:
        if coords_changed or restyle:
            self.redraw_site(site)

        if coords_changed and self.pin is not None:
            coords = SESSION.coordinates(site)

            if coords is not None:
                self.pin.move(*coords)

        if self.aodn_hint is not None and site.in_metadata:
            self.aodn_hint.set_text(self.aodn_text(site))

        self.update_bar()

    def mark(self, file: str, name: str, column: str) -> None:
        w, _ = self.widgets.get((file, name, column), (None, None))

        if w is None:
            return

        if SESSION.is_changed(file, name, column):
            w.classes(add="changed")
        else:
            w.classes(remove="changed")

    def show_value(self, file: str, name: str, column: str) -> None:
        """Refresh a widget whose cell was changed by the code (pin drag, position rule)."""
        w, fld = self.widgets.get((file, name, column), (None, None))

        if w is not None:
            self.quiet = True

            try:
                w.set_value(display(fld, SESSION.value(file, name, column)))
            finally:
                self.quiet = False

        self.mark(file, name, column)

    def update_bar(self) -> None:
        changes = SESSION.changes()
        bad = sum(1 for c in changes if c.error)
        text = f"{len(changes)} unsaved change(s)" if changes else "no unsaved changes"
        self.count_label.set_text(text + (f", {bad} invalid" if bad else ""))
        self.count_label.classes(replace="text-amber-3" if changes else "text-grey-4")
        self.save_button.set_enabled(bool(changes))
        self.discard_button.set_enabled(bool(changes))

        # the list shows "changed" tags and colours: refresh it only when those change
        state = (
            frozenset((c.file, c.site) for c in changes),
            tuple(site_color(s) for s in self.sites.values() if s.in_metadata),
            tuple(is_gap(s) for s in self.sites.values()),  # e.g. time_cutoff edited
            tuple(is_outside(s) for s in self.sites.values()),  # e.g. search_rad edited
        )

        if state != self.list_state:
            self.list_state = state
            self.site_list.refresh()

    # -------------------------------------------------------------- widgets
    def widget(self, file: str, site: Site, fld: Field, readonly: bool = False):
        cell = SESSION.value(file, site.name, fld.column)
        handler = lambda e, f=fld: self.on_edit(file, site, f, e.value)
        validate = lambda v, f=fld: (
            check(f, to_cell(f, v, SESSION.original(file, site.name, f.column)))
            if not readonly
            else None
        )

        if fld.kind == "flag":
            w = ui.switch(fld.label, value=display(fld, cell), on_change=handler)
        elif fld.kind == "choice":
            options = dict(fld.choices)

            if cell not in options:
                options[cell] = f"{cell} (unknown)"

            w = ui.select(options, label=fld.label, value=cell, on_change=handler)
        elif fld.kind == "secret":
            w = ui.input(
                fld.label,
                placeholder="hidden - type a new token to replace it",
                password=True,
                on_change=handler,
            )
        elif fld.kind == "date":
            w = ui.input(
                fld.label,
                value=display(fld, cell),
                placeholder="YYYY-MM-DD or YYYY-MM-DD HH:MM",
                on_change=handler,
                validation=validate,
            )
        else:
            w = ui.input(
                fld.label,
                value=display(fld, cell),
                on_change=handler,
                validation=validate,
            )

        if readonly:
            w.props("readonly")

        w.props("dense" + (" outlined" if fld.kind not in ("flag",) else ""))
        w.classes("w-full")
        w.tooltip(fld.help)
        self.widgets[(file, site.name, fld.column)] = (w, fld)
        self.mark(file, site.name, fld.column)

        return w

    def aodn_text(self, site: Site) -> str:
        on = lambda c: flag(SESSION.value(METADATA, site.name, c))
        build = on("enable_pipeline") and on("process_aodn")
        push = build and on("send_aodn")

        return (
            f"AODN: netCDF {'built' if build else 'not built'}, "
            f"{'sent to AODN' if push else 'not sent'}"
        )

    # ---------------------------------------------------------------- panes
    @ui.refreshable_method
    def site_list(self) -> None:
        shown = [s for s in self.sites.values() if self.visible(s)]
        changed = {(c.file, c.site) for c in SESSION.changes()}
        ui.label(f"{len(shown)} site(s)").classes("text-caption text-grey-7 q-px-sm")

        with ui.list().props("dense separator").classes("w-full"):
            for site in shown:
                tags = []

                if not site.in_metadata:
                    tags.append("website only")
                elif not site.in_website:
                    tags.append("not on website")

                if site.in_website and SESSION.is_drifting(site):
                    tags.append("drifting")

                if (METADATA, site.name) in changed or (
                    site.region,
                    site.name,
                ) in changed:
                    tags.append("changed")

                gap = is_gap(site)

                if gap:
                    tags.append("gap")

                outside = is_outside(site)

                if outside:
                    tags.append("outside geofence")

                selected = self.selected is not None and self.selected.key == site.key

                with ui.item(on_click=lambda s=site: self.select(s)).classes(
                    "site-item" + (" selected" if selected else "")
                ):
                    with ui.item_section().props("avatar").classes("min-w-0"):
                        ui.icon("circle", size="14px").style(
                            f"color: {site_color(site)}"
                        )

                    with ui.item_section():
                        ui.item_label(site.name)
                        ui.item_label(
                            " | ".join(
                                [REGION_LABELS.get(site.region, site.region)] + tags
                            )
                        ).props("caption")

                    if gap or outside:
                        with ui.item_section().props("side"):
                            with ui.row().classes("no-wrap gap-1"):
                                if gap:
                                    ui.icon("circle", size="14px").style(
                                        f"color: {COLORS['gap']}"
                                    ).tooltip(gap_text(site))

                                if outside:
                                    ui.icon("circle", size="14px").style(
                                        f"color: {COLORS['outside']}"
                                    ).tooltip(outside_text(site))

    @ui.refreshable_method
    def panel(self) -> None:
        self.widgets = {}
        self.aodn_hint = None
        site = self.selected

        if site is None:
            ui.label("Select a site in the list or on the map.").classes(
                "text-grey-7 q-pa-md"
            )
            return

        with ui.column().classes("w-full q-pa-sm gap-1"):
            ui.label(site.name).classes("text-h6")
            info = [REGION_LABELS.get(site.region, site.region)]

            if site.in_metadata:
                info += [
                    SESSION.value(METADATA, site.name, "type"),
                    SESSION.value(METADATA, site.name, "serial"),
                ]

            ui.label(" | ".join(info)).classes("text-caption text-grey-7")
            pos = SESSION.positions.get(site.key)
            coords = SESSION.coordinates(site)

            if pos is not None and coords is not None:
                d = distance_m(coords, (pos.lat, pos.lon))
                ui.label(
                    f"Last report {utc_text(pos.time)} ({pos.instrument}): "
                    f"{pos.lat:.5f}, {pos.lon:.5f}, {d:,.0f} m from deployment"
                ).classes("text-caption")

            if is_gap(site):
                ui.label(gap_text(site)).classes(
                    "text-caption text-weight-medium text-amber-9"
                )

            if is_outside(site):
                ui.label(outside_text(site)).classes(
                    "text-caption text-weight-medium text-red-8"
                )

            if site.in_metadata:
                self.metadata_section(site)
                self.qc_section(site)
            else:
                with ui.row().classes("items-center w-full"):
                    ui.label("Not in buoys_metadata (website row only).").classes(
                        "text-caption text-grey-7"
                    )
                    ui.button(
                        "Add to buoys_metadata",
                        icon="add",
                        on_click=lambda s=site: self.add_metadata_dialog(s),
                    ).props("flat dense color=primary")

            if site.in_website:
                self.website_section(site)
            else:
                web_file = regions.get(site.region).website_filename

                with ui.row().classes("items-center w-full"):
                    ui.label(f"No row for this site in {web_file}.").classes(
                        "text-caption text-grey-7"
                    )
                    ui.button(
                        "Add to website",
                        icon="add",
                        on_click=lambda s=site: self.add_website(s),
                    ).props("flat dense color=primary")

    def metadata_section(self, site: Site) -> None:
        with ui.expansion(
            f"Pipeline - {METADATA_PATH.name}", icon="settings", value=True
        ).classes("w-full").props("dense header-class=text-weight-medium"):
            by_column = {f.column: f for f in METADATA_FIELDS}

            for column in ("enable_pipeline", "process_aodn", "send_aodn"):
                self.widget(METADATA, site, by_column[column])

            self.aodn_hint = ui.label(self.aodn_text(site)).classes(
                "text-caption text-grey-8 q-mb-sm"
            )
            self.widget(METADATA, site, by_column["send_alert_emails"])

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                for column in (
                    "DeployLat",
                    "DeployLon",
                    "search_rad",
                    "DeployDepth",
                    "time_cutoff",
                ):
                    self.widget(METADATA, site, by_column[column])

            for column in (
                "alert_emails",
                "DeployLoc",
                "serial",
                "version",
                "datawell_name",
                "wmo_id",
                "wigos_id",
                "sofar_token",
            ):
                self.widget(METADATA, site, by_column[column])

            with ui.grid(columns=3).classes("w-full gap-x-2 gap-y-0"):
                for column in METADATA_READONLY:
                    ro = Field(column, column, "readonly")
                    self.widget(METADATA, site, ro, readonly=True)

            ui.button(
                f"Remove {site.name} from buoys_metadata",
                icon="delete",
                on_click=lambda s=site: self.confirm_remove(METADATA, s),
            ).props("flat dense color=negative")

    def website_section(self, site: Site) -> None:
        file = site.region
        drifting = SESSION.is_drifting(site)
        follows = site.in_metadata and not drifting

        with ui.expansion(
            f"Website - {regions.get(site.region).website_filename}",
            icon="public",
            value=True,
        ).classes("w-full").props("dense header-class=text-weight-medium"):
            by_column = {f.column: f for f in WEBSITE_FIELDS}

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                self.widget(file, site, by_column["enabled"])
                self.widget(file, site, by_column["order"])

            self.widget(file, site, by_column["download_enabled"])
            self.widget(file, site, by_column["download_requires_details"])
            self.widget(file, site, by_column["web_display_name"])

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                self.widget(file, site, by_column["start_date"])
                self.widget(file, site, by_column["end_date"])
                self.widget(
                    file, site, by_column["Latitude"], readonly=follows or drifting
                )
                self.widget(
                    file, site, by_column["Longitude"], readonly=follows or drifting
                )

            if follows:
                ui.label("Website position follows the deployment position.").classes(
                    "text-caption text-grey-7"
                )
            elif drifting:
                ui.label(
                    "Drifting: the website position is the live one (set by the publisher)."
                ).classes("text-caption text-grey-7")

            for column in ("description", "image", "download_text"):
                self.widget(file, site, by_column[column])

            with ui.grid(columns=3).classes("w-full gap-x-2 gap-y-0"):
                for column in WEBSITE_READONLY:
                    self.widget(
                        file, site, Field(column, column, "readonly"), readonly=True
                    )

            ui.button(
                f"Remove {site.name} from {regions.get(site.region).website_filename}",
                icon="delete",
                on_click=lambda s=site: self.confirm_remove(s.region, s),
            ).props("flat dense color=negative")

    # ------------------------------------------------------------- QC config
    def qc_section(self, site: Site) -> None:
        doc = SESSION.docs.get(QC)
        title = f"QC - {Path(doc.store.label).name}" if doc else "QC"

        with ui.expansion(title, icon="rule", value=True).classes("w-full").props(
            "dense header-class=text-weight-medium"
        ):
            if SESSION.qc is None:
                why = doc.error if doc else "AUSWAVES_QC_CONFIG not set"
                ui.label(f"QC config not loaded: {why}").classes(
                    "text-caption text-negative"
                )
                return

            cell = SESSION.value(METADATA, site.name, "qc_config_id")
            current = int(number(cell)) if number(cell) is not None else None
            options = {
                cid: f"{cid} - {SESSION.qc_description(cid)}"
                + (" (new, not saved)" if SESSION.qc_is_new(cid) else "")
                for cid in SESSION.qc_ids()
            }

            if current is not None and current not in options:
                options[current] = f"{current} (not in the QC config file)"

            w = (
                ui.select(
                    options,
                    label="QC config (qc_config_id)",
                    value=current,
                    on_change=lambda e, s=site: self.on_qc_select(s, e.value),
                )
                .props("dense outlined")
                .classes("w-full")
            )
            w.tooltip("qc_config_id: the thresholds used by auswaves-qc for this site")
            self.widgets[(METADATA, site.name, "qc_config_id")] = (
                w,
                FIELDS["metadata"]["qc_config_id"],
            )
            self.mark(METADATA, site.name, "qc_config_id")

            if current is None or current not in SESSION.qc_ids():
                return

            users = SESSION.sites_using(current)
            values = SESSION.qc_values(current)
            on = [
                code
                for code, row in values.items()
                if code != qcconfig.WATCH_CIRCLE and flag(row.get("enable_checks"))
            ]
            ui.label(
                f"Used by {len(users)} site(s). QC on: {', '.join(on) or 'none'}"
                + (
                    "; watch circle on"
                    if flag(values.get(qcconfig.WATCH_CIRCLE, {}).get("enable_checks"))
                    else ""
                )
            ).classes("text-caption text-grey-8")
            ui.button(
                f"Tweak thresholds for {site.name}",
                icon="tune",
                on_click=lambda s=site, c=current: self.qc_dialog(s, c),
            ).props("flat dense color=primary")

    def on_qc_select(self, site: Site, config_id) -> None:
        if self.quiet or config_id is None:
            return

        SESSION.set_qc_config(site.name, int(config_id))
        self.panel.refresh()
        self.update_bar()

    def qc_dialog(self, site: Site, config_id: int) -> None:
        """Thresholds of the site's config, editable; applying creates a new config
        (or reuses an equal one) for this site only."""
        import copy

        base = SESSION.qc_values(config_id)
        cells = copy.deepcopy(base)
        users = SESSION.sites_using(config_id)
        widgets: dict[tuple[str, str], ui.element] = {}

        def changed(code: str, column: str) -> bool:
            fld = qcconfig.ALL_FIELDS[column]
            return qcconfig._norm(fld, cells[code].get(column, "")) != qcconfig._norm(
                fld, base[code].get(column, "")
            )

        def status_text() -> str:
            match = qcconfig.find_equal(SESSION.qc.table, cells)

            if match == config_id:
                return f"No change: {site.name} keeps config {config_id}."

            if match is not None:
                return (
                    f"These values equal config {match} "
                    f"({SESSION.qc_description(match)}): {site.name} will use it."
                )

            next_id = max(SESSION.qc_ids()) + 1
            return (
                f"New config {next_id} will be created for {site.name}; the other "
                f"{len(users) - 1} site(s) on config {config_id} are not affected."
            )

        def on_cell(code: str, fld: Field, value) -> None:
            cells[code][fld.column] = to_cell(fld, value)
            w = widgets[(code, fld.column)]
            (
                w.classes(add="changed")
                if changed(code, fld.column)
                else w.classes(remove="changed")
            )
            status.set_text(status_text())
            text.set_visibility(qcconfig.find_equal(SESSION.qc.table, cells) is None)

        def cell_widget(code: str, fld: Field):
            cell_value = cells[code].get(fld.column, "")

            if fld.kind == "flag":
                w = ui.checkbox(
                    value=flag(cell_value),
                    on_change=lambda e, c=code, f=fld: on_cell(c, f, e.value),
                ).props("dense")
            else:
                w = (
                    ui.input(
                        value="" if is_empty(cell_value) else cell_value,
                        on_change=lambda e, c=code, f=fld: on_cell(c, f, e.value),
                        validation=lambda v, f=fld: check(f, to_cell(f, v)),
                    )
                    .props("dense outlined hide-bottom-space")
                    .style("width: 78px")
                )

            w.tooltip(f"{fld.column}: {fld.help}")
            widgets[(code, fld.column)] = w

        parameters = [c for c in cells if c != qcconfig.WATCH_CIRCLE]
        columns = 1 + len(qcconfig.PARAMETER_FIELDS)

        with ui.dialog().props("maximized") as dialog, ui.card().classes("w-full"):
            ui.label(
                f"QC thresholds for {site.name} - based on config {config_id}: "
                f"{SESSION.qc_description(config_id)}"
            ).classes("text-h6")
            ui.label(
                "Blank = test off. Changed values are highlighted. Applying never changes "
                f"config {config_id} itself (used by {len(users)} site(s)): the values "
                "become a new config for this site, or an existing config with exactly "
                "these values. Nothing is written until Review & save."
            ).classes("text-caption text-grey-8")

            with ui.scroll_area().classes("w-full").style(
                "height: calc(100vh - 330px)"
            ):
                with ui.element("div").style(
                    f"display: grid; grid-template-columns: 300px repeat({columns - 1}, "
                    "auto); gap: 2px 6px; align-items: center"
                ):
                    # group headers
                    ui.label("")
                    ui.label("").style("grid-column: span 1")

                    for g in qcconfig.PARAMETER_GROUPS:
                        ui.label(g.title).classes(
                            "text-weight-medium text-center"
                        ).style(
                            f"grid-column: span {len(g.fields)}; "
                            "border-bottom: 1px solid #bbb"
                        )

                    # column headers
                    ui.label("parameter").classes("text-caption text-weight-medium")

                    for f in qcconfig.PARAMETER_FIELDS:
                        ui.label(f.label).classes("text-caption text-center").tooltip(
                            f"{f.column}: {f.help}"
                        )

                    for code in parameters:
                        # e.g. "wave significant height (WSSH)"
                        name = cells[code].get("parameter_name", "").replace("_", " ")
                        ui.label(f"{name} ({code})" if name else code).classes(
                            "text-weight-medium"
                        ).style("line-height: 1.2")

                        for f in qcconfig.PARAMETER_FIELDS:
                            cell_widget(code, f)

            if qcconfig.WATCH_CIRCLE in cells:
                with ui.row().classes("items-center gap-3"):
                    ui.label("Watch circle (position QC)").classes("text-weight-medium")
                    cell_widget(qcconfig.WATCH_CIRCLE, qcconfig.ENABLE)
                    ui.label(qcconfig.ENABLE.label).classes("text-caption")

                    for f in qcconfig.WATCH_CIRCLE_FIELDS:
                        ui.label(f.label).classes("text-caption")
                        cell_widget(qcconfig.WATCH_CIRCLE, f)

            status = ui.label(status_text()).classes("text-body2 text-weight-medium")
            text = (
                ui.input(
                    "Description of the new config",
                    value=f"{site.name}: ",
                    validation=lambda v: (
                        None
                        if (v or "").strip() and not any(c in v for c in "\r\n")
                        else "required (one line)"
                    ),
                )
                .props("dense outlined")
                .classes("w-full")
            )
            text.set_visibility(False)

            def apply() -> None:
                bad = [
                    f"{code} {column}"
                    for (code, column), w in widgets.items()
                    if isinstance(w, ui.input)
                    and check(qcconfig.ALL_FIELDS[column], cells[code].get(column, ""))
                ]

                if bad:
                    ui.notify(f"Fix first: {', '.join(bad)}", type="warning")
                    return

                match = qcconfig.find_equal(SESSION.qc.table, cells)

                if match is None:
                    description = (text.value or "").strip()

                    if not description:
                        ui.notify("Describe the new config first", type="warning")
                        return

                    # the QC pipeline's own loader must accept it
                    trial = CsvTable(SESSION.qc.table.content(), qcconfig.KEY)
                    error = qcconfig.validate(
                        trial, qcconfig.add_config(trial, cells, description)
                    )

                    if error:
                        ui.notify(
                            f"The QC step would reject this config: {error}",
                            type="negative",
                            multi_line=True,
                        )
                        return
                else:
                    description = ""

                new_id, created = SESSION.apply_qc(site.name, cells, description)
                dialog.close()
                self.panel.refresh()
                self.update_bar()
                ui.notify(
                    f"{site.name} now uses "
                    + (f"new config {new_id}" if created else f"config {new_id}")
                    + " (not saved yet)"
                )

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button(f"Apply to {site.name}", icon="check", on_click=apply).props(
                    "color=primary"
                )

        dialog.open()

    # ------------------------------------------------------ add / remove sites
    def rows_changed(self, select_key: str | None = None) -> None:
        """After a row was added or removed: new site list, map and panel."""
        self.refresh_all()

        if select_key is not None and select_key in self.sites:
            self.select(self.sites[select_key])

    def add_site_dialog(self) -> None:
        """New site: buoys_metadata row (+ website row). Pipeline off, not on the website."""
        region_keys = {
            r.key: f"{r.key.upper()} ({r.folder})" for r in regions.REGIONS.values()
        }
        meta_field = FIELDS["metadata"]

        with ui.dialog() as dialog, ui.card().classes("w-[560px]"):
            ui.label("Add a site").classes("text-h6")
            ui.label(
                "The site is added with Run pipeline off and Website display 0 (not "
                "shown); switch them on when the buoy is ready. Nothing is written until "
                "Review & save."
            ).classes("text-caption text-grey-8")

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                region = ui.select(region_keys, label="Region", value="wa").props(
                    "dense outlined"
                )
                kind = ui.select(list(SITE_TYPES), label="Type", value="sofar").props(
                    "dense outlined"
                )

            name = (
                ui.input(
                    "Name (as in the data folders, no spaces)",
                    validation=lambda v: SESSION.name_problem(
                        (v or "").strip(), REGIONS_BY_KEY[region.value].folder, False
                    ),
                )
                .props("dense outlined")
                .classes("w-full")
            )

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                serial = ui.input(
                    "Serial",
                    validation=lambda v: None if (v or "").strip() else "required",
                ).props("dense outlined")
                version = ui.input("Version (e.g. V3)").props("dense outlined")
                lat = ui.input(
                    "Deployment latitude",
                    validation=lambda v: check(
                        meta_field["DeployLat"], (v or "").strip()
                    ),
                ).props("dense outlined")
                lon = ui.input(
                    "Deployment longitude",
                    validation=lambda v: check(
                        meta_field["DeployLon"], (v or "").strip()
                    ),
                ).props("dense outlined")
                depth = ui.input(
                    "Deployment depth (m, 0 = drifter)",
                    validation=lambda v: check(
                        meta_field["DeployDepth"], (v or "").strip()
                    ),
                ).props("dense outlined")
                radius = ui.input(
                    "Geofence radius (m)",
                    value="190",
                    validation=lambda v: check(
                        meta_field["search_rad"], (v or "").strip()
                    ),
                ).props("dense outlined")

            website = ui.checkbox("Also add a row to the website file", value=True)
            display_name = (
                ui.input("Website display name (default: the name)")
                .props("dense outlined")
                .classes("w-full")
            )
            display_name.bind_visibility_from(website, "value")

            def add() -> None:
                site_name = (name.value or "").strip()
                folder = REGIONS_BY_KEY[region.value].folder
                cells = {
                    "DeployLat": (lat.value or "").strip(),
                    "DeployLon": (lon.value or "").strip(),
                    "DeployDepth": (depth.value or "").strip(),
                    "search_rad": (radius.value or "").strip(),
                }
                problems = [SESSION.name_problem(site_name, folder, False)]
                problems.append(
                    None if (serial.value or "").strip() else "serial: required"
                )
                problems += [
                    f"{c}: {m}"
                    for c, v in cells.items()
                    if (m := check(meta_field[c], v))
                ]

                if website.value:
                    problems.append(SESSION.name_problem(site_name, folder, True))

                problems = [p for p in problems if p]

                if problems:
                    ui.notify("; ".join(problems), type="warning", multi_line=True)
                    return

                SESSION.add_metadata_row(
                    site_name,
                    {
                        "region": region.value,
                        "type": kind.value,
                        "serial": serial.value.strip(),
                        "version": (version.value or "").strip(),
                        **{c: to_cell(meta_field[c], v) for c, v in cells.items()},
                    },
                )

                if website.value:
                    self.new_website_row(
                        site_name,
                        folder,
                        (display_name.value or "").strip() or site_name,
                    )

                dialog.close()
                self.rows_changed(f"{folder}/{site_name}")
                ui.notify(f"{site_name} added (not saved yet)")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Add", icon="add", on_click=add).props("color=primary")

        dialog.open()

    def new_website_row(self, name: str, folder: str, display_name: str) -> None:
        """Website row for a buoys_metadata site: position from DeployLat / DeployLon,
        drifting when DeployDepth = 0."""
        lat = number(SESSION.value(METADATA, name, "DeployLat"))
        lon = number(SESSION.value(METADATA, name, "DeployLon"))
        depth = number(SESSION.value(METADATA, name, "DeployDepth"))
        SESSION.add_website_row(
            name,
            folder,
            {
                "web_display_name": display_name,
                "Latitude": "" if lat is None else format_number(lat, 4),
                "Longitude": "" if lon is None else format_number(lon, 4),
                "drifting": "1" if depth == 0 else "0",
            },
        )

    def add_website(self, site: Site) -> None:
        problem = SESSION.name_problem(site.name, site.region, True)

        if problem:
            ui.notify(problem, type="warning")
            return

        self.new_website_row(site.name, site.region, site.name)
        self.rows_changed(site.key)
        ui.notify(
            f"{site.name} added to {regions.get(site.region).website_filename} "
            "with Website display 0 (not saved yet)"
        )

    def add_metadata_dialog(self, site: Site) -> None:
        """buoys_metadata row for a website-only site (asks what the website file lacks)."""
        meta_field = FIELDS["metadata"]

        with ui.dialog() as dialog, ui.card().classes("w-[480px]"):
            ui.label(f"Add {site.name} to buoys_metadata").classes("text-h6")
            ui.label(
                "Position from the website row; Run pipeline off until switched on."
            ).classes("text-caption text-grey-8")

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                kind = ui.select(list(SITE_TYPES), label="Type", value="sofar").props(
                    "dense outlined"
                )
                serial = ui.input(
                    "Serial",
                    validation=lambda v: None if (v or "").strip() else "required",
                ).props("dense outlined")
                depth = ui.input(
                    "Deployment depth (m, 0 = drifter)",
                    validation=lambda v: check(
                        meta_field["DeployDepth"], (v or "").strip()
                    ),
                ).props("dense outlined")
                radius = ui.input("Geofence radius (m)", value="190").props(
                    "dense outlined"
                )

            def add() -> None:
                cells = {
                    "DeployDepth": (depth.value or "").strip(),
                    "search_rad": (radius.value or "").strip(),
                }
                problems = [SESSION.name_problem(site.name, site.region, False)]
                problems.append(
                    None if (serial.value or "").strip() else "serial: required"
                )
                problems += [
                    f"{c}: {m}"
                    for c, v in cells.items()
                    if (m := check(meta_field[c], v))
                ]
                problems = [p for p in problems if p]

                if problems:
                    ui.notify("; ".join(problems), type="warning", multi_line=True)
                    return

                SESSION.add_metadata_row(
                    site.name,
                    {
                        "region": regions.get(site.region).key,
                        "type": kind.value,
                        "serial": serial.value.strip(),
                        "DeployLat": SESSION.value(site.region, site.name, "Latitude"),
                        "DeployLon": SESSION.value(site.region, site.name, "Longitude"),
                        **{c: to_cell(meta_field[c], v) for c, v in cells.items()},
                    },
                )
                dialog.close()
                self.rows_changed(site.key)
                ui.notify(f"{site.name} added to buoys_metadata (not saved yet)")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Add", icon="add", on_click=add).props("color=primary")

        dialog.open()

    def confirm_remove(self, file: str, site: Site) -> None:
        website = file != METADATA
        target = (
            regions.get(site.region).website_filename if website else "buoys_metadata"
        )

        with ui.dialog() as dialog, ui.card().classes("w-[480px]"):
            ui.label(f"Remove {site.name} from {target}?").classes("text-h6")

            if website:
                ui.label(
                    "The buoy disappears from the website, history included. To keep "
                    "its history on the website, set Website display to 2 - historical "
                    "instead."
                ).classes("text-body2")
            else:
                ui.label(
                    "The pipelines stop processing this site and its settings are "
                    "removed. To pause it, switch Run pipeline off instead. Data already "
                    "archived is not touched."
                ).classes("text-body2")

            ui.label("Nothing is written until Review & save.").classes(
                "text-caption text-grey-7"
            )

            def remove() -> None:
                SESSION.remove_row(file, site.name)
                dialog.close()
                self.rows_changed(site.key)
                ui.notify(f"{site.name} removed from {target} (not saved yet)")

            def historical() -> None:
                SESSION.set(file, site.name, "enabled", "2")
                dialog.close()
                self.rows_changed(site.key)
                ui.notify(f"{site.name}: Website display set to 2 - historical")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")

                if website:
                    ui.button("Set to historical", on_click=historical).props(
                        "outline color=primary"
                    )

                ui.button("Remove", icon="delete", on_click=remove).props(
                    "color=negative"
                )

        dialog.open()

    # --------------------------------------------------------------- dialogs
    def review(self) -> None:
        changes = SESSION.changes()
        warnings = SESSION.warnings()

        with ui.dialog() as dialog, ui.card().classes("w-[960px] max-w-[95vw]"):
            ui.label("Review changes").classes("text-h6")
            rows = review_rows(changes)
            columns = [
                {"name": k, "label": k, "field": k, "align": "left"}
                for k in ("file", "site", "column", "old", "new", "note")
            ]
            ui.table(columns=columns, rows=rows).props("dense flat wrap-cells").classes(
                "w-full"
            )

            for w in warnings:
                ui.label(f"Note: {w}").classes("text-caption text-orange-9")

            ui.label(
                f"Saved as {USER}. Metadata: {METADATA_LABEL}. Website files: {WHERE}."
            ).classes("text-caption text-grey-7")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Save", on_click=lambda: (dialog.close(), self.save())).props(
                    "color=primary"
                ).set_enabled(not any(c.error for c in changes))

        dialog.open()

    def save(self) -> None:
        report = SESSION.save(USER)

        if report.refused:
            ui.notify(
                f"Not saved: {report.refused}",
                type="warning",
                multi_line=True,
                timeout=15000,
            )
            return

        for e in report.errors:
            ui.notify(e, type="negative", multi_line=True, timeout=0, close_button=True)

        if report.saved:
            ui.notify(
                "Saved: "
                + "; ".join(report.saved)
                + ". Files on S3 reach the pipelines and the website at the VM's next "
                "hourly run.",
                type="positive",
                multi_line=True,
                timeout=10000,
            )

        self.refresh_all()

    def discard(self) -> None:
        SESSION.discard()
        self.refresh_all()
        ui.notify("Changes discarded")

    def reload(self) -> None:
        def do_reload():
            SESSION.load()
            self.refresh_all()
            ui.notify("Files reloaded")

        if not SESSION.changes():
            do_reload()
            return

        with ui.dialog() as dialog, ui.card():
            ui.label("Reloading discards the unsaved changes. Continue?")

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button(
                    "Reload", on_click=lambda: (dialog.close(), do_reload())
                ).props("color=negative")

        dialog.open()

    def refresh_all(self) -> None:
        self.sites = sorted_sites()

        if self.selected is not None:
            self.selected = self.sites.get(self.selected.key)

        self.draw_sites()
        self.place_pin()
        self.site_list.refresh()
        self.panel.refresh()
        self.update_bar()

    # ---------------------------------------------------------------- build
    def build(self) -> None:
        ui.add_css(CSS)

        with ui.header().classes("items-center q-py-xs bg-blue-grey-9"):
            ui.label("AusWaves Admin").classes("text-h6")
            ui.label(f"v{__version__}").classes("text-caption text-grey-5")
            ui.button(
                "Add site", icon="add_location", on_click=self.add_site_dialog
            ).props("flat color=white dense")
            ui.space()
            self.count_label = ui.label().classes("text-grey-4")
            self.save_button = ui.button(
                "Review & save", icon="save", on_click=self.review
            ).props("color=amber-8 unelevated dense")
            self.discard_button = ui.button(
                "Discard", icon="undo", on_click=self.discard
            ).props("flat color=white dense")
            ui.button(icon="refresh", on_click=self.reload).props(
                "flat color=white dense"
            ).tooltip("Reload the files")
            ui.label(f"Signed in as {USER}").classes(
                "text-caption text-grey-4"
            ).tooltip(USER_DETAIL)

        for err in SESSION.load_errors():
            ui.label(f"Could not load {explain_load_error(err)}").classes(
                "text-negative q-px-md"
            )

        with ui.row().classes("w-full no-wrap gap-0").style(
            "height: calc(100vh - 56px)"
        ):
            with ui.column().classes("w-72 h-full gap-1 q-pa-sm").style(
                "border-right: 1px solid #ddd"
            ):
                ui.select(
                    {"all": "All regions", **REGION_LABELS},
                    value="all",
                    on_change=lambda e: self.set_filter(region=e.value),
                ).props("dense outlined").classes("w-full")
                ui.input(
                    placeholder="Search",
                    on_change=lambda e: self.set_filter(search=e.value or ""),
                ).props("dense outlined clearable").classes("w-full")
                ui.checkbox(
                    "Show website-only rows",
                    on_change=lambda e: self.set_filter(show_web_only=e.value),
                ).props("dense")

                with ui.scroll_area().classes("w-full flex-grow"):
                    self.site_list()

                with ui.column().classes("gap-0 text-caption"):
                    for color, text in (
                        (COLORS["on"], "pipeline on"),
                        (COLORS["aodn"], "pipeline on, sent to AODN"),
                        (COLORS["off"], "pipeline off"),
                        (COLORS["web"], "website row only"),
                        (COLORS["last"], "last report"),
                        (COLORS["outside"], "last report outside geofence"),
                        (COLORS["gap"], "gap: no report for > time_cutoff h"),
                    ):
                        with ui.row().classes("items-center gap-1"):
                            ui.icon("circle", size="10px").style(f"color: {color}")
                            ui.label(text)

            with ui.column().classes("h-full flex-grow gap-0"):
                self.map = ui.leaflet(center=(-28.0, 134.0), zoom=4).classes(
                    "w-full h-full"
                )

            with ui.scroll_area().classes("h-full").style(
                "width: 440px; border-left: 1px solid #ddd"
            ):
                self.panel()

        ui.on("site_click", self.on_site_click)
        ui.on("pin_moved", self.on_pin_moved)
        self.update_bar()


SETTINGS_TEMPLATE = f"""# AusWaves Admin -- settings
# Save as {SETTINGS_FILE} next to the .exe, or in %LOCALAPPDATA%\\{APP_NAME}\\{SETTINGS_FILE}
AUSWAVES_AWS_S3_BUCKET=uwawavebuoys
AUSWAVES_AWS_S3_REGION=ap-southeast-2
AUSWAVES_AWS_S3_PREFIX=auswaves_py_dev/
# buoys_metadata on S3: the file's path under the prefix above
AUSWAVES_METADATA_S3=buoys_metadata_dev.csv
# QC thresholds (IRDS: needs the UWA network or VPN)
AUSWAVES_QC_CONFIG=//drive.irds.uwa.edu.au/OGS-COD-001/CUTTLER_wawaves/Data/website/auswaves/qc_config_dev.csv
# AWS credentials of your own AWS user (IAM group auswaves-admin), one of:
#  1. AWS_PROFILE: a profile set up with 'aws configure --profile <name>' (AWS CLI);
#     used first when it is not empty
#  2. otherwise the access key pair below (from the AWS console; no AWS CLI needed)
# Keep this file to yourself: the key is your password to the bucket.
AWS_PROFILE=
AUSWAVES_AWS_S3_ACCESS_KEY_ID=
AUSWAVES_AWS_S3_ACCESS_KEY_SECRET=
"""


def setup_error_page() -> None:
    with ui.card().classes("q-ma-xl max-w-[800px]"):
        ui.label("The editor could not start").classes("text-h6 text-negative")
        ui.label(SETUP_ERROR).classes("text-body1")

        if SETUP_ERROR.startswith("Settings file not found"):
            ui.label(
                f"Create {SETTINGS_FILE} with the content below (set AWS_PROFILE, or "
                "the access key pair), then start the editor again."
            ).classes("text-body2 q-mt-md")
            ui.code(SETTINGS_TEMPLATE, language="ini").classes("w-full")
        else:
            ui.label("Fix this, then start the editor again.").classes(
                "text-body2 q-mt-md"
            )

        ui.label(f"Version {__version__}").classes("text-caption text-grey-7 q-mt-md")


@ui.page("/")
async def index():
    ui.page_title(APP_TITLE)

    if SETUP_ERROR:
        setup_error_page()
        return

    page = EditorPage()
    page.build()
    await ui.context.client.connected()
    await page.map.initialized()
    page.draw_sites()


def main() -> None:
    if FROZEN and sys.stdout is None:
        # windowed .exe: no console -- keep the output in a log file
        app_data_dir().mkdir(parents=True, exist_ok=True)
        log = open(app_data_dir() / "editor.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log

    setup()
    native = (FROZEN or ARGS.native) and not ARGS.browser

    ui.run(
        host="127.0.0.1",
        port=None if native else ARGS.port,
        title=APP_TITLE,
        reload=False,
        show=not ARGS.no_browser,
        native=native,
        window_size=(1500, 950) if native else None,
        show_welcome_message=not FROZEN,
    )


if __name__ == "__main__":
    multiprocessing.freeze_support()  # the .exe's window process
    main()
