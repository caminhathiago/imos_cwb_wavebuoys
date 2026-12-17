"""AusWaves Admin -- local GUI for buoys_metadata.csv, qc_config.csv and the website
buoys_<region>.csv.

Opens in the browser on this computer only (http://127.0.0.1:8080). Changes are kept in
AusWaves Admin until "Review & save": then they are checked, shown old -> new, and
written (each file backed up first; every changed cell logged in
admin_history/changelog.csv).

  buoys_metadata.csv   AUSWAVES_METADATA_S3 (path under the S3 prefix; S3 + local copy),
                       else the local AUSWAVES_METADATA_FILE / METADATA_PATH file
                       (--metadata: a local file, e.g. a test copy)
  qc_config.csv        AUSWAVES_QC_CONFIG_S3 (path under the S3 prefix, S3 only), else the
                       local AUSWAVES_QC_CONFIG file (--qc-config: a local file)
  buoys_<region>.csv   S3 (AUSWAVES_AWS_S3_BUCKET / AUSWAVES_AWS_S3_PREFIX) + local copy,
                       like the publisher; --dry-run: local copy only
  regional_metadata    AUSWAVES_REGIONAL_METADATA_S3 (path under the S3 prefix), read only:
                       the operating institutions (one row per institution + region)

Map: one dot per site (blue = pipeline on, green = also sent to AODN, grey = pipeline off,
brown = website row only), the geofence circle (search_rad), and the last reported
position (red if outside the geofence, yellow if gap -- pipeline on and no report for
more than time_cutoff hours, the time-gap alert threshold; both drawn bigger). The
site list is grouped in collapsible groups, one per region (pipeline on), then Inactive
(pipeline off / website row only); gap sites get a yellow circle and sites outside the
geofence a red one. Click a dot to select a site; drag the pin to
move its deployment position. For moored buoys the website position follows it.

Sites can be added (pipeline off, not shown on the website until switched on) and removed
from either file; like every edit, nothing is written until "Review & save".

Operating institution (buoys_metadata operating_institution_id -> regional_metadata row)
and funding (national: AODN attributes from the IMOS row; co-invest: from the site's own
row): set per site, required for new sites; the site list can be filtered by operating
institution and grouped by region, operating institution, or funding (with the region
groups inside).

QC configs ("New QC config", or "Tweak thresholds" of a site): start from any config,
change thresholds, and pick the sites (any number, also none) that should use it; equal
values reuse an existing config, else a new config_id is created. A config is never
changed in place.

Settings: the repo .env (script), or auswaves-admin.env next to AusWavesAdmin.exe / in
%LOCALAPPDATA%\\AusWavesAdmin (the packaged .exe, built by build-auswaves-admin-exe.py;
an old editor.env is still read if there is no auswaves-admin.env; it opens
in its own window). AWS credentials: AWS_PROFILE if set, else the access key pair
AUSWAVES_AWS_S3_ACCESS_KEY_ID / AUSWAVES_AWS_S3_ACCESS_KEY_SECRET (choose_credentials).

Environment (PROD / TEST): chosen with the toggle in the header, never in a settings file
(AUSWAVES_ENV and AUSWAVES_AWS_S3_PREFIX of the settings are ignored). It always starts in
PROD (prefix auswaves/); TEST (auswaves_py_dev/) needs a password, and the header turns
orange. AUSWAVES_ADMIN_PREFIX_PROD / _TEST in the settings override the prefixes. The
password is stored only as a salted hash, AUSWAVES_ADMIN_TEST_PASSWORD_HASH (make one with
--hash-password): the script reads it from the repo .env; the .exe only from the copy
bundled by the build script, so a settings file cannot replace it. No hash: no TEST. The
password stops switching by mistake; it is not access control (that is IAM).

Usage:
  python scripts/tools/auswaves-admin.py
  python scripts/tools/auswaves-admin.py --dry-run --metadata C:/path/copy.csv
  python scripts/tools/auswaves-admin.py --native          # own window (pywebview)
  python scripts/tools/auswaves-admin.py --hash-password   # line for the repo .env
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import hmac
import html
import json
import secrets
import math
import multiprocessing
import os
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

if getattr(sys, "frozen", False):
    # the .exe reads its settings only from auswaves-admin.env: stop the wavebuoy_nrt modules'
    # load_dotenv() from picking up a .env in the folder or any parent folder (e.g. the
    # repo .env with the shared keys); must be set before those modules are imported
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"

from dotenv import dotenv_values
from nicegui import app, run, ui

from wavebuoy_nrt.core import paths, regions
from wavebuoy_nrt.core.metadata import (
    FUNDING_COLUMN,
    FUNDING_VALUES,
    NATIONAL_OI_ID,
    OI_ID_COLUMN,
    default_metadata_file,
)
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.admin import __version__, qcconfig
from wavebuoy_nrt.admin.fields import (
    FIELDS,
    ALERT_COLUMNS,
    ALERT_TOGGLES,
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
from wavebuoy_nrt.admin.session import (
    METADATA,
    OI_CHECKED,
    QC,
    REGIONAL,
    ROW,
    SITE_TYPES,
    EditSession,
    Site,
)
from wavebuoy_nrt.admin.csvtable import CsvTable
from wavebuoy_nrt.admin.stores import AusWavesFileStore, LocalFileStore, identity

APP_NAME = "AusWavesAdmin"
APP_TITLE = f"AusWaves Admin {__version__}"
SETTINGS_FILE = "auswaves-admin.env"
LEGACY_SETTINGS_FILE = "editor.env"  # name used up to v1.2.1, still read
LOG_FILE = "auswaves-admin.log"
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
    "battery": "#d32f2f",
    "humidity": "#0288d1",
    "alerts_off": "#616161",  # bell with a slash: send_alert_emails = 0
}
LAST_DOT_RADIUS = 3  # last reported position on the map
ALERT_DOT_RADIUS = 6  # ... when gap or outside the geofence (bigger, so it stands out)
SELECTED_ZOOM = 14
LEFT_WIDTH = {
    "px": 360
}  # site list panel width (dragged by the user; kept while running)
LEFT_LIMITS = (240, 720)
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
        help="local qc_config csv to edit (default: AUSWAVES_QC_CONFIG_S3 on S3, "
        "else AUSWAVES_QC_CONFIG, else "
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
    p.add_argument(
        "--hash-password",
        action="store_true",
        help=f"ask for the TEST password and print the {TEST_HASH_ENV} line for the "
        "repo .env, then exit",
    )

    return p.parse_args()


# set by setup()
ARGS = ROOT = STORAGE = SESSION = METADATA_PATH = None
METADATA_LABEL = ""
METADATA_S3_ENV = "AUSWAVES_METADATA_S3"
REGIONAL_S3_ENV = "AUSWAVES_REGIONAL_METADATA_S3"
KEY_ID_ENV = "AUSWAVES_AWS_S3_ACCESS_KEY_ID"
SECRET_ENV = "AUSWAVES_AWS_S3_ACCESS_KEY_SECRET"
WHERE = USER = USER_DETAIL = SETTINGS_PATH = ""
SETUP_ERROR = ""

# environments: chosen in the app (header toggle), never in a settings file
ENVIRONMENTS = {"prod": "auswaves/", "test": "auswaves_py_dev/"}
ENV_PREFIX_ENV = "AUSWAVES_ADMIN_PREFIX_{}"  # optional override, e.g. ..._PREFIX_TEST
TEST_HASH_ENV = "AUSWAVES_ADMIN_TEST_PASSWORD_HASH"
TEST_HASH_FILE = "admin-test-password.hash"  # bundled in the .exe by the build script
HASH_ITERATIONS = 200_000
ENV = "prod"  # the environment open now
TEST_HASH = ""  # empty: TEST is not offered
TEST_UNLOCKED = False  # password given once while the app runs


def hash_password(password: str, salt: str | None = None) -> str:
    """pbkdf2_sha256$<iterations>$<salt>$<hash> (salted: the hash does not reveal it)."""
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), HASH_ITERATIONS
    )

    return f"pbkdf2_sha256${HASH_ITERATIONS}${salt}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        method, iterations, salt, expected = stored.split("$")
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt), int(iterations)
        )
    except ValueError:
        return False

    return method == "pbkdf2_sha256" and hmac.compare_digest(digest.hex(), expected)


def print_password_hash() -> None:
    password = getpass.getpass("TEST password: ")

    if not password or password != getpass.getpass("again: "):
        print("empty, or the two did not match: nothing printed")
        return

    print(f"\nput this line in the repo .env (then rebuild the .exe):\n")
    print(f"{TEST_HASH_ENV}={hash_password(password)}")


def load_test_hash() -> str:
    """The .exe: only the hash bundled at build time (a settings file cannot replace it);
    the script: the repo .env."""
    if FROZEN:
        bundled = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / TEST_HASH_FILE
        return bundled.read_text(encoding="utf-8").strip() if bundled.exists() else ""

    return (os.getenv(TEST_HASH_ENV) or "").strip()


def env_prefix(env: str) -> str:
    prefix = os.getenv(ENV_PREFIX_ENV.format(env.upper())) or ENVIRONMENTS[env]
    return prefix.strip().strip("/") + "/"


def app_data_dir() -> Path:
    """%LOCALAPPDATA%\\AusWavesAdmin: settings, local copies, backups, log (the .exe)."""
    return Path(os.getenv("LOCALAPPDATA") or Path.home()) / APP_NAME


def find_settings(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)

    if FROZEN:
        candidates = [
            folder / name
            for name in (SETTINGS_FILE, LEGACY_SETTINGS_FILE)
            for folder in (Path(sys.executable).parent, app_data_dir())
        ]
    else:
        candidates = [Path(__file__).resolve().parents[2] / ".env"]

    return next((c for c in candidates if c.exists()), None)


def choose_credentials() -> str:
    """AWS_PROFILE first; if it is empty, the access key pair from the settings; neither:
    boto3's default chain. Returns where the credentials come from (shown in the header).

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

    global TEST_HASH
    TEST_HASH = load_test_hash()

    try:
        credentials = choose_credentials()
        open_environment("prod")  # always starts in production
        USER, USER_DETAIL = identity()
        USER_DETAIL = f"{USER_DETAIL} ({credentials})"
    except Exception as e:
        SETUP_ERROR = f"{explain_aws_error(e)} (settings: {settings})"


def open_environment(env: str) -> None:
    """Storage and editing session for ``env`` (prod / test): the S3 prefix (and with it
    the local copies' folder) is set here, whatever the settings say. Nothing changes
    unless all files load: on an error the previous environment stays open."""
    global ENV, ROOT, STORAGE, SESSION, METADATA_PATH, METADATA_LABEL, WHERE

    prefix = env_prefix(env)

    if env != "prod" and prefix == env_prefix("prod"):
        raise EnvironmentError(f"{env.upper()} prefix {prefix} is the production prefix")

    previous = os.environ.get(paths.PREFIX_ENV)
    os.environ[paths.PREFIX_ENV] = prefix

    try:
        root = paths.get_local_root(ARGS.local_base)

        if ARGS.dry_run:
            storage = AusWavesStorage(s3=None, local_root=root)
            where = f"local only ({root})"
        else:
            from wavebuoy_nrt.aws.s3 import AusWavesS3

            storage = AusWavesStorage(s3=AusWavesS3(), local_root=root)
            where = f"S3 {storage.s3.bucket}/{storage.prefix} + local {root}"

        # buoys_metadata: --metadata (local file) > AUSWAVES_METADATA_S3 (key under the
        # prefix, S3 + local copy) > AUSWAVES_METADATA_FILE / METADATA_PATH (local file)
        s3_relpath = (os.getenv(METADATA_S3_ENV) or "").strip().strip("/")

        if ARGS.metadata or not s3_relpath:
            try:
                metadata_path = (
                    Path(ARGS.metadata) if ARGS.metadata else default_metadata_file()
                )
            except EnvironmentError:
                metadata_path = Path("AUSWAVES_METADATA_FILE not set in the settings")

            metadata_store = LocalFileStore(metadata_path, root)
        else:
            metadata_path = PurePosixPath(s3_relpath)
            metadata_store = AusWavesFileStore(storage, s3_relpath)

        # qc_config: --qc-config (local file) > AUSWAVES_QC_CONFIG_S3 (key under the
        # prefix, S3 only) > AUSWAVES_QC_CONFIG > METADATA_PATH/qc_config.csv
        from wavebuoy_nrt.qc import qc as qc_module

        qc_s3_relpath = (os.getenv(qc_module.QC_CONFIG_S3_ENV) or "").strip().strip("/")

        if qc_s3_relpath and not ARGS.qc_config:
            qc_store = AusWavesFileStore(storage, qc_s3_relpath, history="qc_config")
        else:
            try:
                qc_path = (
                    Path(ARGS.qc_config)
                    if ARGS.qc_config
                    else qc_module.default_qc_config_file()
                )
                qc_store = LocalFileStore(qc_path, root, history="qc_config")
            except EnvironmentError:
                qc_store = None

        # regional_metadata (operating institutions, read only): AUSWAVES_REGIONAL_METADATA_S3
        # (key under the prefix, S3 only); not set: the operating institution is a number
        regional_relpath = (os.getenv(REGIONAL_S3_ENV) or "").strip().strip("/")
        regional_store = (
            AusWavesFileStore(storage, regional_relpath, history="regional_metadata")
            if regional_relpath
            else None
        )

        session = EditSession(
            metadata_store,
            storage,
            root,
            qc_store=qc_store,
            regional_store=regional_store,
        )
        session.load()
    except Exception:
        if previous is None:
            os.environ.pop(paths.PREFIX_ENV, None)
        else:
            os.environ[paths.PREFIX_ENV] = previous
        raise

    ENV, ROOT, STORAGE, SESSION, WHERE = env, root, storage, session, where
    METADATA_PATH, METADATA_LABEL = metadata_path, metadata_store.label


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
    """search_rad (m) when a geofence is defined: > 0 and a deployment position that
    is not 0, 0 (as the alerts task); None otherwise (e.g. drifters)."""
    if not site.in_metadata:
        return None

    radius = number(SESSION.value(METADATA, site.name, "search_rad"))
    coords = SESSION.coordinates(site)

    if radius is None or not radius > 0 or coords in (None, (0, 0)):
        return None

    return radius


def email_off(site: Site, kind: str) -> str:
    """' (email off)' when the site's alert_<kind> column is 0 (blank = on)."""
    column = ALERT_TOGGLES[kind]

    if not (site.in_metadata and SESSION.metadata.table.has_column(column)):
        return ""

    cell = SESSION.value(METADATA, site.name, column)

    return " (email off)" if not is_empty(cell) and not flag(cell) else ""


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
        f"(time_cutoff {gap_cutoff_h(site):g} h)" + email_off(site, "time_gap")
    )


def report_distance_m(site: Site) -> float | None:
    """Metres from the deployment position to the last report (None: unknown)."""
    pos, coords = SESSION.positions.get(site.key), SESSION.coordinates(site)

    if pos is None or coords is None:
        return None

    return distance_m(coords, (pos.lat, pos.lon))


def _system(site: Site, flag_column: str) -> dict | None:
    """The site's auswaves-alerts status row if that alert flag is set (pipeline on)."""
    row = SESSION.system_status(site)

    if not row or not processing_on(site) or str(row.get(flag_column)) != "1":
        return None

    return row


def battery_low(site: Site) -> bool:
    return _system(site, "battery_alert") is not None


def humidity_high(site: Site) -> bool:
    return _system(site, "humidity_alert") is not None


def battery_text(site: Site) -> str:
    row = _system(site, "battery_alert") or {}
    return (
        f"Battery {row.get('battery_voltage')} V (alert at <= 3.8 V), "
        f"reported {row.get('system_reported_utc') or '?'} UTC"
        + email_off(site, "battery")
    )


def humidity_text(site: Site) -> str:
    row = _system(site, "humidity_alert") or {}
    return (
        f"Internal humidity {row.get('humidity')} % (alert at >= 70 %), "
        f"reported {row.get('system_reported_utc') or '?'} UTC"
        + email_off(site, "humidity")
    )


def alerts_off(site: Site) -> bool:
    """Buoy alert emails switched off for the site (send_alert_emails = 0)."""
    return site.in_metadata and not flag(
        SESSION.value(METADATA, site.name, "send_alert_emails")
    )


def is_outside(site: Site) -> bool:
    """Last report outside the geofence (search_rad); drifting sites are not judged."""
    radius, d = geofence(site), report_distance_m(site)

    if radius is None or d is None:
        return False

    return not (site.in_website and SESSION.is_drifting(site)) and d > radius


def outside_text(site: Site) -> str:
    return (
        f"outside geofence: last report {report_distance_m(site):,.0f} m from "
        f"deployment (search_rad {geofence(site):,.0f} m)" + email_off(site, "geofence")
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

    if battery_low(site):
        lines.append(
            f"<span style='color:{COLORS['battery']}'>{battery_text(site)}</span>"
        )

    if humidity_high(site):
        lines.append(
            f"<span style='color:{COLORS['humidity']}'>{humidity_text(site)}</span>"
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
        return True if fld.blank_on and is_empty(cell) else flag(cell)

    if fld.kind == "date":
        return date_text(cell)

    if fld.kind == "secret":
        return ""

    if fld.kind == "choice":
        return cell

    return "" if is_empty(cell) else cell


def oi_field() -> Field:
    """operating_institution_id widget: a select of the regional_metadata rows when the
    file is loaded, else the plain number field."""
    static = FIELDS["metadata"][OI_ID_COLUMN]
    choices = SESSION.oi_choices()

    if not choices:
        return static

    return Field(
        static.column, static.label, "choice", static.help, choices=tuple(choices.items())
    )


def sorted_sites() -> dict[str, Site]:
    """Sites by region (WA first, as in core/regions.py), then name."""
    sites = sorted(
        SESSION.sites(),
        key=lambda s: (REGION_ORDER.get(s.region, 99), s.name.lower()),
    )

    return {s.key: s for s in sites}


def processing_on(site: Site) -> bool:
    """enable_pipeline: the chains fetch / process / QC the site."""
    return site.in_metadata and flag(
        SESSION.value(METADATA, site.name, "enable_pipeline")
    )


def aodn_on(site: Site) -> bool:
    """Published to AODN: pipeline on and both process_aodn and send_aodn."""
    on = lambda c: flag(SESSION.value(METADATA, site.name, c))
    return processing_on(site) and on("process_aodn") and on("send_aodn")


def site_status_text(site: Site) -> tuple[str, str]:
    """Tooltips of the processing and AODN circles."""
    if not site.in_metadata:
        return ("Processing: off (website row only)", "AODN: off (website row only)")

    cell = lambda c: SESSION.value(METADATA, site.name, c) or "0"
    processing = (
        f"Processing: {'on' if processing_on(site) else 'off'} "
        f"(enable_pipeline={cell('enable_pipeline')})"
    )
    aodn = (
        f"AODN: {'published' if aodn_on(site) else 'not published'} "
        f"(enable_pipeline={cell('enable_pipeline')}, process_aodn="
        f"{cell('process_aodn')}, send_aodn={cell('send_aodn')})"
    )

    return processing, aodn


def status_dot(on: bool, tip: str):
    """Green filled = on, hollow grey = off."""
    return (
        ui.icon("circle" if on else "radio_button_unchecked", size="13px")
        .style(f"color: {COLORS['aodn'] if on else COLORS['off']}")
        .tooltip(tip)
    )


INACTIVE = "inactive"  # site list group: pipeline off, or website row only


def list_group(site: Site) -> str:
    """Site list group: the region folder for pipeline-on sites, else INACTIVE."""
    if site.in_metadata and flag(SESSION.value(METADATA, site.name, "enable_pipeline")):
        return site.region

    return INACTIVE


def group_order(key: str) -> tuple[int, int]:
    return (1, 0) if key == INACTIVE else (0, REGION_ORDER.get(key, 99))


def group_title(key: str) -> str:
    return "Inactive" if key == INACTIVE else REGION_LABELS.get(key, key)


NO_OI = "oi:none"  # site list group (by operating institution): not set / website only


def oi_group(site: Site) -> str:
    """Site list group by operating institution: 'oi:<id>', else NO_OI."""
    oi_id = SESSION.oi_of(site.name) if site.in_metadata else None
    return NO_OI if oi_id is None else f"oi:{oi_id}"


def oi_group_order(key: str) -> tuple[int, int]:
    return (1, 0) if key == NO_OI else (0, int(key.split(":")[1]))


FUNDING_GROUPS = (*FUNDING_VALUES, "none")  # site list groups (by funding), in order
FUNDING_TITLES = {
    **{v: v.capitalize() for v in FUNDING_VALUES},
    "none": "Funding not set",
}


def funding_group(site: Site) -> str:
    funding = SESSION.funding_of(site.name) if site.in_metadata else ""
    return funding if funding in FUNDING_VALUES else "none"


def oi_group_title(key: str) -> str:
    if key == NO_OI:
        return "No operating institution"

    return SESSION.oi_label(int(key.split(":")[1]))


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


class AdminPage:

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
        self.group_open: dict[str, bool] = {}  # site list group -> expanded
        self.oi_filter = "all"  # operating institution filter: all | none | <id>
        self.group_by = "region"  # site list groups: region | oi | funding
        self.oi_hint: ui.label | None = None
        self.env_toggle: ui.toggle | None = None  # header PROD / TEST (if TEST offered)

    # ------------------------------------------------------------- filters
    def visible(self, site: Site) -> bool:
        if self.region != "all" and site.region != self.region:
            return False

        if not site.in_metadata and not self.show_web_only:
            return False

        if self.oi_filter != "all":
            oi_id = SESSION.oi_of(site.name) if site.in_metadata else None

            if (str(oi_id) if oi_id is not None else "none") != self.oi_filter:
                return False

        return not self.search or self.search.lower() in site.name.lower()

    def on_left_resize(self, width) -> None:
        """Site list panel dragged: remember the width; the map fills the rest."""
        if width:
            LEFT_WIDTH["px"] = width

        self.map.run_map_method("invalidateSize")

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
        self.group_open[list_group(site)] = True  # e.g. picked on the map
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

        if fld.column in OI_CHECKED and self.oi_hint is not None:
            self.show_oi_hint(site)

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
            tuple(alerts_off(s) for s in self.sites.values()),  # send_alert_emails
            tuple(oi_group(s) for s in self.sites.values()),  # operating institution
            tuple(funding_group(s) for s in self.sites.values()),  # funding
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
                options[cell] = "(not set)" if is_empty(cell) else f"{cell} (unknown)"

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
        """Collapsible groups: one per region (pipeline on), then Inactive (pipeline
        off / website row only); by institution: one per operating institution; by
        funding: national / co-invest / not set, each with its region groups.
        Searching opens every group with a match."""
        shown = [s for s in self.sites.values() if self.visible(s)]
        changed = {(c.file, c.site) for c in SESSION.changes()}
        ui.label(f"{len(shown)} site(s)").classes("text-caption text-grey-7 q-px-sm")

        if self.group_by == "oi":
            self.site_groups(shown, changed, oi_group, oi_group_order, oi_group_title)
            return

        if self.group_by != "funding":
            self.site_groups(shown, changed, list_group, group_order, group_title)
            return

        by_funding: dict[str, list[Site]] = {}

        for site in shown:
            by_funding.setdefault(funding_group(site), []).append(site)

        for key in sorted(by_funding, key=FUNDING_GROUPS.index):
            members = by_funding[key]

            with self.group_expansion(key, f"{FUNDING_TITLES[key]} ({len(members)})"):
                self.site_groups(
                    members,
                    changed,
                    list_group,
                    group_order,
                    group_title,
                    prefix=f"{key}/",
                )

    def group_expansion(self, key: str, title: str, default: bool = True):
        """A collapsible site list group, remembering whether it is open."""
        opened = bool(self.search) or self.group_open.get(key, default)

        return (
            ui.expansion(
                title,
                value=opened,
                on_value_change=lambda e, k=key: self.group_open.__setitem__(
                    k, e.value
                ),
            )
            .classes("w-full site-group")
            .props("dense header-class=text-weight-medium")
        )

    def site_groups(
        self, sites, changed, group_of, order, title_of, prefix: str = ""
    ) -> None:
        """One collapsible group per group_of(site) key (open state per prefix + key)."""
        groups: dict[str, list[Site]] = {}

        for site in sites:
            groups.setdefault(group_of(site), []).append(site)

        for key in sorted(groups, key=order):
            members = groups[key]

            if key == INACTIVE:
                members = sorted(members, key=lambda s: s.name.lower())

            with self.group_expansion(
                prefix + key,
                f"{title_of(key)} ({len(members)})",
                default=key != INACTIVE,
            ):
                with ui.list().props("dense separator").classes("w-full"):
                    for site in members:
                        self.site_item(
                            site,
                            changed,
                            show_region=group_of is oi_group or key == INACTIVE,
                        )

    def site_item(self, site: Site, changed: set, show_region: bool) -> None:
        tags = []

        if not site.in_metadata:
            tags.append("website only")
        elif not site.in_website:
            tags.append("not on website")

        if site.in_website and SESSION.is_drifting(site):
            tags.append("drifting")

        if (METADATA, site.name) in changed or (site.region, site.name) in changed:
            tags.append("changed")

        gap = is_gap(site)

        if gap:
            tags.append("gap")

        outside = is_outside(site)

        if outside:
            tags.append("outside geofence")

        battery = battery_low(site)

        if battery:
            tags.append("low battery")

        humidity = humidity_high(site)

        if humidity:
            tags.append("humidity")

        if show_region:
            tags.insert(0, REGION_LABELS.get(site.region, site.region))

        selected = self.selected is not None and self.selected.key == site.key

        with ui.item(on_click=lambda s=site: self.select(s)).classes(
            "site-item" + (" selected" if selected else "")
        ):
            with ui.item_section().props("avatar").classes("min-w-0"):
                ui.icon("circle", size="14px").style(f"color: {site_color(site)}")

            with ui.item_section():
                # name, then the warnings (left); processing / AODN circles (right)
                with ui.row().classes("items-center no-wrap gap-1"):
                    ui.label(site.name).classes("ellipsis")

                    if gap:
                        ui.icon("circle", size="13px").style(
                            f"color: {COLORS['gap']}"
                        ).classes("q-ml-xs").tooltip(gap_text(site))

                    if outside:
                        ui.icon("circle", size="13px").style(
                            f"color: {COLORS['outside']}"
                        ).tooltip(outside_text(site))

                    if battery:
                        ui.icon("battery_alert", size="15px").style(
                            f"color: {COLORS['battery']}"
                        ).tooltip(battery_text(site))

                    if humidity:
                        ui.icon("water_drop", size="15px").style(
                            f"color: {COLORS['humidity']}"
                        ).tooltip(humidity_text(site))

                    if alerts_off(site):
                        ui.icon("notifications_off", size="15px").style(
                            f"color: {COLORS['alerts_off']}"
                        ).tooltip("Buoy alert emails off (send_alert_emails = 0)")

                if tags:
                    ui.item_label(" | ".join(tags)).props("caption")

            with ui.item_section().props("side"):
                with ui.row().classes("no-wrap gap-1 items-center"):
                    processing_tip, aodn_tip = site_status_text(site)
                    status_dot(processing_on(site), processing_tip)
                    status_dot(aodn_on(site), aodn_tip)

    @ui.refreshable_method
    def panel(self) -> None:
        self.widgets = {}
        self.aodn_hint = None
        self.oi_hint = None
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
                self.institution_section(site)
                self.alerts_section(site)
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
            with ui.grid(columns=3).classes("w-full gap-x-2 gap-y-0"):
                for column in ("DeployLat", "DeployLon", "DeployDepth"):
                    self.widget(METADATA, site, by_column[column])

            for column in (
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

    def institution_section(self, site: Site) -> None:
        """funding + operating_institution_id (buoys_metadata), the regional_metadata row
        the AODN attributes come from, and what is wrong with the link."""
        with ui.expansion(
            "Operating institution", icon="account_balance", value=True
        ).classes("w-full").props("dense header-class=text-weight-medium"):
            if not SESSION.has_oi_columns():
                ui.label(
                    f"{METADATA_PATH.name} has no {OI_ID_COLUMN} / {FUNDING_COLUMN} column."
                ).classes("text-caption text-negative")
                return

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                self.widget(METADATA, site, FIELDS["metadata"][FUNDING_COLUMN])
                self.widget(METADATA, site, oi_field())

            if SESSION.regional is None:
                doc = SESSION.docs.get(REGIONAL)
                why = doc.error if doc else f"{REGIONAL_S3_ENV} not set"
                ui.label(f"regional_metadata not loaded ({why}): id not checked").classes(
                    "text-caption text-negative"
                )

            self.oi_hint = ui.label().classes("text-caption")
            self.show_oi_hint(site)

    def show_oi_hint(self, site: Site) -> None:
        problem = SESSION.oi_problem(site.name)

        if problem:
            text, color = problem, "text-negative"
        else:
            source = SESSION.aodn_source(site.name)
            # Build AODN off: show what switching it on would need
            not_ready = SESSION.oi_problem(site.name, aodn=True)

            if source is None:
                text = "Not linked yet (needed before Build AODN netCDF)"
            elif not_ready:
                text = f"{not_ready} (needed before switching it on)"
            else:
                text = f"AODN attributes and file prefix from {SESSION.oi_label(source)}"

            color = "text-amber-9" if source is None or not_ready else "text-grey-8"

        self.oi_hint.set_text(text)
        self.oi_hint.classes(replace=f"text-caption {color}")

    def oi_inputs(self):
        """Funding + operating institution selects of the add dialogs (None when
        buoys_metadata has no such columns)."""
        if not SESSION.has_oi_columns():
            return None

        with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
            funding = ui.select(
                list(FUNDING_VALUES), label="Funding", value=None
            ).props("dense outlined")
            fld = oi_field()

            if fld.kind == "choice":
                oi = ui.select(
                    dict(fld.choices), label="Operating institution", value=None
                ).props("dense outlined")
            else:
                oi = ui.input("Operating institution id").props("dense outlined")

        return funding, oi

    @staticmethod
    def oi_cells(inputs) -> tuple[dict[str, str], list[str]]:
        """(cells, problems) of the oi_inputs widgets."""
        if inputs is None:
            return {}, []

        funding, oi = inputs
        cells = {
            FUNDING_COLUMN: funding.value or "",
            OI_ID_COLUMN: str(oi.value or "").strip(),
        }
        problems = [f"{c}: required" for c, v in cells.items() if not v]
        msg = check(FIELDS["metadata"][OI_ID_COLUMN], cells[OI_ID_COLUMN])

        if cells[OI_ID_COLUMN] and msg:
            problems.append(f"{OI_ID_COLUMN}: {msg}")

        return cells, problems

    def alerts_section(self, site: Site) -> None:
        """send_alert_emails (master), one switch per alert, geofence / gap thresholds
        and recipients -- all buoys_metadata columns."""
        by_column = {f.column: f for f in METADATA_FIELDS}
        table = SESSION.metadata.table
        missing = [c for c in ALERT_COLUMNS if not table.has_column(c)]

        with ui.expansion("Alerts settings", icon="notifications", value=True).classes(
            "w-full"
        ).props("dense header-class=text-weight-medium"):
            self.widget(METADATA, site, by_column["send_alert_emails"])

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                for column in ALERT_TOGGLES.values():
                    if column not in missing:
                        self.widget(METADATA, site, by_column[column])

            with ui.grid(columns=2).classes("w-full gap-x-2 gap-y-0"):
                for column in ("search_rad", "time_cutoff"):
                    self.widget(METADATA, site, by_column[column])

            self.widget(METADATA, site, by_column["alert_emails"])

            if geofence(site) is None:
                ui.label(
                    "No geofence (search_rad empty or no deployment position): "
                    "the out-of-radius alert is not checked."
                ).classes("text-caption text-grey-8")

            if missing:
                ui.label(
                    f"Not in {METADATA_PATH.name}: {', '.join(missing)} "
                    "(those alerts are on)."
                ).classes("text-caption text-grey-8")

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
        title = "QC settings"

        with ui.expansion(title, icon="rule", value=True).classes("w-full").props(
            "dense header-class=text-weight-medium"
        ):
            if SESSION.qc is None:
                why = doc.error if doc else "AUSWAVES_QC_CONFIG_S3 not set"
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
                on_click=lambda s=site, c=current: self.qc_dialog(c, [s.name]),
            ).props("flat dense color=primary").tooltip(
                "New config based on this one, for this site and any others"
            )

    def new_qc_config(self) -> None:
        """Header button: the dialog based on the selected site's config (else the
        first config), no site picked yet."""
        if SESSION.qc is None or not SESSION.qc_ids():
            ui.notify("QC config not loaded", type="warning")
            return

        site = self.selected
        current = (
            number(SESSION.value(METADATA, site.name, "qc_config_id"))
            if site is not None and site.in_metadata
            else None
        )
        ids = SESSION.qc_ids()
        base = int(current) if current is not None and int(current) in ids else ids[0]
        self.qc_dialog(base, [])

    def on_qc_select(self, site: Site, config_id) -> None:
        if self.quiet or config_id is None:
            return

        SESSION.set_qc_config(site.name, int(config_id))
        self.panel.refresh()
        self.update_bar()

    def qc_dialog(self, config_id: int, names: list[str]) -> None:
        """Thresholds of a config, editable, applied to any sites picked (also none):
        an equal existing config is reused, else a new config is created. A config is
        never changed in place."""
        import copy

        base = SESSION.qc_values(config_id)
        cells = copy.deepcopy(base)
        users = SESSION.sites_using(config_id)
        widgets: dict[tuple[str, str], ui.element] = {}
        all_sites = sorted(SESSION.metadata.table.keys(), key=str.lower)

        def targets() -> list[str]:
            return list(sites.value or [])

        def who(names_: list[str]) -> str:
            return ", ".join(names_) if len(names_) <= 3 else f"{len(names_)} sites"

        def changed(code: str, column: str) -> bool:
            fld = qcconfig.ALL_FIELDS[column]
            return qcconfig._norm(fld, cells[code].get(column, "")) != qcconfig._norm(
                fld, base[code].get(column, "")
            )

        def status_text() -> str:
            match = qcconfig.find_equal(SESSION.qc.table, cells)
            picked = targets()

            if match is not None:
                what = f"config {match} ({SESSION.qc_description(match)})"

                if not picked:
                    return (
                        f"These values equal {what}: pick the sites that should use it."
                    )

                if all(n in SESSION.sites_using(match) for n in picked):
                    return f"No change: {who(picked)} already use(s) {what}."

                return f"These values equal {what}: {who(picked)} will use it."

            next_id = max(SESSION.qc_ids()) + 1

            if not picked:
                return (
                    f"New config {next_id} will be created, used by no site yet (pick "
                    "sites here, or later in a site's QC config list)."
                )

            return (
                f"New config {next_id} will be created for {who(picked)}; sites not "
                "picked keep their config."
            )

        def refresh_status() -> None:
            status.set_text(status_text())
            text.set_visibility(qcconfig.find_equal(SESSION.qc.table, cells) is None)

        def on_cell(code: str, fld: Field, value) -> None:
            cells[code][fld.column] = to_cell(fld, value)
            w = widgets[(code, fld.column)]
            (
                w.classes(add="changed")
                if changed(code, fld.column)
                else w.classes(remove="changed")
            )
            refresh_status()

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

        def rebase(new_base) -> None:
            if new_base is None or int(new_base) == config_id:
                return

            dialog.close()
            self.qc_dialog(int(new_base), targets())

        parameters = [c for c in cells if c != qcconfig.WATCH_CIRCLE]
        columns = 1 + len(qcconfig.PARAMETER_FIELDS)

        with ui.dialog().props("maximized") as dialog, ui.card().classes("w-full"):
            ui.label("QC thresholds").classes("text-h6")

            with ui.row().classes("w-full items-start no-wrap gap-3"):
                ui.select(
                    {
                        cid: f"{cid} - {SESSION.qc_description(cid)}"
                        for cid in SESSION.qc_ids()
                    },
                    label="Based on config",
                    value=config_id,
                    on_change=lambda e: rebase(e.value),
                ).props("dense outlined").style("min-width: 340px").tooltip(
                    "Start from another config (values typed here are reset)"
                )
                sites = (
                    ui.select(
                        all_sites,
                        label="Use for sites",
                        value=[n for n in names if n in all_sites],
                        multiple=True,
                        with_input=True,
                        on_change=lambda e: refresh_status(),
                    )
                    .props("dense outlined use-chips clearable")
                    .classes("flex-grow")
                )
                sites.tooltip("Sites whose qc_config_id will point to the result")

            ui.label(
                "Blank = test off. Changed values are highlighted. Applying never changes "
                f"config {config_id} itself (used by {len(users)} site(s)): the values "
                "become a new config, or an existing config with exactly these values, "
                "for the sites picked. Nothing is written until Review & save."
            ).classes("text-caption text-grey-8")

            with ui.scroll_area().classes("w-full").style(
                "height: calc(100vh - 380px)"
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

            status = ui.label("").classes("text-body2 text-weight-medium")
            text = (
                ui.input(
                    "Description of the new config",
                    value=f"{names[0]}: " if len(names) == 1 else "",
                    validation=lambda v: (
                        None
                        if (v or "").strip() and not any(c in v for c in "\r\n")
                        else "required (one line)"
                    ),
                )
                .props("dense outlined")
                .classes("w-full")
            )
            refresh_status()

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

                picked = targets()
                match = qcconfig.find_equal(SESSION.qc.table, cells)

                if match is None:
                    description = (text.value or "").strip()

                    if not description or any(c in description for c in "\r\n"):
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

                    if not picked:
                        ui.notify(
                            f"These values are config {match}: pick sites or change "
                            "a value",
                            type="warning",
                        )
                        return

                new_id, created = SESSION.apply_qc(picked, cells, description)
                dialog.close()
                self.panel.refresh()
                self.update_bar()
                ui.notify(
                    (f"New config {new_id}" if created else f"Config {new_id}")
                    + (f" for {who(picked)}" if picked else ", used by no site yet")
                    + " (not saved yet)"
                )

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Apply", icon="check", on_click=apply).props("color=primary")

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

            oi_inputs = self.oi_inputs()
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
                oi_cells, oi_problems = self.oi_cells(oi_inputs)
                problems += oi_problems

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
                        **oi_cells,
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

            oi_inputs = self.oi_inputs()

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
                oi_cells, oi_problems = self.oi_cells(oi_inputs)
                problems += oi_problems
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
                        **oi_cells,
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

    # ---------------------------------------------------------- environment
    def env_clicked(self, target: str) -> None:
        """Header toggle: put it back at once; it moves when the switch is done."""
        if target == ENV:
            return

        self.env_toggle.value = ENV  # calls env_clicked(ENV): nothing happens
        changes = SESSION.changes()

        if not changes:
            self.env_unlock(target)
            return

        with ui.dialog() as dialog, ui.card():
            ui.label(
                f"Switching to {target.upper()} discards {len(changes)} unsaved "
                "change(s). Continue?"
            )

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button(
                    f"Switch to {target.upper()}",
                    on_click=lambda: (dialog.close(), self.env_unlock(target)),
                ).props("color=negative")

        dialog.open()

    def env_unlock(self, target: str) -> None:
        """TEST needs the password once per run of the app; PROD never does."""
        if target == "prod" or TEST_UNLOCKED:
            ui.timer(0, lambda: self.env_switch(target), once=True)
            return

        with ui.dialog() as dialog, ui.card().classes("w-[380px]"):
            ui.label("TEST environment").classes("text-h6")
            ui.label(f"Edits go to S3 {env_prefix(target)}.").classes("text-body2")
            password = ui.input("Password", password=True).props("autofocus").classes(
                "w-full"
            )
            wrong = ui.label("Wrong password").classes("text-negative text-caption")
            wrong.set_visibility(False)

            async def submit() -> None:
                global TEST_UNLOCKED

                if not check_password(password.value or "", TEST_HASH):
                    wrong.set_visibility(True)
                    password.set_value("")
                    return

                TEST_UNLOCKED = True
                dialog.close()
                await self.env_switch(target)

            password.on("keydown.enter", submit)

            with ui.row().classes("w-full justify-end"):
                ui.button("Cancel", on_click=dialog.close).props("flat")
                ui.button("Open TEST", on_click=submit).props("color=deep-orange-9")

        dialog.open()

    async def env_switch(self, target: str) -> None:
        note = ui.notification(
            f"Opening {target.upper()} ...", spinner=True, timeout=None
        )

        try:
            await run.io_bound(open_environment, target)
        except Exception as e:
            note.dismiss()
            ui.notify(
                f"Could not open {target.upper()}: {explain_aws_error(e)} "
                f"(still in {ENV.upper()})",
                type="negative",
                multi_line=True,
                timeout=0,
                close_button=True,
            )
            return

        set_window_title()
        ui.navigate.reload()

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

        header_color = "bg-deep-orange-9" if ENV == "test" else "bg-blue-grey-9"

        with ui.header().classes(f"items-center q-py-xs {header_color}"):
            ui.label("AusWaves Admin").classes("text-h6")
            ui.label(f"v{__version__}").classes("text-caption text-grey-5")

            if TEST_HASH:
                self.env_toggle = (
                    ui.toggle(
                        {"prod": "PROD", "test": "TEST"},
                        value=ENV,
                        on_change=lambda e: self.env_clicked(e.value),
                    )
                    .props("dense no-caps toggle-color=white toggle-text-color=black")
                    .tooltip(f"Environment: S3 {STORAGE.prefix}")
                )
            else:
                ui.badge(ENV.upper(), color="white", text_color="black").tooltip(
                    f"Environment: S3 {STORAGE.prefix}"
                )
            ui.button(
                "Add site", icon="add_location", on_click=self.add_site_dialog
            ).props("flat color=white dense")
            ui.button("New QC config", icon="rule", on_click=self.new_qc_config).props(
                "flat color=white dense"
            ).tooltip("A new QC config based on an existing one, for any sites")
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

        with ui.splitter(
            value=LEFT_WIDTH["px"],
            limits=LEFT_LIMITS,
            on_change=lambda e: self.on_left_resize(e.value),
        ).props("unit=px").classes("w-full").style(
            "height: calc(100vh - 56px)"
        ) as split:
            with split.before, ui.column().classes(
                "w-full h-full no-wrap gap-1 q-pa-sm"
            ):
                ui.select(
                    {"all": "All regions", **REGION_LABELS},
                    value="all",
                    on_change=lambda e: self.set_filter(region=e.value),
                ).props("dense outlined").classes("w-full")
                with ui.row().classes("w-full no-wrap gap-1"):
                    ui.select(
                        {
                            "all": "All operating institutions",
                            # no site uses the IMOS row (national sites keep their own)
                            **{
                                k: v
                                for k, v in SESSION.oi_choices().items()
                                if k != str(NATIONAL_OI_ID)
                            },
                            "none": "(not set)",
                        },
                        value="all",
                        on_change=lambda e: self.set_filter(oi_filter=e.value),
                    ).props("dense outlined options-dense").classes("flex-grow").tooltip(
                        "Operating institution (buoys_metadata operating_institution_id)"
                    )
                    ui.select(
                        {
                            "region": "By region",
                            "oi": "By institution",
                            "funding": "By funding",
                        },
                        value="region",
                        on_change=lambda e: self.set_filter(group_by=e.value),
                    ).props("dense outlined").style("min-width: 130px").tooltip(
                        "Site list groups"
                    )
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
                    with ui.row().classes("items-center gap-1"):
                        status_dot(True, "on")
                        status_dot(False, "off")
                        ui.label("right: processing, AODN (green = on)")

                    with ui.row().classes("items-center gap-1"):
                        ui.icon("battery_alert", size="13px").style(
                            f"color: {COLORS['battery']}"
                        )
                        ui.label("battery <= 3.8 V")
                        ui.icon("water_drop", size="13px").style(
                            f"color: {COLORS['humidity']}"
                        ).classes("q-ml-sm")
                        ui.label("internal humidity >= 70 %")

                    with ui.row().classes("items-center gap-1"):
                        ui.icon("notifications_off", size="13px").style(
                            f"color: {COLORS['alerts_off']}"
                        )
                        ui.label("buoy alert emails off")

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

            with split.after, ui.row().classes("w-full h-full no-wrap gap-0"):
                with ui.column().classes("h-full flex-grow gap-0"):
                    self.map = ui.leaflet(center=(-28.0, 134.0), zoom=4).classes(
                        "w-full h-full"
                    )

                with ui.scroll_area().classes("h-full").style(
                    "width: 440px; min-width: 440px; border-left: 1px solid #ddd"
                ):
                    self.panel()

        ui.on("site_click", self.on_site_click)
        ui.on("pin_moved", self.on_pin_moved)
        self.update_bar()


SETTINGS_TEMPLATE = f"""# AusWaves Admin -- settings
# Save as {SETTINGS_FILE} next to the .exe, or in %LOCALAPPDATA%\\{APP_NAME}\\{SETTINGS_FILE}
AUSWAVES_AWS_S3_BUCKET=uwawavebuoys
AUSWAVES_AWS_S3_REGION=ap-southeast-2
# the environment (production / test) is chosen in AusWaves Admin, not here
# buoys_metadata on S3: the file's path under the environment's prefix
AUSWAVES_METADATA_S3=buoys_metadata_dev.csv
# QC thresholds on S3: the file's path under the environment's prefix
AUSWAVES_QC_CONFIG_S3=qc_config_dev.csv
# operating institutions (read only) on S3: the file's path under the environment's prefix
AUSWAVES_REGIONAL_METADATA_S3=regional_metadata.csv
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
        ui.label("AusWaves Admin could not start").classes("text-h6 text-negative")
        ui.label(SETUP_ERROR).classes("text-body1")

        if SETUP_ERROR.startswith("Settings file not found"):
            ui.label(
                f"Create {SETTINGS_FILE} with the content below (set AWS_PROFILE, or "
                "the access key pair), then start AusWaves Admin again."
            ).classes("text-body2 q-mt-md")
            ui.code(SETTINGS_TEMPLATE, language="ini").classes("w-full")
        else:
            ui.label("Fix this, then start AusWaves Admin again.").classes(
                "text-body2 q-mt-md"
            )

        ui.label(f"Version {__version__}").classes("text-caption text-grey-7 q-mt-md")


def window_title() -> str:
    return f"{APP_TITLE} [TEST]" if ENV == "test" else APP_TITLE


def set_window_title() -> None:
    """The own-window (native) title; the browser tab follows ui.page_title."""
    try:
        if app.native.main_window is not None:
            app.native.main_window.set_title(window_title())
    except Exception:
        pass  # browser mode, or the window is not there (yet)


@ui.page("/")
async def index():
    ui.page_title(window_title())

    if SETUP_ERROR:
        setup_error_page()
        return

    page = AdminPage()
    page.build()
    await ui.context.client.connected()
    await page.map.initialized()
    page.draw_sites()


def main() -> None:
    if FROZEN and sys.stdout is None:
        # windowed .exe: no console -- keep the output in a log file
        app_data_dir().mkdir(parents=True, exist_ok=True)
        log = open(app_data_dir() / LOG_FILE, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log

    if "--hash-password" in sys.argv[1:]:
        print_password_hash()
        return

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
