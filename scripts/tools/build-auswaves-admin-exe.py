"""Build AusWaves Admin as a Windows program (AusWavesAdmin.exe).

Needs the tools requirements in the venv:  pip install -r requirements-tools.txt

  python scripts/tools/build-auswaves-admin-exe.py

Output (version from wavebuoy_nrt/admin/__init__.py, <stamp> = build time YYYYMMDD-HHMM):
  build/auswaves-admin/dist/AusWavesAdmin/       working folder, replaced at every build
  build/auswaves-admin/releases/AusWavesAdmin-<version>_<stamp>/
                                                 this build's program folder (exe + _internal/)
  build/auswaves-admin/releases/AusWavesAdmin-<version>_<stamp>.zip
                                                 the same folder zipped: give this to people
  build/auswaves-admin/releases/AusWavesAdmin-<version>_<stamp>-source.zip
                                                 the source it was built from + BUILD-INFO.txt
                                                 (git commit, branch, uncommitted changes)

Every build gets its own release folder and older ones are never touched, so a program
in use (e.g. the one pointed at production) is not replaced by a development build. The
Admin script is not in git (scripts/tools/ is ignored), so the source zip is the record
of what each exe contains.

The zip holds the program, auswaves-admin.env.example and READ-ME-FIRST.txt (no settings,
no keys: each person puts their own AWS profile or access key in auswaves-admin.env). A
new release folder has no auswaves-admin.env: copy in a production or a development one,
so a development build never points at production by accident. An auswaves-admin.env in
the working folder (dist/) is kept across builds but never put in a release.

Choices that avoid Windows trouble: a folder build (no unpacking to a temp folder at each
start: faster, and antivirus flags it less than a single-file exe), no UPX compression
(often flagged), and version information in the exe's file properties. The program is not
code-signed: on first start SmartScreen may warn, unless the zip is unblocked before
extracting (see READ-ME-FIRST.txt).

The repo .env is never bundled: AusWaves Admin reads settings only from
auswaves-admin.env (or an old editor.env).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import nicegui

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wavebuoy_nrt.admin import __version__  # noqa: E402

ENTRY = REPO / "scripts" / "tools" / "auswaves-admin.py"
OUT = REPO / "build" / "auswaves-admin"
DIST = OUT / "dist"
RELEASES = OUT / "releases"
NAME = "AusWavesAdmin"
APP_DIR = DIST / NAME
SETTINGS = "auswaves-admin.env"

# the TEST password hash (repo .env) is bundled in the exe: colleagues' copies offer TEST
# behind the password and a settings file cannot replace it. Not set: no TEST in the exe.
TEST_HASH_ENV = "AUSWAVES_ADMIN_TEST_PASSWORD_HASH"
TEST_HASH_FILE = "admin-test-password.hash"  # same names as in auswaves-admin.py

# what goes in the source zip (paths relative to the repo)
SOURCES = [
    "scripts/tools/auswaves-admin.py",
    "scripts/tools/build-auswaves-admin-exe.py",
    "wavebuoy_nrt/admin/*.py",
]

# imported somewhere in the repo but not used by AusWaves Admin: keep the program small
EXCLUDE = [
    "matplotlib",
    "scipy",
    "xarray",
    "netCDF4",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "tkinter",
    # optional extras of nicegui / pandas, not used here (~240 MB)
    "polars",
    "pyarrow",
    "plotly",
    "h5py",
    "winpty",
]

READ_ME = f"""AusWaves Admin {__version__}
====================

1. Before extracting: right-click the zip > Properties > tick "Unblock" > OK.
   (Windows then does not warn "Windows protected your PC" when the program starts.
   If it still does: "More info" > "Run anyway".)

2. Extract the zip somewhere in your user folder (e.g. Documents\\AusWavesAdmin).
   Keep the files together: AusWavesAdmin.exe needs the _internal folder next to it.

3. Copy {SETTINGS}.example to {SETTINGS} in the same folder (ask for a filled-in
   one). An editor.env from an older version still works.

4. AWS access: your own AWS user, in the AusWaves Admin group (auswaves-admin).
   In {SETTINGS}, either name your AWS CLI profile (used first when set):
       AWS_PROFILE=...
   or leave AWS_PROFILE empty and put the user's access key (no AWS CLI needed):
       AUSWAVES_AWS_S3_ACCESS_KEY_ID=...
       AUSWAVES_AWS_S3_ACCESS_KEY_SECRET=...
   Keep {SETTINGS} to yourself: it holds your key.

5. Start AusWavesAdmin.exe (the first start takes a few seconds). It opens in its own
   window; edits are only written when you press "Review & save". Saved changes go to S3
   and reach the pipelines and the website at the next hourly run.

Needs Windows 10/11 with Microsoft Edge WebView2 (installed with Edge on most PCs).
Local copies, backups and the log are kept in %LOCALAPPDATA%\\{NAME}.
"""


def settings_example() -> str:
    """The template AusWaves Admin shows when its settings file is missing."""
    text = ENTRY.read_text(encoding="utf-8")
    marker = 'SETTINGS_TEMPLATE = f"""'
    start = text.index(marker) + len(marker)
    template = text[start : text.index('"""', start)]

    return (
        template.replace("{SETTINGS_FILE}", SETTINGS)
        .replace("{APP_NAME}", NAME)
        .replace("\\\\", "\\")
    )


def version_file() -> Path:
    """Windows version resource (file properties > Details)."""
    numbers = tuple(int(x) for x in __version__.split(".")) + (0,)
    text = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=0x3f, flags=0x0,
                    OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'AusWaves'),
      StringStruct('FileDescription', 'AusWaves Admin'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('InternalName', '{NAME}'),
      StringStruct('OriginalFilename', '{NAME}.exe'),
      StringStruct('ProductName', 'AusWaves Admin'),
      StringStruct('ProductVersion', '{__version__}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path = OUT / "version_info.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    return path


def test_password_hash() -> Path | None:
    """The TEST password hash from the repo .env, written to a file for the bundle."""
    from dotenv import dotenv_values

    value = (dotenv_values(REPO / ".env").get(TEST_HASH_ENV) or "").strip()
    path = OUT / TEST_HASH_FILE

    if not value.startswith("pbkdf2_sha256$"):
        path.unlink(missing_ok=True)
        print(
            f"\n{TEST_HASH_ENV} is not set in the repo .env: this build has no TEST "
            "environment (make one with: python scripts/tools/auswaves-admin.py "
            "--hash-password)\n"
        )
        return None

    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")

    return path


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


def build_info(stamp: str) -> str:
    """What the source zip was built from. auswaves-admin.py is not in git, so the commit
    covers the wavebuoy_nrt package only; the zip itself holds the Admin script."""
    changes = git("status", "--porcelain", "--", "wavebuoy_nrt")

    return (
        f"AusWaves Admin {__version__}, built {stamp}\n"
        f"git branch: {git('rev-parse', '--abbrev-ref', 'HEAD')}\n"
        f"git commit: {git('rev-parse', 'HEAD')}\n"
        f"uncommitted changes in wavebuoy_nrt/: {'yes' if changes else 'no'}\n"
        + (f"{changes}\n" if changes else "")
        + "scripts/tools/ is not in git: the copies in this zip are the record.\n"
    )


def save_release() -> tuple[Path, Path, Path]:
    """Copy the working build to its own dated release folder, zip it, and zip its source."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    release = f"{NAME}-{__version__}_{stamp}"
    folder = RELEASES / release

    if folder.exists():
        raise SystemExit(f"{folder} already exists: wait a minute and build again")

    RELEASES.mkdir(parents=True, exist_ok=True)
    shutil.copytree(APP_DIR, folder, ignore=shutil.ignore_patterns(SETTINGS))

    archive = RELEASES / f"{release}.zip"

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(folder))

    source = RELEASES / f"{release}-source.zip"

    with zipfile.ZipFile(source, "w", zipfile.ZIP_DEFLATED) as z:
        for pattern in SOURCES:
            for f in sorted(REPO.glob(pattern)):
                z.write(f, f.relative_to(REPO))

        z.writestr("BUILD-INFO.txt", build_info(stamp))

    return folder, archive, source


def main() -> int:
    # your own settings in the program folder survive the rebuild
    own_settings = APP_DIR / SETTINGS
    kept = own_settings.read_bytes() if own_settings.exists() else None

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--name",
        NAME,
        "--onedir",
        "--windowed",
        "--noupx",
        "--noconfirm",
        "--clean",
        "--version-file",
        str(version_file()),
        "--workpath",
        str(OUT / "work"),
        "--distpath",
        str(DIST),
        "--specpath",
        str(OUT),
        "--add-data",
        f"{Path(nicegui.__file__).parent}{os.pathsep}nicegui",
        "--collect-all",
        "webview",
    ]

    for module in EXCLUDE:
        command += ["--exclude-module", module]

    test_hash = test_password_hash()

    if test_hash:
        command += ["--add-data", f"{test_hash}{os.pathsep}."]

    command.append(str(ENTRY))
    print(" ".join(command))
    result = subprocess.call(command, cwd=REPO)

    if result:
        return result

    (APP_DIR / f"{SETTINGS}.example").write_text(settings_example(), encoding="utf-8")
    (APP_DIR / "READ-ME-FIRST.txt").write_text(READ_ME, encoding="utf-8")

    if kept is not None:
        own_settings.write_bytes(kept)

    folder, archive, source = save_release()

    size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    print(f"\nrelease folder: {folder} ({size / 1e6:.0f} MB)")
    print(f"to give people: {archive} ({archive.stat().st_size / 1e6:.0f} MB)")
    print(f"source:         {source}")
    print(f"copy a production or development {SETTINGS} into {folder} before use")

    if kept is not None:
        print(f"kept your settings in the working folder: {own_settings}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
