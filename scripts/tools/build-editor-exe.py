"""Build the AusWaves buoy metadata editor as a Windows program (AusWavesEditor.exe).

Needs the tools requirements in the venv:  pip install -r requirements-tools.txt

  python scripts/tools/build-editor-exe.py

Output (version from wavebuoy_nrt/editor/__init__.py):
  build/editor/dist/AusWavesEditor/                 the program folder (exe + _internal/)
  build/editor/dist/AusWavesEditor-<version>.zip    the same folder zipped: give this to people

The zip holds the program, editor.env.example and READ-ME-FIRST.txt (no settings, no
keys: each person puts their own AWS profile or access key in editor.env). An editor.env already in the program
folder (your own) is kept across builds but never put in the zip.

Choices that avoid Windows trouble: a folder build (no unpacking to a temp folder at each
start: faster, and antivirus flags it less than a single-file exe), no UPX compression
(often flagged), and version information in the exe's file properties. The program is not
code-signed: on first start SmartScreen may warn, unless the zip is unblocked before
extracting (see READ-ME-FIRST.txt).

The repo .env is never bundled: the editor reads settings only from editor.env.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import nicegui

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from wavebuoy_nrt.editor import __version__  # noqa: E402

ENTRY = REPO / "scripts" / "tools" / "buoys-metadata-editor.py"
OUT = REPO / "build" / "editor"
DIST = OUT / "dist"
NAME = "AusWavesEditor"
APP_DIR = DIST / NAME

# imported somewhere in the repo but not used by the editor: keep the program small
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

READ_ME = f"""AusWaves buoy metadata editor {__version__}
==========================================

1. Before extracting: right-click the zip > Properties > tick "Unblock" > OK.
   (Windows then does not warn "Windows protected your PC" when the program starts.
   If it still does: "More info" > "Run anyway".)

2. Extract the zip somewhere in your user folder (e.g. Documents\\AusWavesEditor).
   Keep the files together: AusWavesEditor.exe needs the _internal folder next to it.

3. Copy editor.env.example to editor.env in the same folder (ask for a filled-in one).

4. AWS access: your own AWS user, in the AusWaves editors group (auswaves-admin).
   In editor.env, either name your AWS CLI profile (used first when set):
       AWS_PROFILE=...
   or leave AWS_PROFILE empty and put the user's access key (no AWS CLI needed):
       AUSWAVES_AWS_S3_ACCESS_KEY_ID=...
       AUSWAVES_AWS_S3_ACCESS_KEY_SECRET=...
   Keep editor.env to yourself: it holds your key.

5. Start AusWavesEditor.exe (the first start takes a few seconds). It opens in its own
   window; edits are only written when you press "Review & save". Saved changes go to S3
   and reach the pipelines and the website at the next hourly run.

Needs Windows 10/11 with Microsoft Edge WebView2 (installed with Edge on most PCs).
Local copies, backups and the log are kept in %LOCALAPPDATA%\\{NAME}.
"""


def settings_example() -> str:
    """The template the editor shows when editor.env is missing."""
    text = ENTRY.read_text(encoding="utf-8")
    marker = 'SETTINGS_TEMPLATE = f"""'
    start = text.index(marker) + len(marker)
    template = text[start : text.index('"""', start)]

    return (
        template.replace("{SETTINGS_FILE}", "editor.env")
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
      StringStruct('FileDescription', 'AusWaves buoy metadata editor'),
      StringStruct('FileVersion', '{__version__}'),
      StringStruct('InternalName', '{NAME}'),
      StringStruct('OriginalFilename', '{NAME}.exe'),
      StringStruct('ProductName', 'AusWaves buoy metadata editor'),
      StringStruct('ProductVersion', '{__version__}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path = OUT / "version_info.txt"
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    return path


def main() -> int:
    # your own editor.env in the program folder survives the rebuild
    own_settings = APP_DIR / "editor.env"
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

    command.append(str(ENTRY))
    print(" ".join(command))
    result = subprocess.call(command, cwd=REPO)

    if result:
        return result

    (APP_DIR / "editor.env.example").write_text(settings_example(), encoding="utf-8")
    (APP_DIR / "READ-ME-FIRST.txt").write_text(READ_ME, encoding="utf-8")

    if kept is not None:
        own_settings.write_bytes(kept)

    archive = DIST / f"{NAME}-{__version__}.zip"

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(APP_DIR.rglob("*")):
            if f.is_file() and f != own_settings:
                z.write(f, Path(NAME) / f.relative_to(APP_DIR))

    size = sum(f.stat().st_size for f in APP_DIR.rglob("*") if f.is_file())
    print(f"\nprogram folder: {APP_DIR} ({size / 1e6:.0f} MB)")
    print(f"to give people: {archive} ({archive.stat().st_size / 1e6:.0f} MB)")

    if kept is not None:
        print(f"kept your settings: {own_settings} (not in the zip)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
