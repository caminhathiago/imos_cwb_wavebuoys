"""Where AusWaves Admin reads and writes a file, with a "changed since loaded" check and a
backup of the version it replaces.

* LocalFileStore     a local or network file (qc_config / buoys_metadata outside S3, e.g.
                     tests); backups under <local root>/admin_history/<history>/.
* AusWavesFileStore  a file under the AusWaves prefix (buoys_metadata, qc_config,
                     buoys_<region>.csv):
                     read from and written to S3 only, backups under admin_history/ on S3.
                     The local copies belong to the VM, which pulls the changes at its next
                     chain run (metadata: core/metadata.py; website files: the publisher).
                     --dry-run (no S3): the local copies instead (tests).
"""

from __future__ import annotations

import getpass
import io
import os
import re
from datetime import datetime
from pathlib import Path, PurePosixPath

import pandas as pd

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.storage import AusWavesStorage, atomic_write_bytes

HISTORY = "admin_history"
CHANGELOG = f"{HISTORY}/changelog.csv"
CHANGELOG_COLUMNS = ["time", "user", "file", "site", "column", "old", "new"]


class Conflict(Exception):
    """The file changed since it was loaded."""


def _stamp(user: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", user).strip("-") or "unknown"
    return f"{datetime.now():%Y%m%dT%H%M%S}_{safe}"


class LocalFileStore:

    def __init__(self, path: Path, local_root: Path, history: str = "metadata"):
        self.path = Path(path)
        self.local_root = local_root
        self.history = history  # backups under <local root>/admin_history/<history>/

    @property
    def label(self) -> str:
        return str(self.path)

    def load(self) -> bytes:
        return self.path.read_bytes()

    def ensure_unchanged(self, loaded: bytes) -> None:
        if self.load() != loaded:
            raise Conflict(
                f"{self.path.name} was changed by someone else since it was loaded"
            )

    def save(self, new: bytes, old: bytes, user: str) -> list[str]:
        """Backup of ``old``, then the new content. Returns errors (empty = ok)."""
        backup = (
            paths.local_path(f"{HISTORY}/{self.history}", self.local_root)
            / f"{self.path.stem}_{_stamp(user)}{self.path.suffix}"
        )

        try:
            atomic_write_bytes(backup, old)
        except Exception as e:
            return [f"backup not written ({type(e).__name__}: {e}); file not saved"]

        try:
            atomic_write_bytes(self.path, new)
        except Exception as e:
            return [f"{self.path.name} not written: {type(e).__name__}: {e}"]

        return []


class AusWavesFileStore:

    def __init__(
        self, storage: AusWavesStorage, relpath: str, history: str | None = None
    ):
        self.storage = storage
        self.relpath = relpath
        self.history = history  # backup folder under admin_history/ (None: see save)

    @property
    def label(self) -> str:
        if self.storage.dry_run:
            return f"{self.relpath} (local only)"

        return f"{self.relpath} (S3 {self.storage.prefix})"

    def load(self) -> bytes:
        content = self.storage.read_bytes(self.relpath)  # S3 (dry run: local)

        if content is None:
            where = (
                "locally" if self.storage.dry_run else f"on S3 ({self.storage.prefix})"
            )
            raise FileNotFoundError(f"{self.relpath} not found {where}")

        return content

    def ensure_unchanged(self, loaded: bytes) -> None:
        if self.load() != loaded:
            raise Conflict(
                f"{self.relpath} changed since it was loaded (the hourly publisher or "
                "another user); reload and redo the change"
            )

    def save(self, new: bytes, old: bytes, user: str) -> list[str]:
        p = PurePosixPath(self.relpath)
        # history given (qc_config) -> admin_history/<history>/; else a file at the
        # prefix root (buoys_metadata) -> admin_history/metadata/, else its own folder
        if self.history:
            folder = self.history
        else:
            folder = "metadata" if str(p.parent) in ("", ".") else p.parent
        backup = f"{HISTORY}/{folder}/{p.stem}_{_stamp(user)}{p.suffix}"
        result = self.storage.write_s3(backup, old)

        if not result.ok:
            return result.errors + ["backup not written; file not saved"]

        return self.storage.write_s3(self.relpath, new).errors


def append_changelog(storage: AusWavesStorage, rows: list[dict]) -> list[str]:
    """One line per changed cell in admin_history/changelog.csv (S3 only)."""
    if not rows:
        return []

    content = storage.read_bytes(CHANGELOG)
    old = (
        pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
        if content
        else pd.DataFrame(columns=CHANGELOG_COLUMNS)
    )
    out = pd.concat([old, pd.DataFrame(rows, columns=CHANGELOG_COLUMNS)])
    buf = io.StringIO()
    out.to_csv(buf, index=False, lineterminator="\n")

    return storage.write_s3(CHANGELOG, buf.getvalue().encode("utf-8")).errors


def identity() -> tuple[str, str]:
    """(short user name, detail): the AWS identity of the credentials in use (the same
    ones AusWavesS3 uses), else the Windows user name."""
    try:
        import boto3

        session = boto3.Session(
            aws_access_key_id=os.getenv("AUSWAVES_AWS_S3_ACCESS_KEY_ID") or None,
            aws_secret_access_key=os.getenv("AUSWAVES_AWS_S3_ACCESS_KEY_SECRET")
            or None,
            region_name=os.getenv("AUSWAVES_AWS_S3_REGION") or None,
        )
        arn = session.client("sts").get_caller_identity()["Arn"]

        return re.split(r"[/:]", arn)[-1], arn
    except Exception as e:
        user = getpass.getuser()
        return user, f"{user} (no AWS identity: {type(e).__name__})"
