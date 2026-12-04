"""Dual-outlet storage: S3 (primary) + local backup, both addressed by the same relpath.

Policy (agreed):
  * reads come from S3 (the authoritative copy used for continuity) -- data and pipeline
    state alike (mute counters, buoys_csv_state), so another machine can take over;
  * every write goes to S3 first, then to the local copy -- the local write is
    attempted even if the S3 write failed, so data is never only in memory;
  * the outcome of both writes is returned so callers can log/alert on it.

``s3=None`` gives a dry-run / local-only mode (reads and writes the local tree),
useful for testing against a scratch ``local_root``.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.aws.s3 import AusWavesS3

logger = logging.getLogger(__name__)


@dataclass
class WriteResult:
    relpath: str
    s3_ok: bool | None  # None = S3 not used (dry run)
    local_ok: bool
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.local_ok and self.s3_ok is not False


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a temp file in the same folder, flush it to disk, then rename over the target.

    Readers never see a half-written file; the flush (fsync) before the rename means a
    power cut cannot leave an empty file under the real name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)

    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass

        raise


class AusWavesStorage:

    def __init__(
        self,
        s3: AusWavesS3 | None,
        local_root: Path | None = None,
        prefix: str | None = None,
    ):
        """``prefix``: S3 key prefix (default AUSWAVES_AWS_S3_PREFIX), e.g. 'aodn_dev/' for the
        AODN products; ``local_root`` must then be the matching local folder."""
        self.prefix = (
            (prefix.strip().strip("/") + "/") if prefix else paths.get_prefix()
        )
        self.s3 = s3
        self.local_root = (
            local_root if local_root is not None else paths.get_local_root()
        )

    def _key(self, relpath: str) -> str:
        return self.prefix + relpath.lstrip("/")

    @property
    def dry_run(self) -> bool:
        return self.s3 is None

    # ------------------------------------------------------------------ reads
    def read_bytes(self, relpath: str) -> bytes | None:
        """Content of ``relpath`` from S3 (or local in dry-run); None if missing."""

        if self.s3 is not None:
            return self.s3.get_bytes(self._key(relpath))

        p = paths.local_path(relpath, self.local_root)

        return p.read_bytes() if p.exists() else None

    def read_state_bytes(self, relpath: str) -> tuple[bytes | None, str]:
        """State file (mute counters, buoys_csv_state): the S3 copy, else the local copy
        (written before the state moved to S3, or an S3 write that failed). Returns
        (content or None, 'S3' | 'local' | 'none')."""
        content = self.read_bytes(relpath)

        if content is not None:
            return content, "local" if self.s3 is None else "S3"

        p = paths.local_path(relpath, self.local_root)

        if self.s3 is not None and p.exists():
            return p.read_bytes(), "local"

        return None, "none"

    def list_relpaths(self, dir_relpath: str) -> list[str]:
        """All file relpaths below ``dir_relpath`` (recursive), sorted."""
        dir_relpath = dir_relpath.rstrip("/") + "/"

        if self.s3 is not None:
            keys = self.s3.list_keys(self._key(dir_relpath))
            return [k[len(self.prefix) :] for k in keys]

        base = paths.local_path(dir_relpath, self.local_root)

        if not base.exists():
            return []

        root = self.local_root

        return sorted(
            p.relative_to(root).as_posix()
            for p in base.rglob("*")
            if p.is_file() and not p.name.startswith(".")
        )

    def list_sizes(self, dir_relpath: str) -> dict[str, int]:
        """{relpath: size} of every file below ``dir_relpath`` (S3, or local in dry-run)."""
        dir_relpath = dir_relpath.rstrip("/") + "/"

        if self.s3 is not None:
            return {
                k[len(self.prefix) :]: n
                for k, n in self.s3.list_sizes(self._key(dir_relpath)).items()
            }

        base = paths.local_path(dir_relpath, self.local_root)

        if not base.exists():
            return {}

        return {
            p.relative_to(self.local_root).as_posix(): p.stat().st_size
            for p in base.rglob("*")
            if p.is_file()
        }

    def latest_daily_relpaths(self, dir_relpath: str, n: int = 1) -> list[str]:
        """The ``n`` most recent daily ``<site>_YYYYMMDD.csv`` files below a folder, oldest first."""
        daily = []

        for rp in self.list_relpaths(dir_relpath):
            if not rp.endswith(".csv"):
                continue

            try:
                daily.append((paths.date_from_daily_name(rp), rp))
            except ValueError:
                continue

        daily.sort()

        return [rp for _, rp in daily[-n:]] if n > 0 else []

    # ----------------------------------------------------------------- writes
    def write_bytes(
        self, relpath: str, data: bytes, content_type: str = "text/csv"
    ) -> WriteResult:
        result = WriteResult(relpath=relpath, s3_ok=None, local_ok=False)

        if self.s3 is not None:
            try:
                self.s3.put_bytes(self._key(relpath), data, content_type=content_type)
                result.s3_ok = True
            except Exception as e:  # keep going: the local copy must still be written
                result.s3_ok = False
                result.errors.append(
                    f"S3 put failed for {relpath}: {type(e).__name__}: {e}"
                )
                logger.debug("S3 put failed for %s", relpath, exc_info=True)

        try:
            atomic_write_bytes(paths.local_path(relpath, self.local_root), data)
            result.local_ok = True
        except Exception as e:
            result.errors.append(
                f"local write failed for {relpath}: {type(e).__name__}: {e}"
            )
            logger.debug("local write failed for %s", relpath, exc_info=True)

        return result

    def write_s3(
        self, relpath: str, data: bytes, content_type: str = "text/csv"
    ) -> WriteResult:
        """S3 only, no local copy: for writers that are not the machine keeping the local
        copies (the metadata editor on people's computers; the VM pulls the change).
        Dry run (no S3): the local copy instead."""
        if self.s3 is None:
            return self.write_bytes(relpath, data, content_type)

        result = WriteResult(relpath=relpath, s3_ok=False, local_ok=True)

        try:
            self.s3.put_bytes(self._key(relpath), data, content_type=content_type)
            result.s3_ok = True
        except Exception as e:
            result.errors.append(
                f"S3 put failed for {relpath}: {type(e).__name__}: {e}"
            )

        return result

    def sync_local(self, relpath: str, data: bytes | None) -> bool:
        """Local self-healing: ``data`` is the current (S3) content of a file that needs no
        write; if the local copy is missing or differs (e.g. an earlier local write failed
        because the file was open in Excel), rewrite the local copy only -- no S3 request.
        Returns True if the local copy was repaired. A failure is logged as a warning.
        """

        if self.s3 is None or not data:
            return False

        path = paths.local_path(relpath, self.local_root)

        try:
            if path.exists() and path.read_bytes() == data:
                return False

            atomic_write_bytes(path, data)
            logger.info("local copy repaired from S3: %s", relpath)

            return True
        except Exception as e:
            logger.warning(
                "local copy of %s is out of date and could not be repaired: %s: %s",
                relpath,
                type(e).__name__,
                e,
                extra={"error_type": "LocalWriteFailed"},
            )
            return False

    # ------------------------------------------------------- tabular (raw) data
    def upsert_csv(
        self,
        relpath: str,
        new_data: pd.DataFrame,
        key_cols: list[str],
        sort_cols: list[str] | None = None,
    ) -> tuple[WriteResult | None, int]:
        """Merge ``new_data`` into the CSV at ``relpath`` and write it back (S3 then local).

        Values are kept as text exactly as first written; rows already present
        (same ``key_cols``) are never modified. Returns (WriteResult or None if
        nothing new, number of rows added). Nothing new -> the local copy is still
        checked against S3 (``sync_local``).
        """
        existing_bytes = self.read_bytes(relpath)
        merged, n_new = merge_csv_tables(existing_bytes, new_data, key_cols, sort_cols)

        if n_new == 0:
            self.sync_local(relpath, existing_bytes)
            return None, 0

        return self.write_bytes(relpath, merged), n_new


def _frame_as_text(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip through CSV so new rows use the same text representation as stored rows."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)

    return pd.read_csv(buf, dtype=str, keep_default_na=False)


def merge_csv_tables(
    existing_bytes: bytes | None,
    new_data: pd.DataFrame,
    key_cols: list[str],
    sort_cols: list[str] | None = None,
) -> tuple[bytes, int]:
    """Union of an existing CSV and new rows, deduplicated on ``key_cols`` (existing wins)."""
    new_txt = _frame_as_text(new_data)
    missing = [c for c in key_cols if c not in new_txt.columns]

    if missing:
        raise KeyError(f"key columns missing from new data: {missing}")

    new_txt = new_txt.drop_duplicates(subset=key_cols, keep="last")

    if existing_bytes:
        old = pd.read_csv(io.BytesIO(existing_bytes), dtype=str, keep_default_na=False)
        old_keys = set(map(tuple, old[key_cols].to_numpy())) if not old.empty else set()
        is_new = [tuple(k) not in old_keys for k in new_txt[key_cols].to_numpy()]
        added = new_txt[is_new]
        merged = pd.concat([old, added], ignore_index=True).fillna("")
    else:
        added = new_txt
        merged = new_txt

    if sort_cols:
        merged = merged.sort_values(sort_cols, kind="stable")

    buf = io.StringIO()
    merged.to_csv(buf, index=False, lineterminator="\n")

    return buf.getvalue().encode("utf-8"), len(added)
