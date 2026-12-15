"""'MAX_SENDS emails, then mute for MUTE_PERIOD' state of the ops error emails (12 emails,
then 3 days; the buoy humidity / battery alerts are a daily summary instead, see
monitoring/alerts.py).

Rules:
  * a key (issue) may be emailed while not muted; each email counts;
  * after the MAX_SENDS-th email the key is muted for MUTE_PERIOD and the counter resets;
  * a muted key stays muted for the full MUTE_PERIOD even if the condition clears;
  * an episode older than MUTE_PERIOD (last email longer ago) starts counting from 0 again.

One CSV per writer, stored like the data: S3 first, then the local backup (read from S3,
else the local copy) -- shared by any machine that runs the pipelines. An unreadable file
(e.g. emptied by a crash) is logged and replaced by an empty state: at worst a few extra
emails, never a lost one.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult

logger = logging.getLogger(__name__)

MAX_SENDS = 12
MUTE_PERIOD = timedelta(days=3)
COLUMNS = ["key", "sends", "last_sent", "muted_until"]


@dataclass
class _Entry:
    sends: int = 0
    last_sent: datetime | None = None
    muted_until: datetime | None = None


def _parse(value: str) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class MuteState:

    def __init__(
        self,
        storage: AusWavesStorage,
        relpath: str,
        max_sends: int = MAX_SENDS,
        mute_period: timedelta = MUTE_PERIOD,
        log: logging.Logger | None = None,
    ):
        self.storage = storage
        self.relpath = relpath
        self.max_sends = max_sends
        self.mute_period = mute_period
        self._entries: dict[str, _Entry] = {}
        content, source = storage.read_state_bytes(relpath)

        if content is None:
            return

        try:
            df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)

            for r in df.to_dict("records"):
                self._entries[r["key"]] = _Entry(
                    int(r["sends"] or 0),
                    _parse(r["last_sent"]),
                    _parse(r["muted_until"]),
                )
        except Exception as e:
            self._entries = {}
            (log or logger).warning(
                f"mute state {relpath} ({source}) unreadable, starting empty "
                f"(it is rewritten on the next email): {type(e).__name__}: {e}",
                extra={"error_type": "StateUnreadable"},
            )

    def is_muted(self, key: str, now: datetime) -> bool:
        e = self._entries.get(key)
        return bool(e and e.muted_until and now < e.muted_until)

    def should_send(self, key: str, now: datetime) -> bool:
        return not self.is_muted(key, now)

    def record_sent(self, key: str, now: datetime) -> bool:
        """Count one email for ``key``; returns True if the key is now muted."""
        e = self._entries.setdefault(key, _Entry())

        if e.last_sent and now - e.last_sent > self.mute_period:
            e.sends = 0  # new episode

        e.sends += 1
        e.last_sent = now

        if e.sends >= self.max_sends:
            e.muted_until = now + self.mute_period
            e.sends = 0

            return True

        return False

    def save(self) -> WriteResult:
        """S3 first, then local (errors in the returned WriteResult)."""
        rows = [
            {
                "key": k,
                "sends": e.sends,
                "last_sent": e.last_sent.isoformat() if e.last_sent else "",
                "muted_until": e.muted_until.isoformat() if e.muted_until else "",
            }
            for k, e in sorted(self._entries.items())
        ]
        buf = io.StringIO()
        pd.DataFrame(rows, columns=COLUMNS).to_csv(
            buf, index=False, lineterminator="\n"
        )

        return self.storage.write_bytes(self.relpath, buf.getvalue().encode("utf-8"))
