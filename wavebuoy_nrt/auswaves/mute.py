"""'Three emails, then mute for 7 days' state, shared by the system alerts
(humidity / battery) and the ops error emails.

Rules (agreed):
  * a key (alert or issue) may be emailed while not muted; each email counts;
  * after the 3rd email the key is muted for 7 days and the counter resets;
  * a muted key stays muted for the full 7 days even if the condition clears;
  * an episode older than 7 days (last email > 7 days ago) starts counting from 0 again.

One CSV per writer (local only), written atomically.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.auswaves.storage import atomic_write_bytes

MAX_SENDS = 3
MUTE_PERIOD = timedelta(days=7)
COLUMNS = ["key", "sends", "last_sent", "muted_until"]


@dataclass
class _Entry:
    sends: int = 0
    last_sent: datetime | None = None
    muted_until: datetime | None = None


def _parse(value: str) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class MuteState:

    def __init__(self, path: Path, max_sends: int = MAX_SENDS, mute_period: timedelta = MUTE_PERIOD):
        self.path = Path(path)
        self.max_sends = max_sends
        self.mute_period = mute_period
        self._entries: dict[str, _Entry] = {}
        if self.path.exists():
            df = pd.read_csv(self.path, dtype=str, keep_default_na=False)
            for r in df.to_dict("records"):
                self._entries[r["key"]] = _Entry(int(r["sends"] or 0), _parse(r["last_sent"]), _parse(r["muted_until"]))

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

    def save(self) -> None:
        rows = [{
            "key": k,
            "sends": e.sends,
            "last_sent": e.last_sent.isoformat() if e.last_sent else "",
            "muted_until": e.muted_until.isoformat() if e.muted_until else "",
        } for k, e in sorted(self._entries.items())]
        buf = io.StringIO()
        pd.DataFrame(rows, columns=COLUMNS).to_csv(buf, index=False, lineterminator="\n")
        atomic_write_bytes(self.path, buf.getvalue().encode("utf-8"))
