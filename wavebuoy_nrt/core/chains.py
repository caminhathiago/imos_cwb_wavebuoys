"""Is a scheduled chain running right now? (read from the launcher history log)

Manual tools that rewrite files the chains also write check this first: a chain that is
running would save its own copy over the change. Each tool asks only about the chains that
write its files: AusWaves Admin -> the AusWaves chain (buoys-csv-publish writes
buoys_<region>.csv; the AODN chain writes nothing the admin tool edits); mute-reset -> both
(each chain writes its own mute files).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path

from wavebuoy_nrt.core import paths

# a chain START newer than this without an END = running (= the AusWaves chain's run
# limit in launchers/register-tasks.ps1; older STARTs without END were killed or crashed)
RECENT_START = timedelta(hours=2)
AUSWAVES_CHAIN = "CHAIN"  # names in launcher_history.log
AODN_CHAIN = "AODN CHAIN"
ALL_CHAINS = (AUSWAVES_CHAIN, AODN_CHAIN)

_LINE = re.compile(
    r"^\[\w+ (\d\d/\d\d/\d{4}) +(\d+:\d\d:\d\d)\.\d+\] (AODN CHAIN|CHAIN) (START|END)"
)


def history_log(root: Path) -> Path:
    return paths.local_path(f"{paths.LOG_FILES}/launcher/launcher_history.log", root)


def running_chains(
    root: Path, now: datetime, chains: tuple[str, ...] = ALL_CHAINS
) -> list[str]:
    """Chains (of ``chains``) with a START in the last 2 h and no END after it
    (launcher_history.log). Empty if the log does not exist (e.g. on a machine that does
    not run the chains)."""
    history = history_log(root)

    if not history.exists():
        return []

    open_starts: dict[str, datetime] = {}
    lines = history.read_text(encoding="utf-8", errors="replace").splitlines()

    for line in lines[-400:]:
        m = _LINE.match(line)

        if not m:
            continue

        when = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%d/%m/%Y %H:%M:%S")

        if m.group(4) == "START":
            open_starts[m.group(3)] = when
        else:
            open_starts.pop(m.group(3), None)

    naive_now = now.replace(tzinfo=None)

    return [
        f"{name} (started {when:%H:%M})"
        for name, when in open_starts.items()
        if name in chains and naive_now - when < RECENT_START
    ]
