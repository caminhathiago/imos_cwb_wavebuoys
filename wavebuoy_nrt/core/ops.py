"""Operational reporting for every AusWaves script run.

``run_script`` wraps a script's ``main``:
  1. sets up RunLog (summary/debug logs, local time);
  2. runs ``main(run)``; any unhandled exception is logged as a run failure (exit 2);
  3. writes the footer and gets the exit code (0 OK / 1 site errors / 2 run failed);
  4. emails the issues (WARNING+) to AUSWAVES_OPS_EMAILS -- one summary email per run,
     each issue under the "three emails, then mute 7 days" rule;
  5. writes the heartbeat read by the watchdog task.

Steps 4-5 happen after the log files are closed, so their own problems are
printed to the console (captured by the .bat launcher).
"""

from __future__ import annotations

import json
import os
import socket
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.logs import Issue, RunLog, format_local, now_local
from wavebuoy_nrt.core.mail import send_email
from wavebuoy_nrt.core.metadata import _split_emails
from wavebuoy_nrt.core.mute import MuteState
from wavebuoy_nrt.core.storage import AusWavesStorage, atomic_write_bytes

load_dotenv()


def _state_storage(local_root: Path | None) -> AusWavesStorage:
    """Storage for the ops mute state: S3 + local backup; local only if S3 is unavailable."""

    try:
        from wavebuoy_nrt.aws.s3 import AusWavesS3

        return AusWavesStorage(s3=AusWavesS3(), local_root=local_root)
    except Exception:
        return AusWavesStorage(s3=None, local_root=local_root)


def ops_recipients() -> list[str]:
    return _split_emails(os.getenv("AUSWAVES_OPS_EMAILS"))


def _issue_line(i: Issue) -> str:
    return (
        f"{i.time} | {i.level:<8} | {i.site} | {i.stage} | {i.error_type} | {i.message}"
    )


def report_issues(
    run: RunLog, exit_code: int, local_root: Path | None = None, send: bool = True
) -> str:
    """Email unmuted issues; returns a one-line outcome for the console."""
    issues = run.issues

    if not issues:
        return "no issues to report"

    state = MuteState(_state_storage(local_root), paths.ops_state_relpath(run.script))
    now = now_local()
    by_key: dict[str, list[Issue]] = {}

    for i in issues:
        by_key.setdefault(i.key, []).append(i)

    to_send = {k: v for k, v in by_key.items() if state.should_send(k, now)}
    muted = len(by_key) - len(to_send)

    if not to_send:
        return f"{len(by_key)} issue(s), all muted (3-email rule) -> no email"

    levels = Counter(i.level for v in to_send.values() for i in v)
    subject = (
        f"[AusWaves] {run.script}: "
        f"{levels.get('CRITICAL', 0) + levels.get('ERROR', 0)} error(s), {levels.get('WARNING', 0)} warning(s)"
        f" | exit {exit_code} | {socket.gethostname()}"
    )
    lines = [
        f"script:    {run.script}",
        f"host:      {socket.gethostname()}",
        f"started:   {format_local(run.started)}",
        f"exit code: {exit_code}  (0 OK, 1 site errors, 2 run failed)",
        f"summary:   {run.summary_path}",
        f"debug:     {run.debug_path}",
        "",
        "Issues:",
    ]

    # '- ' + blank line between: readable on a phone
    for n, (key, items) in enumerate(to_send.items()):
        if n:
            lines.append("")

        lines.append(
            "- "
            + _issue_line(items[0])
            + (f"  (x{len(items)})" if len(items) > 1 else "")
        )

    if muted:
        lines += [
            "",
            f"{muted} further issue(s) not listed: muted after 3 emails (7 days).",
        ]

    lines += ["", "Each issue is emailed at most 3 times, then muted for 7 days."]

    if not send:
        return f"{len(to_send)} issue(s) would be emailed (sending disabled)"

    recipients = ops_recipients()

    if not recipients:
        return "AUSWAVES_OPS_EMAILS is not set -> no email"

    send_email(recipients, subject, "\n".join(lines), attachments=[run.summary_path])
    newly_muted = [k for k in to_send if state.record_sent(k, now)]
    saved = state.save()

    return (
        f"emailed {len(to_send)} issue(s) to {', '.join(recipients)}"
        + (f"; muted now: {len(newly_muted)}" if newly_muted else "")
        + (
            ""
            if saved.ok
            else f"; mute state not fully saved: {'; '.join(saved.errors)}"
        )
    )


def write_heartbeat(
    script: str,
    exit_code: int,
    local_root: Path | None = None,
    site_status: dict[str, tuple[str, str]] | None = None,
) -> Path:
    """Last-run record: read by the watchdog (staleness) and by auswaves-alerts
    (did the script that feeds a site succeed this hour?)."""
    path = paths.heartbeat_path(script, local_root)
    payload = {
        "script": script,
        "finished": format_local(now_local()),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "exit_code": exit_code,
        "host": socket.gethostname(),
        "sites": {site: status for site, (status, _) in (site_status or {}).items()},
        # set by auswaves-pipelines.bat; the launcher checks it to detect runs that never
        # got this far (Python missing, import error, crash before run_script)
        "run_id": os.getenv("AUSWAVES_RUN_ID"),
    }
    atomic_write_bytes(path, json.dumps(payload, indent=2).encode("utf-8"))

    return path


def read_heartbeat(script: str, local_root: Path | None = None) -> dict | None:
    """The last heartbeat of ``script`` (None if it never ran or the file is unreadable)."""
    path = paths.heartbeat_path(script, local_root)

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class SiteContext:
    """Tracks the current processing stage of a site, for error reporting."""

    def __init__(self, run: RunLog, site_name: str):
        self.run = run
        self.site = site_name
        self.stage = "start"

    def at(self, stage: str):
        """Enter ``stage`` and return a logger bound to site + stage."""
        self.stage = stage

        return self.run.site(self.site).stage(stage)


def for_each_site(
    run: RunLog, sites: list, process: Callable[[object, SiteContext], None]
) -> None:
    """Run ``process(site, ctx)`` per site; an exception marks that site ERROR and moves on.

    ``process`` is responsible for calling ``run.set_site_status`` on success.
    """

    for site in sites:
        ctx = SiteContext(run, site.name)

        try:
            process(site, ctx)
        except Exception as e:
            run.site(site.name).stage(ctx.stage).error(
                f"{type(e).__name__}: {e}", exc_info=True
            )
            run.set_site_status(
                site.name, "ERROR", f"stage={ctx.stage}  {type(e).__name__}: {e}"
            )


def run_script(
    script: str,
    main: Callable[[RunLog], None],
    local_root: Path | None = None,
    send_emails: bool = True,
) -> int:
    """Run ``main(run)`` with logging, ops email and heartbeat. Returns the exit code."""
    run = RunLog(script, local_root=local_root)

    try:
        main(run)
    except KeyboardInterrupt as e:
        run.mark_fatal(e)
    except Exception as e:
        run.mark_fatal(e)

    exit_code = run.finish()

    try:
        print(f"[ops] {report_issues(run, exit_code, local_root, send=send_emails)}")
    except Exception:
        print("[ops] failed to send the ops email:", file=sys.stderr)
        traceback.print_exc()
        exit_code = max(exit_code, 1)

    try:
        write_heartbeat(script, exit_code, local_root, run.site_status)
    except Exception:
        print("[ops] failed to write the heartbeat:", file=sys.stderr)
        traceback.print_exc()
        exit_code = max(exit_code, 1)

    return exit_code
