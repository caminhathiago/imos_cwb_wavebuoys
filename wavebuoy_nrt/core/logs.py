"""Run logging for the AusWaves scripts, built on the standard ``logging`` module.

Per script run, under <root>/log_files/YYYY/MM/DD (local date):
  * <script>_<YYYYMMDD_HHMMSS>.log        INFO+  -> summary (header, one line per site, footer)
  * <script>_<YYYYMMDD_HHMMSS>_debug.log  DEBUG+ -> full detail and tracebacks
  * console (captured by the .bat launcher)

Every line carries an explicit local timestamp (Australia/Perth, e.g. ``+08:00``),
the site and the processing stage:

    2026-11-26 09:10:04 +08:00 | ERROR    | Augusta | fetch | HTTPError 401 Unauthorized

Convention: WARNING and above are *issues* (they end up in the ops email);
normal progress is INFO/DEBUG.
"""

from __future__ import annotations

import logging
import socket
import subprocess
import sys
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from wavebuoy_nrt.core import env, paths
from wavebuoy_nrt.core.resources import ResourceMonitor, footer_text

LOCAL_TZ = ZoneInfo("Australia/Perth")
NAMESPACE = "wavebuoy_nrt"  # every module logger of the package (core, ingest, monitoring, auswaves)

FORMAT = "- %(asctime)s | %(levelname)-8s | %(site)s | %(stage)s | %(message)s"  # '- ': readable on a phone

# site statuses
OK = "OK"
NO_NEW_DATA = "NO_NEW_DATA"
WARNING = "WARNING"
ERROR = "ERROR"
_STATUS_LEVEL = {
    OK: logging.INFO,
    NO_NEW_DATA: logging.INFO,
    WARNING: logging.WARNING,
    ERROR: logging.ERROR,
}

# exit codes
EXIT_OK = 0
EXIT_SITE_ERRORS = 1
EXIT_RUN_FAILED = 2


def now_local() -> datetime:
    return datetime.now(LOCAL_TZ)


def format_local(dt: datetime) -> str:
    """'2026-11-26 09:10:04 +08:00' (explicit offset)."""
    dt = dt.astimezone(LOCAL_TZ)
    z = dt.strftime("%z")

    return f"{dt:%Y-%m-%d %H:%M:%S} {z[:3]}:{z[3:]}"


class LocalTimeFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return format_local(datetime.fromtimestamp(record.created, LOCAL_TZ))


class SummaryFormatter(LocalTimeFormatter):
    """Like LocalTimeFormatter, but tracebacks are left to the debug log."""

    def format(self, record):
        if not record.exc_info:
            return super().format(record)

        saved = record.exc_info, record.exc_text
        record.exc_info, record.exc_text = None, None

        try:
            return (
                super().format(record)
                + f" [{saved[0][0].__name__}; traceback in debug log]"
            )
        finally:
            record.exc_info, record.exc_text = saved


class _ContextDefaults(logging.Filter):
    """Guarantee ``site``/``stage`` exist on every record (module loggers don't set them)."""

    def filter(self, record):
        if not hasattr(record, "site"):
            record.site = "-"

        if not hasattr(record, "stage"):
            record.stage = "-"

        return True


class SiteLogger(logging.LoggerAdapter):
    """Logger bound to a site (and optionally a stage)."""

    def __init__(self, logger: logging.Logger, site: str, stage: str = "-"):
        super().__init__(logger, {"site": site, "stage": stage})

    def process(self, msg, kwargs):
        extra = dict(self.extra)
        extra.update(kwargs.get("extra") or {})
        kwargs["extra"] = extra

        return msg, kwargs

    def stage(self, stage: str) -> "SiteLogger":
        return SiteLogger(self.logger, self.extra["site"], stage)


@dataclass
class Issue:
    """A WARNING+ record, identified for the ops email / mute logic."""

    script: str
    site: str
    stage: str
    level: str
    error_type: str
    message: str
    time: str

    @property
    def key(self) -> str:
        return f"{self.script}|{self.site}|{self.stage}|{self.error_type}"


class _IssueCollector(logging.Handler):
    def __init__(self, script: str):
        super().__init__(level=logging.WARNING)
        self.script = script
        self.issues: list[Issue] = []

    def emit(self, record):
        if getattr(record, "site_summary", False):
            return  # the per-site summary line repeats an issue already collected

        if record.exc_info and record.exc_info[0] is not None:
            error_type = record.exc_info[0].__name__
        else:
            error_type = getattr(record, "error_type", record.levelname)

        self.issues.append(
            Issue(
                script=self.script,
                site=getattr(record, "site", "-"),
                stage=getattr(record, "stage", "-"),
                level=record.levelname,
                error_type=error_type,
                message=record.getMessage(),
                time=format_local(datetime.fromtimestamp(record.created, LOCAL_TZ)),
            )
        )


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class RunLog:
    """Logging for one script run.

    Usage::

        run = RunLog("auswaves-sofar-raw")
        run.header(sites=len(sites))
        log = run.site("Hillarys").stage("fetch")
        log.info("requesting ...")
        run.set_site_status("Hillarys", OK, "waves hdr+0 emb+2 | S3 ok | local ok")
        exit_code = run.finish()
    """

    def __init__(
        self, script: str, local_root: Path | None = None, console: bool = True
    ):
        self.script = script
        self.started = now_local()
        self.log_dir = paths.log_dir(self.started, local_root)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = f"{self.started:%Y%m%d_%H%M%S}"
        self.summary_path = self.log_dir / f"{script}_{stamp}.log"
        self.debug_path = self.log_dir / f"{script}_{stamp}_debug.log"

        self.site_status: dict[str, tuple[str, str]] = {}
        # sites may run in parallel (ops.for_each_site)
        self._status_lock = threading.Lock()
        self.workers = 1  # most sites processed at once (set by ops.for_each_site)
        self.resources: dict = {}  # RAM / CPU summary, set by finish() (heartbeat)
        self._monitor = ResourceMonitor().start()
        self.fatal = False

        # one hierarchy: run logger + every module logger in the package
        self._package_logger = logging.getLogger(NAMESPACE)
        self._package_logger.setLevel(logging.DEBUG)
        self._package_logger.propagate = False

        for h in list(self._package_logger.handlers):
            self._package_logger.removeHandler(h)
            h.close()

        full = LocalTimeFormatter(FORMAT)
        summary = SummaryFormatter(FORMAT)
        defaults = _ContextDefaults()

        def _handler(
            h: logging.Handler, level: int, formatter: logging.Formatter
        ) -> logging.Handler:
            h.setLevel(level)
            h.setFormatter(formatter)
            h.addFilter(defaults)
            self._package_logger.addHandler(h)

            return h

        _handler(
            logging.FileHandler(self.summary_path, encoding="utf-8"),
            logging.INFO,
            summary,
        )
        _handler(
            logging.FileHandler(self.debug_path, encoding="utf-8"), logging.DEBUG, full
        )

        if console:
            # console output is captured by the .bat launcher -> keep tracebacks there.
            # Windows consoles default to cp1252: never let a character crash the run.
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass

            _handler(logging.StreamHandler(sys.stdout), logging.INFO, full)

        self._collector = _IssueCollector(script)
        self._collector.addFilter(defaults)
        self._package_logger.addHandler(self._collector)

        self.logger = self._package_logger.getChild(f"run.{script.replace('-', '_')}")

    # -------------------------------------------------------------- helpers
    def site(self, site: str) -> SiteLogger:
        return SiteLogger(self.logger, site)

    def run_logger(self, stage: str = "run") -> SiteLogger:
        return SiteLogger(self.logger, "RUN", stage)

    def header(self, **info) -> None:
        log = self.run_logger("header")
        log.info("=" * 80)
        log.info(f"script: {self.script}")
        log.info(f"started: {format_local(self.started)}")
        log.info(
            f"host: {socket.gethostname()} | git commit: {_git_commit()} | python: {sys.version.split()[0]}"
        )
        log.info(f"args: {' '.join(sys.argv[1:]) or '-'}")
        log.info(f"environment: {env.describe()} | S3 prefix: {paths.get_prefix()}")

        for k, v in info.items():
            log.info(f"{k}: {v}")

        log.info("=" * 80)

    def set_site_status(self, site: str, status: str, detail: str = "") -> None:
        if status not in _STATUS_LEVEL:
            raise ValueError(f"unknown site status {status!r}")

        with self._status_lock:
            self.site_status[site] = (status, detail)

        SiteLogger(self.logger, site, "summary").log(
            _STATUS_LEVEL[status],
            f"{status:<12} {detail}",
            extra={"site_summary": True},
        )

    def mark_fatal(self, exc: BaseException, stage: str = "run") -> None:
        self.fatal = True
        self.run_logger(stage).critical(
            f"run failed: {type(exc).__name__}: {exc}",
            exc_info=(type(exc), exc, exc.__traceback__),
        )

    @property
    def issues(self) -> list[Issue]:
        return list(self._collector.issues)

    @property
    def exit_code(self) -> int:
        if self.fatal:
            return EXIT_RUN_FAILED

        if any(status == ERROR for status, _ in self.site_status.values()):
            return EXIT_SITE_ERRORS

        if any(i.level in ("ERROR", "CRITICAL") for i in self._collector.issues):
            return EXIT_SITE_ERRORS

        return EXIT_OK

    def finish(self) -> int:
        """Write the footer, close the handlers and return the exit code."""
        finished = now_local()
        counts = Counter(status for status, _ in self.site_status.values())
        code = self.exit_code
        log = self.run_logger("footer")
        log.info("=" * 80)
        log.info(
            "sites: "
            + (
                ", ".join(
                    f"{k}={counts.get(k, 0)}" for k in (OK, NO_NEW_DATA, WARNING, ERROR)
                )
            )
        )
        log.info(f"issues (WARNING+): {len(self._collector.issues)}")
        log.info(
            f"finished: {format_local(finished)} | duration: {(finished - self.started).total_seconds():.1f} s"
        )
        self.resources = self._monitor.stop()
        log.info(
            "resources: "
            + footer_text(self.resources, self.workers, self._monitor.error)
        )
        log.info(f"exit code: {code}")
        log.info("=" * 80)

        for h in list(self._package_logger.handlers):
            h.flush()

            if not isinstance(h, _IssueCollector):
                self._package_logger.removeHandler(h)
                h.close()

        return code
