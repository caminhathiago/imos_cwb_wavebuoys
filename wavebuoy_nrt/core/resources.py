"""RAM / CPU use of one script run, for the run-log footer and the heartbeat.

``ResourceMonitor`` starts with the RunLog: a background thread samples the process (and
the machine) every SAMPLE_SECONDS; ``stop()`` returns the summary:

  peak_ram_mb         peak working set of the process (Windows: exact peak; else sampled)
  cpu_s               CPU time of the process (all threads, user + system)
  avg_cores           cpu_s / run duration (1.0 = one core busy the whole run)
  cpu_pct_avg / _peak process CPU as % of all logical cores (peak: highest sample)
  machine_cpu_avg     whole machine CPU % during the run (other work on the VM included)
  free_ram_min_mb     lowest free RAM of the machine during the run
  threads_peak        most threads of the process at one time
  cores               logical cores of the machine

Needs psutil; without it (or if sampling fails) the summary is empty and the run is not
affected.
"""

from __future__ import annotations

import threading
import time

try:
    import psutil
except ImportError:  # optional: the footer then says "not measured"
    psutil = None

SAMPLE_SECONDS = 1.0
_MB = 1024 * 1024


class ResourceMonitor:

    def __init__(self, interval: float = SAMPLE_SECONDS):
        self.interval = interval
        self.error: str | None = None if psutil else "psutil not installed"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples = 0
        self._peak_rss = 0
        self._peak_cpu = 0.0
        self._machine_cpu_sum = 0.0
        self._free_min: float | None = None
        self._threads_peak = 0

    def start(self) -> "ResourceMonitor":
        if psutil is None:
            return self

        try:
            self._proc = psutil.Process()
            self._cores = psutil.cpu_count() or 1
            self._t0 = time.monotonic()
            self._cpu0 = self._cpu_s()
            self._proc.cpu_percent(None)  # first call primes the counters
            psutil.cpu_percent(None)
            self._thread = threading.Thread(
                target=self._run, name="resource-monitor", daemon=True
            )
            self._thread.start()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

        return self

    def _cpu_s(self) -> float:
        t = self._proc.cpu_times()

        return t.user + t.system

    def _sample(self) -> None:
        self._peak_rss = max(self._peak_rss, self._proc.memory_info().rss)
        self._peak_cpu = max(self._peak_cpu, self._proc.cpu_percent(None) / self._cores)
        self._machine_cpu_sum += psutil.cpu_percent(None)
        free = psutil.virtual_memory().available
        self._free_min = free if self._free_min is None else min(self._free_min, free)
        self._threads_peak = max(self._threads_peak, self._proc.num_threads())
        self._samples += 1

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._sample()
            except Exception as e:  # never disturb the run
                self.error = f"{type(e).__name__}: {e}"
                return

    def stop(self) -> dict:
        """Stop sampling; the summary (empty if not measured)."""
        if self._thread is None:
            return {}

        self._stop.set()
        self._thread.join(timeout=5)

        try:
            self._sample()  # include the end of the run
            wall = max(time.monotonic() - self._t0, 1e-6)
            cpu_s = self._cpu_s() - self._cpu0
            peak = max(
                self._peak_rss, getattr(self._proc.memory_info(), "peak_wset", 0)
            )

            return {
                "peak_ram_mb": round(peak / _MB),
                "cpu_s": round(cpu_s, 1),
                "avg_cores": round(cpu_s / wall, 2),
                "cpu_pct_avg": round(cpu_s / wall / self._cores * 100, 1),
                "cpu_pct_peak": round(self._peak_cpu, 1),
                "machine_cpu_avg": round(self._machine_cpu_sum / self._samples, 1),
                "free_ram_min_mb": round(self._free_min / _MB),
                "threads_peak": self._threads_peak,
                "cores": self._cores,
            }
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

            return {}


def footer_text(summary: dict, workers: int, error: str | None) -> str:
    """One footer line, e.g. 'peak RAM 412 MB | CPU 96.3 s = 0.71 cores avg (8.9 % of 8
    cores, peak 35.0 %) | machine CPU avg 22.0 %, free RAM min 5120 MB | threads peak 8 |
    workers 6'."""
    if not summary:
        return f"not measured ({error or 'no samples'})"

    s = summary

    return (
        f"peak RAM {s['peak_ram_mb']} MB | CPU {s['cpu_s']} s = {s['avg_cores']} cores avg "
        f"({s['cpu_pct_avg']} % of {s['cores']} cores, peak {s['cpu_pct_peak']} %) | "
        f"machine CPU avg {s['machine_cpu_avg']} %, free RAM min {s['free_ram_min_mb']} MB | "
        f"threads peak {s['threads_peak']} | workers {workers}"
    )
