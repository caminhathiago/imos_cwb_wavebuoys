"""Buoy alerts (sent by scripts/nrt/auswaves/auswaves-alerts.py).

* Transmission gap and out-of-radius: ported from MATLAB
  ``spotter_buoy_search_radius_and_alert.m`` -- same subject/body text, same
  ``num2str`` number formatting, one email per recipient, sent on *every* run
  while the condition holds. (The Datawell variant now uses the site name
  instead of MATLAB's hard-coded "Development site".)
* Daily health summary (Spotter only): once a day, at 10:00 AWST, the 24 h of system
  records up to then (raw_data/system, about one per hour) -> one email per buoy when the
  internal humidity max or mean is >= 70 % and / or the battery voltage min or mean is
  <= 3.8 V; nothing wrong -> no email.

Alerts are only sent for sites with ``send_alert_emails == 1`` and that alert's
``alert_<kind>`` column on (geofence / time_gap / battery / humidity; blank = on), and
for humidity / battery the .env switch AUSWAVES_ALERT_HUMIDITY / AUSWAVES_ALERT_BATTERY
not 0; an alert switched off is still checked and logged. The out-of-radius check needs a
geofence (``Site.has_geofence``: search_rad > 0 and a deployment position), so
drifters (search_rad blank) are not judged. Recipients come from
``alert_emails`` in buoys_metadata.csv, else AUSWAVES_ALERT_FALLBACK_EMAILS.
Testing: AUSWAVES_ALERT_OVERRIDE_EMAILS (if set; ';' or ',' separated) replaces the
recipients of every site; which alerts are sent still follows buoys_metadata.csv.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd
from pyproj import Geod

from wavebuoy_nrt.core.mail import send_email
from wavebuoy_nrt.core.metadata import Site

logger = logging.getLogger(__name__)

HUMIDITY_THRESHOLD = 70.0  # % (alert when the 24 h max or mean is >=)
BATTERY_THRESHOLD = 3.8  # V (alert when the 24 h min or mean is <=)
HEALTH_SUMMARY_HOUR = 10  # daily health summary at 10:00 AWST (24 h up to then)
HEALTH_SUMMARY_TZ = "Australia/Perth"

_GEOD = Geod(ellps="WGS84")


def matlab_num2str(x: float, precision: int | None = None) -> str:
    """MATLAB ``num2str(x)`` / ``num2str(x, precision)`` for a real scalar."""
    x = float(x)

    if precision is not None:
        return f"%.{precision}g" % x

    if math.isnan(x):
        return "NaN"

    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"

    if x.is_integer():
        return "%d" % x

    digits = max(math.floor(math.log10(abs(x))) + 5, 5)

    return f"%.{digits}g" % x


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Geodesic distance on the WGS84 ellipsoid (MATLAB distance(..., wgs84Ellipsoid))."""
    _, _, dist = _GEOD.inv(lon1, lat1, lon2, lat2)

    return float(dist)


@dataclass
class AlertResult:
    kind: str
    triggered: bool
    sent_to: list[str]
    detail: str = ""


@dataclass
class AlertOutcome:
    """What the alert step of one site did, for the status line."""

    newest_time: object = None  # newest data time used for the time-gap alert
    notes: list[str] = field(default_factory=list)
    failed: bool = False

    def run(self, log, fn, *args) -> None:
        """Call an alert function; record triggered alerts; an exception is logged, not raised."""

        try:
            self.add(fn(*args))
        except Exception as e:
            self.failed = True
            log.error(f"{fn.__name__} failed: {type(e).__name__}: {e}", exc_info=True)

    def add(self, res) -> None:
        """Record the triggered alerts of one or more AlertResults."""
        for r in res if isinstance(res, list) else [res]:
            if r.triggered:
                self.notes.append(f"{r.kind}({r.detail}; sent {len(r.sent_to)})")

    @property
    def summary(self) -> str:
        return ("alerts: " + ", ".join(self.notes)) if self.notes else ""


def _send_each(site: Site, subject: str, body: str) -> list[str]:
    """MATLAB sends one email per recipient; failures propagate to the caller."""
    sent = []

    for address in site.alert_recipients:
        send_email([address], subject, body)
        sent.append(address)

    return sent


def time_gap_alert(
    site: Site, last_data_time: datetime, now_utc: datetime, send: bool = True
) -> AlertResult:
    """Alert when the latest data is older than ``time_cutoff`` hours."""
    dt_hours = (now_utc - last_data_time).total_seconds() / 3600

    if dt_hours <= site.time_cutoff:
        return AlertResult("time_gap", False, [], f"last data {dt_hours:.2f} h ago")

    subject = f"{site.name} buoy data >{matlab_num2str(site.time_cutoff)} hrs old"
    body = f"{site.name} buoy data last reported {matlab_num2str(dt_hours)}  hrs ago"
    on = site.alert_on("time_gap")
    sent = _send_each(site, subject, body) if (send and on) else []
    detail = f"last data {dt_hours:.2f} h ago" + ("" if on else "; email off")

    return AlertResult("time_gap", True, sent, detail)


def radius_alert(site: Site, lat: float, lon: float, send: bool = True) -> AlertResult:
    """Alert when the latest position is further than ``search_rad`` metres from
    deployment; not judged without a geofence (drifters: search_rad blank)."""
    if not site.has_geofence:
        return AlertResult("radius", False, [], "no geofence")

    dist = distance_m(site.deploy_lat, site.deploy_lon, lat, lon)

    if dist <= site.search_rad:
        return AlertResult("radius", False, [], f"{dist:.1f} m from deployment")

    subject = f"{site.name} buoy out of radius"
    body = (
        f"{site.name} buoy is {matlab_num2str(dist)} m from deployment location. "
        f"Current position is Lat={matlab_num2str(lat, 9)} Long={matlab_num2str(lon, 9)}."
    )
    on = site.alert_on("geofence")
    sent = _send_each(site, subject, body) if (send and on) else []
    detail = f"{dist:.1f} m from deployment" + ("" if on else "; email off")

    return AlertResult("radius", True, sent, detail)


# =============================================================================
# daily health summary (Sofar system data: humidity / battery)
# =============================================================================


def health_window(now_utc: datetime) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """The latest summary window: the 24 h up to HEALTH_SUMMARY_HOUR (AWST) today, or
    yesterday before that hour. Returns (start_utc, end_utc, summary date YYYY-MM-DD).
    """
    local = pd.Timestamp(now_utc).tz_convert(HEALTH_SUMMARY_TZ)
    end = local.normalize() + pd.Timedelta(hours=HEALTH_SUMMARY_HOUR)

    if local < end:
        end -= pd.Timedelta(days=1)

    end_utc = end.tz_convert("UTC")

    return end_utc - pd.Timedelta(hours=24), end_utc, f"{end:%Y-%m-%d}"


@dataclass
class HealthStats:
    """24 h statistics of one buoy's system records (NaN when no value)."""

    readings: int
    last_reported: pd.Timestamp | None
    humidity_mean: float
    humidity_min: float
    humidity_max: float
    humidity_n: int
    battery_mean: float
    battery_min: float
    battery_max: float
    battery_n: int

    @classmethod
    def from_records(cls, df: pd.DataFrame) -> "HealthStats":
        h, b = df["humidity"].dropna(), df["battery_voltage"].dropna()

        def _f(s, how):
            return float(getattr(s, how)()) if len(s) else math.nan

        return cls(
            readings=len(df),
            last_reported=df["reported_at"].max() if len(df) else None,
            humidity_mean=_f(h, "mean"),
            humidity_min=_f(h, "min"),
            humidity_max=_f(h, "max"),
            humidity_n=len(h),
            battery_mean=_f(b, "mean"),
            battery_min=_f(b, "min"),
            battery_max=_f(b, "max"),
            battery_n=len(b),
        )

    @property
    def humidity_problem(self) -> bool:
        """24 h maximum or mean >= HUMIDITY_THRESHOLD (NaN never triggers)."""
        return (
            self.humidity_max >= HUMIDITY_THRESHOLD
            or self.humidity_mean >= HUMIDITY_THRESHOLD
        )

    @property
    def battery_problem(self) -> bool:
        """24 h minimum or mean <= BATTERY_THRESHOLD (NaN never triggers)."""
        return (
            self.battery_min <= BATTERY_THRESHOLD
            or self.battery_mean <= BATTERY_THRESHOLD
        )

    def text(self, kind: str) -> str:
        if kind == "humidity":
            return (
                f"mean {self.humidity_mean:.1f} %, min {self.humidity_min:.1f} %, "
                f"max {self.humidity_max:.1f} % ({self.humidity_n} readings)"
            )

        return (
            f"mean {self.battery_mean:.2f} V, min {self.battery_min:.2f} V, "
            f"max {self.battery_max:.2f} V ({self.battery_n} readings)"
        )


# what triggered, as written in the subject and body (only the triggered ones are listed)
_HEALTH_LABELS = {
    "humidity": f"internal humidity > {matlab_num2str(HUMIDITY_THRESHOLD)}%",
    "battery": f"battery < {matlab_num2str(BATTERY_THRESHOLD)}V",
}


def health_summary_alert(
    site: Site,
    stats: HealthStats,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    send: bool = True,
) -> list[AlertResult]:
    """One email for the buoy listing every 24 h problem (humidity / battery) whose alert
    is on; no problem -> no email. One AlertResult per problem."""
    problems = [
        k
        for k, bad in (
            ("humidity", stats.humidity_problem),
            ("battery", stats.battery_problem),
        )
        if bad
    ]
    emailed = [k for k in problems if site.alert_on(k)]
    results = [
        AlertResult(
            k, True, [], f"{stats.text(k)}; not sent ({site.alert_off_reason(k)})"
        )
        for k in problems
        if k not in emailed
    ]

    if not emailed:
        return results

    start, end = (
        t.tz_convert(HEALTH_SUMMARY_TZ).strftime("%Y-%m-%d %H:%M")
        for t in (start_utc, end_utc)
    )
    subject = (
        f"{site.name} health: "
        + ", ".join(_HEALTH_LABELS[k] for k in emailed)
        + f" (24 h to {end} AWST)"
    )
    lines = [
        f"{site.name} daily health summary, 24 h from {start} to {end} AWST "
        f"({stats.readings} system reports, last reported "
        f"{stats.last_reported:%Y-%m-%d %H:%M} UTC).",
        "",
    ]

    for k in emailed:
        label = _HEALTH_LABELS[k]
        lines.append(f"{label[0].upper()}{label[1:]}: {stats.text(k)}")

    sent = _send_each(site, subject, "\n".join(lines)) if send else []
    detail = "sent" if send else "not sent (--no-email)"

    return results + [
        AlertResult(k, True, sent, f"{stats.text(k)}; {detail}") for k in emailed
    ]
