"""Buoy alerts (sent by scripts/nrt/auswaves/auswaves-alerts.py).

* Transmission gap and out-of-radius: ported from MATLAB
  ``spotter_buoy_search_radius_and_alert.m`` -- same subject/body text, same
  ``num2str`` number formatting, one email per recipient, sent on *every* run
  while the condition holds. (The Datawell variant now uses the site name
  instead of MATLAB's hard-coded "Development site".)
* System (Spotter only): internal humidity >= 70 % and battery voltage <= 3.8 V,
  under the "three emails, then mute 7 days" rule.

Alerts are only sent for sites with ``send_alert_emails == 1`` and that alert's
``alert_<kind>`` column on (geofence / time_gap / battery / humidity; blank = on);
an alert switched off is still checked and logged. The out-of-radius check needs a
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

from pyproj import Geod

from wavebuoy_nrt.core.mail import send_email
from wavebuoy_nrt.core.metadata import Site
from wavebuoy_nrt.core.mute import MuteState

logger = logging.getLogger(__name__)

HUMIDITY_THRESHOLD = 70.0  # % (alert when >=)
BATTERY_THRESHOLD = 3.8  # V (alert when <=)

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
            res = fn(*args)

            for r in (res if isinstance(res, list) else [res]):
                if r.triggered:
                    self.notes.append(f"{r.kind}({r.detail}; sent {len(r.sent_to)})")
        except Exception as e:
            self.failed = True
            log.error(f"{fn.__name__} failed: {type(e).__name__}: {e}", exc_info=True)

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


def system_alerts(
    site: Site,
    humidity: float | None,
    battery_voltage: float | None,
    reported_at: str,
    state: MuteState,
    now_utc: datetime,
    send: bool = True,
) -> list[AlertResult]:
    """Humidity / battery alerts under the three-emails-then-mute rule."""
    checks = []

    if (
        humidity is not None
        and not math.isnan(humidity)
        and humidity >= HUMIDITY_THRESHOLD
    ):
        checks.append(
            (
                "humidity",
                f"{site.name} buoy internal humidity ≥{matlab_num2str(HUMIDITY_THRESHOLD)}%",
                f"{site.name} buoy internal humidity is {matlab_num2str(humidity)}% (last reported {reported_at} UTC).",
            )
        )

    if (
        battery_voltage is not None
        and not math.isnan(battery_voltage)
        and battery_voltage <= BATTERY_THRESHOLD
    ):
        checks.append(
            (
                "battery",
                f"{site.name} buoy battery voltage ≤{matlab_num2str(BATTERY_THRESHOLD)} V",
                f"{site.name} buoy battery voltage is {matlab_num2str(battery_voltage)} V (last reported {reported_at} UTC).",
            )
        )

    results = []

    for kind, subject, body in checks:
        key = f"{site.name}|{kind}"

        if not site.alert_on(kind):
            off = f"alert_{kind}=0" if site.alerts_enabled else "send_alert_emails=0"
            results.append(AlertResult(kind, True, [], f"not sent ({off})"))
            continue

        if not state.should_send(key, now_utc):
            results.append(AlertResult(kind, True, [], "muted (3-email rule)"))
            continue

        sent = []

        if send:
            sent = _send_each(site, subject, body)
            muted = state.record_sent(key, now_utc)
            detail = "sent; now muted for 7 days" if muted else "sent"
        else:
            detail = "not sent (dry run)"

        results.append(AlertResult(kind, True, sent, detail))

    return results
