"""Sofar API access and tabulation of the raw streams.

The Sofar ``wave-data`` endpoint caps every stream at ``limit`` (100) records per
request, oldest first -- and may return a few less of a truncated stream. ``fetch_wave_data``
makes one combined request and then pages the streams that hit the cap or end more than
TRUNCATION_SLACK before the window, each with only that stream enabled.

Raw tables keep the API's original field names; nested arrays are written in long
format (one row per frequency / per partition) so every file is a plain time series.

Note: a dedicated client is used instead of wavebuoy_nrt.sofar.api.SofarAPI because
the latter has no request timeouts and cannot request streams individually.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.sofarocean.com/api"

# wave-data stream -> include flags that enable it
STREAM_FLAGS: dict[str, tuple[str, ...]] = {
    "waves": ("includeWaves",),
    "wind": ("includeWindData",),
    "surfaceTemp": ("includeSurfaceTempData",),
    "partitionData": ("includePartitionData",),
    "frequencyData": ("includeFrequencyData", "includeDirectionalMoments"),
    "barometerData": ("includeBarometerData",),
}
ALL_FLAGS = sorted({f for flags in STREAM_FLAGS.values() for f in flags})

# de-duplication keys of every raw table (within one processing_source)
RAW_KEYS: dict[str, list[str]] = {
    "waves": ["timestamp"],
    "wind": ["timestamp"],
    "surfaceTemp": ["timestamp"],
    "barometerData": ["timestamp", "data_type_name"],
    "partitionData": ["timestamp", "partition"],
    "frequencyData": ["timestamp", "frequency"],
    "sensorData": ["timestamp", "sensorPosition", "data_type_name"],
    "system": ["reported_at"],
}
MAX_PAGES = 500
# a stream whose last record is older than (window end - this) is paged further
TRUNCATION_SLACK = timedelta(hours=1)
SENSOR_CHUNK = timedelta(days=7)


class SofarAPIError(RuntimeError):
    def __init__(self, endpoint: str, status: int, text: str):
        super().__init__(f"Sofar {endpoint} HTTP {status}: {text[:200]}")
        self.status = status


# HTTP statuses retried by SofarClient._get (rate limit / temporary server errors), and
# the waits between attempts (seconds; Retry-After wins, capped at RETRY_AFTER_MAX)
RETRY_STATUS = {429, 502, 503, 504}
RETRY_BACKOFF = (2, 5, 15)
RETRY_AFTER_MAX = 60


def _retry_after(response) -> float | None:
    try:
        return min(float(response.headers.get("Retry-After")), RETRY_AFTER_MAX)
    except (TypeError, ValueError):
        return None


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


class SofarClient:

    def __init__(self, token: str, timeout: int = 60):
        self._session = requests.Session()
        self._session.headers.update({"token": token})
        self.timeout = timeout

    def _get(self, endpoint: str, params: dict) -> dict:
        """GET with retries on rate limiting / temporary server errors (RETRY_STATUS):
        wait Retry-After if the API sends it, else RETRY_BACKOFF[i] seconds."""

        for attempt in range(len(RETRY_BACKOFF) + 1):
            response = self._session.get(
                f"{BASE_URL}/{endpoint}", params=params, timeout=self.timeout
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code not in RETRY_STATUS or attempt == len(
                RETRY_BACKOFF
            ):
                break

            wait = _retry_after(response) or RETRY_BACKOFF[attempt]
            logger.info(
                f"Sofar {endpoint} HTTP {response.status_code}; retry "
                f"{attempt + 1}/{len(RETRY_BACKOFF)} in {wait:g} s"
            )
            time.sleep(wait)

        raise SofarAPIError(endpoint, response.status_code, response.text)

    def _wave_data(
        self, spotter_id: str, start: datetime | str, end: datetime, streams: list[str]
    ) -> dict:
        enabled = {f for s in streams for f in STREAM_FLAGS[s]}
        params = {
            "spotterId": spotter_id,
            "startDate": start if isinstance(start, str) else _iso(start),
            "endDate": _iso(end),
            "processingSources": "all",
            "includeTrack": "false",
            "limit": "500",
        }
        params.update({flag: str(flag in enabled).lower() for flag in ALL_FLAGS})

        return self._get("wave-data", params)["data"]

    def fetch_wave_data(
        self, spotter_id: str, start: datetime, end: datetime
    ) -> dict[str, list[dict]]:
        """All wave-data streams between ``start`` and ``end`` (UTC), paginated per stream."""
        first = self._wave_data(spotter_id, start, end, list(STREAM_FLAGS))
        limit = int(first.get("limit") or 100)
        out = {s: list(first.get(s) or []) for s in STREAM_FLAGS}
        horizon = _iso(end - TRUNCATION_SLACK)

        for stream in STREAM_FLAGS:
            records = out[stream]
            page_len, page_limit, pages = len(records), limit, 1

            # truncated: a full page, or one that ends before the window does (the API can
            # return fewer than `limit` records of a truncated stream, e.g. 96 of 100 waves
            # in an all-streams request) -> continue from its last timestamp (startDate is
            # inclusive, so boundary records repeat; they are de-duplicated on merge)
            while page_len >= page_limit or (
                page_len and records[-1]["timestamp"] < horizon
            ):
                cursor = records[-1]["timestamp"]
                response = self._wave_data(spotter_id, cursor, end, [stream])
                page = response.get(stream) or []
                page_limit = int(response.get("limit") or limit)
                pages += 1
                page_len = len(page)

                if not page or page[-1]["timestamp"] <= cursor:
                    if page_len >= page_limit:  # a full page that does not advance
                        logger.warning(
                            "pagination of %s stuck at %s for %s",
                            stream,
                            cursor,
                            spotter_id,
                        )

                    break  # nothing newer: the stream really ends here

                records.extend(page)

                if pages > MAX_PAGES:
                    raise RuntimeError(f"too many pages for {stream} ({spotter_id})")

            logger.debug(
                "%s %s: %d records in %d page(s)",
                spotter_id,
                stream,
                len(records),
                pages,
            )

        return out

    def fetch_sensor_data(
        self, spotter_id: str, start: datetime, end: datetime
    ) -> list[dict]:
        """Smart-mooring sensor data (no processing_source), requested in 7-day chunks."""
        records: list[dict] = []
        chunk_start = start

        while chunk_start < end:
            chunk_end = min(chunk_start + SENSOR_CHUNK, end)
            data = (
                self._get(
                    "sensor-data",
                    {
                        "spotterId": spotter_id,
                        "startDate": _iso(chunk_start),
                        "endDate": _iso(chunk_end),
                    },
                ).get("data")
                or []
            )
            records.extend(data)
            chunk_start = chunk_end

        return records

    def fetch_latest(self, spotter_id: str) -> dict:
        return self._get("latest-data", {"spotterId": spotter_id}).get("data") or {}


# ---------------------------------------------------------------------------
# tabulation (original field names preserved)
# ---------------------------------------------------------------------------


def tabulate_stream(stream: str, records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()

    if stream == "frequencyData":
        rows = []

        for r in records:
            arrays = {k: v for k, v in r.items() if isinstance(v, list)}
            scalars = {k: v for k, v in r.items() if not isinstance(v, list)}
            n = len(arrays.get("frequency", []))

            for i in range(n):
                row = dict(scalars)
                row.update(
                    {k: (v[i] if i < len(v) else None) for k, v in arrays.items()}
                )
                rows.append(row)

        df = pd.DataFrame(rows)
        lead = ["timestamp", "frequency"]

    elif stream == "partitionData":
        rows = []

        for r in records:
            scalars = {k: v for k, v in r.items() if k != "partitions"}

            for i, p in enumerate(r.get("partitions") or []):
                row = dict(scalars)
                row["partition"] = i
                row.update(p)
                rows.append(row)

        df = pd.DataFrame(rows)
        lead = ["timestamp", "partition"]

    else:
        df = pd.DataFrame(records)
        lead = ["timestamp"]

    cols = [c for c in lead if c in df.columns] + [
        c for c in df.columns if c not in lead
    ]

    return df[cols]


def system_snapshot(latest: dict, fetched_at: datetime) -> pd.DataFrame:
    """One-row table with every scalar field of ``latest-data`` (battery, humidity, ...).

    ``reported_at`` is the newest timestamp in the payload (track/waves): the best
    available proxy for when Sofar received these values (they carry no timestamp).
    """

    if not latest:
        return pd.DataFrame()

    timestamps = [
        item.get("timestamp")
        for key in ("track", "waves", "frequencyData")
        for item in (latest.get(key) or [])
        if isinstance(item, dict) and item.get("timestamp")
    ]
    row = {
        "reported_at": max(timestamps) if timestamps else None,
        "fetched_at": _iso(fetched_at),
    }
    row.update({k: v for k, v in latest.items() if not isinstance(v, (list, dict))})

    return pd.DataFrame([row])
