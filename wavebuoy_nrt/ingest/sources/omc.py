"""OMC International PortWeather API (third-party wave buoys, e.g. the Pilbara Ports buoys).

Same endpoint and credentials (ARDC_OMC_CLIENT_ID / ARDC_OMC_CLIENT_SECRET) as
``wavebuoy_nrt.omc.api.omcApi``; this is a small dedicated client so every request has
a timeout and an empty response is an empty table rather than an exception.

Records come back as columns: ``time`` (ISO, UTC) plus the ``wave_observed`` variables
(hs, tp, tm, mean_direction, peak_direction, *_sea, *_swell, hmax), 15-min resolution.
"""

from __future__ import annotations

import base64
import os

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

TOKEN_URL = "https://auth.omcinternational.com/oauth2/token"
DATA_URL = "https://api.omcinternational.com/portweather/v1/data/{buoy_id}"
RAW_KEYS = ["time"]


class OmcClient:
    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        timeout: int = 60,
    ):
        self._client_id = client_id or os.getenv("ARDC_OMC_CLIENT_ID")
        self._client_secret = client_secret or os.getenv("ARDC_OMC_CLIENT_SECRET")

        if not self._client_id or not self._client_secret:
            raise EnvironmentError(
                "ARDC_OMC_CLIENT_ID / ARDC_OMC_CLIENT_SECRET are not set (see .env)"
            )

        self.timeout = timeout
        self.session = requests.Session()
        self._token = self._get_token()

    def _get_token(self) -> str:
        auth = base64.b64encode(
            f"{self._client_id}:{self._client_secret}".encode()
        ).decode()
        r = self.session.post(
            TOKEN_URL,
            data="grant_type=client_credentials",
            timeout=self.timeout,
            headers={
                "content-type": "application/x-www-form-urlencoded",
                "Authorization": f"Basic {auth}",
            },
        )

        if r.status_code != 200:
            raise RuntimeError(
                f"OMC access token request failed (HTTP {r.status_code}): {r.text[:200]}"
            )

        return r.json()["access_token"]

    def fetch_wave_data(self, buoy_id: str, from_utc: str = "-P1D") -> pd.DataFrame:
        """Observed wave records from ``from_utc`` (ISO 8601 duration or time) to now."""
        r = self.session.get(
            DATA_URL.format(buoy_id=buoy_id),
            params={
                "from_utc": from_utc,
                "to_utc": "now",
                "data_types": "wave_observed",
            },
            headers={
                "Authorization": f"Bearer {self._token}",
                "User-Agent": "CentrePort",
            },
            timeout=self.timeout,
        )

        if r.status_code != 200:
            raise RuntimeError(
                f"OMC data request failed (HTTP {r.status_code}): {r.text[:200]}"
            )

        return tabulate(r.json())


def tabulate(response: list) -> pd.DataFrame:
    """PortWeather JSON -> one row per time step, original variable names."""

    if not response or response[0].get("dimensions", {}).get("time", 0) == 0:
        return pd.DataFrame()

    variables = response[0]["variables"]

    return pd.DataFrame({name: var["data"] for name, var in variables.items()})
