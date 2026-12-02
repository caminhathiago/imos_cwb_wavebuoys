"""Read back the AusWaves text_archive daily CSVs (continuity, QC window, merging)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from wavebuoy_nrt.auswaves import writer
from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.ingest.archive import DEFAULT_MONTHS_BACK, recent_daily_files


def read_text_archive_day(
    storage: AusWavesStorage, region: str, site: str, day: date
) -> tuple[bytes | None, pd.DataFrame]:
    content = storage.read_bytes(paths.text_archive_relpath(region, site, day))

    if not content:
        return None, pd.DataFrame()

    return content, writer.read_auswaves_csv(content)


def latest_text_archive_time(
    storage: AusWavesStorage,
    region: str,
    site: str,
    today: date,
    months_back: int = DEFAULT_MONTHS_BACK,
) -> pd.Timestamp | None:
    files = recent_daily_files(
        storage, paths.text_archive_dir(region, site), today, months_back
    )

    for rp in reversed(files):
        content = storage.read_bytes(rp)

        if not content:
            continue

        df = writer.read_auswaves_csv(content)

        if not df.empty:
            return df["time"].max()

    return None
