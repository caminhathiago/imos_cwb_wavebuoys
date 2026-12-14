"""aodn_state/netcdf_products_report.csv: one row per AODN netCDF file (S3 + local, under the
AusWaves prefix; the files themselves are <region>/<site>/aodn_nrt/YYYY/<file>).

Audit trail and delivery log in one: what each monthly file contains (records, time range,
flag counts), its content fingerprint and when it was built / written; the FTP push (later)
fills ``delivered_utc`` / ``delivered_fingerprint`` and only sends files whose fingerprint
differs from the one last delivered.
"""

from __future__ import annotations

import io

import pandas as pd

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.storage import AusWavesStorage, WriteResult

REPORT = paths.aodn_report_relpath()
COLUMNS = [
    "file",
    "region",
    "site",
    "instrument",
    "product",
    "month",
    "records",
    "time_start",
    "time_end",
    "temp_records",
    "wave_qc",
    "temp_qc",
    "watch_circle_qc",
    "qc_flags_missing",
    "deployment_sheet",
    "fingerprint",
    "built_utc",
    "s3_ok",
    "local_ok",
    "delivered_utc",
    "delivered_fingerprint",
]


def load(storage: AusWavesStorage) -> pd.DataFrame:
    content = storage.read_bytes(REPORT)

    if not content:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)

    return df.reindex(columns=COLUMNS, fill_value="")


def upsert(report: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return report

    new = pd.DataFrame(rows).astype(str).reindex(columns=COLUMNS, fill_value="")
    keep = report[~report["file"].isin(new["file"])]
    keep_delivery = (
        report.set_index("file")[["delivered_utc", "delivered_fingerprint"]]
        if not report.empty
        else None
    )

    if keep_delivery is not None:  # delivery columns survive a rebuild
        for c in ("delivered_utc", "delivered_fingerprint"):
            new[c] = new["file"].map(keep_delivery[c]).fillna("")

    return pd.concat([keep, new], ignore_index=True).sort_values(
        ["region", "site", "product", "month"]
    )


def save(storage: AusWavesStorage, report: pd.DataFrame) -> WriteResult:
    buf = io.StringIO()
    report.to_csv(buf, index=False, lineterminator="\n")

    return storage.write_bytes(REPORT, buf.getvalue().encode("utf-8"))


def site_rows(report: pd.DataFrame, site: str, product: str) -> pd.DataFrame:
    return report[(report["site"] == site) & (report["product"] == product)]
