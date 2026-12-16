"""Command-line options shared by the AusWaves scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wavebuoy_nrt.core import paths
from wavebuoy_nrt.core.env import ENVIRONMENTS
from wavebuoy_nrt.aws.s3 import AusWavesS3
from wavebuoy_nrt.core.storage import AusWavesStorage


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--env",
        choices=ENVIRONMENTS,
        default=None,
        help="test / prod settings (.env + .env.<env>); default AUSWAVES_ENV "
        "(applied when the package loads, see core/env.py)",
    )
    p.add_argument(
        "-s",
        "--sites",
        nargs="+",
        default=None,
        help="only process these sites (names as in buoys_metadata.csv)",
    )
    p.add_argument(
        "-m",
        "--metadata-file",
        default=None,
        help="buoys_metadata.csv to use (default: METADATA_PATH/buoys_metadata.csv)",
    )
    p.add_argument(
        "--local-base",
        default=None,
        help="override AUSWAVES_LOCAL_BASE (e.g. a scratch folder for testing)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="no S3 at all: read and write only the local tree under --local-base",
    )
    p.add_argument(
        "--no-email",
        action="store_true",
        help="do not send any email (buoy alerts or ops emails); still logged",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="sites processed at the same time (scripts that support it: sofar-raw, "
        "sofar-proc, qc, aodn-netcdf); default AUSWAVES_WORKERS_<SCRIPT>, else AUSWAVES_WORKERS, else 1",
    )

    return p


def parse_utc(value: str | None) -> pd.Timestamp | None:
    """ISO string -> UTC timestamp (naive values are taken as UTC); None stays None."""

    if not value:
        return None

    ts = pd.Timestamp(value)

    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def local_root(args) -> Path:
    return paths.get_local_root(args.local_base)


def make_storage(args) -> AusWavesStorage:
    return AusWavesStorage(
        s3=None if args.dry_run else AusWavesS3(), local_root=local_root(args)
    )
