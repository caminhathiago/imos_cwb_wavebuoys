"""AODN -- compare new netCDF products with production files of the same name.

A check for the parallel run (not part of a chain). Every new file under --ours is matched by
file name to a file anywhere under --prod, and compared on:

  structure   variables only in one file, dtype / dimensions, variable attributes;
  globals     attributes only in one file and differing values (time coverage, geospatial
              bounds, date_created and history are skipped -- they follow the data);
  records     times (matched within 1 s) inside the new file's range: new-only / production-only;
  values      max / mean |difference| per variable on matched records (directions circular;
              spectra cell by cell, after checking the frequency axis); values are read
              unmasked, so valid_min / valid_max do not hide data;
  QC flags    agreement and a (new, production) cross-tab per flag variable.

Prints one block per file and a summary; --csv writes one row per file.

Usage: python aodn-compare-production.py --prod DIR [--ours DIR] [-s Site ...] [--month YYYYMM]
                                         [--csv FILE]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd

SKIP_GLOBALS = {
    "date_created",
    "history",
    "time_coverage_start",
    "time_coverage_end",
    "geospatial_lat_min",
    "geospatial_lat_max",
    "geospatial_lon_min",
    "geospatial_lon_max",
}
CIRCULAR = {"WPDI", "SSWMD"}
TIME_TOL_DAYS = 1.0 / 86400
FILL_LIMIT = 1e30


def default_ours() -> Path:
    from wavebuoy_nrt.core.env import load_environment  # .env + .env.<AUSWAVES_ENV>

    load_environment()
    base = os.getenv("AUSWAVES_LOCAL_BASE", "G:/")
    prefix = (os.getenv("AUSWAVES_AWS_S3_PREFIX") or "auswaves/").strip().strip("/")

    return Path(base) / prefix


def site_of(f: Path) -> str:
    """Site folder of a product: <site>/aodn_nrt/YYYY/<file> (else the parent folder)."""
    return f.parents[2].name if f.parent.parent.name == "aodn_nrt" else f.parent.name


def find_products(ours: Path) -> list[Path]:
    """<region>/<site>/aodn_nrt/YYYY/*.nc under the AusWaves local root (a fast glob, the tree
    also holds raw_data / mem_plot); any *.nc below --ours otherwise."""
    files = sorted(ours.glob("*/*/aodn_nrt/*/*.nc"))

    return files or sorted(ours.rglob("*.nc"))


def read_nc(path: Path) -> dict:
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        info = {
            "gattrs": {a: ds.getncattr(a) for a in ds.ncattrs()},
            "vars": {},
            "data": {},
        }

        for name, v in ds.variables.items():
            info["vars"][name] = {
                "dtype": str(v.dtype),
                "dims": v.dimensions,
                "attrs": {a: v.getncattr(a) for a in v.ncattrs()},
            }

            if v.dtype.kind in "fiu":
                x = np.asarray(v[:], dtype=float)
                fill = (
                    v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
                )

                if fill is not None and not np.isnan(fill):
                    x[x == fill] = np.nan

                x[np.abs(x) > FILL_LIMIT] = np.nan
                info["data"][name] = x

    return info


def same(a, b) -> bool:
    try:
        return bool(np.all(np.asarray(a) == np.asarray(b))) or (
            np.asarray(a).dtype.kind == "f"
            and np.asarray(b).dtype.kind == "f"
            and bool(np.all(np.isnan(a) & np.isnan(b)))
        )
    except Exception:
        return str(a) == str(b)


def structure(o: dict, p: dict) -> list[str]:
    out = []
    ov, pv = set(o["vars"]), set(p["vars"])

    if ov - pv:
        out.append(f"variables only new: {sorted(ov - pv)}")

    if pv - ov:
        out.append(f"variables only production: {sorted(pv - ov)}")

    for v in sorted(ov & pv):
        a, b = o["vars"][v], p["vars"][v]

        if (a["dtype"], a["dims"]) != (b["dtype"], b["dims"]):
            out.append(
                f"{v}: new {a['dtype']}{a['dims']} | production {b['dtype']}{b['dims']}"
            )

        ak, bk = set(a["attrs"]), set(b["attrs"])

        if ak ^ bk:
            out.append(
                f"{v} attributes: only new {sorted(ak - bk)} | only production {sorted(bk - ak)}"
            )

        for k in sorted(ak & bk):
            if not same(a["attrs"][k], b["attrs"][k]) or type(
                a["attrs"][k]
            ) is not type(b["attrs"][k]):
                out.append(
                    f"{v}.{k}: new {a['attrs'][k]!r} | production {b['attrs'][k]!r}"
                )

    og, pg = set(o["gattrs"]), set(p["gattrs"])

    if og ^ pg:
        out.append(
            f"global attributes: only new {sorted(og - pg)} | only production {sorted(pg - og)}"
        )

    for k in sorted((og & pg) - SKIP_GLOBALS):
        if not same(o["gattrs"][k], p["gattrs"][k]):
            out.append(
                f"global {k}: new {o['gattrs'][k]!r} | production {p['gattrs'][k]!r}"
            )

    return out


def match_times(
    t_new: np.ndarray, t_prod: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """(matched mask over t_new, index into t_prod, production-only count inside t_new's range)."""

    if len(t_prod) == 0 or len(t_new) == 0:
        return np.zeros(len(t_new), bool), np.zeros(len(t_new), int), 0

    order = np.argsort(t_prod)
    tp = t_prod[order]
    pos = np.clip(np.searchsorted(tp, t_new), 0, len(tp) - 1)
    prev = np.clip(pos - 1, 0, len(tp) - 1)
    best = np.where(np.abs(tp[prev] - t_new) < np.abs(tp[pos] - t_new), prev, pos)
    matched = np.abs(tp[best] - t_new) <= TIME_TOL_DAYS
    in_range = int(
        (
            (tp >= t_new.min() - TIME_TOL_DAYS) & (tp <= t_new.max() + TIME_TOL_DAYS)
        ).sum()
    )

    return matched, order[best], in_range - int(matched.sum())


def values(o: dict, p: dict, qc_tab: dict) -> tuple[list[str], dict]:
    out, row = [], {}

    for tdim in ("TIME", "TIME_TEMP"):
        if tdim not in o["data"] or tdim not in p["data"]:
            continue

        matched, idx, prod_only = match_times(o["data"][tdim], p["data"][tdim])
        row[f"{tdim}_new"], row[f"{tdim}_prod"] = len(o["data"][tdim]), len(
            p["data"][tdim]
        )
        row[f"{tdim}_matched"], row[f"{tdim}_new_only"] = int(matched.sum()), int(
            (~matched).sum()
        )
        row[f"{tdim}_prod_only_in_range"] = prod_only
        out.append(
            f"{tdim}: new {len(o['data'][tdim])}, production {len(p['data'][tdim])}, matched {int(matched.sum())}, "
            f"new-only {int((~matched).sum())}, production-only in range {prod_only}"
        )

        for v, meta in o["vars"].items():
            if (
                meta["dims"][:1] != (tdim,)
                or v == tdim
                or v not in p["data"]
                or v not in o["data"]
            ):
                continue

            a, b = o["data"][v][matched], p["data"][v][idx[matched]]

            if a.ndim == 2:
                fo, fp = o["data"].get("FREQUENCY"), p["data"].get("FREQUENCY")

                if (
                    fo is None
                    or fp is None
                    or fo.shape != fp.shape
                    or not np.allclose(fo, fp, atol=1e-6, equal_nan=True)
                ):
                    out.append(f"{v}: frequency axes differ")
                    row[v] = "frequency axes differ"
                    continue

            both = ~np.isnan(a) & ~np.isnan(b)
            nan_txt = f"NaN new/production {int((np.isnan(a) & ~np.isnan(b)).sum())}/{int((~np.isnan(a) & np.isnan(b)).sum())}"

            if v.endswith("quality_control") or v.endswith("_flag"):
                eq = int((a[both] == b[both]).sum())
                tab = Counter(zip(a[both].astype(int), b[both].astype(int)))
                qc_tab.setdefault(v, Counter()).update(tab)
                out.append(
                    f"{v}: {eq}/{int(both.sum())} equal; (new, production) {dict(sorted(tab.items()))}"
                )
                row[v] = f"{eq}/{int(both.sum())}"
            elif both.any():
                d = np.abs(a[both] - b[both])

                if v in CIRCULAR:
                    d = np.minimum(d, 360 - d)

                out.append(
                    f"{v}: max |d| {d.max():.3g}, mean |d| {d.mean():.3g}, {nan_txt}"
                )
                row[v] = float(d.max())
            else:
                out.append(f"{v}: no overlapping values, {nan_txt}")

    return out, row


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--prod",
        required=True,
        type=Path,
        help="folder with the production netCDFs (searched recursively)",
    )
    p.add_argument(
        "--ours",
        type=Path,
        default=None,
        help="folder with the new netCDFs (default: AUSWAVES_LOCAL_BASE / AusWaves prefix, "
        "products under <region>/<site>/aodn_nrt/YYYY/)",
    )
    p.add_argument(
        "-s", "--sites", nargs="+", default=None, help="site folder names to compare"
    )
    p.add_argument("--month", default=None, help="only files of this month, YYYYMM")
    p.add_argument(
        "--csv", type=Path, default=None, help="write one summary row per file"
    )

    return p.parse_args()


def main() -> int:
    args = parse_args()
    ours = args.ours or default_ours()
    prod_index: dict[str, Path] = {}

    for f in args.prod.rglob("*.nc"):
        prod_index.setdefault(f.name, f)

    files = find_products(ours)

    if args.sites:
        files = [f for f in files if site_of(f) in args.sites]

    if args.month:
        files = [f for f in files if f"_{args.month}01_" in f.name]

    print(
        f"new: {ours} ({len(files)} files) | production: {args.prod} ({len(prod_index)} files)"
    )

    rows, qc_tab, no_prod = [], {}, []

    for f in files:
        prod = prod_index.get(f.name)

        if prod is None:
            no_prod.append(f.name)
            continue

        o, p = read_nc(f), read_nc(prod)
        s_lines = structure(o, p)
        v_lines, row = values(o, p, qc_tab)
        print(f"\n=== {f.parent.name} / {f.name}")

        for line in s_lines + v_lines:
            print(f"  {line}")

        rows.append(
            {
                "site": f.parent.name,
                "file": f.name,
                "production": str(prod),
                "structure_differences": len(s_lines),
                **row,
            }
        )

    print("\n=== summary")
    print(
        f"compared {len(rows)} file(s); no production file for {len(no_prod)}: {no_prod}"
    )

    if rows:
        df = pd.DataFrame(rows)

        for col in ("TIME_new_only", "TIME_prod_only_in_range"):
            if col in df:
                print(f"{col}: {int(df[col].sum())} record(s)")

        num = [
            c
            for c in df.columns
            if c
            in {
                "WSSH",
                "WPPE",
                "WPFM",
                "WPDI",
                "WPDS",
                "SSWMD",
                "WMDS",
                "TEMP",
                "LATITUDE",
                "LONGITUDE",
                "A1",
                "B1",
                "A2",
                "B2",
                "ENERGY",
            }
        ]

        for c in num:
            vals = pd.to_numeric(df[c], errors="coerce")
            print(
                f"{c}: worst max |d| {vals.max():.3g}"
                + (
                    f" ({int(vals.isna().sum())} not comparable)"
                    if vals.isna().any()
                    else ""
                )
            )

    for v, tab in qc_tab.items():
        eq = sum(n for (a, b), n in tab.items() if a == b)
        print(
            f"{v}: {eq}/{sum(tab.values())} equal; (new, production) {dict(sorted(tab.items()))}"
        )

    if args.csv and rows:
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"summary rows written to {args.csv}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
