"""Real-time QC for the AusWaves CSVs -- port of MATLAB ``qaqc_uwa_waves_website.m``.

Flags (QARTOD): 1 = pass, 4 = fail.

Waves (Hs, Tp):
  * range: Hs < 0.01 or Hs > 12 or Tp < 1 or Tp > 25 or NaN -> 4
  * rate of change vs the previous record: |dHs| > 2 or |dTp| > 12 -> 4
Temperature (SST / bottom):
  * range: T < 5 or T > 45 or NaN -> 4
  * rate of change: previous value < 0 (e.g. -9999) -> 4, else |dT| > 2 -> 4

The series passed in must already include the previous records of the 24 h QC window
(from the existing CSVs), sorted by time; the first record has no rate-of-change test.
"""

from __future__ import annotations

import numpy as np

MIN_HS, MAX_HS = 0.01, 12.0
MIN_TP, MAX_TP = 1.0, 25.0
MIN_T, MAX_T = 5.0, 45.0
ROC_HS, ROC_TP, ROC_T = 2.0, 12.0, 2.0

PASS, FAIL = 1, 4


def _arr(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def qc_waves(hsig, tp) -> np.ndarray:
    hs, t = _arr(hsig), _arr(tp)
    with np.errstate(invalid="ignore"):
        bad = (hs < MIN_HS) | (hs > MAX_HS) | (t < MIN_TP) | (t > MAX_TP) | np.isnan(hs) | np.isnan(t)
        if len(hs) > 1:
            roc = (np.abs(np.diff(hs)) > ROC_HS) | (np.abs(np.diff(t)) > ROC_TP)
            bad[1:] |= roc
    return np.where(bad, FAIL, PASS).astype(int)


def qc_temperature(values) -> np.ndarray:
    v = _arr(values)
    with np.errstate(invalid="ignore"):
        bad = (v < MIN_T) | (v > MAX_T) | np.isnan(v)
        if len(v) > 1:
            prev, cur = v[:-1], v[1:]
            roc = np.where(prev < 0, True, np.abs(cur - prev) > ROC_T)
            bad[1:] |= roc
    return np.where(bad, FAIL, PASS).astype(int)
