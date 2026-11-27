"""Internal variable names and how they map to every external naming standard.

Everything inside the pipelines (raw -> QC -> products) uses the internal names below
(snake_case, the same as the AusWaves writer's canonical columns). External names are
only used at the edges:

  aodn      AODN/IMOS variable code -- also the key of qc_config.csv ``parameter``
  matlab    wavebuoy_tools (MATLAB) name -- qc_config.csv ``parameter_matlab`` (cross-check)
  auswaves  header of the AusWaves text_archive CSV column

QC attributes:

  group     QC summary group: the ``<group>_qc`` column summarises the ``<var>_qc`` of the
            group's variables (waves -> QF_waves / WAVE_quality_control, surface_temp ->
            QF_sst / TEMP_quality_control, bottom_temp -> QF_bott_temp, partitions -> not
            published yet)
  circular  directions in degrees (differences wrapped to [-180, 180), circular mean/std)
  anchor    QARTOD waves test 19: if the anchor wave height fails the range test, every
            parameter anchored to it is failed (4) too
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variable:
    name: str
    aodn: str | None
    matlab: str | None
    auswaves: str | None
    group: str
    circular: bool = False
    anchor: str | None = None


WAVES = "waves"
PARTITIONS = "partitions"
SURFACE_TEMP = "surface_temp"
BOTTOM_TEMP = "bottom_temp"

# groups where a missing value of an enabled variable fails the whole row (user decision)
MISSING_FAILS_GROUP = {WAVES, PARTITIONS}

VARIABLES: tuple[Variable, ...] = (
    Variable("hsig", "WSSH", "hs", "Hsig (m)", WAVES, anchor="hsig"),
    Variable("tp", "WPPE", "tp", "Tp (s)", WAVES, anchor="hsig"),
    Variable("tm", "WPFM", "tm", "Tm (s)", WAVES, anchor="hsig"),
    Variable("dp", "WPDI", "dp", "Dp (deg)", WAVES, circular=True, anchor="hsig"),
    Variable("dpspr", "WPDS", "dpspr", "DpSpr (deg)", WAVES, anchor="hsig"),
    Variable("dm", "SSWMD", "dm", "Dm (deg)", WAVES, circular=True, anchor="hsig"),
    Variable("dmspr", "WMDS", "dmspr", "DmSpr (deg)", WAVES, anchor="hsig"),
    Variable("hsig_sea", "WSSHS", "hsSea", "Hsig_sea (m)", PARTITIONS, anchor="hsig_sea"),
    Variable("hsig_swell", "WSSHSW", "hsSwell", "Hsig_swell (m)", PARTITIONS, anchor="hsig_swell"),
    Variable("tm_sea", "WPFMS", "tmSea", "Tm_sea (s)", PARTITIONS, anchor="hsig_sea"),
    Variable("tm_swell", "WPFMSW", "tmSwell", "Tm_swell (s)", PARTITIONS, anchor="hsig_swell"),
    Variable("dm_sea", "SSWMDS", "dmSea", "Dm_sea (deg)", PARTITIONS, circular=True, anchor="hsig_sea"),
    Variable("dm_swell", "SSWMDSW", "dmSwell", "Dm_swell (deg)", PARTITIONS, circular=True, anchor="hsig_swell"),
    Variable("dmspr_sea", None, None, "DmSpr_sea (deg)", PARTITIONS, anchor="hsig_sea"),
    Variable("dmspr_swell", None, None, "DmSpr_swell (deg)", PARTITIONS, anchor="hsig_swell"),
    Variable("sst", "TEMP", "surf_temp", "SST (degC)", SURFACE_TEMP),
    Variable("bott_temp", "TEMP_bottom", "bottom_temp", "Bottom Temp (degC)", BOTTOM_TEMP),
)

BY_NAME: dict[str, Variable] = {v.name: v for v in VARIABLES}
BY_AODN: dict[str, Variable] = {v.aodn: v for v in VARIABLES if v.aodn}


def get(name: str) -> Variable:
    return BY_NAME[name]


def from_aodn(code: str) -> Variable:
    try:
        return BY_AODN[code]
    except KeyError:
        raise KeyError(f"unknown AODN parameter code {code!r} (add it to core/variables.py)") from None
