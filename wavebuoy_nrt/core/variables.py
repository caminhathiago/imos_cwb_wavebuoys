"""Internal variable names and how they map to every external naming standard.

Everything inside the pipelines (raw -> QC -> products) uses the internal names below
(snake_case, the same as the AusWaves writer's canonical columns). External names are
only used at the edges:

  aodn      AODN/IMOS variable code -- also the key of qc_config.csv ``parameter``
  matlab    wavebuoy_tools (MATLAB) name -- qc_config.csv ``parameter_matlab`` (cross-check)
  auswaves  header of the AusWaves text_archive CSV column

QC attributes:

  group     QC summary group: the ``<group>_qc`` column summarises the ``<var>_qc`` of the
            group's enabled variables (waves -> QF_waves / WAVE_quality_control,
            surface_temp -> QF_sst / TEMP_quality_control, bottom_temp -> QF_bott_temp,
            sea / swell -> sea_qc / swell_qc, not published yet)
  circular  directions in degrees (differences wrapped to [-180, 180), circular mean/std)

Which parameters fail the whole row when they fail the gross range test is set in the qc
config (``gross_range_fails_row``), not here.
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


WAVES = "waves"
SEA = "sea"
SWELL = "swell"
SURFACE_TEMP = "surface_temp"
BOTTOM_TEMP = "bottom_temp"
GROUPS = (WAVES, SEA, SWELL, SURFACE_TEMP, BOTTOM_TEMP)

# wave groups: a missing value of an enabled variable fails the row (user decision);
# out-of-range non-row-failing parameters are suspect (QARTOD waves test 19)
WAVE_GROUPS = {WAVES, SEA, SWELL}

VARIABLES: tuple[Variable, ...] = (
    Variable("hsig", "WSSH", "hs", "Hsig (m)", WAVES),
    Variable("tp", "WPPE", "tp", "Tp (s)", WAVES),
    Variable("tm", "WPFM", "tm", "Tm (s)", WAVES),
    Variable("dp", "WPDI", "dp", "Dp (deg)", WAVES, circular=True),
    Variable("dpspr", "WPDS", "dpspr", "DpSpr (deg)", WAVES),
    Variable("dm", "SSWMD", "dm", "Dm (deg)", WAVES, circular=True),
    Variable("dmspr", "WMDS", "dmspr", "DmSpr (deg)", WAVES),
    Variable("hsig_sea", "WSSHS", "hsSea", "Hsig_sea (m)", SEA),
    Variable("tm_sea", "WPFMS", "tmSea", "Tm_sea (s)", SEA),
    Variable("dm_sea", "SSWMDS", "dmSea", "Dm_sea (deg)", SEA, circular=True),
    # code: ours (no AODN code)
    Variable("dmspr_sea", "WMDSS", "dmsprSea", "DmSpr_sea (deg)", SEA),
    Variable("hsig_swell", "WSSHSW", "hsSwell", "Hsig_swell (m)", SWELL),
    Variable("tm_swell", "WPFMSW", "tmSwell", "Tm_swell (s)", SWELL),
    Variable("dm_swell", "SSWMDSW", "dmSwell", "Dm_swell (deg)", SWELL, circular=True),
    # code: ours (no AODN code)
    Variable("dmspr_swell", "WMDSSW", "dmsprSwell", "DmSpr_swell (deg)", SWELL),
    Variable("sst", "TEMP", "surf_temp", "SST (degC)", SURFACE_TEMP),
    Variable(
        "bott_temp", "TEMP_bottom", "bottom_temp", "Bottom Temp (degC)", BOTTOM_TEMP
    ),
)

BY_NAME: dict[str, Variable] = {v.name: v for v in VARIABLES}
BY_AODN: dict[str, Variable] = {v.aodn: v for v in VARIABLES if v.aodn}


def get(name: str) -> Variable:
    return BY_NAME[name]


def from_aodn(code: str) -> Variable:
    try:
        return BY_AODN[code]
    except KeyError:
        raise KeyError(
            f"unknown AODN parameter code {code!r} (add it to core/variables.py)"
        ) from None
