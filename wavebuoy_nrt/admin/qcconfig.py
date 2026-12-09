"""qc_config.csv in AusWaves Admin: read a config, compare, and add a tweaked copy.

One config (``config_id``) = one row per parameter (+ the WATCH_CIRCLE row), shared by
every site whose buoys_metadata ``qc_config_id`` points to it. A config is never changed
in place: tweaks for a site become a new config (next id, own description), unless the
tweaked values equal an existing config, which is then reused.

New configs are checked with the QC pipeline's own loader (qc.load_qc_config), so the
admin tool cannot write a config the QC step would reject.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from wavebuoy_nrt.admin.csvtable import CsvTable
from wavebuoy_nrt.admin.fields import FIELDS, Field, number

KEY = "id"  # unique row id of the file
WATCH_CIRCLE = "WATCH_CIRCLE"


@dataclass(frozen=True)
class Group:
    title: str
    fields: tuple[Field, ...]


def _num(column: str, label: str, help_: str, minimum: float | None = None) -> Field:
    return Field(column, label, "float", help_, minimum)


# parameter rows: the columns shown (and compared), grouped by test
PARAMETER_GROUPS: tuple[Group, ...] = (
    Group(
        "Gross range",
        (
            _num("gross_range_fail_min", "fail min", "below -> fail (4)"),
            _num("gross_range_fail_max", "fail max", "above -> fail (4)"),
            _num("gross_range_suspect_min", "suspect min", "below -> suspect (3)"),
            _num("gross_range_suspect_max", "suspect max", "above -> suspect (3)"),
            Field(
                "gross_range_fails_row",
                "fails row",
                "flag",
                "1: a gross-range fail fails every parameter of the group (waves/sea/swell)",
            ),
        ),
    ),
    Group(
        "Rate of change",
        (_num("rate_of_change_threshold", "max step", "|x(n) - x(n-1)| above", 0),),
    ),
    Group(
        "Spike",
        (
            _num("spike_test_roc", "fail", "spike size above -> fail (4)", 0),
            _num("spike_test_suspect", "suspect", "spike size above -> suspect (3)", 0),
        ),
    ),
    Group(
        "Mean +- std",
        (
            _num("mean_std_std", "N std", "outside mean +- N std -> suspect (3)", 0),
            _num("mean_std_time_window", "window (h)", "trailing window, hours", 0),
        ),
    ),
    Group(
        "Flat line (NRT)",
        (
            _num("flat_line_suspect_time_nrt", "suspect (h)", "unchanged for -> 3", 0),
            _num("flat_line_fail_time_nrt", "fail (h)", "unchanged for -> 4", 0),
            _num("flat_line_tol_nrt", "tolerance", "change below = unchanged", 0),
        ),
    ),
    Group(
        "Flat line (delayed mode)",
        (
            _num(
                "flat_line_suspect_time_dm",
                "suspect",
                "delayed mode (not used in NRT)",
                0,
            ),
            _num("flat_line_fail_time_dm", "fail", "delayed mode (not used in NRT)", 0),
            _num("flat_line_tol_dm", "tolerance", "delayed mode (not used in NRT)", 0),
        ),
    ),
)

ENABLE = Field(
    "enable_checks", "QC on", "flag", "enable_checks: 0 = not quality controlled"
)

WATCH_CIRCLE_FIELDS: tuple[Field, ...] = (
    Field(
        "watch_circle_use_search_rad",
        "use search_rad",
        "flag",
        "1: radius = buoys_metadata search_rad when set",
    ),
    _num("watch_circle_mainline_factor", "mainline factor", "m x depth", 0),
    _num("watch_circle_catenary_m", "catenary (m)", "added to the radius", 0),
    _num("watch_circle_error_m", "GPS error (m)", "added to the radius", 0),
    _num("watch_circle_fail_factor", "fail factor", "> factor x radius -> fail (4)", 0),
)

PARAMETER_FIELDS: tuple[Field, ...] = (ENABLE,) + tuple(
    f for g in PARAMETER_GROUPS for f in g.fields
)
ALL_FIELDS = {f.column: f for f in PARAMETER_FIELDS + WATCH_CIRCLE_FIELDS}
FIELDS["qc"].update(ALL_FIELDS)


def _norm(fld: Field, cell: str):
    """Comparable value of a cell (15 == 15.0; blank == NaN; flags 0/1)."""
    if fld.kind == "flag":
        value = number(cell)
        return 1 if value else 0

    return number(cell)


def config_ids(table: CsvTable) -> list[int]:
    ids = set()

    for key in table.keys():
        value = number(table.get(key, "config_id"))

        if value is not None:
            ids.add(int(value))

    return sorted(ids)


def row_keys(table: CsvTable, config_id: int) -> list[str]:
    """Row ids of a config, in file order."""
    return [k for k in table.keys() if number(table.get(k, "config_id")) == config_id]


def description(table: CsvTable, config_id: int) -> str:
    keys = row_keys(table, config_id)
    return table.get(keys[0], "description") if keys else ""


def values(table: CsvTable, config_id: int) -> dict[str, dict[str, str]]:
    """{parameter code: {column: cell}} of a config (all columns of the file)."""
    return {table.get(k, "parameter"): table.row(k) for k in row_keys(table, config_id)}


def signature(cells: dict[str, dict[str, str]]) -> dict:
    """What makes two configs equal: the editable values of every parameter."""
    out = {}

    for code, row in cells.items():
        fields = (
            WATCH_CIRCLE_FIELDS + (ENABLE,)
            if code == WATCH_CIRCLE
            else PARAMETER_FIELDS
        )
        out[code] = tuple(_norm(f, row.get(f.column, "")) for f in fields)

    return out


def find_equal(table: CsvTable, cells: dict[str, dict[str, str]]) -> int | None:
    """An existing config with exactly these values, or None."""
    target = signature(cells)

    for cid in config_ids(table):
        if signature(values(table, cid)) == target:
            return cid

    return None


def add_config(table: CsvTable, cells: dict[str, dict[str, str]], text: str) -> int:
    """Append a config (next config_id, next row ids); returns its config_id."""
    ids = [number(table.get(k, KEY)) for k in table.keys()]
    next_row = int(max([i for i in ids if i is not None] + [0])) + 1
    new_id = max(config_ids(table) + [0]) + 1

    for code, row in cells.items():
        new_row = dict(row)
        new_row.update({"config_id": str(new_id), "description": text})
        table.add_row(str(next_row), new_row)
        next_row += 1

    return new_id


def remove_config(table: CsvTable, config_id: int) -> None:
    for key in row_keys(table, config_id):
        table.delete_row(key)


def validate(table: CsvTable, config_id: int) -> str | None:
    """Error from the QC pipeline's own loader for this config, or None."""
    from wavebuoy_nrt.qc import qc

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "qc_config.csv"
        path.write_bytes(table.content())

        try:
            # __wrapped__: the uncached function (the cache is keyed by path)
            qc.load_qc_config.__wrapped__(path, config_id)
        except Exception as e:
            return str(e).replace(str(path), "qc_config")

    return None
