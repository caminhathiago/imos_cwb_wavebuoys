"""An editing session: buoys_metadata.csv + every buoys_<region>.csv (+ qc_config.csv;
regional_metadata.csv read only), the pending changes, checks, and the save.

Rules:
  * a cell set back to its loaded value is no longer a change (and keeps its exact text);
  * moored buoys (website ``drifting`` = 0): the website Latitude / Longitude follow
    DeployLat / DeployLon (4 decimals); drifters keep the publisher's live position;
  * save: refused while a chain is running; every changed file is checked for changes since
    it was loaded before anything is written; each file is backed up, then written; every
    changed cell goes to admin_history/changelog.csv;
  * operating institution: ``operating_institution_id`` must be a row of
    regional_metadata.csv, a co-invest site cannot use the IMOS row, and a site with
    process_aodn = 1 needs a complete row to take its AODN attributes from (the IMOS row
    when national); checked when one of those cells changes, and on added rows.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from wavebuoy_nrt.auswaves.buoys_csv import read_states
from wavebuoy_nrt.core import paths, regions
from wavebuoy_nrt.core.chains import AUSWAVES_CHAIN, running_chains
from wavebuoy_nrt.core.metadata import (
    FUNDING_COINVEST,
    FUNDING_COLUMN,
    FUNDING_NATIONAL,
    FUNDING_VALUES,
    NATIONAL_OI_ID,
    OI_ID_COLUMN,
    REGIONAL_REQUIRED,
)
from wavebuoy_nrt.core.storage import AusWavesStorage
from wavebuoy_nrt.admin import qcconfig
from wavebuoy_nrt.admin.csvtable import CsvTable
from wavebuoy_nrt.admin.fields import (
    FIELDS,
    WEBSITE_POSITION,
    check,
    flag,
    format_number,
    is_empty,
    number,
    same,
)
from wavebuoy_nrt.admin.stores import (
    AusWavesFileStore,
    Conflict,
    LocalFileStore,
    append_changelog,
)

logger = logging.getLogger(__name__)

METADATA = "metadata"
QC = "qc"
REGIONAL = "regional"  # regional_metadata.csv (read only)
OI_CHECKED = (OI_ID_COLUMN, FUNDING_COLUMN, "process_aodn")  # see oi_problem
ROW = "(row)"  # Change.column of an added / removed row
NAME = re.compile(r"^[A-Za-z0-9_-]+$")
SITE_TYPES = ("sofar", "omc", "datawell", "ecm")


@dataclass
class Document:
    """One file: what was loaded, and the edited copy."""

    file: str  # "metadata", "qc", "regional" or a region folder (wawaves, ...)
    kind: str  # "metadata" | "website" | "qc" | "regional"
    key_column: str
    store: LocalFileStore | AusWavesFileStore
    loaded: bytes = b""
    original: CsvTable | None = None
    table: CsvTable | None = None
    error: str = ""

    def load(self) -> None:
        try:
            self.loaded = self.store.load()
            self.original = CsvTable(self.loaded, self.key_column)
            self.table = CsvTable(self.loaded, self.key_column)
            self.error = ""
        except Exception as e:
            self.original = self.table = None
            self.error = f"{type(e).__name__}: {e}"

    @property
    def ok(self) -> bool:
        return self.table is not None

    def discard(self) -> None:
        if self.ok:
            self.table = CsvTable(self.loaded, self.key_column)


@dataclass
class Site:
    name: str
    region: str  # folder
    in_metadata: bool
    in_website: bool

    @property
    def key(self) -> str:
        return f"{self.region}/{self.name}"


@dataclass
class Position:
    lat: float
    lon: float
    time: int  # posix s
    instrument: str


@dataclass
class Change:
    file: str
    site: str
    column: str
    old: str
    new: str
    auto: bool = False  # set by the position rule
    error: str | None = None


@dataclass
class SaveReport:
    saved: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    refused: str = ""

    @property
    def ok(self) -> bool:
        return not self.errors and not self.refused


class EditSession:

    def __init__(
        self,
        metadata_store: LocalFileStore | AusWavesFileStore,
        storage: AusWavesStorage,
        local_root: Path,
        qc_store: LocalFileStore | AusWavesFileStore | None = None,
        regional_store: LocalFileStore | AusWavesFileStore | None = None,
    ):
        self.storage = storage
        self.local_root = local_root
        self.docs: dict[str, Document] = {
            METADATA: Document(METADATA, "metadata", "name", metadata_store)
        }

        if qc_store is not None:
            self.docs[QC] = Document(QC, "qc", qcconfig.KEY, qc_store)

        if regional_store is not None:
            self.docs[REGIONAL] = Document(
                REGIONAL, "regional", OI_ID_COLUMN, regional_store
            )

        for r in regions.REGIONS.values():
            store = AusWavesFileStore(
                storage, paths.buoys_csv_relpath(r.folder, r.website_filename)
            )
            self.docs[r.folder] = Document(r.folder, "website", "label", store)

        self.positions: dict[str, Position] = {}
        self.system: dict[str, dict] = {}  # site key -> row of status_<region>.csv
        self._auto: set[tuple[str, str, str]] = set()
        self._qc_checked: dict[tuple[int, int], str | None] = {}
        self._qc_keep: set[int] = set()  # new configs kept although no site uses them

    # ------------------------------------------------------------------ load
    def load(self, positions: bool = True) -> None:
        for doc in self.docs.values():
            doc.load()

        self._auto.clear()
        self._qc_keep.clear()

        if positions:
            self.positions = self._latest_positions()
            self.system = self._buoy_status()

    def _buoy_status(self) -> dict[str, dict]:
        """Humidity / battery per site (status_<region>.csv written by auswaves-alerts)."""
        import io

        import pandas as pd

        out = {}

        for r in regions.REGIONS.values():
            try:
                content = self.storage.read_bytes(paths.alerts_status_relpath(r.folder))
            except Exception as e:
                logger.warning("buoy status of %s not read: %s", r.folder, e)
                continue

            if not content:
                continue

            df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)

            for row in df.to_dict("records"):
                out[f"{r.folder}/{row['site']}"] = row

        return out

    def system_status(self, site: "Site") -> dict | None:
        return self.system.get(site.key)

    def _latest_positions(self) -> dict[str, Position]:
        """Newest reported position per site (buoys_csv_state files written by the proc scripts)."""
        out = {}

        for r in regions.REGIONS.values():
            try:
                states = read_states(self.storage, r.folder)
            except Exception as e:
                logger.warning("positions of %s not read: %s", r.folder, e)
                continue

            for rows in states.values():
                for row in rows:
                    lat, lon = number(row.get("latitude")), number(row.get("longitude"))

                    if lat is not None and lon is not None:
                        out[f"{r.folder}/{row['site']}"] = Position(
                            lat,
                            lon,
                            int(row["last_updated"]),
                            row.get("instrument", ""),
                        )

        return out

    @property
    def metadata(self) -> Document:
        return self.docs[METADATA]

    def load_errors(self) -> list[str]:
        return [f"{d.store.label}: {d.error}" for d in self.docs.values() if d.error]

    # ----------------------------------------------------------------- sites
    def sites(self) -> list[Site]:
        out: dict[str, Site] = {}
        meta = self.metadata.table

        for name in meta.keys() if meta else []:
            try:
                region = regions.get(meta.get(name, "region")).folder
            except Exception:
                continue

            web = self.docs.get(region)
            in_web = bool(web and web.ok and web.table.has(name))
            out[f"{region}/{name}"] = Site(name, region, True, in_web)

        for region, doc in self.docs.items():
            if doc.kind != "website" or not doc.ok:
                continue

            for label in doc.table.keys():
                out.setdefault(f"{region}/{label}", Site(label, region, False, True))

        return sorted(out.values(), key=lambda s: (s.region, s.name.lower()))

    def file_of(self, site: Site, kind: str) -> str:
        return METADATA if kind == "metadata" else site.region

    def value(self, file: str, name: str, column: str) -> str:
        return self.docs[file].table.get(name, column)

    def original(self, file: str, name: str, column: str) -> str:
        """Loaded value ('' for a row added in this session)."""
        doc = self.docs[file]
        return doc.original.get(name, column) if doc.original.has(name) else ""

    def is_new(self, file: str, name: str) -> bool:
        doc = self.docs[file]
        return doc.table.has(name) and not doc.original.has(name)

    def is_changed(self, file: str, name: str, column: str) -> bool:
        return self.value(file, name, column) != self.original(file, name, column)

    def coordinates(self, site: Site) -> tuple[float, float] | None:
        if site.in_metadata:
            lat = number(self.value(METADATA, site.name, "DeployLat"))
            lon = number(self.value(METADATA, site.name, "DeployLon"))
        else:
            lat = number(self.value(site.region, site.name, "Latitude"))
            lon = number(self.value(site.region, site.name, "Longitude"))

        return (lat, lon) if lat is not None and lon is not None else None

    def is_drifting(self, site: Site) -> bool:
        return site.in_website and flag(self.value(site.region, site.name, "drifting"))

    # ----------------------------------------------------------------- edits
    def set(self, file: str, name: str, column: str, cell: str) -> None:
        doc = self.docs[file]
        fld = FIELDS[doc.kind].get(column)
        old = self.original(file, name, column)

        # back to the loaded value: keep its exact text (no byte change)
        doc.table.set(name, column, old if same(fld, old, cell) else cell)
        self._auto.discard((file, name, column))

        if file == METADATA and column in WEBSITE_POSITION:
            self._follow_position(name, column)

    def _follow_position(self, name: str, column: str) -> None:
        try:
            region = regions.get(self.metadata.table.get(name, "region")).folder
        except Exception:
            return

        web = self.docs.get(region)

        if not (web and web.ok and web.table.has(name)):
            return

        if flag(web.table.get(name, "drifting")):
            return

        web_column = WEBSITE_POSITION[column]

        if not self.is_changed(METADATA, name, column) and web.original.has(name):
            # metadata back to its loaded value: so is the website cell
            web.table.set(name, web_column, web.original.get(name, web_column))
            self._auto.discard((region, name, web_column))
            return

        value = number(self.metadata.table.get(name, column))

        if value is None:
            return

        web.table.set(name, web_column, format_number(value, 4))
        self._auto.add((region, name, web_column))

    def changes(self) -> list[Change]:
        out = []

        for doc in self.docs.values():
            if not doc.ok:
                continue

            for name in doc.original.keys():
                if not doc.table.has(name):
                    out.append(Change(doc.file, name, ROW, "row", "removed"))

            new_qc = self._new_qc_errors() if doc.kind == "qc" else {}

            for name in doc.table.keys():
                if not doc.original.has(name):
                    errors = self.row_errors(doc.file, name)

                    if doc.kind == "qc":
                        cid = int(number(doc.table.get(name, "config_id")) or 0)
                        errors += [new_qc.pop(cid)] if new_qc.get(cid) else []
                    out.append(
                        Change(
                            doc.file,
                            name,
                            ROW,
                            "",
                            "added",
                            error="; ".join(errors) or None,
                        )
                    )
                    continue

                new_row, old_row = doc.table.row(name), doc.original.row(name)

                for column, new in new_row.items():
                    old = old_row.get(column, "")

                    if new == old:
                        continue

                    fld = FIELDS[doc.kind].get(column)
                    shown_old, shown_new = (
                        ("(hidden)", "(new token)")
                        if column == "sofar_token"
                        else (old, new)
                    )
                    out.append(
                        Change(
                            doc.file,
                            name,
                            column,
                            shown_old,
                            shown_new,
                            auto=(doc.file, name, column) in self._auto,
                            error=(check(fld, new) if fld else None)
                            or self._qc_id_error(doc, column, new)
                            or (
                                self.oi_problem(name)
                                if doc.kind == "metadata" and column in OI_CHECKED
                                else None
                            ),
                        )
                    )

        return out

    # ------------------------------------------------ operating institutions
    @property
    def regional(self) -> Document | None:
        doc = self.docs.get(REGIONAL)
        return doc if doc is not None and doc.ok else None

    def has_oi_columns(self) -> bool:
        meta = self.metadata.table
        return bool(
            meta and meta.has_column(OI_ID_COLUMN) and meta.has_column(FUNDING_COLUMN)
        )

    def oi_ids(self) -> list[int]:
        if not self.regional:
            return []

        ids = {int(n) for k in self.regional.table.keys() if (n := number(k)) is not None}

        return sorted(ids)

    def oi_row(self, oi_id: int) -> dict[str, str] | None:
        table = self.regional.table if self.regional else None
        key = str(oi_id)

        return table.row(key) if table is not None and table.has(key) else None

    def oi_label(self, oi_id: int) -> str:
        """'17 - City of Albany (WA)'."""
        row = self.oi_row(oi_id)

        if row is None:
            return f"{oi_id} (not in regional_metadata)"

        return f"{oi_id} - {row.get('operating_institution', '')} ({row.get('region', '')})"

    def oi_choices(self) -> dict[str, str]:
        """Cell -> label, for the operating institution selects."""
        return {str(i): self.oi_label(i) for i in self.oi_ids()}

    def oi_of(self, name: str) -> int | None:
        """The site's operating_institution_id (None: not set / no column / not a number)."""
        meta = self.metadata.table

        if not (meta and meta.has(name) and meta.has_column(OI_ID_COLUMN)):
            return None

        value = number(meta.get(name, OI_ID_COLUMN))

        return int(value) if value is not None and value.is_integer() else None

    def funding_of(self, name: str) -> str:
        meta = self.metadata.table

        if not (meta and meta.has(name) and meta.has_column(FUNDING_COLUMN)):
            return ""

        return meta.get(name, FUNDING_COLUMN).strip().lower()

    def aodn_source(self, name: str) -> int | None:
        """regional_metadata row the site's AODN attributes come from (the IMOS row when
        national), or None when the link is not complete."""
        oi_id, funding = self.oi_of(name), self.funding_of(name)

        if oi_id is None or funding not in FUNDING_VALUES:
            return None

        return NATIONAL_OI_ID if funding == FUNDING_NATIONAL else oi_id

    def oi_problem(self, name: str, aodn: bool | None = None) -> str | None:
        """What is wrong with the site's operating institution link, or None.

        Always: the id is a row of regional_metadata.csv, and a co-invest site does not
        use the IMOS row. With ``aodn`` (default: process_aodn = 1): both cells set and
        the attribute row (IMOS row when national) complete -- as aodn/metadata.py
        regional_row needs it."""
        meta = self.metadata.table

        if not self.has_oi_columns() or not meta.has(name):
            return None

        cell = meta.get(name, OI_ID_COLUMN)
        oi_id = self.oi_of(name)
        funding = self.funding_of(name)

        if not is_empty(cell) and oi_id is None:
            return f"{OI_ID_COLUMN}: not a whole number"

        if self.regional and oi_id is not None and self.oi_row(oi_id) is None:
            return f"{OI_ID_COLUMN} {oi_id} is not in {self.regional.store.label}"

        if funding == FUNDING_COINVEST and oi_id == NATIONAL_OI_ID:
            return (
                f"co-invest site with {OI_ID_COLUMN} {NATIONAL_OI_ID} (IMOS): pick the "
                "operating institution's own row"
            )

        if aodn is None:
            aodn = flag(meta.get(name, "process_aodn"))

        if not aodn:
            return None

        if oi_id is None:
            return f"Build AODN netCDF needs the operating institution ({OI_ID_COLUMN})"

        if funding not in FUNDING_VALUES:
            return f"Build AODN netCDF needs the funding ({' or '.join(FUNDING_VALUES)})"

        if not self.regional:
            return None  # not loaded: cannot check the row

        source = self.aodn_source(name)
        row = self.oi_row(source) or {}
        missing = [c for c in REGIONAL_REQUIRED if is_empty(row.get(c))]

        if missing:
            return (
                f"Build AODN netCDF: regional_metadata row {self.oi_label(source)} "
                f"lacks {', '.join(missing)}"
            )

        return None

    # -------------------------------------------------------------- QC config
    @property
    def qc(self) -> Document | None:
        doc = self.docs.get(QC)
        return doc if doc is not None and doc.ok else None

    def qc_ids(self) -> list[int]:
        return qcconfig.config_ids(self.qc.table) if self.qc else []

    def qc_description(self, config_id: int) -> str:
        return qcconfig.description(self.qc.table, config_id) if self.qc else ""

    def qc_values(self, config_id: int) -> dict[str, dict[str, str]]:
        return qcconfig.values(self.qc.table, config_id) if self.qc else {}

    def qc_is_new(self, config_id: int) -> bool:
        return self.qc is not None and config_id not in qcconfig.config_ids(
            self.qc.original
        )

    def sites_using(self, config_id: int) -> list[str]:
        meta = self.metadata.table
        return [
            n for n in meta.keys() if number(meta.get(n, "qc_config_id")) == config_id
        ]

    def set_qc_config(self, name: str, config_id: int) -> None:
        """Point a site to an existing config."""
        self.set(METADATA, name, "qc_config_id", str(config_id))
        self.prune_new_qc()

    def apply_qc(
        self, names: list[str], cells: dict[str, dict[str, str]], text: str
    ) -> tuple[int, bool]:
        """Config with these values for the given sites (any number, also none): an
        equal existing config is reused, else a new config is added (next id); a new
        config no site uses yet is kept until saved. Returns (config_id, created)."""
        table = self.qc.table
        config_id = qcconfig.find_equal(table, cells)
        created = config_id is None

        if created:
            config_id = qcconfig.add_config(table, cells, text)

            if not names:
                self._qc_keep.add(config_id)

        for name in names:
            self.set(METADATA, name, "qc_config_id", str(config_id))

        self.prune_new_qc()

        return config_id, created

    def prune_new_qc(self) -> None:
        """Drop configs added in this session that no site uses any more (except
        those created on purpose without sites)."""
        if not self.qc:
            return

        for cid in self.qc_ids():
            if (
                self.qc_is_new(cid)
                and cid not in self._qc_keep
                and not self.sites_using(cid)
            ):
                qcconfig.remove_config(self.qc.table, cid)

    def _new_qc_errors(self) -> dict[int, str | None]:
        """Pipeline-loader check of each config added in this session (cached)."""
        out = {}
        content = hash(self.qc.table.content())

        for cid in self.qc_ids():
            if self.qc_is_new(cid):
                key = (content, cid)

                if key not in self._qc_checked:
                    self._qc_checked[key] = qcconfig.validate(self.qc.table, cid)

                out[cid] = self._qc_checked[key]

        return out

    def _qc_id_error(self, doc: Document, column: str, cell: str) -> str | None:
        if doc.kind != "metadata" or column != "qc_config_id" or not self.qc:
            return None

        value = number(cell)

        if value is not None and int(value) not in self.qc_ids():
            return f"config {cell} is not in {self.qc.store.label}"

        return None

    # ---------------------------------------------------------- rows (sites)
    def name_problem(self, name: str, region: str, website: bool) -> str | None:
        """Why a new site name cannot be used, or None."""
        if not NAME.match(name or ""):
            return "use letters, digits, _ or - only (no spaces)"

        if website:
            web = self.docs.get(region)

            if web and web.ok and web.table.has(name):
                return f"{name} already has a row in {regions.get(region).website_filename}"

            return None

        if self.metadata.table.has(name):
            return f"{name} is already in buoys_metadata"

        return None

    def row_errors(self, file: str, name: str) -> list[str]:
        """Checks of every editable cell of a row (used for added rows)."""
        doc = self.docs[file]
        errors = []

        for column, fld in FIELDS[doc.kind].items():
            if not doc.table.has_column(column):
                continue

            msg = check(fld, doc.table.get(name, column))

            if msg:
                errors.append(f"{column}: {msg}")

        if doc.kind == "metadata":
            try:
                regions.get(doc.table.get(name, "region"))
            except Exception:
                errors.append("region: unknown")

            if doc.table.get(name, "type") not in SITE_TYPES:
                errors.append(f"type: one of {', '.join(SITE_TYPES)}")

            if self.has_oi_columns():
                if is_empty(doc.table.get(name, OI_ID_COLUMN)):
                    errors.append(f"{OI_ID_COLUMN}: required")

                if is_empty(doc.table.get(name, FUNDING_COLUMN)):
                    errors.append(f"{FUNDING_COLUMN}: required")

                problem = self.oi_problem(name)

                if problem:
                    errors.append(problem)

        return errors

    def add_metadata_row(self, name: str, values: dict[str, str]) -> None:
        """New buoys_metadata row; pipeline switched off until enabled on purpose."""
        defaults = {
            "enable_pipeline": "0",
            "process_aodn": "0",
            "send_aodn": "0",
            "send_alert_emails": "0",
            "alert_geofence": "1",
            "alert_time_gap": "1",
            "alert_battery": "1",
            "alert_humidity": "1",
            "search_rad": "190",
            "time_cutoff": "3",
            "qc_config_id": "1",
            "DeployLoc": name,
        }
        self.metadata.table.add_row(name, {**defaults, **values})

    def add_website_row(self, name: str, region: str, values: dict[str, str]) -> None:
        """New buoys_<region>.csv row: next buoy_id and order of the file, not shown on
        the website (enabled = 0) until switched on; type / download settings / text as
        most rows of the file have them."""
        web = self.docs[region].table
        rows = [web.row(k) for k in web.keys()]

        def most_common(column: str, default: str = "") -> str:
            values_ = [r.get(column, "") for r in rows if r.get(column, "")]
            return max(set(values_), key=values_.count) if values_ else default

        def next_number(column: str, default: int) -> str:
            numbers = [number(r.get(column)) for r in rows]
            numbers = [n for n in numbers if n is not None]
            return str(int(max(numbers)) + 1) if numbers else str(default)

        today = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        defaults = {
            "buoy_id": next_number("buoy_id", 1),
            "web_display_name": name,
            "type": most_common("type", "imos_cwb"),
            "enabled": "0",
            "order": next_number("order", 1),
            "download_enabled": most_common("download_enabled", "1"),
            "start_date": str(int(today.timestamp())),
            "end_date": "NaN",
            "first_updated": "",
            "last_updated": "",
            "drifting": "0",
            "download_text": most_common("download_text"),
            "description": "",
            "image": "",
            "download_requires_details": most_common("download_requires_details", "1"),
        }
        web.add_row(name, {**defaults, **values})

    def remove_row(self, file: str, name: str) -> None:
        self.docs[file].table.delete_row(name)
        self._auto = {a for a in self._auto if a[:2] != (file, name)}

    def warnings(self) -> list[str]:
        """Not blocking: combinations worth a second look, on the changed sites."""
        out = []
        meta = self.metadata.table
        changed = {
            c.site for c in self.changes() if c.file == METADATA and meta.has(c.site)
        }

        for name in sorted(changed):
            on = {
                c: flag(meta.get(name, c))
                for c in ("enable_pipeline", "process_aodn", "send_aodn")
            }

            if on["send_aodn"] and not (on["enable_pipeline"] and on["process_aodn"]):
                out.append(
                    f"{name}: send_aodn = 1 has no effect without enable_pipeline and process_aodn"
                )

            if on["process_aodn"] and not on["enable_pipeline"]:
                out.append(
                    f"{name}: process_aodn = 1 has no effect without enable_pipeline"
                )

            oi_id = self.oi_of(name)
            row = self.oi_row(oi_id) if oi_id is not None else None

            if row is not None and oi_id != NATIONAL_OI_ID:
                oi_region = row.get("region", "").strip().lower()
                site_region = meta.get(name, "region").strip().lower()

                if oi_region and site_region and oi_region != site_region:
                    out.append(
                        f"{name}: region {site_region.upper()} but operating institution "
                        f"{self.oi_label(oi_id)}"
                    )

        return out

    def discard(self) -> None:
        for doc in self.docs.values():
            doc.discard()

        self._auto.clear()
        self._qc_keep.clear()

    # ------------------------------------------------------------------ save
    def save(self, user: str, force: bool = False) -> SaveReport:
        report = SaveReport()
        changes = self.changes()

        if not changes:
            report.refused = "nothing to save"
            return report

        bad = [c for c in changes if c.error]

        if bad:
            report.refused = "fix the values marked in red first: " + "; ".join(
                f"{c.site} {c.column}: {c.error}" for c in bad
            )
            return report

        # only the AusWaves chain writes a file edited here (buoys_<region>.csv)
        running = running_chains(
            self.local_root, datetime.now().astimezone(), (AUSWAVES_CHAIN,)
        )

        if running and not force:
            report.refused = (
                f"the AusWaves chain is running ({', '.join(running)}); its publisher may overwrite "
                "buoys_<region>.csv. "
                "Save again after it ends."
            )
            return report

        files = sorted({c.file for c in changes})
        docs = [self.docs[f] for f in files]

        try:
            for doc in docs:
                doc.store.ensure_unchanged(doc.loaded)
        except Conflict as e:
            report.refused = str(e)
            return report

        now = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        log_rows = []

        for doc in docs:
            new = doc.table.content()
            errors = doc.store.save(new, doc.loaded, user)

            if errors:
                report.errors += [f"{doc.store.label}: {e}" for e in errors]

                if doc.store.load() != new:
                    continue  # not written: keep the changes pending

            report.saved.append(doc.store.label)
            log_rows += [
                {
                    "time": now,
                    "user": user,
                    "file": doc.store.label.split(" (")[0],
                    "site": c.site,
                    "column": c.column,
                    "old": c.old,
                    "new": c.new,
                }
                for c in changes
                if c.file == doc.file
            ]
            doc.loaded = new
            doc.original = CsvTable(new, doc.key_column)
            doc.table = CsvTable(new, doc.key_column)
            self._auto = {a for a in self._auto if a[0] != doc.file}

        report.errors += [
            f"changelog: {e}" for e in append_changelog(self.storage, log_rows)
        ]

        return report
