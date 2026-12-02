"""AusWaves regions: what used to be repeated on every buoys_metadata.csv row
(web_path, archive_path, website_filename, utc_offset, timezone) lives here, keyed by the
``region`` column of the trimmed metadata (wa, vic, sa, nsw, nt, tas, qld).

``folder`` is the region folder used in every S3 key / local path (``wawaves/<site>/...``)
and on the website (web_path = E:\\auswaves\\<folder>).

Timezones are informational (every pipeline works in UTC; logs use Perth time). Sites off
their region's timezone are listed in ``SITE_TIMEZONES``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Region:
    key: str
    folder: str
    website_filename: str
    timezone: str

    @property
    def web_path(self) -> str:
        return rf"E:\auswaves\{self.folder}"

    @property
    def archive_path(self) -> str:
        return rf"G:\auswaves\{self.folder}"


REGIONS: dict[str, Region] = {
    r.key: r
    for r in (
        Region("wa", "wawaves", "buoys_wa.csv", "Australia/Perth"),
        Region("vic", "vicwaves", "buoys_vic.csv", "Australia/Melbourne"),
        Region("sa", "sawaves", "buoys_sa.csv", "Australia/Adelaide"),
        Region("nsw", "nswwaves", "buoys_nsw.csv", "Australia/Sydney"),
        Region("nt", "ntwaves", "buoys_nt.csv", "Australia/Darwin"),
        Region("tas", "taswaves", "buoys_tas.csv", "Australia/Hobart"),
        Region("qld", "qldwaves", "buoys_qld.csv", "Australia/Brisbane"),
    )
}
BY_FOLDER: dict[str, Region] = {r.folder: r for r in REGIONS.values()}

# sites whose local time differs from their region's
SITE_TIMEZONES: dict[str, str] = {
    "CocosLagoon": "Indian/Cocos",
    "CocosIslandNorthEntrance": "Indian/Cocos",
    "GoodrichBankDrift": "Australia/Darwin",
}


def get(key_or_folder: str) -> Region:
    """Region by key ('wa') or folder ('wawaves')."""
    k = str(key_or_folder).strip().lower()

    if k in REGIONS:
        return REGIONS[k]

    if k in BY_FOLDER:
        return BY_FOLDER[k]

    raise KeyError(f"unknown region {key_or_folder!r} (known: {', '.join(REGIONS)})")


def site_timezone(site: str, region: Region) -> str:
    return SITE_TIMEZONES.get(site, region.timezone)
