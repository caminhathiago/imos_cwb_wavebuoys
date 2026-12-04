"""A CSV file edited cell by cell: rows that are not changed keep every byte (line
endings, number formats, text), a changed row is rebuilt from its fields.

Rows are found by a key column (``name`` in buoys_metadata.csv, ``label`` in
buoys_<region>.csv); if a key appears twice, the last row wins (as the publisher does).
"""

from __future__ import annotations

import csv
import io

LINE_BREAK_CHARS = "\r\n"


def _split(line: str) -> tuple[list[str], str]:
    """Fields of one line and its line ending."""
    body = line.rstrip(LINE_BREAK_CHARS)
    ending = line[len(body) :]

    return (next(csv.reader([body])) if body else []), ending


def _join(fields: list[str]) -> str:
    """Plain comma join (as the files are written); csv quoting only if a field needs it."""
    if not any(c in f for f in fields for c in ',"\r\n'):
        return ",".join(fields)

    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow(fields)

    return buf.getvalue()


class CsvTable:

    def __init__(self, content: bytes, key_column: str):
        text = content.decode("utf-8")
        self._bom = text.startswith("﻿")
        self._lines = text.lstrip("﻿").splitlines(keepends=True)

        if not self._lines:
            raise ValueError("empty file")

        header, _ = _split(self._lines[0])
        self.columns = [h.strip() for h in header]
        self._col = {name: i for i, name in enumerate(self.columns)}

        if key_column not in self._col:
            raise KeyError(f"column {key_column!r} not found in the header")

        self.key_column = key_column
        self._rows: dict[str, int] = {}

        for i, line in enumerate(self._lines[1:], start=1):
            fields, _ = _split(line)

            if fields and any(f.strip() for f in fields):
                key = self._field(fields, key_column).strip()

                if key:
                    self._rows[key] = i

    def _field(self, fields: list[str], column: str) -> str:
        i = self._col[column]
        return fields[i] if i < len(fields) else ""

    # ------------------------------------------------------------------ reads
    def keys(self) -> list[str]:
        """Row keys in file order."""
        return sorted(self._rows, key=self._rows.get)

    def has(self, key: str) -> bool:
        return key in self._rows

    def has_column(self, column: str) -> bool:
        return column in self._col

    def get(self, key: str, column: str) -> str:
        fields, _ = _split(self._lines[self._rows[key]])
        return self._field(fields, column)

    def row(self, key: str) -> dict[str, str]:
        fields, _ = _split(self._lines[self._rows[key]])
        return {c: self._field(fields, c) for c in self.columns}

    # ----------------------------------------------------------------- writes
    def set(self, key: str, column: str, value: str) -> None:
        i = self._rows[key]
        fields, ending = _split(self._lines[i])
        fields += [""] * (len(self.columns) - len(fields))
        fields[self._col[column]] = value
        self._lines[i] = _join(fields) + ending

    def add_row(self, key: str, values: dict[str, str]) -> None:
        """Append a row (columns not given are empty), with the file's line ending."""
        if key in self._rows:
            raise KeyError(f"{key!r} already exists")

        ending = "\r\n" if self._lines[0].endswith("\r\n") else "\n"

        if not self._lines[-1].endswith(("\n", "\r")):
            self._lines[-1] += ending

        fields = [values.get(c, "") for c in self.columns]
        fields[self._col[self.key_column]] = key
        self._lines.append(_join(fields) + ending)
        self._rows[key] = len(self._lines) - 1

    def delete_row(self, key: str) -> None:
        """Remove the row of ``key`` (every row with that key, as all share the name)."""
        if key not in self._rows:
            raise KeyError(key)

        keep = [self._lines[0]]

        for line in self._lines[1:]:
            fields, _ = _split(line)

            if fields and self._field(fields, self.key_column).strip() == key:
                continue

            keep.append(line)

        self._lines = keep
        self._rows = {}

        for i, line in enumerate(self._lines[1:], start=1):
            fields, _ = _split(line)
            k = self._field(fields, self.key_column).strip() if fields else ""

            if k:
                self._rows[k] = i

    def content(self) -> bytes:
        return (("﻿" if self._bom else "") + "".join(self._lines)).encode("utf-8")
