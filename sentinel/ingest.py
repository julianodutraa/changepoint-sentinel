"""Read a real metric series from a file or stdin.

The detectors in :mod:`sentinel.detectors` take a plain ``numpy`` array, so
everything up to now only worked on the synthetic series built by
:func:`sentinel.generate.make_series`. This module is the missing front door:
it accepts the shapes a platform metric is actually exported in (a CSV column,
a JSON array, newline delimited JSON or one value per line) and returns a
validated :class:`Metric`.

Validation is deliberately strict. A detector fed a non-finite value does not
fail, it stops working: ``bocpd_*_score`` carries the NaN through its run
length posterior and returns NaN scores for the rest of the series, and CUSUM
with a NaN in its baseline window silently never alarms again. Both look like
"no incidents" in a report, so the values are checked here, once, with the row
that has to be repaired.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Names tried, in order, when the caller does not say which field to read.
PREFERRED_FIELDS = ("y", "values", "value", "series", "metric", "latency")

FORMATS = ("auto", "csv", "tsv", "json", "jsonl", "text")

#: Delimiters tried when sniffing a separated file, most common first.
_DELIMITERS = (",", "\t", ";", "|")


class IngestError(ValueError):
    """The input cannot be turned into a usable series."""


@dataclass(frozen=True)
class Metric:
    """A validated series plus where it came from."""

    values: np.ndarray
    source: str
    field: str | None = None
    skipped_rows: int = 0

    @property
    def sha256(self) -> str:
        """Hash of the values as float64, so a report can be tied to its data."""
        return hashlib.sha256(np.ascontiguousarray(self.values, dtype=np.float64).tobytes()).hexdigest()

    def __len__(self) -> int:
        return int(self.values.size)


def _to_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _format_for_path(path: Path | None, fmt: str) -> str:
    if fmt != "auto":
        return fmt
    if path is None:
        return "auto"
    suffix = path.suffix.lower()
    return {
        ".csv": "csv",
        ".tsv": "tsv",
        ".tab": "tsv",
        ".json": "json",
        ".jsonl": "jsonl",
        ".ndjson": "jsonl",
    }.get(suffix, "text")


def _read_text(path: Path | None) -> str:
    if path is None or str(path) == "-":
        return sys.stdin.read()
    try:
        return path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise IngestError(f"cannot read {path}: {exc.strerror or exc}") from exc


def _pick_field(obj: dict, field: str | None, where: str) -> tuple[object, str]:
    """Pick one field out of a JSON object."""
    if field is not None:
        if field not in obj:
            raise IngestError(f"{where}: no field {field!r}; fields are {sorted(obj)}")
        return obj[field], field
    for name in PREFERRED_FIELDS:
        if name in obj:
            return obj[name], name
    numeric = [k for k, v in obj.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if len(numeric) == 1:
        return obj[numeric[0]], numeric[0]
    raise IngestError(f"{where}: cannot choose a field; fields are {sorted(obj)}, pass --column")


def _flatten_json(doc: object, field: str | None, where: str) -> tuple[list, str | None]:
    if isinstance(doc, dict):
        value, name = _pick_field(doc, field, where)
        if not isinstance(value, list):
            raise IngestError(f"{where}: field {name!r} is {type(value).__name__}, expected a list of numbers")
        return value, name
    if isinstance(doc, list):
        return doc, field
    raise IngestError(f"{where}: expected a JSON array or object, got {type(doc).__name__}")


def _records(
    rows: list, field: str | None, where: str, first_row: int, unit: str = "row"
) -> tuple[list[tuple[int, float]], int, str | None]:
    """Turn parsed rows into (position, value) pairs, dropping empty ones.

    The position travels with the value so an error can name the row a user has
    to edit rather than the index of the value in the output array, which drift
    apart as soon as the file has a header or a skipped row.
    """
    out: list[tuple[int, float]] = []
    skipped = 0
    used: str | None = field
    for offset, row in enumerate(rows):
        row_no = first_row + offset
        if row is None or (isinstance(row, str) and not row.strip()):
            skipped += 1
            continue
        if isinstance(row, dict):
            row, used = _pick_field(row, field, f"{where} {unit} {row_no}")
        if isinstance(row, bool) or not isinstance(row, (int, float, str)):
            raise IngestError(f"{where} {unit} {row_no}: expected a number, got {type(row).__name__}")
        number = _to_float(row) if isinstance(row, str) else float(row)
        if number is None:
            raise IngestError(f"{where} {unit} {row_no}: {str(row)[:40]!r} is not a number")
        out.append((row_no, number))
    return out, skipped, used


def _parse_text(text: str, where: str) -> tuple[list[tuple[int, float]], int]:
    out: list[tuple[int, float]] = []
    skipped = 0
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            skipped += 1
            continue
        number = _to_float(line.strip())
        if number is None:
            raise IngestError(f"{where} line {line_no}: {line.strip()[:40]!r} is not a number")
        out.append((line_no, number))
    return out, skipped


def _sniff_delimiter(text: str) -> str:
    first = next((line for line in text.splitlines() if line.strip()), "")
    counts = {sep: first.count(sep) for sep in _DELIMITERS}
    best = max(counts, key=lambda sep: counts[sep])
    return best if counts[best] else ","


def _parse_csv(
    text: str, delimiter: str, field: str | None, where: str
) -> tuple[list[tuple[int, float]], int, str | None]:
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not any(any(cell.strip() for cell in row) for row in rows):
        raise IngestError(f"{where}: no rows")

    header = rows[0]
    has_header = bool(header) and all(_to_float(cell) is None for cell in header)
    body = rows[1:] if has_header else rows
    names = header if has_header else []

    width = max((len(row) for row in body), default=0)
    if width == 0:
        raise IngestError(f"{where}: no data rows")

    index: int | None = None
    used: str | None = None
    if field is not None:
        if re.fullmatch(r"-?\d+", field):
            index = int(field)
            if not 0 <= index < width:
                raise IngestError(f"{where}: column index {index} out of range, the file has {width} columns")
            used = names[index] if index < len(names) else None
        else:
            lowered = [name.strip().lower() for name in names]
            if field.strip().lower() not in lowered:
                available = ", ".join(repr(name) for name in names) or "no header row"
                raise IngestError(f"{where}: no column {field!r} ({available})")
            index = lowered.index(field.strip().lower())
            used = names[index]
    elif width == 1:
        index, used = 0, (names[0] if names else None)
    else:
        lowered = [name.strip().lower() for name in names]
        for name in PREFERRED_FIELDS:
            if name in lowered:
                index = lowered.index(name)
                used = names[index]
                break
        if index is None:
            raise IngestError(
                f"{where}: {width} columns and no obvious value column; "
                f"available: {', '.join(repr(name) for name in names) or 'no header row'}, pass --column"
            )

    out: list[tuple[int, float]] = []
    skipped = 0
    # Row numbers count records, so the header is row 1 and the first data row
    # is row 2. A quoted cell containing a newline does not shift them.
    for offset, row in enumerate(body, start=2 if has_header else 1):
        if not any(cell.strip() for cell in row):
            skipped += 1
            continue
        if index >= len(row) or not row[index].strip():
            skipped += 1
            continue
        number = _to_float(row[index].strip())
        if number is None:
            raise IngestError(f"{where} row {offset}: column {index} is {row[index][:40]!r}, not a number")
        out.append((offset, number))
    return out, skipped, used


def load_metric(
    path: str | Path | None = None,
    column: str | None = None,
    fmt: str = "auto",
    delimiter: str | None = None,
) -> Metric:
    """Read one numeric series.

    ``path`` may be a file, ``"-"`` or ``None`` for stdin. ``column`` names a
    CSV header or a JSON key; a plain integer is a 0 based column index. Row
    numbers in error messages count records, so a header occupies row 1.
    """
    if fmt not in FORMATS:
        raise IngestError(f"unknown format {fmt!r}, expected one of {', '.join(FORMATS)}")
    source = Path(path) if path not in (None, "-") else None
    where = str(source) if source is not None else "<stdin>"
    text = _read_text(source)
    if not text.strip():
        raise IngestError(f"{where}: no data")

    kind = _format_for_path(source, fmt)
    used: str | None = None
    skipped = 0

    if kind == "auto":
        stripped = text.lstrip()
        lines = [line for line in text.splitlines() if line.strip()]
        if stripped[0] in "[{":
            kind = "json"
        elif all(_to_float(line.strip()) is not None for line in lines):
            kind = "text"
        elif len(lines) > 1 and any(sep in lines[0] for sep in _DELIMITERS):
            kind = "csv"
        else:
            kind = "text"

    if kind == "json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            raise IngestError(f"{where}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
        rows, used = _flatten_json(doc, column, where)
        if rows and isinstance(rows[0], dict) and column is None:
            used = None
        records, skipped, used = _records(rows, used, where, 1, unit="record")
    elif kind == "jsonl":
        objects: list = []
        positions: list[int] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                skipped += 1
                continue
            try:
                objects.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise IngestError(f"{where} line {line_no}: invalid JSON: {exc.msg}") from exc
            positions.append(line_no)
        records, extra, used = _records(objects, column, where, 1, unit="record")
        records = [(positions[i], value) for i, (_, value) in enumerate(records)]
        skipped += extra
    elif kind in ("csv", "tsv"):
        sep = delimiter or ("\t" if kind == "tsv" else _sniff_delimiter(text))
        records, skipped, used = _parse_csv(text, sep, column, where)
    else:
        records, skipped = _parse_text(text, where)

    if not records:
        raise IngestError(f"{where}: no numeric values found")

    values = np.asarray([value for _, value in records], dtype=float)
    bad = np.flatnonzero(~np.isfinite(values))
    if bad.size:
        shown = ", ".join(str(records[int(i)][0]) for i in bad[:5])
        more = "" if bad.size <= 5 else f" and {bad.size - 5} more"
        raise IngestError(
            f"{where}: {bad.size} non-finite value(s) at row(s) {shown}{more}; "
            "fill or drop them, a detector cannot score NaN and will stop reporting"
        )
    if not math.isfinite(float(np.max(values) - np.min(values))):
        raise IngestError(f"{where}: values span too large a range for float64")
    return Metric(values=values, source=where, field=used, skipped_rows=skipped)
