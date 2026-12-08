"""CSV ingestion: validate an uploaded file, parse it robustly and infer useful column types.

Validation is strict about things that make analysis impossible (empty file, not a CSV, binary data,
no header) and lenient about things that are merely messy (odd encodings, delimiters, currency
symbols, a few malformed lines). Every repair is reported back as a warning so the user knows.
"""

from __future__ import annotations

import csv
import io
import re
import warnings
from dataclasses import dataclass, field

import pandas as pd

ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
CANDIDATE_DELIMITERS = ",;\t|"
_NUMERIC_JUNK = re.compile(r"[,\s$€£₹%]")


class CSVValidationError(ValueError):
    """Raised when an upload cannot be analysed at all. The message is safe to show to users."""


@dataclass
class LoadedTable:
    name: str
    df: pd.DataFrame
    source_filename: str
    warnings: list[str] = field(default_factory=list)
    column_renames: dict[str, str] = field(default_factory=dict)


def to_identifier(text: str, fallback: str = "col") -> str:
    """Turn arbitrary text into a lowercase snake_case SQL identifier."""
    ident = re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower()
    if not ident:
        ident = fallback
    if ident[0].isdigit():
        ident = f"{fallback}_{ident}"
    return ident


def table_name_from_filename(filename: str, existing: set[str] | None = None) -> str:
    stem = re.sub(r"\.csv$", "", filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1], flags=re.I)
    base = to_identifier(stem, fallback="t")
    existing = existing or set()
    name, i = base, 2
    while name in existing:
        name, i = f"{base}_{i}", i + 1
    return name


def _decode(raw: bytes) -> tuple[str, str]:
    if b"\x00" in raw[:4096]:
        raise CSVValidationError("The file looks binary (it contains NUL bytes). Please upload a text CSV.")
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise CSVValidationError("Could not decode the file as text (tried UTF-8, Windows-1252, Latin-1).")


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        # Fall back to the candidate that appears most consistently in the first lines.
        lines = [ln for ln in sample.splitlines()[:20] if ln.strip()]
        best, best_score = ",", -1
        for d in CANDIDATE_DELIMITERS:
            counts = [ln.count(d) for ln in lines]
            if counts and min(counts) > 0:
                score = min(counts)
                if score > best_score:
                    best, best_score = d, score
        return best


def _clean_columns(columns: list[str]) -> tuple[list[str], dict[str, str], list[str]]:
    cleaned: list[str] = []
    renames: dict[str, str] = {}
    notes: list[str] = []
    seen: set[str] = set()
    for i, col in enumerate(columns):
        original = str(col)
        if not original.strip():
            base = f"column_{i + 1}"
            notes.append(f"Column {i + 1} had no header; named it '{base}'.")
        else:
            base = to_identifier(original)
        name, n = base, 2
        while name in seen:
            name, n = f"{base}_{n}", n + 1
        if name != base:
            notes.append(f"Duplicate column '{original}' renamed to '{name}'.")
        seen.add(name)
        cleaned.append(name)
        if name != original:
            renames[original] = name
    return cleaned, renames, notes


def _try_numeric(s: pd.Series) -> pd.Series | None:
    """Convert strings like '$1,234.50' or '12%' to numbers if nearly all values parse."""
    non_null = s.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return None
    stripped = non_null.str.replace(_NUMERIC_JUNK, "", regex=True)
    # Accounting negatives: (123.45)
    stripped = stripped.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    parsed = pd.to_numeric(stripped, errors="coerce")
    if parsed.notna().mean() < 0.97:
        return None
    full = s.astype("string").str.strip().str.replace(_NUMERIC_JUNK, "", regex=True)
    full = full.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(full, errors="coerce")


def _try_datetime(s: pd.Series, name: str) -> pd.Series | None:
    non_null = s.dropna().astype(str).str.strip()
    non_null = non_null[non_null != ""]
    if non_null.empty:
        return None
    # Only consider columns that look date-like, to avoid turning IDs such as "2024" into dates.
    looks_dateish = non_null.str.contains(r"[-/:]|\d{4}\D\d{1,2}", regex=True).mean() > 0.9
    if not looks_dateish and not re.search(r"date|time|day|month|period|_at$|_on$", name):
        return None
    sample = non_null.head(500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    if parsed.notna().mean() < 0.95:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce", format="mixed")


def infer_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        as_dt = _try_datetime(s, col)
        if as_dt is not None:
            out[col] = as_dt
            bad = int(as_dt.isna().sum() - s.isna().sum())
            if bad > 0:
                notes.append(f"'{col}': {bad} value(s) could not be parsed as dates and were set to empty.")
            continue
        as_num = _try_numeric(s)
        if as_num is not None:
            raw_sample = s.dropna().astype(str).head(200)
            if raw_sample.str.contains(r"[$€£₹%,]", regex=True).any():
                notes.append(f"'{col}': stripped currency/percent/thousands symbols and converted to numbers.")
            bad = int(as_num.isna().sum() - s.isna().sum())
            if bad > 0:
                notes.append(f"'{col}': {bad} non-numeric value(s) were set to empty.")
            out[col] = as_num
            continue
        # Normalise text columns: trim stray whitespace (a common source of fake categories).
        trimmed = s.astype("string").str.strip()
        if not trimmed.equals(s.astype("string")):
            notes.append(f"'{col}': trimmed leading/trailing whitespace.")
        out[col] = trimmed.astype(object).where(trimmed.notna(), None)
    return out, notes


def load_csv(
    raw: bytes,
    filename: str,
    *,
    max_bytes: int = 50 * 1024 * 1024,
    existing_tables: set[str] | None = None,
) -> LoadedTable:
    """Validate and parse one uploaded CSV. Raises CSVValidationError with a user-facing message."""
    if not filename.lower().endswith((".csv", ".tsv", ".txt")):
        raise CSVValidationError(f"'{filename}' is not a CSV file (expected .csv, .tsv or .txt).")
    if len(raw) == 0:
        raise CSVValidationError(f"'{filename}' is empty.")
    if len(raw) > max_bytes:
        raise CSVValidationError(
            f"'{filename}' is {len(raw) / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB."
        )

    text, encoding = _decode(raw)
    if not text.strip():
        raise CSVValidationError(f"'{filename}' contains only whitespace.")
    delimiter = _sniff_delimiter(text[:20000])

    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    n_header = len(next(csv.reader([first_line], delimiter=delimiter)))
    bad_lines: list[list[str]] = []

    def _handle_bad_line(line: list[str]) -> list[str] | None:
        if all(not f.strip() for f in line[n_header:]):
            return line[:n_header]  # only trailing empty fields (e.g. "1,2,"): keep the row
        bad_lines.append(line)
        return None  # genuinely malformed: skip it and report

    try:
        # header=None + index_col=False: read the header ourselves so pandas neither renames duplicate
        # names ("a.1") nor silently turns leading columns into an index on ragged rows.
        raw_df = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            dtype=str,
            header=None,
            index_col=False,
            keep_default_na=True,
            skipinitialspace=True,
            on_bad_lines=_handle_bad_line,
            engine="python",
        )
    except pd.errors.EmptyDataError as exc:
        raise CSVValidationError(f"'{filename}' has no columns.") from exc
    except pd.errors.ParserError as exc:
        raise CSVValidationError(f"'{filename}' could not be parsed as CSV: {exc}") from exc

    if raw_df.shape[0] < 2 or raw_df.shape[1] < 1:
        raise CSVValidationError(f"'{filename}' needs a header row and at least one data row.")
    header = ["" if pd.isna(h) else str(h).strip() for h in raw_df.iloc[0]]
    df = raw_df.iloc[1:].reset_index(drop=True)
    df.columns = range(df.shape[1])

    warnings_out: list[str] = []
    if encoding not in ("utf-8", "utf-8-sig"):
        warnings_out.append(f"File was decoded as {encoding}, not UTF-8.")
    if delimiter != ",":
        warnings_out.append(f"Detected delimiter {delimiter!r}.")
    if bad_lines:
        warnings_out.append(f"Skipped {len(bad_lines)} malformed line(s) with the wrong number of fields.")

    cleaned, renames, col_notes = _clean_columns(header)
    df.columns = cleaned
    warnings_out.extend(col_notes)

    all_empty = [c for c in df.columns if df[c].isna().all()]
    if all_empty:
        df = df.drop(columns=all_empty)
        warnings_out.append(f"Dropped {len(all_empty)} completely empty column(s): {', '.join(all_empty)}.")
    blank_rows = int(df.isna().all(axis=1).sum())
    if blank_rows:
        df = df[~df.isna().all(axis=1)].reset_index(drop=True)
        warnings_out.append(f"Dropped {blank_rows} completely empty row(s).")
    if df.empty or df.shape[1] == 0:
        raise CSVValidationError(f"'{filename}' has no usable data after removing empty rows/columns.")

    df, type_notes = infer_types(df)
    warnings_out.extend(type_notes)

    name = table_name_from_filename(filename, existing_tables)
    return LoadedTable(
        name=name, df=df, source_filename=filename, warnings=warnings_out, column_renames=renames
    )
