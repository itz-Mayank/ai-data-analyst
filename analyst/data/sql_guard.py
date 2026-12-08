"""Read-only SQL validation for LLM-generated queries.

This is the first of two safety layers. The second is the DuckDB connection itself, which runs with
external access disabled and a locked configuration (see catalog.py), so even a query that slipped
past this check could not read files, reach the network or install extensions.
"""

from __future__ import annotations

import re


class UnsafeSQLError(ValueError):
    """The query is not a single read-only SELECT. The message is returned to the LLM so it can retry."""


_ALLOWED_START = re.compile(r"^\s*(select|with|from|values|describe|summarize|show)\b", re.I)
# Statements are already restricted to SELECT/WITH by _ALLOWED_START; this catches anything smuggled
# further in. ("replace" is deliberately absent: DuckDB has a replace() string function.)
_FORBIDDEN_WORDS = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|attach|detach|copy|export|import|"
    r"install|load|pragma|call|checkpoint|vacuum|grant|revoke)\b",
    re.I,
)
_FORBIDDEN_FUNCS = re.compile(
    r"\b(read_\w+|glob|sniff_csv|parquet_\w+|query_table|query|getenv|current_setting|"
    r"duckdb_\w+|pg_\w+|sqlite_\w+|postgres_\w+|mysql_\w+)\s*\(",
    re.I,
)


def _strip_literals_and_comments(sql: str) -> str:
    """Blank out string literals, quoted identifiers and comments so keyword checks see only code."""
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if sql.startswith("--", i):
            j = sql.find("\n", i)
            i = n if j == -1 else j
            out.append(" ")
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            i = n if j == -1 else j + 2
            out.append(" ")
        elif ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n:
                if sql[j] == quote:
                    if j + 1 < n and sql[j + 1] == quote:  # escaped quote
                        j += 2
                        continue
                    break
                j += 1
            out.append(quote + " " * max(0, j - i - 1) + quote)
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_read_only(sql: str) -> str:
    """Return the cleaned query if it is a single read-only statement, else raise UnsafeSQLError."""
    if not sql or not sql.strip():
        raise UnsafeSQLError("The SQL query is empty.")
    cleaned = sql.strip().rstrip(";").strip()
    code = _strip_literals_and_comments(cleaned)
    if ";" in code:
        raise UnsafeSQLError("Only a single SQL statement is allowed (found ';').")
    if not _ALLOWED_START.match(code):
        raise UnsafeSQLError("Only read-only queries are allowed: start with SELECT or WITH.")
    bad_word = _FORBIDDEN_WORDS.search(code)
    if bad_word:
        raise UnsafeSQLError(
            f"Keyword '{bad_word.group(1).upper()}' is not allowed; queries must be read-only. "
            'If it is a column name, wrap it in double quotes, e.g. "update".'
        )
    bad_func = _FORBIDDEN_FUNCS.search(code)
    if bad_func:
        raise UnsafeSQLError(
            f"Function '{bad_func.group(1)}' is not allowed; query the loaded tables directly."
        )
    return cleaned
