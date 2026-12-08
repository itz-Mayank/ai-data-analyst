"""The DataCatalog owns the uploaded tables and the sandboxed DuckDB engine that queries them."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import duckdb
import pandas as pd

from analyst.data.loader import LoadedTable
from analyst.data.sql_guard import validate_read_only


class QueryError(RuntimeError):
    """A query failed to execute. The message is returned to the LLM so it can correct itself."""


@dataclass
class QueryResult:
    sql: str
    df: pd.DataFrame
    truncated: bool
    elapsed_ms: float
    cached: bool = False


@dataclass
class TableInfo:
    name: str
    source_filename: str
    rows: int
    columns: int
    warnings: list[str] = field(default_factory=list)


class DataCatalog:
    """Holds DataFrames for the session and answers read-only SQL over them.

    Safety: the connection runs with `enable_external_access = false` and `lock_configuration = true`,
    so queries cannot touch the filesystem or network even if the SQL guard were bypassed.
    """

    def __init__(self, *, max_result_rows: int = 5000, query_timeout_s: float = 20.0, cache_size: int = 128):
        self._con = duckdb.connect(database=":memory:", config={"enable_external_access": False})
        self._con.execute("SET lock_configuration = true")
        self._lock = threading.Lock()
        self._frames: dict[str, pd.DataFrame] = {}
        self._info: dict[str, TableInfo] = {}
        self.max_result_rows = max_result_rows
        self.query_timeout_s = query_timeout_s
        self._cache: OrderedDict[tuple[int, str], QueryResult] = OrderedDict()
        self._cache_size = cache_size
        self.version = 0  # bumped whenever tables change; part of the cache key
        self.cache_hits = 0

    # ----- tables -------------------------------------------------------------------------------
    def add_table(self, table: LoadedTable) -> TableInfo:
        with self._lock:
            tmp = f"__incoming_{table.name}"
            self._con.register(tmp, table.df)
            try:
                self._con.execute(f'CREATE OR REPLACE TABLE "{table.name}" AS SELECT * FROM "{tmp}"')
            finally:
                self._con.unregister(tmp)
            self._frames[table.name] = table.df
            info = TableInfo(
                name=table.name,
                source_filename=table.source_filename,
                rows=len(table.df),
                columns=table.df.shape[1],
                warnings=list(table.warnings),
            )
            self._info[table.name] = info
            self._invalidate()
            return info

    def remove_table(self, name: str) -> None:
        with self._lock:
            if name in self._frames:
                self._con.execute(f'DROP TABLE IF EXISTS "{name}"')
                self._frames.pop(name)
                self._info.pop(name)
                self._invalidate()

    def _invalidate(self) -> None:
        self.version += 1
        self._cache.clear()

    @property
    def table_names(self) -> list[str]:
        return list(self._frames)

    @property
    def tables(self) -> list[TableInfo]:
        return list(self._info.values())

    def frame(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            raise KeyError(f"Unknown table '{name}'. Available: {', '.join(self._frames) or 'none'}.")
        return self._frames[name]

    def is_empty(self) -> bool:
        return not self._frames

    # ----- queries ------------------------------------------------------------------------------
    def query(self, sql: str, *, max_rows: int | None = None, use_cache: bool = True) -> QueryResult:
        """Run a validated read-only query with a timeout and a row cap."""
        sql = validate_read_only(sql)
        cap = max_rows or self.max_result_rows
        key = (self.version, sql)
        if use_cache and key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            hit = self._cache[key]
            return QueryResult(sql=hit.sql, df=hit.df, truncated=hit.truncated, elapsed_ms=0.0, cached=True)

        start = time.perf_counter()
        with self._lock:
            cursor = self._con.cursor()
            timer = threading.Timer(self.query_timeout_s, cursor.interrupt)
            timer.start()
            try:
                cursor.execute(sql)
                # Fetch DataFrame chunks (keeps proper dtypes) until we have one row past the cap.
                chunks: list[pd.DataFrame] = []
                fetched = 0
                while fetched <= cap:
                    chunk = cursor.fetch_df_chunk(1)
                    if chunk.empty:
                        break
                    chunks.append(chunk)
                    fetched += len(chunk)
                columns = [d[0] for d in cursor.description] if cursor.description else []
            except duckdb.InterruptException as exc:
                raise QueryError(f"Query timed out after {self.query_timeout_s:.0f}s; simplify it.") from exc
            except duckdb.Error as exc:
                raise QueryError(_short_duckdb_error(exc)) from exc
            finally:
                timer.cancel()
                cursor.close()
        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=columns)
        truncated = len(df) > cap
        df = df.head(cap)
        df.columns = _dedupe([str(c) for c in df.columns])
        result = QueryResult(
            sql=sql, df=df, truncated=truncated, elapsed_ms=round((time.perf_counter() - start) * 1000, 1)
        )
        if use_cache:
            self._cache[key] = result
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return result

    # ----- schema description for the LLM -----------------------------------------------------------
    def describe_column(self, table: str, column: str) -> str:
        s = self.frame(table)[column]
        null_pct = s.isna().mean() * 100
        parts = [f"{column} ({_dtype_label(s)})"]
        if pd.api.types.is_datetime64_any_dtype(s):
            if s.notna().any():
                parts.append(f"range {s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}")
        elif pd.api.types.is_numeric_dtype(s):
            if s.notna().any():
                parts.append(f"min {_fmt(s.min())}, max {_fmt(s.max())}, mean {_fmt(s.mean())}")
        else:
            uniq = s.nunique(dropna=True)
            top = s.dropna().astype(str).value_counts().head(6).index.tolist()
            parts.append(f"{uniq} distinct, e.g. {', '.join(repr(v[:40]) for v in top)}")
        if null_pct > 0:
            parts.append(f"{null_pct:.1f}% null")
        return ", ".join(parts)

    def schema_text(self) -> str:
        if self.is_empty():
            return "No tables are loaded yet."
        lines: list[str] = []
        for info in self._info.values():
            lines.append(f'TABLE "{info.name}" ({info.rows:,} rows; from file {info.source_filename})')
            for col in self.frame(info.name).columns:
                lines.append(f"  - {self.describe_column(info.name, col)}")
        rels = self.relationships()
        if rels:
            lines.append("LIKELY JOIN KEYS (shared columns between tables):")
            lines.extend(f"  - {r}" for r in rels)
        return "\n".join(lines)

    def relationships(self) -> list[str]:
        """Columns that appear in more than one table and overlap in values: likely join keys."""
        names = list(self._frames)
        rels: list[str] = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                shared = set(self._frames[a].columns) & set(self._frames[b].columns)
                for col in sorted(shared):
                    va = set(self._frames[a][col].dropna().astype(str).unique()[:5000])
                    vb = set(self._frames[b][col].dropna().astype(str).unique()[:5000])
                    if va and vb and len(va & vb) / min(len(va), len(vb)) >= 0.5:
                        rels.append(f'"{a}".{col} = "{b}".{col}')
        return rels


def _dtype_label(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_float_dtype(s):
        return "decimal"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "timestamp"
    return "text"


def _fmt(v: float) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def _dedupe(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in columns:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 1
            out.append(c)
    return out


def _short_duckdb_error(exc: Exception) -> str:
    msg = str(exc).strip()
    # DuckDB errors can include a long "LINE 1: ..." caret block; keep the first useful lines.
    lines = [ln for ln in msg.splitlines() if ln.strip()]
    return " ".join(lines[:4])[:600]
