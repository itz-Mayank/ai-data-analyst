"""The analyst's tools: schemas the LLM sees, argument validation, and the implementations.

Every tool returns a ToolOutput with
* `content`  - a compact text result sent back to the LLM (row samples, never whole tables), and
* `artifacts` - rich objects for the UI (DataFrames, Plotly figures, SQL) that never go to the LLM.

Tool errors are returned to the model as error results (not raised), so it can correct itself.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from analyst.analytics.anomalies import (
    detect_point_anomalies,
    detect_timeseries_anomalies,
    scan_numeric_columns,
)
from analyst.analytics.charts import (
    CHART_TYPES,
    ChartError,
    ChartSpec,
    anomaly_chart,
    build_chart,
    forecast_chart,
)
from analyst.analytics.forecast import forecast_series
from analyst.analytics.quality import assess_quality
from analyst.data.catalog import DataCatalog, QueryError
from analyst.data.sql_guard import UnsafeSQLError
from analyst.llm.base import ToolSpec

MAX_TOOL_RESULT_CHARS = 12_000
ANALYSIS_ROW_CAP = 1_000_000


@dataclass
class Artifact:
    kind: str  # "table" | "chart" | "code"
    title: str
    payload: Any  # DataFrame | plotly Figure | str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False
    artifacts: list[Artifact] = field(default_factory=list)
    summary: str = ""  # one line for the step log in the UI


class ToolArgumentError(ValueError):
    pass


def _validate(schema: dict[str, Any], args: dict[str, Any]) -> dict[str, Any]:
    """Small JSON-Schema subset validator: required keys, types, enums, ranges; drops unknown keys."""
    props: dict[str, Any] = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if args.get(k) in (None, "")]
    if missing:
        raise ToolArgumentError(f"Missing required argument(s): {', '.join(missing)}.")
    clean: dict[str, Any] = {}
    py_types = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list}
    for key, value in args.items():
        if key not in props or value is None:
            continue
        spec = props[key]
        expected = spec.get("type")
        if expected == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        if expected in ("integer", "number") and isinstance(value, str):
            try:
                value = int(value) if expected == "integer" else float(value)
            except ValueError as exc:
                raise ToolArgumentError(f"'{key}' must be a {expected}.") from exc
        wrong_type = expected is not None and not isinstance(value, py_types[expected])
        bool_as_number = expected in ("integer", "number") and isinstance(value, bool)
        if wrong_type or bool_as_number:
            raise ToolArgumentError(f"'{key}' must be of type {expected}.")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolArgumentError(f"'{key}' must be one of {spec['enum']}, got {value!r}.")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolArgumentError(f"'{key}' must be >= {spec['minimum']}.")
        if "maximum" in spec and value > spec["maximum"]:
            raise ToolArgumentError(f"'{key}' must be <= {spec['maximum']}.")
        clean[key] = value
    return clean


def _df_to_text(df: pd.DataFrame, max_rows: int) -> str:
    shown = df.head(max_rows).copy()
    for c in shown.columns:
        if pd.api.types.is_float_dtype(shown[c]):
            shown[c] = shown[c].round(4)
        elif pd.api.types.is_datetime64_any_dtype(shown[c]):
            all_midnight = (shown[c].dropna() == shown[c].dropna().dt.normalize()).all()
            shown[c] = shown[c].dt.strftime("%Y-%m-%d" if all_midnight else "%Y-%m-%d %H:%M:%S")
    text = shown.to_csv(index=False)
    if len(df) > max_rows:
        text += f"... ({len(df) - max_rows:,} more rows not shown)\n"
    return text


PURPOSE = {"type": "string", "description": "One short sentence: why you are running this step (shown to the user)."}


class ToolBox:
    """Binds tool specs to implementations for one DataCatalog."""

    def __init__(self, catalog: DataCatalog, *, max_rows_to_llm: int = 50):
        self.catalog = catalog
        self.max_rows_to_llm = max_rows_to_llm
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolOutput]] = {
            "run_sql": self.run_sql,
            "create_chart": self.create_chart,
            "describe_table": self.describe_table,
            "detect_anomalies": self.detect_anomalies,
            "forecast": self.forecast,
            "check_data_quality": self.check_data_quality,
        }
        self.specs = self._build_specs()
        self._spec_by_name = {s.name: s for s in self.specs}

    # ----- specs ------------------------------------------------------------------------------------
    def _build_specs(self) -> list[ToolSpec]:
        source = {
            "table": {"type": "string", "description": "Name of a loaded table."},
            "sql": {"type": "string", "description": "Optional read-only SELECT producing the input rows "
                                                     "(use instead of `table` for joins/filters)."},
        }
        return [
            ToolSpec(
                "run_sql",
                "Run one read-only DuckDB SQL query (SELECT/WITH only) over the loaded tables and get the "
                "result rows. Use it to compute every number you report. Results over "
                f"{self.max_rows_to_llm} rows are truncated in what you see (the user sees up to "
                f"{self.catalog.max_result_rows}). Aggregate in SQL rather than fetching raw rows.",
                {"type": "object", "properties": {
                    "sql": {"type": "string", "description": "A single DuckDB SELECT statement."},
                    "title": {"type": "string", "description": "Short title for the result table shown to the user."},
                    "purpose": PURPOSE,
                }, "required": ["sql", "purpose"], "additionalProperties": False},
            ),
            ToolSpec(
                "create_chart",
                "Create a chart for the user from a SQL query result. The query should return exactly the "
                "columns to plot, already aggregated and sorted. line/area: change over time (x = date). "
                "bar/horizontal_bar: compare categories (horizontal for long labels or >6 bars). pie: share of "
                "a whole with <= 6 parts. scatter: relationship of two numeric columns. histogram/box: "
                "distribution of one numeric column (x). `color` splits into series (<= 8).",
                {"type": "object", "properties": {
                    "sql": {"type": "string", "description": "Read-only SELECT returning the chart data."},
                    "chart_type": {"type": "string", "enum": list(CHART_TYPES)},
                    "x": {"type": "string", "description": "Result column for the x axis / categories / labels."},
                    "y": {"type": "string", "description": "Result column for values (omit for histogram)."},
                    "color": {"type": "string", "description": "Optional result column that splits the series."},
                    "title": {"type": "string", "description": "Chart title that states what it shows."},
                    "purpose": PURPOSE,
                }, "required": ["sql", "chart_type", "x", "title", "purpose"], "additionalProperties": False},
            ),
            ToolSpec(
                "describe_table",
                "Get detailed statistics for every column of a table plus 5 sample rows. Use when the schema "
                "summary is not enough (e.g. to see exact category spellings).",
                {"type": "object", "properties": {"table": source["table"], "purpose": PURPOSE},
                 "required": ["table", "purpose"], "additionalProperties": False},
            ),
            ToolSpec(
                "detect_anomalies",
                "Detect anomalies with robust statistics and get a reason for each flag. mode='timeseries' "
                "aggregates value_column per period (day/week/month) and flags periods that deviate from a "
                "rolling baseline (needs date_column). mode='point' flags individual rows with extreme values "
                "(optionally within each group_by category). mode='scan' summarises outliers across all numeric "
                "columns of a table. Provide `table` or `sql` as the input.",
                {"type": "object", "properties": {
                    **source,
                    "mode": {"type": "string", "enum": ["timeseries", "point", "scan"]},
                    "value_column": {"type": "string", "description": "Numeric column to analyse."},
                    "date_column": {"type": "string", "description": "Date column (timeseries mode)."},
                    "group_by": {"type": "string", "description": "Optional category column (point mode)."},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count", "median", "max"],
                            "description": "Aggregation per period (timeseries mode). Default sum."},
                    "freq": {"type": "string", "enum": ["D", "W", "MS"],
                             "description": "Period size: D day, W week, MS month. Default: automatic."},
                    "threshold": {"type": "number", "minimum": 2, "maximum": 10,
                                  "description": "Robust z-score cut-off. Default 3.5."},
                    "purpose": PURPOSE,
                }, "required": ["mode", "purpose"], "additionalProperties": False},
            ),
            ToolSpec(
                "forecast",
                "Forecast a time series (sum of value_column per period) for the next `periods` periods using "
                "a transparent trend + seasonality baseline, with a 95% range and a backtest error. "
                "Provide `table` or `sql` as the input.",
                {"type": "object", "properties": {
                    **source,
                    "date_column": {"type": "string"},
                    "value_column": {"type": "string"},
                    "periods": {"type": "integer", "minimum": 1, "maximum": 36},
                    "freq": {"type": "string", "enum": ["D", "W", "MS"]},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count"]},
                    "purpose": PURPOSE,
                }, "required": ["date_column", "value_column", "purpose"], "additionalProperties": False},
            ),
            ToolSpec(
                "check_data_quality",
                "Run data quality checks on a table: missing values, duplicates, inconsistent labels, "
                "unexpected negatives, extreme outliers, future dates. Returns a 0-100 score and issues.",
                {"type": "object", "properties": {"table": source["table"], "purpose": PURPOSE},
                 "required": ["table", "purpose"], "additionalProperties": False},
            ),
        ]

    # ----- dispatch -----------------------------------------------------------------------------------
    def execute(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        if name not in self._handlers:
            return ToolOutput(f"Unknown tool '{name}'. Available: {', '.join(self._handlers)}.", is_error=True,
                              summary="unknown tool")
        try:
            args = _validate(self._spec_by_name[name].parameters, arguments)
            out = self._handlers[name](args)
        except (ToolArgumentError, UnsafeSQLError, QueryError, ChartError, KeyError, TypeError, ValueError) as exc:
            msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
            return ToolOutput(f"{type(exc).__name__}: {msg}", is_error=True, summary=str(msg)[:160])
        if len(out.content) > MAX_TOOL_RESULT_CHARS:
            out.content = out.content[:MAX_TOOL_RESULT_CHARS] + "\n...[truncated]"
        return out

    def _input_frame(self, args: dict[str, Any]) -> tuple[pd.DataFrame, str]:
        if args.get("sql"):
            # Analysis inputs need all rows, not the display cap used for result tables.
            res = self.catalog.query(args["sql"], max_rows=ANALYSIS_ROW_CAP)
            if res.truncated:
                raise ToolArgumentError(f"The input query returned more than {ANALYSIS_ROW_CAP:,} rows; "
                                        "aggregate or filter it first.")
            return res.df, "query result"
        if args.get("table"):
            return self.catalog.frame(args["table"]), args["table"]
        if len(self.catalog.table_names) == 1:
            name = self.catalog.table_names[0]
            return self.catalog.frame(name), name
        raise ToolArgumentError("Provide `table` or `sql`.")

    # ----- implementations ----------------------------------------------------------------------------
    def run_sql(self, args: dict[str, Any]) -> ToolOutput:
        res = self.catalog.query(args["sql"])
        df = res.df
        title = args.get("title") or "Query result"
        header = (f"{len(df):,} row(s){' (TRUNCATED at the row cap)' if res.truncated else ''}; "
                  f"columns: {', '.join(df.columns)}{'; served from cache' if res.cached else ''}.\n")
        if df.empty:
            header = "Query returned 0 rows. Check filters and exact category spellings (describe_table).\n"
        artifacts = [Artifact("code", "SQL", res.sql, {"language": "sql", "purpose": args.get("purpose", "")})]
        if not df.empty:
            artifacts.append(Artifact("table", title, df, {"sql": res.sql, "truncated": res.truncated}))
        return ToolOutput(header + _df_to_text(df, self.max_rows_to_llm), artifacts=artifacts,
                          summary=f"{len(df):,} rows in {res.elapsed_ms:.0f} ms{' (cached)' if res.cached else ''}")

    def create_chart(self, args: dict[str, Any]) -> ToolOutput:
        res = self.catalog.query(args["sql"])
        spec = ChartSpec(chart_type=args["chart_type"], x=args["x"], y=args.get("y"), color=args.get("color"),
                         title=args.get("title", ""))
        fig = build_chart(res.df, spec)
        return ToolOutput(
            f"Chart '{spec.title}' ({spec.chart_type}) created from {len(res.df):,} rows and shown to the user. "
            f"Data:\n{_df_to_text(res.df, 30)}",
            artifacts=[Artifact("chart", spec.title, fig, {"sql": res.sql, "data": res.df}),
                       Artifact("code", "SQL", res.sql, {"language": "sql", "purpose": args.get("purpose", "")})],
            summary=f"{spec.chart_type} chart from {len(res.df):,} rows",
        )

    def describe_table(self, args: dict[str, Any]) -> ToolOutput:
        name = args["table"]
        df = self.catalog.frame(name)
        lines = [f"Table '{name}': {len(df):,} rows x {df.shape[1]} columns."]
        lines += [f"- {self.catalog.describe_column(name, c)}" for c in df.columns]
        lines.append("Sample rows:\n" + _df_to_text(df, 5))
        return ToolOutput("\n".join(lines), summary=f"{df.shape[1]} columns described")

    def detect_anomalies(self, args: dict[str, Any]) -> ToolOutput:
        df, label = self._input_frame(args)
        mode = args["mode"]
        threshold = float(args.get("threshold", 3.5))
        if mode == "scan":
            overview = scan_numeric_columns(df, threshold=threshold)
            return ToolOutput(f"Outlier scan of {label} (|robust z| >= {threshold}):\n" + _df_to_text(overview, 30),
                              artifacts=[Artifact("table", f"Outlier scan: {label}", overview)],
                              summary=f"scanned {len(overview)} numeric columns")
        if not args.get("value_column"):
            raise ToolArgumentError("value_column is required for timeseries and point modes.")
        if mode == "timeseries":
            if not args.get("date_column"):
                raise ToolArgumentError("date_column is required for timeseries mode.")
            rep = detect_timeseries_anomalies(df, args["date_column"], args["value_column"],
                                              agg=args.get("agg", "sum"), freq=args.get("freq"), threshold=threshold)
            fig = anomaly_chart(rep.baseline, rep.flagged, args["value_column"].replace("_", " "),
                                f"Anomalies in {rep.params['agg']} of {args['value_column'].replace('_', ' ')}")
            artifacts = [Artifact("chart", "Anomalies over time", fig)]
        else:
            context = [c for c in df.columns if c.endswith("_id") or pd.api.types.is_datetime64_any_dtype(df[c])][:3]
            rep = detect_point_anomalies(df, args["value_column"], threshold=threshold,
                                         group_by=args.get("group_by"), context_columns=context)
            artifacts = []
        if not rep.flagged.empty:
            artifacts.append(Artifact("table", f"Flagged anomalies ({len(rep.flagged)})", rep.flagged))
        reasons = "\n".join(f"- {r}" for r in rep.flagged["reason"].head(15))
        content = f"{rep.summary}\nMethod: {rep.method}.\n" + (f"Top flags:\n{reasons}" if reasons else "No anomalies found.")
        return ToolOutput(content, artifacts=artifacts, summary=f"{len(rep.flagged)} anomalies ({rep.method})")

    def forecast(self, args: dict[str, Any]) -> ToolOutput:
        df, _ = self._input_frame(args)
        res = forecast_series(df, args["date_column"], args["value_column"], periods=int(args.get("periods", 6)),
                              freq=args.get("freq"), agg=args.get("agg", "sum"))
        label = args["value_column"].replace("_", " ")
        fig = forecast_chart(res.frame, label, f"Forecast: {label}")
        fut = res.frame[res.frame["kind"] == "forecast"][["period", "forecast", "lower", "upper"]]
        fut = fut.round({"forecast": 2, "lower": 2, "upper": 2})
        return ToolOutput(f"{res.explanation}\nForecast:\n{_df_to_text(fut, 36)}",
                          artifacts=[Artifact("chart", f"Forecast: {label}", fig),
                                     Artifact("table", "Forecast values", fut.reset_index(drop=True))],
                          summary=f"{len(fut)} periods forecast" + (f", backtest MAPE {res.mape:.1f}%" if res.mape else ""))

    def check_data_quality(self, args: dict[str, Any]) -> ToolOutput:
        name = args["table"]
        rep = assess_quality(self.catalog.frame(name), name)
        issues = pd.DataFrame([vars(i) for i in rep.issues]) if rep.issues else pd.DataFrame()
        artifacts = [Artifact("table", f"Data quality issues: {name}", issues)] if not issues.empty else []
        return ToolOutput(rep.to_text(), artifacts=artifacts, summary=f"score {rep.score}/100, {len(rep.issues)} issues")


def format_args_for_log(args: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in args.items() if k != "purpose"}, default=str)[:500]
