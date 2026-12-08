"""Automatic dashboard: infer column roles, then build KPIs, charts and plain-English insights.

Runs without an LLM, so the app is useful (and demoable) even before an API key is configured.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go

from analyst.analytics.anomalies import _auto_freq, detect_timeseries_anomalies
from analyst.analytics.charts import ChartSpec, anomaly_chart, build_chart

_MEASURE_HINT = re.compile(r"revenue|sales|amount|total|price|profit|cost|spend|value|qty|quantity|units|income", re.I)
_ID_HINT = re.compile(r"(^id$|_id$|^id_|code$|zip|phone|postal)", re.I)


@dataclass
class ColumnRoles:
    date: str | None
    measures: list[str]
    dimensions: list[str]


@dataclass
class Kpi:
    label: str
    value: str
    delta: str | None = None
    help: str | None = None


@dataclass
class Dashboard:
    table: str
    roles: ColumnRoles
    kpis: list[Kpi] = field(default_factory=list)
    charts: list[go.Figure] = field(default_factory=list)
    insights: list[str] = field(default_factory=list)


def infer_roles(df: pd.DataFrame) -> ColumnRoles:
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    date = next((c for c in dates if re.search(r"order|date|time", c)), dates[0] if dates else None)
    numeric = [c for c in df.select_dtypes("number").columns if not _ID_HINT.search(c)]
    # Prefer columns whose name sounds like a business measure; then by magnitude of their sum.
    measures = sorted(numeric, key=lambda c: (not _MEASURE_HINT.search(c), -float(df[c].abs().sum() or 0)))
    dimensions = [
        c for c in df.columns
        if c not in numeric and c not in dates and not _ID_HINT.search(c)
        and 2 <= df[c].nunique(dropna=True) <= 30
    ]
    return ColumnRoles(date=date, measures=measures, dimensions=dimensions)


def _fmt(v: float) -> str:
    av = abs(v)
    if av >= 1e9:
        return f"{v / 1e9:,.2f}B"
    if av >= 1e6:
        return f"{v / 1e6:,.2f}M"
    if av >= 1e4:
        return f"{v / 1e3:,.1f}K"
    return f"{v:,.2f}".rstrip("0").rstrip(".")


def _last_period_partial(dates: pd.Series, freq: str) -> bool:
    """True when the data stops before the end of its last period (e.g. ends on the 10th of a month)."""
    last = dates.max()
    period_end = {"D": last.normalize(), "W": last + pd.offsets.Week(weekday=6, n=0),
                  "MS": last + pd.offsets.MonthEnd(0)}.get(freq, last)
    return last.normalize() < pd.Timestamp(period_end).normalize()


def build_dashboard(df: pd.DataFrame, table: str) -> Dashboard:
    roles = infer_roles(df)
    dash = Dashboard(table=table, roles=roles)
    measure = roles.measures[0] if roles.measures else None

    dash.kpis.append(Kpi("Rows", f"{len(df):,}"))
    if measure:
        total = float(df[measure].sum())
        dash.kpis.append(Kpi(f"Total {measure.replace('_', ' ')}", _fmt(total)))
        dash.kpis.append(Kpi(f"Average {measure.replace('_', ' ')}", _fmt(float(df[measure].mean()))))

    # Trend over time + period-over-period change.
    if roles.date and measure:
        freq = _auto_freq(df[roles.date].dropna())
        ts = df.set_index(roles.date)[measure].resample(freq).sum().reset_index()
        ts.columns = ["period", measure]
        last_full = ts.iloc[:-1] if len(ts) > 2 and _last_period_partial(df[roles.date], freq) else ts
        if len(last_full) >= 2:
            cur, prev = float(last_full[measure].iloc[-1]), float(last_full[measure].iloc[-2])
            if prev:
                change = (cur / prev - 1) * 100
                dash.kpis.append(Kpi(f"Last period {measure.replace('_', ' ')}", _fmt(cur), f"{change:+.1f}% vs prior",
                                     help=f"Most recent complete period ({last_full['period'].iloc[-1]:%Y-%m-%d})."))
        if len(ts) >= 3:
            unit = {"D": "Daily", "W": "Weekly", "MS": "Monthly"}.get(freq, "")
            dash.charts.append(build_chart(ts, ChartSpec("line", "period", measure,
                                                         title=f"{unit} {measure.replace('_', ' ')}")))
            first, last = float(ts[measure].iloc[0]), float(last_full[measure].iloc[-1])
            if first:
                dash.insights.append(
                    f"{measure.replace('_', ' ').capitalize()} moved from {_fmt(first)} in the first period to "
                    f"{_fmt(last)} in the latest complete period ({(last / first - 1) * 100:+.0f}%).")
            peak = ts.loc[ts[measure].idxmax()]
            dash.insights.append(f"Peak period: {peak['period']:%Y-%m-%d} with {_fmt(float(peak[measure]))}.")
        try:
            # Weekly resolution finds short-lived events that a monthly trend would average away.
            span = (df[roles.date].max() - df[roles.date].min()).days
            rep = detect_timeseries_anomalies(df, roles.date, measure, freq="W" if span > 92 else "D")
            if not rep.flagged.empty:
                dash.charts.append(anomaly_chart(rep.baseline, rep.flagged, measure.replace("_", " "),
                                                 f"Anomalies in {measure.replace('_', ' ')} over time"))
                dash.insights.append(f"{len(rep.flagged)} unusual period(s) detected. Largest: {rep.flagged['reason'].iloc[0]}")
        except (ValueError, TypeError):
            pass

    # Breakdown by the most useful dimensions.
    for dim in roles.dimensions[:3]:
        if measure:
            agg = df.groupby(dim, dropna=True)[measure].sum().sort_values(ascending=False).reset_index()
            share = agg[measure] / agg[measure].sum() if agg[measure].sum() else agg[measure] * 0
            top = agg.iloc[0]
            # Ignore slivers (<1%) when naming the lowest category: they are usually label typos.
            meaningful = agg[share >= 0.01]
            low = meaningful.iloc[-1] if len(meaningful) else agg.iloc[-1]
            low_share = share[low.name]
            slivers = int((share < 0.01).sum())
            dash.insights.append(
                f"Top {dim.replace('_', ' ')} by {measure.replace('_', ' ')}: {top[dim]} "
                f"({_fmt(float(top[measure]))}, {share.iloc[0]:.0%} of total); lowest: {low[dim]} ({low_share:.0%})."
                + (f" {slivers} tiny {dim.replace('_', ' ')} value(s) under 1% look like label variants "
                   f"(see Data quality)." if slivers else ""))
            chart_type = "pie" if len(agg) <= 5 else "horizontal_bar"
            dash.charts.append(build_chart(agg.head(15), ChartSpec(
                chart_type, dim, measure, title=f"{measure.replace('_', ' ').capitalize()} by {dim.replace('_', ' ')}")))
        else:
            counts = df[dim].value_counts().reset_index()
            counts.columns = [dim, "rows"]
            dash.charts.append(build_chart(counts.head(15), ChartSpec("horizontal_bar", dim, "rows",
                                                                      title=f"Rows by {dim.replace('_', ' ')}")))

    if measure and len(roles.measures) >= 2:
        other = roles.measures[1]
        corr = df[[measure, other]].corr().iloc[0, 1]
        if pd.notna(corr) and abs(corr) >= 0.3:
            dash.insights.append(f"{measure} and {other} are {'positively' if corr > 0 else 'negatively'} "
                                 f"correlated (r = {corr:.2f}).")
    if not dash.insights:
        dash.insights.append("Add a date column and a numeric measure to unlock trends and breakdowns.")
    return dash
