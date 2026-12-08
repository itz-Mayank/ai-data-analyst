"""Chart construction: a validated ChartSpec -> Plotly figure, with one consistent visual system.

Visual rules (from the data-viz guidelines this project follows):
* categorical hues come from one validated, CVD-checked palette, assigned in fixed order;
* one y-axis only (no dual axes); thin 2px lines; bars with rounded data-ends and a gap between them;
* recessive grid and axes; legend shown only when there are 2+ series;
* scatter/pie with many categories fold the tail into "Other" instead of inventing hues.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import plotly.graph_objects as go

# Validated categorical palette (light surface), fixed order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACCENT = PALETTE[0]
ANOMALY = "#dc3c3d"  # status: critical (always paired with a label/legend, never colour alone)
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

CHART_TYPES = ("bar", "horizontal_bar", "line", "area", "pie", "scatter", "histogram", "box")
MAX_CATEGORIES = 25
MAX_SERIES = 8


class ChartError(ValueError):
    """The chart request does not match the data. Returned to the LLM so it can fix the spec."""


@dataclass
class ChartSpec:
    chart_type: str
    x: str
    y: str | None = None
    color: str | None = None
    title: str = ""
    x_label: str | None = None
    y_label: str | None = None
    extra: dict = field(default_factory=dict)


def base_layout(fig: go.Figure, title: str, show_legend: bool) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 16, "color": INK}},
        font={"family": FONT, "size": 12, "color": INK_2},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        colorway=PALETTE,
        margin={"l": 56, "r": 24, "t": 56, "b": 48},
        showlegend=show_legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0, "title": None},
        hoverlabel={"font": {"family": FONT}},
        bargap=0.25,
        bargroupgap=0.08,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, title_font={"color": INK_2})
    fig.update_yaxes(gridcolor=GRID, zeroline=True, zerolinecolor=AXIS, linecolor=AXIS,
                     title_font={"color": INK_2})
    return fig


def _require(df: pd.DataFrame, *cols: str | None) -> None:
    missing = [c for c in cols if c and c not in df.columns]
    if missing:
        raise ChartError(f"Column(s) {missing} not in the query result. Available: {list(df.columns)}.")


def _fold_categories(df: pd.DataFrame, cat: str, val: str | None, limit: int) -> pd.DataFrame:
    """Keep the top `limit-1` categories by value and fold the rest into 'Other'."""
    if df[cat].nunique() <= limit:
        return df
    order = df.groupby(cat)[val].sum().sort_values(ascending=False) if val else df[cat].value_counts()
    keep = set(order.index[: limit - 1])
    out = df.copy()
    out[cat] = out[cat].where(out[cat].isin(keep), "Other")
    if val:
        # Re-aggregate so "Other" is one mark per x position (sum of the folded categories).
        group_cols = [c for c in out.columns if c != val]
        out = out.groupby(group_cols, dropna=False, as_index=False, sort=False)[val].sum()
    return out


def build_chart(df: pd.DataFrame, spec: ChartSpec) -> go.Figure:
    if df.empty:
        raise ChartError("The query returned no rows, so there is nothing to chart.")
    ct = spec.chart_type
    if ct not in CHART_TYPES:
        raise ChartError(f"Unknown chart_type '{ct}'. Use one of {CHART_TYPES}.")
    _require(df, spec.x, spec.y, spec.color)
    if ct not in ("histogram", "pie", "box") and not spec.y:
        raise ChartError(f"A {ct} chart needs a y column.")
    if spec.color and df[spec.color].nunique() > MAX_SERIES:
        df = _fold_categories(df, spec.color, spec.y, MAX_SERIES)

    x_title = spec.x_label or spec.x.replace("_", " ")
    y_title = spec.y_label or (spec.y.replace("_", " ") if spec.y else "count")
    series = list(dict.fromkeys(df[spec.color].tolist())) if spec.color else [None]
    color_of = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(series)}
    fig = go.Figure()

    if ct in ("bar", "horizontal_bar"):
        horizontal = ct == "horizontal_bar"
        data = df if spec.color else _fold_categories(df, spec.x, spec.y, MAX_CATEGORIES)
        for s in series:
            part = data if s is None else data[data[spec.color] == s]
            fig.add_bar(
                x=part[spec.y] if horizontal else part[spec.x],
                y=part[spec.x] if horizontal else part[spec.y],
                orientation="h" if horizontal else "v",
                name=str(s) if s is not None else y_title,
                marker={"color": color_of[s], "cornerradius": 4, "line": {"width": 0}},
                hovertemplate=f"{x_title}: %{{{'y' if horizontal else 'x'}}}<br>{y_title}: "
                              f"%{{{'x' if horizontal else 'y'}:,.2f}}<extra>{s if s is not None else ''}</extra>",
            )
        if horizontal:
            fig.update_yaxes(autorange="reversed", type="category")
            fig.update_xaxes(title_text=y_title, showgrid=True, gridcolor=GRID)
            fig.update_yaxes(title_text=None, showgrid=False)
        else:
            fig.update_xaxes(title_text=x_title)
            fig.update_yaxes(title_text=y_title)
        fig.update_layout(barmode="group")
    elif ct in ("line", "area"):
        for s in series:
            part = df if s is None else df[df[spec.color] == s]
            part = part.sort_values(spec.x)
            fig.add_scatter(
                x=part[spec.x], y=part[spec.y], mode="lines+markers" if len(part) <= 40 else "lines",
                name=str(s) if s is not None else y_title,
                line={"width": 2, "color": color_of[s]}, marker={"size": 8, "color": color_of[s]},
                fill="tozeroy" if ct == "area" and len(series) == 1 else None,
                fillcolor="rgba(37,125,224,0.12)" if ct == "area" and len(series) == 1 else None,
                hovertemplate=f"{x_title}: %{{x}}<br>{y_title}: %{{y:,.2f}}<extra>{s if s is not None else ''}</extra>",
            )
        fig.update_xaxes(title_text=x_title)
        fig.update_yaxes(title_text=y_title, rangemode="tozero" if ct == "area" else "normal")
        fig.update_layout(hovermode="x unified")
    elif ct == "pie":
        values = spec.y
        data = df if values else df[spec.x].value_counts().rename_axis(spec.x).reset_index(name="count")
        values = values or "count"
        data = _fold_categories(data, spec.x, values, MAX_SERIES)
        fig.add_pie(
            labels=data[spec.x], values=data[values], hole=0.55, sort=True,
            marker={"colors": PALETTE[: len(data)], "line": {"color": "#ffffff", "width": 2}},
            textinfo="label+percent", textposition="outside",
            hovertemplate="%{label}: %{value:,.2f} (%{percent})<extra></extra>",
        )
    elif ct == "scatter":
        if spec.color and df[spec.color].nunique() > 3:
            # Only the first three hues stay distinguishable when every pair is on screen together.
            df = _fold_categories(df, spec.color, None, 3)
            series = list(dict.fromkeys(df[spec.color].tolist()))
            color_of = {s: PALETTE[i] for i, s in enumerate(series)}
        for s in series:
            part = df if s is None else df[df[spec.color] == s]
            fig.add_scatter(
                x=part[spec.x], y=part[spec.y], mode="markers", name=str(s) if s is not None else y_title,
                marker={"size": 8, "color": color_of[s], "opacity": 0.8, "line": {"width": 1, "color": "#ffffff"}},
                hovertemplate=f"{x_title}: %{{x:,.2f}}<br>{y_title}: %{{y:,.2f}}<extra>{s if s is not None else ''}</extra>",
            )
        fig.update_xaxes(title_text=x_title, showgrid=True, gridcolor=GRID)
        fig.update_yaxes(title_text=y_title)
    elif ct == "histogram":
        if not pd.api.types.is_numeric_dtype(df[spec.x]):
            raise ChartError(f"Histogram needs a numeric x column; '{spec.x}' is not numeric.")
        fig.add_histogram(x=df[spec.x], marker={"color": ACCENT, "line": {"color": "#ffffff", "width": 1}},
                          nbinsx=int(spec.extra.get("bins", 40)), name=x_title,
                          hovertemplate=f"{x_title}: %{{x}}<br>rows: %{{y}}<extra></extra>")
        fig.update_xaxes(title_text=x_title)
        fig.update_yaxes(title_text="rows")
    elif ct == "box":
        target = spec.y or spec.x
        if not pd.api.types.is_numeric_dtype(df[target]):
            raise ChartError(f"Box plot needs a numeric column; '{target}' is not numeric.")
        if spec.y:
            groups = list(dict.fromkeys(df[spec.x].tolist()))[:MAX_CATEGORIES]
            for g in groups:
                fig.add_box(y=df.loc[df[spec.x] == g, spec.y], name=str(g), marker_color=ACCENT,
                            line={"width": 1.5}, boxpoints="outliers")
            fig.update_xaxes(title_text=x_title)
            fig.update_yaxes(title_text=y_title)
        else:
            fig.add_box(y=df[spec.x], name=x_title, marker_color=ACCENT, boxpoints="outliers")

    show_legend = len(series) > 1 and ct not in ("pie", "box")
    return base_layout(fig, spec.title or f"{y_title} by {x_title}", show_legend)


def anomaly_chart(baseline: pd.DataFrame, flagged: pd.DataFrame, value_label: str, title: str) -> go.Figure:
    """Time series with its expected band and the flagged periods marked."""
    fig = go.Figure()
    fig.add_scatter(x=baseline["period"], y=baseline["expected_high"], mode="lines", line={"width": 0},
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=baseline["period"], y=baseline["expected_low"].clip(lower=0), mode="lines", line={"width": 0},
                    fill="tonexty", fillcolor="rgba(37,125,224,0.12)", name="expected range", hoverinfo="skip")
    fig.add_scatter(x=baseline["period"], y=baseline["value"], mode="lines", name=value_label,
                    line={"width": 2, "color": ACCENT},
                    hovertemplate="%{x|%Y-%m-%d}: %{y:,.2f}<extra></extra>")
    if not flagged.empty:
        fig.add_scatter(x=flagged["period"], y=flagged["value"], mode="markers", name="anomaly",
                        marker={"size": 11, "color": ANOMALY, "symbol": "diamond", "line": {"width": 2, "color": "#ffffff"}},
                        customdata=flagged[["reason"]], hovertemplate="%{customdata[0]}<extra></extra>")
    fig.update_yaxes(title_text=value_label)
    fig.update_layout(hovermode="closest")
    return base_layout(fig, title, True)


def forecast_chart(frame: pd.DataFrame, value_label: str, title: str) -> go.Figure:
    hist = frame[frame["kind"] == "history"]
    fut = frame[frame["kind"] == "forecast"]
    fig = go.Figure()
    fig.add_scatter(x=fut["period"], y=fut["upper"], mode="lines", line={"width": 0}, hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=fut["period"], y=fut["lower"], mode="lines", line={"width": 0}, fill="tonexty",
                    fillcolor="rgba(244,114,48,0.15)", name="95% range", hoverinfo="skip")
    fig.add_scatter(x=hist["period"], y=hist["actual"], mode="lines", name="actual", line={"width": 2, "color": ACCENT},
                    hovertemplate="%{x|%Y-%m-%d}: %{y:,.0f}<extra>actual</extra>")
    bridge = pd.concat([hist.tail(1).assign(forecast=hist.tail(1)["actual"]), fut])
    fig.add_scatter(x=bridge["period"], y=bridge["forecast"], mode="lines+markers", name="forecast",
                    line={"width": 2, "color": PALETTE[1], "dash": "dash"}, marker={"size": 8},
                    hovertemplate="%{x|%Y-%m-%d}: %{y:,.0f}<extra>forecast</extra>")
    fig.update_yaxes(title_text=value_label)
    fig.update_layout(hovermode="x unified")
    return base_layout(fig, title, True)
