"""Anomaly detection that explains itself.

Two complementary detectors, both robust to the outliers they are hunting (median/MAD, not mean/std):

* Point anomalies - individual rows whose value is far from the column's typical range.
  Score = modified z-score  0.6745 * (x - median) / MAD  (Iglewicz & Hoaglin), flagged above 3.5.
* Time-series anomalies - periods (day/week/month) whose aggregate deviates from a rolling median
  baseline of the surrounding periods. This catches "a spike on one day" even when no single row is odd.

Each flag carries a plain-English reason with the observed value, the expected value and the score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAD_SCALE = 0.6745


@dataclass
class AnomalyReport:
    method: str
    column: str
    flagged: pd.DataFrame  # one row per anomaly, with a 'reason' column
    summary: str
    baseline: pd.DataFrame | None = None  # time series with expected band, for charting
    params: dict = field(default_factory=dict)


def robust_z(values: pd.Series) -> pd.Series:
    """Modified z-score. Falls back to mean absolute deviation when MAD is 0 (many identical values)."""
    med = values.median()
    mad = (values - med).abs().median()
    if mad and mad > 0:
        return MAD_SCALE * (values - med) / mad
    mean_ad = (values - med).abs().mean()
    if mean_ad and mean_ad > 0:
        return (values - med) / (1.253314 * mean_ad)
    return pd.Series(0.0, index=values.index)


def _fmt(v: float) -> str:
    return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"


def _signed_log(values: pd.Series) -> pd.Series:
    return np.sign(values) * np.log1p(values.abs())


def is_heavily_skewed(values: pd.Series) -> bool:
    """Business amounts (revenue, order size) are usually right-skewed: a big order is not an error.
    For those, distances are measured on a log scale, i.e. in multiplicative terms."""
    v = values.dropna()
    return len(v) >= 20 and (v >= 0).mean() >= 0.95 and float(v.skew()) > 2.0


def detect_point_anomalies(
    df: pd.DataFrame,
    column: str,
    *,
    threshold: float = 3.5,
    group_by: str | None = None,
    context_columns: list[str] | None = None,
    max_results: int = 50,
) -> AnomalyReport:
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise TypeError(f"Column '{column}' is not numeric; anomaly detection needs a numeric column.")

    data = df[df[column].notna()].copy()
    data[column] = data[column].astype(float)
    log_scale = is_heavily_skewed(data[column])
    data["_x"] = _signed_log(data[column]) if log_scale else data[column]
    if group_by:
        if group_by not in df.columns:
            raise KeyError(f"Group-by column '{group_by}' not found.")
        data["_score"] = data.groupby(group_by)["_x"].transform(robust_z)
        data["_median"] = data.groupby(group_by)[column].transform("median")
    else:
        data["_score"] = robust_z(data["_x"])
        data["_median"] = data[column].median()
    data = data.drop(columns="_x")

    flagged = data[data["_score"].abs() >= threshold].copy()
    flagged = flagged.reindex(flagged["_score"].abs().sort_values(ascending=False).index).head(max_results)

    def reason(row: pd.Series) -> str:
        value, typical = row[column], row["_median"]
        scope = f"for {group_by}={row[group_by]!s}" if group_by else "for this column"
        if value < 0 <= typical:
            what = f"{column}={_fmt(value)} is negative while the typical value {scope} is {_fmt(typical)}"
        else:
            direction = "above" if row["_score"] > 0 else "below"
            ratio = f" ({value / typical:.1f}x the median)" if typical else ""
            what = f"{column}={_fmt(value)} is far {direction} the typical value {_fmt(typical)} {scope}{ratio}"
        scale = " on a log scale" if log_scale else ""
        return f"{what}; robust z-score{scale} {row['_score']:.1f} (threshold {threshold})."

    if not flagged.empty:
        flagged["reason"] = flagged.apply(reason, axis=1)
    else:
        flagged["reason"] = pd.Series(dtype=str)
    keep = [c for c in (context_columns or []) if c in flagged.columns and c != column]
    flagged = flagged.rename(columns={"_score": "robust_z", "_median": "typical_value"})
    flagged["row_number"] = flagged.index + 1
    cols = ["row_number", *keep, *([group_by] if group_by and group_by not in keep else []),
            column, "typical_value", "robust_z", "reason"]
    flagged = flagged[cols].reset_index(drop=True)
    flagged["robust_z"] = flagged["robust_z"].round(2)

    total = int((data["_score"].abs() >= threshold).sum())
    summary = (f"Point anomalies in '{column}'{f' within each {group_by}' if group_by else ''}: "
               f"{total} of {len(data):,} rows ({total / max(len(data), 1):.2%}) have |robust z| >= {threshold}"
               f"{' (scored on a log scale because the column is highly skewed)' if log_scale else ''}.")
    method = "point (median/MAD robust z-score" + (", log scale)" if log_scale else ")")
    return AnomalyReport(method=method, column=column, flagged=flagged, summary=summary,
                         params={"threshold": threshold, "group_by": group_by, "log_scale": log_scale})


def _auto_freq(dates: pd.Series) -> str:
    span_days = (dates.max() - dates.min()).days
    if span_days <= 92:
        return "D"
    if span_days <= 400:
        return "W"
    return "MS"


FREQ_LABEL = {"D": "day", "W": "week", "MS": "month"}


def detect_timeseries_anomalies(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    *,
    agg: str = "sum",
    freq: str | None = None,
    threshold: float = 3.5,
    window: int | None = None,
) -> AnomalyReport:
    for c in (date_column, value_column):
        if c not in df.columns:
            raise KeyError(f"Column '{c}' not found.")
    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        raise TypeError(f"Column '{date_column}' is not a date/time column.")
    if agg not in {"sum", "mean", "count", "median", "max"}:
        raise ValueError("agg must be one of sum, mean, count, median, max.")

    data = df[[date_column, value_column]].dropna(subset=[date_column])
    freq = freq or _auto_freq(data[date_column])
    series = data.set_index(date_column)[value_column].resample(freq).agg(agg)
    series = series.astype(float)
    if agg in {"sum", "count"}:
        series = series.fillna(0.0)
    if len(series) < 8:
        raise ValueError(f"Only {len(series)} periods at '{freq}' frequency; need at least 8 for a baseline.")

    window = window or {"D": 15, "W": 9, "MS": 7}.get(freq, 9)
    # Non-negative business series vary multiplicatively (a +50% day is as unusual at 10k as at 100k),
    # so score them in log space; otherwise score the raw values.
    log_space = bool((series >= 0).all())
    work = np.log1p(series) if log_space else series
    baseline = work.rolling(window, center=True, min_periods=max(3, window // 2)).median()
    resid = work - baseline
    scale = resid.abs().rolling(window * 3, center=True, min_periods=window).median()
    scale = scale.fillna(resid.abs().median())
    floor = max(float(resid.abs().median()), 1e-9)
    scale = scale.clip(lower=floor)
    score = MAD_SCALE * resid / scale

    band = threshold * scale / MAD_SCALE
    if log_space:
        expected, low, high = np.expm1(baseline), np.expm1(baseline - band), np.expm1(baseline + band)
    else:
        expected, low, high = baseline, baseline - band, baseline + band
    frame = pd.DataFrame({"period": series.index, "value": series.values, "expected": expected.values,
                          "robust_z": score.values, "expected_low": low.values, "expected_high": high.values})

    flagged = frame[frame["robust_z"].abs() >= threshold].copy()
    unit = FREQ_LABEL.get(freq, freq)

    def reason(row: pd.Series) -> str:
        direction = "spike" if row["robust_z"] > 0 else "drop"
        pct = (row["value"] / row["expected"] - 1) * 100 if row["expected"] else float("nan")
        pct_txt = f" ({pct:+.0f}% vs expected)" if np.isfinite(pct) else ""
        return (f"{direction.capitalize()}: {agg} of {value_column} for the {unit} of {row['period']:%Y-%m-%d} "
                f"was {_fmt(row['value'])} vs an expected ~{_fmt(row['expected'])} from neighbouring "
                f"{unit}s{pct_txt}; robust z-score {row['robust_z']:.1f}.")

    if not flagged.empty:
        flagged["reason"] = flagged.apply(reason, axis=1)
    else:
        flagged["reason"] = pd.Series(dtype=str)
    flagged = flagged.reindex(flagged["robust_z"].abs().sort_values(ascending=False).index)
    flagged = flagged[["period", "value", "expected", "robust_z", "reason"]].reset_index(drop=True)
    flagged[["value", "expected", "robust_z"]] = flagged[["value", "expected", "robust_z"]].round(2)

    summary = (f"Time-series anomalies in {agg}({value_column}) per {unit}: {len(flagged)} of {len(frame)} "
               f"periods deviate from a rolling {window}-{unit} median baseline by |robust z| >= {threshold}"
               f"{' (measured in relative terms, on a log scale)' if log_space else ''}.")
    return AnomalyReport(method=f"time series (rolling median baseline, per {unit})", column=value_column,
                         flagged=flagged, summary=summary, baseline=frame,
                         params={"freq": freq, "agg": agg, "window": window, "threshold": threshold,
                                 "log_space": log_space})


def scan_numeric_columns(df: pd.DataFrame, threshold: float = 3.5, top: int = 10) -> pd.DataFrame:
    """Quick overview: how many point anomalies each numeric (non-ID) column has."""
    rows = []
    for col in df.select_dtypes("number").columns:
        if col.endswith("_id") or col == "id":
            continue
        s = df[col].dropna()
        if len(s) < 10:
            continue
        z = robust_z(s)
        count = int((z.abs() >= threshold).sum())
        rows.append({"column": col, "anomalies": count, "share": round(count / len(s), 4),
                     "max_abs_robust_z": round(float(z.abs().max()), 1)})
    out = pd.DataFrame(rows, columns=["column", "anomalies", "share", "max_abs_robust_z"])
    return out.sort_values("anomalies", ascending=False).head(top).reset_index(drop=True)
