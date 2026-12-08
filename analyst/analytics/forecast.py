"""Lightweight, explainable forecasting with no heavy dependencies.

Model: least-squares linear trend + seasonal offsets (month-of-year for monthly data, day-of-week for
daily data) estimated from detrended history. Uncertainty band = +/-1.96 x residual standard deviation,
widened with the horizon. It is deliberately simple: the goal is a transparent baseline the user can
reason about, and the explanation says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analyst.analytics.anomalies import FREQ_LABEL, _auto_freq


@dataclass
class ForecastResult:
    frame: pd.DataFrame  # period, actual, forecast, lower, upper, kind ('history'|'forecast')
    explanation: str
    freq: str
    mape: float | None  # in-sample backtest error on the last few periods


def _season_key(index: pd.DatetimeIndex, freq: str) -> np.ndarray | None:
    if freq == "MS":
        return index.month.to_numpy()
    if freq == "D":
        return index.dayofweek.to_numpy()
    return None  # weekly: no seasonal term (would need 52+ points per season)


def _fit_predict(y: np.ndarray, idx: pd.DatetimeIndex, future_idx: pd.DatetimeIndex, freq: str):
    t = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(t, y, 1)
    trend = intercept + slope * t
    detrended = y - trend
    season_hist = np.zeros_like(y)
    seasonal_map: dict[int, float] = {}
    keys = _season_key(idx, freq)
    min_cycles = 2
    if keys is not None:
        period = 12 if freq == "MS" else 7
        if len(y) >= period * min_cycles:
            for k in np.unique(keys):
                seasonal_map[int(k)] = float(detrended[keys == k].mean())
            season_hist = np.array([seasonal_map.get(int(k), 0.0) for k in keys])
    t_future = np.arange(len(y), len(y) + len(future_idx), dtype=float)
    future_keys = _season_key(future_idx, freq)
    season_future = (
        np.array([seasonal_map.get(int(k), 0.0) for k in future_keys])
        if seasonal_map and future_keys is not None else np.zeros(len(future_idx))
    )
    fitted = trend + season_hist
    forecast = intercept + slope * t_future + season_future
    return fitted, forecast, slope, bool(seasonal_map)


def forecast_series(
    df: pd.DataFrame,
    date_column: str,
    value_column: str,
    *,
    periods: int = 6,
    freq: str | None = None,
    agg: str = "sum",
) -> ForecastResult:
    if date_column not in df.columns or value_column not in df.columns:
        raise KeyError("date_column and value_column must exist in the table.")
    if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
        raise TypeError(f"'{date_column}' is not a date column.")
    if not 1 <= periods <= 36:
        raise ValueError("periods must be between 1 and 36.")

    data = df[[date_column, value_column]].dropna()
    freq = freq or _auto_freq(data[date_column])
    series = data.set_index(date_column)[value_column].resample(freq).agg(agg).astype(float)
    if agg in {"sum", "count"}:
        series = series.fillna(0.0)
    series = series.dropna()
    # Drop a trailing partial period (e.g. the data ends mid-month), which would look like a crash.
    last_date = data[date_column].max()
    if freq == "MS" and len(series) > 2 and last_date < (series.index[-1] + pd.offsets.MonthEnd(0)) - pd.Timedelta(days=3):
        series = series.iloc[:-1]
    if len(series) < 6:
        raise ValueError(f"Need at least 6 periods of history to forecast; found {len(series)}.")

    idx = pd.DatetimeIndex(series.index)
    future_idx = pd.date_range(idx[-1], periods=periods + 1, freq=freq)[1:]
    y = series.to_numpy()
    fitted, forecast, slope, seasonal = _fit_predict(y, idx, future_idx, freq)
    resid_sd = float(np.std(y - fitted, ddof=1)) if len(y) > 2 else 0.0
    widen = np.sqrt(1 + np.arange(1, periods + 1) / len(y))
    lower = forecast - 1.96 * resid_sd * widen
    upper = forecast + 1.96 * resid_sd * widen

    # Backtest: refit without the last k points and score them (MAPE).
    k = min(3, len(y) // 4)
    mape = None
    if k >= 1 and len(y) - k >= 6:
        _, bt, _, _ = _fit_predict(y[:-k], idx[:-k], idx[-k:], freq)
        actual = y[-k:]
        with np.errstate(divide="ignore", invalid="ignore"):
            errs = np.abs((actual - bt) / np.where(actual == 0, np.nan, actual))
        if np.isfinite(errs).any():
            mape = float(np.nanmean(errs) * 100)

    hist = pd.DataFrame({"period": idx, "actual": y, "forecast": fitted, "lower": np.nan, "upper": np.nan,
                         "kind": "history"})
    fut = pd.DataFrame({"period": future_idx, "actual": np.nan, "forecast": forecast, "lower": lower,
                        "upper": upper, "kind": "forecast"})
    frame = pd.concat([hist, fut], ignore_index=True)

    unit = FREQ_LABEL.get(freq, freq)
    trend_word = "upward" if slope > 0 else "downward" if slope < 0 else "flat"
    explanation = (
        f"Forecast of {agg}({value_column}) for the next {periods} {unit}(s) from {len(y)} {unit}s of history. "
        f"Method: linear trend ({trend_word}, {slope:+,.2f} per {unit})"
        f"{' + ' + ('month-of-year' if freq == 'MS' else 'day-of-week') + ' seasonality' if seasonal else ''}; "
        f"95% band from residual spread (+/-{1.96 * resid_sd:,.0f})."
        + (f" Backtest error on the last {k} {unit}(s): {mape:.1f}% MAPE." if mape is not None else "")
        + " Treat this as a baseline, not a guarantee: it assumes the recent pattern continues."
    )
    return ForecastResult(frame=frame, explanation=explanation, freq=freq, mape=mape)
